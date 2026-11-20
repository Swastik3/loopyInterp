"""Manifold steering on looped transformers (after Wurgaft et al., 2026).

Three stages, each a subcommand:

  capture  Run every prompt once and store the last-token residual after every
           executed block (all loops), plus the unsteered answer distribution.
  steer    Fit a per-site manifold (PCA + cubic spline through answer centroids)
           and move the last-token activation along it, or along a straight
           baseline, from one answer to another. Records the answer distribution
           at every waypoint. Work splits into shards for multi-GPU runs.
  report   Merge shards, compute the paper's metrics, and plot.

`run` does all three in one process. See steer_launch.py for a multi-GPU queue.

Steering modes, with h the activation, mu/V the site's PCA mean and basis, and
off(h) = (h - mu) - V^T V (h - mu) the part of h outside the PCA subspace:

  manifold_sub  h' = off(h) + mu + V^T s(u(t))          spline in intrinsic coords
  linear_sub    h' = off(h) + mu + V^T ((1-t) z0 + t z1) chord in the same subspace
  linear_full   h' = (1-t) c0 + t c1                     paper's baseline, full replace

Sites are executed blocks. "Loop k" means the last shared block of loop k.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifold as mf  # noqa: E402

HERE = Path(__file__).resolve().parent
MODES = ("manifold_sub", "linear_sub", "linear_full")
RING_TASKS = {"weekdays", "mod7"}
CLASS_COUNT = {"weekdays": 7, "mod7": 7, "age": 10}
DEFAULT_SITE_LOOPS = {"ouro": [1, 2, 3, 4], "huginn": [1, 2, 4, 8, 16, 24, 32]}
DEFAULT_CROSS_LOOPS = {"ouro": [1, 2, 3, 4], "huginn": [1, 8, 16, 24, 32]}
CURVE_SAMPLES_PER_UNIT = 64


# ----------------------------------------------------------------------------
# Prompts, answers, and execution layout
# ----------------------------------------------------------------------------


def build_task(task, args, tokenizer):
    """Reuse manifold.py's builders and answer-token rules (answer withheld)."""
    builder = mf.EXPERIMENTS[task][0]
    if task in mf.FIXED_REASONING_TASKS:
        prompts, labels = builder()
    else:
        prompts, labels = builder(args.hops, args.samples_per_hop, args.seed)
    prompts = mf.format_prompts(task, prompts, tokenizer, chat_template=args.chat_template)
    if task == "weekdays":
        groups = mf.weekday_start_tokens(tokenizer)
    else:
        prompts, answer_ids = mf.spaced_digit_answers(
            tokenizer,
            prompts,
            labels,
            answer_count=CLASS_COUNT[task],
            chat_template=args.chat_template,
        )
        groups = mf.single_token_answer_variants(tokenizer, answer_ids)
    return prompts, labels, [list(map(int, g)) for g in mf.token_groups(groups)]


def execution_layout(model, args):
    """All hooked modules in execution order, and one name per execution."""
    args.capture = "blocks"
    blocks, names = mf.depth_layout(model, args, all_blocks=True)
    prelude = list(model.transformer.prelude) if args.model == "huginn" else []
    names = [f"Prelude block {i + 1}" for i in range(len(prelude))] + names
    return prelude, blocks, names


def loop_site(meta, loop, block=None):
    """Execution index of `block` (1-based, default last) in `loop` (1-based)."""
    width = meta["blocks_per_loop"]
    block = width if block is None else block
    if not 1 <= loop <= meta["loops"] or not 1 <= block <= width:
        raise ValueError(f"No loop {loop}, block {block} in this model.")
    return meta["prelude"] + (loop - 1) * width + block - 1


def class_projection(groups, device):
    """Matrix from union-token probabilities to class probabilities.

    A token in several groups splits its mass evenly, so classes sum to at most 1.
    """
    union = sorted({t for g in groups for t in g})
    position = {t: i for i, t in enumerate(union)}
    share = {t: sum(t in g for g in groups) for t in union}
    matrix = torch.zeros(len(groups), len(union))
    for row, group in enumerate(groups):
        for token in set(group):
            matrix[row, position[token]] = 1.0 / share[token]
    return torch.tensor(union, device=device), matrix.to(device)


def answer_distribution(logits, union, projection):
    """[B, V] logits -> [B, C + 1] probabilities over classes plus 'other'."""
    probabilities = logits.float().softmax(dim=-1)[:, union]
    classes = probabilities @ projection.T
    other = (1.0 - probabilities.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    return torch.cat((classes, other), dim=-1)


class BlockHooks:
    """Count executions; read and optionally overwrite the last-token residual."""

    def __init__(self, modules, expected):
        self.modules = modules
        self.expected = expected
        self._prelude, self._blocks = [], modules
        self.handles = []
        self.count = 0
        self.record = None  # list to append last-token states to, or None
        self.plan = {}  # execution index -> (mu, V, target, gate) on device

    def __enter__(self):
        seen = set()
        for module in self.modules:
            if id(module) not in seen:
                seen.add(id(module))
                self.handles.append(module.register_forward_hook(self))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()

    def reset(self):
        self.count = 0

    def check(self):
        if self.count != self.expected:
            raise RuntimeError(f"Expected {self.expected} block executions, got {self.count}.")

    def __call__(self, module, inputs, output):
        index = self.count
        self.count += 1
        if index >= self.expected or module is not self._module_at(index):
            raise RuntimeError("Unexpected block execution order.")
        residual = output[0] if isinstance(output, tuple) else output
        if not isinstance(residual, torch.Tensor) or residual.ndim != 3:
            raise ValueError("Expected a [batch, tokens, hidden] block output.")
        spec = self.plan.get(index)
        if spec is not None:
            mu, basis, target, gate = (x.to(residual.device) for x in spec)
            if bool((gate == 0).all()):
                new = target
            else:
                centered = residual[:, -1, :].float() - mu
                off = centered - (centered @ basis.T) @ basis
                new = gate[:, None] * off + target
            residual[:, -1, :] = new.to(residual.dtype)
        if self.record is not None:
            self.record.append(residual[:, -1, :].detach().float().cpu())

    def _module_at(self, index):
        prelude, blocks = self._prelude, self._blocks
        if index < len(prelude):
            return prelude[index]
        return blocks[(index - len(prelude)) % len(blocks)]

    def bind(self, prelude, blocks):
        self._prelude, self._blocks = prelude, blocks
        return self


def model_device(model):
    if getattr(model, "hf_device_map", None):
        return model.get_input_embeddings().weight.device
    return next(model.parameters()).device


def run_forward(model, args, ids):
    """Final-position logits. Huginn rows share one random initial state, so a
    batch of identical prompts differs only by the steering applied to each row."""
    if args.model == "huginn" and ids.shape[0] > 1:
        original = model.initialize_state

        def shared_state(input_embeds, *rest, **options):
            return original(input_embeds[:1], *rest, **options).expand_as(input_embeds).clone()

        model.initialize_state = shared_state
        try:
            output = mf.forward(model, args.model, ids, args.loops, score_answer=True)
        finally:
            del model.initialize_state
    else:
        output = mf.forward(model, args.model, ids, args.loops, score_answer=True)
    logits = output.logits[:, -1].float()
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits.")
    return logits


# ----------------------------------------------------------------------------
# Paths and metadata
# ----------------------------------------------------------------------------


def task_dir(args, task):
    root = (args.output or HERE / "results_steer").resolve()
    if not root.is_relative_to(HERE):
        raise ValueError("Outputs must stay within manifolds/.")
    return root / args.model / task


def prompt_hash(prompts):
    return hashlib.sha256("\n".join(prompts).encode()).hexdigest()[:16]


def save_atomic(path, writer):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    writer(temporary)
    os.replace(temporary, path)


def load_meta(directory):
    path = directory / "meta.json"
    if not path.is_file():
        raise FileNotFoundError(f"No capture at {directory}; run the capture stage first.")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------
# Stage 1: capture
# ----------------------------------------------------------------------------


def capture(args, task, model, tokenizer):
    directory = task_dir(args, task)
    prompts, labels, groups = build_task(task, args, tokenizer)
    prelude, blocks, names = execution_layout(model, args)
    meta_path = directory / "meta.json"
    if meta_path.is_file() and not args.recapture:
        meta = json.loads(meta_path.read_text())
        if (
            meta.get("prompt_hash") == prompt_hash(prompts)
            and meta.get("loops") == args.loops
            and meta.get("dtype") == args.dtype
            and (directory / "activations.npy").is_file()
        ):
            print(f"[{task}] reusing capture in {directory}", flush=True)
            return meta
    directory.mkdir(parents=True, exist_ok=True)
    device = model_device(model)
    union, projection = class_projection(groups, device)
    activations = np.empty((len(names), len(prompts), 0), dtype=np.float16)
    natural = np.empty((len(prompts), len(groups) + 1), dtype=np.float32)
    modules = [*prelude, *blocks]
    with BlockHooks(modules, len(names)).bind(prelude, blocks) as hooks:
        for index, prompt in enumerate(tqdm(prompts, desc=f"capture {task}", dynamic_ncols=True)):
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            torch.manual_seed(args.seed + labels[index]["instance"])
            hooks.reset()
            hooks.record = []
            with torch.inference_mode():
                logits = run_forward(model, args, ids)
            hooks.check()
            states = torch.cat(hooks.record).numpy()
            if not np.isfinite(states).all():
                raise ValueError(f"Non-finite activation at prompt {index}.")
            if activations.shape[2] == 0:
                activations = np.empty((len(names), len(prompts), states.shape[1]), dtype=np.float16)
            activations[:, index] = states.astype(np.float16)
            natural[index] = answer_distribution(logits, union, projection)[0].cpu().numpy()
        hooks.record = None
    answers = np.array([row["answer"] for row in labels])
    accuracy = float((natural[:, :-1].argmax(1) == answers).mean())
    meta = {
        "task": task,
        "model": args.model,
        "model_dir": str(mf.model_directory(args)),
        "loops": args.loops,
        "prelude": len(prelude),
        "blocks_per_loop": len(blocks),
        "execution_names": names,
        "hidden_size": int(activations.shape[2]),
        "dtype": args.dtype,
        "seed": args.seed,
        "chat_template": args.chat_template,
        "prompt_hash": prompt_hash(prompts),
        "prompts": prompts,
        "labels": labels,
        "answer_token_groups": groups,
        "classes": [mf.DAYS[i] for i in range(7)] if task == "weekdays" else [str(i) for i in range(CLASS_COUNT[task])],
        "ring": task in RING_TASKS,
        "natural_choice_accuracy": accuracy,
        "activations": "float16 [executions, prompts, hidden], last prompt token after each block",
        "natural_probs": "float32 [prompts, classes + other], unsteered final output",
    }
    save_atomic(directory / "activations.npy", lambda p: np.save(open(p, "wb"), activations))
    save_atomic(directory / "natural_probs.npy", lambda p: np.save(open(p, "wb"), natural))
    save_atomic(meta_path, lambda p: p.write_text(json.dumps(meta, indent=1)))
    print(f"[{task}] saved capture to {directory} (unsteered valid-answer accuracy {accuracy:.3f})", flush=True)
    return meta


# ----------------------------------------------------------------------------
# Manifold fits
# ----------------------------------------------------------------------------


class SiteFit:
    """PCA subspace, answer centroids, and centroid spline at one execution."""

    def __init__(self, states, answers, classes, ring, dim):
        states = states.astype(np.float64)
        self.mu = states.mean(0)
        centered = states - self.mu
        dim = min(dim, centered.shape[0] - 1, centered.shape[1])
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        self.basis = vt[:dim]
        self.explained = float(np.square(singular[:dim]).sum() / np.square(singular).sum())
        self.centroids = np.stack([states[answers == c].mean(0) for c in range(classes)])
        self.z = (self.centroids - self.mu) @ self.basis.T
        self.ring, self.classes = ring, classes
        if ring:
            knots = np.arange(classes + 1)
            self.spline = CubicSpline(knots, np.vstack((self.z, self.z[:1])), bc_type="periodic")
        else:
            self.spline = CubicSpline(np.arange(classes), self.z, bc_type="natural")

    def curve(self, u):
        u = np.asarray(u, dtype=np.float64)
        return self.spline(np.mod(u, self.classes) if self.ring else u)

    def targets(self, pairs, t):
        """[pairs, modes, T, hidden] target vectors, float32."""
        out = np.empty((len(pairs), len(MODES), len(t), self.mu.shape[0]), dtype=np.float32)
        for p, (a, b) in enumerate(pairs):
            u = a + t * intrinsic_delta(a, b, self.classes, self.ring)
            z_manifold = self.curve(u)
            z_linear = (1 - t)[:, None] * self.z[a] + t[:, None] * self.z[b]
            out[p, 0] = self.mu + z_manifold @ self.basis
            out[p, 1] = self.mu + z_linear @ self.basis
            out[p, 2] = (1 - t)[:, None] * self.centroids[a] + t[:, None] * self.centroids[b]
        return out

    def arc_lengths(self):
        """Pairwise geodesic distances between centroids along the spline (PCA space)."""
        span = self.classes if self.ring else self.classes - 1
        grid = np.linspace(0, span, span * CURVE_SAMPLES_PER_UNIT + 1)
        points = self.curve(grid)
        cumulative = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        at = cumulative[:: CURVE_SAMPLES_PER_UNIT]
        return geodesic_matrix(at, self.ring)


def intrinsic_delta(a, b, classes, ring):
    """Signed intrinsic displacement; the shorter arc on a ring."""
    delta = b - a
    if ring:
        delta = (delta + classes / 2) % classes - classes / 2
    return delta


def path_classes(a, b, classes, ring):
    delta = int(round(intrinsic_delta(a, b, classes, ring)))
    step = 1 if delta > 0 else -1
    return [(a + step * k) % classes for k in range(abs(delta) + 1)]


def geodesic_matrix(at, ring):
    """at[i] = cumulative length at class i (plus total at the end for rings)."""
    classes = len(at) - 1 if ring else len(at)
    distance = np.abs(at[:classes, None] - at[None, :classes])
    if ring:
        distance = np.minimum(distance, at[-1] - distance)
    return distance


class BehaviorManifold:
    """Spline through sqrt behavior centroids, for Bhattacharyya energy and Hellinger geodesics."""

    def __init__(self, natural, answers, classes, ring):
        centroids = np.stack([natural[answers == c].mean(0) for c in range(classes)])
        self.centroids = centroids
        roots = np.sqrt(np.clip(centroids, 0, None))
        if ring:
            spline = CubicSpline(np.arange(classes + 1), np.vstack((roots, roots[:1])), bc_type="periodic")
            span = classes
        else:
            spline = CubicSpline(np.arange(classes), roots, bc_type="natural")
            span = classes - 1
        grid = np.linspace(0, span, span * CURVE_SAMPLES_PER_UNIT + 1)
        dense = np.clip(spline(grid), 0, None)
        dense /= np.linalg.norm(dense, axis=1, keepdims=True)
        self.roots = dense  # unit vectors, sqrt of distributions on the curve
        hellinger = np.linalg.norm(np.diff(dense, axis=0), axis=1) / np.sqrt(2)
        cumulative = np.concatenate(([0.0], np.cumsum(hellinger)))
        self.geodesic = geodesic_matrix(cumulative[::CURVE_SAMPLES_PER_UNIT], ring)
        root_centroids = roots / np.linalg.norm(roots, axis=1, keepdims=True)
        self.chord = np.linalg.norm(root_centroids[:, None] - root_centroids[None], axis=-1) / np.sqrt(2)

    def distance(self, probabilities):
        """Bhattacharyya distance from each distribution [..., C+1] to the curve."""
        roots = np.sqrt(np.clip(probabilities, 0, None))
        overlap = roots @ self.roots.T
        return -np.log(np.clip(overlap.max(-1), 1e-12, 1.0))


# ----------------------------------------------------------------------------
# Stage 2: steer
# ----------------------------------------------------------------------------


def steering_plan(args, meta):
    """Configurations, pairs, base prompts, and waypoints (deterministic)."""
    rng = np.random.default_rng(args.seed)
    classes = len(meta["classes"])
    pairs = [(a, b) for a in range(classes) for b in range(classes) if a != b]
    if len(pairs) > args.pairs:
        pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), args.pairs, replace=False))]
    base = sorted(rng.choice(len(meta["prompts"]), min(args.base_prompts, len(meta["prompts"])), replace=False).tolist())
    t = np.linspace(0.0, 1.0, args.waypoints)

    looped = meta["model"] in mf.LOOPED_MODELS
    configs = []
    if "single" in args.parts:
        if looped:
            loops = args.site_loops or DEFAULT_SITE_LOOPS.get(meta["model"], list(range(1, meta["loops"] + 1)))
            loops = [k for k in loops if k <= meta["loops"]]
            sites = [loop_site(meta, k) for k in loops]
        else:
            sites = list(range(3, len(meta["execution_names"]), 4))
        if args.match_blocks:
            sites += list(range(3, min(args.match_blocks, len(meta["execution_names"])), 4))
        for site in sorted(set(sites)):
            configs.append({"part": "single", "fit": [site], "apply": [site]})
    if looped and "all_loops" in args.parts:
        sites = [loop_site(meta, k) for k in range(1, meta["loops"] + 1)]
        configs.append({"part": "all_loops", "fit": sites, "apply": sites})
    if looped and "cross" in args.parts:
        loops = args.cross_loops or DEFAULT_CROSS_LOOPS.get(meta["model"], list(range(1, meta["loops"] + 1)))
        loops = [k for k in loops if k <= meta["loops"]]
        for source in loops:
            for target in loops:
                if source != target:
                    configs.append(
                        {"part": "cross", "fit": [loop_site(meta, source)], "apply": [loop_site(meta, target)]}
                    )
    for index, config in enumerate(configs):
        config["id"] = index
        config["label"] = " | ".join(
            f"{meta['execution_names'][f]} -> {meta['execution_names'][a]}" if f != a else meta["execution_names"][f]
            for f, a in zip(config["fit"], config["apply"])
        ) if config["part"] != "all_loops" else "all loops, last block"
    return {"pairs": pairs, "base": base, "t": t.tolist(), "configs": configs}


def parse_shard(text):
    index, count = (int(x) for x in text.split("/"))
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("--shard must be i/n with 0 <= i < n.")
    return index, count


def steer(args, task, model, tokenizer):
    directory = task_dir(args, task)
    meta = load_meta(directory)
    if meta["loops"] != args.loops:
        raise ValueError("Capture used a different loop count.")
    plan = steering_plan(args, meta)
    units = [(c["id"], b) for c in plan["configs"] for b in plan["base"]]
    shard_index, shard_count = args.shard
    mine = units[shard_index::shard_count]
    tag = f"{'-'.join(args.parts)}_shard{shard_index}of{shard_count}"
    out_path = directory / f"steer_{tag}.npz"
    if not mine:
        print(f"[{task}] shard {shard_index}/{shard_count}: no work", flush=True)
        return
    activations = np.load(directory / "activations.npy", mmap_mode="r")
    answers = np.array([row["answer"] for row in meta["labels"]])
    classes = len(meta["classes"])
    device = model_device(model)
    t = np.asarray(plan["t"])
    pairs = plan["pairs"]
    fits, targets = {}, {}

    def fit_for(site):
        if site not in fits:
            fits[site] = SiteFit(np.asarray(activations[site]), answers, classes, meta["ring"], args.pca_dim)
            targets[site] = torch.from_numpy(fits[site].targets(pairs, t))  # CPU float32
        return fits[site]

    prelude, blocks, names = execution_layout(model, args)
    if names != meta["execution_names"]:
        raise ValueError("Model layout differs from the capture.")
    union, projection = class_projection(meta["answer_token_groups"], device)
    rows = len(pairs) * len(MODES) * len(t)
    gate_template = torch.tensor([0.0 if m == "linear_full" else 1.0 for m in MODES])
    gate_flat = gate_template[None, :, None].expand(len(pairs), len(MODES), len(t)).reshape(-1)
    results = np.empty((len(mine), len(pairs), len(MODES), len(t), classes + 1), dtype=np.float16)
    configs = {c["id"]: c for c in plan["configs"]}
    modules = [*prelude, *blocks]
    started = time.time()
    with BlockHooks(modules, len(names)).bind(prelude, blocks) as hooks:
        for u, (config_id, base_index) in enumerate(tqdm(mine, desc=f"steer {task} {tag}", dynamic_ncols=True)):
            config = configs[config_id]
            ids = tokenizer(meta["prompts"][base_index], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            site_specs = []
            for fit_site, apply_site in zip(config["fit"], config["apply"]):
                fit = fit_for(fit_site)
                mu = torch.from_numpy(fit.mu).float().to(device)
                basis = torch.from_numpy(fit.basis).float().to(device)
                site_specs.append((apply_site, mu, basis, targets[fit_site].reshape(rows, -1)))
            output = []
            for start in range(0, rows, args.batch_size):
                stop = min(start + args.batch_size, rows)
                gate = gate_flat[start:stop].to(device)
                hooks.plan = {
                    apply_site: (mu, basis, flat[start:stop].to(device, non_blocking=True), gate)
                    for apply_site, mu, basis, flat in site_specs
                }
                torch.manual_seed(args.seed + 7919 * config_id + base_index)
                hooks.reset()
                with torch.inference_mode():
                    logits = run_forward(model, args, ids.expand(stop - start, -1))
                hooks.check()
                output.append(answer_distribution(logits, union, projection).cpu())
                del logits
            hooks.plan = {}
            results[u] = torch.cat(output).reshape(len(pairs), len(MODES), len(t), classes + 1).numpy()
            if (u + 1) % 25 == 0 or u + 1 == len(mine):
                save_atomic(
                    out_path,
                    lambda p: np.savez(
                        open(p, "wb"),
                        probs=results[: u + 1],
                        units=np.array(mine[: u + 1]),
                        plan=json.dumps(plan),
                    ),
                )
    print(f"[{task}] saved {out_path} ({len(mine)} units, {time.time() - started:.0f}s)", flush=True)


# ----------------------------------------------------------------------------
# Stage 3: report
# ----------------------------------------------------------------------------


def load_shards(directory):
    plan, merged = None, {}
    for path in sorted(directory.glob("steer_*.npz")):
        with np.load(path) as data:
            shard_plan = json.loads(str(data["plan"]))
            if plan is None:
                plan = shard_plan
            elif {k: shard_plan[k] for k in ("pairs", "base", "t")} != {k: plan[k] for k in ("pairs", "base", "t")}:
                raise ValueError(f"{path.name} used different pairs/base prompts/waypoints; delete stale shards.")
            known = {c["id"]: c for c in plan["configs"]}
            for c in shard_plan["configs"]:
                key = (c["part"], tuple(c["fit"]), tuple(c["apply"]))
                match = [k for k, v in known.items() if (v["part"], tuple(v["fit"]), tuple(v["apply"])) == key]
                if not match:
                    c = dict(c, id=max(known) + 1 if known else 0)
                    plan["configs"].append(c)
                    known[c["id"]] = c
            remap = {}
            for c in shard_plan["configs"]:
                key = (c["part"], tuple(c["fit"]), tuple(c["apply"]))
                remap[c["id"]] = next(
                    k for k, v in known.items() if (v["part"], tuple(v["fit"]), tuple(v["apply"])) == key
                )
            for (config_id, base_index), probs in zip(data["units"].tolist(), data["probs"]):
                merged[(remap[config_id], base_index)] = probs.astype(np.float32)
    if plan is None:
        raise FileNotFoundError(f"No steer_*.npz shards in {directory}.")
    return plan, merged


def pair_metrics(mean_probs, pair, behavior, classes, ring, t):
    """Metrics for one pair from base-averaged probs [T, C+1].

    `endpoint`/`visitation` take the top choice including 'other' (as in the paper);
    the `_cond` versions take it among the answer classes only.
    """
    a, b = pair
    distance = behavior.distance(mean_probs)
    intermediate = path_classes(a, b, classes, ring)[1:-1]
    metrics = {
        "energy": float(getattr(np, "trapezoid", getattr(np, "trapz", None))(distance, t)),
        "other_mass": float(mean_probs[:, -1].mean()),
    }
    for suffix, choice in (("", mean_probs.argmax(-1)), ("_cond", mean_probs[:, :-1].argmax(-1))):
        visited = [c for c in intermediate if (choice == c).any()]
        metrics["endpoint" + suffix] = (int(choice[0] == a) + int(choice[-1] == b)) / 2
        metrics["visitation" + suffix] = float(len(visited) / len(intermediate)) if intermediate else np.nan
    return metrics


def summarize(values):
    values = np.asarray([v for v in values if not np.isnan(v)])
    if not len(values):
        return {"mean": None, "sem": None, "n": 0}
    sem = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return {"mean": float(values.mean()), "sem": sem, "n": int(len(values))}


def report(args, task):
    directory = task_dir(args, task)
    meta = load_meta(directory)
    plan, merged = load_shards(directory)
    answers = np.array([row["answer"] for row in meta["labels"]])
    classes, ring = len(meta["classes"]), meta["ring"]
    natural = np.load(directory / "natural_probs.npy")
    behavior = BehaviorManifold(natural, answers, classes, ring)
    activations = np.load(directory / "activations.npy", mmap_mode="r")
    t = np.asarray(plan["t"])
    pairs = [tuple(p) for p in plan["pairs"]]
    configs = {c["id"]: c for c in plan["configs"]}
    summary = {
        "task": task,
        "model": meta["model"],
        "natural_choice_accuracy": meta["natural_choice_accuracy"],
        "pairs": len(pairs),
        "base_prompts": len(plan["base"]),
        "waypoints": len(t),
        "modes": list(MODES),
        "configs": [],
    }
    mean_probs = {}
    for config_id, config in sorted(configs.items()):
        stack = [merged[(config_id, b)] for b in plan["base"] if (config_id, b) in merged]
        if not stack:
            continue
        mean = np.mean(stack, axis=0)  # [pairs, modes, T, C+1]
        mean_probs[config_id] = mean
        entry = dict(config, base_prompts_done=len(stack), metrics={})
        for m, mode in enumerate(MODES):
            rows = [pair_metrics(mean[p, m], pair, behavior, classes, ring, t) for p, pair in enumerate(pairs)]
            entry["metrics"][mode] = {k: summarize([r[k] for r in rows]) for k in rows[0]}
        if config["part"] == "single":
            site = config["fit"][0]
            fit = SiteFit(np.asarray(activations[site]), answers, classes, ring, args.pca_dim)
            iu = np.triu_indices(classes, 1)
            chord = np.linalg.norm(fit.centroids[:, None] - fit.centroids[None], axis=-1)
            entry["isometry"] = {
                "geodesic_r": float(np.corrcoef(fit.arc_lengths()[iu], behavior.geodesic[iu])[0, 1]),
                "linear_r": float(np.corrcoef(chord[iu], behavior.chord[iu])[0, 1]),
                "pca_explained": fit.explained,
            }
        summary["configs"].append(entry)
    (directory / "summary.json").write_text(json.dumps(summary, indent=1))
    plots(directory, meta, plan, summary, mean_probs, pairs, t)
    print(f"[{task}] report written to {directory}", flush=True)
    return summary


def short_site(name):
    return name.replace("Loop ", "L").replace(", block ", "b").replace("Prelude block ", "P").replace("Layer ", "layer ")


def plots(directory, meta, plan, summary, mean_probs, pairs, t):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = meta["execution_names"]
    colors = {"manifold_sub": "#1f77b4", "linear_sub": "#ff7f0e", "linear_full": "#7f7f7f"}
    singles = [c for c in summary["configs"] if c["part"] == "single"]
    all_loops = [c for c in summary["configs"] if c["part"] == "all_loops"]
    metrics = [
        ("energy", "Bhattacharyya energy (lower = more natural)"),
        ("visitation", "Intermediate answers visited"),
        ("endpoint", "Endpoint success"),
        ("visitation_cond", "Intermediate visited (answers only)"),
        ("endpoint_cond", "Endpoint success (answers only)"),
        ("other_mass", "Mean p(other)"),
    ]
    if singles:
        x = np.arange(len(singles))
        labels = [short_site(names[c["fit"][0]]) for c in singles]
        figure, axes = plt.subplots(1, len(metrics) + 1, figsize=(4.2 * (len(metrics) + 1), 3.6))
        for axis, (key, title) in zip(axes, metrics):
            for mode in MODES:
                mean = [c["metrics"][mode][key]["mean"] for c in singles]
                sem = [c["metrics"][mode][key]["sem"] for c in singles]
                mean = np.array([np.nan if v is None else v for v in mean])
                sem = np.array([0 if v is None else v for v in sem])
                axis.errorbar(x, mean, yerr=sem, marker="o", ms=4, capsize=2, color=colors[mode], label=mode)
                if all_loops:
                    value = all_loops[0]["metrics"][mode][key]["mean"]
                    if value is not None:
                        axis.scatter([len(singles)], [value], marker="*", s=90, color=colors[mode])
            ticks = labels + (["all loops"] if all_loops else [])
            axis.set_xticks(np.arange(len(ticks)), ticks, rotation=45, ha="right", fontsize=8)
            axis.set_title(title, fontsize=9)
        iso = axes[-1]
        iso.plot(x, [c["isometry"]["geodesic_r"] for c in singles], marker="o", label="geodesic")
        iso.plot(x, [c["isometry"]["linear_r"] for c in singles], marker="o", label="straight-line")
        iso.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
        iso.set_title("Activation vs behavior distance (Pearson r)", fontsize=9)
        iso.legend(fontsize=7)
        axes[0].legend(fontsize=7)
        figure.suptitle(f"{meta['model']} / {meta['task']}: steering at one site", fontsize=10)
        figure.tight_layout()
        figure.savefig(directory / "steer_by_site.png", dpi=150)
        plt.close(figure)

    # Example trajectories: the longest intrinsic paths, at every single site and all-loops.
    classes, ring = len(meta["classes"]), meta["ring"]
    lengths = [len(path_classes(a, b, classes, ring)) for a, b in pairs]
    examples = list(np.argsort(lengths, kind="stable")[::-1][:4])
    tick_labels = meta["classes"] + ["other"]
    for config in singles + all_loops:
        mean = mean_probs[config["id"]]
        figure, axes = plt.subplots(
            len(examples), len(MODES), figsize=(3.3 * len(MODES), 2.0 * len(examples)), squeeze=False
        )
        for row, p in enumerate(examples):
            a, b = pairs[p]
            for col, mode in enumerate(MODES):
                axis = axes[row, col]
                axis.imshow(mean[p, col].T, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1,
                            extent=(0, 1, -0.5, classes + 0.5))
                axis.set_yticks(np.arange(classes + 1), tick_labels, fontsize=6)
                if row == 0:
                    axis.set_title(mode, fontsize=9)
                if col == 0:
                    axis.set_ylabel(f"{tick_labels[a]} -> {tick_labels[b]}", fontsize=8)
                if row == len(examples) - 1:
                    axis.set_xlabel("t", fontsize=8)
        figure.suptitle(f"{meta['model']} / {meta['task']}: {config['label']}", fontsize=9)
        figure.tight_layout()
        slug = "all_loops" if config["part"] == "all_loops" else short_site(names[config["fit"][0]]).replace(" ", "")
        figure.savefig(directory / f"trajectories_{slug}.png", dpi=130)
        plt.close(figure)

    # Cross-loop grids: fit at loop k, applied at loop k'. Diagonal from single runs.
    cross = [c for c in summary["configs"] if c["part"] == "cross"]
    if cross:
        width = meta["blocks_per_loop"]
        loop_of = lambda site: (site - meta["prelude"]) // width + 1  # noqa: E731
        loops = sorted({loop_of(c["fit"][0]) for c in cross} | {loop_of(c["apply"][0]) for c in cross})
        index = {k: i for i, k in enumerate(loops)}
        cells = cross + [c for c in singles if loop_of(c["fit"][0]) in index and (c["fit"][0] - meta["prelude"]) % width == width - 1]
        rows = (("energy", "energy"), ("visitation", "visitation"), ("visitation_cond", "visitation, answers only"))
        figure, axes = plt.subplots(len(rows), len(MODES), figsize=(3.6 * len(MODES), 3.3 * len(rows)), squeeze=False)
        for row, (key, title) in enumerate(rows):
            for col, mode in enumerate(MODES):
                grid = np.full((len(loops), len(loops)), np.nan)
                for c in cells:
                    value = c["metrics"][mode][key]["mean"]
                    grid[index[loop_of(c["fit"][0])], index[loop_of(c["apply"][0])]] = np.nan if value is None else value
                axis = axes[row, col]
                image = axis.imshow(grid, cmap="Blues_r" if key == "energy" else "Blues")
                for i in range(len(loops)):
                    for j in range(len(loops)):
                        if not np.isnan(grid[i, j]):
                            axis.text(j, i, f"{grid[i, j]:.3g}", ha="center", va="center", fontsize=7)
                axis.set_xticks(range(len(loops)), loops)
                axis.set_yticks(range(len(loops)), loops)
                axis.set_xlabel("applied at loop", fontsize=8)
                axis.set_ylabel("fit at loop", fontsize=8)
                axis.set_title(f"{mode}: {title}", fontsize=9)
                figure.colorbar(image, ax=axis, fraction=0.046)
        figure.suptitle(f"{meta['model']} / {meta['task']}: cross-loop manifold steering", fontsize=10)
        figure.tight_layout()
        figure.savefig(directory / "cross_loop.png", dpi=150)
        plt.close(figure)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def add_common(parser):
    parser.add_argument("--model", choices=("ouro", "huginn", "standard"), default="ouro")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--task", nargs="+", choices=list(CLASS_COUNT), default=["weekdays", "age"])
    parser.add_argument("--loops", type=int)
    parser.add_argument("--chat-template", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hops", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--samples-per-hop", type=int, default=100)
    parser.add_argument("--layers-path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--device-map", choices=("auto",))
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Output parent within manifolds/ (default manifolds/results_steer).")
    parser.add_argument("--recapture", action="store_true", help="Recapture even if a matching capture exists.")
    # Steering plan. Report recomputes nothing from these except --pca-dim.
    parser.add_argument("--parts", nargs="+", choices=("single", "all_loops", "cross"), default=["single", "all_loops", "cross"])
    parser.add_argument("--site-loops", nargs="+", type=int, help="Loops for single-site steering (last block of each).")
    parser.add_argument("--cross-loops", nargs="+", type=int, help="Loops for the cross-loop grid.")
    parser.add_argument("--match-blocks", type=int, metavar="N", help="Also steer at every fourth executed block through N.")
    parser.add_argument("--pairs", type=int, default=50, help="Max ordered (start, end) answer pairs (paper: 50).")
    parser.add_argument("--base-prompts", type=int, default=16, help="Base prompts per pair (paper: 16).")
    parser.add_argument("--waypoints", type=int, default=50, help="Points along each path (paper: 50).")
    parser.add_argument("--pca-dim", type=int, default=64, help="PCA subspace for the manifold (paper: 64).")
    parser.add_argument("--batch-size", type=int, default=1024, help="Steered rows per forward pass.")
    parser.add_argument("--shard", type=parse_shard, default=(0, 1), help="i/n: run every n-th unit starting at i.")


def finish_args(args, parser):
    args.loops = args.loops or {"ouro": 4, "huginn": 32, "standard": 1}[args.model]
    args.dtype = args.dtype or ("bfloat16" if args.device.startswith("cuda") else "float32")
    if args.model == "standard" and args.loops != 1:
        parser.error("Standard models use --loops 1.")
    if args.match_blocks is not None and (args.match_blocks < 8 or args.match_blocks % 4):
        parser.error("--match-blocks must be a multiple of four and at least eight.")
    if args.waypoints < 2 or args.pairs < 1 or args.base_prompts < 1:
        parser.error("Need at least 2 waypoints, 1 pair, and 1 base prompt.")
    args.capture = "blocks"
    args.loop_readout = False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("capture", "steer", "report", "run"):
        add_common(sub.add_parser(stage))
    args = parser.parse_args(argv)
    finish_args(args, parser)
    if args.stage == "report":
        for task in args.task:
            report(args, task)
        return
    torch.manual_seed(args.seed)
    model, tokenizer = mf.load_model(args)
    for task in args.task:
        if args.stage in ("capture", "run"):
            capture(args, task, model, tokenizer)
        if args.stage in ("steer", "run"):
            steer(args, task, model, tokenizer)
    if args.stage == "run":
        del model
        for task in args.task:
            report(args, task)


if __name__ == "__main__":
    main()
