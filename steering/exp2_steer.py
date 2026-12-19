"""
Experiment 2 (Ouro, Inkling 2 Mini): does a steering vector extracted at loop i still steer when applied at loop j?

Each row adds multiplier * v to one (loop, layer) site, on all token positions, with no system
prompt. v is the judge-filtered `train` vector from (src_loop, layer), rescaled to the norm of
the (tgt_loop, layer) vector so that transfer tests direction only. Same-loop rows are unscaled.

Test questions are split per behavior: `select` picks behaviors, layers and multipliers; `report`
is only used for the transfer grid. The unsteered control is the v1 baseline `none` condition.

Stages:
  baseline  every behavior x LAYERS x MULTIPLIERS at the last loop (Ouro 4, Inkling 3), on the select split.
            spread = (best +m score - best -m score) / scale range, over fluent outputs, with
            cells under MIN_FLUENT excluded. Writes selection.json with the top behaviors.
  select    no generation: recompute baseline/summary.json and selection.json from every behavior's
            baseline jsonl (after per-behavior baseline runs on separate machines).
  transfer  top behaviors, each at its best layer and (+m, -m), all src x tgt loops, report split.
  multiloop top behaviors at their best layer, steering every loop in one forward pass, with each
            loop's own vector (specific) or the last-loop vector rescaled to each loop's norm (shared).
            Each loop gets the full multiplier (full, n_loops x the total push) or 1/n_loops of it (split,
            same total push as one loop). Multipliers are picked per condition on the select split;
            conditions and the loop-4-only reference then run SAMPLES times per question on the
            report split, and are compared with the reference by a paired per-question bootstrap.

Output: <run_dir>/exp2/<model>/{splits.json, selection.json}
        <run_dir>/exp2/<model>/<stage>/{<behavior>.jsonl, summary.json}
        <run_dir>/exp2/<model>/multiloop/{select,report}/{<behavior>.jsonl}, multiloop/summary.json

Results are saved after every generation chunk (one batch) and judged as they go, so a killed run
resumes where it stopped; the model is only loaded if some cell still needs generating. Per-stage
summaries are rebuilt from the saved rows, so rerunning a stage over all behaviors after per-behavior
runs only merges.

Usage: python exp2_steer.py --run_dir /workspace/loopy/runs/v1 --model ouro --stage baseline
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from behavior_prompts import BEHAVIOR_SCALES, BEHAVIORS
from models import LoopedLM
from run_pipeline import judge_rows, load_questions, read_jsonl, write_json, write_jsonl

log = logging.getLogger("exp2")

# Candidate layers per model, as in the cached loop{u}.layer{l} sites. Inkling: every other looped layer of
# its two attention-residual blocks (6-11, 12-17), ending each block. Set for the run in main().
LAYERS_BY_MODEL = {"ouro": (10, 11, 12, 13, 14), "inkling": (7, 9, 11, 13, 15, 17)}
MODEL = "ouro"
LOOPS = (1, 2, 3, 4)
LAYERS = LAYERS_BY_MODEL["ouro"]
MULTIPLIERS = (-2.0, -1.0, 1.0, 2.0)
MIN_FLUENT = 0.8
TOP_K = 3
SAMPLES = 3
CHECKPOINT = lambda: None   # set by a host (e.g. Modal) to persist the run dir after each saved chunk
MULTILOOP = {"specific_full": ("specific", "full"), "specific_split": ("specific", "split"),
             "shared_full": ("shared", "full"), "shared_split": ("shared", "split")}


class Steerer:
    """Adds each row's vector to its own (loop, layer) site, so one batch can mix steering cells."""

    def __init__(self, lm: LoopedLM, layers: list[int]):
        self.n_loops = lm.n_loops
        self.calls = {l: 0 for l in layers}
        self.handles = [lm.layers[l].register_forward_hook(self._hook(l)) for l in layers]
        self.device = lm.device
        self.specs: list[dict] = []

    def set_batch(self, idx: list[int]):
        self.vecs = torch.stack([self.specs[i]["vecs"] for i in idx]).to(self.device)  # [B, n_loops, D]
        self.layer = torch.tensor([self.specs[i]["layer"] for i in idx], device=self.device)

    def _hook(self, layer: int):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output       # [B, T, D]
            loop = self.calls[layer] % self.n_loops
            self.calls[layer] += 1
            sel = self.layer == layer
            if not sel.any():
                return output
            h = h.clone()
            h[sel] += self.vecs[sel, loop].unsqueeze(1).to(h.dtype)
            return (h, *output[1:]) if isinstance(output, tuple) else h
        return hook

    def check(self):
        """Every forward pass must have reached every hooked layer once per loop."""
        assert all(c % self.n_loops == 0 for c in self.calls.values()), self.calls
        assert len(set(self.calls.values())) == 1, self.calls


class Ctx:
    """Loads the model and its steering hooks on first use, so stages whose rows are all saved need no GPU."""

    def __init__(self, layers: list[int]):
        self.layers, self._lm, self._steerer = layers, None, None

    @property
    def lm(self) -> LoopedLM:
        if self._lm is None:
            self._lm = LoopedLM(MODEL)
            assert self._lm.n_loops == len(LOOPS), (self._lm.n_loops, LOOPS)
        return self._lm

    @property
    def steerer(self) -> Steerer:
        if self._steerer is None:
            self._steerer = Steerer(self.lm, self.layers)
        return self._steerer


def row_key(r: dict) -> tuple:
    return (r["source_index"], r["sample"], r.get("condition"), r.get("layer"), r.get("src_loop"), r.get("tgt_loop"),
            float(r["multiplier"]))


def read_rows(path: Path) -> list[dict]:
    """Saved rows; a last line cut off by a kill mid-write is dropped (it is regenerated)."""
    if not path.exists():
        return []
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            log.warning("%s: dropping a truncated line", path)
    return rows


def append_rows(path: Path, rows: list[dict]):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def loops_from_vectors(run_dir: Path) -> tuple[int, ...]:
    _, site = load_vectors(run_dir, BEHAVIORS[0])
    return tuple(range(1, max(int(re.match(r"loop(\d+)\.", s).group(1)) for s in site if s.startswith("loop")) + 1))


def load_vectors(run_dir: Path, behavior: str) -> tuple[np.ndarray, dict[str, int]]:
    d = np.load(run_dir / "vectors" / MODEL / f"{behavior}.npz", allow_pickle=True)
    return d["train"], {str(s): i for i, s in enumerate(d["sites"])}


def make_vec(train: np.ndarray, site: dict, layer: int, src: int, tgt: int, mult: float) -> torch.Tensor:
    v = train[site[f"loop{src}.layer{layer}"]]
    target_norm = np.linalg.norm(train[site[f"loop{tgt}.layer{layer}"]])
    return torch.from_numpy(mult * v * (target_norm / np.linalg.norm(v))).float()


def one_loop_cells(args, behavior: str, grid: list[tuple]) -> list[tuple[dict, torch.Tensor]]:
    """Cells that steer one target loop: (layer, src, tgt, multiplier) -> (row fields, [n_loops, D] vectors)."""
    train, site = load_vectors(args.run_dir, behavior)
    cells = []
    for layer, src, tgt, mult in grid:
        vecs = torch.zeros(len(LOOPS), train.shape[1])
        vecs[tgt - 1] = make_vec(train, site, layer, src, tgt, mult)
        cells.append(({"layer": layer, "src_loop": src, "tgt_loop": tgt, "multiplier": mult}, vecs))
    return cells


def multiloop_cell(args, behavior: str, cond: str, layer: int, mult: float) -> tuple[dict, torch.Tensor]:
    train, site = load_vectors(args.run_dir, behavior)
    kind, how = MULTILOOP[cond]
    strength = 1.0 if how == "full" else 1.0 / len(LOOPS)
    vecs = torch.stack([make_vec(train, site, layer, u if kind == "specific" else LOOPS[-1], u, mult * strength)
                        for u in LOOPS])
    return {"condition": cond, "layer": layer, "multiplier": mult}, vecs


def get_splits(out: Path, seed: int) -> dict:
    path = out / "splits.json"
    if path.exists():
        return json.load(open(path))
    splits = {}
    for b in BEHAVIORS:
        ids = [q["source_index"] for q in load_questions(b, "test", None, seed)]
        random.Random(seed).shuffle(ids)
        splits[b] = {"select": sorted(ids[: len(ids) // 2]), "report": sorted(ids[len(ids) // 2:])}
    write_json(path, splits)
    return splits


def run_cells(ctx: Ctx, gen_cfg, args, path: Path, behavior: str, cells: list[tuple], ids: list[int],
              samples: int = 1) -> list[dict]:
    """Generate and judge every (row fields, vectors) cell on question ids.

    Rows already in `path` are kept; the rest are generated one chunk (= one batch) at a time, judged,
    appended and checkpointed, so a killed run loses at most one chunk. Returns rows in cell order.
    """
    questions = [q for q in load_questions(behavior, "test", None, args.seed) if q["source_index"] in set(ids)]
    questions = questions[: args.max_q] if args.max_q else questions
    want, specs = [], []
    for fields, vecs in cells:
        for q in questions:
            for s in range(samples):
                want.append({"behavior": behavior, "source_index": q["source_index"], "question": q["question"],
                             "sample": s, **fields})
                specs.append({"vecs": vecs, "layer": fields["layer"]})
    done = {row_key(r): r for r in read_rows(path)}
    todo = [i for i, r in enumerate(want) if row_key(r) not in done]
    if todo:
        log.info("%s: %d/%d rows saved, generating %d", path, len(want) - len(todo), len(want), len(todo))
        lm, steerer = ctx.lm, ctx.steerer
        chunk = args.chunk or gen_cfg["batch_size"]
        t0 = time.time()
        with tqdm(total=len(todo), desc=f"{path.parent.name}/{behavior}", mininterval=30) as bar:
            for k in range(0, len(todo), chunk):
                part = todo[k: k + chunk]
                steerer.specs = [specs[i] for i in part]
                rows = [dict(want[i]) for i in part]
                responses = lm.generate([lm.format_prompt(r["question"], None) for r in rows], progress=bar,
                                        on_batch=steerer.set_batch, **{**gen_cfg, "seed": gen_cfg["seed"] + k})
                steerer.check()
                for r, resp in zip(rows, responses):
                    r["response"] = resp
                judge_rows(rows, behavior, args.max_concurrent)
                append_rows(path, rows)
                CHECKPOINT()
                done.update({row_key(r): r for r in rows})
        log.info("%s: %d generations in %.1f min", behavior, len(todo), (time.time() - t0) / 60)
    rows = [done[row_key(r)] for r in want]
    if any(r.get("behavior_score") is None or r.get("fluency_score") is None for r in rows):
        judge_rows(rows, behavior, args.max_concurrent)          # retry judge failures
    write_jsonl(path, rows)                                       # canonical order, exactly the wanted rows
    CHECKPOINT()
    return rows


def score(rows: list[dict]) -> dict:
    """Behavior mean/se over fluent outputs, plus fraction fluent."""
    judged = [r for r in rows if r.get("fluency_score") is not None and r.get("behavior_score") is not None]
    fluent = [r["behavior_score"] for r in judged if r["fluency_score"] >= 1]
    return {"n": len(rows), "n_judged": len(judged), "n_fluent": len(fluent),
            "frac_fluent": len(fluent) / len(judged) if judged else 0.0,
            "mean": statistics.mean(fluent) if fluent else None,
            "se": statistics.stdev(fluent) / len(fluent) ** 0.5 if len(fluent) > 1 else None}


def control_score(run_dir: Path, behavior: str, ids: list[int]) -> dict:
    rows = read_jsonl(run_dir / "baseline" / MODEL / behavior / "generations.jsonl")
    return score([r for r in rows if r["condition"] == "none" and r["source_index"] in set(ids)])


def spread(pos: dict, neg: dict, behavior: str) -> dict:
    lo, hi, _ = BEHAVIOR_SCALES[behavior]
    if pos["mean"] is None or neg["mean"] is None:
        return {"spread": None, "se": None}
    se = None if pos["se"] is None or neg["se"] is None else (pos["se"] ** 2 + neg["se"] ** 2) ** 0.5 / (hi - lo)
    return {"spread": (pos["mean"] - neg["mean"]) / (hi - lo), "se": se}


def stage_baseline(gen_cfg, args, out: Path, splits: dict):
    d = out / "baseline"
    d.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(list(LAYERS))
    grid = baseline_grid()
    for b in args.behaviors:
        run_cells(ctx, gen_cfg, args, d / f"{b}.jsonl", b, one_loop_cells(args, b, grid), splits[b]["select"])
    stage_select(gen_cfg, args, out, splits)


def baseline_grid() -> list[tuple]:
    return [(l, LOOPS[-1], LOOPS[-1], m) for l in LAYERS for m in MULTIPLIERS]


def stage_select(gen_cfg, args, out: Path, splits: dict):
    """baseline/summary.json and selection.json over every behavior whose baseline grid is fully saved."""
    d = out / "baseline"
    grid = baseline_grid()
    summary = {}
    for b in BEHAVIORS:
        ids = set(splits[b]["select"])
        want = {(l, m) for l, _, _, m in grid}
        rows = [r for r in read_rows(d / f"{b}.jsonl") if r["source_index"] in ids
                and (r["layer"], float(r["multiplier"])) in want]
        n_q = len(ids) if not args.max_q else min(len(ids), args.max_q)
        if len(rows) < len(grid) * n_q:
            log.warning("baseline %s: %d/%d rows, left out of the selection", b, len(rows), len(grid) * n_q)
            continue
        cell = {(l, m): score([r for r in rows if r["layer"] == l and float(r["multiplier"]) == m]) for l, _, _, m in grid}
        by_layer = {}
        for l in LAYERS:
            ok = lambda sign: [m for m in MULTIPLIERS if m * sign > 0 and cell[(l, m)]["frac_fluent"] >= MIN_FLUENT
                               and cell[(l, m)]["mean"] is not None]
            pos, neg = ok(1), ok(-1)
            entry = {"cells": {str(m): cell[(l, m)] for m in MULTIPLIERS}, "spread": None}
            if pos and neg:
                m_pos = max(pos, key=lambda m: cell[(l, m)]["mean"])
                m_neg = min(neg, key=lambda m: cell[(l, m)]["mean"])
                entry.update(m_pos=m_pos, m_neg=m_neg, **spread(cell[(l, m_pos)], cell[(l, m_neg)], b))
            by_layer[str(l)] = entry
        summary[b] = {"control": control_score(args.run_dir, b, list(ids)), "by_layer": by_layer}
    write_json(d / "summary.json", summary)

    best = {}
    for b, s in summary.items():
        valid = {l: e for l, e in s["by_layer"].items() if e["spread"] is not None}
        if valid:
            l = max(valid, key=lambda k: valid[k]["spread"])
            e = valid[l]
            best[b] = {"layer": int(l), "m_pos": e["m_pos"], "m_neg": e["m_neg"], "spread": e["spread"], "se": e["se"]}
    ranked = sorted(best, key=lambda b: best[b]["spread"], reverse=True)
    excluded = sorted(set(args.exclude_from_top))
    top = [b for b in ranked if b not in excluded][:TOP_K]
    write_json(out / "selection.json", {"top": top, "top_by_rule": ranked[:TOP_K], "excluded_from_top": excluded,
                                        "best": best, "behaviors_in_selection": sorted(summary),
                                        "multipliers": list(MULTIPLIERS), "layers": list(LAYERS)})
    CHECKPOINT()
    log.info("selection over %s: %s", sorted(summary), {b: best[b] for b in top})


def stage_transfer(gen_cfg, args, out: Path, splits: dict):
    d = out / "transfer"
    d.mkdir(parents=True, exist_ok=True)
    sel = json.load(open(out / "selection.json"))
    behaviors = args.behaviors if args.behaviors != BEHAVIORS else sel["top"]
    ctx = Ctx(sorted({sel["best"][b]["layer"] for b in behaviors}))
    summary = {}
    for b in behaviors:
        s, ids = sel["best"][b], splits[b]["report"]
        grid_cells = [(s["layer"], i, j, m) for i in LOOPS for j in LOOPS for m in (s["m_pos"], s["m_neg"])]
        rows = run_cells(ctx, gen_cfg, args, d / f"{b}.jsonl", b, one_loop_cells(args, b, grid_cells), ids)
        grid = {}
        for i in LOOPS:
            for j in LOOPS:
                cut = [r for r in rows if r["src_loop"] == i and r["tgt_loop"] == j]
                pos = score([r for r in cut if r["multiplier"] == s["m_pos"]])
                neg = score([r for r in cut if r["multiplier"] == s["m_neg"]])
                grid[f"{i}->{j}"] = {"pos": pos, "neg": neg, **spread(pos, neg, b)}
        summary[b] = {**s, "control": control_score(args.run_dir, b, ids), "grid": grid}
    write_json(d / ("summary.json" if behaviors == sel["top"] else f"summary_{'_'.join(behaviors)}.json"), summary)
    CHECKPOINT()
    log.info("transfer done: %s", d)


def question_spreads(rows: list[dict], m_pos: float, m_neg: float, behavior: str) -> dict[int, float]:
    """Per question: (mean fluent score at m_pos - mean at m_neg) / scale range."""
    lo, hi, _ = BEHAVIOR_SCALES[behavior]
    means = {}
    for m in (m_pos, m_neg):
        scores = {}
        for r in rows:
            if r["multiplier"] == m and r.get("behavior_score") is not None and (r.get("fluency_score") or 0) >= 1:
                scores.setdefault(r["source_index"], []).append(r["behavior_score"])
        means[m] = {q: statistics.mean(v) for q, v in scores.items()}
    return {q: (means[m_pos][q] - means[m_neg][q]) / (hi - lo) for q in means[m_pos] if q in means[m_neg]}


def boot_ci(per_group: list[np.ndarray], seed: int, n: int = 10000) -> list[float]:
    """95% percentile CI of the mean of group means, resampling questions within each group."""
    rng = np.random.default_rng(seed)
    draws = np.mean([d[rng.integers(0, len(d), (n, len(d)))].mean(1) for d in per_group], axis=0)
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def stage_multiloop(gen_cfg, args, out: Path, splits: dict):
    sel = json.load(open(out / "selection.json"))
    behaviors = args.behaviors if args.behaviors != BEHAVIORS else sel["top"]
    ctx = Ctx(sorted({sel["best"][b]["layer"] for b in behaviors}))
    d_sel, d_rep = out / "multiloop" / "select", out / "multiloop" / "report"
    d_sel.mkdir(parents=True, exist_ok=True)
    d_rep.mkdir(parents=True, exist_ok=True)
    summary, deltas = {}, {c: [] for c in MULTILOOP}
    for b in behaviors:
        s = sel["best"][b]
        layer = s["layer"]
        cells = [multiloop_cell(args, b, c, layer, m) for c in MULTILOOP for m in MULTIPLIERS]
        rows = run_cells(ctx, gen_cfg, args, d_sel / f"{b}.jsonl", b, cells, splits[b]["select"])
        picks = {"single": (s["m_pos"], s["m_neg"])}
        select = {}
        for c in MULTILOOP:
            cell = {m: score([r for r in rows if r["condition"] == c and r["multiplier"] == m]) for m in MULTIPLIERS}
            select[c] = {str(m): cell[m] for m in MULTIPLIERS}
            ok = [m for m in MULTIPLIERS if cell[m]["frac_fluent"] >= MIN_FLUENT and cell[m]["mean"] is not None]
            pos, neg = [m for m in ok if m > 0], [m for m in ok if m < 0]
            if pos and neg:
                picks[c] = (max(pos, key=lambda m: cell[m]["mean"]), min(neg, key=lambda m: cell[m]["mean"]))
            else:
                log.warning("%s %s: no multiplier pair passes the fluency gate", b, c)

        cells = [({**f, "condition": "single"}, v) for f, v in one_loop_cells(args, b, [(layer, LOOPS[-1], LOOPS[-1], m) for m in picks["single"]])]
        cells += [multiloop_cell(args, b, c, layer, m) for c in MULTILOOP if c in picks for m in picks[c]]
        ids = splits[b]["report"]
        rows = run_cells(ctx, gen_cfg, args, d_rep / f"{b}.jsonl", b, cells, ids, samples=SAMPLES)
        spreads = {c: question_spreads([r for r in rows if r["condition"] == c], *picks[c], b) for c in picks}
        ref = spreads["single"]
        conds = {}
        for c, (m_pos, m_neg) in picks.items():
            q = spreads[c]
            common = sorted(set(q) & set(ref))
            diff = np.array([q[k] - ref[k] for k in common])
            cut = [r for r in rows if r["condition"] == c]
            conds[c] = {"m_pos": m_pos, "m_neg": m_neg, "spread": statistics.mean(q.values()),
                        "ci": boot_ci([np.array(list(q.values()))], args.seed), "n_questions": len(q),
                        "pos": score([r for r in cut if r["multiplier"] == m_pos]),
                        "neg": score([r for r in cut if r["multiplier"] == m_neg])}
            if c != "single":
                conds[c].update(delta=float(diff.mean()), delta_ci=boot_ci([diff], args.seed))
                deltas[c].append(diff)
        summary[b] = {"layer": layer, "control": control_score(args.run_dir, b, ids), "select": select, "conditions": conds}
    pooled = {c: {"delta": float(np.mean([x.mean() for x in v])), "delta_ci": boot_ci(v, args.seed), "n_behaviors": len(v)}
              for c, v in deltas.items() if v}
    name = "summary.json" if behaviors == sel["top"] else f"summary_{'_'.join(behaviors)}.json"
    write_json(out / "multiloop" / name, {"pooled": pooled, "behaviors": summary})
    CHECKPOINT()
    log.info("multiloop pooled: %s", pooled)


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument("--model", default="ouro", choices=list(LAYERS_BY_MODEL))
    ap.add_argument("--stage", required=True, choices=["baseline", "select", "transfer", "multiloop"])
    ap.add_argument("--behaviors", nargs="+", default=BEHAVIORS,
                    help="baseline: behaviors to run; transfer: overrides the selected top behaviors")
    ap.add_argument("--out_name", default="exp2")
    ap.add_argument("--multipliers", type=float, nargs="+", default=None, help="override MULTIPLIERS (dose checks)")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="override the model's candidate layers")
    ap.add_argument("--max_q", type=int, default=None, help="cap questions per behavior (smoke tests only)")
    ap.add_argument("--max_concurrent", type=int, default=32)
    ap.add_argument("--exclude_from_top", nargs="*", default=[],
                    help="select: behaviors kept out of the top set by a manual call (recorded in selection.json)")
    ap.add_argument("--chunk", type=int, default=None, help="rows per saved chunk (default: one batch)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    global MODEL, LOOPS, LAYERS, MULTIPLIERS
    MODEL, LAYERS = args.model, tuple(args.layers or LAYERS_BY_MODEL[args.model])
    if args.multipliers:
        MULTIPLIERS = tuple(args.multipliers)
    v1 = json.load(open(args.run_dir / f"config_{MODEL}.json"))
    gen_cfg = {k: v1[k] for k in ("max_new_tokens", "temperature", "top_p", "batch_size", "max_batch_tokens", "seed")}
    out = args.run_dir / args.out_name / MODEL
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "selection.json").exists() and args.stage in ("transfer", "multiloop"):
        raise SystemExit("run the baseline and select stages first")
    splits = get_splits(out, args.seed)
    LOOPS = loops_from_vectors(args.run_dir)
    if args.stage in ("transfer", "multiloop"):
        sel = json.load(open(out / "selection.json"))
        if "multipliers" in sel and tuple(sel["multipliers"]) != MULTIPLIERS:
            raise SystemExit(f"--multipliers {MULTIPLIERS} differ from the baseline selection's {sel['multipliers']}")
    {"baseline": stage_baseline, "select": stage_select, "transfer": stage_transfer,
     "multiloop": stage_multiloop}[args.stage](gen_cfg, args, out, splits)


if __name__ == "__main__":
    main()
