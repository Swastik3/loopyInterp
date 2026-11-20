"""Do weekdays and mod-7 arithmetic share one cyclic manifold?

Two stages:

  capture  (GPU)  Run weekdays, mod7 and age prompts through one model, keeping the
                  last-token residual at every 4th executed block (Ouro) or every layer
                  (standard). Saves activations to disk so analysis never needs the GPU.
  analyze  (CPU)  Per depth: 7 answer centroids per task, PCA basis of one task,
                  project the other into it, and measure
                    - subspace overlap (mean cos^2 of principal angles),
                    - variance of one task captured by the other's basis,
                    - the best cyclic map  weekday k <-> residue (r*k + s) mod 7,
                      scored in the shared basis, with an exact permutation null,
                    - shape similarity (distance-matrix correlation),
                  against label-shuffled and age-task controls, then plots everything.

Monday = 0. A shift s means weekday k sits on residue (k + s) mod 7; r = -1 is a
reflection (the rings run in opposite directions).

    python manifolds/cross_manifold.py capture --model ouro --model-dir models/ouro-2.6b
    python manifolds/cross_manifold.py capture --model standard --model-dir models/qwen3-4b-base
    python manifolds/cross_manifold.py analyze
"""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results_cross"
TASKS = ("weekdays", "mod7", "age")
CLASSES = {"weekdays": 7, "mod7": 7, "age": 10}
POSITIONS = ("prompt", "answer")
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
N = 7
KS = (2, 3, 6)  # 2 = ring plane, 6 = full span of 7 centered centroids


# --------------------------------------------------------------------------- capture


def capture(args):
    import torch

    import manifold as mf

    cuda = torch.cuda.is_available()
    margs = SimpleNamespace(
        model=args.model,
        model_dir=args.model_dir,
        device=args.device or ("cuda" if cuda else "cpu"),
        device_map=None,
        dtype=args.dtype or ("bfloat16" if cuda else "float32"),
        loops=args.loops or {"ouro": 4, "standard": 1}[args.model],
        capture="loops",
        layers_path=None,
        loop_readout=False,
        seed=args.seed,
        max_tokens=1024,
        match_blocks=None,
    )
    torch.manual_seed(args.seed)
    model, tokenizer = mf.load_model(margs)
    _, all_names = mf.depth_layout(model, margs, all_blocks=True)
    # Ouro: loop ends plus every 4th block (48 of 192). Standard: every layer.
    margs.match_blocks = len(all_names) // 4 * 4
    blocks, names, prelude, capture_indices, _ = mf.matched_capture_layout(model, margs)
    selected = sorted(capture_indices)
    depth_names = [names[i] for i in selected]
    block_numbers = [i + 1 for i in selected]
    total_blocks = len(names)
    print(f"{args.model}: capturing {len(selected)} of {total_blocks} executed blocks")

    builders = {
        "weekdays": lambda: mf.build_weekdays(),
        "mod7": lambda: mf.build_mod7(args.hops, args.samples_per_hop, args.seed),
        "age": lambda: mf.build_age(),
    }
    for position in args.position:
        out = (args.output / args.model / position).resolve()
        if not out.is_relative_to(HERE):
            raise SystemExit("Outputs must stay inside manifolds/.")
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "model": args.model,
            "model_dir": str(mf.model_directory(margs)),
            "model_type": model.config.model_type,
            "loops": margs.loops,
            "dtype": margs.dtype,
            "seed": args.seed,
            "position": position,
            "depth_names": depth_names,
            "block_numbers": block_numbers,
            "total_blocks": total_blocks,
            "blocks_per_loop": len(blocks),
            "accuracy": {},
        }
        for task in args.tasks:
            print(f"\n[{args.model} / {position}] {task}", flush=True)
            prompts, labels = builders[task]()
            if position == "answer":
                prompts = mf.append_gold_answers(
                    task, prompts, labels, chat_template=False
                )
                answer_ids = None
            elif task == "weekdays":
                answer_ids = mf.weekday_start_tokens(tokenizer)
            else:
                prompts, ids = mf.spaced_digit_answers(
                    tokenizer, prompts, labels, answer_count=CLASSES[task]
                )
                answer_ids = mf.single_token_answer_variants(tokenizer, ids)
            activations, predictions = mf.extract(
                model,
                tokenizer,
                prompts,
                margs,
                blocks,
                names,
                answer_ids,
                instance_ids=[row["instance"] for row in labels],
                score_weekday_words=task == "weekdays" and answer_ids is not None,
                capture_indices=capture_indices,
                prelude=prelude,
            )
            if answer_ids is not None:
                evaluation = mf.evaluate_answers(
                    predictions,
                    labels,
                    answer_ids,
                    tokenizer,
                    group_by_hops=task == "mod7",
                    weekday_words=task == "weekdays",
                    group_by_direction=task == "age",
                )
                for row, record in zip(labels, evaluation.pop("predictions")):
                    row["correct"] = bool(record["correct"])
                meta["accuracy"][task] = {
                    "overall": evaluation["overall"],
                    "by_hops": evaluation["by_hops"],
                }
            stored = activations.astype(np.float16)
            if not np.isfinite(stored).all():
                stored = activations  # fp16 overflow: keep float32
            np.save(out / f"{task}_acts.npy", stored)
            with open(out / f"{task}_labels.json", "w") as handle:
                json.dump({"prompts": prompts, "labels": labels}, handle)
            del activations, stored
        with open(out / "meta.json", "w") as handle:
            json.dump(meta, handle, indent=2)
        print(f"Saved {position}-position activations to {out}")


# --------------------------------------------------------------------------- geometry


def class_means(X, y, n):
    """[n, H] float64 means; None if any class is empty."""
    if any(not np.any(y == k) for k in range(n)):
        return None
    onehot = (y[None, :] == np.arange(n)[:, None]).astype(np.float64)
    onehot /= onehot.sum(1, keepdims=True)
    return onehot @ X


def centered(C):
    return C - C.mean(0, keepdims=True)


def basis(C, k):
    """Top-k right singular vectors of centered centroids, [k, H]."""
    _, _, vt = np.linalg.svd(C, full_matrices=False)
    return vt[: min(k, len(vt))]


def overlap(U, V):
    """Mean cos^2 of principal angles between row spaces (1 = identical)."""
    return float(np.sum((U @ V.T) ** 2) / min(len(U), len(V)))


def captured(C, U):
    """Fraction of centered-centroid variance inside the basis U."""
    total = np.sum(C**2)
    return float(np.sum((C @ U.T) ** 2) / total) if total > 0 else float("nan")


def harmonic_r2(C):
    """How much of a 7-centroid configuration is the first Fourier harmonic in label order."""
    theta = 2 * np.pi * np.arange(N) / N
    F = np.stack([np.cos(theta), np.sin(theta)], 1)
    P = F @ np.linalg.pinv(F)
    return float(np.sum((P @ C) ** 2) / np.sum(C**2))


def cosine_matrix(A, B):
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return A @ B.T


def distance_matrix(C):
    sq = np.sum(C**2, 1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * C @ C.T, 0))


# All 5040 relabelings, the 14 dihedral (cyclic shift +/- reflection) maps among them,
# and each relabeling's left coset tau*D. The null for "best dihedral map" is the max
# over a random coset: exact, 360 cosets, smallest attainable p = 1/360.
PERMS = np.array(list(permutations(range(N))))
DIHEDRAL = [(r, s) for r in (1, -1) for s in range(N)]
DIHEDRAL_PERMS = np.array([[(r * k + s) % N for k in range(N)] for r, s in DIHEDRAL])
_INDEX = {tuple(p): i for i, p in enumerate(PERMS)}
DIHEDRAL_INDEX = np.array([_INDEX[tuple(p)] for p in DIHEDRAL_PERMS])
_keys = [min(tuple(p[d]) for d in DIHEDRAL_PERMS) for p in PERMS]
_coset_names = {key: i for i, key in enumerate(sorted(set(_keys)))}
COSET = np.array([_coset_names[key] for key in _keys])
IDENTITY_COSET = COSET[_INDEX[tuple(range(N))]]
TRIU = np.triu_indices(N, 1)


def coset_test(scores):
    """Best dihedral map, its score, and the exact coset-max p-value."""
    best = int(np.argmax(scores[DIHEDRAL_INDEX]))
    observed = float(scores[DIHEDRAL_INDEX[best]])
    coset_max = np.full(COSET.max() + 1, -np.inf)
    np.maximum.at(coset_max, COSET, scores)
    p = float(np.mean(coset_max >= observed - 1e-12))
    null95 = float(np.quantile(np.delete(coset_max, IDENTITY_COSET), 0.95))
    r, s = DIHEDRAL[best]
    return {"r": r, "s": s, "score": observed, "p": p, "null95": null95}


def alignment(Cw, Cm, U):
    """Match weekday centroid k to residue perm[k] in basis U (None = full space)."""
    cos = cosine_matrix(Cw, Cm) if U is None else cosine_matrix(Cw @ U.T, Cm @ U.T)
    scores = cos[np.arange(N), PERMS].mean(1)
    result = coset_test(scores)
    result["cos"] = cos
    return result


def shape_similarity(Cw, Cm):
    """Pearson r between centroid distance matrices under each relabeling."""
    dw = distance_matrix(Cw)[TRIU]
    dm = distance_matrix(Cm)
    relabeled = dm[PERMS[:, :, None], PERMS[:, None, :]][:, TRIU[0], TRIU[1]]
    dw = (dw - dw.mean()) / dw.std()
    relabeled = relabeled - relabeled.mean(1, keepdims=True)
    relabeled /= relabeled.std(1, keepdims=True)
    return coset_test((relabeled * dw).mean(1))


def shuffled_means(X, y, groups, rng, n):
    """Centroids after permuting answer labels within groups (mod7 hop count)."""
    shuffled = y.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        shuffled[idx] = rng.permutation(y[idx])
    return class_means(X, shuffled, n)


# --------------------------------------------------------------------------- analysis


def load_condition(directory, correct_only):
    meta = json.loads((directory / "meta.json").read_text())
    data = {}
    for task in TASKS:
        path = directory / f"{task}_acts.npy"
        if not path.exists():
            continue
        payload = json.loads((directory / f"{task}_labels.json").read_text())
        labels = payload["labels"]
        keep = np.ones(len(labels), bool)
        if correct_only and "correct" in labels[0]:
            keep = np.array([row["correct"] for row in labels])
        data[task] = {
            "acts": np.load(path, mmap_mode="r"),
            "y": np.array([row["answer"] for row in labels]),
            "hops": np.array([row["hops"] for row in labels]),
            "keep": keep,
        }
    if "weekdays" not in data or "mod7" not in data:
        raise SystemExit(f"{directory} needs both weekdays and mod7 activations.")
    return meta, data


def depth_points(data, task, d):
    entry = data[task]
    X = np.asarray(entry["acts"][d], dtype=np.float64)[entry["keep"]]
    return X, entry["y"][entry["keep"]], entry["hops"][entry["keep"]]


def analyze_depth(data, d, shuffles, rng):
    Xw, yw, _ = depth_points(data, "weekdays", d)
    Xm, ym, hm = depth_points(data, "mod7", d)
    Wraw, Mraw = class_means(Xw, yw, N), class_means(Xm, ym, N)
    if Wraw is None or Mraw is None:
        return None
    W, M = centered(Wraw), centered(Mraw)
    row = {
        "harmonic_r2": {"weekdays": harmonic_r2(W), "mod7": harmonic_r2(M)},
        "centroid_rms": {
            "weekdays": float(np.sqrt(np.mean(np.sum(W**2, 1)))),
            "mod7": float(np.sqrt(np.mean(np.sum(M**2, 1)))),
        },
        "mean_offset": float(np.linalg.norm(Wraw.mean(0) - Mraw.mean(0))),
        "overlap": {},
        "captured": {},
        "null": {},
    }
    A = None
    if "age" in data:
        Xa, ya, _ = depth_points(data, "age", d)
        Araw = class_means(Xa, ya, CLASSES["age"])
        A = centered(Araw) if Araw is not None else None
    null_M = [
        centered(shuffled_means(Xm, ym, hm, rng, N)) for _ in range(shuffles)
    ]
    for k in KS:
        Uw, Um = basis(W, k), basis(M, k)
        null_U = [basis(Mn, k) for Mn in null_M]
        row["overlap"][k] = {"mod7": overlap(Uw, Um)}
        row["captured"][k] = {
            "mod7_in_weekday_basis": captured(M, Uw),
            "weekdays_in_mod7_basis": captured(W, Um),
        }
        null_overlap = [overlap(Uw, U) for U in null_U]
        null_captured = [captured(Mn, Uw) for Mn in null_M]
        row["null"][k] = {
            "overlap_mean": float(np.mean(null_overlap)),
            "overlap_95": float(np.quantile(null_overlap, 0.95)),
            "overlap_p": float(
                (1 + np.sum(np.array(null_overlap) >= row["overlap"][k]["mod7"]))
                / (1 + shuffles)
            ),
            "captured_mean": float(np.mean(null_captured)),
            "captured_95": float(np.quantile(null_captured, 0.95)),
            # Random k-dim subspace of R^H captures k/H on average.
            "random_subspace": k / W.shape[1],
        }
        if A is not None:
            Ua = basis(A, k)
            row["overlap"][k]["age"] = overlap(Uw, Ua)
            row["captured"][k]["age_in_weekday_basis"] = captured(A, Uw)
    full = basis(W, 6)
    row["align_weekday_basis"] = alignment(W, M, full)
    row["align_mod7_basis"] = alignment(W, M, basis(M, 6))
    row["align_full_space"] = alignment(W, M, None)
    row["shape"] = shape_similarity(W, M)
    by_hops = []
    for h in np.unique(hm):
        sel = hm == h
        Mh = class_means(Xm[sel], ym[sel], N)
        if Mh is None:
            continue
        Mh = centered(Mh)
        aligned = alignment(W, Mh, full)
        aligned.pop("cos")
        by_hops.append(
            {
                "hops": int(h),
                "overlap2": overlap(basis(W, 2), basis(Mh, 2)),
                "overlap6": overlap(full, basis(Mh, 6)),
                "harmonic_r2": harmonic_r2(Mh),
                "align": aligned,
            }
        )
    row["by_hops"] = by_hops
    return row


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def map_label(r, s):
    return f"k->{'' if r == 1 else '-'}k+{s}" if s else ("k->k" if r == 1 else "k->-k")


def analyze_condition(directory, args):
    meta, data = load_condition(directory, args.correct_only)
    rng = np.random.default_rng(args.seed)
    names, blocks = meta["depth_names"], meta["block_numbers"]
    rows = []
    for d, name in enumerate(names):
        row = analyze_depth(data, d, args.shuffles, rng)
        if row is None:
            print(f"  {name}: skipped (a class has no prompts)")
            continue
        row.update(depth=d, name=name, block=blocks[d])
        rows.append(row)
    if not rows:
        raise SystemExit(f"No analyzable depths in {directory}.")
    suffix = "_correct" if args.correct_only else ""
    out = directory / f"analysis{suffix}"
    out.mkdir(exist_ok=True)
    summary = {"meta": meta, "correct_only": args.correct_only, "depths": rows}
    (out / "summary.json").write_text(json.dumps(jsonable(summary), indent=1))

    print(f"\n== {meta['model']} / {meta['position']} ({directory}) ==")
    print(
        f"{'depth':<22}{'ovl k=2':>8}{'null95':>8}{'ovl k=6':>8}{'cap k=6':>8}"
        f"{'best map':>12}{'cos':>7}{'p':>7}{'shape r':>8}"
    )
    stride = max(1, len(rows) // 12)
    for row in rows[::stride] + ([rows[-1]] if (len(rows) - 1) % stride else []):
        a = row["align_weekday_basis"]
        print(
            f"{row['name']:<22}{row['overlap'][2]['mod7']:>8.3f}"
            f"{row['null'][2]['overlap_95']:>8.3f}{row['overlap'][6]['mod7']:>8.3f}"
            f"{row['captured'][6]['mod7_in_weekday_basis']:>8.3f}"
            f"{map_label(a['r'], a['s']):>12}{a['score']:>7.3f}{a['p']:>7.3f}"
            f"{row['shape']['score']:>8.3f}"
        )
    plot_condition(rows, meta, data, out, args)
    return summary


# --------------------------------------------------------------------------- plots


def depth_axis(ax, meta):
    ax.set_xlabel("executed block")
    if meta["model"] != "standard":
        per = meta["blocks_per_loop"]
        for b in range(per, meta["total_blocks"], per):
            ax.axvline(b, color="0.85", lw=0.8, zorder=0)


def plot_condition(rows, meta, data, out, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [row["block"] for row in rows]
    title = f"{meta['model']} — {meta['position']} token"
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))

    ax = axes[0, 0]
    for k, style in ((2, "-"), (6, "--")):
        ax.plot(x, [r["overlap"][k]["mod7"] for r in rows], style, c="C0", label=f"mod7, k={k}")
        if "age" in rows[0]["overlap"][k]:
            ax.plot(x, [r["overlap"][k]["age"] for r in rows], style, c="C2", label=f"age, k={k}")
        ax.fill_between(
            x, 0, [r["null"][k]["overlap_95"] for r in rows], color="0.5",
            alpha=0.15 if k == 2 else 0.08, label=f"shuffled-label 95%, k={k}",
        )
    ax.set_title("Subspace overlap with weekday centroid PCA\n(mean cos² of principal angles)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    for k, style in ((2, "-"), (6, "--")):
        ax.plot(x, [r["captured"][k]["mod7_in_weekday_basis"] for r in rows], style, c="C0",
                label=f"mod7 in weekday basis, k={k}")
        ax.plot(x, [r["captured"][k]["weekdays_in_mod7_basis"] for r in rows], style, c="C1",
                label=f"weekdays in mod7 basis, k={k}")
        if "age_in_weekday_basis" in rows[0]["captured"][k]:
            ax.plot(x, [r["captured"][k]["age_in_weekday_basis"] for r in rows], style, c="C2",
                    label=f"age in weekday basis, k={k}")
        ax.fill_between(x, 0, [r["null"][k]["captured_95"] for r in rows], color="0.5",
                        alpha=0.15 if k == 2 else 0.08)
    ax.set_title("Centroid variance captured by the other task's basis")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)

    ax = axes[0, 2]
    ax.plot(x, [r["harmonic_r2"]["weekdays"] for r in rows], c="C1", label="weekdays")
    ax.plot(x, [r["harmonic_r2"]["mod7"] for r in rows], c="C0", label="mod7")
    ax.set_title("Ringness: first-harmonic R² of centroids (label order)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    colors = {m: plt.cm.tab20(i) for i, m in enumerate(DIHEDRAL)}
    for key, style, label in (
        ("align_weekday_basis", "-", "weekday basis"),
        ("align_mod7_basis", ":", "mod7 basis"),
        ("align_full_space", "--", "full space"),
    ):
        ax.plot(x, [r[key]["score"] for r in rows], style, c="k", lw=1, label=label)
    ax.plot(x, [r["align_weekday_basis"]["null95"] for r in rows], c="0.6", lw=1,
            label="permutation null 95% (weekday basis)")
    for xi, r in zip(x, rows):
        a = r["align_weekday_basis"]
        ax.scatter(xi, a["score"], color=colors[(a["r"], a["s"])], s=28, zorder=3,
                   edgecolor="k" if a["p"] <= 0.05 else "none")
    handles = [plt.Line2D([], [], marker="o", ls="", color=colors[m], label=map_label(*m))
               for m in DIHEDRAL if any((r["align_weekday_basis"]["r"], r["align_weekday_basis"]["s"]) == m for r in rows)]
    first = ax.legend(fontsize=7, loc="lower right")
    ax.add_artist(first)
    ax.legend(handles=handles, fontsize=7, loc="upper left", title="best map (weekday k → residue)",
              title_fontsize=7)
    ax.set_title("Best cyclic alignment: mean cos(weekday k, residue map(k))\nblack edge = p ≤ 0.05")
    ax.set_ylim(-1, 1)

    ax = axes[1, 1]
    ax.plot(x, [r["shape"]["score"] for r in rows], c="C3", label="distance-matrix r (best map)")
    ax.plot(x, [r["shape"]["null95"] for r in rows], c="0.6", label="permutation null 95%")
    ax.set_title("Shape similarity (ignores position and subspace)")
    ax.set_ylim(-1, 1)
    ax.legend(fontsize=7)

    ax = axes[1, 2]
    hops = sorted({h["hops"] for r in rows for h in r["by_hops"]})
    for i, h in enumerate(hops):
        series = [next((b for b in r["by_hops"] if b["hops"] == h), None) for r in rows]
        ax.plot(x, [b["align"]["score"] if b else np.nan for b in series], c=plt.cm.viridis(i / max(1, len(hops) - 1)),
                label=f"{h} ops: alignment")
        ax.plot(x, [b["overlap2"] if b else np.nan for b in series], ":", c=plt.cm.viridis(i / max(1, len(hops) - 1)))
    ax.set_title("By mod7 operation count\nsolid = best-map cos, dotted = overlap k=2")
    ax.set_ylim(-1, 1)
    ax.legend(fontsize=7)

    for ax in axes.flat:
        depth_axis(ax, meta)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=140)
    plt.close(fig)

    picks = {len(rows) - 1, int(np.argmax([r["align_weekday_basis"]["score"] for r in rows]))}
    for depth in args.plot_depths or []:
        picks |= {i for i, r in enumerate(rows) if r["block"] == depth}
    for i in sorted(picks):
        plot_shared(rows[i], data, meta, out)
    plot_html(rows, data, meta, out)


def project_task(data, task, d, U, n):
    X, y, _ = depth_points(data, task, d)
    C = class_means(X, y, n)
    mean = C.mean(0)
    return (X - mean) @ U.T, y, (C - mean) @ U.T


def plot_shared(row, data, meta, out):
    import matplotlib.pyplot as plt

    d = row["depth"]
    fig = plt.figure(figsize=(17, 10))
    cmap = plt.cm.twilight
    for line, (base, other) in enumerate((("weekdays", "mod7"), ("mod7", "weekdays"))):
        Xb, yb, _ = depth_points(data, base, d)
        U = basis(centered(class_means(Xb, yb, N)), 3)
        proj = {t: project_task(data, t, d, U, N) for t in (base, other)}
        a = row["align_weekday_basis"]
        pairs = [(k, (a["r"] * k + a["s"]) % N) for k in range(N)]
        for col, dims in enumerate(((0, 1, 2), (0, 1), (1, 2))):
            ax = fig.add_subplot(2, 3, line * 3 + col + 1, projection="3d" if len(dims) == 3 else None)
            for task, marker in (("weekdays", "o"), ("mod7", "^")):
                P, y, C = proj[task]
                pts = [P[:, i] for i in dims]
                ax.scatter(*pts, c=cmap(y / N), marker=marker, s=6, alpha=0.18, linewidths=0)
                ring = np.vstack([C, C[:1]])
                ax.plot(*[ring[:, i] for i in dims], c="C1" if task == "weekdays" else "C0", lw=1.5)
                ax.scatter(*[C[:, i] for i in dims], c=cmap(np.arange(N) / N), marker=marker, s=90,
                           edgecolor="k", zorder=5)
                for k in range(N):
                    text = DAYS[k] if task == "weekdays" else str(k)
                    ax.text(*[C[k, i] for i in dims], f" {text}", fontsize=8)
            Cw, Cm = proj["weekdays"][2], proj["mod7"][2]
            for k, j in pairs:
                ax.plot(*[[Cw[k, i], Cm[j, i]] for i in dims], c="0.4", lw=0.6, ls="--")
            ax.set_xlabel(f"PC{dims[0] + 1}")
            ax.set_ylabel(f"PC{dims[1] + 1}")
            if len(dims) == 3:
                ax.set_zlabel("PC3")
            if col == 0:
                ax.set_title(f"{base} centroid PCA basis (o weekdays, ^ mod7)")
    a = row["align_weekday_basis"]
    fig.suptitle(
        f"{meta['model']} — {meta['position']} token — {row['name']} (block {row['block']})\n"
        f"best map {map_label(a['r'], a['s'])}: cos {a['score']:.2f}, p={a['p']:.3f}; "
        f"overlap k=2 {row['overlap'][2]['mod7']:.2f}, k=6 {row['overlap'][6]['mod7']:.2f}; "
        f"dashed = matched pairs"
    )
    fig.tight_layout()
    fig.savefig(out / f"shared_block{row['block']:03d}.png", dpi=130)
    plt.close(fig)

    cos = np.asarray(row["align_weekday_basis"]["cos"])
    fig, ax = plt.subplots(figsize=(5, 4.4))
    image = ax.imshow(cos, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(N), [str(k) for k in range(N)])
    ax.set_yticks(range(N), DAYS)
    ax.set_xlabel("mod7 residue")
    for k, j in pairs:
        ax.add_patch(plt.Rectangle((j - 0.5, k - 0.5), 1, 1, fill=False, lw=1.5))
    fig.colorbar(image)
    ax.set_title(f"cos in weekday basis — block {row['block']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"cosine_block{row['block']:03d}.png", dpi=130)
    plt.close(fig)


def plot_html(rows, data, meta, out, max_points=300):
    try:
        import plotly.graph_objects as go
    except ImportError:
        return
    rng = np.random.default_rng(0)
    frames, first = [], None
    colors = {"weekdays": "#e07b00", "mod7": "#1f5fbf"}
    for row in rows:
        d = row["depth"]
        Xw, yw, _ = depth_points(data, "weekdays", d)
        U = basis(centered(class_means(Xw, yw, N)), 3)
        traces = []
        for task in ("weekdays", "mod7"):
            P, y, C = project_task(data, task, d, U, N)
            idx = rng.choice(len(P), min(max_points, len(P)), replace=False)
            labels = DAYS if task == "weekdays" else [str(k) for k in range(N)]
            traces.append(go.Scatter3d(
                x=P[idx, 0], y=P[idx, 1], z=P[idx, 2], mode="markers", name=f"{task} prompts",
                marker=dict(size=2, color=colors[task], opacity=0.25),
            ))
            ring = np.vstack([C, C[:1]])
            traces.append(go.Scatter3d(
                x=ring[:, 0], y=ring[:, 1], z=ring[:, 2], mode="lines+markers+text",
                text=labels + [""], name=f"{task} centroids",
                marker=dict(size=5, color=colors[task]), line=dict(color=colors[task], width=4),
            ))
        if first is None:
            first = traces
        frames.append(go.Frame(data=traces, name=str(row["block"])))
    figure = go.Figure(data=first, frames=frames)
    figure.update_layout(
        title=f"{meta['model']} — {meta['position']} token — mod7 in weekday centroid PCA basis",
        sliders=[{
            "currentvalue": {"prefix": "block "},
            "steps": [{"label": f.name, "method": "animate",
                       "args": [[f.name], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]}
                      for f in frames],
        }],
        scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3"),
    )
    figure.write_html(out / "shared_basis.html", include_plotlyjs="cdn")


def plot_comparison(summaries, output, name="comparison.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for i, summary in enumerate(summaries):
        meta, rows = summary["meta"], summary["depths"]
        x = [r["block"] / meta["total_blocks"] for r in rows]
        label = f"{meta['model']} / {meta['position']}"
        style = "-" if meta["position"] == "prompt" else "--"
        color = f"C{0 if meta['model'] == 'ouro' else 3}"
        axes[0].plot(x, [r["overlap"][2]["mod7"] for r in rows], style, c=color, label=label)
        axes[0].plot(x, [r["null"][2]["overlap_95"] for r in rows], style, c=color, alpha=0.3, lw=0.8)
        axes[1].plot(x, [r["captured"][6]["mod7_in_weekday_basis"] for r in rows], style, c=color, label=label)
        axes[2].plot(x, [r["align_weekday_basis"]["score"] for r in rows], style, c=color, label=label)
        axes[2].plot(x, [r["align_weekday_basis"]["null95"] for r in rows], style, c=color, alpha=0.3, lw=0.8)
        axes[3].plot(x, [r["shape"]["score"] for r in rows], style, c=color, label=label)
    titles = ("Overlap k=2 (faint = null 95%)", "mod7 variance in weekday basis, k=6",
              "Best cyclic-map cosine (faint = null 95%)", "Shape similarity r")
    for ax, t in zip(axes, titles):
        ax.set_title(t)
        ax.set_xlabel("relative depth (executed blocks / total)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / name, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- split-half ceiling


def half_mask(y, rng):
    """Random half of each class (stratified), as a boolean mask."""
    mask = np.zeros(len(y), bool)
    for k in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == k))
        mask[idx[: len(idx) // 2]] = True
    return mask


def split_half_depth(data, d, splits, rng):
    """Within-task vs cross-task agreement with both tasks at half their prompts.

    Each split halves weekdays and mod7 (stratified by answer). From each half we take
    centered centroids and their top-k PCA basis, then score:
      weekday ceiling  weekday half B in weekday half A's basis (and B->A, averaged)
      mod7 ceiling     the same for mod7
      cross            mod7 half in a weekday half's basis, and the reverse
    All four use the same number of prompts, so centroid noise is matched: if both tasks
    used one manifold, cross would reach the ceilings.
    """
    Xw, yw, _ = depth_points(data, "weekdays", d)
    Xm, ym, _ = depth_points(data, "mod7", d)
    keys = [f"{m}_{k}" for k in KS for m in
            ("cap_ww", "cap_mm", "cap_m_in_w", "cap_w_in_m", "ovl_ww", "ovl_mm", "ovl_wm")]
    acc = {key: [] for key in keys}
    for _ in range(splits):
        halves = []
        for X, y in ((Xw, yw), (Xm, ym)):
            a = half_mask(y, rng)
            A, B = class_means(X[a], y[a], N), class_means(X[~a], y[~a], N)
            if A is None or B is None:
                return None
            halves.append((centered(A), centered(B)))
        (WA, WB), (MA, MB) = halves
        for k in KS:
            U = {name: basis(C, k) for name, C in (("WA", WA), ("WB", WB), ("MA", MA), ("MB", MB))}
            acc[f"cap_ww_{k}"].append((captured(WB, U["WA"]) + captured(WA, U["WB"])) / 2)
            acc[f"cap_mm_{k}"].append((captured(MB, U["MA"]) + captured(MA, U["MB"])) / 2)
            acc[f"cap_m_in_w_{k}"].append((captured(MB, U["WA"]) + captured(MA, U["WB"])) / 2)
            acc[f"cap_w_in_m_{k}"].append((captured(WB, U["MA"]) + captured(WA, U["MB"])) / 2)
            acc[f"ovl_ww_{k}"].append(overlap(U["WA"], U["WB"]))
            acc[f"ovl_mm_{k}"].append(overlap(U["MA"], U["MB"]))
            acc[f"ovl_wm_{k}"].append((overlap(U["WA"], U["MB"]) + overlap(U["WB"], U["MA"])) / 2)
    return {key: [float(np.mean(v)), float(np.std(v))] for key, v in acc.items()}


def split_half(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = args.output.resolve()
    directories = sorted(p.parent for p in root.glob("*/*/weekdays_acts.npy"))
    if args.only:
        directories = [d for d in directories if f"{d.parent.name}/{d.name}" in args.only]
    if not directories:
        raise SystemExit(f"No activations under {root}. Run capture first.")
    suffix = "_correct" if args.correct_only else ""
    results = []
    for directory in directories:
        meta, data = load_condition(directory, args.correct_only)
        rng = np.random.default_rng(args.seed)
        rows = []
        for d, name in enumerate(meta["depth_names"]):
            row = split_half_depth(data, d, args.splits, rng)
            if row is None:
                print(f"  {name}: skipped (a class has too few prompts for two halves)")
                continue
            row.update(depth=d, name=name, block=meta["block_numbers"][d])
            rows.append(row)
        if not rows:
            print(f"{directory}: nothing to report")
            continue
        out = directory / f"analysis{suffix}"
        out.mkdir(exist_ok=True)
        (out / "split_half.json").write_text(json.dumps({"meta": meta, "splits": args.splits, "depths": rows}, indent=1))
        results.append((meta, rows))
        print(f"\n== {meta['model']} / {meta['position']}{' (correct only)' if args.correct_only else ''}: "
              f"captured k=6 (mean of {args.splits} splits) ==")
        print(f"{'depth':<20}{'wk ceil':>8}{'m7 ceil':>8}{'m7 in wk':>9}{'wk in m7':>9}{'ratio':>7}   ovl2 ww/mm/wm")
        stride = max(1, len(rows) // 12)
        for r in rows[::stride] + ([rows[-1]] if (len(rows) - 1) % stride else []):
            ceiling = min(r["cap_ww_6"][0], r["cap_mm_6"][0])
            print(f"{r['name']:<20}{r['cap_ww_6'][0]:>8.3f}{r['cap_mm_6'][0]:>8.3f}{r['cap_m_in_w_6'][0]:>9.3f}"
                  f"{r['cap_w_in_m_6'][0]:>9.3f}{r['cap_m_in_w_6'][0] / ceiling:>7.2f}   "
                  f"{r['ovl_ww_2'][0]:.2f}/{r['ovl_mm_2'][0]:.2f}/{r['ovl_wm_2'][0]:.2f}")
    if not results:
        return
    fig, axes = plt.subplots(2, len(results), figsize=(4.8 * len(results), 8), squeeze=False)
    for col, (meta, rows) in enumerate(results):
        x = [r["block"] for r in rows]
        for row_i, (prefix, k, ylabel) in enumerate((("cap", 6, "variance captured, k=6"), ("ovl", 2, "plane overlap, k=2"))):
            ax = axes[row_i, col]
            series = ((f"{prefix}_ww_{k}", "weekday split-half (ceiling)", "C1", "-"),
                      (f"{prefix}_mm_{k}", "mod7 split-half (ceiling)", "C0", "-"),
                      (f"{prefix}_m_in_w_{k}" if prefix == "cap" else f"ovl_wm_{k}",
                       "mod7 in weekday basis" if prefix == "cap" else "weekday vs mod7", "k", "--"))
            if prefix == "cap":
                series += ((f"cap_w_in_m_{k}", "weekday in mod7 basis", "0.5", ":"),)
            for key, label, color, style in series:
                m = np.array([r[key][0] for r in rows]); sd = np.array([r[key][1] for r in rows])
                ax.plot(x, m, style, c=color, label=label)
                ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, lw=0)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("executed block")
            ax.set_ylabel(ylabel)
            if row_i == 0:
                ax.set_title(f"{meta['model']} / {meta['position']}{' (correct)' if args.correct_only else ''}")
            if col == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Split-half: within-task agreement (ceiling) vs cross-task, equal prompt counts; band = ±1 sd over splits")
    fig.tight_layout()
    fig.savefig(root / f"split_half{suffix}.png", dpi=130)
    print(f"\nPlot: {root / f'split_half{suffix}.png'}")


def analyze(args):
    root = args.output.resolve()
    directories = sorted(p.parent for p in root.glob("*/*/meta.json"))
    if args.only:
        directories = [d for d in directories if f"{d.parent.name}/{d.name}" in args.only]
    if not directories:
        raise SystemExit(f"No captured conditions under {root}. Run capture first.")
    summaries = [analyze_condition(d, args) for d in directories]
    suffix = "_correct" if args.correct_only else ""
    plot_comparison(summaries, root, f"comparison{suffix}.png")
    print(f"\nPlots: {root}/<model>/<position>/analysis{'_correct' if args.correct_only else ''}/ "
          f"and {root}/comparison{suffix}.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capture", help="Run prompts through a model and save activations (GPU).")
    cap.add_argument("--model", choices=("ouro", "standard"), required=True)
    cap.add_argument("--model-dir", type=Path)
    cap.add_argument("--position", nargs="+", choices=POSITIONS, default=list(POSITIONS),
                     help="prompt = last prompt token (before the answer); answer = gold answer token appended.")
    cap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    cap.add_argument("--hops", nargs="+", type=int, default=[1, 2, 4, 8])
    cap.add_argument("--samples-per-hop", type=int, default=105,
                     help="Multiple of 7 keeps residues balanced (default 105).")
    cap.add_argument("--loops", type=int)
    cap.add_argument("--device")
    cap.add_argument("--dtype", choices=("bfloat16", "float16", "float32"))
    cap.add_argument("--seed", type=int, default=42)
    cap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    ana = sub.add_parser("analyze", help="Cross-project the manifolds and plot (CPU).")
    ana.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ana.add_argument("--only", nargs="+", help="Conditions like ouro/prompt standard/answer.")
    ana.add_argument("--shuffles", type=int, default=200)
    ana.add_argument("--correct-only", action="store_true",
                     help="Prompt position only: keep prompts the model answered correctly.")
    ana.add_argument("--plot-depths", nargs="+", type=int, help="Extra executed-block numbers to plot.")
    ana.add_argument("--seed", type=int, default=0)

    half = sub.add_parser("split-half", help="Within-task split-half ceiling vs cross-task agreement (CPU).")
    half.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    half.add_argument("--only", nargs="+", help="Conditions like ouro/prompt standard/answer.")
    half.add_argument("--splits", type=int, default=50)
    half.add_argument("--correct-only", action="store_true")
    half.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    {"capture": capture, "analyze": analyze, "split-half": split_half}[args.command](args)


if __name__ == "__main__":
    main()
