"""
Experiment 1, Step 2 (README): how steering vectors relate across loops at the same layer.

Step 2A (cosine): for each behavior and layer, cosine similarity between the steering vectors
  at every pair of loops. Context: split-half reliability of each vector (noise ceiling) and
  cosine between different behaviors at the same site.

Step 2B (transport maps): for each layer and loop pair (i, j), fit one affine map
  x_j ~ x_i W + b on response-mean activations, then test it on steering vectors:
  v_j_hat = v_i W (the bias cancels in a difference of means). "Holds across concepts" is tested
  leave-one-behavior-out: W is fit on activations from the other behaviors only, and v_j_hat is
  compared with the held-out behavior's real v_j. References:
    identity     cos(v_i, v_j)            (no map: reuse the loop-i vector)
    in_concept   W fit on all behaviors   (upper bound for the held-out map)
    ceiling      split-half cos of v_j    (how reproducible the target vector is)
  Ridge strength is picked per fit by R^2 on held-out rows of the training behaviors.
  Also reported: R^2 of the map on the held-out behavior's activations.

Inputs:  <run_dir>/{baseline,dataset}/<model>/<behavior>/activations/mean.npy, vectors/<model>/*.npz
Outputs: <run_dir>/exp1/<model>/step2a/{cosine.npz, summary.json}
         <run_dir>/exp1/<model>/step2b/{records.jsonl, summary.json}

Usage: python exp1_step2.py --run_dir /workspace/loopy/runs/v1 --model huginn --steps 2a 2b
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from behavior_prompts import BEHAVIORS
from vectors import load_stage, looped_sites

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("exp1")

MIN_PAIRS = 10            # behaviors with fewer judge-filtered train pairs get no "train" vector results
VARIANTS = ("train",)   # judge-filtered pairs only
LAMBDA_GRID = (1e-3, 1e-2, 1e-1, 1.0)   # multiples of the mean Gram eigenvalue


def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine along the last axis."""
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def load_vectors(run_dir: Path, model: str, behaviors: list[str]) -> tuple[dict, dict, list[str]]:
    vecs, n_pairs = {}, {}
    for b in behaviors:
        z = np.load(run_dir / "vectors" / model / f"{b}.npz")
        vecs[b] = {k: z[k] for k in ("train", "half1", "half2", "val")}
        sites = list(z["sites"])
        n_pairs[b] = json.load(open(run_dir / "vectors" / model / "summary.json"))[b]["n_pairs"]
    return vecs, n_pairs, sites


def grid_layout(sites: list[str]) -> tuple[list[int], list[int], np.ndarray]:
    """loops, layers, and idx[loop_pos, layer_pos] -> site index."""
    lmap = looped_sites(sites)
    loops = sorted({u for u, _ in lmap})
    layers = sorted({l for _, l in lmap})
    idx = np.array([[lmap[(u, l)] for l in layers] for u in loops])
    return loops, layers, idx


def usable(n_pairs: dict, b: str, variant: str) -> bool:
    return n_pairs[b]["train"] >= MIN_PAIRS


# ---------------------------------------------------------------- 2A
def step2a(run_dir: Path, model: str, behaviors: list[str]):
    vecs, n_pairs, sites = load_vectors(run_dir, model, behaviors)
    loops, layers, idx = grid_layout(sites)
    out = run_dir / "exp1" / model / "step2a"
    out.mkdir(parents=True, exist_ok=True)
    arrays, summary = {}, {"loops": loops, "layers": layers, "min_pairs": MIN_PAIRS, "behaviors": {}}

    for b in behaviors:
        bs = {"n_pairs": n_pairs[b]}
        for variant in VARIANTS:
            if not usable(n_pairs, b, variant):
                bs[variant] = None
                continue
            V = vecs[b][variant][idx]                                   # [n_loops, n_layers, D]
            C = cos(V[:, None], V[None, :]).transpose(2, 0, 1)          # [n_layers, n_loops, n_loops]
            arrays[f"{b}/{variant}"] = C
            L = len(loops)
            off = ~np.eye(L, dtype=bool)
            bs[variant] = {
                "mean_offdiag_by_layer": [float(C[k][off].mean()) for k in range(len(layers))],
                "adjacent_by_layer": [float(np.mean([C[k, u, u + 1] for u in range(L - 1)])) for k in range(len(layers))],
                "first_last_by_layer": [float(C[k, 0, -1]) for k in range(len(layers))],
                "by_loop_distance": [float(np.mean([C[k, u, u + d] for k in range(len(layers)) for u in range(L - d)]))
                                     for d in range(1, L)],
            }
        if usable(n_pairs, b, "train"):
            sh = cos(vecs[b]["half1"][idx], vecs[b]["half2"][idx])      # [n_loops, n_layers]
            arrays[f"{b}/splithalf"] = sh
            bs["splithalf_mean"] = float(np.nanmean(sh))
            bs["splithalf_by_layer"] = [float(x) for x in np.nanmean(sh, 0)]
            # Noise-matched loop comparison: half1 at loop i vs half2 at loop j (disjoint pairs), symmetrized.
            # Same-data cosines share sampling noise across loops; this one has the split-half value on its diagonal.
            H1, H2 = vecs[b]["half1"][idx], vecs[b]["half2"][idx]
            X = cos(H1[:, None], H2[None, :]).transpose(2, 0, 1)
            X = (X + X.transpose(0, 2, 1)) / 2
            arrays[f"{b}/crosshalf"] = X
            L = len(loops)
            bs["crosshalf"] = {
                "adjacent_by_layer": [float(np.mean([X[k, u, u + 1] for u in range(L - 1)])) for k in range(len(layers))],
                "first_last_by_layer": [float(X[k, 0, -1]) for k in range(len(layers))],
                "by_loop_distance": [float(np.mean([X[k, u, u + d] for k in range(len(layers)) for u in range(L - d)]))
                                     for d in range(0, L)],
            }
        summary["behaviors"][b] = bs

    # different behaviors at the same site (how specific the vectors are)
    ok = [b for b in behaviors if usable(n_pairs, b, "train")]
    cross = {}
    for a_i, a in enumerate(ok):
        for b in ok[a_i + 1:]:
            c = cos(vecs[a]["train"][idx], vecs[b]["train"][idx])
            arrays[f"cross/{a}/{b}"] = c
            cross[f"{a}|{b}"] = float(np.nanmean(c))
    summary["cross_behavior_mean_cos"] = cross
    np.savez(out / "cosine.npz", **arrays)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    log.info("2A done: %s", out)


# ---------------------------------------------------------------- 2B
def load_layer(run_dir: Path, model: str, behaviors: list[str], idx_col: np.ndarray):
    """Response-mean activations at one layer, all loops: [n_loops, N, D] float32, plus row behavior labels."""
    chunks, labels = [], []
    for stage in ("dataset", "baseline"):
        for b in behaviors:
            _, acts, _ = load_stage(run_dir, stage, model, b)
            chunks.append(np.asarray(acts[:, idx_col, :], dtype=np.float32).transpose(1, 0, 2))
            labels += [b] * acts.shape[0]
    return np.concatenate(chunks, 1), np.array(labels)


@torch.no_grad()
def step2b(run_dir: Path, model: str, behaviors: list[str], device: str, seed: int = 0):
    torch.backends.cuda.matmul.allow_tf32 = False
    vecs, n_pairs, sites = load_vectors(run_dir, model, behaviors)
    loops, layers, idx = grid_layout(sites)
    out = run_dir / "exp1" / model / "step2b"
    out.mkdir(parents=True, exist_ok=True)
    rec_f = open(out / "records.jsonl.tmp", "w")
    rng = np.random.default_rng(seed)
    t0 = time.time()

    for k, layer in enumerate(layers):
        X_np, lab = load_layer(run_dir, model, behaviors, idx[:, k])
        X = torch.from_numpy(X_np).to(device)                            # [L, N, D]
        del X_np
        # target vectors at this layer: [n_loops, D] per (behavior, variant)
        V = {(b, v): torch.from_numpy(vecs[b][v][idx[:, k]]).float().to(device)
             for b in behaviors for v in VARIANTS if usable(n_pairs, b, v)}
        ceiling = {b: cos(vecs[b]["half1"][idx[:, k]], vecs[b]["half2"][idx[:, k]])
                   for b in behaviors if usable(n_pairs, b, "train")}

        for fold in behaviors + ["in_concept"]:
            train_rows = np.where(lab != fold)[0]
            ho_rows = np.where(lab == fold)[0]
            perm = rng.permutation(train_rows)
            n_val = max(1, len(perm) // 5)
            val_rows, fit_rows = np.sort(perm[:n_val]), np.sort(perm[n_val:])
            targets = [key for key in V if (key[0] == fold or fold == "in_concept")]
            if not targets:
                continue
            fit_t = torch.from_numpy(fit_rows).to(device)
            val_t = torch.from_numpy(val_rows).to(device)
            ho_t = torch.from_numpy(ho_rows).to(device)
            mu = X[:, fit_t].mean(1)                                       # [L, D]

            for i in range(len(loops)):
                Xc = X[i, fit_t] - mu[i]                                   # [n, D]
                evals, U = torch.linalg.eigh((Xc @ Xc.T).double())
                evals, U = evals.clamp(min=0).float(), U.float()
                proj = lambda A: ((A - mu[i]) @ Xc.T) @ U                  # rows -> eigen coords
                A_val = proj(X[i, val_t])
                A_ho = proj(X[i, ho_t]) if len(ho_rows) else None
                Vi = torch.stack([V[key][i] for key in targets])           # [k, D] (difference vectors: no centering)
                A_v = (Vi @ Xc.T) @ U
                lam_scale = evals.mean()

                for j in range(len(loops)):
                    if j == i:
                        continue
                    P = U.T @ (X[j, fit_t] - mu[j])                        # [n, D]
                    Yv = X[j, val_t]
                    sst = ((Yv - Yv.mean(0)) ** 2).sum()
                    best = None
                    for c in LAMBDA_GRID:
                        w = 1.0 / (evals + c * lam_scale)
                        r2 = 1 - (((A_val * w) @ P + mu[j] - Yv) ** 2).sum() / sst
                        if best is None or r2 > best[1]:
                            best = (c, float(r2), w)
                    c, r2_val, w = best
                    r2_ho = None
                    if A_ho is not None:
                        Yh = X[j, ho_t]
                        r2_ho = float(1 - (((A_ho * w) @ P + mu[j] - Yh) ** 2).sum() / ((Yh - Yh.mean(0)) ** 2).sum())
                    vhat = ((A_v * w) @ P).cpu().numpy()
                    for t, (b, variant) in enumerate(targets):
                        vi = V[(b, variant)][i].cpu().numpy()
                        vj = V[(b, variant)][j].cpu().numpy()
                        rec_f.write(json.dumps({
                            "layer": layer, "loop_i": loops[i], "loop_j": loops[j],
                            "fit": "heldout" if fold != "in_concept" else "in_concept",
                            "behavior": b, "variant": variant,
                            "cos_map": float(cos(vhat[t], vj)), "cos_identity": float(cos(vi, vj)),
                            "ceiling": float(ceiling[b][j]) if (variant == "train" and b in ceiling) else None,
                            "norm_ratio": float(np.linalg.norm(vhat[t]) / (np.linalg.norm(vj) + 1e-12)),
                            "lambda_c": c, "r2_val": r2_val,
                            "r2_heldout_acts": r2_ho if fold != "in_concept" else None,
                        }) + "\n")
            log.info("2B %s layer %s fold %s done (%.1f min)", model, layer, fold, (time.time() - t0) / 60)
        del X
        torch.cuda.empty_cache() if device.startswith("cuda") else None
    rec_f.close()
    (out / "records.jsonl.tmp").rename(out / "records.jsonl")
    summarize_2b(out, loops, layers)
    log.info("2B done: %s", out)


def summarize_2b(out: Path, loops: list[int], layers: list[int]):
    recs = [json.loads(l) for l in open(out / "records.jsonl")]
    summary = {"loops": loops, "layers": layers, "by_variant": {}}
    for variant in VARIANTS:
        R = [r for r in recs if r["variant"] == variant]
        if not R:
            continue
        ho = [r for r in R if r["fit"] == "heldout"]
        ic = {(r["layer"], r["loop_i"], r["loop_j"], r["behavior"]): r["cos_map"] for r in R if r["fit"] == "in_concept"}
        s = {"behaviors": sorted({r["behavior"] for r in ho}), "by_layer": {}, "by_behavior": {}}
        def agg(rs):
            if not rs:
                return None
            cm = np.array([r["cos_map"] for r in rs]); ci = np.array([r["cos_identity"] for r in rs])
            icv = np.array([ic.get((r["layer"], r["loop_i"], r["loop_j"], r["behavior"]), np.nan) for r in rs])
            ce = np.array([r["ceiling"] if r["ceiling"] is not None else np.nan for r in rs])
            r2h = np.array([r["r2_heldout_acts"] for r in rs if r["r2_heldout_acts"] is not None])
            return {"n": len(rs), "cos_map_heldout": float(cm.mean()), "cos_identity": float(ci.mean()),
                    "cos_map_in_concept": float(np.nanmean(icv)), "ceiling": float(np.nanmean(ce)) if np.isfinite(ce).any() else None,
                    "frac_map_beats_identity": float((cm > ci).mean()),
                    "r2_heldout_acts": float(r2h.mean()) if len(r2h) else None}
        s["overall"] = agg(ho)
        for layer in layers:
            s["by_layer"][str(layer)] = agg([r for r in ho if r["layer"] == layer])
        for b in s["behaviors"]:
            s["by_behavior"][b] = agg([r for r in ho if r["behavior"] == b])
        summary["by_variant"][variant] = s
    json.dump(summary, open(out / "summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--behaviors", nargs="+", default=BEHAVIORS)
    ap.add_argument("--steps", nargs="+", default=["2a", "2b"], choices=["2a", "2b"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    if "2a" in args.steps:
        step2a(run_dir, args.model, args.behaviors)
    if "2b" in args.steps:
        step2b(run_dir, args.model, args.behaviors, args.device)


if __name__ == "__main__":
    main()
