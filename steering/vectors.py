"""
Steering vectors (difference of means) at every (loop, layer) site, from cached activations.

For behavior b and site s:  v_b[s] = mean(act[matching rows]) - mean(act[not_matching rows])
using the response-mean activations in dataset/<model>/<b>/activations/mean.npy.

Variants saved per behavior (all [n_sites, d_model] float32):
  train    pairs in train.json (judge-filtered)           <- primary vector
  half1/2  random halves of the train pairs                <- split-half reliability
  val      pairs in val.json (held out for later steering evaluation)
  all      every dataset question, filter ignored (cue label only); more data, noisier labels

Output: <run_dir>/vectors/<model>/<behavior>.npz (+ sites, n per variant), and
        <run_dir>/vectors/<model>/summary.json.

Usage: python vectors.py --run_dir /workspace/loopy/runs/v1 --model huginn
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from behavior_prompts import BEHAVIORS


def load_stage(run_dir: Path, stage: str, model: str, behavior: str):
    d = run_dir / stage / model / behavior
    rows = [json.loads(l) for l in open(d / "generations.jsonl") if l.strip()]
    acts = np.load(d / "activations" / "mean.npy", mmap_mode="r")
    sites = json.load(open(d / "activations" / "sites.json"))
    assert acts.shape[0] == len(rows), (d, acts.shape, len(rows))
    return rows, acts, sites


def looped_sites(sites: list[str]) -> dict[tuple[int, int], int]:
    """(loop, layer) -> site index, for the sites inside the recurrence (1-based loop)."""
    out = {}
    for i, s in enumerate(sites):
        m = re.fullmatch(r"core\.step(\d+)\.layer(\d+)", s) or re.fullmatch(r"loop(\d+)\.layer(\d+)", s)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = i
    return out


def diff_of_means(acts: np.ndarray, rows: list[dict], pos_idx: set[int], neg_idx: set[int]) -> np.ndarray:
    """Mean activation over matching rows of questions in pos_idx minus not_matching rows of neg_idx."""
    pos = [k for k, r in enumerate(rows) if r["condition"] == "matching" and r["source_index"] in pos_idx]
    neg = [k for k, r in enumerate(rows) if r["condition"] == "not_matching" and r["source_index"] in neg_idx]
    if not pos or not neg:
        return np.full(acts.shape[1:], np.nan, dtype=np.float32)
    return (acts[pos].astype(np.float32).mean(0) - acts[neg].astype(np.float32).mean(0))


def behavior_vectors(run_dir: Path, model: str, behavior: str, seed: int = 0) -> dict:
    rows, acts, sites = load_stage(run_dir, "dataset", model, behavior)
    d = run_dir / "dataset" / model / behavior
    train = [p["source_index"] for p in json.load(open(d / "train.json"))]
    val = [p["source_index"] for p in json.load(open(d / "val.json"))]
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(train))
    h1, h2 = set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])
    everyone = {r["source_index"] for r in rows}
    acts = np.asarray(acts)  # one read; [N, n_sites, D]
    out = {
        "train": diff_of_means(acts, rows, set(train), set(train)),
        "half1": diff_of_means(acts, rows, h1, h1),
        "half2": diff_of_means(acts, rows, h2, h2),
        "val": diff_of_means(acts, rows, set(val), set(val)),
        "all": diff_of_means(acts, rows, everyone, everyone),
    }
    n = {"train": len(train), "half1": len(h1), "half2": len(h2), "val": len(val), "all": len(everyone)}
    return {"vectors": out, "n": n, "sites": sites}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--behaviors", nargs="+", default=BEHAVIORS)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    out_dir = run_dir / "vectors" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for b in args.behaviors:
        res = behavior_vectors(run_dir, args.model, b)
        np.savez(out_dir / f"{b}.npz", **res["vectors"], sites=np.array(res["sites"]))
        v = res["vectors"]["train"]
        summary[b] = {"n_pairs": res["n"], "finite": bool(np.isfinite(v).all()),
                      "norm_by_site": [float(x) for x in np.linalg.norm(v, axis=-1)]}
        print(f"{args.model}/{b}: n={res['n']}")
    summary["sites"] = res["sites"]
    json.dump(summary, open(out_dir / "summary.json", "w"))


if __name__ == "__main__":
    main()
