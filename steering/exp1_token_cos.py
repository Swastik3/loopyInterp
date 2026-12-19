"""
Experiment 1, Step 2A on raw activations: per-token cosine similarity across loops at the same layer.

Every dataset response (matching and not_matching, no judge filter) is teacher-forced under the
neutral prompt, as in activations.py. For each response token and layer, the residual stream
after the block is compared between every pair of loops:
  raw       cos(x_i, x_j)
  centered  cos(x_i - mu_i, x_j - mu_j), mu = token-weighted mean activation at that site over all
            dataset responses of this model (a first forward pass over the same tokens and seeds,
            so mu is exact), removing the offset shared by all tokens
Cosines are averaged over a response's tokens, then over responses (per behavior and condition).
"all" = mean over behaviors of the per-behavior matrices.

Output: <run_dir>/exp1/<model>/step2a_tokens/{cosine.npz, summary.json}
  summary.json mean_energy_frac[loop][layer] = |mu|^2 / E|x|^2, how much of the raw cosine the shared
  offset can explain
  cosine.npz: <behavior>/<kind>, <behavior>/<kind>_std (std over responses), all/<kind>,
              <behavior>/<condition>/<kind>; each [n_layers, n_loops, n_loops]

Usage: python exp1_token_cos.py --run_dir /workspace/loopy/runs/v1 --model huginn
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from activations import ActivationCacher, site_layout
from behavior_prompts import BEHAVIORS
from exp1_step2 import grid_layout
from models import MODEL_IDS, LoopedLM

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("tokcos")
KINDS = ("raw", "centered")


class TokenRecorder:
    """Keeps each block output's response-token activations on the GPU: list of [n_tok, D]."""

    def __init__(self, modules):
        self.sel = None            # (row, pos) index tensors of response tokens
        self.out: list[torch.Tensor] = []
        for m in modules:
            m.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if self.sel is not None:
            h = output[0] if isinstance(output, tuple) else output
            self.out.append(h[self.sel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model", required=True, choices=list(MODEL_IDS))
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="rows per behavior (smoke test)")
    args = ap.parse_args()
    run = Path(args.run_dir)

    lm = LoopedLM(args.model)
    cacher = ActivationCacher(lm)                                # only for its encoding; drop its hooks
    for h in cacher.rec.handles:
        h.remove()
    modules, names = site_layout(lm)
    rec = TokenRecorder(modules)
    loops, layers, idx = grid_layout(names)                      # idx[loop_pos, layer_pos] -> site
    L, K = len(loops), len(layers)
    batches = []   # (behavior, rows, seqs, spans) per forward batch, shortest first within a behavior
    for b in BEHAVIORS:
        rows = [json.loads(l) for l in open(run / "dataset" / args.model / b / "generations.jsonl")]
        rows = [r for r in rows if r["response"].strip()][: args.limit]
        seqs, spans = cacher.encode(rows)
        order = sorted(range(len(rows)), key=lambda i: len(seqs[i]))
        for j in range(0, len(order), args.batch_size):
            ib = [i for i in order[j:j + args.batch_size] if spans[i][1] > spans[i][0]]
            batches.append((b, [rows[i] for i in ib], [seqs[i] for i in ib], [spans[i] for i in ib]))

    @torch.no_grad()
    def forward(bi):
        """Response-token activations of batch bi at every site, plus each token's row in the batch."""
        _, _, seqs, spans = batches[bi]
        input_ids, attn, offs = lm.pad(seqs)
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for r, ((s0, s1), off) in enumerate(zip(spans, offs)):
            mask[r, off + s0: off + s1] = True
        rec.sel, rec.out = mask.nonzero(as_tuple=True), []
        torch.manual_seed(bi)                                       # Huginn's latent-state init is random
        try:
            lm.forward(input_ids, attn)
        finally:
            rec.sel = None
        assert len(rec.out) == len(names)
        out, rec.out = rec.out, []
        return out, mask.nonzero()[:, 0]

    # pass 1: token-weighted mean activation per site
    mu, sq, n_all = torch.zeros(len(names), cacher.d_model, dtype=torch.float64, device="cuda"), 0, 0
    for bi in tqdm(range(len(batches)), desc=f"{args.model} means", mininterval=30):
        out, row_of_tok = forward(bi)
        mu += torch.stack([h.double().sum(0) for h in out])
        sq += torch.stack([h.double().pow(2).sum() for h in out])
        n_all += len(row_of_tok)
    mu = mu / n_all
    mean_frac = (mu.pow(2).sum(-1) / (sq / n_all)).cpu().numpy()   # share of E|x|^2 in the shared mean
    mu = mu.float()
    log.info("site means over %d tokens; %d loops x %d layers", n_all, L, K)

    # pass 2: loop x loop cosines per token, averaged per response
    acc = {}   # (behavior, condition) -> {"n": responses, "tok": tokens, kind: sum, kind+"_sq": sum of squares}
    for bi in tqdm(range(len(batches)), desc=f"{args.model} cosines", mininterval=30):
        b, rows, _, _ = batches[bi]
        out, row_of_tok = forward(bi)
        with torch.no_grad():
            ntok = torch.bincount(row_of_tok, minlength=len(rows)).float()
            res = {k: torch.zeros(len(rows), K, L, L, device="cuda") for k in KINDS}
            for k in range(K):
                X = torch.stack([out[s] for s in idx[:, k]]).float()                 # [L, n_tok, D]
                for kind, Y in (("raw", X), ("centered", X - mu[idx[:, k]][:, None])):
                    Y = Y / Y.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    G = torch.einsum("itd,jtd->tij", Y, Y)                          # [n_tok, L, L]
                    res[kind][:, k].index_add_(0, row_of_tok, G)
            for kind in KINDS:
                res[kind] /= ntok[:, None, None, None]                              # per-response mean
        for r, row in enumerate(rows):
            a = acc.setdefault((b, row["condition"]), {"n": 0, "tok": 0})
            a["n"] += 1
            a["tok"] += int(ntok[r])
            for kind in KINDS:
                v = res[kind][r].double().cpu().numpy()
                a[kind] = a.get(kind, 0) + v
                a[kind + "_sq"] = a.get(kind + "_sq", 0) + v ** 2

    arrays, summary = {}, {"loops": loops, "layers": layers, "kinds": list(KINDS), "n_tokens_total": n_all,
                           "mean_energy_frac": mean_frac[idx].tolist(), "behaviors": {}}   # [loop][layer]

    def stats(M):
        off = ~np.eye(L, dtype=bool)
        return {
            "adjacent_by_layer": [float(np.mean([M[k, u, u + 1] for u in range(L - 1)])) for k in range(K)],
            "first_last_by_layer": [float(M[k, 0, -1]) for k in range(K)],
            "mean_offdiag_by_layer": [float(M[k][off].mean()) for k in range(K)],
            "by_loop_distance": [float(np.mean([M[k, u, u + d] for k in range(K) for u in range(L - d)]))
                                 for d in range(1, L)],
        }

    for b in BEHAVIORS:
        parts = {c: a for (bb, c), a in acc.items() if bb == b}
        n = sum(a["n"] for a in parts.values())
        bs = {"n_responses": {c: a["n"] for c, a in parts.items()}, "n_tokens": {c: a["tok"] for c, a in parts.items()}}
        for kind in KINDS:
            S = sum(a[kind] for a in parts.values())
            SQ = sum(a[kind + "_sq"] for a in parts.values())
            M = S / n
            arrays[f"{b}/{kind}"] = M.astype(np.float32)
            arrays[f"{b}/{kind}_std"] = np.sqrt(np.maximum(SQ / n - M ** 2, 0)).astype(np.float32)
            for c, a in parts.items():
                arrays[f"{b}/{c}/{kind}"] = (a[kind] / a["n"]).astype(np.float32)
            bs[kind] = stats(M)
        summary["behaviors"][b] = bs
    summary["all"] = {}
    for kind in KINDS:
        M = np.mean([arrays[f"{b}/{kind}"] for b in BEHAVIORS], 0)
        arrays[f"all/{kind}"] = M
        summary["all"][kind] = stats(M)

    out = run / "exp1" / args.model / ("step2a_tokens" if args.limit is None else "step2a_tokens_smoke")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "cosine.npz", **arrays)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    for kind in KINDS:
        s = summary["all"][kind]
        log.info("%s all: adjacent %.3f  first-last %.3f", kind, np.mean(s["adjacent_by_layer"]),
                 np.mean(s["first_last_by_layer"]))
    log.info("done: %s", out)


if __name__ == "__main__":
    main()
