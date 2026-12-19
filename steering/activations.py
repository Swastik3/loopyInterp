"""
Cache per-(loop, layer) residual-stream activations for generated responses.

Each response is teacher-forced under a NEUTRAL prompt (the question with no system prompt),
so the behavior instruction used to elicit it doesn't leak into the activations. For every
site (the output of one block call) we store:
  - mean over response tokens   -> mean.npy  [N, n_sites, d_model] float16
  - last response token         -> last.npy  [N, n_sites, d_model] float16
Row i corresponds to line i of the sibling generations.jsonl.

Sites, in call order:
  huginn: prelude.{0,1}, then core.step{s}.layer{l} for s=1..32, l=0..3, then coda.{0,1}
  ouro:   loop{u}.layer{l} for u=1..4, l=0..47
  inkling: prelude.{0..5}, then loop{p}.layer{l} for p=1..3, l=6..17 (model layer index), then coda.{18..23};
           each is a partial sum within a 6-layer attention-residual block (not a full residual stream)

Output: <dir>/activations/{mean.npy, last.npy, sites.json, meta.json}; meta.json is written
last, so a directory with meta.json is complete.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from models import INKLING, NUM_STEPS, LoopedLM

log = logging.getLogger(__name__)


class SiteRecorder:
    """Forward hooks that reduce each block output to (mean over response, last response token)."""

    def __init__(self, modules: list[torch.nn.Module]):
        self.resp_mask: torch.Tensor | None = None   # [B, T] float, 1 on response tokens
        self.last_idx: torch.Tensor | None = None    # [B] index of last response token
        self.means: list[torch.Tensor] = []
        self.lasts: list[torch.Tensor] = []
        self.handles = [m.register_forward_hook(self._hook) for m in modules]

    def _hook(self, module, inputs, output):
        if self.resp_mask is None:                    # hooks are idle outside extraction (e.g. generation)
            return
        h = output[0] if isinstance(output, tuple) else output       # [B, T, D]
        m = self.resp_mask.to(h.dtype).unsqueeze(-1)
        denom = self.resp_mask.sum(1).clamp(min=1).unsqueeze(-1).float()
        self.means.append(((h * m).float().sum(1) / denom).half().cpu())
        self.lasts.append(h[torch.arange(h.shape[0], device=h.device), self.last_idx].half().cpu())


def site_layout(lm: LoopedLM) -> tuple[list[torch.nn.Module], list[str]]:
    """Modules to hook and the site names in the order their hooks fire."""
    if lm.name in NUM_STEPS:                       # Huginn-style: prelude / recurrent core / coda
        t = lm.model.transformer
        modules = list(t.prelude) + list(t.core_block) + list(t.coda)
        names = [f"prelude.{i}" for i in range(len(t.prelude))]
        names += [f"core.step{s}.layer{l}" for s in range(1, NUM_STEPS[lm.name] + 1)
                  for l in range(len(t.core_block))]
        names += [f"coda.{i}" for i in range(len(t.coda))]
    elif lm.name in INKLING:
        c = lm.model.config.text_config
        a, b = c.loop_layer_index_start, c.loop_layer_index_end
        modules = list(lm.layers)
        names = [f"prelude.{l}" for l in range(a)]
        names += [f"loop{p}.layer{l}" for p in range(1, lm.n_loops + 1) for l in range(a, b)]
        names += [f"coda.{l}" for l in range(b, len(modules))]
    else:
        modules = list(lm.model.model.layers[: lm.model.config.num_hidden_layers])
        names = [f"loop{u}.layer{l}" for u in range(1, lm.model.config.total_ut_steps + 1)
                 for l in range(len(modules))]
    return modules, names


class ActivationCacher:
    def __init__(self, lm: LoopedLM, batch_size: int = 8, seed: int = 0):
        self.lm, self.batch_size, self.seed = lm, batch_size, seed
        modules, self.names = site_layout(lm)
        self.rec = SiteRecorder(modules)
        self.d_model = lm.d_model

    @torch.no_grad()
    def batch(self, seqs: list[list[int]], spans: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        """Pad, run one forward pass, return (mean, last) arrays of shape [B, n_sites, D]."""
        lm, rec = self.lm, self.rec
        input_ids, attn, offs = lm.pad(seqs)
        resp_mask = torch.zeros_like(input_ids, dtype=torch.float32)
        last_idx = torch.zeros(len(seqs), dtype=torch.long, device=input_ids.device)
        for r, (seq, (s, e), off) in enumerate(zip(seqs, spans, offs)):
            if e > s:
                resp_mask[r, off + s: off + e] = 1
                last_idx[r] = off + e - 1
            else:                                         # empty response: fall back to last prompt token
                last_idx[r] = off + len(seq) - 1
        rec.resp_mask, rec.last_idx, rec.means, rec.lasts = resp_mask, last_idx, [], []
        try:
            lm.forward(input_ids, attn)
        finally:
            rec.resp_mask = None
        assert len(rec.means) == len(self.names), (len(rec.means), len(self.names))
        return torch.stack(rec.means, 1).numpy(), torch.stack(rec.lasts, 1).numpy()

    def encode(self, rows: list[dict]) -> tuple[list[list[int]], list[tuple[int, int]]]:
        """Neutral prompt + teacher-forced response, and the response's [start, end) span."""
        tok = self.lm.tokenizer
        seqs, spans = [], []
        for r in rows:
            p = tok.encode(self.lm.format_prompt(r["question"], None), add_special_tokens=False)
            resp = tok.encode(r["response"], add_special_tokens=False)
            seqs.append(p + resp)
            spans.append((len(p), len(p) + len(resp)))
        return seqs, spans

    def cache(self, rows: list[dict], stage_dir: Path):
        out_dir = stage_dir / "activations"
        if (out_dir / "meta.json").exists():
            return
        out_dir.mkdir(exist_ok=True)
        seqs, spans = self.encode(rows)
        shape = (len(rows), len(self.names), self.d_model)
        mean_mm = np.lib.format.open_memmap(out_dir / "mean.npy.tmp", mode="w+", dtype=np.float16, shape=shape)
        last_mm = np.lib.format.open_memmap(out_dir / "last.npy.tmp", mode="w+", dtype=np.float16, shape=shape)

        order = sorted(range(len(rows)), key=lambda i: len(seqs[i]))
        for b, j in enumerate(tqdm(range(0, len(order), self.batch_size),
                                   desc=f"activations {stage_dir}", mininterval=30)):
            idx = order[j:j + self.batch_size]
            torch.manual_seed(self.seed + b)              # Huginn's latent-state init is random
            means, lasts = self.batch([seqs[i] for i in idx], [spans[i] for i in idx])
            for r, i in enumerate(idx):
                mean_mm[i] = means[r]
                last_mm[i] = lasts[r]

        mean_mm.flush(); last_mm.flush()
        del mean_mm, last_mm
        os.replace(out_dir / "mean.npy.tmp", out_dir / "mean.npy")
        os.replace(out_dir / "last.npy.tmp", out_dir / "last.npy")
        json.dump(self.names, open(out_dir / "sites.json", "w"))
        json.dump({
            "model": self.lm.name, "shape": list(shape), "dtype": "float16",
            "rows": "row i = line i of ../generations.jsonl",
            "prompt": "neutral (question only, no system prompt), "
                      f"{'chat template' if self.lm.tokenizer.chat_template else 'plain User/Assistant text'}, "
                      "response teacher-forced",
            "site_output": "block output (residual stream after the block)",
            "reductions": {"mean.npy": "mean over response tokens", "last.npy": "last response token"},
            "n_response_tokens": [e - s for s, e in spans],
            "huginn_num_steps": NUM_STEPS.get(self.lm.name),
            "seed": self.seed, "batch_size": self.batch_size,
        }, open(out_dir / "meta.json", "w"), indent=2)
        log.info("activations %s %s", out_dir, shape)
