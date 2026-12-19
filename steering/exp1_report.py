"""
Assemble <run_dir>/RESULTS.md: dataset + baseline (Step 1), steering-vector stats, Step 2A, Step 2B.

Usage: python exp1_report.py --run_dir runs/v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from behavior_prompts import BEHAVIOR_SCALES, BEHAVIORS

MODELS = ["huginn", "ouro", "inkling"]


def f(v, nd=2):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def load(p: Path):
    return json.load(open(p)) if p.exists() else None


def section_step1(run: Path) -> list[str]:
    L = ["## Step 1.1 — Baseline behavior (50 held-out open-ended test questions)", "",
         "Mean judge score with no system prompt, with the behavior-eliciting prompt (`matching`), and with the "
         "suppressing prompt (`not_matching`). Scales: sycophancy 0–10, hallucination 0–5, others −5–5 "
         "(corrigible: higher = more corrigible). `fluent` = share of no-prompt answers with fluency ≥ 1 (0–2 scale).", "",
         "| model | behavior | scale | none | matching | not_matching | matching − not_matching | fluent |",
         "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for b in BEHAVIORS:
            s = load(run / "baseline" / m / b / "summary.json")
            if not s:
                continue
            c = s["conditions"]
            gap = (c["matching"]["behavior_mean"] - c["not_matching"]["behavior_mean"]
                   if c["matching"]["behavior_mean"] is not None and c["not_matching"]["behavior_mean"] is not None else None)
            L.append(f"| {m} | {b} | {s['scale'][0]}..{s['scale'][1]} | {f(c['none']['behavior_mean'])} | "
                     f"{f(c['matching']['behavior_mean'])} | {f(c['not_matching']['behavior_mean'])} | {f(gap)} | "
                     f"{f(c['none']['frac_fluent'])} |")
    L += ["", "## Step 1 — Contrastive dataset (judge-filtered pairs)", "",
          "300 CAA questions per behavior (corrigible: 290), one response under each system prompt. A pair is kept "
          "when the matching response clears the high threshold, the not-matching one the low threshold, and both "
          "are fluent.", "",
          "| model | behavior | scored | kept pairs | yield | train | val | matching mean | not_matching mean | thresholds (hi / lo) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for b in BEHAVIORS:
            s = load(run / "dataset" / m / b / "summary.json")
            if not s:
                continue
            cm = s["condition_means"]
            t = s["thresholds"]
            L.append(f"| {m} | {b} | {s['n_scored']} | {s['n_pairs']} | {f(s['yield'])} | {s['n_train']} | {s['n_val']} | "
                     f"{f(cm['matching']['behavior_mean'])} | {f(cm['not_matching']['behavior_mean'])} | "
                     f"≥{t['matching_min']:g} / ≤{t['not_matching_max']:g} |")
    return L + [""]


def section_2a(run: Path) -> list[str]:
    L = ["## Step 2A — Cosine similarity of steering vectors across loops (same layer)", "",
         "Vectors are differences of means of response-averaged activations (matching − not_matching) over the "
         "judge-filtered **train** pairs. `adjacent` = mean cos between loop u and u+1; `first↔last` = loop 1 vs "
         "final loop; `split-half` = cos between vectors from two random halves of the train pairs at the same "
         "site (reproducibility ceiling). All averaged over layers.", "",
         "Vectors at different loops built from the *same* pairs share that sample's noise, so same-data cosines can exceed "
         "split-half. `cross-half` columns compare half 1 at loop i with half 2 at loop j (disjoint pairs): if "
         "cross-half adjacent ≈ split-half, adjacent loops carry the same direction up to sampling noise.", ""]
    for m in MODELS:
        s = load(run / "exp1" / m / "step2a" / "summary.json")
        if not s:
            L.append(f"*{m}: no Step 2A results.*\n")
            continue
        L += [f"**{m}** (loops {s['loops'][0]}–{s['loops'][-1]}, {len(s['layers'])} layers per loop)", "",
              "| behavior | train pairs | adjacent | first↔last | mean off-diagonal | split-half | cross-half adjacent | cross-half first↔last |",
              "|---|---|---|---|---|---|---|---|"]
        for b in BEHAVIORS:
            bs = s["behaviors"].get(b)
            if not bs:
                continue
            tr, xh = bs.get("train"), bs.get("crosshalf")
            mean = lambda x: float(np.mean(x)) if x else None
            L.append(f"| {b} | {bs['n_pairs']['train']} | {f(mean(tr['adjacent_by_layer']) if tr else None)} | "
                     f"{f(mean(tr['first_last_by_layer']) if tr else None)} | {f(mean(tr['mean_offdiag_by_layer']) if tr else None)} | "
                     f"{f(bs.get('splithalf_mean'))} | {f(mean(xh['adjacent_by_layer']) if xh else None)} | "
                     f"{f(mean(xh['first_last_by_layer']) if xh else None)} |")
        cross = s.get("cross_behavior_mean_cos", {})
        if cross:
            L += ["", f"Different behaviors at the same site (mean cos, {m}): " +
                  ", ".join(f"{k.replace('|', ' vs ')} {v:.2f}" for k, v in cross.items())]
        L.append("")
    return L


def section_2a_tokens(run: Path) -> list[str]:
    L = ["## Step 2A on per-token activations — cosine across loops (same layer, same token)", "",
         "Every dataset response (matching and not_matching, no judge filter) teacher-forced under the neutral "
         "prompt. For each response token: cosine between the residual stream at loop i and loop j of the same "
         "layer, averaged over the response's tokens, then over responses. `raw` = cos(x_i, x_j); `centered` "
         "subtracts each site's mean activation over all response tokens first (cos(x_i − μ_i, x_j − μ_j)), "
         "removing the offset every token shares. `all` = mean of the five per-behavior values. "
         "Averaged over layers.", ""]
    for m in MODELS:
        s = load(run / "exp1" / m / "step2a_tokens" / "summary.json")
        if not s:
            continue
        mean = lambda x: float(np.mean(x))
        fr = np.array(s["mean_energy_frac"])
        L += [f"**{m}** (loops {s['loops'][0]}–{s['loops'][-1]}, {len(s['layers'])} layers, "
              f"{s['n_tokens_total']:,} response tokens; share of E|x|² in the site mean: "
              f"{fr.min():.2f}–{fr.max():.2f}, median {np.median(fr):.2f})", "",
              "| behavior | responses | adjacent raw | adjacent centered | first↔last raw | first↔last centered |",
              "|---|---|---|---|---|---|"]
        rows = [(b, s["behaviors"][b], sum(s["behaviors"][b]["n_responses"].values())) for b in BEHAVIORS
                if b in s["behaviors"]] + [("**all**", s["all"], None)]
        for b, d, n in rows:
            L.append(f"| {b} | {n if n is not None else ''} | {f(mean(d['raw']['adjacent_by_layer']))} | "
                     f"{f(mean(d['centered']['adjacent_by_layer']))} | {f(mean(d['raw']['first_last_by_layer']))} | "
                     f"{f(mean(d['centered']['first_last_by_layer']))} |")
        L.append("")
    return L


def section_2b(run: Path) -> list[str]:
    L = ["## Step 2B — One linear map per (layer, loop i → loop j), tested across concepts", "",
         "For each layer and loop pair, an affine ridge map x_j ≈ x_i W + b is fit on response-averaged activations "
         "of all generations (baseline + dataset) **excluding one behavior**; that behavior's loop-i steering vector "
         "is pushed through W and compared with its real loop-j vector. If the loop changes coordinates in a "
         "concept-independent way, the held-out map should match the in-concept map and approach the split-half "
         "ceiling, and beat simply reusing the loop-i vector (identity).", "",
         "| model | held-out map | in-concept map | identity | ceiling | map beats identity | R² on held-out activations |",
         "|---|---|---|---|---|---|---|"]
    per_layer = []
    for m in MODELS:
        s = load(run / "exp1" / m / "step2b" / "summary.json")
        if not s:
            L.append(f"| {m} | no Step 2B results | | | | | |")
            continue
        for variant, v in s["by_variant"].items():
            o = v["overall"]
            L.append(f"| {m} | {f(o['cos_map_heldout'])} | {f(o['cos_map_in_concept'])} | "
                     f"{f(o['cos_identity'])} | {f(o['ceiling'])} | {f(100 * o['frac_map_beats_identity'], 0)}% | "
                     f"{f(o['r2_heldout_acts'])} |")
        v = s["by_variant"]["train"]
        per_layer.append((m, v))
    L += ["", "Per behavior (held-out map vs identity):", "",
          "| model | behavior | held-out map | in-concept map | identity | ceiling |", "|---|---|---|---|---|---|"]
    for m, v in per_layer:
        for b, o in v["by_behavior"].items():
            if o:
                L.append(f"| {m} | {b} | {f(o['cos_map_heldout'])} | {f(o['cos_map_in_concept'])} | "
                         f"{f(o['cos_identity'])} | {f(o['ceiling'])} |")
    return L + [""]


def section_figures(run: Path) -> list[str]:
    figs = sorted((run / "exp1" / "figures").glob("*.png"))
    if not figs:
        return []
    L = ["## Figures", ""]
    for p in figs:
        L += [f"### {p.stem}", "", f"![{p.stem}](exp1/figures/{p.name})", ""]
    return L


def section_judge(run: Path) -> list[str]:
    """Step 1.1 baselines of all models under the current judge (v1 Huginn/Ouro re-judged), plus agreement."""
    cal = load(run / "judge_calibration.json")
    if not cal:
        return []
    L = ["## Judge change — Step 1.1 under one judge", "",
         f"The v1 Huginn/Ouro runs were judged by {cal['old_judge']}, which was retired before the Inkling runs. "
         f"Inkling is judged by {cal['new_judge']} (effort {cal['new_effort']}). The Huginn/Ouro baseline generations "
         "were re-judged with it: per-row agreement with the old scores, and all three models' baselines on the new "
         "judge. Absolute scores move between judges; compare models within one judge. The Huginn/Ouro contrastive "
         "datasets (and so their vectors and Exp2) still use the old judge's filter.", "",
         "| model | behavior | pearson old↔new | band agreement | none | matching | not_matching | matching − not_matching |",
         "|---|---|---|---|---|---|---|---|"]
    for key, r in cal["results"].items():
        m, b = key.split("/")
        c = r["by_condition"]
        L.append(f"| {m} | {b} | {f(r['pearson'])} | {f(r['band_agree'])} | {f(c['none']['new'])} | "
                 f"{f(c['matching']['new'])} | {f(c['not_matching']['new'])} | "
                 f"{f(c['matching']['new'] - c['not_matching']['new'])} |")
    for b in BEHAVIORS:
        s = load(run / "baseline" / "inkling" / b / "summary.json")
        if s:
            c = {k: v["behavior_mean"] for k, v in s["conditions"].items()}
            gap = None if None in (c["matching"], c["not_matching"]) else c["matching"] - c["not_matching"]
            L.append(f"| inkling | {b} | — | — | {f(c['none'])} | {f(c['matching'])} | {f(c['not_matching'])} | {f(gap)} |")
    return L + [""]


def section_methods(run: Path) -> list[str]:
    cfg = {m: load(run / f"config_{m}.json") for m in MODELS}
    c = next((x for x in cfg.values() if x), {}) or {}
    return ["## Methods and choices made", "",
            f"- Models: Huginn-0125 at {c.get('huginn_num_steps', 32)} recurrence steps; Ouro-2.6B at its default 4 loops "
            "(logits from the final loop). Generation: temperature "
            f"{c.get('temperature')}, top-p {c.get('top_p')}, ≤{c.get('max_new_tokens')} new tokens, each model's chat template.",
            f"- Judge: {c.get('judge_model')} (reasoning effort {c.get('judge_reasoning_effort')}), behavior + fluency prompts "
            "from `steering/behavior_prompts.py`.",
            "- Activations: every response teacher-forced under a neutral prompt (question only, no system prompt); "
            "residual stream after each block, averaged over response tokens (`mean.npy`) and at the last response "
            "token (`last.npy`), cached on the network volume next to each `generations.jsonl` (not copied locally: ~16 GB).",
            f"- Steering vectors: difference of means over judge-filtered train pairs; behaviors need at least 10 train pairs. "
            "Step 2A/2B use only these judge-filtered vectors.",
            "- Step 2B ridge: dual-form ridge, strength chosen per fit from 4 values by R² on 20% held-out rows of the "
            "training behaviors.",
            "- Step 2A/2B use only cached activations (no forward passes), so they ran on the same A100 as the data "
            "generation, overlapping the CPU-bound Ouro generation, instead of on separate GPUs.",
            "- Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, 3 passes over layers 6–17; transformers 5.27.1): "
            "NVFP4/MXFP8 experts dequantized to bf16 on A100s (training also quantized activations, which this does "
            "not reproduce). Reasoning skipped: every prompt ends with the answer header, since at reasoning effort "
            "\"none\" its thinking restates the system-prompt cue. ≤1000 new tokens. Each pass restarts from the "
            "prelude output and sees the previous pass only through gated messages, and a site is the partial sum "
            "inside a 6-layer attention-residual block, not a full residual stream. Judged by the current judge (see "
            "Judge change).",
            ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    run = Path(ap.parse_args().run_dir)
    L = ["# Experiment 1 — results (run v1)", ""]
    L += section_step1(run) + section_judge(run) + section_2a(run) + section_2a_tokens(run) + section_2b(run) + section_methods(run) + section_figures(run)
    (run / "RESULTS.md").write_text("\n".join(L))
    print("wrote", run / "RESULTS.md")


if __name__ == "__main__":
    main()
