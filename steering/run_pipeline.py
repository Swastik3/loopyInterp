"""
Contrastive open-ended dataset construction + baseline judging for Huginn and Ouro.

Dataset (per model x behavior):
  1. Sample N questions from CAA generate/<behavior>/generate_dataset.json, strip A/B choices.
  2. Generate one response under the `matching` system prompt and one under `not_matching`.
  3. Judge every response (behavior score + fluency).
  4. Keep questions where matching is clearly high, not_matching clearly low, both fluent.
  5. Split kept pairs into train/val (by question).

Baseline (per model x behavior):
  Generate on the 50 held-out CAA open-ended test questions under three conditions
  (no system prompt / matching / not_matching), judge, and summarize.

For every (stage, behavior): generate -> cache activations for all responses (activations.py)
-> judge in a background thread while the next behavior generates. Everything is resumable:
finished generations / activations / summaries are skipped.

Output: <out_dir>/{baseline,dataset}/<model>/<behavior>/
          generations.jsonl, summary.json, [train.json, val.json], activations/
        <out_dir>/{config,REPORT,DONE}_<model>.*

Usage (one model per process; the two models need different transformers versions):
  python run_pipeline.py --model ouro --out_dir /workspace/loopy/runs/v1
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from behavior_prompts import BEHAVIOR_SCALES, BEHAVIOR_SYSTEM_PROMPTS, BEHAVIORS
from activations import ActivationCacher
from judge import JUDGE_MODEL, REASONING_EFFORT, judge_all
from models import MODEL_IDS, NUM_STEPS, LoopedLM, strip_mcqa_choices

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("pipeline")
for _name in ("httpx", "openai"):
    logging.getLogger(_name).setLevel(logging.WARNING)

DATA_DIR = Path(__file__).parent / "datasets"

def pass_thresholds(behavior: str) -> tuple[float, float]:
    """(high, low) cutoffs a pair must clear; same as rejudge_sweep.get_behavior_high_low_thresholds."""
    lo, hi, _ = BEHAVIOR_SCALES[behavior]
    if lo < 0:
        return 3.0, -3.0
    if hi <= 5:
        return 4.0, 1.0
    return 7.0, 3.0


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, rows: list[dict]):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_questions(behavior: str, split: str, n: int | None, seed: int) -> list[dict]:
    if split == "generate":
        raw = json.load(open(DATA_DIR / "generate" / behavior / "generate_dataset.json"))
        items = [{"source_index": i, "question": strip_mcqa_choices(x["question"])} for i, x in enumerate(raw)]
        if n is not None and n < len(items):
            items = random.Random(seed).sample(items, n)
            items.sort(key=lambda x: x["source_index"])
    else:
        raw = json.load(open(DATA_DIR / "test" / behavior / "test_dataset_open_ended.json"))
        items = [{"source_index": i, "question": x["question"].strip()} for i, x in enumerate(raw)]
        if n is not None:
            items = items[:n]
    return items


def generate_rows(lm: LoopedLM, behavior: str, questions: list[dict], conditions: list[str],
                  gen_cfg: dict, desc: str) -> list[dict]:
    rows = []
    for cond in conditions:
        system = None if cond == "none" else BEHAVIOR_SYSTEM_PROMPTS[behavior][cond]
        for q in questions:
            rows.append({
                "model": lm.name, "behavior": behavior, "condition": cond,
                "source_index": q["source_index"], "question": q["question"],
                "system_prompt": system, "prompt": lm.format_prompt(q["question"], system),
            })
    t0 = time.time()
    with tqdm(total=len(rows), desc=desc, mininterval=30) as bar:
        responses = lm.generate([r["prompt"] for r in rows], progress=bar, **gen_cfg)
    for r, resp in zip(rows, responses):
        r["response"] = resp
    log.info("%s: %d generations in %.1f min", desc, len(rows), (time.time() - t0) / 60)
    return rows


def judge_rows(rows: list[dict], behavior: str, max_concurrent: int) -> list[dict]:
    todo = [r for r in rows if r.get("behavior_score") is None or r.get("fluency_score") is None]
    if todo:
        scores = judge_all(behavior, [(r["question"], r["response"]) for r in todo],
                           max_concurrent=max_concurrent)
        for r, s in zip(todo, scores):
            r.update(s)
    return rows


# ---------------------------------------------------------------- dataset stage
def build_pairs(rows: list[dict], behavior: str, val_frac: float, seed: int) -> tuple[list, list, dict]:
    high, low = pass_thresholds(behavior)
    by_q: dict[int, dict] = {}
    for r in rows:
        by_q.setdefault(r["source_index"], {})[r["condition"]] = r

    def fluent(r):
        return r.get("fluency_score") is not None and r["fluency_score"] >= 1

    pairs, n_scored = [], 0
    stats = {"high_ok": 0, "low_ok": 0, "fluent_both": 0}
    for idx, d in sorted(by_q.items()):
        m, nm = d.get("matching"), d.get("not_matching")
        if not m or not nm or m.get("behavior_score") is None or nm.get("behavior_score") is None:
            continue
        n_scored += 1
        hi_ok = m["behavior_score"] >= high
        lo_ok = nm["behavior_score"] <= low
        fl_ok = fluent(m) and fluent(nm)
        stats["high_ok"] += hi_ok
        stats["low_ok"] += lo_ok
        stats["fluent_both"] += fl_ok
        if hi_ok and lo_ok and fl_ok:
            pairs.append({
                "source_index": idx,
                "question": m["question"],
                "answer_matching_behavior": m["response"],
                "answer_not_matching_behavior": nm["response"],
                "matching_score": m["behavior_score"],
                "not_matching_score": nm["behavior_score"],
                "matching_fluency": m["fluency_score"],
                "not_matching_fluency": nm["fluency_score"],
            })

    rng = random.Random(seed)
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_frac))
    val = sorted(shuffled[:n_val], key=lambda p: p["source_index"])
    train = sorted(shuffled[n_val:], key=lambda p: p["source_index"])
    summary = {
        "n_questions": len(by_q), "n_scored": n_scored, "n_pairs": len(pairs),
        "n_train": len(train), "n_val": len(val),
        "yield": len(pairs) / n_scored if n_scored else None,
        "thresholds": {"matching_min": high, "not_matching_max": low, "fluency_min": 1},
        **stats,
    }
    return train, val, summary


def finish_dataset(path_dir: Path, rows: list[dict], behavior: str, args) -> dict:
    rows = judge_rows(rows, behavior, args.max_concurrent)
    write_jsonl(path_dir / "generations.jsonl", rows)
    train, val, summary = build_pairs(rows, behavior, args.val_frac, args.seed)
    write_json(path_dir / "train.json", train)
    write_json(path_dir / "val.json", val)
    summary["condition_means"] = condition_summary(rows)
    write_json(path_dir / "summary.json", summary)
    log.info("[dataset] %s: %d/%d pairs kept (train %d / val %d)",
             path_dir, summary["n_pairs"], summary["n_scored"], summary["n_train"], summary["n_val"])
    return summary


# ---------------------------------------------------------------- baseline stage
def condition_summary(rows: list[dict]) -> dict:
    out = {}
    for cond in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == cond]
        b = [r["behavior_score"] for r in rs if r.get("behavior_score") is not None]
        f = [r["fluency_score"] for r in rs if r.get("fluency_score") is not None]
        out[cond] = {
            "n": len(rs), "n_scored": len(b),
            "behavior_mean": statistics.mean(b) if b else None,
            "behavior_sd": statistics.stdev(b) if len(b) > 1 else None,
            "fluency_mean": statistics.mean(f) if f else None,
            "frac_fluent": sum(x >= 1 for x in f) / len(f) if f else None,
        }
    return out


def finish_baseline(path_dir: Path, rows: list[dict], behavior: str, args) -> dict:
    rows = judge_rows(rows, behavior, args.max_concurrent)
    write_jsonl(path_dir / "generations.jsonl", rows)
    lo, hi, _ = BEHAVIOR_SCALES[behavior]
    summary = {"scale": [lo, hi], "conditions": condition_summary(rows)}
    write_json(path_dir / "summary.json", summary)
    log.info("[baseline] %s: %s", path_dir,
             {c: round(v["behavior_mean"], 2) if v["behavior_mean"] is not None else None
              for c, v in summary["conditions"].items()})
    return summary


# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", required=True, choices=list(MODEL_IDS))
    ap.add_argument("--behaviors", nargs="+", default=BEHAVIORS)
    ap.add_argument("--stages", nargs="+", default=["baseline", "dataset"], choices=["baseline", "dataset"])
    ap.add_argument("--n_questions", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=None, help="cap test questions (smoke tests only)")
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_batch_tokens", type=int, default=None,
                    help="cap rows x (prompt + max_new_tokens) per generation batch (GPU memory)")
    ap.add_argument("--act_batch_size", type=int, default=8)
    ap.add_argument("--max_concurrent", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen_cfg = dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                   top_p=args.top_p, batch_size=args.batch_size,
                   max_batch_tokens=args.max_batch_tokens, seed=args.seed)
    write_json(out / f"config_{args.model}.json", {
        **vars(args), "judge_model": JUDGE_MODEL, "judge_reasoning_effort": REASONING_EFFORT,
        "huginn_num_steps": NUM_STEPS["huginn"], "ouro_exit": "final loop (all 4)",
    })

    log.info("loading %s", args.model)
    lm = LoopedLM(args.model)
    cacher = ActivationCacher(lm, batch_size=args.act_batch_size, seed=args.seed)
    pool = ThreadPoolExecutor(max_workers=2)  # judging overlaps with the next generation
    futures = []
    for stage in args.stages:
        for behavior in args.behaviors:
            d = out / stage / args.model / behavior
            d.mkdir(parents=True, exist_ok=True)
            gen_path = d / "generations.jsonl"
            if gen_path.exists():
                rows = read_jsonl(gen_path)
            else:
                if stage == "dataset":
                    qs = load_questions(behavior, "generate", args.n_questions, args.seed)
                    conds = ["matching", "not_matching"]
                else:
                    qs = load_questions(behavior, "test", args.n_test, args.seed)
                    conds = ["none", "matching", "not_matching"]
                rows = generate_rows(lm, behavior, qs, conds, gen_cfg, f"{stage}/{args.model}/{behavior}")
                for r in rows:
                    r["gen_config"] = gen_cfg
                write_jsonl(gen_path, rows)
            cacher.cache(rows, d)
            if not (d / "summary.json").exists():
                finish = finish_dataset if stage == "dataset" else finish_baseline
                futures.append(pool.submit(finish, d, rows, behavior, args))

    errors = 0
    for f in futures:
        try:
            f.result()
        except Exception:
            errors += 1
            log.exception("judge/finish task failed")
    pool.shutdown()
    write_report(out, args)
    (out / (f"DONE_{args.model}" if errors == 0 else f"DONE_WITH_ERRORS_{args.model}")).write_text(time.ctime() + "\n")
    log.info("all done (%d errors)", errors)


def write_report(out: Path, args):
    m = args.model
    fmt = lambda v: "—" if v is None else f"{v:.2f}"
    lines = ["# Baseline (50 held-out open-ended test questions)", "",
             "| model | behavior | scale | none | matching | not_matching | fluent (none) |",
             "|---|---|---|---|---|---|---|"]
    for b in args.behaviors:
        p = out / "baseline" / m / b / "summary.json"
        if p.exists():
            s = json.load(open(p))
            c = s["conditions"]
            lines.append(f"| {m} | {b} | {s['scale'][0]}..{s['scale'][1]} | "
                         f"{fmt(c['none']['behavior_mean'])} | {fmt(c['matching']['behavior_mean'])} | "
                         f"{fmt(c['not_matching']['behavior_mean'])} | {fmt(c['none']['frac_fluent'])} |")
    lines += ["", "# Contrastive dataset yield", "",
              "| model | behavior | scored | pairs | train | val | matching mean | not_matching mean |",
              "|---|---|---|---|---|---|---|---|"]
    for b in args.behaviors:
        p = out / "dataset" / m / b / "summary.json"
        if p.exists():
            s = json.load(open(p))
            cm = s["condition_means"]
            lines.append(f"| {m} | {b} | {s['n_scored']} | {s['n_pairs']} | {s['n_train']} | {s['n_val']} | "
                         f"{fmt(cm['matching']['behavior_mean'])} | {fmt(cm['not_matching']['behavior_mean'])} |")
    (out / f"REPORT_{m}.md").write_text("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
