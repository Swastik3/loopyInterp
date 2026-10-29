"""Shared command line for manifold collection and analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser(
        "collect", help="Collect one prepared dataset; never regenerate it."
    )
    collect.add_argument("--task", choices=("word-wrap", "weekdays"), required=True)
    collect.add_argument(
        "--model", choices=("ouro", "huginn", "standard"), required=True
    )
    collect.add_argument("--model-dir", type=Path, required=True)
    collect.add_argument("--dataset", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument(
        "--loops", type=int, help="Default: Ouro 4, Huginn 32, standard 1."
    )
    collect.add_argument(
        "--capture",
        choices=("loops", "blocks"),
        help="Default: weekdays blocks; word-wrap loops.",
    )
    collect.add_argument(
        "--layers-path", help="Standard-model block container, e.g. model.layers."
    )
    collect.add_argument("--device", default="cuda")
    collect.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    collect.add_argument("--max-tokens", type=int, default=512)
    collect.add_argument("--max-positions", type=int, default=64)
    collect.add_argument("--max-examples", type=int)
    collect.add_argument("--save-all-states", action="store_true")
    collect.add_argument("--seed", type=int, default=42)
    collect.add_argument("--test-fraction", type=float, default=0.25)
    collect.add_argument(
        "--min-lines", type=int, default=2, help="Word-wrap compact filter."
    )
    collect.add_argument(
        "--max-count", type=int, default=150, help="Word-wrap compact filter."
    )
    analyze = commands.add_parser(
        "analyze", help="Analyze saved summaries without loading a model."
    )
    analyze.add_argument("--run", type=Path, required=True)
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--rank", type=int, default=5)
    analyze.add_argument("--min-samples", type=int, default=2)
    analyze.add_argument("--min-lines", type=int, default=2)
    analyze.add_argument("--max-count", type=int, default=150)
    analyze.add_argument("--test-fraction", type=float, default=0.25)
    analyze.add_argument("--alpha", type=float, default=1.0)
    analyze.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.command == "collect":
        from .base import collect_examples
        from .tasks.weekdays import WeekdayTask
        from .tasks.word_wrap import WordWrapTask

        args.loops = (
            args.loops
            if args.loops is not None
            else {"ouro": 4, "huginn": 32, "standard": 1}[args.model]
        )
        args.capture = args.capture or (
            "blocks" if args.task == "weekdays" else "loops"
        )
        task = WeekdayTask() if args.task == "weekdays" else WordWrapTask()
        collect_examples(args, task)
    else:
        run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
        if run.get("task", "word-wrap") == "word-wrap":
            from .analyze import analyze as analyze_word_wrap

            args.min_count_samples = args.min_samples
            analyze_word_wrap(args)
        else:
            from .analysis import analyze as analyze_conditions

            analyze_conditions(args)


if __name__ == "__main__":
    main()
