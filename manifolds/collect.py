"""Collect word-wrap states or summaries with the shared manifold engine."""

from __future__ import annotations
import argparse
from pathlib import Path
import torch
from .base import collect_examples
from .base import recording_run as recording_run
from .models import load_model
from .tasks.word_wrap import WordWrapTask
from .tasks.word_wrap import choose_positions as choose_positions
from .tasks.word_wrap import newline_token_ids as newline_token_ids
from .tasks.word_wrap import read_examples as read_examples
from .tasks.word_wrap import token_behavior as token_behavior


def collect(args: argparse.Namespace) -> None:
    collect_examples(args, WordWrapTask(), loader=load_model)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--model", choices=("ouro", "huginn", "standard"), required=True
    )
    result.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="A snapshot created by download_models.sh.",
    )
    result.add_argument("--dataset", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument(
        "--loops",
        type=int,
        required=True,
        help="Ouro training depth: 4; Huginn default: 32.",
    )
    result.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    result.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    result.add_argument("--max-tokens", type=int, default=512)
    result.add_argument("--max-positions", type=int, default=64)
    result.add_argument("--max-examples", type=int)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument(
        "--save-all-states",
        action="store_true",
        help="Save every sampled state for residual probes and individual trajectories. Default: compact count summaries only.",
    )
    result.add_argument(
        "--min-lines",
        type=int,
        default=2,
        help="Compact geometry filter; must match analysis.",
    )
    result.add_argument(
        "--max-count",
        type=int,
        default=150,
        help="Compact geometry filter; must match analysis.",
    )
    result.add_argument(
        "--test-fraction",
        type=float,
        default=0.25,
        help="Compact document split; must match analysis.",
    )
    result.add_argument("--capture", choices=("loops", "blocks"), default="loops")
    result.add_argument(
        "--layers-path",
        help="Standard transformer block container, if automatic discovery fails.",
    )
    return result


if __name__ == "__main__":
    collect(parser().parse_args())
