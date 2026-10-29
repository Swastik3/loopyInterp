"""Generate controlled, zero-shot weekday arithmetic prompts without downloads.

The reference dataset is the 49-question construction in Wurgaft et al.,
Appendix A.1, Table 1: seven starting weekdays crossed with offsets one through
seven. The extended preset enumerates offsets zero through thirteen in three
templates, yielding 294 balanced examples. It is an extension, not an exact
replication of the paper's dataset. Engels et al. also generated their weekday
arithmetic questions procedurally; neither construction requires a text corpus.

Sources:
https://arxiv.org/html/2605.05115v1#A1
https://github.com/goodfire-ai/causalab/tree/manifold_steering
https://github.com/JoshEngels/MultiDimensionalFeatures/blob/main/intervention/days_of_week_task.py

Only prompt text goes to the model. Labels and circular coordinates are analysis
metadata. The final prompt token is the capture position; the expected answer
is never appended to it. Candidate scoring adds one space before each weekday.
Template variants share a group ID so an analysis split can keep them together.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any


WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
NUMBER_WORDS = ("one", "two", "three", "four", "five", "six", "seven")
SOURCE_URLS = (
    "https://arxiv.org/html/2605.05115v1#A1",
    "https://github.com/goodfire-ai/causalab/tree/manifold_steering",
    "https://github.com/JoshEngels/MultiDimensionalFeatures/blob/main/intervention/days_of_week_task.py",
)


def generate_examples(
    *, preset: str = "extended", max_offset: int | None = None, seed: int = 42
) -> list[dict[str, Any]]:
    """Enumerate every condition and shuffle order with an isolated RNG.

    Weekday indices use Monday=0 through Sunday=6. All template variants of the
    same (start day, offset) share one group ID. The seed changes order only;
    prompts, IDs, labels, and the complete set of conditions stay identical.
    """
    if preset not in {"reference", "extended"}:
        raise ValueError("preset must be 'reference' or 'extended'.")
    if max_offset is None:
        max_offset = 7 if preset == "reference" else 13
    if (
        isinstance(max_offset, bool)
        or not isinstance(max_offset, int)
        or max_offset < 0
    ):
        raise ValueError("max_offset must be a nonnegative integer.")
    if preset == "reference" and max_offset != 7:
        raise ValueError("The reference preset fixes offsets at one through seven.")

    examples = []
    first_offset = 1 if preset == "reference" else 0
    for start_day, weekday in enumerate(WEEKDAYS):
        for offset in range(first_offset, max_offset + 1):
            answer_day = (start_day + offset) % len(WEEKDAYS)
            unit = "day" if offset == 1 else "days"
            if preset == "reference":
                # Preserve the paper's literal template, including "one days".
                prompts = {
                    "reference": (
                        f"Q: What day is {NUMBER_WORDS[offset - 1]} days after {weekday}?\nA:"
                    )
                }
            else:
                prompts = {
                    "after": f"Question: What day is {offset} {unit} after {weekday}?\nAnswer:",
                    "advance": (
                        f"Question: Starting on {weekday}, advance {offset} {unit}. "
                        "What day do you reach?\nAnswer:"
                    ),
                    "today": (
                        f"Question: Today is {weekday}. What day will it be "
                        f"in {offset} {unit}?\nAnswer:"
                    ),
                }
            angle = math.tau * answer_day / len(WEEKDAYS)
            group_id = f"weekday:{start_day}:{offset}"
            for template_id, text in prompts.items():
                examples.append(
                    {
                        "example_id": f"{group_id}:{template_id}",
                        "group_id": group_id,
                        "text": text,
                        "answer": WEEKDAYS[answer_day],
                        "candidates": list(WEEKDAYS),
                        "template_id": template_id,
                        "latents": {
                            "start_day": start_day,
                            "offset": offset,
                            "offset_mod7": offset % len(WEEKDAYS),
                            "answer_day": answer_day,
                        },
                        "targets": {
                            "answer_cos": math.cos(angle),
                            "answer_sin": math.sin(angle),
                        },
                    }
                )
    random.Random(seed).shuffle(examples)
    return examples


def _write_atomic(path: Path, contents: str) -> None:
    """Write a complete UTF-8 file and refuse to replace an existing dataset."""
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}.")
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}.")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_dataset(
    output: Path,
    *,
    preset: str = "extended",
    max_offset: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Save reusable JSONL and a sidecar recording its exact construction."""
    metadata_path = output.with_suffix(".metadata.json")
    if metadata_path == output:
        raise ValueError("The output must use a dataset suffix such as .jsonl.")
    for path in (output, metadata_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}.")
    examples = generate_examples(preset=preset, max_offset=max_offset, seed=seed)
    contents = "".join(json.dumps(row, allow_nan=False) + "\n" for row in examples)
    metadata = {
        "schema_version": 1,
        "task": "weekday_arithmetic",
        "preset": preset,
        "seed": seed,
        "offset_min": min(row["latents"]["offset"] for row in examples),
        "offset_max": max(row["latents"]["offset"] for row in examples),
        "num_examples": len(examples),
        "num_groups": len({row["group_id"] for row in examples}),
        "answer_counts": dict(
            sorted(Counter(row["answer"] for row in examples).items())
        ),
        "weekdays": list(WEEKDAYS),
        "capture_position": "last prompt token before the answer",
        "candidate_prefix": " ",
        "dataset_sha256": hashlib.sha256(contents.encode("utf-8")).hexdigest(),
        "sources": list(SOURCE_URLS),
        "relationship_to_reference": (
            "Paper's 49-question prompt construction."
            if preset == "reference"
            else "Balanced extension with offsets 0..max_offset and three prompt templates."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Commit the data last, so its presence implies that metadata was written.
    _write_atomic(metadata_path, json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    try:
        _write_atomic(output, contents)
    except BaseException:
        metadata_path.unlink(missing_ok=True)
        raise
    return metadata


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--output", type=Path, required=True, help="New reusable JSONL dataset."
    )
    result.add_argument(
        "--preset", choices=("reference", "extended"), default="extended"
    )
    result.add_argument(
        "--max-offset",
        type=int,
        help="Maximum inclusive offset; default 13 for extended, fixed at 7 for reference.",
    )
    result.add_argument(
        "--seed", type=int, default=42, help="Shuffle order; does not subsample."
    )
    return result


if __name__ == "__main__":
    args = parser().parse_args()
    info = write_dataset(
        args.output, preset=args.preset, max_offset=args.max_offset, seed=args.seed
    )
    print(f"Saved {info['num_examples']} weekday examples to {args.output}")
