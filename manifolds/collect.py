"""Teacher-force wrapped prose and save count summaries or all sampled states."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm
import torch

from .data import annotate_tokens
from .io import write_json
from .models import LoopCapture, forward_model, load_model
from .summaries import CountSummary, document_split


@contextmanager
def recording_run(path: Path, metadata: dict):
    """Only a clean finish commits a run as usable by the analysis stage."""
    write_json(path, metadata)
    try:
        yield
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        try:
            write_json(path, metadata)
        except OSError as metadata_error:
            print(f"Could not record run failure: {metadata_error}", file=sys.stderr)
        raise
    else:
        metadata["status"] = "complete"
        write_json(path, metadata)


def newline_token_ids(tokenizer, vocabulary_size: int) -> list[int]:
    """Include every token whose decoded continuation starts with a line feed.

    This measures a newline-starting token event, rather than just the probability
    of one particular token ID. Merged newline-plus-text tokens count as newlines.
    """
    special_ids = set(tokenizer.all_special_ids)
    return [
        token_id
        for token_id in range(min(len(tokenizer), vocabulary_size))
        if token_id not in special_ids
        and tokenizer.decode([token_id], clean_up_tokenization_spaces=False).startswith(
            "\n"
        )
    ]


def token_behavior(
    logits: torch.Tensor, newline_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce logits in chunks so float32 normalization does not double peak memory."""
    if not newline_ids:
        raise ValueError("Tokenizer has no newline-starting tokens.")
    log_probabilities, predictions = [], []
    newline_index = torch.tensor(newline_ids, device=logits.device)
    for chunk in logits[0].split(64):
        values = chunk.float()
        if not torch.isfinite(values).all():
            raise ValueError(
                "Model produced non-finite logits; no behavioral metrics can be recorded."
            )
        log_probability = torch.logsumexp(values.index_select(-1, newline_index), -1)
        log_probability -= torch.logsumexp(values, -1)
        log_probabilities.append(log_probability.cpu().numpy())
        predictions.append(torch.isin(values.argmax(-1), newline_index).cpu().numpy())
    return np.concatenate(log_probabilities), np.concatenate(predictions)


def choose_positions(annotations: list[dict], maximum: int, seed: int) -> list[int]:
    """Sample token endpoints without using their count or newline target labels."""
    candidates = [
        row["token_index"] for row in annotations if row["valid_for_geometry"]
    ]
    if len(candidates) > maximum:
        candidates = random.Random(seed).sample(candidates, maximum)
    return sorted(candidates)


def read_examples(path: Path, maximum: int | None) -> list[dict]:
    examples = []
    identifiers = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not all(
                key in row for key in ("example_id", "document_id", "width", "text")
            ):
                raise ValueError(
                    f"Dataset line {line_number} is missing required fields."
                )
            if row["example_id"] in identifiers:
                raise ValueError(f"Duplicate example_id: {row['example_id']}")
            identifiers.add(row["example_id"])
            examples.append(row)
    if maximum is not None:
        examples = examples[:maximum]
    if not examples:
        raise ValueError("Dataset contains no examples.")
    return examples


def collect(args: argparse.Namespace) -> None:
    if args.loops < 1 or args.max_positions < 1 or args.max_tokens < 2:
        raise ValueError(
            "Loop, position, and token limits must be positive (tokens >= 2)."
        )
    if args.max_examples is not None and args.max_examples < 1:
        raise ValueError("--max-examples must be positive.")
    examples = read_examples(args.dataset, args.max_examples)
    save_all_states = getattr(args, "save_all_states", False)
    compact_settings = {
        "min_lines": getattr(args, "min_lines", 2),
        "max_count": getattr(args, "max_count", 150),
        "test_fraction": getattr(args, "test_fraction", 0.25),
        "seed": args.seed,
    }
    summary = None
    compact_split = None
    if not save_all_states:
        if compact_settings["min_lines"] < 0 or compact_settings["max_count"] < 1:
            raise ValueError(
                "--min-lines must be nonnegative and --max-count positive."
            )
        documents = [example["document_id"] for example in examples]
        train, test = document_split(
            documents, args.seed, compact_settings["test_fraction"]
        )
        compact_split = {
            "train_documents": sorted(
                {doc for doc, keep in zip(documents, train) if keep}
            ),
            "test_documents": sorted(
                {doc for doc, keep in zip(documents, test) if keep}
            ),
        }
        summary = CountSummary(
            set(compact_split["train_documents"]),
            compact_settings["min_lines"],
            compact_settings["max_count"],
        )
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tokenizer, provenance = load_model(
        args.model, args.model_dir, args.device, args.dtype
    )
    if args.model == "ouro" and args.loops > model.config.total_ut_steps:
        print(
            "Warning: requested Ouro depth exceeds its trained loop count; this is an extrapolation."
        )
    maximum_context = getattr(model.config, "block_size", None)
    if maximum_context is None:
        maximum_context = getattr(
            model.config, "max_position_embeddings", args.max_tokens
        )
    vocabulary_size = model.config.vocab_size
    newline_ids = newline_token_ids(tokenizer, vocabulary_size)
    args.output.mkdir(parents=True)
    run_metadata = {
        "schema_version": 2,
        "storage_mode": "all_states" if save_all_states else "compact",
        "status": "collecting",
        "model": args.model,
        "model_provenance": provenance,
        "loops": args.loops,
        "seed": args.seed,
        "dtype": args.dtype,
        "device": args.device,
        "max_tokens": args.max_tokens,
        "max_positions": args.max_positions,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "example_count": len(examples),
        "newline_token_ids": newline_ids,
        "capture_point": "last shared block output, before any outer loop-boundary normalization",
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "numpy")
        },
    }
    if summary is not None:
        run_metadata["compact_settings"] = compact_settings
        run_metadata["compact_split"] = compact_split
    metadata_path = args.output / "run.json"
    input_device = next(model.parameters()).device
    with (
        recording_run(metadata_path, run_metadata),
        (args.output / "index.jsonl").open("w", encoding="utf-8") as index,
    ):
        for example_number, example in enumerate(
            tqdm(examples, desc="Collecting states", unit="example", dynamic_ncols=True)
        ):
            encoded = tokenizer(
                example["text"],
                return_tensors="pt",
                return_offsets_mapping=True,
                add_special_tokens=False,
                truncation=False,
            )
            input_ids = encoded["input_ids"].to(input_device)
            token_count = input_ids.shape[1]
            if not 2 <= token_count <= min(args.max_tokens, maximum_context):
                raise ValueError(
                    f"{example['example_id']} has {token_count} tokens; allowed range is "
                    f"2..{min(args.max_tokens, maximum_context)}. Shorten the corpus or raise --max-tokens."
                )
            offsets = encoded["offset_mapping"][0].tolist()
            annotations = annotate_tokens(example["text"], offsets, example["width"])
            # The final input token has no observed continuation target.
            for row in annotations:
                if row["token_index"] == token_count - 1:
                    row["valid_for_geometry"] = False
            positions = choose_positions(
                annotations, args.max_positions, args.seed + example_number
            )
            if not positions:
                raise ValueError(
                    f"{example['example_id']} has no usable token endpoints."
                )
            # Huginn initializes recurrent states randomly. A per-example seed makes
            # reruns reproducible without resetting noise at each loop.
            torch.manual_seed(args.seed + example_number)
            with (
                torch.inference_mode(),
                LoopCapture(model, args.model, args.loops, positions) as capture,
            ):
                outputs = forward_model(model, args.model, input_ids, args.loops)
            log_probability, predicts_newline = token_behavior(
                outputs.logits, newline_ids
            )
            states = np.stack([state.numpy() for state in capture.states])
            if not np.isfinite(states).all():
                raise ValueError("Model produced non-finite residual states.")
            shard_name = None
            if save_all_states:
                # NPY permits loop slices to be memory-mapped during analysis.
                shard_name = f"example_{example_number:06d}.npy"
                np.save(args.output / shard_name, states, allow_pickle=False)
            selected_rows = []
            token_in_line = 0
            for row in annotations:
                if row["contains_newline"]:
                    token_in_line = int(row["char_count"] > 0)
                else:
                    token_in_line += 1
                row["tokens_in_line"] = token_in_line
                if row["token_index"] in positions:
                    selected_rows.append(row)
            if summary is not None:
                summary.update(example["document_id"], selected_rows, states)
            behavior = []
            for row in annotations[:-1]:
                if row["valid_for_geometry"] and row["at_word_end"]:
                    behavior.append(
                        {
                            **row,
                            "log_p_newline": float(log_probability[row["token_index"]]),
                            "predicts_newline": bool(
                                predicts_newline[row["token_index"]]
                            ),
                        }
                    )
            index.write(
                json.dumps(
                    {
                        "example_id": example["example_id"],
                        "document_id": example["document_id"],
                        "width": example["width"],
                        "shard": shard_name,
                        "positions": selected_rows,
                        "behavior": behavior,
                    }
                )
                + "\n"
            )
            index.flush()
            del outputs, states
        if summary is not None:
            summary.save(args.output / "count_summary.npz")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model", choices=("ouro", "huginn"), required=True)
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
    return result


if __name__ == "__main__":
    collect(parser().parse_args())
