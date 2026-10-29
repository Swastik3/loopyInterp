"""Word-wrap labels and newline behavior; inference is shared in base.py."""

from __future__ import annotations
import json
import random
from pathlib import Path
import numpy as np
import torch
from ..base import PreparedExample
from ..data import annotate_tokens
from ..summaries import CountSummary, document_split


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


class WordWrapSummary:
    """Adapt the existing count archive to the common collection interface."""

    def __init__(self, training_documents: set[str], min_lines: int, max_count: int):
        self.counts = CountSummary(training_documents, min_lines, max_count)

    def update(self, example: dict, rows: list[dict], states: np.ndarray) -> None:
        self.counts.update(example["document_id"], rows, states)

    def save(self, path: Path) -> None:
        self.counts.save(path)


class WordWrapTask:
    name = "word-wrap"
    summary_filename = "count_summary.npz"

    def read_examples(self, path, maximum):
        return read_examples(path, maximum)

    def configure(self, examples, args):
        self.summary = None
        metadata = {
            "capture_point": "last shared block output, before any outer loop-boundary normalization"
        }
        if args.model == "standard" or getattr(args, "capture", "loops") == "blocks":
            metadata["capture_point"] = (
                "each transformer block output, before any outer stack normalization"
            )
        if getattr(args, "save_all_states", False):
            return metadata
        settings = {
            "min_lines": getattr(args, "min_lines", 2),
            "max_count": getattr(args, "max_count", 150),
            "test_fraction": getattr(args, "test_fraction", 0.25),
            "seed": args.seed,
        }
        if settings["min_lines"] < 0 or settings["max_count"] < 1:
            raise ValueError(
                "--min-lines must be nonnegative and --max-count positive."
            )
        documents = [example["document_id"] for example in examples]
        train, test = document_split(documents, args.seed, settings["test_fraction"])
        split = {
            "train_documents": sorted(
                {doc for doc, keep in zip(documents, train) if keep}
            ),
            "test_documents": sorted(
                {doc for doc, keep in zip(documents, test) if keep}
            ),
        }
        self.summary = WordWrapSummary(
            set(split["train_documents"]), settings["min_lines"], settings["max_count"]
        )
        metadata.update(compact_settings=settings, compact_split=split)
        return metadata

    def bind(self, model, tokenizer):
        self.newline_ids = newline_token_ids(tokenizer, model.config.vocab_size)
        return {"newline_token_ids": self.newline_ids}

    def prepare(self, example, tokenizer, number, args):
        encoded = tokenizer(
            example["text"],
            return_tensors="pt",
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=False,
        )
        input_ids = encoded["input_ids"]
        if input_ids.shape[1] < 2:
            raise ValueError(f"{example['example_id']} has fewer than two tokens.")
        annotations = annotate_tokens(
            example["text"], encoded["offset_mapping"][0].tolist(), example["width"]
        )
        annotations[-1]["valid_for_geometry"] = False
        positions = choose_positions(
            annotations, args.max_positions, args.seed + number
        )
        if not positions:
            raise ValueError(f"{example['example_id']} has no usable token endpoints.")
        rows = []
        tokens_in_line = 0
        for row in annotations:
            tokens_in_line = (
                int(row["char_count"] > 0)
                if row["contains_newline"]
                else tokens_in_line + 1
            )
            row["tokens_in_line"] = tokens_in_line
            if row["token_index"] in positions:
                rows.append(row)
        return PreparedExample(input_ids, positions, rows, annotations)

    def measure(self, example, prepared, outputs, runtime):
        log_probability, prediction = token_behavior(outputs.logits, self.newline_ids)
        return [
            {
                **row,
                "log_p_newline": float(log_probability[row["token_index"]]),
                "predicts_newline": bool(prediction[row["token_index"]]),
            }
            for row in prepared.annotations[:-1]
            if row["valid_for_geometry"] and row["at_word_end"]
        ]

    def index_fields(self, example):
        return {key: example[key] for key in ("example_id", "document_id", "width")}
