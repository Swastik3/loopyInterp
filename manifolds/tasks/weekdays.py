"""Weekday arithmetic adapter: labels and answers stay outside model input."""

from __future__ import annotations

import json
from pathlib import Path
import random

from ..base import PreparedExample
from ..moments import ConditionSummary
from .weekday_data import WEEKDAYS


class WeekdayTask:
    name = "weekdays"
    summary_filename = "condition_summary.npz"

    def read_examples(self, path: Path, maximum: int | None) -> list[dict]:
        examples, identifiers = [], set()
        with path.open(encoding="utf-8-sig") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                required = {
                    "example_id",
                    "group_id",
                    "text",
                    "answer",
                    "candidates",
                    "template_id",
                    "latents",
                }
                if not required <= row.keys():
                    raise ValueError(
                        f"Weekday dataset line {line_number} is missing required fields."
                    )
                latents = row["latents"]
                if any(
                    type(latents.get(key)) is not int
                    for key in ("start_day", "offset", "offset_mod7", "answer_day")
                ):
                    raise ValueError("Weekday latents must be integers.")
                if not 0 <= latents["start_day"] < 7 or latents["offset"] < 0:
                    raise ValueError("Invalid starting weekday or offset.")
                answer = (latents["start_day"] + latents["offset"]) % 7
                if (
                    latents["answer_day"] != answer
                    or latents["offset_mod7"] != latents["offset"] % 7
                ):
                    raise ValueError("Incorrect weekday arithmetic labels.")
                if row["answer"] != WEEKDAYS[answer] or row["candidates"] != list(
                    WEEKDAYS
                ):
                    raise ValueError(
                        "Weekday answer/candidate labels are inconsistent."
                    )
                if not isinstance(row["text"], str) or not row["text"].endswith(
                    ("\nAnswer:", "\nA:")
                ):
                    raise ValueError("Weekday prompts must end at the answer prefix.")
                if row["example_id"] in identifiers:
                    raise ValueError(f"Duplicate example_id: {row['example_id']}")
                identifiers.add(row["example_id"])
                examples.append(row)
        if maximum is not None:
            examples = examples[:maximum]
        if not examples:
            raise ValueError("Dataset contains no examples.")
        return examples

    def configure(self, examples, args):
        fraction = getattr(args, "test_fraction", 0.25)
        if not 0 < fraction < 1:
            raise ValueError("--test-fraction must be between zero and one.")
        conditions = {}
        pair_groups = {}
        for example in examples:
            pair = (example["latents"]["start_day"], example["latents"]["offset"])
            group = example["group_id"]
            if group in conditions and conditions[group] != pair:
                raise ValueError("A group_id refers to multiple arithmetic problems.")
            if pair in pair_groups and pair_groups[pair] != group:
                raise ValueError(
                    "Paraphrases of one arithmetic problem must share a group_id."
                )
            conditions[group] = pair
            pair_groups[pair] = group
        # Group all paraphrases of an arithmetic problem, stratified by answer.
        rng = random.Random(args.seed)
        self.fit_groups, self.held_out_groups = set(), set()
        minimum_offset = min(offset for _, offset in conditions.values())
        families = {}
        for group, (start, offset) in conditions.items():
            # Each complete diagonal contains every start, offset residue, and
            # answer once. Holding out diagonals preserves all three marginals.
            key = ((offset - minimum_offset) // 7, (offset - start) % 7)
            families.setdefault(key, []).append(group)
        balanced = len(families) >= 2 and all(
            len(groups) == 7
            and len({conditions[group][0] for group in groups}) == 7
            and len({conditions[group][1] % 7 for group in groups}) == 7
            and len({sum(conditions[group]) % 7 for group in groups}) == 7
            for groups in families.values()
        )
        if balanced:
            keys = sorted(families)
            rng.shuffle(keys)
            held_out_count = min(len(keys) - 1, max(1, round(len(keys) * fraction)))
            self.held_out_groups = {
                group for key in keys[:held_out_count] for group in families[key]
            }
            self.fit_groups = set(conditions) - self.held_out_groups
        else:
            for answer in range(7):
                groups = sorted(
                    group
                    for group, (start, offset) in conditions.items()
                    if (start + offset) % 7 == answer
                )
                if len(groups) < 2:
                    raise ValueError(
                        "Need at least two arithmetic groups per answer weekday. Use the complete default dataset or increase --max-offset."
                    )
                rng.shuffle(groups)
                held_out_count = min(
                    len(groups) - 1, max(1, round(len(groups) * fraction))
                )
                self.held_out_groups.update(groups[:held_out_count])
                self.fit_groups.update(groups[held_out_count:])
        self.condition_values = {
            name: list(range(7)) for name in ("answer_day", "start_day", "offset_mod7")
        }
        self.summary = ConditionSummary(self.condition_values, self.fit_groups)
        return {
            "split": {
                "seed": args.seed,
                "test_fraction": fraction,
                "strategy": "balanced_factorial_families"
                if balanced
                else "answer_stratified_groups",
                "fit_groups": sorted(self.fit_groups),
                "held_out_groups": sorted(self.held_out_groups),
            },
            "condition_values": self.condition_values,
            "condition_names": {
                "answer_day": list(WEEKDAYS),
                "start_day": list(WEEKDAYS),
                "offset_mod7": [str(i) for i in range(7)],
            },
            "cyclic_variables": list(self.condition_values),
            "capture_point": "last prompt token at the answer prefix, before any answer tokens",
            "behavior_depth": "final requested model depth only",
            "behavior_note": "Candidate accuracy is restricted to seven full weekday completions; it is not free-generation accuracy. Multi-token names use summed token log probabilities without length normalization.",
        }

    def bind(self, model, tokenizer):
        return {}

    def prepare(self, example, tokenizer, number, args):
        encoded = tokenizer(
            example["text"],
            return_tensors="pt",
            add_special_tokens=False,
            truncation=False,
        )
        position = encoded["input_ids"].shape[1] - 1
        rows = [
            {
                "token_index": position,
                "capture_token_id": int(encoded["input_ids"][0, position]),
                **example["latents"],
            }
        ]
        return PreparedExample(encoded["input_ids"], [position], rows)

    def measure(self, example, prepared, outputs, runtime):
        scores = runtime.score_candidates(
            example["text"], prepared.input_ids, outputs.logits, example["candidates"]
        )
        answer = example["latents"]["answer_day"]
        scores.update(
            {
                "predicted_answer": example["candidates"][
                    scores["predicted_candidate_index"]
                ],
                "candidate_correct": scores["predicted_candidate_index"] == answer,
                "true_candidate_probability": scores["candidate_probabilities"][answer],
                "greedy_next_token_correct": scores["greedy_token_id"]
                == scores["candidate_token_ids"][answer][0]
                if scores["all_candidates_single_token"]
                else None,
            }
        )
        return scores

    def index_fields(self, example):
        return {
            **{
                key: example[key]
                for key in (
                    "example_id",
                    "group_id",
                    "template_id",
                    "latents",
                    "answer",
                )
            },
            "partition": "fit"
            if example["group_id"] in self.fit_groups
            else "held_out",
        }
