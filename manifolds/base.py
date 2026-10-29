"""Shared collection engine for task-specific manifold experiments.

A task supplies examples, capture positions, labels, and a behavior measurement.
This module owns model execution, depth capture, progress, provenance, and output
handling. Adding a task does not require another inference loop.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
from typing import Protocol

import numpy as np
import torch
from tqdm.auto import tqdm

from .io import write_json
from .models import DepthCapture, forward_model, load_model


@dataclass
class PreparedExample:
    input_ids: torch.Tensor
    positions: list[int]
    rows: list[dict]
    annotations: list[dict] = field(default_factory=list)


class Task(Protocol):
    """Small adapter contract; task implementations live in manifolds/tasks/."""

    name: str
    summary: object | None
    summary_filename: str

    def read_examples(self, path: Path, maximum: int | None) -> list[dict]: ...
    def configure(self, examples: list[dict], args: argparse.Namespace) -> dict: ...
    def bind(self, model, tokenizer) -> dict: ...
    def prepare(
        self, example: dict, tokenizer, number: int, args
    ) -> PreparedExample: ...
    def measure(
        self, example: dict, prepared: PreparedExample, outputs, runtime
    ) -> object: ...
    def index_fields(self, example: dict) -> dict: ...


@contextmanager
def recording_run(path: Path, metadata: dict):
    """Commit a completed run only after every artifact is written successfully."""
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


@dataclass
class ModelRun:
    model: object
    tokenizer: object
    model_name: str
    loops: int
    seed: int
    context_limit: int | None = None

    def score_candidates(
        self, text: str, input_ids, logits, candidates: list[str]
    ) -> dict:
        """Score complete candidate continuations, including multi-token names.

        All first tokens reuse the captured forward. Later tokens use one forward
        for each distinct continuation prefix, after capture hooks are removed.
        Huginn recomputes its initialization at each prefix length with seed
        ``seed + generated_tokens``. This defines a consistent conditional score
        for each prefix without assuming equal initialization across lengths.
        Scores are final-depth likelihoods, never intermediate-layer logit lenses.
        """
        prefix = input_ids[0].tolist()
        continuations = []
        for candidate in candidates:
            complete = self.tokenizer(text + " " + candidate, add_special_tokens=False)[
                "input_ids"
            ]
            if complete[: len(prefix)] != prefix or len(complete) <= len(prefix):
                raise ValueError("Candidate tokenization changed the prompt prefix.")
            continuations.append(complete[len(prefix) :])
        values = logits[0, -1].float()
        if not torch.isfinite(values).all():
            raise ValueError("Model produced non-finite answer logits.")
        first_log_probs = values.log_softmax(-1)
        scores = []
        prefix_log_probs: dict[tuple[int, ...], torch.Tensor] = {}
        for suffix in continuations:
            score = float(first_log_probs[suffix[0]].item())
            for step in range(1, len(suffix)):
                continuation_prefix = tuple(suffix[:step])
                if continuation_prefix not in prefix_log_probs:
                    token_ids = prefix + list(continuation_prefix)
                    if (
                        self.context_limit is not None
                        and len(token_ids) > self.context_limit
                    ):
                        raise ValueError(
                            "A candidate continuation exceeds the model's context limit."
                        )
                    # Equal continuation prefixes always receive one shared
                    # distribution, including for stochastic recurrent models.
                    torch.manual_seed(self.seed + step)
                    ids = torch.tensor([token_ids], device=input_ids.device)
                    with torch.inference_mode():
                        completed = forward_model(
                            self.model, self.model_name, ids, self.loops
                        )
                    selected = completed.logits[0, -1].float()
                    if not torch.isfinite(selected).all():
                        raise ValueError("Model produced non-finite candidate logits.")
                    prefix_log_probs[continuation_prefix] = selected.log_softmax(
                        -1
                    ).cpu()
                    del completed
                score += float(
                    prefix_log_probs[continuation_prefix][suffix[step]].item()
                )
            scores.append(score)
        probabilities = torch.tensor(scores, dtype=torch.float64).softmax(0).tolist()
        return {
            "candidate_log_probabilities": scores,
            "candidate_probabilities": probabilities,
            "predicted_candidate_index": int(np.argmax(scores)),
            "greedy_token_id": int(values.argmax().item()),
            "candidate_token_ids": continuations,
            "all_candidates_single_token": all(
                len(tokens) == 1 for tokens in continuations
            ),
            "score_method": "full-continuation log probability; conditional normalization over candidates",
            "continuation_seed_rule": "example seed + number of generated prefix tokens",
        }


def collect_examples(
    args: argparse.Namespace, task: Task, *, loader=load_model
) -> None:
    """Run a task with compact statistics by default and optional raw shards."""
    if args.loops < 1 or args.max_tokens < 2 or args.max_positions < 1:
        raise ValueError(
            "Loops and positions must be positive; max tokens must be at least two."
        )
    if args.max_examples is not None and args.max_examples < 1:
        raise ValueError("--max-examples must be positive.")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    examples = task.read_examples(args.dataset, args.max_examples)
    metadata = task.configure(examples, args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tokenizer, provenance = loader(
        args.model, args.model_dir, args.device, args.dtype
    )
    metadata.update(task.bind(model, tokenizer))
    if args.model == "ouro" and args.loops > model.config.total_ut_steps:
        print(
            "Warning: requested Ouro depth exceeds its trained loop count; this is an extrapolation."
        )
    mode = getattr(args, "capture", "loops")
    layers_path = getattr(args, "layers_path", None)
    layout = DepthCapture(model, args.model, args.loops, [0], mode, layers_path)
    metadata.update(
        {
            "schema_version": 3,
            "task": task.name,
            "storage_mode": "all_states"
            if getattr(args, "save_all_states", False)
            else "compact",
            "status": "collecting",
            "model": args.model,
            "model_provenance": provenance,
            "loops": args.loops,
            "seed": args.seed,
            "dtype": args.dtype,
            "device": args.device,
            "max_tokens": args.max_tokens,
            "max_positions": args.max_positions,
            "capture_mode": mode,
            "depth_points": layout.depth_points,
            "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "example_count": len(examples),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "numpy")
            },
        }
    )
    maximum_context = getattr(model.config, "block_size", None) or getattr(
        model.config, "max_position_embeddings", args.max_tokens
    )
    device = next(model.parameters()).device
    args.output.mkdir(parents=True)
    with (
        recording_run(args.output / "run.json", metadata),
        (args.output / "index.jsonl").open("w", encoding="utf-8") as index,
    ):
        for number, example in enumerate(
            tqdm(
                examples,
                desc=f"Collecting {task.name}",
                unit="example",
                dynamic_ncols=True,
            )
        ):
            prepared = task.prepare(example, tokenizer, number, args)
            input_ids = prepared.input_ids.to(device)
            if not 2 <= input_ids.shape[1] <= min(args.max_tokens, maximum_context):
                raise ValueError(
                    f"{example['example_id']} has {input_ids.shape[1]} tokens; allowed range is 2..{min(args.max_tokens, maximum_context)}."
                )
            runtime = ModelRun(
                model,
                tokenizer,
                args.model,
                args.loops,
                args.seed + number,
                context_limit=min(args.max_tokens, maximum_context),
            )
            torch.manual_seed(runtime.seed)
            with (
                torch.inference_mode(),
                DepthCapture(
                    model, args.model, args.loops, prepared.positions, mode, layers_path
                ) as capture,
            ):
                outputs = forward_model(model, args.model, input_ids, args.loops)
            states = np.stack([state.numpy() for state in capture.states])
            if not np.isfinite(states).all():
                raise ValueError("Model produced non-finite residual states.")
            # Measurement may need teacher-forced candidate continuations; no
            # observation hooks remain installed during those extra forwards.
            prepared.input_ids = input_ids
            with torch.inference_mode():
                behavior = task.measure(example, prepared, outputs, runtime)
            shard_name = None
            if getattr(args, "save_all_states", False):
                shard_name = f"example_{number:06d}.npy"
                np.save(args.output / shard_name, states, allow_pickle=False)
            if task.summary is not None:
                task.summary.update(example, prepared.rows, states)
            index.write(
                json.dumps(
                    {
                        **task.index_fields(example),
                        "shard": shard_name,
                        "positions": prepared.rows,
                        "behavior": behavior,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
            index.flush()
            del outputs, states, capture
        if task.summary is not None:
            task.summary.save(args.output / task.summary_filename)
