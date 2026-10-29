"""Test held-out behavior after a targeted count-subspace ablation at one loop.

This removes the centered projection at word endpoints matching the analysis's
minimum context and maximum count.  Later positions and loops can inherit effects
from earlier edited positions.  It is a targeted ablation, not a causal proof that
the PCA directions exclusively encode counting.  Random controls match rank, not
removed activation magnitude; actual changes in activation norm are reported.
The analysis must include source-run provenance, and every evaluated document
must belong to its held-out split.  No subspace is fitted on intervention data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import torch


def validate_subspace(basis: np.ndarray, center: np.ndarray) -> None:
    """Reject malformed or nonorthonormal saved projection coordinates."""
    if basis.ndim != 2 or not 1 <= basis.shape[1] <= basis.shape[0]:
        raise ValueError("Subspace basis must have shape hidden_size by positive rank.")
    if center.shape != (basis.shape[0],):
        raise ValueError("Subspace center must match the hidden dimension.")
    if not np.isfinite(basis).all() or not np.isfinite(center).all():
        raise ValueError("Subspace coordinates must be finite.")
    gram = basis.astype(np.float64).T @ basis.astype(np.float64)
    if not np.allclose(gram, np.eye(basis.shape[1]), atol=1e-5, rtol=1e-5):
        raise ValueError("Subspace basis must have orthonormal columns.")


def random_orthonormal_basis(hidden_size: int, rank: int, seed: int) -> np.ndarray:
    """Sample an equal-rank, isotropic control without using held-out states."""
    if not 1 <= rank <= hidden_size:
        raise ValueError("Random subspace rank must be between one and hidden size.")
    values = np.random.default_rng(seed).standard_normal((hidden_size, rank))
    basis, _ = np.linalg.qr(values, mode="reduced")
    return basis.astype(np.float32)


def ablate_subspace(
    states: torch.Tensor,
    positions: Sequence[int],
    basis: torch.Tensor,
    center: torch.Tensor,
) -> torch.Tensor:
    """Return states with ``(x - center)`` projected off ``basis`` at positions.

    The input tensor is preserved.  Projection arithmetic uses at least float32,
    then returns the model's original dtype.  ``basis`` is assumed orthonormal;
    loaded arrays are checked once by :func:`validate_subspace`.
    """
    if states.ndim != 3 or basis.ndim != 2 or center.ndim != 1:
        raise ValueError(
            "Expected states [batch, tokens, hidden], basis [hidden, rank], center [hidden]."
        )
    if basis.shape[0] != states.shape[-1] or center.shape[0] != states.shape[-1]:
        raise ValueError(
            "Projection dimensions do not match the model's residual states."
        )
    if len(set(positions)) != len(positions) or any(
        position < 0 or position >= states.shape[1] for position in positions
    ):
        raise ValueError("Ablation positions must be unique valid token indices.")
    if not positions:
        return states.clone()
    arithmetic_dtype = torch.float64 if states.dtype == torch.float64 else torch.float32
    index = torch.tensor(positions, dtype=torch.long, device=states.device)
    selected = states.index_select(1, index).to(arithmetic_dtype)
    projection_basis = basis.to(device=states.device, dtype=arithmetic_dtype)
    projection_center = center.to(device=states.device, dtype=arithmetic_dtype)
    removed = ((selected - projection_center) @ projection_basis) @ projection_basis.T
    result = states.clone()
    result[:, index, :] = (selected - removed).to(states.dtype)
    return result


class SubspaceAblation:
    """A LoopCapture callback that edits exactly one 1-based loop boundary."""

    def __init__(
        self, loop: int, positions: Sequence[int], basis: np.ndarray, center: np.ndarray
    ):
        validate_subspace(basis, center)
        if loop < 1:
            raise ValueError("The intervention loop is 1-based and must be positive.")
        self.loop = loop
        self.positions = list(positions)
        self.basis = torch.from_numpy(basis)
        self.center = torch.from_numpy(center)
        self.calls = 0
        self.statistics: dict[str, Any] = {}

    def __call__(self, states: torch.Tensor, loop_index: int) -> torch.Tensor:
        # LoopCapture reports completed loop boundaries with 1-based indices.
        if loop_index != self.loop:
            return states
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError(
                "The target loop boundary was encountered more than once."
            )
        changed = ablate_subspace(states, self.positions, self.basis, self.center)
        original = states[:, self.positions, :].float()
        difference = original - changed[:, self.positions, :].float()
        removed_norm = torch.linalg.vector_norm(difference, dim=-1)
        original_norm = torch.linalg.vector_norm(original, dim=-1)
        relative_norm = removed_norm / original_norm.clamp_min(
            torch.finfo(torch.float32).eps
        )
        self.statistics = {
            "edited_vectors": int(removed_norm.numel()),
            "changed_vectors": int((removed_norm > 0).sum().item()),
            "removed_l2_mean": float(removed_norm.mean().item()),
            "removed_l2_max": float(removed_norm.max().item()),
            "removed_relative_l2_mean": float(relative_norm.mean().item()),
        }
        return changed


def validate_analysis(
    metrics: dict, args: argparse.Namespace, dataset_sha256: str
) -> dict:
    """Check data, training split, and run settings before loading a checkpoint."""
    run = metrics.get("source_run")
    if not isinstance(run, dict) or run.get("status") != "complete":
        raise ValueError(
            "Analysis lacks complete source_run provenance; rerun manifolds.analyze."
        )
    if metrics.get("model") != args.model or run.get("model") != args.model:
        raise ValueError("Requested model does not match the collection and analysis.")
    if run.get("dataset_sha256") != dataset_sha256:
        raise ValueError("Dataset SHA256 does not match the analysis source run.")
    required_settings = (
        "seed",
        "dtype",
        "device",
        "max_tokens",
        "example_count",
        "newline_token_ids",
        "capture_point",
    )
    if any(key not in run for key in required_settings):
        raise ValueError(
            "Source run is missing settings required to reproduce its forward passes."
        )
    expected_capture = (
        "last shared block output, before any outer loop-boundary normalization"
    )
    if run["capture_point"] != expected_capture:
        raise ValueError("Source run used a different residual capture point.")
    total_loops = run.get("loops")
    if not isinstance(total_loops, int) or not 1 <= args.loop <= total_loops:
        raise ValueError("--loop must name a 1-based loop present in the source run.")
    if args.loops is not None and args.loops != total_loops:
        raise ValueError("--loops must match the source collection's total loop count.")
    if args.dtype is not None and args.dtype != run.get("dtype"):
        raise ValueError("--dtype must match the source collection's dtype.")
    if len(metrics.get("loops", [])) != total_loops:
        raise ValueError("Analysis loop entries do not match its source collection.")
    split = metrics.get("split", {})
    training_documents = set(split.get("train_documents", []))
    test_documents = set(split.get("test_documents", []))
    if (
        not training_documents
        or not test_documents
        or training_documents & test_documents
    ):
        raise ValueError(
            "Analysis requires nonempty, disjoint training and held-out document IDs."
        )
    if not isinstance(run.get("model_provenance"), dict) or not run["model_provenance"]:
        raise ValueError("Source run has no checkpoint provenance.")
    if run["dtype"] not in {"float32", "float16", "bfloat16"}:
        raise ValueError("Source run has an unsupported dtype.")
    if (
        not isinstance(run["seed"], int)
        or not isinstance(run["max_tokens"], int)
        or run["max_tokens"] < 2
    ):
        raise ValueError(
            "Source run has invalid initialization or token-limit settings."
        )
    return run


def _aggregate_magnitude(rows: list[dict]) -> dict:
    vectors = sum(row["edited_vectors"] for row in rows)
    return {
        "edited_vectors": vectors,
        "changed_vectors": sum(row["changed_vectors"] for row in rows),
        "removed_l2_mean": sum(
            row["edited_vectors"] * row["removed_l2_mean"] for row in rows
        )
        / vectors,
        "removed_l2_max": max(row["removed_l2_max"] for row in rows),
        "removed_relative_l2_mean": sum(
            row["edited_vectors"] * row["removed_relative_l2_mean"] for row in rows
        )
        / vectors,
    }


def eligible_word_endpoints(
    annotations: list[dict], minimum_lines: int, maximum_count: int
) -> list[dict]:
    """Match the fitted analysis domain and omit the final, targetless token."""
    return [
        row
        for row in annotations[:-1]
        if row["valid_for_geometry"]
        and row["at_word_end"]
        and row["completed_lines"] >= minimum_lines
        and row["char_count"] <= maximum_count
    ]


def intervene(args: argparse.Namespace) -> None:
    from .analyze import behavior_summary
    from .collect import newline_token_ids, read_examples, token_behavior
    from .data import annotate_tokens
    from .io import write_json
    from .models import LoopCapture, forward_model, load_model

    if args.random_controls < 1 or args.max_examples < 1:
        raise ValueError("Random control count and maximum examples must be positive.")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    metrics_path = args.analysis / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    dataset_sha256 = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    run = validate_analysis(metrics, args, dataset_sha256)
    minimum_lines = metrics.get("settings", {}).get("min_lines", 2)
    maximum_count = metrics.get("settings", {}).get("max_count", 150)
    if (
        not isinstance(minimum_lines, int)
        or minimum_lines < 0
        or not isinstance(maximum_count, int)
        or maximum_count < 1
    ):
        raise ValueError(
            "Analysis has invalid minimum-context or maximum-count settings."
        )
    examples = read_examples(args.dataset, maximum=None)
    example_count = run.get("example_count", 0)
    if not isinstance(example_count, int) or not 1 <= example_count <= len(examples):
        raise ValueError(
            "Source collection example_count is incompatible with the dataset."
        )
    examples = examples[:example_count]
    split = metrics["split"]
    available_documents = {example["document_id"] for example in examples}
    if (
        not set(split["train_documents"] + split["test_documents"])
        <= available_documents
    ):
        raise ValueError(
            "Analysis split contains documents absent from its source collection."
        )
    test_documents = set(split["test_documents"])
    selected = [
        (number, example)
        for number, example in enumerate(examples)
        if example["document_id"] in test_documents
    ]
    if not selected:
        raise ValueError("There are no held-out examples to intervene on.")
    if len(selected) > args.max_examples:
        selected = sorted(
            random.Random(args.seed).sample(selected, args.max_examples),
            key=lambda pair: pair[0],
        )

    subspace_path = args.analysis / f"count_subspace_loop_{args.loop:03d}.npz"
    with np.load(subspace_path, allow_pickle=False) as saved:
        basis = saved["basis"].astype(np.float32)
        center = saved["center"].astype(np.float32)
    validate_subspace(basis, center)
    loop_metrics = metrics["loops"][args.loop - 1]
    if (
        loop_metrics.get("loop") != args.loop
        or loop_metrics.get("subspace_rank") != basis.shape[1]
    ):
        raise ValueError(
            "Saved subspace does not match the analysis loop/rank metadata."
        )
    conditions: dict[str, np.ndarray | None] = {
        "baseline": None,
        "count_subspace": basis,
    }
    for index in range(args.random_controls):
        conditions[f"random_{index + 1:03d}"] = random_orthonormal_basis(
            basis.shape[0], basis.shape[1], args.seed + index
        )

    dtype = args.dtype or run["dtype"]
    device = args.device or run["device"]
    model, tokenizer, provenance = load_model(args.model, args.model_dir, device, dtype)
    if provenance != run["model_provenance"]:
        raise ValueError(
            "Checkpoint provenance differs from the analysis source collection."
        )
    newline_ids = newline_token_ids(tokenizer, model.config.vocab_size)
    if newline_ids != run["newline_token_ids"]:
        raise ValueError("Tokenizer newline event differs from the source collection.")
    input_device = next(model.parameters()).device
    maximum_context = getattr(model.config, "block_size", None)
    if maximum_context is None:
        maximum_context = getattr(
            model.config, "max_position_embeddings", run["max_tokens"]
        )
    maximum_tokens = min(run["max_tokens"], maximum_context)
    all_behavior: dict[str, list[dict]] = {name: [] for name in conditions}
    all_magnitude: dict[str, list[dict]] = {name: [] for name in conditions}
    result = {
        "schema_version": 1,
        "status": "running",
        "model": args.model,
        "source_run": run,
        "analysis_metrics_sha256": hashlib.sha256(
            metrics_path.read_bytes()
        ).hexdigest(),
        "subspace_sha256": hashlib.sha256(subspace_path.read_bytes()).hexdigest(),
        "dataset_sha256": dataset_sha256,
        "model_provenance": provenance,
        "intervention_loop": args.loop,
        "total_loops": run["loops"],
        "rank": basis.shape[1],
        "control_seed": args.seed,
        "dtype": dtype,
        "device": device,
        "position_rule": "Nonfinal, valid_for_geometry word endpoints matching the analysis context/count limits, at one raw shared-block boundary.",
        "position_limits": {"min_lines": minimum_lines, "max_count": maximum_count},
        "control_caveat": "Random subspaces match rank; their activation changes need not match the count ablation.",
        "examples": [],
    }
    args.output.mkdir(parents=True)
    output_path = args.output / "intervention.json"
    write_json(output_path, result)

    for example_number, example in selected:
        encoded = tokenizer(
            example["text"],
            return_tensors="pt",
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=False,
        )
        input_ids = encoded["input_ids"].to(input_device)
        if not 2 <= input_ids.shape[1] <= maximum_tokens:
            raise ValueError(
                f"{example['example_id']} violates the source run's token/context limit."
            )
        annotations = annotate_tokens(
            example["text"], encoded["offset_mapping"][0].tolist(), example["width"]
        )
        eligible = eligible_word_endpoints(annotations, minimum_lines, maximum_count)
        positions = [row["token_index"] for row in eligible]
        if not positions:
            raise ValueError(f"{example['example_id']} has no eligible word endpoints.")
        example_result = {
            "example_id": example["example_id"],
            "document_id": example["document_id"],
            "width": example["width"],
            "initialization_seed": run["seed"] + example_number,
            "edited_positions": positions,
            "conditions": {},
        }
        for name, condition_basis in conditions.items():
            transform = (
                SubspaceAblation(args.loop, positions, condition_basis, center)
                if condition_basis is not None
                else None
            )
            # The same initial recurrent noise is used in every condition, including baseline.
            torch.manual_seed(example_result["initialization_seed"])
            with (
                torch.inference_mode(),
                LoopCapture(
                    model,
                    args.model,
                    run["loops"],
                    [0],
                    transform=transform,
                ),
            ):
                outputs = forward_model(model, args.model, input_ids, run["loops"])
            log_probability, prediction = token_behavior(outputs.logits, newline_ids)
            behavior = [
                {
                    **row,
                    "log_p_newline": float(log_probability[row["token_index"]]),
                    "predicts_newline": bool(prediction[row["token_index"]]),
                }
                for row in eligible
            ]
            if transform is not None:
                if transform.calls != 1:
                    raise RuntimeError(
                        "The requested intervention loop was never reached."
                    )
                magnitude = transform.statistics
            else:
                magnitude = {
                    "edited_vectors": len(positions),
                    "changed_vectors": 0,
                    "removed_l2_mean": 0.0,
                    "removed_l2_max": 0.0,
                    "removed_relative_l2_mean": 0.0,
                }
            example_result["conditions"][name] = {
                "behavior": behavior_summary(behavior),
                "activation_change": magnitude,
            }
            all_behavior[name].extend(behavior)
            all_magnitude[name].append(magnitude)
            del outputs
        result["examples"].append(example_result)
        print(
            f"Intervened on held-out example {len(result['examples'])}/{len(selected)}: {example['example_id']}",
            flush=True,
        )

    result["conditions"] = {
        name: {
            "behavior": behavior_summary(all_behavior[name]),
            "activation_change": _aggregate_magnitude(all_magnitude[name]),
        }
        for name in conditions
    }
    baseline_logp = result["conditions"]["baseline"]["behavior"][
        "mean_log_p_newline_at_breaks"
    ]
    for condition in result["conditions"].values():
        current_logp = condition["behavior"]["mean_log_p_newline_at_breaks"]
        condition["delta_mean_log_p_newline_at_breaks"] = (
            current_logp - baseline_logp
            if current_logp is not None and baseline_logp is not None
            else None
        )
    result["status"] = "complete"
    write_json(output_path, result)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model", choices=("ouro", "huginn"), required=True)
    result.add_argument("--model-dir", type=Path, required=True)
    result.add_argument("--dataset", type=Path, required=True)
    result.add_argument(
        "--analysis",
        type=Path,
        required=True,
        help="Completed analysis directory with metrics and saved count subspaces.",
    )
    result.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for intervention.json.",
    )
    result.add_argument(
        "--loop", type=int, required=True, help="One 1-based loop boundary to ablate."
    )
    result.add_argument(
        "--loops",
        type=int,
        help="Optional check against source collection's total loops.",
    )
    result.add_argument("--random-controls", type=int, default=3)
    result.add_argument("--max-examples", type=int, default=8)
    result.add_argument("--device", help="Defaults to the source collection device.")
    result.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        help="Defaults to source dtype; must match it.",
    )
    result.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random control and held-out sampling seed; model initialization reuses the source seeds.",
    )
    return result


if __name__ == "__main__":
    intervene(parser().parse_args())
