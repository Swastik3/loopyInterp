"""Analyze discrete latent geometry from compact, task-independent summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.lines import Line2D
from tqdm.auto import tqdm

from .geometry import analyze_centroids
from .io import write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def behavior_summary(rows: list[dict]) -> dict:
    """Summarize final-model behavior, separately from representation geometry."""
    behavior = [row["behavior"] for row in rows if row.get("behavior")]
    result = {"samples": len(behavior)}
    for source, destination in (
        ("candidate_correct", "candidate_accuracy"),
        ("true_candidate_probability", "mean_true_candidate_probability"),
        ("greedy_next_token_correct", "greedy_next_token_accuracy"),
    ):
        values = [item[source] for item in behavior if item.get(source) is not None]
        if values and not np.isfinite(values).all():
            raise ValueError(f"Non-finite behavior measurement: {source}")
        result[destination] = float(np.mean(values)) if values else None
        result[f"{destination}_samples"] = len(values)
    return result


def _load_summary(archive, run: dict, partition: str, variable: str) -> dict:
    prefix = f"{partition}__{variable}__"
    counts = np.asarray(archive[prefix + "counts"], dtype=np.float64)
    sums = np.asarray(archive[prefix + "sums"], dtype=np.float64)
    squared = np.asarray(archive[prefix + "sum_squared_norms"], dtype=np.float64)
    labels = (
        np.asarray(archive[prefix + "labels"])
        if prefix + "labels" in archive
        else np.asarray(run["condition_values"][variable])
    )
    depth_count = len(run["depth_points"])
    if (
        counts.ndim != 1
        or labels.shape != counts.shape
        or sums.ndim != 3
        or sums.shape[:2] != (depth_count, len(counts))
        or squared.shape != (depth_count, len(counts))
    ):
        raise ValueError(f"Unexpected summary dimensions for {partition}/{variable}.")
    if len(set(labels.tolist())) != len(labels):
        raise ValueError(f"Duplicate labels for {partition}/{variable}.")
    if (
        not np.isfinite(counts).all()
        or not np.isfinite(sums).all()
        or not np.isfinite(squared).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
        or (squared < 0).any()
    ):
        raise ValueError(f"Invalid summary values for {partition}/{variable}.")
    nonempty = counts > 0
    means = np.full(sums.shape, np.nan)
    means[:, nonempty] = sums[:, nonempty] / counts[None, nonempty, None]
    residual_sums = np.zeros_like(squared)
    residual_sums[:, nonempty] = squared[:, nonempty] - (
        np.square(means[:, nonempty]).sum(axis=-1) * counts[None, nonempty]
    )
    # Subtracting two large sufficient statistics can introduce small negatives.
    tolerance = 1e-6 * np.maximum(squared, 1)
    if (residual_sums < -tolerance).any():
        raise ValueError(f"Inconsistent squared norms for {partition}/{variable}.")
    np.maximum(residual_sums, 0, out=residual_sums)
    within = np.full(squared.shape, np.nan)
    within[:, nonempty] = residual_sums[:, nonempty] / counts[None, nonempty]
    return {"labels": labels, "counts": counts, "means": means, "within": within}


def _match_labels(summary: dict, labels: np.ndarray) -> dict:
    """Align held-out labels to the fit labels; absent classes stay masked."""
    indices = {label: index for index, label in enumerate(summary["labels"].tolist())}
    depth_count, _, hidden_size = summary["means"].shape
    means = np.full((depth_count, len(labels), hidden_size), np.nan)
    within = np.full((depth_count, len(labels)), np.nan)
    counts = np.zeros(len(labels))
    for destination, label in enumerate(labels.tolist()):
        if label in indices:
            source = indices[label]
            means[:, destination] = summary["means"][:, source]
            within[:, destination] = summary["within"][:, source]
            counts[destination] = summary["counts"][source]
    return {"labels": labels, "counts": counts, "means": means, "within": within}


def _partition_variance(summary: dict, minimum_samples: int) -> dict:
    valid = summary["counts"] >= minimum_samples
    if not valid.any():
        return {"status": "insufficient_samples"}
    weights = summary["counts"][valid]
    means = summary["means"][:, valid]
    center = np.average(means, axis=1, weights=weights)
    between = np.average(
        np.square(means - center[:, None]).sum(axis=-1), axis=1, weights=weights
    )
    within = np.average(summary["within"][:, valid], axis=1, weights=weights)
    return {
        "status": "ok",
        "populated_classes": int(valid.sum()),
        "samples": int(weights.sum()),
        "between_class_variance": between.tolist(),
        "within_class_variance": within.tolist(),
        "between_to_within_ratio": [
            float(signal / noise) if noise > 0 else None
            for signal, noise in zip(between, within)
        ],
    }


def _distance_drift(distances: np.ndarray) -> np.ndarray:
    """RMS change in normalized pair distances; zero preserves labeled shape."""
    triangle = np.triu_indices(distances.shape[1], k=1)
    vectors = distances[:, triangle[0], triangle[1]]
    return np.sqrt(np.square(vectors[:, None] - vectors[None, :]).mean(axis=-1))


def _condition_names(run: dict, variable: str, labels: np.ndarray) -> list[str]:
    names = run.get("condition_names", {}).get(variable, [])
    values = run["condition_values"][variable]
    mapping = dict(zip(values, names))
    return [str(mapping.get(value, value)) for value in labels.tolist()]


def _analyze_variable(archive, run: dict, variable: str, args) -> dict:
    fit = _load_summary(archive, run, "fit", variable)
    held_out = _load_summary(archive, run, "held_out", variable)
    populated = fit["counts"] >= args.min_samples
    labels = fit["labels"][populated]
    result = {
        "fit_counts": fit["counts"].astype(int).tolist(),
        "available_labels": fit["labels"].tolist(),
        "labels": labels.tolist(),
        "variance": {
            "fit": _partition_variance(fit, args.min_samples),
            "held_out": _partition_variance(held_out, args.min_samples),
        },
    }
    if len(labels) < 3:
        return {**result, "status": "insufficient_classes"}
    fit = _match_labels(fit, labels)
    held_out = _match_labels(held_out, labels)
    result["variance"] = {
        "fit": _partition_variance(fit, args.min_samples),
        "held_out": _partition_variance(held_out, args.min_samples),
    }
    try:
        geometry = analyze_centroids(fit["means"], args.rank)
    except ValueError as error:
        if "zero variance" not in str(error):
            raise
        return {**result, "status": "zero_variance", "reason": str(error)}

    held_out_valid = held_out["counts"] >= args.min_samples
    held_out_coordinates = np.full_like(geometry["coordinates"], np.nan)
    held_out_coordinates[:, held_out_valid] = (
        held_out["means"][:, held_out_valid] - geometry["shared_pca_center"]
    ) @ geometry["shared_pca_basis"]
    drift = _distance_drift(geometry["normalized_pairwise_distances"])
    common_rank = geometry["comparison_subspace_rank"]
    np.savez_compressed(
        args.output / f"{variable}_geometry.npz",
        labels=labels,
        fit_counts=fit["counts"].astype(np.int64),
        held_out_counts=held_out["counts"].astype(np.int64),
        fit_means=fit["means"],
        held_out_means=held_out["means"],
        held_out_valid=held_out_valid,
        fit_within_class_variance=fit["within"],
        held_out_within_class_variance=held_out["within"],
        bases=np.stack([basis[:, :common_rank] for basis in geometry["bases"]]),
        subspace_ranks=np.array([basis.shape[1] for basis in geometry["bases"]]),
        centers=geometry["centers"],
        spectra=geometry["spectra"],
        participation_ratio=geometry["participation_ratio"],
        shared_pca_basis=geometry["shared_pca_basis"],
        shared_pca_center=geometry["shared_pca_center"],
        fit_coordinates=geometry["coordinates"],
        held_out_coordinates=held_out_coordinates,
        normalized_pairwise_distances=geometry["normalized_pairwise_distances"],
        mean_principal_angles_degrees=geometry["mean_principal_angles_degrees"],
        normalized_distance_drift=drift,
    )
    result.update(
        status="ok",
        condition_names=_condition_names(run, variable, labels),
        maximum_centroid_rank=min(len(labels) - 1, fit["means"].shape[-1]),
        subspace_ranks=[basis.shape[1] for basis in geometry["bases"]],
        comparison_subspace_rank=common_rank,
        participation_ratio=geometry["participation_ratio"].tolist(),
        spectra=geometry["spectra"].tolist(),
        shared_pca_variance_ratio=geometry["shared_pca_variance_ratio"].tolist(),
        shared_pca_solver=geometry.get("shared_pca_solver", "full"),
        mean_principal_angles_degrees=geometry[
            "mean_principal_angles_degrees"
        ].tolist(),
        normalized_distance_drift=drift.tolist(),
        held_out_counts=held_out["counts"].astype(int).tolist(),
        held_out_valid=held_out_valid.tolist(),
    )
    _plot_variable(args.output, run, variable, result, geometry, held_out_coordinates)
    return result


def _plot_variable(output, run, variable, metrics, geometry, held_out_coordinates):
    depth_points = run["depth_points"]
    x = np.array(
        [
            point.get("executed_blocks", index + 1)
            for index, point in enumerate(depth_points)
        ]
    )
    coordinates = geometry["coordinates"]
    # Padding only supports small synthetic fixtures with hidden size below three.
    if coordinates.shape[-1] < 3:
        padding = ((0, 0), (0, 0), (0, 3 - coordinates.shape[-1]))
        coordinates = np.pad(coordinates, padding)
        held_out_coordinates = np.pad(held_out_coordinates, padding)
    cyclic = variable in run.get("cyclic_variables", [])
    order = list(range(coordinates.shape[1]))
    if cyclic:
        order.append(0)
    selected_depths = np.unique(np.linspace(0, len(x) - 1, min(6, len(x))).astype(int))
    figure = plt.figure(figsize=(12, 5))
    axis = figure.add_subplot(121, projection="3d")
    for depth_index in selected_depths:
        points = coordinates[depth_index, order]
        axis.plot(*points.T, marker=".", alpha=0.8, label=f"{x[depth_index]} blocks")
    axis.set(xlabel="Shared PC 1", ylabel="Shared PC 2", zlabel="Shared PC 3")
    axis.set_title(f"{variable}: fit means")
    axis.legend(fontsize=7)
    axis = figure.add_subplot(122, projection="3d")
    fit_points = coordinates[-1]
    held_points = held_out_coordinates[-1]
    axis.plot(*fit_points[order].T, color="C0", label="Analysis fit")
    valid = np.isfinite(held_points).all(axis=1)
    condition_colors = plt.get_cmap("tab10")(np.arange(len(fit_points)) % 10)
    axis.scatter(*fit_points.T, color=condition_colors, marker="o", s=32)
    axis.scatter(
        *held_points[valid].T,
        marker="x",
        color=condition_colors[valid],
        s=40,
        label="Held out",
    )
    # Draw only observed neighbor pairs: missing conditions must leave a gap.
    for left, right in zip(order[:-1], order[1:]):
        if valid[left] and valid[right]:
            axis.plot(*held_points[[left, right]].T, linestyle="--", color="C1")
    axis.set(xlabel="Shared PC 1", ylabel="Shared PC 2", zlabel="Shared PC 3")
    axis.set_title("Final captured depth; same fit-only PCA")
    axis.legend(fontsize=8)
    handles = [
        Line2D([], [], color=color, marker="o", linestyle="none", label=name)
        for color, name in zip(condition_colors, metrics["condition_names"])
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=min(4, len(handles)),
        fontsize=8,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.10, 1, 1))
    figure.savefig(output / f"{variable}_manifold.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(x, geometry["participation_ratio"], marker=".")
    axes[0, 0].set(
        xlabel="Executed transformer blocks",
        ylabel="Participation ratio",
        title="Centroid eigenspectrum participation",
    )
    for partition, style in (("fit", "-"), ("held_out", "--")):
        variance = metrics["variance"][partition]
        if variance["status"] == "ok":
            axes[0, 1].plot(
                x, variance["between_to_within_ratio"], style, label=partition
            )
    axes[0, 1].set(
        xlabel="Executed transformer blocks",
        ylabel="Between / within variance",
        title="Condition separation",
    )
    axes[0, 1].legend()
    extent = (0.5, len(x) + 0.5, 0.5, len(x) + 0.5)
    for axis, values, title, label in (
        (
            axes[1, 0],
            geometry["mean_principal_angles_degrees"],
            "Subspace change",
            "Mean principal angle (degrees)",
        ),
        (
            axes[1, 1],
            np.asarray(metrics["normalized_distance_drift"]),
            "Labeled shape change",
            "RMS normalized-distance difference",
        ),
    ):
        image = axis.imshow(values, origin="lower", extent=extent, cmap="magma", vmin=0)
        axis.set(
            xlabel="Captured depth index", ylabel="Captured depth index", title=title
        )
        figure.colorbar(image, ax=axis, label=label)
    figure.tight_layout()
    figure.savefig(output / f"{variable}_depth_metrics.png", dpi=160)
    plt.close(figure)


def analyze(args: argparse.Namespace) -> None:
    """Analyze any discrete task whose collector writes condition summaries."""
    if args.rank < 1 or args.min_samples < 1:
        raise ValueError("Rank and minimum samples must be positive.")
    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        raise ValueError("Collection did not finish; choose a complete run.")
    if not run.get("depth_points") or not run.get("condition_values"):
        raise ValueError(
            "Run metadata needs depth points and discrete condition values."
        )
    rows = [
        json.loads(line)
        for line in (args.run / "index.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if "example_count" in run and len(rows) != run["example_count"]:
        raise ValueError("Run index does not match its declared example count.")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    summary = {
        "source_run": run,
        "settings": {"rank": args.rank, "min_samples": args.min_samples},
        "interpretation": {
            "geometry": "PCA and spectra describe condition means, not intrinsic manifold dimension or a proof of circular computation.",
            "fit": "All subspaces and shared PCA coordinates are fit using analysis-fit examples only.",
            "variance": "Population squared Euclidean distances; separation uses class-frequency weighting.",
            "depth": "Executed transformer blocks include the recurrent model prelude where applicable.",
            "probes": "Per-example decoding probes are not implemented by this summary analysis.",
        },
        "behavior": {"overall": behavior_summary(rows)},
        "variables": {},
    }
    for partition in ("fit", "held_out"):
        subset = [row for row in rows if row["partition"] == partition]
        summary["behavior"][partition] = behavior_summary(subset)
    if rows and all("offset" in row.get("latents", {}) for row in rows):
        offsets = sorted({row["latents"]["offset"] for row in rows})
        summary["behavior"]["by_offset"] = {
            str(offset): behavior_summary(
                [row for row in rows if row["latents"]["offset"] == offset]
            )
            for offset in offsets
        }
    args.output.mkdir(parents=True)
    with np.load(args.run / "condition_summary.npz", allow_pickle=False) as archive:
        for variable in tqdm(
            run["condition_values"],
            desc="Analyzing geometry",
            unit="variable",
            dynamic_ncols=True,
        ):
            if not variable.replace("_", "").isalnum():
                raise ValueError(f"Unsafe condition name: {variable!r}")
            summary["variables"][variable] = _analyze_variable(
                archive, run, variable, args
            )
    write_json(args.output / "metrics.json", summary)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--rank", type=int, default=5)
    result.add_argument("--min-samples", type=int, default=2)
    return result


if __name__ == "__main__":
    analyze(parser().parse_args())
