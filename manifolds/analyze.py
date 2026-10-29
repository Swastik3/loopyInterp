"""Fit count geometry on training documents and evaluate probes on held-out prose."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib
import numpy as np
from tqdm.auto import tqdm
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .summaries import document_split, load_count_means

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@contextmanager
def load_states(path: Path):
    """Memory-map current NPY shards and accept earlier NPZ fixtures for tests."""
    if path.suffix == ".npy":
        yield np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            yield archive["states"]
    else:
        raise ValueError(f"Unsupported state shard format: {path.name}")


def count_means(
    states: np.ndarray, counts: np.ndarray, minimum_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    labels, frequencies = np.unique(counts, return_counts=True)
    labels = labels[frequencies >= minimum_samples]
    if len(labels) < 4:
        raise ValueError(
            "Fewer than four populated count bins. Collect more documents or lower --min-count-samples."
        )
    means = np.stack([states[counts == count].mean(axis=0) for count in labels])
    return labels, means


def fit_count_subspace(
    means: np.ndarray, rank: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """The participation ratio describes the spectrum, not intrinsic dimension."""
    centered = means - means.mean(axis=0)
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    tolerance = np.finfo(centered.dtype).eps * max(centered.shape) * singular_values[0]
    supported_rank = int(np.count_nonzero(singular_values > tolerance))
    if supported_rank < 1:
        raise ValueError("Count means have zero variance.")
    selected_rank = min(rank, supported_rank)
    eigenvalues = singular_values**2
    participation_ratio = float(eigenvalues.sum() ** 2 / np.square(eigenvalues).sum())
    return (
        right_vectors[:selected_rank].T,
        eigenvalues / eigenvalues.sum(),
        participation_ratio,
    )


def probe_scores(
    features: np.ndarray,
    target: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    alpha: float,
) -> dict:
    finite = np.isfinite(target)
    fit_mask, evaluation_mask = train & finite, test & finite
    if fit_mask.sum() < 3 or evaluation_mask.sum() < 2:
        return {"status": "insufficient_samples"}
    probe = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="lsqr"))
    probe.fit(features[fit_mask], target[fit_mask])
    predictions = probe.predict(features[evaluation_mask])
    truth = target[evaluation_mask]
    # R² is undefined for constant targets; preserve that distinction in JSON.
    r_squared = float(r2_score(truth, predictions)) if np.var(truth) > 0 else None
    return {
        "status": "ok",
        "train_samples": int(fit_mask.sum()),
        "test_samples": int(evaluation_mask.sum()),
        "r2": r_squared,
        "mae": float(mean_absolute_error(truth, predictions)),
    }


def behavior_summary(rows: list[dict]) -> dict:
    if not rows:
        return {"samples": 0}
    truth = np.array([row["next_is_newline"] for row in rows], dtype=bool)
    prediction = np.array([row["predicts_newline"] for row in rows], dtype=bool)
    positives, negatives = int(truth.sum()), int((~truth).sum())
    recall = float(prediction[truth].mean()) if positives else None
    specificity = float((~prediction[~truth]).mean()) if negatives else None
    return {
        "samples": len(rows),
        "newline_samples": positives,
        "space_samples": negatives,
        "top1_event_accuracy": float((truth == prediction).mean()),
        "always_space_accuracy": float((~truth).mean()),
        "newline_recall": recall,
        "space_recall": specificity,
        "balanced_accuracy": (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
        "mean_log_p_newline_at_breaks": float(
            np.mean([row["log_p_newline"] for row in rows if row["next_is_newline"]])
        )
        if positives
        else None,
    }


def analyze(args: argparse.Namespace) -> None:
    if args.rank < 1 or args.min_count_samples < 1 or args.alpha <= 0:
        raise ValueError(
            "Rank, minimum count samples, and ridge alpha must be positive."
        )
    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    if run["status"] != "complete":
        raise ValueError("Collection did not finish; choose a complete run.")
    compact = run.get("storage_mode") == "compact"
    compact_labels, compact_means = None, None
    if compact:
        for setting in ("min_lines", "max_count", "test_fraction", "seed"):
            if getattr(args, setting) != run["compact_settings"][setting]:
                raise ValueError(
                    f"Compact runs fix {setting} during collection; use "
                    f"--{setting.replace('_', '-')} {run['compact_settings'][setting]}. "
                    "Collect with --save-all-states to change filters or the split later."
                )
        compact_labels, compact_means = load_count_means(
            args.run / "count_summary.npz", run["loops"], args.min_count_samples
        )
    entries = [
        json.loads(line)
        for line in (args.run / "index.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(entries) != run["example_count"]:
        raise ValueError("Run index does not match the declared example count.")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    annotations, groups, selectors = [], [], []
    for entry in entries:
        selection = []
        for index, row in enumerate(entry["positions"]):
            if (
                row["valid_for_geometry"]
                and row["completed_lines"] >= args.min_lines
                and row["char_count"] <= args.max_count
            ):
                selection.append(index)
                annotations.append(row)
                groups.append(entry["document_id"])
        selectors.append(selection)
    if compact:
        split = run["compact_split"]
        train = np.isin(groups, split["train_documents"])
        test = np.isin(groups, split["test_documents"])
        if not train.any() or not test.any():
            raise ValueError(
                "Compact analysis needs eligible positions in both document partitions."
            )
    else:
        train, test = document_split(groups, args.seed, args.test_fraction)
    counts = np.array([row["char_count"] for row in annotations])
    targets = {
        "character_count": counts.astype(float),
        "characters_remaining": np.array(
            [row["wrap_width"] - row["char_count"] for row in annotations], dtype=float
        ),
        "previous_line_length": np.array(
            [row["previous_line_length"] for row in annotations], dtype=float
        ),
    }
    baseline_features = np.array(
        [
            [
                row["tokens_in_line"],
                row["token_index"],
                row["completed_lines"],
                row["previous_line_length"] or 0,
            ]
            for row in annotations
        ],
        dtype=float,
    )
    summary = {
        "model": run["model"],
        "loops": [],
        "source_run": run,
        "split": {
            "seed": args.seed,
            "train_documents": run["compact_split"]["train_documents"]
            if compact
            else sorted(set(np.array(groups)[train])),
            "test_documents": run["compact_split"]["test_documents"]
            if compact
            else sorted(set(np.array(groups)[test])),
            "train_positions": int(train.sum()),
            "test_positions": int(test.sum()),
        },
        "settings": {
            "rank": args.rank,
            "alpha": args.alpha,
            "min_lines": args.min_lines,
            "max_count": args.max_count,
            "min_count_samples": args.min_count_samples,
        },
        "metadata_baselines": {
            name: probe_scores(baseline_features, target, train, test, args.alpha)
            for name, target in targets.items()
        },
    }
    test_documents = set(summary["split"]["test_documents"])
    behavior = [
        row
        for entry in entries
        if entry["document_id"] in test_documents
        for row in entry["behavior"]
    ]
    summary["held_out_behavior"] = behavior_summary(behavior)
    summary["held_out_behavior_by_preceding_lines"] = {
        str(lines): behavior_summary(
            [row for row in behavior if min(row["completed_lines"], 10) == lines]
        )
        for lines in range(11)
    }
    args.output.mkdir(parents=True)
    means_by_loop, labels_by_loop, bases, spectra = [], [], [], []
    for loop_index in tqdm(
        range(run["loops"]), desc="Analyzing geometry", unit="loop", dynamic_ncols=True
    ):
        states = None
        if compact:
            labels, means = compact_labels, compact_means[loop_index]
        else:
            chunks = []
            for entry, selection in zip(entries, selectors):
                if not selection:
                    continue
                with load_states(args.run / entry["shard"]) as shard_states:
                    if shard_states.ndim != 3 or shard_states.shape[:2] != (
                        run["loops"],
                        len(entry["positions"]),
                    ):
                        raise ValueError(
                            f"Unexpected shard dimensions: {entry['shard']}"
                        )
                    selected_states = shard_states[loop_index, selection].astype(
                        np.float32
                    )
                    if not np.isfinite(selected_states).all():
                        raise ValueError(
                            f"Non-finite residual states: {entry['shard']}"
                        )
                    chunks.append(selected_states)
            states = np.concatenate(chunks)
            labels, means = count_means(
                states[train], counts[train], args.min_count_samples
            )
        basis, spectrum, participation_ratio = fit_count_subspace(means, args.rank)
        means_by_loop.append(means)
        labels_by_loop.append(labels)
        bases.append(basis)
        spectra.append(spectrum)
        summary["loops"].append(
            {
                "loop": loop_index + 1,
                "count_bins": len(labels),
                "subspace_rank": basis.shape[1],
                "participation_ratio": participation_ratio,
                "variance_in_count_subspace": float(spectrum[: basis.shape[1]].sum()),
                "probes": {
                    name: (
                        {
                            "status": "unavailable",
                            "reason": "Raw states were not saved; collect with --save-all-states.",
                        }
                        if compact
                        else probe_scores(states, target, train, test, args.alpha)
                    )
                    for name, target in targets.items()
                },
                "count_subspace_probe": (
                    {
                        "status": "unavailable",
                        "reason": "Raw states were not saved; collect with --save-all-states.",
                    }
                    if compact
                    else probe_scores(
                        states @ basis, counts.astype(float), train, test, args.alpha
                    )
                ),
            }
        )
        np.savez_compressed(
            args.output / f"count_subspace_loop_{loop_index + 1:03d}.npz",
            basis=basis,
            center=means.mean(axis=0),
            counts=labels,
            means=means,
        )
    # Pooled training means provide one coordinate system across all loops.
    common_pca = PCA(n_components=3, svd_solver="full").fit(
        np.concatenate(means_by_loop)
    )
    common_coordinates = [common_pca.transform(means) for means in means_by_loop]
    np.savez_compressed(
        args.output / "shared_pca.npz",
        components=common_pca.components_,
        center=common_pca.mean_,
    )
    summary["shared_pca_variance_ratio"] = common_pca.explained_variance_ratio_.tolist()
    angle_matrix = np.zeros((run["loops"], run["loops"]))
    for left in range(run["loops"]):
        for right in range(run["loops"]):
            angle_matrix[left, right] = np.degrees(
                subspace_angles(bases[left], bases[right])
            ).mean()
    summary["mean_principal_angles_degrees"] = angle_matrix.tolist()
    (args.output / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot_results(
        args.output, labels_by_loop, common_coordinates, angle_matrix, summary, spectra
    )


def plot_results(
    output: Path,
    labels: list,
    coordinates: list,
    angles: np.ndarray,
    summary: dict,
    spectra: list,
) -> None:
    figure = plt.figure(figsize=(10, 7))
    axis = figure.add_subplot(111, projection="3d")
    for loop, (counts, points) in enumerate(zip(labels, coordinates), 1):
        axis.plot(*points.T, alpha=0.6, linewidth=1, label=f"Loop {loop}")
        colored = axis.scatter(
            *points.T,
            c=counts,
            cmap="viridis",
            vmin=0,
            vmax=max(max(x) for x in labels),
            s=9,
        )
    figure.colorbar(colored, ax=axis, label="Characters since newline", shrink=0.65)
    axis.set(
        xlabel="Shared PC 1",
        ylabel="Shared PC 2",
        zlabel="Shared PC 3",
        title="Training count means in a shared basis",
    )
    if len(labels) <= 8:
        axis.legend()
    figure.savefig(output / "count_manifolds.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    image = axes[0].imshow(angles, vmin=0, vmax=90, cmap="magma", origin="lower")
    axes[0].set(
        xlabel="Loop (zero indexed)",
        ylabel="Loop (zero indexed)",
        title="Mean principal angle",
    )
    figure.colorbar(image, ax=axes[0], label="Degrees")
    loop_numbers = [row["loop"] for row in summary["loops"]]
    for target in ("character_count", "characters_remaining", "previous_line_length"):
        scores = [row["probes"][target].get("r2") for row in summary["loops"]]
        axes[1].plot(loop_numbers, scores, marker=".", label=target.replace("_", " "))
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].set(
        xlabel="Loop", ylabel="Held-out R²", title="Document-held-out ridge probes"
    )
    axes[1].legend(fontsize=7)
    if summary["source_run"].get("storage_mode") == "compact":
        axes[1].set_title("Residual probes unavailable")
        axes[1].text(
            0.5,
            0.5,
            "Collect with --save-all-states",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
            fontsize=8,
        )
    for loop, spectrum in enumerate(spectra, 1):
        axes[2].plot(
            np.arange(1, min(20, len(spectrum)) + 1),
            np.cumsum(spectrum[:20]),
            alpha=0.6,
            label=f"Loop {loop}",
        )
    axes[2].set(
        xlabel="Principal components",
        ylabel="Cumulative variance",
        title="Count-mean eigenspectra",
        ylim=(0, 1.02),
    )
    figure.tight_layout()
    figure.savefig(output / "loop_metrics.png", dpi=180)
    plt.close(figure)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--rank", type=int, default=5)
    result.add_argument("--min-count-samples", type=int, default=3)
    result.add_argument("--min-lines", type=int, default=2)
    result.add_argument("--max-count", type=int, default=150)
    result.add_argument("--test-fraction", type=float, default=0.25)
    result.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Fixed ridge regularization; no test-set tuning.",
    )
    result.add_argument("--seed", type=int, default=42)
    return result


if __name__ == "__main__":
    analyze(parser().parse_args())
