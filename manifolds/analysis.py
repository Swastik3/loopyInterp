"""Compare matched prompt activations across loops or layers without saving states."""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicSpline
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

RING_LEVELS = 7
PHASE = np.arange(224) / 224
EPS = np.finfo(np.float64).eps


def sample_indices(count, limit, seed):
    if count <= limit:
        return np.arange(count)
    return np.sort(np.random.default_rng(seed).choice(count, limit, replace=False))


def prompt_groups(labels):
    for key in ("prompt_template", "program_id", "graph_id", "board_id"):
        if all(key in row for row in labels):
            return key, np.array([row[key] for row in labels])
    return "prompt", np.arange(len(labels))


def centered_gram(gram):
    means = gram.mean(axis=0)
    return gram - means[None, :] - means[:, None] + means.mean()


def pairwise_squared(gram):
    norms = gram.diagonal()
    return np.maximum(norms[:, None] + norms[None, :] - 2 * gram, 0)


def participation_ratio(gram):
    squared_energy = np.square(gram).sum()
    return float(np.trace(gram) ** 2 / squared_energy) if squared_energy > 0 else None


def twonn(squared_distances):
    """Maximum-likelihood TwoNN estimate, excluding duplicate neighborhoods."""
    if len(squared_distances) < 4:
        return None
    distances = squared_distances.copy()
    np.fill_diagonal(distances, np.inf)
    nearest = np.partition(distances, kth=1, axis=1)[:, :2]
    tolerance = 32 * EPS * squared_distances.max()
    nearest = nearest[nearest[:, 0] > tolerance]
    if len(nearest) < 4:
        return None
    log_ratio = 0.5 * np.log(nearest[:, 1] / nearest[:, 0]).mean()
    return float(1 / log_ratio) if log_ratio > EPS else None


def geometry_series(activations, indices, groups, seed):
    """Use original-space Gram matrices for dimension, CKA, and distance drift."""
    cka_indices = sample_indices(len(indices), 256, seed)
    sensitivity_indices = sample_indices(
        len(indices), int(0.8 * len(indices)), seed + 1
    )
    template_groups = (
        [np.flatnonzero(groups[indices] == template) for template in np.unique(groups)]
        if groups.dtype.kind in "US"
        else []
    )
    series, transitions, cka_rows = [], [], []
    previous_mean = previous_distances = None
    for states in activations:
        points = states[indices].astype(np.float64)
        mean = points.mean(axis=0)
        points -= mean
        gram = points @ points.T
        squared_distances = pairwise_squared(gram)
        distances = np.sqrt(squared_distances)
        spread = float(np.sqrt(np.trace(gram) / len(gram)))
        item = {
            "participation_ratio": participation_ratio(gram),
            "twonn": twonn(squared_distances),
            "twonn_subsample": twonn(
                squared_distances[np.ix_(sensitivity_indices, sensitivity_indices)]
            ),
            "rms_spread": spread,
        }
        if template_groups:
            estimates = [
                twonn(squared_distances[np.ix_(group, group)])
                for group in template_groups
            ]
            estimates = [value for value in estimates if value is not None]
            item["twonn_template_range"] = (
                [min(estimates), max(estimates)] if estimates else None
            )
        series.append(item)
        if previous_mean is not None:
            shift = float(np.linalg.norm(mean - previous_mean))
            distance_norm = np.linalg.norm(distances)
            transitions.append(
                {
                    "centroid_shift": shift,
                    "centroid_shift_over_spread": shift / spread
                    if spread > 0
                    else None,
                    "relative_pairwise_distance_change": (
                        float(
                            np.linalg.norm(distances - previous_distances)
                            / distance_norm
                        )
                        if distance_norm > 0
                        else None
                    ),
                }
            )
        previous_mean, previous_distances = mean, distances
        cka_gram = centered_gram(gram[np.ix_(cka_indices, cka_indices)])
        norm = np.linalg.norm(cka_gram)
        cka_rows.append(
            (cka_gram / norm).ravel() if norm > 0 else np.zeros(cka_gram.size)
        )
    rows = np.array(cka_rows)
    cka = np.clip(rows @ rows.T, 0, 1)
    valid = np.any(rows != 0, axis=1)
    return {
        "prompt_indices": indices.tolist(),
        "cka_prompt_indices": indices[cka_indices].tolist(),
        "twonn_subsample_prompt_indices": indices[sensitivity_indices].tolist(),
        "per_depth": series,
        "transitions": transitions,
        "linear_cka": [
            [
                float(value) if valid[i] and valid[j] else None
                for j, value in enumerate(row)
            ]
            for i, row in enumerate(cka)
        ],
    }


def alignment_statistics(source, target):
    design = np.column_stack((source, np.ones(len(source))))
    return design.T @ design, design.T @ target


def alignment_maps(statistics):
    """Fit four constrained maps and one regularized affine map from moments."""
    gram, cross = statistics
    count = gram[-1, -1]
    source_mean, target_mean = gram[-1, :-1] / count, cross[-1] / count
    source_cov = gram[:-1, :-1] - count * np.outer(source_mean, source_mean)
    covariance = cross[:-1] - count * np.outer(source_mean, target_mean)
    u, singular, vt = np.linalg.svd(covariance, full_matrices=False)
    orthogonal = u @ vt
    energy = max(float(np.trace(source_cov)), 0)
    scale = singular.sum() / energy if energy > 0 else 0
    identity = np.eye(len(source_mean))
    ridge = (
        np.linalg.solve(
            source_cov + (0.01 * energy / len(identity)) * identity, covariance
        )
        if energy > 0
        else np.zeros_like(identity)
    )
    return {
        "identity": (identity, np.zeros_like(target_mean)),
        **{
            name: (matrix, target_mean - source_mean @ matrix)
            for name, matrix in (
                ("translation", identity),
                ("orthogonal", orthogonal),
                ("similarity", scale * orthogonal),
                ("ridge_affine", ridge),
            )
        },
    }


def alignment_errors(maps, source, target):
    target_spread = np.linalg.norm(target - target.mean(axis=0))
    return {
        name: float(np.linalg.norm(source @ matrix + shift - target) / target_spread)
        if target_spread > 0
        else None
        for name, (matrix, shift) in maps.items()
    }


def alignment_series(activations, groups, seed):
    if len(activations) < 2 or len(np.unique(groups)) < 2:
        return {"unavailable": "Requires two depths and two independent prompt groups."}
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train, test = next(split.split(groups, groups=groups))
    train = train[sample_indices(len(train), 512, seed)]
    test = test[sample_indices(len(test), 512, seed)]
    fit_indices = train[sample_indices(len(train), 128, seed)]
    fit_depths = np.linspace(
        0, len(activations) - 1, min(len(activations), 16), dtype=int
    )
    fit_points = np.concatenate(
        [activations[depth, fit_indices] for depth in fit_depths]
    )
    if not np.any(fit_points != fit_points[0]):
        return {"unavailable": "Training activations have no variance."}
    pca = PCA(
        n_components=min(24, len(fit_points) - 1, fit_points.shape[1]),
        svd_solver="randomized",
        random_state=seed,
    ).fit(fit_points)
    train_points = [
        pca.transform(states[train]).astype(np.float64) for states in activations
    ]
    test_points = [
        pca.transform(states[test]).astype(np.float64) for states in activations
    ]
    stats = [
        alignment_statistics(source, target)
        for source, target in pairwise(train_points)
    ]
    totals = tuple(sum(parts) for parts in zip(*stats))
    per_pair, shared = [], []
    retained = []
    for states, projected in zip(activations, test_points):
        original = states[test].astype(np.float64)
        energy = np.square(original - original.mean(axis=0)).sum()
        retained.append(
            float(
                np.clip(
                    np.square(projected - projected.mean(axis=0)).sum() / energy, 0, 1
                )
            )
            if energy > 0
            else None
        )
    for index, pair_stats in enumerate(stats):
        source, target = test_points[index : index + 2]
        per_pair.append(alignment_errors(alignment_maps(pair_stats), source, target))
        if len(stats) > 1:
            other_stats = tuple(total - pair for total, pair in zip(totals, pair_stats))
            shared.append(alignment_errors(alignment_maps(other_stats), source, target))
    return {
        "basis": "Shared PCA fitted to training prompts across sampled depths. Only map fitting excludes the held-out transition.",
        "components": int(pca.n_components_),
        "fit_prompt_indices": fit_indices.tolist(),
        "fit_depth_indices": fit_depths.tolist(),
        "train_prompt_indices": train.tolist(),
        "test_prompt_indices": test.tolist(),
        "test_variance_retained_by_depth": retained,
        "error": "Residual RMS divided by centered target RMS on held-out prompts.",
        "per_transition_fit": per_pair,
        "shared_map_leave_one_transition_out": shared,
    }


def ring_definitions(task, labels):
    if task == "weekdays":
        nonidentity = np.flatnonzero([row["hops"] not in (0, 7) for row in labels])
        return [
            ("Answer", "answer", np.arange(len(labels))),
            ("Start", "start_day_idx", np.arange(len(labels))),
            ("Answer, offsets 1–6", "answer", nonidentity),
        ]
    if task in {"mod7", "cyclic", "cyclic2"}:
        return [
            (name, key, np.arange(len(labels)))
            for name, key in (("Answer", "answer"), ("Start", "start"))
        ]
    if task == "days":
        return [("Weekday", "day_idx", np.arange(len(labels)))]
    return []


def ring_centroids(points, classes, indices):
    return np.array(
        [
            points[indices[classes[indices] == level]].mean(axis=0)
            for level in range(RING_LEVELS)
        ]
    )


def ring_radius(centroids):
    return float(
        np.sqrt(np.square(centroids - centroids.mean(axis=0)).sum() / len(centroids))
    )


def ring_folds(classes, groups):
    count = len(np.unique(groups))
    if count < 2:
        return []
    splitter = GroupKFold(n_splits=min(8, count))
    return [
        (train, test)
        for train, test in splitter.split(classes, groups=groups)
        if len(np.unique(classes[train])) == RING_LEVELS
    ]


def ring_thickness(points, classes, folds, weights):
    """Measure held-out distances in the original space using seven dot products."""
    distances = np.full((2, len(points)), np.nan)
    for train, test in folds:
        centroids = ring_centroids(points, classes, train)
        radius = ring_radius(centroids)
        if radius == 0:
            continue
        center = centroids.mean(axis=0)
        centroids -= center
        held_out = points[test] - center
        # Every spline sample is a linear combination of the seven centroids.
        gram = centroids @ centroids.T
        curve_norms = np.sum((weights @ gram) * weights, axis=1)
        squared = (
            np.square(held_out).sum(axis=1)[:, None]
            + curve_norms
            - 2 * (held_out @ centroids.T) @ weights.T
        )
        distances[0, test] = np.sqrt(np.maximum(squared.min(axis=1), 0)) / radius
        distances[1, test] = (
            np.linalg.norm(held_out - centroids[classes[test]], axis=1) / radius
        )
    result = {}
    for name, row in zip(("to_ring", "to_correct_centroid"), distances):
        valid = row[np.isfinite(row)]
        result[name] = {
            "count": len(valid),
            "median": float(np.median(valid)) if len(valid) else None,
            "p90": float(np.percentile(valid, 90)) if len(valid) else None,
            "per_prompt": [
                float(value) if np.isfinite(value) else None for value in row
            ],
        }
    return result


def ring_series(activations, labels, task, groups, project, seed):
    definitions = ring_definitions(task, labels)
    if not definitions:
        return {}
    result = {}
    knots = np.linspace(0, 1, RING_LEVELS + 1)
    identity = np.eye(RING_LEVELS)
    basis = CubicSpline(knots, np.vstack((identity, identity[0])), bc_type="periodic")
    weights, first, second = (basis(PHASE, nu=derivative) for derivative in range(3))
    angles = 2 * np.pi * knots[:-1]
    harmonic = np.column_stack((np.cos(angles), np.sin(angles)))
    harmonic_inverse = np.linalg.pinv(harmonic)
    for name, key, indices in definitions:
        classes = np.array([labels[index][key] for index in indices])
        if len(np.unique(classes)) != RING_LEVELS:
            continue
        local_indices = np.arange(len(indices))
        folds = ring_folds(classes, groups[indices])
        residual_indices = sample_indices(len(indices), 1024, seed)
        depths = []
        for states in activations:
            points = states[indices].astype(np.float64)
            centroids = ring_centroids(points, classes, local_indices)
            radius = ring_radius(centroids)
            center = centroids.mean(axis=0)
            centered = centroids - center
            coefficients = harmonic_inverse @ centered
            axes = np.linalg.svd(coefficients, compute_uv=False)
            within = points - centroids[classes]
            within_rms = float(np.sqrt(np.square(within).sum() / len(within)))
            residuals = within[residual_indices]
            residuals -= residuals.mean(axis=0)
            curvature = [None] * len(PHASE)
            if radius > 0:
                # Work on a unit-RMS ring; curvature then ignores uniform scaling.
                gram = (centered / radius) @ (centered / radius).T
                speed_squared = np.sum((first @ gram) * first, axis=1)
                accel_squared = np.sum((second @ gram) * second, axis=1)
                dot = np.sum((first @ gram) * second, axis=1)
                numerators = np.sqrt(
                    np.maximum(speed_squared * accel_squared - dot**2, 0)
                )
                curvature = [
                    float(num / speed**1.5) if speed > 1e-12 else None
                    for num, speed in zip(numerators, speed_squared)
                ]
            depths.append(
                {
                    "radius": radius,
                    "first_harmonic_fraction": float(
                        np.clip(
                            np.square(harmonic @ coefficients).sum()
                            / (RING_LEVELS * radius**2),
                            0,
                            1,
                        )
                    )
                    if radius > 0
                    else None,
                    "minor_to_major_axis_ratio": float(axes[-1] / axes[0])
                    if axes[0] > 0
                    else None,
                    "within_class_rms": within_rms,
                    "within_over_between_rms": within_rms / radius
                    if radius > 0
                    else None,
                    "within_class_participation_ratio": participation_ratio(
                        residuals @ residuals.T
                    ),
                    "unit_radius_curvature": curvature,
                    "spline_pca": project(weights @ centered + center).tolist(),
                    "centroids_pca": project(centroids).tolist(),
                    "thickness": ring_thickness(points, classes, folds, weights),
                }
            )
        result[name] = {
            "label": key,
            "prompt_indices": indices.tolist(),
            "dimension_prompt_indices": indices[residual_indices].tolist(),
            "folds": [
                {"train_count": len(train), "test_indices": indices[test].tolist()}
                for train, test in folds
            ],
            "per_depth": depths,
        }
    return result


def depth_ticks(axis, names):
    positions = np.linspace(0, len(names) - 1, min(7, len(names)), dtype=int)
    axis.set_xticks(
        positions, [names[index] for index in positions], rotation=30, ha="right"
    )


def plot_evolution(result, output, task):
    import matplotlib.pyplot as plt

    names = result["depth_names"]
    geometry = result["geometry"]
    alignment = result["alignment"]
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    cka = np.asarray(geometry["linear_cka"], dtype=float)
    image = axes[0, 0].imshow(cka, vmin=0, vmax=1, origin="lower", cmap="viridis")
    axes[0, 0].set(title="Linear CKA", xlabel="Depth index", ylabel="Depth index")
    figure.colorbar(image, ax=axes[0, 0])
    dimensions = axes[0, 1]
    for key, label in (
        ("participation_ratio", "Participation ratio"),
        ("twonn", "TwoNN"),
        ("twonn_subsample", "TwoNN, 80% subsample"),
    ):
        dimensions.plot([row[key] for row in geometry["per_depth"]], ".-", label=label)
    template_ranges = [
        row.get("twonn_template_range") or [np.nan, np.nan]
        for row in geometry["per_depth"]
    ]
    if np.isfinite(template_ranges).any():
        lower, upper = np.asarray(template_ranges).T
        dimensions.fill_between(
            np.arange(len(names)),
            lower,
            upper,
            alpha=0.14,
            label="TwoNN range across templates",
        )
    dimensions.set(title="Dimension estimates")
    dimensions.legend(fontsize=8)
    drift = axes[0, 2]
    for key, label in (
        ("centroid_shift_over_spread", "Centroid shift / target spread"),
        ("relative_pairwise_distance_change", "Relative change in distances"),
    ):
        drift.plot(
            range(1, len(names)),
            [row[key] for row in geometry["transitions"]],
            ".-",
            label=label,
        )
    drift.set(title="Original-space drift")
    drift.legend(fontsize=8)
    for axis, key, title in (
        (axes[1, 0], "per_transition_fit", "Map fitted per transition"),
        (
            axes[1, 1],
            "shared_map_leave_one_transition_out",
            "Shared map on held-out transition",
        ),
    ):
        rows = alignment.get(key)
        axis.set(title=title, ylabel="Relative held-out residual")
        if rows:
            for method in rows[0]:
                axis.plot(
                    range(1, len(names)),
                    [row[method] for row in rows],
                    ".-",
                    label=method.replace("_", " "),
                )
            axis.legend(fontsize=8)
        else:
            reason = alignment.get(
                "unavailable", "Requires at least three captured depths."
            )
            axis.text(
                0.5, 0.5, reason, transform=axis.transAxes, ha="center", wrap=True
            )
    variance = axes[1, 2]
    variance.set(
        title="Alignment basis coverage",
        ylabel="Held-out variance fraction",
        ylim=(0, 1.05),
    )
    if "test_variance_retained_by_depth" in alignment:
        variance.plot(alignment["test_variance_retained_by_depth"], ".-")
    for axis in [*axes[0, 1:], *axes[1]]:
        depth_ticks(axis, names)
    figure.suptitle(f"{task} | evolution across captured depths")
    figure.savefig(output / f"evolution_{task}.png", dpi=150)
    plt.close(figure)


def plot_rings(result, output, task):
    import matplotlib.pyplot as plt

    names = result["depth_names"]
    rings = result["rings"]
    figure, axes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")
    for axis, key, title in zip(
        axes.flat,
        (
            "first_harmonic_fraction",
            "minor_to_major_axis_ratio",
            "radius",
            "within_over_between_rms",
            "within_class_participation_ratio",
            "to_ring",
            "to_correct_centroid",
        ),
        (
            "Variance explained by first harmonic",
            "Minor / major axis",
            "Ring RMS radius",
            "Within-class spread / ring radius",
            "Within-class participation ratio",
            "Held-out distance to ring / radius",
            "Held-out distance to class centroid / radius",
        ),
    ):
        axis.set(title=title)
        depth_ticks(axis, names)
        for name, ring in rings.items():
            rows = ring["per_depth"]
            if key in rows[0]:
                axis.plot([row[key] for row in rows], ".-", label=name)
            else:
                (line,) = axis.plot(
                    [row["thickness"][key]["median"] for row in rows], ".-", label=name
                )
                axis.plot(
                    [row["thickness"][key]["p90"] for row in rows],
                    "--",
                    color=line.get_color(),
                    alpha=0.65,
                )
        if key in ("to_ring", "to_correct_centroid"):
            axis.set_ylabel("Median (solid), p90 (dashed)")
    axes[1, 3].axis("off")
    axes[1, 3].legend(*axes[0, 0].get_legend_handles_labels(), loc="center")
    figure.suptitle(f"{task} | ring geometry and tightness")
    figure.savefig(output / f"evolution_ring_{task}.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(
        len(rings),
        1,
        figsize=(10, 2.6 * len(rings)),
        layout="constrained",
        squeeze=False,
    )
    # Compare controls on one color scale.
    arrays = [
        np.asarray(
            [row["unit_radius_curvature"] for row in ring["per_depth"]], dtype=float
        )
        for ring in rings.values()
    ]
    maximum = max(
        (
            float(array[np.isfinite(array)].max())
            for array in arrays
            if np.isfinite(array).any()
        ),
        default=1,
    )
    for axis, (name, ring), array in zip(axes[:, 0], rings.items(), arrays):
        image = axis.imshow(
            array,
            aspect="auto",
            origin="lower",
            vmin=0,
            vmax=max(maximum, 1e-12),
            cmap="magma",
        )
        axis.set(
            title=name,
            ylabel="Depth index",
            xlabel="Cyclic label (fractional labels interpolate)",
            xticks=np.arange(RING_LEVELS) * (len(PHASE) // RING_LEVELS),
            xticklabels=np.arange(RING_LEVELS),
        )
    figure.colorbar(image, ax=list(axes[:, 0]), label="Curvature at unit RMS radius")
    figure.savefig(output / f"evolution_curvature_{task}.png", dpi=150)
    plt.close(figure)

    figure = plt.figure(figsize=(5 * len(rings), 4.5), layout="constrained")
    shown = np.unique([0, len(names) // 2, len(names) - 1])
    for index, (name, ring) in enumerate(rings.items(), start=1):
        axis = figure.add_subplot(1, len(rings), index, projection="3d")
        for depth in shown:
            row = ring["per_depth"][depth]
            curve = np.asarray(row["spline_pca"])
            (line,) = axis.plot(*np.vstack((curve, curve[0])).T, label=names[depth])
            axis.scatter(
                *np.asarray(row["centroids_pca"]).T, color=line.get_color(), s=12
            )
        axis.set(title=name, xlabel="PC 1", ylabel="PC 2", zlabel="PC 3")
        axis.legend(fontsize=8)
    figure.savefig(output / f"evolution_spline_{task}.png", dpi=150)
    plt.close(figure)


def save_evolution(
    activations, labels, depth_names, depth_indices, output, task, project, *, seed
):
    """Analyze matched depths in RAM and save derived metrics and visualizations."""
    # Use a basic slice supplied by the caller so block capture adds no state copy.
    states = activations[depth_indices]
    indices = np.arange(len(activations))[depth_indices]
    group_key, groups = prompt_groups(labels)
    result = {
        "schema_version": 1,
        "task": task,
        "capture_indices": indices.tolist(),
        "depth_names": [depth_names[index] for index in indices],
        "prompt_grouping": group_key,
        "seed": seed,
        "space": "Original activations except fitted maps (training-only shared PCA) and displayed splines (plot PCA).",
        "geometry": geometry_series(
            states, sample_indices(len(labels), 1024, seed), groups, seed
        ),
        "alignment": alignment_series(states, groups, seed),
        "ring_phase": PHASE.tolist(),
        "rings": ring_series(states, labels, task, groups, project, seed),
    }
    with (output / f"evolution_{task}.json").open("w", encoding="utf-8") as file:
        json.dump(
            result, file, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        file.write("\n")
    plot_evolution(result, output, task)
    if result["rings"]:
        plot_rings(result, output, task)
