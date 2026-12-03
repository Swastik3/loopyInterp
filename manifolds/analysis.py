"""Compare matched prompt activations across loops or layers without saving states."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

RING_LEVELS = 7
PHASE = np.arange(224) / 224
AGE_LEVELS = 10
AGE_GRID = np.linspace(0, 9, 289)
TOPOLOGY_SHUFFLES = 99
EPS = np.finfo(np.float64).eps


def sample_indices(count, limit, seed):
    if count <= limit:
        return np.arange(count)
    return np.sort(np.random.default_rng(seed).choice(count, limit, replace=False))


def prompt_groups(labels):
    for key in ("pair_id", "prompt_template", "program_id"):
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


def curve_definitions(task, labels):
    if task == "weekdays":
        nonidentity = np.flatnonzero([row["hops"] not in (0, 7) for row in labels])
        return [
            ("Answer", "answer", np.arange(len(labels))),
            ("Start", "start_day_idx", np.arange(len(labels))),
            ("Answer, nonidentity offsets", "answer", nonidentity),
        ]
    if task in {"mod7", "age"}:
        return [
            (name, key, np.arange(len(labels)))
            for name, key in (("Answer", "answer"), ("Start", "start"))
        ]
    return []


def class_centroids(points, classes, indices, levels):
    return np.array(
        [
            points[indices[classes[indices] == level]].mean(axis=0)
            for level in range(levels)
        ]
    )


def centroid_spread(centroids):
    relative = centroids - centroids[0]
    return float(
        np.sqrt(np.square(relative - relative.mean(axis=0)).sum() / len(relative))
    )


def rips_h1_intervals(distances):
    """Find positive-length H1 intervals for a small distance matrix, over F2."""
    vertices = range(len(distances))
    filtration = [(0.0, (vertex,)) for vertex in vertices]
    for size in (2, 3):
        for simplex in combinations(vertices, size):
            threshold = max(distances[i, j] for i, j in combinations(simplex, 2))
            filtration.append((float(threshold), simplex))
    # Include faces before cofaces at a shared threshold.
    filtration.sort(key=lambda cell: (cell[0], len(cell[1]), cell[1]))
    indices = {simplex: i for i, (_, simplex) in enumerate(filtration)}
    reduced_columns = {}
    intervals = []
    for death, simplex in filtration:
        if len(simplex) == 1:
            continue
        boundary = {
            indices[face] for face in combinations(simplex, len(simplex) - 1)
        }
        while boundary:
            pivot = max(boundary)
            if pivot in reduced_columns:
                boundary ^= reduced_columns[pivot]
                continue
            reduced_columns[pivot] = boundary
            birth = filtration[pivot][0]
            if len(simplex) == 3 and death > birth:
                intervals.append([birth, death])
            break
    return sorted(intervals)


def longest_normalized_h1(intervals, spread):
    longest = max((death - birth for birth, death in intervals), default=0.0)
    return longest / spread if spread > 0 else 0.0


def centroid_shuffle_weights(classes, labels, task, levels, seed):
    """Shuffle assignments within prompt strata, reusing each shuffle at every depth."""
    fields = {
        "weekdays": ("prompt_template", "offset"),
        "age": ("prompt_template",),
    }.get(task, ("hops",))
    strata = {}
    for i, label in enumerate(labels):
        key = tuple(label.get(field) for field in fields)
        strata.setdefault(key, []).append(i)
    exchangeable = [
        indices for indices in strata.values() if len(np.unique(classes[indices])) > 1
    ]
    if not exchangeable:
        return None, fields
    rng = np.random.default_rng(seed)
    weights = np.zeros((TOPOLOGY_SHUFFLES, levels, len(classes)))
    counts = np.bincount(classes, minlength=levels)
    columns = np.arange(len(classes))
    for replicate in weights:
        shuffled = classes.copy()
        for indices in exchangeable:
            shuffled[indices] = rng.permutation(classes[indices])
        replicate[shuffled, columns] = 1 / counts[shuffled]
    return weights, fields


def centroid_topology(points, centroids, spread, shuffle_weights):
    distances = squareform(pdist(centroids))
    intervals = rips_h1_intervals(distances)
    shuffled_p95 = None
    if shuffle_weights is not None:
        # Remove the common activation mean before aggregating centroids.
        repeats, levels, count = shuffle_weights.shape
        centered = points - points.mean(axis=0)
        shuffled_centroids = (shuffle_weights.reshape(-1, count) @ centered).reshape(
            repeats, levels, points.shape[1]
        )
        lifetimes = [
            longest_normalized_h1(
                rips_h1_intervals(squareform(pdist(cloud))), centroid_spread(cloud)
            )
            for cloud in shuffled_centroids
        ]
        shuffled_p95 = float(np.percentile(lifetimes, 95))
    return {
        "centroid_distances": distances.tolist(),
        "h1_intervals": intervals,
        "longest_h1_over_rms": longest_normalized_h1(intervals, spread),
        "shuffled_h1_over_rms_p95": shuffled_p95,
    }


def curve_folds(classes, groups, levels):
    count = len(np.unique(groups))
    if count < 2:
        return []
    splitter = GroupKFold(n_splits=min(8, count))
    return [
        (train, test)
        for train, test in splitter.split(classes, groups=groups)
        if len(np.unique(classes[train])) == levels
    ]


def curve_thickness(points, classes, folds, weights, distance_key):
    """Measure held-out distances using a dot product with each class centroid."""
    distances = np.full((2, len(points)), np.nan)
    for train, test in folds:
        centroids = class_centroids(points, classes, train, weights.shape[1])
        radius = centroid_spread(centroids)
        if radius == 0:
            continue
        center = centroids.mean(axis=0)
        centroids -= center
        held_out = points[test] - center
        # Every spline sample is a linear combination of the class centroids.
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
    for name, row in zip((distance_key, "to_correct_centroid"), distances):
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


def curve_series(activations, labels, task, groups, project, seed):
    definitions = curve_definitions(task, labels)
    if not definitions:
        return {}
    result = {}
    ordered = task == "age"
    levels = AGE_LEVELS if ordered else RING_LEVELS
    identity = np.eye(levels)
    if ordered:
        basis = CubicSpline(np.arange(levels), identity, bc_type="natural")
        grid = AGE_GRID
    else:
        knots = np.linspace(0, 1, levels + 1)
        basis = CubicSpline(
            knots, np.vstack((identity, identity[0])), bc_type="periodic"
        )
        grid = PHASE
        angles = 2 * np.pi * knots[:-1]
        harmonic = np.column_stack((np.cos(angles), np.sin(angles)))
        harmonic_inverse = np.linalg.pinv(harmonic)
    weights, first, second = (basis(grid, nu=derivative) for derivative in range(3))
    distance_key = "to_curve" if ordered else "to_ring"
    curvature_key = "unit_spread_curvature" if ordered else "unit_radius_curvature"
    for name, key, indices in definitions:
        classes = np.array([labels[index][key] for index in indices])
        if len(np.unique(classes)) != levels:
            continue
        local_indices = np.arange(len(indices))
        folds = curve_folds(classes, groups[indices], levels)
        residual_indices = sample_indices(len(indices), 1024, seed)
        analyze_topology = name == "Answer"
        if analyze_topology:
            shuffle_weights, shuffle_fields = centroid_shuffle_weights(
                classes, [labels[index] for index in indices], task, levels, seed
            )
        depths = []
        for states in activations:
            points = states[indices].astype(np.float64)
            centroids = class_centroids(points, classes, local_indices, levels)
            radius = centroid_spread(centroids)
            center = centroids.mean(axis=0)
            centered = centroids - center
            if ordered:
                u, singular, _ = np.linalg.svd(centered, full_matrices=False)
                shape = {
                    "centroid_rms": radius,
                    "linearity": float(singular[0] ** 2 / np.square(singular).sum())
                    if radius > 0
                    else None,
                    "age_order_spearman_abs": float(
                        abs(spearmanr(np.arange(levels), u[:, 0]).statistic)
                    )
                    if radius > 0
                    else None,
                }
            else:
                coefficients = harmonic_inverse @ centered
                axes = np.linalg.svd(coefficients, compute_uv=False)
                shape = {
                    "radius": radius,
                    "first_harmonic_fraction": float(
                        np.clip(
                            np.square(harmonic @ coefficients).sum()
                            / (levels * radius**2),
                            0,
                            1,
                        )
                    )
                    if radius > 0
                    else None,
                    "minor_to_major_axis_ratio": float(axes[-1] / axes[0])
                    if axes[0] > 0
                    else None,
                }
            within = points - centroids[classes]
            within_rms = float(np.sqrt(np.square(within).sum() / len(within)))
            residuals = within[residual_indices]
            residuals -= residuals.mean(axis=0)
            curvature = [None] * len(grid)
            if radius > 0:
                # Scale to unit centroid RMS so curvature ignores uniform scaling.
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
                    **shape,
                    "within_class_rms": within_rms,
                    "within_over_between_rms": within_rms / radius
                    if radius > 0
                    else None,
                    "within_class_participation_ratio": participation_ratio(
                        residuals @ residuals.T
                    ),
                    curvature_key: curvature,
                    "spline_pca": project(weights @ centered + center).tolist(),
                    "centroids_pca": project(centroids).tolist(),
                    "thickness": curve_thickness(
                        points, classes, folds, weights, distance_key
                    ),
                }
            )
            if analyze_topology:
                depths[-1]["topology"] = centroid_topology(
                    points, centroids, radius, shuffle_weights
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
        if analyze_topology:
            result[name]["topology"] = {
                "method": "Vietoris-Rips H1 over F2 in original activation space",
                "shuffle_count": len(shuffle_weights)
                if shuffle_weights is not None
                else 0,
                "shuffle_strata": shuffle_fields,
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


def curve_panels(ordered):
    if ordered:
        shape = (
            ("Linearity (variance on first axis)", "linearity"),
            ("Age order (absolute Spearman)", "age_order_spearman_abs"),
            ("Centroid RMS spread", "centroid_rms"),
        )
        scale = "centroid RMS"
        distance = ("Distance to open curve / centroid RMS", "to_curve")
    else:
        shape = (
            ("Variance explained by first harmonic", "first_harmonic_fraction"),
            ("Minor / major axis", "minor_to_major_axis_ratio"),
            ("Ring RMS radius", "radius"),
        )
        scale = "ring radius"
        distance = ("Distance to ring / radius", "to_ring")
    return (
        *shape,
        (f"Within-class spread / {scale}", "within_over_between_rms"),
        ("Within-class participation ratio", "within_class_participation_ratio"),
        distance,
        (f"Distance to class centroid / {scale}", "to_correct_centroid"),
    )


def plot_curves(result, output, task):
    import matplotlib.pyplot as plt

    names = result["depth_names"]
    ordered = task == "age"
    levels = AGE_LEVELS if ordered else RING_LEVELS
    spacing = (len(AGE_GRID) - 1) // (levels - 1) if ordered else len(PHASE) // levels
    curves = result["ordered_curves" if ordered else "rings"]
    curvature_key = "unit_spread_curvature" if ordered else "unit_radius_curvature"
    figure, axes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")
    for axis, (title, key) in zip(axes.flat, curve_panels(ordered)):
        axis.set(title=title)
        depth_ticks(axis, names)
        for name, curve in curves.items():
            rows = curve["per_depth"]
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
        if key in ("to_ring", "to_curve", "to_correct_centroid"):
            axis.set_ylabel("Held-out median (solid), p90 (dashed)")
    axes[1, 3].axis("off")
    axes[1, 3].legend(*axes[0, 0].get_legend_handles_labels(), loc="center")
    kind = "curve" if ordered else "ring"
    figure.suptitle(f"{task} | {kind} geometry and tightness")
    figure.savefig(output / f"evolution_{kind}_{task}.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(
        len(curves),
        1,
        figsize=(10, 2.6 * len(curves)),
        layout="constrained",
        squeeze=False,
    )
    # Compare controls on one color scale.
    arrays = [
        np.asarray([row[curvature_key] for row in curve["per_depth"]], dtype=float)
        for curve in curves.values()
    ]
    maximum = max(
        (
            float(array[np.isfinite(array)].max())
            for array in arrays
            if np.isfinite(array).any()
        ),
        default=1,
    )
    for axis, name, array in zip(axes[:, 0], curves, arrays):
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
            xlabel="Age (years)"
            if ordered
            else "Cyclic label (fractional labels interpolate)",
            xticks=np.arange(levels) * spacing,
            xticklabels=np.arange(levels),
        )
    figure.colorbar(image, ax=list(axes[:, 0]), label="Curvature at unit centroid RMS")
    figure.savefig(output / f"evolution_curvature_{task}.png", dpi=150)
    plt.close(figure)

    figure = plt.figure(figsize=(5 * len(curves), 4.5), layout="constrained")
    shown = np.unique([0, len(names) // 2, len(names) - 1])
    for index, (name, fitted) in enumerate(curves.items(), start=1):
        axis = figure.add_subplot(1, len(curves), index, projection="3d")
        for depth in shown:
            row = fitted["per_depth"][depth]
            curve = np.asarray(row["spline_pca"])
            if not ordered:
                curve = np.vstack((curve, curve[0]))
            (line,) = axis.plot(*curve.T, label=names[depth])
            axis.scatter(
                *np.asarray(row["centroids_pca"]).T, color=line.get_color(), s=12
            )
        axis.set(title=name, xlabel="PC 1", ylabel="PC 2", zlabel="PC 3")
        axis.legend(fontsize=8)
    figure.savefig(output / f"evolution_spline_{task}.png", dpi=150)
    plt.close(figure)


def primary_curve(data, task):
    curves = data.get("ordered_curves" if task == "age" else "rings", {})
    return curves.get("Answer", {})


def plot_centroid_topology(result, output, task):
    import matplotlib.pyplot as plt

    curve = primary_curve(result, task)
    if "topology" not in curve:
        return
    rows = curve["per_depth"]
    topology = [row["topology"] for row in rows]
    figure, (persistence, shape) = plt.subplots(
        1, 2, figsize=(10, 3.8), layout="constrained"
    )
    persistence.plot(
        [row["longest_h1_over_rms"] for row in topology], ".-", label="Observed"
    )
    shuffled = [row["shuffled_h1_over_rms_p95"] for row in topology]
    if any(value is not None for value in shuffled):
        persistence.plot(shuffled, "--", label="Shuffled labels, 95th percentile")
    persistence.set(title="Centroid persistence", ylabel="Longest H1 lifetime / centroid RMS")
    persistence.legend(fontsize=8)
    field, title = (
        ("linearity", "Linearity")
        if task == "age"
        else ("first_harmonic_fraction", "First-harmonic fraction")
    )
    shape.plot([row[field] for row in rows], ".-")
    shape.set(title=title, ylabel="Fraction of centroid variance", ylim=(0, 1))
    for axis in (persistence, shape):
        depth_ticks(axis, result["depth_names"])
    figure.suptitle(f"{task} | original-space centroid topology")
    figure.savefig(output / f"evolution_topology_{task}.png", dpi=150)
    plt.close(figure)


def measure_evolution(states, labels, task, project, seed):
    group_key, groups = prompt_groups(labels)
    curves = curve_series(states, labels, task, groups, project, seed)
    return {
        "prompt_grouping": group_key,
        "seed": seed,
        "space": "Original activations except fitted maps (training-only shared PCA) and displayed splines (plot PCA).",
        "geometry": geometry_series(
            states, sample_indices(len(labels), 1024, seed), groups, seed
        ),
        "alignment": alignment_series(states, groups, seed),
        "ring_phase": PHASE.tolist(),
        "rings": {} if task == "age" else curves,
        **(
            {"age_grid": AGE_GRID.tolist(), "ordered_curves": curves}
            if task == "age"
            else {}
        ),
    }


def comparison_metadata(task, prompts, labels, run, *, source_prompts=None):
    prompt_format = run["prompt_format"]
    with_answer = run.get("with_answer", False)
    if prompt_format == "chat_template" or with_answer:
        if source_prompts is None or len(source_prompts) != len(prompts):
            raise ValueError("Comparison requires the original task prompts.")
        comparable_prompts = source_prompts
    elif task in {"age", "mod7"}:
        # Raw digit tasks may trim the separator at the tokenizer's answer boundary.
        comparable_prompts = [prompt.rstrip(" ") for prompt in prompts]
    else:
        comparable_prompts = prompts
    examples = json.dumps(
        list(zip(comparable_prompts, labels)),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    metadata = {
        "examples_sha256": hashlib.sha256(examples.encode("utf-8")).hexdigest(),
        "prompt_count": len(prompts),
        "prompt_format": prompt_format,
        "with_answer": with_answer,
        "mod7_trailing_space_trimmed": run.get("mod7_trailing_space_trimmed", False),
        **(
            {
                "age_trailing_space_trimmed": run.get(
                    "age_trailing_space_trimmed", False
                )
            }
            if task == "age"
            else {}
        ),
        "model": run["model"],
        "model_type": run["architecture"]["model_type"],
        "checkpoint": Path(run["model_dir"]).name,
        "loops": run.get("loops"),
        "blocks_per_loop": run.get("blocks_per_loop"),
        "prelude_blocks": run.get("prelude_blocks", 0),
        "architecture": run.get("architecture"),
        "pca_basis": run.get("pca_basis", "final"),
        **({"capture_state": run["capture_state"]} if "capture_state" in run else {}),
    }
    if prompt_format == "chat_template" or with_answer:
        rendered = json.dumps(prompts, ensure_ascii=False, separators=(",", ":"))
        metadata["rendered_prompts_sha256"] = hashlib.sha256(
            rendered.encode("utf-8")
        ).hexdigest()
    return metadata


def save_evolution(
    activations,
    labels,
    depth_names,
    depth_indices,
    output,
    task,
    project,
    *,
    seed,
    matched_states=None,
    within_loop_states=None,
    prompts=None,
    source_prompts=None,
    run=None,
):
    """Save metrics on native, matched, and optional within-loop block trajectories."""
    indices = np.arange(len(activations))[depth_indices]
    result = {
        "schema_version": 1,
        "task": task,
        "with_answer": bool(run and run.get("with_answer")),
        "capture_indices": indices.tolist(),
        "depth_names": [depth_names[index] for index in indices],
        **measure_evolution(activations[depth_indices], labels, task, project, seed),
    }
    if run is not None and prompts is not None:
        result["comparison"] = comparison_metadata(
            task, prompts, labels, run, source_prompts=source_prompts
        )
    if matched_states is not None:
        result["matched_blocks"] = {
            "block_counts": list(range(4, run["match_blocks"] + 1, 4)),
            **measure_evolution(matched_states, labels, task, project, seed),
        }
    if within_loop_states is not None:
        blocks_per_loop, loops = run["blocks_per_loop"], run["loops"]
        prelude = run.get("prelude_blocks", 0)
        if len(within_loop_states) != blocks_per_loop * loops:
            raise ValueError("Within-loop capture must contain every recurrent block.")
        trajectories = []
        for index in range(loops):
            print(f"Analyzing loop {index + 1}/{loops} block trajectory...", flush=True)
            start = index * blocks_per_loop
            trajectories.append(
                {
                    "loop": index + 1,
                    "block_counts": list(range(1, blocks_per_loop + 1)),
                    "executed_blocks": list(
                        range(prelude + start + 1, prelude + start + blocks_per_loop + 1)
                    ),
                    "depth_names": [
                        f"Loop {index + 1}, block {block}"
                        for block in range(1, blocks_per_loop + 1)
                    ],
                    **measure_evolution(
                        within_loop_states[start : start + blocks_per_loop],
                        labels, task, project, seed,
                    ),
                }
            )
        result["within_loops"] = {
            "blocks_per_loop": blocks_per_loop,
            "prelude_blocks": prelude,
            "loops": trajectories,
        }
    with (output / f"evolution_{task}.json").open("w", encoding="utf-8") as file:
        json.dump(
            result, file, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        file.write("\n")
    plot_evolution(result, output, task)
    if result["rings"] or result.get("ordered_curves"):
        plot_curves(result, output, task)
        plot_centroid_topology(result, output, task)


def load_comparison(paths):
    if not 2 <= len(paths) <= 4:
        raise ValueError("Supply one standard run and up to three recurrent runs.")
    runs = []
    for path in paths:
        with path.open(encoding="utf-8") as file:
            run = json.load(file)
        # Existing arithmetic results used the task name age2.
        if run.get("task") == "age2" and "ordered_curves" in run:
            run["task"] = "age"
        if "comparison" not in run or "matched_blocks" not in run:
            raise ValueError(
                f"{path} lacks comparison metrics. Rerun with --match-blocks."
            )
        if run["comparison"]["prompt_format"] not in {"raw", "chat_template"}:
            raise ValueError(f"{path} has an unsupported prompt format.")
        runs.append(run)
    first = runs[0]
    for run in runs[1:]:
        if run["task"] != first["task"]:
            raise ValueError("Comparison inputs must use the same task.")
        if run["comparison"].get("with_answer", False) != first["comparison"].get(
            "with_answer", False
        ):
            raise ValueError(
                "Comparison inputs must all use the same --with-answer setting."
            )
        if run["comparison"]["prompt_format"] != first["comparison"]["prompt_format"]:
            raise ValueError(
                "Comparison inputs must all use raw prompts or all use chat templates."
            )
        if (
            run["comparison"]["examples_sha256"]
            != first["comparison"]["examples_sha256"]
        ):
            raise ValueError(
                "Comparison inputs must have the same ordered prompts and labels."
            )
        if run["seed"] != first["seed"]:
            raise ValueError("Comparison inputs must use the same analysis seed.")
        if (
            run["matched_blocks"]["block_counts"]
            != first["matched_blocks"]["block_counts"]
        ):
            raise ValueError("Comparison inputs must use the same --match-blocks grid.")
    roles = [run["comparison"]["model"] for run in runs]
    if (
        roles.count("standard") != 1
        or len(set(roles)) != len(roles)
        or set(roles) - {"standard", "ouro", "huginn", "inkling"}
    ):
        raise ValueError(
            "Supply one standard run and at most one run each for Ouro, Huginn, and Inkling."
        )
    return sorted(
        runs,
        key=lambda run: ("standard", "ouro", "huginn", "inkling").index(
            run["comparison"]["model"]
        ),
    )


def comparison_label(run):
    info = run["comparison"]
    return f"{info['model']} ({info['checkpoint']})"


def comparison_title(run, view):
    format_label = (
        "native chat templates"
        if run["comparison"]["prompt_format"] == "chat_template"
        else "raw prompts"
    )
    title = f"{run['task']} | {view} | {format_label}"
    return (
        title + " | supplied answer" if run["comparison"].get("with_answer") else title
    )


def median_curvature(row, field):
    values = [value for value in row[field] if value is not None]
    return float(np.median(values)) if values else None


def plot_geometry_comparison(runs, output, *, matched):
    import matplotlib.pyplot as plt

    task = runs[0]["task"]
    figure, axes = plt.subplots(2, 5, figsize=(20, 7), layout="constrained")
    panels = (
        (
            "Participation ratio",
            lambda data: [
                row["participation_ratio"] for row in data["geometry"]["per_depth"]
            ],
        ),
        (
            "TwoNN dimension",
            lambda data: [row["twonn"] for row in data["geometry"]["per_depth"]],
        ),
    )
    ordered = task == "age"
    curvature_key = "unit_spread_curvature" if ordered else "unit_radius_curvature"
    shape_panels = (
        *curve_panels(ordered),
        ("Median curvature at unit centroid RMS", curvature_key),
    )
    xlabel = "Executed blocks" if matched else "Fraction of native analysis depth"
    for run in runs:
        data = run["matched_blocks"] if matched else run
        count = len(data["geometry"]["per_depth"])
        x = data["block_counts"] if matched else np.arange(1, count + 1) / count
        label = comparison_label(run)
        for axis, (title, values) in zip(axes.flat, panels):
            axis.plot(x, values(data), ".-", label=label)
            axis.set(title=title, xlabel=xlabel)
        curve = primary_curve(data, task)
        if not curve:
            continue
        rows = curve["per_depth"]
        for axis, (title, field) in zip(list(axes.flat)[2:], shape_panels):
            axis.set(title=title, xlabel=xlabel)
            if field == curvature_key:
                axis.plot(
                    x, [median_curvature(row, field) for row in rows], ".-", label=label
                )
            elif field in rows[0]:
                axis.plot(x, [row[field] for row in rows], ".-", label=label)
            else:
                (line,) = axis.plot(
                    x,
                    [row["thickness"][field]["median"] for row in rows],
                    ".-",
                    label=label,
                )
                axis.plot(
                    x,
                    [row["thickness"][field]["p90"] for row in rows],
                    "--",
                    color=line.get_color(),
                )
                axis.set_ylabel("Median (solid), p90 (dashed)")
    for axis in axes.flat:
        if not axis.lines:
            axis.set_visible(False)
        elif matched:
            ticks = runs[0]["matched_blocks"]["block_counts"]
            axis.set_xticks(ticks if len(ticks) <= 9 else ticks[::2])
        else:
            axis.set(xticks=[0.25, 0.5, 0.75, 1], xlim=(0, 1.02))
    axes[0, 0].legend(fontsize=8)
    view = "executed_blocks" if matched else "relative_depth"
    figure.suptitle(comparison_title(runs[0], xlabel))
    figure.savefig(output / f"{view}.png", dpi=150)
    plt.close(figure)


def plot_topology_comparison(runs, output):
    import matplotlib.pyplot as plt

    task = runs[0]["task"]
    if not all(
        "topology" in primary_curve(data, task)
        for run in runs
        for data in (run, run["matched_blocks"])
    ):
        return
    figure, (relative, matched) = plt.subplots(
        1, 2, figsize=(10, 3.8), layout="constrained", sharey=True
    )
    for run in runs:
        for axis, data in ((relative, run), (matched, run["matched_blocks"])):
            lifetimes = [
                row["topology"]["longest_h1_over_rms"]
                for row in primary_curve(data, task)["per_depth"]
            ]
            x = (
                data["block_counts"]
                if axis is matched
                else np.arange(1, len(lifetimes) + 1) / len(lifetimes)
            )
            axis.plot(x, lifetimes, ".-", label=comparison_label(run))
    relative.set(
        xlabel="Fraction of native analysis depth",
        ylabel="Longest H1 lifetime / centroid RMS",
    )
    matched.set(xlabel="Executed blocks")
    relative.legend(fontsize=8)
    figure.suptitle(comparison_title(runs[0], "original-space centroid topology"))
    figure.savefig(output / "centroid_topology.png", dpi=150)
    plt.close(figure)


def plot_transition_comparison(runs, output):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 4, figsize=(17, 7), layout="constrained")
    drift_fields = (
        ("Centroid shift / target spread", "centroid_shift_over_spread"),
        ("Relative change in pairwise distances", "relative_pairwise_distance_change"),
    )
    methods = ("identity", "translation", "orthogonal", "similarity", "ridge_affine")
    for index, run in enumerate(runs):
        data = run["matched_blocks"]
        x = data["block_counts"][1:]
        label, color = comparison_label(run), f"C{index}"
        for axis, (title, field) in zip(axes.flat, drift_fields):
            axis.plot(
                x,
                [row[field] for row in data["geometry"]["transitions"]],
                ".-",
                label=label,
                color=color,
            )
            axis.set(title=title)
        alignment = data["alignment"]
        for axis, method in zip(list(axes.flat)[2:], methods):
            axis.set(title=method.replace("_", " ").title(), ylabel="Held-out residual")
            for field, style in (
                ("per_transition_fit", ".-"),
                ("shared_map_leave_one_transition_out", "x--"),
            ):
                if rows := alignment.get(field):
                    axis.plot(x, [row[method] for row in rows], style, color=color)
    for axis in list(axes.flat)[:-1]:
        axis.set_xlabel("Ending block of four-block interval")
    axes[0, 0].legend(fontsize=8)
    axes[1, 3].axis("off")
    axes[1, 3].text(
        0.5,
        0.5,
        "Solid: fit per interval\nDashed: shared fit excluding interval",
        ha="center",
    )
    figure.suptitle(comparison_title(runs[0], "matched four-block transitions"))
    figure.savefig(output / "block_transitions.png", dpi=150)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser(
        "compare", help="Plot a standard baseline against recurrent runs."
    )
    compare.add_argument("runs", nargs="+", type=Path, metavar="evolution-json")
    compare.add_argument(
        "--output", type=Path,
        help="Comparison output directory within manifolds/; defaults to results/comparisons/<task>/.",
    )
    args = parser.parse_args(argv)
    try:
        runs = load_comparison(args.runs)
        root = Path(__file__).resolve().parent
        task = runs[0]["task"]
        base = root / "results" / "comparisons"
        expected = base / task
        baseline = runs[0]["comparison"]
        if not baseline["model_type"].startswith("qwen"):
            # Preserve existing Qwen paths; keep additional baselines separate.
            checkpoint = Path(baseline["checkpoint"]).name
            if checkpoint in {"", ".", ".."}:
                raise ValueError("Invalid standard checkpoint name.")
            expected /= checkpoint
        if runs[0]["comparison"]["prompt_format"] == "chat_template":
            expected /= "chat_template"
        if runs[0]["comparison"].get("with_answer"):
            expected /= "with_answer"
        output = (args.output.expanduser() if args.output else expected).resolve()
        if (
            not task.isidentifier()
            or not output.is_relative_to(root)
            or (args.output is None and output != expected)
        ):
            raise ValueError("Invalid comparison task or result directory.")
    except (KeyError, OSError, TypeError, ValueError) as error:
        compare.error(str(error))
    import matplotlib

    matplotlib.use("Agg")
    output.mkdir(parents=True, exist_ok=True)
    for matched in (False, True):
        plot_geometry_comparison(runs, output, matched=matched)
    plot_transition_comparison(runs, output)
    plot_topology_comparison(runs, output)
    print(f"Saved comparison plots to {output}")


if __name__ == "__main__":
    main()
