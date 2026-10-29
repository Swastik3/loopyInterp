"""Task-independent geometry of latent-conditioned hidden-state means.

Callers own the task labels and analysis-fit/held-out split. In particular, pass
only analysis-fit means to ``analyze_centroids`` so the shared PCA coordinates do
not use held-out examples. These summaries describe centroid geometry; neither a
low participation ratio nor a smooth projection establishes a manifold.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def condition_means(
    states: np.ndarray, labels: np.ndarray, minimum_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Average states within sufficiently populated discrete label bins."""
    conditions, frequencies = np.unique(labels, return_counts=True)
    conditions = conditions[frequencies >= minimum_samples]
    if len(conditions) < 4:
        raise ValueError(
            "Fewer than four populated condition bins. Collect more examples or "
            "lower the minimum samples per condition."
        )
    means = np.stack(
        [states[labels == condition].mean(axis=0) for condition in conditions]
    )
    return conditions, means


def fit_subspace(
    means: np.ndarray, rank: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a centroid subspace; participation ratio describes its spectrum.

    The returned spectrum contains variance fractions for every singular value,
    while the returned orthonormal basis is limited to the requested and
    numerically supported rank. The centroid mean is not included in the basis.
    """
    means = np.asarray(means)
    if means.ndim != 2 or min(means.shape) < 1:
        raise ValueError("Means must have shape [conditions, hidden_size].")
    if not np.issubdtype(means.dtype, np.floating):
        means = means.astype(np.float64)
    if not np.isfinite(means).all():
        raise ValueError("Means contain non-finite values.")
    if not isinstance(rank, (int, np.integer)) or rank < 1:
        raise ValueError("Subspace rank must be a positive integer.")
    centered = means - means.mean(axis=0)
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    tolerance = np.finfo(centered.dtype).eps * max(centered.shape) * singular_values[0]
    supported_rank = int(np.count_nonzero(singular_values > tolerance))
    if supported_rank < 1:
        raise ValueError("Condition means have zero variance.")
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
    """Fit a standardized ridge probe and evaluate on the supplied held-out mask."""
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


def normalized_pairwise_distances(means: np.ndarray) -> np.ndarray:
    """Return centroid distances with off-diagonal root-mean-square distance one.

    Translation, rotation, and uniform scaling leave this geometry unchanged.
    Distances retain condition ordering, so they can be compared across models
    even when the hidden dimensions differ. All-identical means are undefined.
    """
    means = np.asarray(means, dtype=np.float64)
    if means.ndim != 2 or len(means) < 2 or means.shape[1] < 1:
        raise ValueError("At least two nonempty condition means are required.")
    if not np.isfinite(means).all():
        raise ValueError("Means contain non-finite values.")
    centered = means - means.mean(axis=0)
    norms = np.square(centered).sum(axis=1)
    squared_distances = norms[:, None] + norms[None, :] - 2 * centered @ centered.T
    np.maximum(squared_distances, 0, out=squared_distances)
    np.fill_diagonal(squared_distances, 0)
    count = len(means)
    scale_squared = squared_distances.sum() / (count * (count - 1))
    if scale_squared <= 0 or not np.isfinite(scale_squared):
        raise ValueError("Condition means have zero or non-finite distance scale.")
    return np.sqrt(squared_distances / scale_squared)


def analyze_centroids(means: np.ndarray, rank: int = 5) -> dict:
    """Describe condition geometry across layers or recurrent boundaries.

    ``means`` has shape [depth, conditions, hidden_size], with the same condition
    order at every depth and at least three conditions. Shared PCA is fit to the
    pooled input centroids. Supply analysis-fit centroids only; held-out centroids
    can subsequently be projected with the returned center and basis. Large
    pooled matrices use deterministic randomized PCA for visualization; all
    per-depth spectra and subspaces still use exact SVD. The chosen visualization
    solver is reported in ``shared_pca_solver``.

    Principal angles compare subspaces in the model's native coordinates. Every
    comparison uses the same rank, limited by the smallest supported depth rank.
    A changed angle can therefore reflect a rotation without lost information;
    normalized pairwise distances describe shape independently of that rotation.
    """
    means = np.asarray(means, dtype=np.float64)
    if means.ndim != 3:
        raise ValueError("Means must have shape [depth, conditions, hidden_size].")
    depth_count, condition_count, hidden_size = means.shape
    if depth_count < 1 or condition_count < 3 or hidden_size < 1:
        raise ValueError("Need a depth, at least three conditions, and a hidden dimension.")
    if not np.isfinite(means).all():
        raise ValueError("Means contain non-finite values.")

    fits = [fit_subspace(depth_means, rank) for depth_means in means]
    bases = [fit[0] for fit in fits]
    comparison_rank = min(basis.shape[1] for basis in bases)
    angle_matrix = np.zeros((depth_count, depth_count))
    for left in range(depth_count):
        for right in range(left + 1, depth_count):
            angles = subspace_angles(
                bases[left][:, :comparison_rank], bases[right][:, :comparison_rank]
            )
            angle_matrix[left, right] = angle_matrix[right, left] = np.degrees(angles).mean()

    pooled = means.reshape(-1, hidden_size)
    component_count = min(3, hidden_size, len(pooled) - 1)
    visualization_solver = (
        "randomized" if min(pooled.shape) > 64 and pooled.size >= 250_000 else "full"
    )
    shared_pca = PCA(
        n_components=component_count,
        svd_solver=visualization_solver,
        random_state=0,
        iterated_power=7,
    ).fit(pooled)
    coordinates = shared_pca.transform(pooled).reshape(
        depth_count, condition_count, component_count
    )
    distances = np.stack([normalized_pairwise_distances(values) for values in means])

    return {
        "centers": means.mean(axis=1),
        "bases": bases,
        "spectra": np.stack([fit[1] for fit in fits]),
        "participation_ratio": np.array([fit[2] for fit in fits]),
        "shared_pca_basis": shared_pca.components_.T,
        "shared_pca_center": shared_pca.mean_,
        "shared_pca_variance_ratio": shared_pca.explained_variance_ratio_,
        "shared_pca_solver": visualization_solver,
        "coordinates": coordinates,
        "normalized_pairwise_distances": distances,
        "comparison_subspace_rank": comparison_rank,
        "mean_principal_angles_degrees": angle_matrix,
    }
