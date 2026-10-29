"""Document splits and compact, training-only character-count statistics."""

from pathlib import Path

import numpy as np


def document_split(
    document_ids: list[str], seed: int, test_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Keep all widths and positions of a source document in one partition."""
    documents = sorted(set(document_ids))
    if len(documents) < 4:
        raise ValueError(
            "At least four distinct source documents are required for held-out analysis."
        )
    if not 0 < test_fraction < 1:
        raise ValueError("--test-fraction must be between zero and one.")
    shuffled = np.random.default_rng(seed).permutation(documents)
    number_test = min(len(documents) - 2, max(1, round(len(documents) * test_fraction)))
    test_documents = set(shuffled[:number_test])
    test = np.array([document in test_documents for document in document_ids])
    return ~test, test


class CountSummary:
    """Accumulate sums in float64; never retain individual residual vectors."""

    def __init__(self, training_documents: set[str], min_lines: int, max_count: int):
        self.training_documents = training_documents
        self.min_lines = min_lines
        self.max_count = max_count
        self.sums: dict[int, np.ndarray] = {}
        self.frequencies: dict[int, int] = {}

    def update(self, document_id: str, rows: list[dict], states: np.ndarray) -> None:
        if document_id not in self.training_documents:
            return
        by_count: dict[int, list[int]] = {}
        for index, row in enumerate(rows):
            if (
                row["valid_for_geometry"]
                and row["completed_lines"] >= self.min_lines
                and row["char_count"] <= self.max_count
            ):
                by_count.setdefault(row["char_count"], []).append(index)
        for count, indices in by_count.items():
            total = states[:, indices, :].sum(axis=1, dtype=np.float64)
            if count in self.sums:
                self.sums[count] += total
            else:
                self.sums[count] = total
            self.frequencies[count] = self.frequencies.get(count, 0) + len(indices)

    def save(self, path: Path) -> None:
        if not self.sums:
            raise ValueError(
                "No training positions passed the compact geometry filters."
            )
        counts = sorted(self.sums)
        np.savez_compressed(
            path,
            counts=np.array(counts, dtype=np.int64),
            frequencies=np.array([self.frequencies[count] for count in counts]),
            sums=np.stack([self.sums[count] for count in counts], axis=1),
        )


def load_count_means(
    path: Path, loops: int, minimum_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return labels and [loops, counts, hidden size] training means."""
    with np.load(path, allow_pickle=False) as archive:
        counts = archive["counts"]
        frequencies = archive["frequencies"]
        sums = archive["sums"]
    if (
        counts.ndim != 1
        or frequencies.shape != counts.shape
        or sums.ndim != 3
        or sums.shape[:2] != (loops, len(counts))
        or np.any(frequencies <= 0)
        or not np.isfinite(sums).all()
    ):
        raise ValueError("Invalid compact count summary.")
    keep = frequencies >= minimum_samples
    if keep.sum() < 4:
        raise ValueError(
            "Fewer than four populated count bins. Collect more documents or lower --min-count-samples."
        )
    return counts[keep], sums[:, keep] / frequencies[keep, None]
