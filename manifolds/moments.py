"""Compact conditional moments for any discrete task variable."""

from pathlib import Path
import numpy as np


class ConditionSummary:
    """Keep counts, sums, and squared norms instead of individual activations.

    Fit and held-out accumulators stay separate. Squared norms retain the mean
    within-condition variance without a hidden_size-squared covariance matrix.
    """

    def __init__(self, condition_values: dict[str, list[int]], fit_groups: set[str]):
        self.condition_values = condition_values
        self.fit_groups = fit_groups
        self.statistics: dict[str, np.ndarray] = {}
        self._lookup = {
            name: {value: i for i, value in enumerate(values)}
            for name, values in condition_values.items()
        }

    def update(self, example: dict, rows: list[dict], states: np.ndarray) -> None:
        if states.ndim != 3 or states.shape[1] != len(rows):
            raise ValueError("States must be [depth, observations, hidden size].")
        partition = "fit" if example["group_id"] in self.fit_groups else "held_out"
        depth, _, hidden = states.shape
        for variable, values in self.condition_values.items():
            prefix = f"{partition}__{variable}__"
            if prefix + "counts" not in self.statistics:
                self.statistics[prefix + "counts"] = np.zeros(
                    len(values), dtype=np.int64
                )
                self.statistics[prefix + "sums"] = np.zeros(
                    (depth, len(values), hidden), dtype=np.float64
                )
                self.statistics[prefix + "sum_squared_norms"] = np.zeros(
                    (depth, len(values)), dtype=np.float64
                )
            for observation, row in enumerate(rows):
                if row.get(variable) is None:
                    continue
                condition = self._lookup[variable][row[variable]]
                vectors = states[:, observation, :].astype(np.float64)
                self.statistics[prefix + "counts"][condition] += 1
                self.statistics[prefix + "sums"][:, condition] += vectors
                self.statistics[prefix + "sum_squared_norms"][:, condition] += (
                    np.square(vectors).sum(axis=-1)
                )

    def save(self, path: Path) -> None:
        if not self.statistics:
            raise ValueError("No observations were collected.")
        np.savez_compressed(path, **self.statistics)
