"""Running observation statistics.

The observation entries have different scales (positions ~0.5 m, velocities ~0.3 m/s, relative positions ~0.1 m);
normalising them with running statistics usually makes learning faster. If you use it, the statistics are saved in
the checkpoint (``panda_rl.checkpoint``) and applied by the common policy interface as::

    x = clip((obs - mean) / sqrt(var + 1e-8), -clip, clip)

so :meth:`RunningMeanStd.normalize` must compute exactly this; the same normalisation is then used in training and
evaluation.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-8


class RunningMeanStd:
    """Mean and (population) variance of all samples seen so far, per dimension.

    Attributes (``float64`` NumPy arrays of shape ``shape``, and a float):
        mean: running mean, initially zeros.
        var: running variance, initially ones.
        count: number of samples, initially ``epsilon`` (a tiny pseudo-count that avoids division by zero).
    """

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        """Merge a batch of samples into the statistics.

        Use the parallel combination of the batch mean/variance with the running ones, so that after any sequence
        of updates ``mean``/``var`` equal (up to the tiny initial pseudo-count) the mean and population variance of
        all samples seen. Do not store the samples.

        Args:
            x: Batch of shape ``(B, *shape)`` with ``B >= 1``.
        """
        x = np.asarray(x, dtype=np.float64)
        n = x.shape[0]
        delta = x.mean(axis=0) - self.mean
        total = self.count + n
        # sums of squared deviations of both parts, plus the shift between their means
        m2 = self.var * self.count + x.var(axis=0) * n + delta ** 2 * self.count * n / total
        self.mean = self.mean + delta * n / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        """Normalize the input using the current mean and variance.

        Computes ``clip((x - mean) / sqrt(var + 1e-8), -clip, clip)`` with the current statistics (they are not
        updated).

        Args:
            x: Input values of shape ``(..., *shape)``.
            clip: Maximum absolute value of the result.

        Returns:
            The normalized values as ``float32``, same shape as ``x``.
        """
        z = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + EPS)
        return np.clip(z, -clip, clip).astype(np.float32)

    def state_dict(self) -> dict:
        """The statistics as ``{"mean": array, "var": array, "count": float}`` (copies)."""
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": float(self.count)}

    def load_state_dict(self, state: dict) -> None:
        """Restore the statistics from the output of :meth:`state_dict`."""
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self.var = np.asarray(state["var"], dtype=np.float64).copy()
        self.count = float(state["count"])
