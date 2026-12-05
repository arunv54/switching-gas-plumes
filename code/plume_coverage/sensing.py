"""On-board concentration sensor model.

Each robot reads the true concentration at its own position plus white
Gaussian noise:  z = phi_true(p) + v,  v ~ N(0, noise_std^2).
The true field is hidden inside the sensor; robots only see the readings.
"""

from __future__ import annotations

import numpy as np

from .density import GaussianPlumeField


class ConcentrationSensor:
    def __init__(self, true_field: GaussianPlumeField, noise_std: float = 0.05,
                 seed: int | None = None):
        self._field = true_field
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(seed)

    def set_field(self, true_field: GaussianPlumeField) -> None:
        """A new release: the sensor now measures the new (still hidden) field."""
        self._field = true_field

    def read(self, positions: np.ndarray) -> np.ndarray:
        """Noisy readings for an (N, 2) array of robot positions -> (N,)."""
        p = np.atleast_2d(positions)
        return self._field(p) + self._rng.normal(0.0, self.noise_std, size=p.shape[0])
