"""Importance (density) field: isotropic Gaussian mixture plus a constant floor.

    phi(q) = floor + sum_i w_i * exp(-||q - mu_i||^2 / (2 sigma_i^2))

The class is deliberately parameter-driven so that Step 2 can construct it
from *estimated* parameters (mu_hat, sigma_hat^2) instead of the true ones.
"""

from __future__ import annotations

from typing import Sequence
import numpy as np

from .config import DensityConfig


class GaussianPlumeField:
    def __init__(self, means: Sequence[Sequence[float]], variances: Sequence[float],
                 weights: Sequence[float] | None = None, floor: float = 0.02):
        self.means = np.asarray(means, dtype=float).reshape(-1, 2)
        self.variances = np.asarray(variances, dtype=float).reshape(-1)
        k = self.means.shape[0]
        if self.variances.shape[0] != k:
            raise ValueError("need one variance per plume")
        if np.any(self.variances <= 0):
            raise ValueError("variances must be positive")
        self.weights = (np.ones(k) if weights is None
                        else np.asarray(weights, dtype=float).reshape(-1))
        if self.weights.shape[0] != k:
            raise ValueError("need one weight per plume")
        if floor < 0:
            raise ValueError("floor must be non-negative")
        self.floor = float(floor)

    @classmethod
    def from_config(cls, cfg: DensityConfig) -> "GaussianPlumeField":
        return cls(
            means=[p.mean for p in cfg.plumes],
            variances=[p.variance for p in cfg.plumes],
            weights=[p.weight for p in cfg.plumes],
            floor=cfg.floor,
        )

    @property
    def n_plumes(self) -> int:
        return self.means.shape[0]

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Evaluate phi at an (M, 2) array of points -> (M,) array."""
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        d2 = ((pts[:, None, :] - self.means[None, :, :]) ** 2).sum(axis=2)  # (M, K)
        return self.floor + (self.weights * np.exp(-d2 / (2.0 * self.variances))).sum(axis=1)

    def __repr__(self) -> str:
        parts = [f"(mu=({m[0]:.3f}, {m[1]:.3f}), var={v:.4f}, w={w:.2f})"
                 for m, v, w in zip(self.means, self.variances, self.weights)]
        return f"GaussianPlumeField(floor={self.floor}, plumes=[{', '.join(parts)}])"


def single_plume_field(field: GaussianPlumeField, m: int, floor: float = 0.0) -> GaussianPlumeField:
    """Density of plume m alone (used by the robots tracking plume m)."""
    return GaussianPlumeField(field.means[m:m + 1], field.variances[m:m + 1],
                              field.weights[m:m + 1], floor=floor)


class SurveyField:
    """Background density for surveyors: ~1 everywhere except near the plumes.

        phi_s(q) = floor + (1 - floor) * (1 - max_m exp(-||q - mu_m||^2 / (2 (kappa sigma_m)^2)))

    Surveyors spread over the free area and stay off the plumes, so the
    "max robots per plume" limit is not broken by surveyors.
    """

    def __init__(self, field: GaussianPlumeField, exclusion_scale: float = 1.5, floor: float = 0.02):
        self.means = field.means.copy()
        self.variances = field.variances.copy()
        self.scale = exclusion_scale
        self.floor = floor

    def __call__(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        if self.means.shape[0] == 0:
            return np.ones(pts.shape[0])
        d2 = ((pts[:, None, :] - self.means[None, :, :]) ** 2).sum(axis=2)
        g = np.exp(-d2 / (2.0 * (self.scale ** 2) * self.variances)).max(axis=1)
        return self.floor + (1.0 - self.floor) * (1.0 - g)


class VisitMap:
    """Coarse map of the last time each cell was visited (by this robot or, through
    max-consensus with neighbours, by anyone). Used to drive exploration."""

    def __init__(self, arena, cell: float = 0.2, t_init: float = -1e3):
        self.arena = arena
        self.cell = cell
        self.nx = int(np.ceil((arena.x_max - arena.x_min) / cell))
        self.ny = int(np.ceil((arena.y_max - arena.y_min) / cell))
        self.last = np.full((self.ny, self.nx), t_init)

    def index(self, points: np.ndarray):
        pts = np.atleast_2d(points)
        ix = np.clip(((pts[:, 0] - self.arena.x_min) / self.cell).astype(int), 0, self.nx - 1)
        iy = np.clip(((pts[:, 1] - self.arena.y_min) / self.cell).astype(int), 0, self.ny - 1)
        return iy, ix

    def visit(self, p: np.ndarray, t: float, radius: float = 0.15) -> None:
        """Mark cells within ``radius`` of p as seen at time t (sensor footprint)."""
        iy, ix = self.index(p)
        r = int(np.ceil(radius / self.cell))
        y0, y1 = max(0, iy[0] - r), min(self.ny, iy[0] + r + 1)
        x0, x1 = max(0, ix[0] - r), min(self.nx, ix[0] + r + 1)
        if self.cell <= radius / 2:   # fine map: mark only the cells whose centre is inside the footprint
            cx = self.arena.x_min + (np.arange(x0, x1) + 0.5) * self.cell
            cy = self.arena.y_min + (np.arange(y0, y1) + 0.5) * self.cell
            pp = np.atleast_2d(p)[0]
            inside = (cx[None, :] - pp[0]) ** 2 + (cy[:, None] - pp[1]) ** 2 <= radius ** 2
            blk = self.last[y0:y1, x0:x1]
            blk[inside] = t
        else:                          # coarse map (default): the whole block of cells
            self.last[y0:y1, x0:x1] = t

    def merge(self, other: "VisitMap") -> None:
        np.maximum(self.last, other.last, out=self.last)

    def staleness(self, points: np.ndarray, t: float, horizon: float) -> np.ndarray:
        iy, ix = self.index(points)
        return np.clip((t - self.last[iy, ix]) / horizon, 0.0, 1.0)


class LloydSearchField:
    """Density for the easy version (every robot runs Lloyd on it):

        phi(q) = sum_m exp(-||q - mu_hat_m||^2 / (2 sigma_hat_m^2))  +  w_s (eps_s + staleness(q))

    first term: the robot's OWN estimated fumes (strength 1, no floor) -> robots gather on fumes;
    second term: areas nobody has sensed recently (visit map, gossiped) weigh more -> robots
    keep searching. Before any fume is known only the staleness term is present.
    """

    def __init__(self, belief, visit_map: VisitMap, t: float, horizon: float,
                 stale_weight: float = 1.0, eps: float = 0.05):
        self.belief = belief            # GaussianPlumeField of the robot's confirmed fumes, or None
        self.vmap = visit_map
        self.t = t
        self.horizon = horizon
        self.w = stale_weight
        self.eps = eps

    def __call__(self, points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(points)
        out = self.w * (self.eps + self.vmap.staleness(pts, self.t, self.horizon))
        if self.belief is not None:
            out = out + (self.belief(pts) - self.belief.floor)
        return out


class ExplorationField:
    """Surveyor density with exploration:

        phi_e(q) = phi_s(q) * (eps_e + staleness(q))

    where phi_s keeps surveyors off the known fumes (SurveyField, or 1 if none is known)
    and staleness in [0, 1] grows with the time since anyone measured near q.
    """

    def __init__(self, survey_field, visit_map: VisitMap, t: float, horizon: float, eps: float = 0.05):
        self.survey = survey_field
        self.vmap = visit_map
        self.t = t
        self.horizon = horizon
        self.eps = eps

    def __call__(self, points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(points)
        base = np.ones(pts.shape[0]) if self.survey is None else self.survey(pts)
        return base * (self.eps + self.vmap.staleness(pts, self.t, self.horizon))
