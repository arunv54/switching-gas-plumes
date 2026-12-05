"""Discretised workspace used for numerical integration over Voronoi cells."""

from __future__ import annotations

import numpy as np

from .config import ArenaConfig


class GridDomain:
    """Uniform grid of cell-centre sample points covering the rectangular arena.

    Integrals are approximated as  ∫_V f(q) dq ≈ Σ_{q_k ∈ V} f(q_k) * dA.
    """

    def __init__(self, arena: ArenaConfig):
        self.arena = arena
        h = arena.grid_resolution
        self.xs = np.arange(arena.x_min + h / 2, arena.x_max, h)
        self.ys = np.arange(arena.y_min + h / 2, arena.y_max, h)
        X, Y = np.meshgrid(self.xs, self.ys)  # shape (ny, nx)
        self.X, self.Y = X, Y
        self.points = np.column_stack([X.ravel(), Y.ravel()])  # (M, 2)
        self.cell_area = h * h

    @property
    def shape(self):
        return self.X.shape

    def contains(self, p: np.ndarray) -> np.ndarray:
        a = self.arena
        p = np.atleast_2d(p)
        return ((p[:, 0] >= a.x_min) & (p[:, 0] <= a.x_max)
                & (p[:, 1] >= a.y_min) & (p[:, 1] <= a.y_max))

    def clip(self, p: np.ndarray, margin: float = 0.0) -> np.ndarray:
        a = self.arena
        out = np.array(p, dtype=float, copy=True)
        out[..., 0] = np.clip(out[..., 0], a.x_min + margin, a.x_max - margin)
        out[..., 1] = np.clip(out[..., 1], a.y_min + margin, a.y_max - margin)
        return out
