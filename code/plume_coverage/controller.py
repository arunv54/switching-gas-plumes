"""Decentralized Lloyd (centroidal Voronoi) coverage controller.

For robot j with Voronoi cell V_j and density phi:

    M_j = ∫_{V_j} phi(q) dq
    C_j = (1 / M_j) ∫_{V_j} q phi(q) dq
    u_j = -k (p_j - C_j)

This is gradient descent on the locational cost
    H(p) = Σ_j ∫_{V_j} ||q - p_j||^2 phi(q) dq,
since ∂H/∂p_j = 2 M_j (p_j - C_j)  (Cortes, Martinez, Karatas, Bullo 2004).

Every call to :meth:`LloydCoverageController.compute` uses only the calling
robot's own position and the positions of the robots it can hear.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from .domain import GridDomain
from .voronoi import local_cell_mask, cell_mass_and_centroid


@dataclass
class ControlOutput:
    velocity: np.ndarray        # (2,) commanded velocity (before saturation)
    centroid: np.ndarray        # (2,) centroid of the robot's (local) cell
    mass: float                 # density mass of the cell


class LloydCoverageController:
    def __init__(self, domain: GridDomain, density, gain: float = 1.0,
                 comm_radius: Optional[float] = None):
        self.domain = domain
        self.gain = gain
        self.comm_radius = comm_radius
        self.set_density(density)

    def set_density(self, density) -> None:
        """Swap in a new density (Step 2: plug in the estimated field here)."""
        self.density = density
        self.phi_grid = density(self.domain.points)

    def compute(self, p_self: np.ndarray, p_neighbors: np.ndarray) -> ControlOutput:
        limit = None if self.comm_radius is None else 0.5 * self.comm_radius
        mask = local_cell_mask(p_self, p_neighbors, self.domain.points, limit_radius=limit)
        mass, centroid = cell_mass_and_centroid(mask, self.domain.points, self.phi_grid,
                                                self.domain.cell_area)
        if centroid is None:  # empty cell (can only happen with tiny r-limited cells)
            return ControlOutput(np.zeros(2), np.array(p_self, dtype=float), 0.0)
        u = -self.gain * (np.asarray(p_self) - centroid)
        return ControlOutput(u, centroid, mass)
