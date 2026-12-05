"""Voronoi utilities.

Two kinds of functions live here:

1. **Local (per-robot) computations** used by the decentralized controller.
   A robot only ever passes its *own* position and the positions it received
   from its neighbours. Nothing in these functions sees the whole team.

2. **Communication-graph emulation and plotting helpers** used by the
   simulator / visualiser. These *do* look at all positions, because the
   simulator has to decide who can hear whom (in hardware this is decided by
   physics / radio range, not by a central computer).
"""

from __future__ import annotations

from typing import List, Optional, Set
import numpy as np
from scipy.spatial import Delaunay, Voronoi
from scipy.spatial import QhullError

from .config import ArenaConfig


# ---------------------------------------------------------------------------
# 1. Local computations (what each robot runs on board)
# ---------------------------------------------------------------------------

def local_cell_mask(p_self: np.ndarray, p_neighbors: np.ndarray, grid_points: np.ndarray,
                    limit_radius: Optional[float] = None) -> np.ndarray:
    """Boolean mask of grid points that belong to this robot's Voronoi cell.

    A grid point q is in the cell iff ||q - p_self|| <= ||q - p_n|| for every
    neighbour n. If ``limit_radius`` is given the cell is additionally
    intersected with the disc B(p_self, limit_radius) (r-limited Voronoi cell).
    """
    p_self = np.asarray(p_self, dtype=float)
    p_neighbors = np.asarray(p_neighbors, dtype=float).reshape(-1, 2)
    mask = np.ones(grid_points.shape[0], dtype=bool)
    if p_neighbors.shape[0]:
        # ||q-p||^2 <= ||q-n||^2  <=>  (n - p)·q <= (||n||^2 - ||p||^2) / 2   (half-planes)
        A = p_neighbors - p_self                                        # (K, 2)
        b = 0.5 * ((p_neighbors ** 2).sum(axis=1) - (p_self ** 2).sum())  # (K,)
        mask = (grid_points @ A.T <= b).all(axis=1)
    if limit_radius is not None:
        mask &= ((grid_points - p_self) ** 2).sum(axis=1) <= limit_radius ** 2
    return mask


def cell_mass_and_centroid(mask: np.ndarray, grid_points: np.ndarray, phi_values: np.ndarray,
                           cell_area: float):
    """Mass M_V = ∫_V phi dq and centroid C_V = (1/M_V) ∫_V q phi dq of one cell."""
    w = phi_values[mask]
    mass = w.sum() * cell_area
    if mass <= 0.0:
        return 0.0, None
    centroid = (grid_points[mask] * w[:, None]).sum(axis=0) * cell_area / mass
    return mass, centroid


# ---------------------------------------------------------------------------
# 2. Communication-graph emulation (simulator side)
# ---------------------------------------------------------------------------

def delaunay_neighbors(positions: np.ndarray) -> List[Set[int]]:
    """Voronoi neighbours of every robot (= edges of the Delaunay triangulation).

    Emulates the neighbour-discovery step of a decentralized Lloyd algorithm.
    Since a Voronoi cell is fully determined by its Delaunay neighbours, a
    robot that knows only these positions computes its exact cell.
    """
    n = positions.shape[0]
    nbrs: List[Set[int]] = [set() for _ in range(n)]
    if n < 2:
        return nbrs
    if n < 4:
        for i in range(n):
            nbrs[i] = set(range(n)) - {i}
        return nbrs
    try:
        tri = Delaunay(positions)
    except QhullError:  # degenerate (e.g. collinear) -> fall back to all-to-all
        for i in range(n):
            nbrs[i] = set(range(n)) - {i}
        return nbrs
    indptr, indices = tri.vertex_neighbor_vertices
    for i in range(n):
        nbrs[i] = set(indices[indptr[i]:indptr[i + 1]].tolist())
    return nbrs


def radius_neighbors(positions: np.ndarray, radius: float) -> List[Set[int]]:
    """Robots within ``radius`` of each other can communicate (disc model)."""
    d = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    n = positions.shape[0]
    return [set(np.flatnonzero((d[i] <= radius) & (np.arange(n) != i)).tolist())
            for i in range(n)]


# ---------------------------------------------------------------------------
# 3. Plotting helper: exact bounded Voronoi polygons
# ---------------------------------------------------------------------------

def bounded_voronoi_polygons(positions: np.ndarray, arena: ArenaConfig) -> List[np.ndarray]:
    """Voronoi polygons clipped to the rectangle, via the mirror-point trick.

    Each point is reflected across the four walls; the Voronoi diagram of the
    5N points has the original N cells exactly clipped to the rectangle.
    Used for visualisation only.
    """
    p = np.asarray(positions, dtype=float)
    a = arena
    left = p.copy();   left[:, 0] = 2 * a.x_min - p[:, 0]
    right = p.copy();  right[:, 0] = 2 * a.x_max - p[:, 0]
    down = p.copy();   down[:, 1] = 2 * a.y_min - p[:, 1]
    up = p.copy();     up[:, 1] = 2 * a.y_max - p[:, 1]
    pts = np.vstack([p, left, right, down, up])
    try:
        vor = Voronoi(pts)
    except QhullError:
        return [np.empty((0, 2)) for _ in range(len(p))]
    polys = []
    for i in range(len(p)):
        region = vor.regions[vor.point_region[i]]
        if -1 in region or len(region) == 0:
            polys.append(np.empty((0, 2)))
            continue
        polys.append(vor.vertices[region])
    return polys
