"""Decentralized collision avoidance with control barrier functions (single integrator).

For each nearby robot j, robot i enforces its half of the pairwise constraint

    h_ij = ||p_i - p_j||^2 - D_s^2 >= 0,
    -2 (p_i - p_j) . u_i <= (gamma / 2) h_ij,

(the same split Robotarium's barrier certificates use). The nominal velocity is
projected onto the intersection of these half-planes by repeated projection.
u = 0 always satisfies every robot-robot constraint (h_ij >= 0), so scaling the
result down for speed saturation keeps it safe.

**No-entry zones** (used to enforce "at most 3 robots per plume"): a robot not
assigned to plume m treats the disc B(mu_m, R_m) as a static obstacle,

    h = ||p_i - mu_m||^2 - R_m^2,   -2 (p_i - mu_m) . u_i <= gamma h.

If the robot is already inside (h < 0) the constraint forces it outwards.
"""

from __future__ import annotations

import numpy as np


def barrier_filter(u_nom: np.ndarray, p_self: np.ndarray, p_others: np.ndarray,
                   safety_distance: float, gamma: float, n_passes: int = 20,
                   zone_centers: np.ndarray | None = None,
                   zone_radii: np.ndarray | None = None) -> np.ndarray:
    u = np.asarray(u_nom, dtype=float).copy()
    p_others = np.asarray(p_others, dtype=float).reshape(-1, 2)
    diff = p_self - p_others                          # (K, 2)
    A = -2.0 * diff                                   # a_j . u <= b_j
    h = (diff ** 2).sum(axis=1) - safety_distance ** 2
    b = 0.5 * gamma * np.maximum(h, 0.0)              # if already too close, allow no approach
    if zone_centers is not None and len(zone_centers):
        zc = np.asarray(zone_centers, dtype=float).reshape(-1, 2)
        zr = np.asarray(zone_radii, dtype=float).reshape(-1)
        dz = p_self - zc
        A = np.vstack([A, -2.0 * dz])
        b = np.concatenate([b, gamma * ((dz ** 2).sum(axis=1) - zr ** 2)])
    if A.shape[0] == 0:
        return u
    u = _project(u, A, b, n_passes)
    # Collision avoidance has priority over the no-entry zones: if the two sets conflict (e.g. a
    # zone pushes a robot out towards a neighbour), finish with the robot-robot constraints only.
    n_rob = p_others.shape[0]
    if n_rob and A.shape[0] > n_rob and np.any(A[:n_rob] @ u - b[:n_rob] > 1e-9):
        u = _project(u, A[:n_rob], b[:n_rob], n_passes)
    return u


def _project(u: np.ndarray, A: np.ndarray, b: np.ndarray, n_passes: int) -> np.ndarray:
    """Cyclic projections onto the half-planes a_j . u <= b_j."""
    for _ in range(n_passes):
        viol = A @ u - b
        if np.all(viol <= 1e-12):
            break
        for j in np.flatnonzero(viol > 1e-12):
            a = A[j]
            nrm2 = a @ a
            if nrm2 > 1e-12:
                u = u - max(0.0, (a @ u - b[j])) / nrm2 * a
    return u
