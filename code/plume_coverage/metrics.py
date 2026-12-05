"""Performance metrics (computed by the simulator for logging/analysis only;
the robots never use these global quantities)."""

from __future__ import annotations

from typing import Dict, List
import numpy as np


def coverage_cost(positions: np.ndarray, grid_points: np.ndarray, phi_grid: np.ndarray,
                  cell_area: float) -> float:
    """Locational cost H(p) = Σ_j ∫_{V_j} ||q - p_j||^2 phi(q) dq."""
    q2 = (grid_points ** 2).sum(axis=1)
    d2 = q2[:, None] - 2.0 * grid_points @ positions.T + (positions ** 2).sum(axis=1)[None, :]
    return float((np.maximum(d2.min(axis=1), 0.0) * phi_grid).sum() * cell_area)


def min_pairwise_distance(positions: np.ndarray) -> float:
    n = positions.shape[0]
    if n < 2:
        return np.inf
    d = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    d[np.arange(n), np.arange(n)] = np.inf
    return float(d.min())


def robots_near_plumes(positions: np.ndarray, means: np.ndarray, variances: np.ndarray,
                       n_sigma: float = 2.0) -> np.ndarray:
    """Number of robots within ``n_sigma`` standard deviations of each plume centre."""
    sig = n_sigma * np.sqrt(variances)
    d = np.linalg.norm(positions[:, None, :] - means[None, :, :], axis=2)  # (N, K)
    return (d <= sig[None, :]).sum(axis=0)


def first_time(t: np.ndarray, condition: np.ndarray) -> float | None:
    idx = np.flatnonzero(condition)
    return float(t[idx[0]]) if idx.size else None


def summarize(log: Dict[str, np.ndarray], means: np.ndarray, variances: np.ndarray,
              convergence_tol: float) -> dict:
    t = log["t"]
    H = log["cost"]
    err = log["max_centroid_error"]
    near = log["robots_near_plume"]  # (T, K)
    out = {
        "final_time_s": float(t[-1]),
        "steps": int(len(t)),
        "initial_cost": float(H[0]),
        "final_cost": float(H[-1]),
        "cost_reduction_pct": float(100 * (1 - H[-1] / H[0])) if H[0] > 0 else 0.0,
        "converged": bool(err[-1] < convergence_tol),
        "convergence_time_s": first_time(t, err < convergence_tol),
        "time_to_90pct_cost_reduction_s": first_time(t, (H[0] - H) >= 0.9 * (H[0] - H[-1])),
        "min_interrobot_distance_m": float(log["min_distance"].min()),
        "final_robots_within_2sigma_of_plume": near[-1].tolist(),
        "first_arrival_time_per_plume_s": [first_time(t, near[:, k] > 0)
                                           for k in range(near.shape[1])],
    }
    return {k: (round(v, 4) if isinstance(v, float) else
                [round(x, 4) if isinstance(x, float) else x for x in v] if isinstance(v, list) else v)
            for k, v in out.items()}
