"""Robot motion models.

Step 1 uses a single integrator  p_dot = u  with the velocity u as the input.
``si_to_uni`` is provided for a later port to the Robotarium, whose GRITSBots
are unicycles commanded by (v, omega).
"""

from __future__ import annotations

import numpy as np


def saturate_speed(u: np.ndarray, max_speed: float) -> np.ndarray:
    """Scale each velocity vector down (keeping its direction) to |u| <= max_speed."""
    u = np.atleast_2d(np.asarray(u, dtype=float))
    norms = np.linalg.norm(u, axis=1, keepdims=True)
    scale = np.minimum(1.0, max_speed / np.maximum(norms, 1e-12))
    return u * scale


class SingleIntegrator:
    """p_{k+1} = p_k + dt * sat(u_k), kept inside the arena."""

    def __init__(self, max_speed: float, domain=None, wall_margin: float = 0.0):
        self.max_speed = max_speed
        self.domain = domain
        self.wall_margin = wall_margin

    def step(self, p: np.ndarray, u: np.ndarray, dt: float):
        u_sat = saturate_speed(u, self.max_speed)
        p_next = np.atleast_2d(p) + dt * u_sat
        if self.domain is not None:
            p_next = self.domain.clip(p_next, self.wall_margin)
        return p_next, u_sat


def si_to_uni(u: np.ndarray, poses: np.ndarray, projection_distance: float = 0.05,
              angular_velocity_limit: float = np.pi) -> np.ndarray:
    """Map single-integrator velocities to unicycle (v, omega) commands.

    Near-identity diffeomorphism (same idea as Robotarium's
    ``create_si_to_uni_mapping``): a point at distance ``l`` in front of the
    wheel axle is treated as a single integrator.

    u:     (N, 2) desired velocities of the projected points
    poses: (N, 3) robot poses [x, y, theta]
    returns (N, 2) array of [v, omega]
    """
    u = np.atleast_2d(u)
    th = np.atleast_2d(poses)[:, 2]
    c, s = np.cos(th), np.sin(th)
    v = c * u[:, 0] + s * u[:, 1]
    w = (-s * u[:, 0] + c * u[:, 1]) / projection_distance
    w = np.clip(w, -angular_velocity_limit, angular_velocity_limit)
    return np.column_stack([v, w])
