"""Standalone simulator for decentralized Lloyd coverage (Step 1: known density).

Loop per time step:
  1. communication: decide who can hear whom, deliver position messages
  2. each robot computes its own velocity from its inbox (decentralized)
  3. integrate single-integrator dynamics with speed saturation
  4. log state + global metrics (for analysis only)
"""

from __future__ import annotations

import time
from typing import Dict, List
import numpy as np

from .config import ExperimentConfig, RobotConfig, ArenaConfig
from .density import GaussianPlumeField
from .domain import GridDomain
from .controller import LloydCoverageController
from .agent import Robot
from .dynamics import SingleIntegrator
from .voronoi import delaunay_neighbors, radius_neighbors
from . import metrics


def initial_positions(rc: RobotConfig, arena: ArenaConfig) -> np.ndarray:
    """Spawn positions with at least ~3 robot radii of spacing."""
    rng = np.random.default_rng(rc.seed)
    n, m = rc.n_robots, rc.init_margin
    if rc.init_mode == "line":
        xs = np.linspace(arena.x_min + m, arena.x_max - m, n)
        return np.column_stack([xs, np.full(n, arena.y_min + m)])
    if rc.init_mode == "corner":
        lo = np.array([arena.x_min + m, arena.y_min + m])
        hi = lo + np.array([0.25 * arena.width, 0.35 * arena.height])
    elif rc.init_mode == "random":
        lo = np.array([arena.x_min + m, arena.y_min + m])
        hi = np.array([arena.x_max - m, arena.y_max - m])
    else:
        raise ValueError(f"unknown init_mode '{rc.init_mode}'")
    min_sep = 3.0 * rc.robot_radius
    pts: List[np.ndarray] = []
    for _ in range(100000):
        cand = rng.uniform(lo, hi)
        if all(np.linalg.norm(cand - q) >= min_sep for q in pts):
            pts.append(cand)
            if len(pts) == n:
                return np.array(pts)
    raise RuntimeError("could not place robots; reduce n_robots or robot_radius")


class CoverageSimulation:
    def __init__(self, cfg: ExperimentConfig, density: GaussianPlumeField | None = None,
                 init_positions: np.ndarray | None = None):
        self.cfg = cfg
        self.domain = GridDomain(cfg.arena)
        self.density = density or GaussianPlumeField.from_config(cfg.density)
        self.dynamics = SingleIntegrator(cfg.robots.max_speed, self.domain,
                                         wall_margin=cfg.robots.robot_radius)
        p0 = (initial_positions(cfg.robots, cfg.arena) if init_positions is None
              else np.asarray(init_positions, dtype=float))
        # Each robot gets its *own* controller object (no shared state between robots).
        self.robots = [
            Robot(i, p0[i], LloydCoverageController(self.domain, self.density,
                                                    gain=cfg.controller.gain,
                                                    comm_radius=cfg.controller.comm_radius))
            for i in range(len(p0))
        ]
        self.phi_grid = self.robots[0].controller.phi_grid  # for global metrics only
        self.t = 0.0

    # ------------------------------------------------------------------
    @property
    def positions(self) -> np.ndarray:
        return np.array([r.position for r in self.robots])

    def _communicate(self) -> List[set]:
        P = self.positions
        rc = self.cfg.controller.comm_radius
        nbrs = delaunay_neighbors(P) if rc is None else radius_neighbors(P, rc)
        for r in self.robots:
            r.clear_inbox()
        for i, r in enumerate(self.robots):
            for j in nbrs[i]:
                r.receive(j, self.robots[j].broadcast())
        return nbrs

    def step(self):
        """One control cycle. Returns the state *before* moving and the applied inputs."""
        nbrs = self._communicate()
        outs = [r.compute_control() for r in self.robots]          # decentralized
        P = self.positions
        U = np.array([o.velocity for o in outs])
        C = np.array([o.centroid for o in outs])
        P_next, U_sat = self.dynamics.step(P, U, self.cfg.sim.dt)
        return P, C, U_sat, nbrs, P_next

    def apply(self, P_next: np.ndarray) -> None:
        for r, p in zip(self.robots, P_next):
            r.position = p
        self.t += self.cfg.sim.dt

    # ------------------------------------------------------------------
    def run(self, verbose: bool = True) -> Dict[str, np.ndarray]:
        """Simulate until convergence or ``max_time``.

        Each logged sample k holds (t_k, p_k, C_k, u_k): the positions at t_k,
        the centroids of the Voronoi cells of p_k, and the velocity applied
        over [t_k, t_k + dt].
        """
        sc = self.cfg.sim
        n_steps = int(np.ceil(sc.max_time / sc.dt))
        dens = self.density
        log: Dict[str, list] = {k: [] for k in
                                ("t", "positions", "centroids", "velocities", "cost",
                                 "max_centroid_error", "min_distance", "robots_near_plume",
                                 "n_neighbors")}

        def record(P, C, U, nbrs):
            log["t"].append(self.t)
            log["positions"].append(P.copy())
            log["centroids"].append(C.copy())
            log["velocities"].append(U.copy())
            log["cost"].append(metrics.coverage_cost(P, self.domain.points, self.phi_grid,
                                                     self.domain.cell_area))
            log["max_centroid_error"].append(float(np.linalg.norm(P - C, axis=1).max()))
            log["min_distance"].append(metrics.min_pairwise_distance(P))
            log["robots_near_plume"].append(metrics.robots_near_plumes(P, dens.means, dens.variances))
            log["n_neighbors"].append([len(s) for s in nbrs])

        tic = time.perf_counter()
        for k in range(n_steps + 1):
            P, C, U, nbrs, P_next = self.step()
            err = np.linalg.norm(P - C, axis=1).max()
            done = (sc.stop_on_convergence and err < sc.convergence_tol) or k == n_steps
            if k % sc.log_every == 0 or done:
                record(P, C, U, nbrs)
            if done:
                break
            self.apply(P_next)
        if verbose:
            print(f"simulated {self.t:.2f} s ({len(log['t'])} logged samples) "
                  f"in {time.perf_counter() - tic:.1f} s wall time")
        return {k: np.asarray(v) for k, v in log.items()}
