"""Switching-plume mission: releases, decentralized role allocation, coverage, safety.

Every ``period`` seconds the plumes vanish and a new set appears. At each
release:

1. Every robot updates its **belief** of the plume parameters.
   (Step 1: the true values are handed to the robots ("oracle").
    Step 2: the on-board estimator will update the belief instead.)
2. The robots run CBAA (decentralized auction) on their beliefs; each plume
   gets ``robots_per_plume`` (=3) *trackers*, the rest become *surveyors*.
3. Each team runs Lloyd's algorithm on its own density over its own Voronoi
   partition:
     * trackers of plume m: density = plume m only;
     * surveyors: density ~1 away from the plumes (they keep watching the arena).
4. A decentralized barrier filter keeps all robots apart (any team).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional
import numpy as np

from .config import MissionConfig, TaskConfig
from .density import GaussianPlumeField, SurveyField, single_plume_field
from .domain import GridDomain
from .controller import LloydCoverageController
from .dynamics import saturate_speed
from .safety import barrier_filter
from .schedule import PlumeSchedule
from .allocation import run_cbaa
from .voronoi import delaunay_neighbors, radius_neighbors
from .simulator import initial_positions
from . import metrics

SURVEYOR = -1


class MissionRobot:
    """One robot: belief of the plumes, role, own coverage controller."""

    def __init__(self, robot_id: int, position: np.ndarray, domain: GridDomain,
                 gain: float, comm_radius: Optional[float]):
        self.id = robot_id
        self.position = np.asarray(position, dtype=float).copy()
        self.belief: Optional[GaussianPlumeField] = None
        self.role: int = SURVEYOR
        uniform = GaussianPlumeField([[0.0, 0.0]], [1.0], [0.0], floor=1.0)
        self.controller = LloydCoverageController(domain, uniform, gain=gain, comm_radius=comm_radius)
        self.last_centroid = self.position.copy()

    # Step 2 will call this continuously with the estimator output.
    def update_belief(self, field: GaussianPlumeField) -> None:
        self.belief = field

    def set_role(self, role: int, tasks: TaskConfig) -> None:
        self.role = int(role)
        if self.role == SURVEYOR:
            dens = SurveyField(self.belief, tasks.survey_exclusion_scale, tasks.survey_floor)
        else:
            dens = single_plume_field(self.belief, self.role, floor=tasks.tracker_floor)
        self.controller.set_density(dens)

    def nominal_velocity(self, teammate_positions: np.ndarray) -> np.ndarray:
        out = self.controller.compute(self.position, teammate_positions)
        self.last_centroid = out.centroid
        return out.velocity


class MissionSimulation:
    def __init__(self, cfg: MissionConfig, init_positions: Optional[np.ndarray] = None,
                 schedule: Optional[PlumeSchedule] = None):
        self.cfg = cfg
        self.domain = GridDomain(cfg.arena)
        self.schedule = schedule or PlumeSchedule.from_config(cfg.schedule, cfg.arena)
        p0 = (initial_positions(cfg.robots, cfg.arena) if init_positions is None
              else np.asarray(init_positions, dtype=float))
        self.robots = [MissionRobot(i, p0[i], self.domain, cfg.controller.gain,
                                    cfg.controller.comm_radius) for i in range(len(p0))]
        self.t = 0.0
        self.event_log: List[dict] = []

    @property
    def positions(self) -> np.ndarray:
        return np.array([r.position for r in self.robots])

    @property
    def roles(self) -> np.ndarray:
        return np.array([r.role for r in self.robots])

    # ---------------- communication models ----------------
    def _graph(self, P: np.ndarray):
        rc = self.cfg.controller.comm_radius
        return delaunay_neighbors(P) if rc is None else radius_neighbors(P, rc)

    def _team_neighbors(self) -> List[np.ndarray]:
        """For each robot, positions of its Voronoi neighbours *within its team*."""
        P, R = self.positions, self.roles
        out: List[np.ndarray] = [np.empty((0, 2))] * len(self.robots)
        for role in np.unique(R):
            idx = np.flatnonzero(R == role)
            nb = self._graph(P[idx])
            for a, i in enumerate(idx):
                out[i] = P[idx[list(nb[a])]] if nb[a] else np.empty((0, 2))
        return out

    # ---------------- events ----------------
    def _release(self, k: int) -> None:
        ev = self.schedule.events[k]
        for r in self.robots:
            r.update_belief(ev.field)          # Step 1: oracle belief
        P = self.positions
        beliefs = [r.belief.means for r in self.robots]
        assign, rounds = run_cbaa(P, beliefs, self._graph(P), self.cfg.tasks.robots_per_plume)
        for r, a in zip(self.robots, assign):
            r.set_role(a, self.cfg.tasks)
        self.event_log.append({
            "event": k, "t_release": ev.t_start,
            "plume_means": ev.field.means.round(3).tolist(),
            "plume_variances": ev.field.variances.tolist(),
            "assignment": assign.tolist(), "auction_rounds": int(rounds),
        })

    # ---------------- main loop ----------------
    def run(self, verbose: bool = True) -> Dict[str, np.ndarray]:
        cfg, dt = self.cfg, self.cfg.dt
        n_steps = int(round(cfg.total_time / dt))
        release_steps = {int(round(e.t_start / dt)): e.index for e in self.schedule.events}
        sf = cfg.safety
        log: Dict[str, list] = {k: [] for k in
                                ("t", "positions", "centroids", "velocities", "roles", "event",
                                 "near_count", "min_distance", "tracker_error", "cost")}
        tic = time.perf_counter()
        current = 0
        for k in range(n_steps + 1):
            if k in release_steps:
                current = release_steps[k]
                self._release(current)
                self.event_log[-1]["t_release"] = self.t   # actual (discretised) release time
            ev = self.schedule.events[current]
            P = self.positions
            team_nb = self._team_neighbors()
            U = np.zeros_like(P)
            for i, r in enumerate(self.robots):
                u = r.nominal_velocity(team_nb[i])
                zc = zr = None
                if cfg.tasks.enforce_cap and r.belief is not None:
                    # no-entry zones = believed plumes this robot is NOT assigned to
                    other = [m for m in range(r.belief.n_plumes) if m != r.role]
                    zc = r.belief.means[other]
                    zr = (cfg.tasks.near_plume_sigmas * np.sqrt(r.belief.variances[other])
                          + cfg.tasks.no_entry_margin)
                if sf.enabled or zc is not None:
                    d = np.linalg.norm(P - P[i], axis=1)
                    sensed = (d <= sf.sensing_radius) & (np.arange(len(P)) != i)
                    if not sf.enabled:
                        sensed[:] = False
                    u = barrier_filter(u, P[i], P[sensed], sf.safety_distance, sf.barrier_gain,
                                       zone_centers=zc, zone_radii=zr)
                U[i] = saturate_speed(u, cfg.robots.max_speed)[0]
            C = np.array([r.last_centroid for r in self.robots])

            # ---- logging (global quantities: analysis only) ----
            R = self.roles
            means, var = ev.field.means, ev.field.variances
            log["t"].append(self.t)
            log["positions"].append(P.copy())
            log["centroids"].append(C)
            log["velocities"].append(U.copy())
            log["roles"].append(R.copy())
            log["event"].append(ev.index)
            log["near_count"].append(metrics.robots_near_plumes(P, means, var,
                                                                cfg.tasks.near_plume_sigmas))
            log["min_distance"].append(metrics.min_pairwise_distance(P))
            trk = R >= 0
            err = np.full(len(P), np.nan)
            err[trk] = np.linalg.norm(P[trk] - means[R[trk]], axis=1)
            log["tracker_error"].append(err)
            full = GaussianPlumeField(means, var, ev.field.weights, floor=cfg.tasks.survey_floor)
            if k % 10 == 0 or not log["cost"]:
                phi = full(self.domain.points)
                log["cost"].append(metrics.coverage_cost(P, self.domain.points, phi, self.domain.cell_area))
            else:
                log["cost"].append(log["cost"][-1] if (k not in release_steps) else np.nan)

            if k == n_steps:
                break
            P_next = self.domain.clip(P + dt * U, cfg.robots.robot_radius)
            for r, p in zip(self.robots, P_next):
                r.position = p
            self.t = (k + 1) * dt
        if verbose:
            print(f"simulated {self.t:.1f} s ({len(log['t'])} samples) "
                  f"in {time.perf_counter() - tic:.1f} s wall time")
        out = {k: np.asarray(v) for k, v in log.items()}
        return out


def summarize_mission(log: Dict[str, np.ndarray], event_log: List[dict], cfg: MissionConfig) -> dict:
    t, ev_idx, near, R = log["t"], log["event"], log["near_count"], log["roles"]
    P = log["positions"]
    cap = cfg.tasks.robots_per_plume
    events = []
    for e in event_log:
        k = e["event"]
        sel = np.flatnonzero(ev_idx == k)
        ts = t[sel] - e["t_release"]
        means = np.array(e["plume_means"])
        sig = np.sqrt(np.array(e["plume_variances"]))
        radius = cfg.tasks.near_plume_sigmas * sig
        per_plume = []
        for m in range(len(means)):
            trackers = np.flatnonzero(np.array(e["assignment"]) == m)
            d_tr = np.linalg.norm(P[sel][:, trackers] - means[m], axis=2)  # (T, n_tr)
            all_in = (d_tr <= radius[m]).all(axis=1) if len(trackers) else np.zeros(len(sel), bool)
            any_in = near[sel, m] > 0
            t_team = metrics.first_time(ts, all_in)
            after = near[sel, m][ts >= t_team] if t_team is not None else near[sel, m]
            per_plume.append({
                "plume": m,
                "mean": means[m].tolist(),
                "trackers": trackers.tolist(),
                "first_robot_arrival_s": metrics.first_time(ts, any_in),
                "all_trackers_arrived_s": t_team,
                "max_robots_at_plume_after_arrival": int(after.max()) if after.size else None,
                "time_over_cap_after_arrival_s": float((after > cap).sum() * cfg.dt),
            })
        events.append({"event": k, "t_release": e["t_release"],
                       "auction_rounds": e["auction_rounds"],
                       "n_surveyors": int((np.array(e["assignment"]) < 0).sum()),
                       "plumes": per_plume})
    return {
        "total_time_s": float(t[-1]),
        "robots_per_plume_cap": cap,
        "min_interrobot_distance_m": round(float(log["min_distance"].min()), 4),
        "events": events,
    }
