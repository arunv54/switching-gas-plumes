"""Step 2 — the complete mission: find, estimate and cover two unknown fumes in 60 s.

Truth (hidden from the robots): two isotropic fumes with unknown centres mu_1, mu_2 and
unknown variances sigma_1^2, sigma_2^2 appear at t = 0. Known: there are 2 fumes, their
strength w and the background floor eps.

Every control step (dt = 0.033 s), for every robot, using only local information:

  1. sense       z_i = phi(p_i) + noise                                  (sensing.py)
  2. estimate    EKF update with z_i; readings shared with neighbours go
                 into the detection buffer; detect missing fumes          (estimation.py)
  3. consensus   consensus on information with Voronoi neighbours,
                 fume labels aligned between robots                       (estimation.py)
  4. allocate    every ``auction_period`` s: CBAA on each robot's own
                 estimate -> <= 3 trackers per localised fume, rest survey (allocation.py)
  5. control     Lloyd on the team's Voronoi partition with the density
                 built from the robot's own estimate                      (controller.py)
  6. safety      barrier filter: robot-robot + no-entry zones around the
                 believed fumes the robot is not assigned to              (safety.py)
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional
import numpy as np

from .config import EstimationMissionConfig, ScheduleConfig
from .density import GaussianPlumeField, SurveyField, single_plume_field, VisitMap, ExplorationField, LloydSearchField
from .domain import GridDomain
from .controller import LloydCoverageController
from .dynamics import saturate_speed
from .safety import barrier_filter
from .sensing import ConcentrationSensor
from .estimation import PlumeEstimator, DataMap, align_permutation, metropolis_weights, NS
from .allocation import run_cbaa_aligned, AsyncSlotAuction, GossipAllocator
from .schedule import generate_plume_sets
from .voronoi import delaunay_neighbors, radius_neighbors
from .simulator import initial_positions
from . import metrics

SURVEYOR = -1


def make_truth_schedule(cfg: EstimationMissionConfig) -> List[GaussianPlumeField]:
    """Hidden fumes of every release (one GaussianPlumeField per release).

    Release k is active during [k * period, (k + 1) * period). Centres are random with
    separation constraints (same generator as Step 1b); variances are drawn uniformly
    from ``variance_range``. The first release is identical to the single-release case.
    """
    tc = cfg.truth
    if tc.plumes:
        sets = tc.plumes if isinstance(tc.plumes[0], (list, tuple)) else [tc.plumes]
        fields = [GaussianPlumeField([p["mean"] for p in ev], [p["variance"] for p in ev],
                                     [tc.weight] * len(ev), floor=tc.floor) for ev in sets]
        return fields[:tc.n_events] if len(fields) >= tc.n_events else fields
    sc = ScheduleConfig(n_events=tc.n_events, plumes_per_event=tc.n_plumes, wall_margin=tc.wall_margin,
                        min_plume_separation=tc.min_plume_separation,
                        min_shift_from_previous=tc.min_shift_from_previous, seed=tc.seed)
    centre_sets = generate_plume_sets(sc, cfg.arena)
    rng = np.random.default_rng(None if tc.seed is None else tc.seed + 1000)
    fields = []
    for ev in centre_sets:
        var = rng.uniform(*tc.variance_range, size=tc.n_plumes).round(4).tolist()
        fields.append(GaussianPlumeField([p[0] for p in ev], var, [tc.weight] * len(ev), floor=tc.floor))
    return fields


def make_truth(cfg: EstimationMissionConfig) -> GaussianPlumeField:
    """Hidden fumes of the first release."""
    return make_truth_schedule(cfg)[0]


class EstimationRobot:
    """One robot: its estimator, role, controllers, visit map and auction state."""

    def __init__(self, robot_id: int, position: np.ndarray, cfg: EstimationMissionConfig,
                 domain: GridDomain):
        self.id = robot_id
        self.position = np.asarray(position, dtype=float).copy()
        self.cfg = cfg
        self.role = SURVEYOR
        uniform = GaussianPlumeField([[0.0, 0.0]], [1.0], [0.0], floor=1.0)
        self.controller = LloydCoverageController(domain, uniform, gain=cfg.controller.gain,
                                                  comm_radius=cfg.controller.comm_radius)
        self.last_centroid = self.position.copy()
        self.visit_map = VisitMap(cfg.arena, cfg.estimator.visit_cell)
        self.t = 0.0
        # fixed per-robot tie-break noise for target selection (spreads robots out)
        rng = np.random.default_rng(1000 + robot_id)
        self._target_noise = rng.uniform(0, 0.05, size=self.visit_map.last.shape)
        self.reset_knowledge(0.0)

    def reset_knowledge(self, t: float) -> None:
        """Forget everything about the fumes (start of the mission or a new release).

        The robots know WHEN a release happens, not the new values: estimate, measurement
        map, vetoes, role, claims, exploration memory and messenger timers all start over.
        """
        cfg = self.cfg
        self.estimator = PlumeEstimator(cfg.estimator, cfg.arena, cfg.truth.n_plumes,
                                        cfg.truth.weight, cfg.truth.floor, cfg.sensor.noise_std)
        self.estimator._t = t
        self.estimator.last_detect = t - cfg.estimator.redetect_period   # may detect right away
        self.role = SURVEYOR
        self.target: Optional[np.ndarray] = None      # frontier-exploration goal
        self.target_time = -np.inf
        self.visit_map.last.fill(-1e3)                # the whole arena is unexplored again
        self.auction = AsyncSlotAuction(self.id, cfg.truth.n_plumes * cfg.tasks.robots_per_plume,
                                        cfg.claim_expiry)
        self.allocator = GossipAllocator(self.id, cfg.robots.n_robots, cfg.tasks.robots_per_plume,
                                         cfg.status_expiry, cfg.auction_hysteresis)
        self.last_team_contact = np.full(cfg.truth.n_plumes, t)   # per own fume label

    # ---------------- densities ----------------
    def survey_field(self):
        tk = self.cfg.tasks
        known = self.estimator.belief_field(only_localized=True)
        return None if known is None else SurveyField(known, tk.survey_exclusion_scale, tk.survey_floor)

    def refresh_density(self) -> None:
        est = self.estimator
        if self.role >= 0 and not est.confirmed[self.role]:
            self.role = SURVEYOR
        if self.role >= 0:
            fld = GaussianPlumeField(est.means()[self.role:self.role + 1],
                                     est.variances()[self.role:self.role + 1],
                                     [est.weight], floor=self.cfg.tasks.tracker_floor)
            self.controller.set_density(fld)
        elif self.cfg.estimator.surveyor_density == "gmm_stale":
            ec = self.cfg.estimator
            self.controller.set_density(LloydSearchField(self.estimator.belief_field(), self.visit_map, self.t,
                                                         ec.stale_horizon, ec.stale_weight, ec.explore_eps))
        else:
            survey = self.survey_field()
            if self.cfg.estimator.explore:
                self.controller.set_density(ExplorationField(survey, self.visit_map, self.t,
                                                             self.cfg.estimator.stale_horizon))
            elif survey is None:
                self.controller.set_density(GaussianPlumeField([[0.0, 0.0]], [1.0], [0.0], floor=1.0))
            else:
                self.controller.set_density(survey)

    def no_entry_zones(self):
        est, tk = self.estimator, self.cfg.tasks
        loc = est.localized()
        idx = [m for m in np.flatnonzero(loc) if m != self.role]
        if not idx:
            return None, None
        r = tk.near_plume_sigmas * np.sqrt(est.variances()[idx]) + tk.no_entry_margin
        return est.means()[idx], r

    # ---------------- frontier exploration (range-limited surveyors) ----------------
    def pick_target(self, neighbor_targets: List[np.ndarray]) -> None:
        ec = self.cfg.estimator
        vm = self.visit_map
        ys = self.cfg.arena.y_min + (np.arange(vm.ny) + 0.5) * vm.cell
        xs = self.cfg.arena.x_min + (np.arange(vm.nx) + 0.5) * vm.cell
        X, Y = np.meshgrid(xs, ys)
        cells = np.column_stack([X.ravel(), Y.ravel()])
        stale = vm.staleness(cells, self.t, ec.stale_horizon)
        survey = self.survey_field() if ec.frontier_avoid_fumes else None
        weight = np.ones(len(cells)) if survey is None else survey(cells)
        score = weight * stale + self._target_noise.ravel()
        score -= ec.frontier_distance_weight * np.linalg.norm(cells - self.position, axis=1)
        for q in neighbor_targets:
            score[np.linalg.norm(cells - q, axis=1) < ec.frontier_crowd_radius] -= 1.0
        # messenger: visit tracker teams we have not been in range of for a while
        loc = self.estimator.localized()
        for m in np.flatnonzero(loc):
            if m == self.role:
                continue
            urgency = min(1.0, (self.t - self.last_team_contact[m]) / ec.messenger_period)
            mu = self.estimator.means()[m]
            r_zone = self.cfg.tasks.near_plume_sigmas * np.sqrt(self.estimator.variances()[m]) \
                + self.cfg.tasks.no_entry_margin
            d = np.linalg.norm(cells - mu, axis=1)
            score[(d >= r_zone) & (d < r_zone + 0.25)] += ec.messenger_bonus * urgency
        zc, zr = self.no_entry_zones() if self.cfg.tasks.enforce_cap else (None, None)
        if zc is not None:
            for c, r in zip(zc, zr):
                score[np.linalg.norm(cells - c, axis=1) < r] = -np.inf
        self.target = cells[int(np.argmax(score))]
        self.target_time = self.t


class DecentralizedTeam:
    """The robots' decision making. ``step`` maps (positions, readings, time) to
    single-integrator velocity commands; every robot uses only its own data and the
    messages of robots within communication range."""

    def __init__(self, cfg: EstimationMissionConfig, domain: GridDomain, init_positions: np.ndarray):
        self.cfg = cfg
        self.domain = domain
        self.robots = [EstimationRobot(i, p, cfg, domain) for i, p in enumerate(init_positions)]
        self.auction_log: List[dict] = []
        self.graph: List[set] = [set() for _ in self.robots]
        ec = cfg.estimator
        self.frontier = (ec.explore_mode == "frontier" or
                         (ec.explore_mode == "auto" and cfg.range_limited)) and ec.explore
        self.allocate = cfg.allocation_mode != "none"          # easy version: no roles at all
        self.async_alloc = cfg.allocation_mode == "async" or (cfg.allocation_mode == "auto" and cfg.range_limited)
        self._perm_cache: dict = {}

    def reset_release(self, t: float) -> None:
        """A new release was announced: every robot drops its old knowledge."""
        for r in self.robots:
            r.reset_knowledge(t)
            r.t = t
            r.refresh_density()
        self._perm_cache = {}

    # ---------------- helpers ----------------
    def _graph(self, P):
        rc = self.cfg.controller.comm_radius
        return delaunay_neighbors(P) if rc is None else radius_neighbors(P, rc)

    def perm(self, i: int, k: int):
        """Fume-label permutation between robots i and k (fume pi[m] of k == fume m of i)."""
        key = (i, k)
        if key not in self._perm_cache:
            K = self.cfg.truth.n_plumes
            self._perm_cache[key] = align_permutation(*self.robots[i].estimator.snapshot(),
                                                      *self.robots[k].estimator.snapshot(), K)
        return self._perm_cache[key]

    def _same_fume(self, i: int, k: int) -> bool:
        ri, rk = self.robots[i].role, self.robots[k].role
        if ri == SURVEYOR or rk == SURVEYOR:
            return ri == rk
        return self.perm(i, k)[ri] == rk

    def _team_neighbors(self, P):
        out = []
        for i in range(len(self.robots)):
            if self.cfg.range_limited:      # teammates I can actually hear
                mates = [k for k in self.graph[i] if self._same_fume(i, k)]
                out.append(P[mates] if mates else np.empty((0, 2)))
                continue
            mates = [k for k in range(len(self.robots)) if k != i and self._same_fume(i, k)]
            if not mates:
                out.append(np.empty((0, 2)))
                continue
            idx = np.array([i] + mates)
            nb = self._graph(P[idx])
            out.append(P[idx[list(nb[0])]] if nb[0] else np.empty((0, 2)))
        return out

    def _bids(self, i: int, P) -> np.ndarray:
        r = self.robots[i]
        R = self.cfg.tasks.robots_per_plume
        d = np.linalg.norm(r.estimator.means() - P[i], axis=1)
        if self.async_alloc:
            # range-limited: go and check any fume we believe in -> the trip itself either
            # confirms it (evidence) or disproves it (negative evidence)
            ok = r.estimator.confirmed & (r.estimator.centre_std() < self.cfg.bid_std)
        else:
            ok = r.estimator.localized()
        b = (1.0 / (0.1 + d)) * ok.astype(float)
        if r.role >= 0:
            b[r.role] *= self.cfg.auction_hysteresis
        return np.repeat(b, R)

    # ---------------- one control step ----------------
    def step(self, P: np.ndarray, z: np.ndarray, t: float, k: int) -> np.ndarray:
        cfg, ec, sf, tk = self.cfg, self.cfg.estimator, self.cfg.safety, self.cfg.tasks
        N = len(self.robots)
        R = tk.robots_per_plume
        for i, r in enumerate(self.robots):
            r.position = P[i].copy()
            r.t = t
        G = self._graph(P)
        self.graph = G

        # 1-2. local EKF, measurement sharing, visit maps, detection
        for i, r in enumerate(self.robots):
            r.estimator.ekf_step(P[i], z[i], t)
            r.visit_map.visit(P[i], t, ec.visit_radius)
        if ec.share_measurements and k % ec.buffer_every == 0:
            for i, r in enumerate(self.robots):
                for j in G[i]:
                    r.estimator.add_sample(P[j], z[j])
            if ec.use_data_map:   # gossip the measurement maps with robots in range
                maps = [r.estimator.data for r in self.robots]
                snap = {j: DataMap.__new__(DataMap) for j in range(N)}
                for j in range(N):
                    snap[j].cell, snap[j].cells = maps[j].cell, {kk: list(v) for kk, v in maps[j].cells.items()} \
                        if any(j in G[i] for i in range(N)) else {}
                for i, r in enumerate(self.robots):
                    for j in G[i]:
                        r.estimator.data.merge(snap[j])
        if ec.explore:
            maps = [r.visit_map.last.copy() for r in self.robots]
            for i, r in enumerate(self.robots):
                for j in G[i]:
                    np.maximum(r.visit_map.last, maps[j], out=r.visit_map.last)
        for r in self.robots:
            r.estimator.validate(t)
            r.estimator.maybe_detect(t)
            r.estimator.maybe_refit(t)            # least-squares refit on own + gossiped readings

        # 3. consensus on information with robots in range
        vetoes = [list(r.estimator.vetoes) for r in self.robots]
        for i, r in enumerate(self.robots):
            if G[i]:
                r.estimator.merge_vetoes([vetoes[j] for j in G[i]])
        W = metropolis_weights(G)
        for _ in range(ec.consensus_iterations):
            snaps = [r.estimator.snapshot() for r in self.robots]
            evs = [r.estimator.evidence.copy() for r in self.robots]
            for i, r in enumerate(self.robots):
                nb = sorted(G[i])
                if nb:
                    r.estimator.consensus(W[i][0], [snaps[j] for j in nb], W[i][1],
                                          neighbor_evidence=[evs[j] for j in nb])
        self._perm_cache = {}

        # remember when we were last in range of each tracker team (for the messenger role)
        for i, r in enumerate(self.robots):
            for j in G[i]:
                rj = self.robots[j].role
                if rj >= 0:
                    r.last_team_contact[self.perm(j, i)[rj]] = t

        # 4. allocation
        role_changed = False
        if not self.allocate:
            pass                                   # every robot stays a "surveyor" running Lloyd
        elif self.async_alloc:
            msgs = [r.allocator.message() for r in self.robots]
            for i, r in enumerate(self.robots):
                if G[i]:
                    r.allocator.merge([msgs[j] for j in G[i]])
                est = r.estimator
                ok = est.confirmed & (est.centre_std() < cfg.bid_std)
                d = np.linalg.norm(est.means() - P[i], axis=1)
                bids = (1.0 / (0.1 + d)) * ok
                if r.role >= 0:
                    bids[r.role] *= cfg.auction_hysteresis
                new_role = r.allocator.decide(t, est.means(), ok, bids, r.role)
                if new_role != r.role:
                    role_changed = True
                    r.role = new_role
                    r.target = None
            if k % max(1, int(round(cfg.auction_period / cfg.dt))) == 0:
                self.auction_log.append({"t": round(t, 3), "rounds": 1,
                                         "n_trackers": int(sum(r.role >= 0 for r in self.robots))})
        elif k % max(1, int(round(cfg.auction_period / cfg.dt))) == 0 and \
                any(r.estimator.localized().any() for r in self.robots):
            perms = {(i, j): self.perm(i, j) for i in range(N) for j in G[i]}
            assign, rounds = run_cbaa_aligned(
                P, [r.estimator.means() for r in self.robots],
                [r.estimator.localized() for r in self.robots],
                [r.role for r in self.robots], perms, G, R, hysteresis=cfg.auction_hysteresis)
            for r, a in zip(self.robots, assign):
                if r.role != a:
                    role_changed = True
                r.role = int(a)
            self.auction_log.append({"t": round(t, 3), "rounds": int(rounds),
                                     "n_trackers": int((assign >= 0).sum())})

        if role_changed or k % ec.density_update_every == 0:
            for r in self.robots:
                r.refresh_density()

        # 5. motion: trackers (go-to-fume / Lloyd), surveyors (frontier or Lloyd exploration)
        team_nb = self._team_neighbors(P)
        U = np.zeros_like(P)
        for i, r in enumerate(self.robots):
            u = None
            if r.role >= 0 and cfg.range_limited:
                mu = r.estimator.means()[r.role]
                sig = np.sqrt(r.estimator.variances()[r.role])
                if np.linalg.norm(mu - P[i]) > tk.near_plume_sigmas * sig + 0.1:
                    u = cfg.tracker_goto_gain * (mu - P[i])
                    r.last_centroid = mu.copy()
            elif r.role == SURVEYOR and ec.motion == "lloyd_frontier":
                # Lloyd (spread out, gather on known fumes) + a frontier pull towards the nearest
                # uncovered area, weakened where the robot's own estimated concentration is high
                stale_target = (r.target is None or t - r.target_time > ec.frontier_replan or
                                np.linalg.norm(r.target - P[i]) < ec.frontier_reached)
                if stale_target:
                    r.pick_target([self.robots[j].target for j in G[i] if self.robots[j].target is not None])
                out = r.controller.compute(P[i], team_nb[i])
                r.last_centroid = out.centroid
                bf = r.estimator.belief_field()
                phi = 0.0 if bf is None else float(np.clip(bf(P[i][None])[0] - bf.floor, 0.0, 1.0))
                dvec = r.target - P[i]
                dn = np.linalg.norm(dvec)
                u = out.velocity + (ec.frontier_gain * (1.0 - phi) * dvec / dn if dn > 1e-6 else 0.0)
            elif r.role == SURVEYOR and self.frontier:
                stale_target = (r.target is None or t - r.target_time > ec.frontier_replan or
                                np.linalg.norm(r.target - P[i]) < ec.frontier_reached)
                if stale_target:
                    r.pick_target([self.robots[j].target for j in G[i] if self.robots[j].target is not None])
                u = cfg.tracker_goto_gain * (r.target - P[i])
                r.last_centroid = r.target.copy()
            if u is None:
                out = r.controller.compute(P[i], team_nb[i])
                r.last_centroid = out.centroid
                u = out.velocity
            zc, zr = r.no_entry_zones() if tk.enforce_cap else (None, None)
            if zc is not None:
                # inside a fume I am not assigned to (e.g. just demoted): leave straight outwards
                inside = np.linalg.norm(P[i] - zc, axis=1) < zr
                if inside.any():
                    out_dir = np.sum([(P[i] - c) / max(np.linalg.norm(P[i] - c), 1e-6) for c in zc[inside]], axis=0)
                    u = cfg.robots.max_speed * out_dir / max(np.linalg.norm(out_dir), 1e-6)
                    r.target = None
            if sf.enabled or zc is not None:
                d = np.linalg.norm(P - P[i], axis=1)
                sensed = ((d <= sf.sensing_radius) & (np.arange(N) != i)) if sf.enabled else np.zeros(N, bool)
                u = barrier_filter(u, P[i], P[sensed], sf.safety_distance, sf.barrier_gain,
                                   zone_centers=zc, zone_radii=zr)
            U[i] = saturate_speed(u, cfg.robots.max_speed)[0]
        return U


class MissionLogger:
    """Records the team state each step (uses the hidden truth for analysis only).

    With switching fumes, ``record`` is given the truth of the active release; the
    robots' estimates are matched to that release's fumes and the release index is
    logged in ``event``.
    """

    KEYS = ("t", "event", "positions", "readings", "roles_true", "est_means", "est_vars", "confirmed",
            "localized", "near_count", "min_distance", "centroids", "n_neighbors", "velocities", "targets")

    def __init__(self, truth: GaussianPlumeField, cfg: EstimationMissionConfig):
        self.truth, self.cfg = truth, cfg
        self.data: Dict[str, list] = {k: [] for k in self.KEYS}
        self._ref = {}

    def _truth_state(self, truth: GaussianPlumeField):
        key = id(truth)
        if key not in self._ref:
            K = truth.n_plumes
            tx = np.concatenate([[*truth.means[m], np.log(truth.variances[m])] for m in range(K)])
            self._ref[key] = (tx, np.eye(NS * K) * 1e-4)
        return self._ref[key]

    def record(self, team: DecentralizedTeam, P: np.ndarray, z: np.ndarray, t: float,
               U: Optional[np.ndarray] = None, truth: Optional[GaussianPlumeField] = None,
               event: int = 0) -> None:
        truth = truth or self.truth
        K, N = truth.n_plumes, len(team.robots)
        tx, tP = self._truth_state(truth)
        em = np.full((N, K, 2), np.nan)
        ev = np.full((N, K), np.nan)
        cf = np.zeros((N, K), bool)
        lc = np.zeros((N, K), bool)
        rt = np.full(N, -1)
        for i, r in enumerate(team.robots):
            pt = align_permutation(tx, tP, np.ones(K, bool), *r.estimator.snapshot(), K)
            loc = r.estimator.localized()
            for m in range(K):
                j = pt[m]
                if r.estimator.confirmed[j]:
                    em[i, m] = r.estimator.means()[j]
                    ev[i, m] = r.estimator.variances()[j]
                    cf[i, m] = True
                    lc[i, m] = loc[j]
                if r.role == j:
                    rt[i] = m
        d = self.data
        d["t"].append(t)
        d["event"].append(event)
        d["positions"].append(P.copy())
        d["readings"].append(np.asarray(z).copy())
        d["roles_true"].append(rt)
        d["est_means"].append(em)
        d["est_vars"].append(ev)
        d["confirmed"].append(cf)
        d["localized"].append(lc)
        d["near_count"].append(metrics.robots_near_plumes(P, truth.means, truth.variances,
                                                          self.cfg.tasks.near_plume_sigmas))
        d["min_distance"].append(metrics.min_pairwise_distance(P))
        d["centroids"].append(np.array([r.last_centroid for r in team.robots]))
        d["n_neighbors"].append(np.array([len(s) for s in team.graph]))
        d["velocities"].append(np.zeros_like(P) if U is None else np.asarray(U, dtype=float).copy())
        d["targets"].append(np.array([r.target if (r.role < 0 and r.target is not None) else [np.nan, np.nan]
                                      for r in team.robots], dtype=float))

    def arrays(self) -> Dict[str, np.ndarray]:
        return {k: np.asarray(v) for k, v in self.data.items()}


class EstimationMissionSimulation:
    """Standalone simulator (single-integrator robots, velocity input) used by
    ``scripts/run_estimation.py``, the tests and the benchmarks.

    Switching fumes: release k is active during [k * period, (k + 1) * period). At each
    release the sensor starts measuring the new hidden field and every robot is told that
    a release happened (``DecentralizedTeam.reset_release``) - but not the new values.
    """

    def __init__(self, cfg: EstimationMissionConfig, truth: Optional[GaussianPlumeField] = None,
                 init_positions: Optional[np.ndarray] = None,
                 truths: Optional[List[GaussianPlumeField]] = None):
        self.cfg = cfg
        self.domain = GridDomain(cfg.arena)
        if truths is not None:
            self.truths = list(truths)
        elif truth is not None:
            self.truths = [truth]
        else:
            self.truths = make_truth_schedule(cfg)
        self.sensor = ConcentrationSensor(self.truths[0], cfg.sensor.noise_std, cfg.sensor.seed)
        p0 = (initial_positions(cfg.robots, cfg.arena) if init_positions is None
              else np.asarray(init_positions, dtype=float))
        self.team = DecentralizedTeam(cfg, self.domain, p0)
        self.t = 0.0

    @property
    def truth(self) -> GaussianPlumeField:
        """Hidden fumes of the first release (the only one when n_events = 1)."""
        return self.truths[0]

    @property
    def robots(self):
        return self.team.robots

    @property
    def auction_log(self):
        return self.team.auction_log

    @property
    def positions(self) -> np.ndarray:
        return np.array([r.position for r in self.robots])

    def release_steps(self) -> List[int]:
        per = int(round(self.cfg.truth.period / self.cfg.dt))
        return [e * per for e in range(len(self.truths))]

    def run(self, verbose: bool = True) -> Dict[str, np.ndarray]:
        cfg, dt = self.cfg, self.cfg.dt
        n_steps = int(round(cfg.mission_time / dt))
        logger = MissionLogger(self.truths[0], cfg)
        starts = self.release_steps()
        P = self.positions
        event = 0
        tic = time.perf_counter()
        for k in range(n_steps + 1):
            t = k * dt
            self.t = t
            if event + 1 < len(starts) and k == starts[event + 1]:
                event += 1
                self.sensor.set_field(self.truths[event])   # old fumes vanish, new ones appear
                self.team.reset_release(t)                  # robots know a release happened
            z = self.sensor.read(P)
            U = self.team.step(P, z, t, k)
            logger.record(self.team, P, z, t, U, truth=self.truths[event], event=event)
            if k == n_steps:
                break
            P = self.domain.clip(P + dt * U, cfg.robots.robot_radius)
        for r, p in zip(self.robots, P):
            r.position = p
        if verbose:
            print(f"simulated {cfg.mission_time:.0f} s ({n_steps + 1} steps, {len(self.truths)} release(s)) in "
                  f"{time.perf_counter() - tic:.1f} s wall time")
        return logger.arrays()


# ---------------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------------

def truth_per_step(log: Dict[str, np.ndarray], truths) -> tuple:
    """True centres (T, K, 2) and variances (T, K) of the release active at each step."""
    truths = list(truths) if isinstance(truths, (list, tuple)) else [truths]
    ev = log["event"] if ("event" in log and len(truths) > 1) else np.zeros(len(log["t"]), dtype=int)
    means = np.stack([truths[int(e)].means for e in ev])
    var = np.stack([truths[int(e)].variances for e in ev])
    return means, var


def estimation_errors(log: Dict[str, np.ndarray], truth):
    """Per time step and fume: position error (m) and relative variance error, per robot.
    ``truth``: one field, or the list of release fields (uses ``log['event']``)."""
    tm, tv = truth_per_step(log, truth)
    pos_err = np.linalg.norm(log["est_means"] - tm[:, None, :, :], axis=3)   # (T, N, K)
    var_err = np.abs(log["est_vars"] - tv[:, None, :]) / tv[:, None, :]
    return pos_err, var_err


def gmm_parameters(means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """Stack fume parameters into theta = [mu1x, mu1y, s1^2, mu2x, mu2y, s2^2, ...] (last axis)."""
    return np.concatenate([np.concatenate([means[..., m, :], variances[..., m:m + 1]], axis=-1)
                           for m in range(means.shape[-2])], axis=-1)


def team_estimate(log: Dict[str, np.ndarray], source: str = "trackers") -> tuple:
    """The robots' GMM estimate at every step: team-average centres (T, K, 2) and variances (T, K).

    source = "trackers": for each fume, the average estimate of the robots currently assigned to
             track it (they measure it and hold the freshest information); while a fume has no
             tracker, the average over all robots that know it.
    source = "all":      the average over every robot that knows the fume (includes relayed copies
             held by robots far away, which can be stale under the 0.4 m range).
    Fume labels are already matched to the true fumes by the logger. NaN while no robot knows a fume.
    """
    EM, EV, CF = log["est_means"], log["est_vars"], log["confirmed"]
    T, N, K, _ = EM.shape
    mu = np.full((T, K, 2), np.nan)
    var = np.full((T, K), np.nan)
    for m in range(K):
        use = CF[:, :, m].copy()
        if source == "trackers":
            trk = (log["roles_true"] == m) & CF[:, :, m]
            use = np.where(trk.any(axis=1)[:, None], trk, use)
        elif source != "all":
            raise ValueError("source must be 'trackers' or 'all'")
        n = use.sum(axis=1)
        ok = n > 0
        mu[ok, m] = np.where(use[ok][..., None], EM[ok, :, m], 0.0).sum(axis=1) / n[ok, None]
        var[ok, m] = np.where(use[ok], EV[ok, :, m], 0.0).sum(axis=1) / n[ok]
    return mu, var


def gmm_error(log: Dict[str, np.ndarray], truths, source: str = "trackers") -> tuple:
    """GMM norm error of the robots' estimate at every step (see ``team_estimate``).

    theta = [mu1x, mu1y, s1^2, mu2x, mu2y, s2^2]. Returns (theta_hat (T, 3K), theta_true (T, 3K),
    ||theta_hat - theta||_2 (T,)); the error is NaN while some fume is unknown to every robot.
    """
    mu_hat, var_hat = team_estimate(log, source)
    tm, tv = truth_per_step(log, truths)
    th_hat = gmm_parameters(mu_hat, var_hat)
    th = gmm_parameters(tm, tv)
    return th_hat, th, np.linalg.norm(th_hat - th, axis=1)


def summarize_estimation(log, truth: GaussianPlumeField, cfg: EstimationMissionConfig,
                         auction_log: List[dict]) -> dict:
    t = log["t"]
    pos_err, var_err = estimation_errors(log, truth)
    K = truth.n_plumes
    cap = cfg.tasks.robots_per_plume
    r_near = cfg.tasks.near_plume_sigmas * np.sqrt(truth.variances)
    P, roles = log["positions"], log["roles_true"]
    fumes = []
    for m in range(K):
        conf = log["confirmed"][:, :, m]
        pe, ve = pos_err[:, :, m], var_err[:, :, m]
        all_conf = conf.all(axis=1)
        with np.errstate(all="ignore"):
            pe_max = np.where(all_conf, np.nanmax(np.where(np.isnan(pe), np.inf, pe), axis=1), np.inf)
            ve_max = np.where(all_conf, np.nanmax(np.where(np.isnan(ve), np.inf, ve), axis=1), np.inf)
        good = all_conf & (pe_max < 0.05) & (ve_max < 0.15)
        t_loc = metrics.first_time(t, log["localized"][:, :, m].all(axis=1))
        trk_in = np.array([((roles[k] == m) & (np.linalg.norm(P[k] - truth.means[m], axis=1) <= r_near[m])).sum()
                           for k in range(len(t))])
        fumes.append({
            "fume": m + 1,
            "true_mean": truth.means[m].round(3).tolist(),
            "true_variance": round(float(truth.variances[m]), 4),
            "final_mean_estimate_avg": np.nanmean(log["est_means"][-1, :, m], axis=0).round(3).tolist(),
            "final_variance_estimate_avg": round(float(np.nanmean(log["est_vars"][-1, :, m])), 4),
            "final_position_error_mean_m": round(float(np.nanmean(pe[-1])), 4),
            "final_position_error_max_m": round(float(np.nanmax(pe[-1])), 4),
            "final_variance_rel_error_mean": round(float(np.nanmean(ve[-1])), 4),
            "final_variance_rel_error_max": round(float(np.nanmax(ve[-1])), 4),
            "first_detection_s": metrics.first_time(t, conf.any(axis=1)),
            "known_by_all_robots_s": metrics.first_time(t, all_conf),
            "all_robots_within_5cm_15pct_s": metrics.first_time(t, good),
            "three_trackers_at_fume_s": metrics.first_time(t, trk_in >= cap),
            "max_robots_within_2sigma": int(log["near_count"][:, m].max()),
            "max_robots_within_2sigma_after_localized": (
                int(log["near_count"][t >= t_loc + 5.0, m].max())
                if t_loc is not None and (t >= t_loc + 5.0).any() else None),
            "final_trackers": int((roles[-1] == m).sum()),
        })
    return {
        "duration_s": float(t[-1]),
        "n_robots": int(P.shape[1]),
        "sensor_noise_std": cfg.sensor.noise_std,
        "min_interrobot_distance_m": round(float(log["min_distance"].min()), 4),
        "n_auctions": len(auction_log),
        "mean_auction_rounds": round(float(np.mean([a["rounds"] for a in auction_log])), 2) if auction_log else None,
        "fumes": fumes,
    }


def _r3(v):
    return None if v is None else round(float(v), 3)


def coverage_grid(arena, cell: float) -> tuple:
    """Cell centres (xs, ys) of the coverage-view grid (cell size ``cell`` m)."""
    nx = int(round((arena.x_max - arena.x_min) / cell))
    ny = int(round((arena.y_max - arena.y_min) / cell))
    xs = arena.x_min + (np.arange(nx) + 0.5) * (arena.x_max - arena.x_min) / nx
    ys = arena.y_min + (np.arange(ny) + 0.5) * (arena.y_max - arena.y_min) / ny
    return xs, ys


def coverage_radius(cfg: EstimationMissionConfig) -> float:
    """Footprint radius of the coverage view: ``cfg.coverage_radius`` or, by default, the sensing range."""
    return float(cfg.coverage_radius or cfg.controller.comm_radius or cfg.safety.sensing_radius)


def coverage_history(log: Dict[str, np.ndarray], cfg: EstimationMissionConfig,
                     keep_steps=None, cell: Optional[float] = None) -> tuple:
    """Cumulative sensing coverage since the active release (analysis / visualisation only).

    A grid cell is *covered* once its centre has been within ``coverage_radius`` (default: the
    sensing range, 0.4 m) of
    any robot at any time step since the current release started. At the first step of every
    release (t = 0, 60, 120 s) the map is reset to "nothing covered" and accumulation starts
    again from the next step. Returns (xs, ys, fraction covered at every step (T,),
    {step: (ny, nx) bool map} for the steps in ``keep_steps``).
    """
    cell = cfg.coverage_cell if cell is None else cell
    rad = coverage_radius(cfg)
    xs, ys = coverage_grid(cfg.arena, cell)
    X, Y = np.meshgrid(xs, ys)
    C = np.column_stack([X.ravel(), Y.ravel()])
    P, T = log["positions"], len(log["t"])
    ev = log["event"] if "event" in log else np.zeros(T, dtype=int)
    keep = set(int(k) for k in (keep_steps if keep_steps is not None else []))
    covered = np.zeros(len(C), dtype=bool)
    frac = np.zeros(T)
    maps = {}
    r2 = rad * rad
    for k in range(T):
        if k == 0 or ev[k] != ev[k - 1]:
            covered[:] = False                       # new release: the whole field is green again
        else:
            d2 = ((C[:, None, :] - P[k][None, :, :]) ** 2).sum(axis=2)
            covered |= (d2 <= r2).any(axis=1)
        frac[k] = covered.mean()
        if k in keep:
            maps[k] = covered.reshape(len(ys), len(xs)).copy()
    return xs, ys, frac, maps


def summarize_switching(log, truths, cfg: EstimationMissionConfig, auction_log: List[dict]) -> dict:
    """Per-release summary for the switching-fume mission.

    For every release: true and final (end of its minute) estimated parameters, the GMM
    norm error ||theta_hat - theta||_2, the time (from the release) until that error first
    drops below ``cfg.gmm_error_threshold``, plus the per-fume metrics of
    ``summarize_estimation`` computed on that release's window (times from the release).
    """
    truths = list(truths) if isinstance(truths, (list, tuple)) else [truths]
    src = cfg.gmm_estimate_source
    th_hat, th, err = gmm_error(log, truths, src)
    _, _, err_all = gmm_error(log, truths, "all")
    _, _, cov_frac, _ = coverage_history(log, cfg)
    ev = log["event"] if "event" in log else np.zeros(len(log["t"]), dtype=int)
    thr = cfg.gmm_error_threshold
    releases = []
    for e, tr in enumerate(truths):
        sel = np.flatnonzero(ev == e)
        if sel.size == 0:
            continue
        t0, t1 = float(log["t"][sel[0]]), float(log["t"][sel[-1]])
        sub = {k: v[sel] for k, v in log.items() if isinstance(v, np.ndarray) and len(v) == len(log["t"])}
        sub["t"] = log["t"][sel] - t0
        sub["event"] = np.zeros(sel.size, dtype=int)
        auc = [a for a in auction_log if t0 <= a["t"] <= t1]
        se = summarize_estimation(sub, tr, cfg, auc)
        ee = err[sel]
        below = np.flatnonzero(np.nan_to_num(ee, nan=np.inf) < thr)
        known_both = sub["confirmed"].any(axis=1).all(axis=1)          # some robot knows every fume
        releases.append({
            "release": e + 1,
            "t_start_s": round(t0, 3),
            "t_end_s": round(t1, 3),
            "true_theta": np.round(th[sel[-1]], 4).tolist(),
            "final_theta_estimate": [None if np.isnan(v) else round(float(v), 4) for v in th_hat[sel[-1]]],
            "gmm_norm_error_final": None if np.isnan(ee[-1]) else round(float(ee[-1]), 5),
            "gmm_norm_error_min": None if np.all(np.isnan(ee)) else round(float(np.nanmin(ee)), 5),
            "gmm_norm_error_final_all_robots_avg": (None if np.isnan(err_all[sel[-1]])
                                                    else round(float(err_all[sel[-1]]), 5)),
            "time_to_gmm_error_below_threshold_s": round(float(sub["t"][below[0]]), 3) if below.size else None,
            "stays_below_threshold_after_first_crossing": bool(below.size and
                                                              np.all(np.nan_to_num(ee[below[0]:], nan=np.inf) < thr)),
            "both_fumes_detected_s": metrics.first_time(sub["t"], known_both),
            "arena_covered_fraction_end": round(float(cov_frac[sel[-1]]), 4),
            "time_to_90pct_arena_covered_s": _r3(metrics.first_time(sub["t"], cov_frac[sel] >= 0.9)),
            "min_interrobot_distance_m": se["min_interrobot_distance_m"],
            "fumes": se["fumes"],
        })
    return {
        "duration_s": float(log["t"][-1]),
        "n_releases": len(releases),
        "period_s": cfg.truth.period,
        "gmm_error_definition": "||theta_hat - theta||_2, theta = [mu1x, mu1y, s1^2, mu2x, mu2y, s2^2]",
        "gmm_estimate_source": src,
        "gmm_error_threshold": thr,
        "coverage_view": f"cells of {cfg.coverage_cell:g} m; covered = centre within "
                         f"{coverage_radius(cfg):g} m of any robot "
                         f"since the release (reset at every release)",
        "min_interrobot_distance_m": round(float(log["min_distance"].min()), 4),
        "releases": releases,
    }
