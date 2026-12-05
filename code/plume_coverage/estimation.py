"""Decentralized estimation of the fume parameters.

Unknowns (the "four values"):  mu_1 (2-D), sigma_1^2, mu_2 (2-D), sigma_2^2.
State of each robot's filter (K = 2 fumes, 3 numbers per fume):

    x = [mu_1x, mu_1y, log sigma_1^2,  mu_2x, mu_2y, log sigma_2^2]

The log-variance keeps sigma^2 > 0. Known to the robots: number of fumes K,
fume strength w and background floor eps.

Per control step every robot

1. **EKF update** with its own reading z = eps + sum_m w exp(-||p-mu_m||^2 / 2 sigma_m^2) + v;
2. **consensus on information** with its neighbours (Battistelli & Chisci 2014):
   the information pairs (Y = P^-1, y = Y x) of the robot and its neighbours are
   averaged with Metropolis weights, fume by fume, after **label alignment**
   (neighbour's "fume 1" may be this robot's "fume 2");
3. **detection**: a fume that is not yet in the robot's model is found by a grid
   fit on a buffer of recent readings (own + shared by neighbours) and then
   handed to the EKF.

A fume that is in the model is *confirmed*; once its centre standard deviation
is below ``localized_std`` it is *localised* (used for role allocation).
"""

from __future__ import annotations

from collections import deque
from itertools import permutations
from typing import List, Optional, Sequence, Tuple
import numpy as np

from .config import ArenaConfig, EstimatorConfig
from .density import GaussianPlumeField

NS = 3  # states per fume


# ---------------------------------------------------------------------------
# Measurement model
# ---------------------------------------------------------------------------

def measurement_model(x: np.ndarray, p: np.ndarray, active: np.ndarray, weight: float,
                      floor: float) -> Tuple[float, np.ndarray]:
    """Predicted reading h(x; p) and Jacobian dh/dx (only active fumes are modelled)."""
    h = floor
    H = np.zeros_like(x)
    for m in np.flatnonzero(active):
        mu = x[NS * m:NS * m + 2]
        var = np.exp(x[NS * m + 2])
        d = p - mu
        d2 = d @ d
        g = weight * np.exp(-d2 / (2.0 * var))
        h += g
        H[NS * m:NS * m + 2] = g * d / var          # dh/dmu
        H[NS * m + 2] = g * d2 / (2.0 * var)        # dh/d(log var)
    return h, H


def blocks(m: int) -> slice:
    return slice(NS * m, NS * m + NS)


# ---------------------------------------------------------------------------
# Label alignment
# ---------------------------------------------------------------------------

def align_permutation(xa: np.ndarray, Pa: np.ndarray, ca: np.ndarray,
                      xb: np.ndarray, Pb: np.ndarray, cb: np.ndarray, K: int,
                      unmatched_cost: float = 9.0, max_pair_cost: float = 25.0) -> Tuple[int, ...]:
    """Permutation pi such that fume pi[m] of B is the same physical fume as fume m of A.

    Pair costs (position blocks only):
      * both confirmed:   min(||mu_a - mu_b||^2 / (tr P_a + tr P_b), max_pair_cost)
      * one confirmed:    unmatched_cost   (a known fume left without partner)
      * none confirmed:   0
    The penalty for leaving a confirmed fume unmatched makes the alignment pair up the
    same physical fumes even when the two robots know different subsets of them.
    """
    best, best_cost = tuple(range(K)), np.inf
    for perm in permutations(range(K)):
        cost = 0.0
        for m in range(K):
            j = perm[m]
            if ca[m] and cb[j]:
                d = xa[NS * m:NS * m + 2] - xb[NS * j:NS * j + 2]
                va = np.trace(Pa[NS * m:NS * m + 2, NS * m:NS * m + 2])
                vb = np.trace(Pb[NS * j:NS * j + 2, NS * j:NS * j + 2])
                cost += min((d @ d) / (va + vb + 1e-9), max_pair_cost)
            elif ca[m] or cb[j]:
                cost += unmatched_cost
        if cost < best_cost - 1e-12:
            best, best_cost = perm, cost
    return best


def permute_state(x: np.ndarray, P: np.ndarray, c: np.ndarray, perm: Sequence[int]):
    """Reorder fumes of (x, P, c) so that new fume m = old fume perm[m]."""
    idx = np.concatenate([np.arange(NS * j, NS * j + NS) for j in perm])
    return x[idx], P[np.ix_(idx, idx)], np.asarray(c)[list(perm)]


# ---------------------------------------------------------------------------
# Detection: grid fit of one missing fume on residual readings
# ---------------------------------------------------------------------------

def grid_fit_one(points: np.ndarray, resid: np.ndarray, candidates: np.ndarray,
                 variances: Sequence[float], weight: float, support_sigmas: float = 1.0):
    """Best single fume (centre, variance) explaining ``resid``; returns (c, v, sse_gain).

    Only candidates with at least one reading within ``support_sigmas`` standard
    deviations of their centre are allowed: a fume is never "detected" in a place
    where no robot has measured.
    """
    d2 = ((candidates[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)   # (C, N)
    near2 = d2.min(axis=1)
    sse0 = float(resid @ resid)
    best = (None, None, 0.0)
    for v in variances:
        pred = weight * np.exp(-d2 / (2.0 * v))                           # (C, N)
        sse = ((resid[None, :] - pred) ** 2).sum(axis=1)
        sse[near2 > (support_sigmas ** 2) * v] = np.inf
        k = int(np.argmin(sse))
        gain = sse0 - float(sse[k])
        if gain > best[2]:
            best = (candidates[k].copy(), float(v), gain)
    return best


# ---------------------------------------------------------------------------
# Gossiped measurement map
# ---------------------------------------------------------------------------

class DataMap:
    """Cell-averaged readings: cell -> [x_mean, y_mean, z_mean, count, t_last].

    A robot adds its own readings; when two robots are in range they merge their maps
    (a cell is taken from whichever robot has more readings in it, so repeated merges
    never double-count). Raw evidence therefore spreads by gossip, and every robot can
    check any belief - its own or one it adopted - against everything the team measured.
    """

    def __init__(self, cell: float):
        self.cell = cell
        self.cells: dict = {}

    def add(self, p: np.ndarray, z: float, t: float) -> None:
        key = (int(np.floor(p[0] / self.cell)), int(np.floor(p[1] / self.cell)))
        e = self.cells.get(key)
        if e is None:
            self.cells[key] = [float(p[0]), float(p[1]), float(z), 1, t]
        else:
            n = e[3] + 1
            e[0] += (p[0] - e[0]) / n
            e[1] += (p[1] - e[1]) / n
            e[2] += (z - e[2]) / n
            e[3] = n
            e[4] = t

    def merge(self, other: "DataMap") -> None:
        mine = self.cells
        for key, e in other.cells.items():
            m = mine.get(key)
            if m is None or e[3] > m[3]:
                mine[key] = list(e)

    def arrays(self):
        if not self.cells:
            return np.empty((0, 2)), np.empty(0), np.empty(0)
        a = np.array(list(self.cells.values()))
        return a[:, :2], a[:, 2], a[:, 3]


# ---------------------------------------------------------------------------
# Per-robot estimator
# ---------------------------------------------------------------------------

class PlumeEstimator:
    def __init__(self, cfg: EstimatorConfig, arena: ArenaConfig, K: int, weight: float,
                 floor: float, noise_std: float):
        self.cfg, self.arena, self.K = cfg, arena, K
        self.weight, self.floor = weight, floor
        self.R = noise_std ** 2
        self.noise_std = noise_std
        self.x = np.zeros(NS * K)
        self.P = np.eye(NS * K)
        self.confirmed = np.zeros(K, dtype=bool)
        self.buffer: deque = deque(maxlen=cfg.buffer_size)
        self.last_detect = -np.inf
        self.last_refit = -np.inf
        self.confirmed_since = np.full(K, np.inf)
        self._t = 0.0
        self._fails = np.zeros(K, dtype=int)
        self.evidence = np.full(K, -np.inf)       # last time anyone measured support for fume m
        self.data = DataMap(cfg.data_cell)
        self.last_validate = -np.inf
        self._wall = np.zeros(K, dtype=int)       # steps a centre has been pinned at the arena wall
        self.vetoes: List[Tuple[float, float, float]] = []   # (x, y, time)
        self._step = 0
        g = cfg.detect_grid
        xs = np.arange(arena.x_min + g / 2, arena.x_max, g)
        ys = np.arange(arena.y_min + g / 2, arena.y_max, g)
        X, Y = np.meshgrid(xs, ys)
        self._candidates = np.column_stack([X.ravel(), Y.ravel()])
        self._logvar_bounds = (np.log(cfg.variance_bounds[0]), np.log(cfg.variance_bounds[1]))

    # ---------------- read-outs ----------------
    @property
    def has_belief(self) -> bool:
        return bool(self.confirmed.any())

    def means(self) -> np.ndarray:
        return np.array([self.x[NS * m:NS * m + 2] for m in range(self.K)])

    def variances(self) -> np.ndarray:
        return np.exp(np.array([self.x[NS * m + 2] for m in range(self.K)]))

    def centre_std(self) -> np.ndarray:
        out = np.full(self.K, np.inf)
        for m in range(self.K):
            if self.confirmed[m]:
                B = self.P[NS * m:NS * m + 2, NS * m:NS * m + 2]
                out[m] = float(np.sqrt(np.linalg.eigvalsh(B).max()))
        return out

    def localized(self) -> np.ndarray:
        return self.confirmed & (self.centre_std() < self.cfg.localized_std)

    def belief_field(self, only_localized: bool = False) -> GaussianPlumeField:
        mask = self.localized() if only_localized else self.confirmed
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return None
        return GaussianPlumeField(self.means()[idx], self.variances()[idx],
                                  np.full(idx.size, self.weight), floor=self.floor)

    def snapshot(self):
        """Message sent to neighbours for consensus."""
        return self.x.copy(), self.P.copy(), self.confirmed.copy()

    # ---------------- buffer / sharing ----------------
    def add_sample(self, p: np.ndarray, z: float) -> None:
        self.buffer.append((float(p[0]), float(p[1]), float(z)))

    # ---------------- EKF ----------------
    def ekf_step(self, p: np.ndarray, z: float, t: float = 0.0) -> None:
        self._step += 1
        self._t = t
        if self._step % self.cfg.buffer_every == 0:
            self.add_sample(p, z)
            if self.cfg.use_data_map:
                self.data.add(p, z, t)
        if not self.has_belief:
            return
        c = self.cfg
        act = np.repeat(self.confirmed, NS)
        q = np.tile([c.q_pos, c.q_pos, c.q_logvar], self.K)
        self.P[np.ix_(act, act)] += np.diag(q[act])
        for m in np.flatnonzero(self.confirmed):
            mu = self.x[NS * m:NS * m + 2]
            sig = np.sqrt(np.exp(self.x[NS * m + 2]))
            if np.linalg.norm(p - mu) < 1.5 * sig and (z - self.floor) > c.detect_threshold:
                self.evidence[m] = t                 # we are measuring this fume right now
            elif t - self.evidence[m] > c.forget_after:
                sl = slice(NS * m, NS * m + 2)
                self.P[sl, sl] += np.eye(2) * c.forget_q_pos   # nobody supports it: forget slowly
                if t - self.evidence[m] > c.drop_after and self.centre_std()[m] > c.localized_std:
                    self._drop(m)                               # long unsupported -> free the slot
                    act = np.repeat(self.confirmed, NS)
        h, H = measurement_model(self.x, p, self.confirmed, self.weight, self.floor)
        if self._falsify(p, z):
            return
        innov = z - h
        # Gate: a high reading far from every modelled fume comes from a fume that is not
        # in the model yet -> leave it to detection instead of dragging a wrong fume over.
        if innov > 4 * self.noise_std:
            near = False
            for m in np.flatnonzero(self.confirmed):
                d = np.linalg.norm(p - self.x[NS * m:NS * m + 2])
                if d < 2.5 * np.sqrt(np.exp(self.x[NS * m + 2])):
                    near = True
            if not near:
                return
        H = H * act
        S = H @ self.P @ H + self.R
        Kg = (self.P @ H) / S
        self.x = self.x + Kg * innov
        I_KH = np.eye(len(self.x)) - np.outer(Kg, H)
        self.P = I_KH @ self.P @ I_KH.T + self.R * np.outer(Kg, Kg)   # Joseph form
        self._sanitize()

    # ---------------- negative evidence ----------------
    def _drop(self, m: int) -> None:
        self.evidence[m] = -np.inf
        self.confirmed[m] = False
        self.confirmed_since[m] = np.inf
        self._fails[m] = 0
        sl = blocks(m)
        self.P[sl, :] = 0.0
        self.P[:, sl] = 0.0
        self.P[sl, sl] = np.eye(NS)

    def _falsify(self, p: np.ndarray, z: float) -> bool:
        """Drop a fume that predicts a strong reading here while we keep reading background."""
        c = self.cfg
        dropped = False
        for m in np.flatnonzero(self.confirmed):
            mu = self.x[NS * m:NS * m + 2]
            g = self.weight * np.exp(-np.sum((p - mu) ** 2) / (2 * np.exp(self.x[NS * m + 2])))
            if g > c.falsify_predicted and (z - self.floor) < c.falsify_measured:
                self._fails[m] += 1
                if self._fails[m] >= c.falsify_steps:
                    self.vetoes.append((float(mu[0]), float(mu[1]), self._t))
                    self._drop(m)
                    dropped = True
            else:
                self._fails[m] = 0
        return dropped

    def validate(self, t: float) -> bool:
        """Check every modelled fume against the gossiped measurement map. A fume whose
        centre region was measured and shows only background is a phantom -> drop + veto."""
        c = self.cfg
        if not c.use_data_map or t - self.last_validate < c.validate_period or not self.confirmed.any():
            return False
        self.last_validate = t
        pts, z, _ = self.data.arrays()
        if len(z) == 0:
            return False
        dropped = False
        for m in np.flatnonzero(self.confirmed):
            mu = self.x[NS * m:NS * m + 2]
            sig = np.sqrt(np.exp(self.x[NS * m + 2]))
            near = np.linalg.norm(pts - mu, axis=1) < c.validate_radius_sigmas * sig
            if near.sum() >= c.validate_min_cells and np.mean(z[near] - self.floor) < c.validate_max_mean:
                self.vetoes.append((float(mu[0]), float(mu[1]), t))
                self._drop(m)
                dropped = True
        return dropped

    def active_vetoes(self) -> np.ndarray:
        self.vetoes = [v for v in self.vetoes if self._t - v[2] <= self.cfg.veto_time]
        return np.array([[v[0], v[1]] for v in self.vetoes]).reshape(-1, 2)

    def is_vetoed(self, centre: np.ndarray) -> bool:
        V = self.active_vetoes()
        return bool(len(V)) and bool((np.linalg.norm(V - centre, axis=1) < self.cfg.veto_radius).any())

    def merge_vetoes(self, others: List[List[Tuple[float, float, float]]]) -> None:
        """Adopt neighbours' vetoes and drop any own fume that sits on a veto."""
        for lst in others:
            for v in lst:
                if self._t - v[2] > self.cfg.veto_time:
                    continue
                if not any(abs(v[0] - w[0]) < 0.05 and abs(v[1] - w[1]) < 0.05 for w in self.vetoes):
                    self.vetoes.append(v)
        for m in np.flatnonzero(self.confirmed):
            if self.is_vetoed(self.x[NS * m:NS * m + 2]) and self.confirmed_since[m] < self._t - 0.5:
                self._drop(m)

    def enforce_separation(self) -> None:
        """Two fumes are separate sources: if two estimated centres come closer than
        ``merge_distance`` they describe the same fume -> drop the less certain one so that
        detection can look for the real second fume."""
        conf = np.flatnonzero(self.confirmed)
        std = self.centre_std()
        for a_i in range(len(conf)):
            for b_i in range(a_i + 1, len(conf)):
                a, b = conf[a_i], conf[b_i]
                if not (self.confirmed[a] and self.confirmed[b]):
                    continue
                if np.linalg.norm(self.x[NS * a:NS * a + 2] - self.x[NS * b:NS * b + 2]) < self.cfg.merge_distance:
                    drop = a if std[a] > std[b] else b
                    self.confirmed[drop] = False
                    self.confirmed_since[drop] = np.inf
                    sl = blocks(drop)
                    self.P[sl, :] = 0.0
                    self.P[:, sl] = 0.0
                    self.P[sl, sl] = np.eye(NS)

    def _sanitize(self) -> None:
        a = self.arena
        for m in range(self.K):
            x0, y0 = self.x[NS * m], self.x[NS * m + 1]
            self.x[NS * m] = np.clip(x0, a.x_min, a.x_max)
            self.x[NS * m + 1] = np.clip(y0, a.y_min, a.y_max)
            # fumes are inside the arena: an estimate the filter keeps pushing through a wall is a phantom
            if self.confirmed[m] and (x0 != self.x[NS * m] or y0 != self.x[NS * m + 1]):
                self._wall[m] += 1
                if self._wall[m] >= self.cfg.wall_drop_steps:
                    self.vetoes.append((float(self.x[NS * m]), float(self.x[NS * m + 1]), self._t))
                    self._drop(m)
                    self._wall[m] = 0
            else:
                self._wall[m] = 0
            self.x[NS * m + 2] = np.clip(self.x[NS * m + 2], *self._logvar_bounds)
        self.P = 0.5 * (self.P + self.P.T)
        self.enforce_separation()

    # ---------------- detection ----------------
    def maybe_refit(self, t: float) -> bool:
        """Refine every confirmed fume from the robot's measurement map (own + gossiped readings).

        Weighted nonlinear least squares (scipy ``least_squares``, trust-region) on
        theta = [mu_x, mu_y, log sigma^2] of the confirmed fumes, started from the current
        estimate; each map cell weighs sqrt(count) / noise_std. The result is accepted only if
        it explains the data better than the current estimate; it then replaces the estimate,
        and (J^T J)^-1 (+ a small floor) replaces its covariance, so the EKF keeps refining
        from there with new readings. Returns True if the estimate changed.
        """
        c = self.cfg
        if not c.refit or t - self.last_refit < c.refit_period:
            return False
        act = np.flatnonzero(self.confirmed)
        if act.size == 0 or len(self.data.cells) < max(c.min_samples, NS * act.size + 1):
            return False
        self.last_refit = t
        from scipy.optimize import least_squares
        pts, z, n = self.data.arrays()
        wgt = np.sqrt(n) / np.sqrt(self.R)
        idx = np.concatenate([np.arange(NS * m, NS * m + NS) for m in act])
        a = self.arena
        lo_v, hi_v = np.log(c.refit_var_bounds[0]), np.log(c.refit_var_bounds[1])
        lb = np.tile([a.x_min, a.y_min, lo_v], act.size)
        ub = np.tile([a.x_max, a.y_max, hi_v], act.size)
        x0 = np.clip(self.x[idx], lb + 1e-9, ub - 1e-9)

        def resid(th):
            pred = np.full(len(z), self.floor)
            for k in range(act.size):
                mu, lv = th[NS * k:NS * k + 2], th[NS * k + 2]
                pred += self.weight * np.exp(-((pts - mu) ** 2).sum(axis=1) / (2.0 * np.exp(lv)))
            return wgt * (pred - z)

        cost0 = 0.5 * float(resid(x0) @ resid(x0))
        try:
            sol = least_squares(resid, x0, bounds=(lb, ub), method="trf",
                                x_scale=np.tile([0.05, 0.05, 0.3], act.size), max_nfev=c.refit_max_nfev)
        except (ValueError, np.linalg.LinAlgError):
            return False
        if not np.all(np.isfinite(sol.x)) or sol.cost >= cost0:
            return False
        J = sol.jac
        cov = np.linalg.pinv(J.T @ J) + np.eye(len(idx)) * c.refit_cov_floor
        self.x[idx] = sol.x
        self.P[idx, :] = 0.0
        self.P[:, idx] = 0.0
        self.P[np.ix_(idx, idx)] = 0.5 * (cov + cov.T)
        return True

    def maybe_detect(self, t: float) -> bool:
        """Add missing fumes (or move a stale, non-localised one) using the reading buffer.

        * missing fume: grid fit on the residual (readings minus the modelled fumes);
        * stale fume (confirmed > ``stale_time`` s ago but still not localised): refit it
          without its own contribution; if the data clearly prefer a place > 0.3 m away,
          move it there (recovers from a wrong early detection).
        Returns True if the model changed.
        """
        c = self.cfg
        if t - self.last_detect < c.redetect_period or len(self.buffer) < c.min_samples:
            return False
        loc = self.localized()
        stale = self.confirmed & ~loc & (t - self.confirmed_since > c.stale_time)
        todo = list(np.flatnonzero(~self.confirmed)) + list(np.flatnonzero(stale))
        if not todo:
            return False
        self.last_detect = t
        if c.use_data_map and len(self.data.cells) >= c.min_samples:
            pts, z, _ = self.data.arrays()
        else:
            data = np.array(self.buffer)
            pts, z = data[:, :2], data[:, 2]
        changed = False
        for m in todo:
            others = [j for j in np.flatnonzero(self.confirmed) if j != m]
            resid = z - self.floor
            for j in others:
                d2 = ((pts - self.x[NS * j:NS * j + 2]) ** 2).sum(axis=1)
                resid = resid - self.weight * np.exp(-d2 / (2 * np.exp(self.x[NS * j + 2])))
            if resid.max() < c.detect_threshold:
                continue
            cand = self._candidates
            for j in others:  # never put two fumes on the same spot
                cand = cand[np.linalg.norm(cand - self.x[NS * j:NS * j + 2], axis=1) > 0.5]
            V = self.active_vetoes()
            for v in V:       # nor on a place shown to be empty
                cand = cand[np.linalg.norm(cand - v, axis=1) > self.cfg.veto_radius]
            centre, var, gain = grid_fit_one(pts, resid, cand, c.detect_variances, self.weight)
            if centre is None or gain < c.min_sse_gain:
                continue
            # enough high readings around the candidate?
            dc = np.linalg.norm(pts - centre, axis=1)
            support = int(((dc < 2.0 * np.sqrt(var)) & (resid > c.detect_threshold)).sum())
            if support < c.min_support:
                continue
            if self.confirmed[m]:  # stale fume: move only if clearly better and elsewhere
                d2 = ((pts - self.x[NS * m:NS * m + 2]) ** 2).sum(axis=1)
                cur = self.weight * np.exp(-d2 / (2 * np.exp(self.x[NS * m + 2])))
                gain_cur = float(resid @ resid - (resid - cur) @ (resid - cur))
                if gain < gain_cur + c.min_sse_gain or np.linalg.norm(centre - self.x[NS * m:NS * m + 2]) < 0.3:
                    continue
            sl = blocks(m)
            self.x[sl] = [centre[0], centre[1], np.log(var)]
            self.P[sl, :] = 0.0
            self.P[:, sl] = 0.0
            self.P[sl, sl] = np.diag([c.init_pos_std ** 2, c.init_pos_std ** 2, c.init_logvar_std ** 2])
            self.confirmed[m] = True
            self.confirmed_since[m] = t
            self.evidence[m] = t
            changed = True
        return changed

    # ---------------- consensus ----------------
    def consensus(self, own_weight: float, neighbor_msgs: List[tuple], neighbor_weights: List[float],
                  gate: float = 0.5, neighbor_evidence: Optional[List[np.ndarray]] = None) -> None:
        """Consensus on information, fume by fume, with label alignment and gating.

        Fume m of this robot is fused with the aligned fume of each neighbour that has it
        confirmed and whose centre is within ``gate`` metres (otherwise the neighbour's
        information for that fume is ignored and its weight goes to this robot).
        A fume this robot lacks is adopted from neighbours (information is additive).
        """
        K = self.K
        x0, P0, c0 = self.x.copy(), self.P.copy(), self.confirmed.copy()
        aligned, ev_al = [], []
        if neighbor_evidence is None:
            neighbor_evidence = [np.full(K, -np.inf) for _ in neighbor_msgs]
        for (xj, Pj, cj), evj in zip(neighbor_msgs, neighbor_evidence):
            perm = align_permutation(x0, P0, c0, xj, Pj, cj, K)
            aligned.append(permute_state(xj, Pj, cj, perm))
            ev_al.append(np.asarray(evj)[list(perm)])
        new_x, new_P = x0.copy(), np.zeros_like(P0)
        new_c = c0.copy()
        new_ev = self.evidence.copy()
        own_std = self.centre_std()
        for m in range(K):
            sl = blocks(m)
            Y = np.zeros((NS, NS))
            y = np.zeros(NS)
            w_self = own_weight
            # reference centre for gating: own estimate, or (if this robot lacks fume m)
            # the most certain neighbour's estimate
            if c0[m]:
                ref = x0[sl][:2]
            else:
                cands = [(np.trace(Pj[sl, sl][:2, :2]), xj[sl][:2]) for (xj, Pj, cj) in aligned
                         if cj[m] and not self.is_vetoed(xj[sl][:2])]
                ref = min(cands, key=lambda a: a[0])[1] if cands else None
            for (xj, Pj, cj), wj, evj in zip(aligned, neighbor_weights, ev_al):
                if not cj[m] or self.is_vetoed(xj[sl][:2]):
                    w_self += wj
                    continue
                far = ref is None or np.linalg.norm(xj[sl][:2] - ref) > gate
                # far-away information is accepted only if our own estimate has become uncertain
                # (unsupported) and the neighbour's is fresher and more certain
                if far and not (c0[m] and own_std[m] > self.cfg.relax_gate_std and evj[m] > self.evidence[m]
                                and np.trace(Pj[sl, sl][:2, :2]) < np.trace(P0[sl, sl][:2, :2])):
                    w_self += wj
                    continue
                new_ev[m] = max(new_ev[m], evj[m])
                Yj = np.linalg.inv(Pj[sl, sl])
                Y += wj * Yj
                y += wj * Yj @ xj[sl]
            if c0[m]:
                Yi = np.linalg.inv(P0[sl, sl])
                Y += w_self * Yi
                y += w_self * Yi @ x0[sl]
            if np.allclose(Y, 0.0):
                new_P[sl, sl] = P0[sl, sl]
                continue
            if not c0[m]:
                # adopting a fume: rescale so the information isn't diluted by own zero weight
                tot = 1.0 - w_self
                Y, y = Y / max(tot, 1e-9), y / max(tot, 1e-9)
            Pm = np.linalg.inv(Y)
            new_x[sl] = Pm @ y
            new_P[sl, sl] = 0.5 * (Pm + Pm.T)
            new_c[m] = True
        self.confirmed_since[new_c & ~c0] = self._t
        self.x, self.P, self.confirmed, self.evidence = new_x, new_P, new_c, new_ev
        self._sanitize()


def metropolis_weights(neighbors: List[set]) -> List[Tuple[float, List[float]]]:
    """Metropolis–Hastings weights: w_ij = 1 / (1 + max(deg_i, deg_j)), w_ii = 1 - sum_j w_ij."""
    deg = [len(n) for n in neighbors]
    out = []
    for i, nb in enumerate(neighbors):
        ws = [1.0 / (1.0 + max(deg[i], deg[j])) for j in sorted(nb)]
        out.append((1.0 - sum(ws), ws))
    return out
