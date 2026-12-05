"""Decentralized task allocation: Consensus-Based Auction Algorithm (CBAA).

Choi, Brunet & How, "Consensus-based decentralized auctions for robust task
allocation," IEEE T-RO, 2009.

Tasks are *slots*: plume m has ``robots_per_plume`` slots, so at most that many
robots can ever be assigned to it. Every robot bids on slots using only its own
belief of the plume locations; bids are agreed on by max-consensus with
communication neighbours. Robots that win no slot become surveyors.
"""

from __future__ import annotations

from typing import List, Sequence, Set
import numpy as np


def slot_bids(position: np.ndarray, plume_means: np.ndarray, robots_per_plume: int) -> np.ndarray:
    """Bid of one robot on every slot: closer plume -> higher bid (strictly positive)."""
    d = np.linalg.norm(np.asarray(plume_means) - position, axis=1)
    per_plume = 1.0 / (0.1 + d)
    return np.repeat(per_plume, robots_per_plume)  # slot s belongs to plume s // robots_per_plume


class CBAAAgent:
    """State of one robot in the auction."""

    def __init__(self, robot_id: int, bids: np.ndarray):
        self.id = robot_id
        self.c = np.asarray(bids, dtype=float)       # own bids
        self.y = np.zeros_like(self.c)               # best known bid per slot
        self.z = -np.ones(self.c.shape, dtype=int)   # best known winner per slot
        self.task = None                             # slot this robot holds

    def _beats(self, bid: float, bidder: int, j: int) -> bool:
        return bid > self.y[j] or (bid == self.y[j] and self.z[j] >= 0 and bidder < self.z[j])

    def auction_phase(self) -> None:
        if self.task is not None:
            return
        valid = [j for j in range(len(self.c)) if self._beats(self.c[j], self.id, j)]
        if not valid:
            return
        j = max(valid, key=lambda k: (self.c[k], -k))  # highest bid, then lowest slot index
        self.task = j
        self.y[j] = self.c[j]
        self.z[j] = self.id

    def consensus_phase(self, neighbor_states: Sequence[tuple]) -> None:
        """neighbor_states: list of (y, z) arrays received from neighbours."""
        for y_k, z_k in neighbor_states:
            for j in range(len(self.y)):
                if z_k[j] < 0:
                    continue
                if y_k[j] > self.y[j] or (y_k[j] == self.y[j] and (self.z[j] < 0 or z_k[j] < self.z[j])):
                    self.y[j] = y_k[j]
                    self.z[j] = z_k[j]
        if self.task is not None and self.z[self.task] != self.id:
            self.task = None  # outbid -> release and bid again next round


def run_cbaa(positions: np.ndarray, beliefs: Sequence[np.ndarray], neighbors: List[Set[int]],
             robots_per_plume: int, max_rounds: int = 200):
    """Run synchronous CBAA rounds until agreement.

    positions: (N, 2) robot positions
    beliefs:   per-robot (K, 2) array of believed plume centres
    neighbors: communication graph (list of neighbour index sets)

    Returns (assignment, rounds) where assignment[i] = plume index or -1 (surveyor).
    """
    n = positions.shape[0]
    agents = [CBAAAgent(i, slot_bids(positions[i], beliefs[i], robots_per_plume)) for i in range(n)]
    stable, rounds = 0, 0
    for rounds in range(1, max_rounds + 1):
        before = [(a.y.copy(), a.z.copy(), a.task) for a in agents]
        for a in agents:
            a.auction_phase()
        msgs = [(a.y.copy(), a.z.copy()) for a in agents]
        for i, a in enumerate(agents):
            a.consensus_phase([msgs[k] for k in neighbors[i]])
        changed = any(not (np.array_equal(b[0], a.y) and np.array_equal(b[1], a.z) and b[2] == a.task)
                      for b, a in zip(before, agents))
        stable = 0 if changed else stable + 1
        if stable >= 2:
            break
    assignment = np.array([-1 if a.task is None else a.task // robots_per_plume for a in agents])
    return assignment, rounds


def run_cbaa_aligned(positions: np.ndarray, means: Sequence[np.ndarray], available: Sequence[np.ndarray],
                     current_roles: Sequence[int], perms: dict, neighbors: List[Set[int]],
                     robots_per_plume: int, hysteresis: float = 1.0, max_rounds: int = 200):
    """CBAA where every robot uses its *own* estimate and its *own* fume labels.

    means[i]      (K, 2) robot i's estimated fume centres
    available[i]  (K,) bool, fumes robot i considers localised (it bids only on those)
    current_roles robot i's current fume (own label) or -1; that fume's bid is multiplied by
                  ``hysteresis`` so roles don't flip back and forth
    perms[(i, k)] permutation mapping robot k's fume labels to robot i's labels
                  (fume pi[m] of k == fume m of i)
    Messages (y, z) received from k are re-indexed into i's labels before consensus.
    Returns (assignment in each robot's own labels, rounds).
    """
    n = positions.shape[0]
    R = robots_per_plume
    agents = []
    for i in range(n):
        K = len(means[i])
        d = np.linalg.norm(np.asarray(means[i]) - positions[i], axis=1)
        b = (1.0 / (0.1 + d)) * np.asarray(available[i], dtype=float)
        if current_roles[i] >= 0:
            b[current_roles[i]] *= hysteresis
        agents.append(CBAAAgent(i, np.repeat(b, R)))
    stable = 0
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        before = [(a.y.copy(), a.z.copy(), a.task) for a in agents]
        for a in agents:
            a.auction_phase()
        msgs = [(a.y.copy(), a.z.copy()) for a in agents]
        for i, a in enumerate(agents):
            inbox = []
            for k in neighbors[i]:
                pi = perms[(i, k)]
                idx = np.concatenate([np.arange(pi[m] * R, pi[m] * R + R) for m in range(len(pi))])
                inbox.append((msgs[k][0][idx], msgs[k][1][idx]))
            a.consensus_phase(inbox)
        changed = any(not (np.array_equal(b[0], a.y) and np.array_equal(b[1], a.z) and b[2] == a.task)
                      for b, a in zip(before, agents))
        stable = 0 if changed else stable + 1
        if stable >= 2:
            break
    assignment = np.array([-1 if a.task is None else a.task // R for a in agents])
    return assignment, rounds


class AsyncSlotAuction:
    """Persistent, asynchronous consensus-based auction for range-limited robots.

    Every robot keeps, for each slot (fume m has ``robots_per_plume`` slots), the best
    claim it knows of: bid y, winner z and the time ts at which the winner last
    refreshed it. Claims are merged whenever two robots are within communication
    range (max-consensus on bids; newest information for the same winner), so
    knowledge spreads by gossip even though the network is rarely connected.

    * Claims persist: not hearing a holder does not free its slot (otherwise far-away
      robots would keep re-claiming slots that are in fact taken).
    * A robot that gives up a slot leaves a *release record* (z = -(id + 2)), which
      spreads like a claim and frees the slot everywhere it arrives.
    * Conflicting claims (two robots that never met both took a slot) are resolved the
      moment their information meets: higher bid wins, the loser bids again.
    """

    def __init__(self, robot_id: int, n_slots: int, expiry: float):
        self.id = robot_id
        self.y = np.zeros(n_slots)
        self.z = -np.ones(n_slots, dtype=int)
        self.ts = np.full(n_slots, -np.inf)
        self.task: int | None = None
        self.expiry = expiry

    def message(self):
        return self.y.copy(), self.z.copy(), self.ts.copy()

    def release(self, t: float) -> None:
        if self.task is not None:
            j = self.task
            self.y[j], self.z[j], self.ts[j] = 0.0, -(self.id + 2), t
        self.task = None

    def step(self, t: float, bids: np.ndarray, inbox: List[tuple]) -> None:
        """bids: own bid per slot (0 = not interested). inbox: (y, z, ts) re-indexed to own labels."""
        for j in range(len(self.y)):   # safety net: forget very old foreign claims
            if self.z[j] >= 0 and self.z[j] != self.id and t - self.ts[j] > self.expiry:
                self.y[j], self.z[j], self.ts[j] = 0.0, -1, -np.inf
        # our own stale claims (slots we no longer hold, e.g. after our fume labels changed)
        # become release records, so they stop blocking the slot anywhere they have spread
        for j in range(len(self.y)):
            if self.z[j] == self.id and j != self.task:
                self.y[j], self.z[j], self.ts[j] = 0.0, -(self.id + 2), t
        for y_k, z_k, ts_k in inbox:
            for j in range(len(self.y)):
                zk = z_k[j]
                if zk == -1:
                    continue
                if zk == self.id and j != self.task:
                    continue                                   # claims in our name we don't hold: ignore
                if zk <= -2:                                   # release record of robot h
                    h = -zk - 2
                    if self.z[j] == h and h != self.id and ts_k[j] > self.ts[j]:
                        self.y[j], self.z[j], self.ts[j] = 0.0, zk, ts_k[j]
                    continue
                if zk == self.z[j]:
                    if zk != self.id and ts_k[j] > self.ts[j]:
                        self.y[j], self.ts[j] = y_k[j], ts_k[j]
                elif (self.z[j] < 0 or y_k[j] > self.y[j] or
                      (y_k[j] == self.y[j] and zk < self.z[j])):
                    if self.z[j] <= -2 and -self.z[j] - 2 == zk and ts_k[j] < self.ts[j]:
                        continue                               # an older claim we know was released
                    self.y[j], self.z[j], self.ts[j] = y_k[j], zk, ts_k[j]
        if self.task is not None and self.z[self.task] != self.id:
            self.task = None                                   # outbid
        if self.task is not None and bids[self.task] <= 0:
            self.release(t)                                    # fume no longer localised for us
        if self.task is not None:                              # holder refreshes its claim
            self.y[self.task], self.ts[self.task] = bids[self.task], t
            return
        valid = [j for j in range(len(bids)) if bids[j] > 0 and
                 (self.z[j] < 0 or bids[j] > self.y[j] or (bids[j] == self.y[j] and self.id < self.z[j]))]
        if valid:
            j = max(valid, key=lambda k: (bids[k], -k))
            self.task = j
            self.y[j], self.z[j], self.ts[j] = bids[j], self.id, t


class GossipAllocator:
    """Self-healing decentralized role allocation by gossiping everyone's latest status.

    Each robot keeps a table with one row per robot X: (ts, cx, cy, bid) = the last thing X
    said about itself: the centre of the fume it tracks (NaN = surveyor), how strong its
    claim is, and when it said it. Robots in range merge tables keeping the newest row per
    robot, so news about X can only be replaced by newer news from X - stale claims heal
    themselves without explicit release messages, and fume identity is by location, not
    by label.

    Local decision (each step) with cap C trackers per fume:
      * tracking m and more than C known trackers of m -> leave if I am not among the C best
      * surveyor -> join the fume with my best bid that has < C known trackers, or take over
        if my bid beats the C-th strongest known tracker by the hysteresis factor
    """

    def __init__(self, robot_id: int, n_robots: int, cap: int, expiry: float, hysteresis: float,
                 same_fume_dist: float = 0.5):
        self.id, self.N, self.cap = robot_id, n_robots, cap
        self.expiry, self.hyst, self.same = expiry, hysteresis, same_fume_dist
        self.ts = np.full(n_robots, -np.inf)
        self.c = np.full((n_robots, 2), np.nan)
        self.bid = np.zeros(n_robots)

    def message(self):
        return self.ts.copy(), self.c.copy(), self.bid.copy()

    def merge(self, msgs: List[tuple]) -> None:
        for ts, c, b in msgs:
            newer = ts > self.ts
            newer[self.id] = False
            self.ts[newer], self.c[newer], self.bid[newer] = ts[newer], c[newer], b[newer]

    def _trackers_of(self, centre: np.ndarray, t: float) -> List[int]:
        fresh = (t - self.ts) <= self.expiry
        has = ~np.isnan(self.c[:, 0])
        d = np.linalg.norm(np.nan_to_num(self.c, nan=1e6) - centre, axis=1)
        idx = np.flatnonzero(fresh & has & (d < self.same))
        return [int(x) for x in idx if x != self.id]

    def decide(self, t: float, means: np.ndarray, ok: np.ndarray, bids: np.ndarray, role: int) -> int:
        """means/ok/bids per own fume label; returns the new role (fume label or -1)."""
        K = len(means)
        if role >= 0 and not ok[role]:
            role = -1
        if role >= 0:
            team = self._trackers_of(means[role], t)
            if len(team) + 1 > self.cap:
                ranked = sorted(team + [self.id],
                                key=lambda x: (-(bids[role] if x == self.id else self.bid[x]), x))
                if self.id not in ranked[:self.cap]:
                    role = -1
        if role < 0:
            best, best_bid = -1, 0.0
            for m in range(K):
                if not ok[m] or bids[m] <= 0:
                    continue
                team = self._trackers_of(means[m], t)
                if len(team) < self.cap:
                    score = bids[m]
                else:
                    # compare with the C-th strongest known tracker (the one I would displace), not
                    # with the weakest listed one: with more than C listed (stale claims of robots
                    # out of range, or a transient overflow) the weakest is not on the team, and
                    # beating it would let a robot that just left rejoin at once
                    cth = sorted((self.bid[x] for x in team), reverse=True)[self.cap - 1]
                    score = bids[m] if bids[m] > self.hyst * cth else 0.0
                if score > best_bid:
                    best, best_bid = m, score
            role = best
        # publish my own status
        self.ts[self.id] = t
        self.c[self.id] = means[role] if role >= 0 else np.nan
        self.bid[self.id] = bids[role] if role >= 0 else 0.0
        return role
