"""Time-varying plume field: a sequence of releases.

At each release time t_k = k * period the previous plumes vanish and a new set of
``plumes_per_event`` isotropic plumes appears at new locations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np

from .config import ArenaConfig, ScheduleConfig
from .density import GaussianPlumeField


@dataclass
class PlumeEvent:
    index: int
    t_start: float
    t_end: float
    field: GaussianPlumeField  # plumes only (floor handled by the users of the field)


class PlumeSchedule:
    def __init__(self, events: List[PlumeEvent]):
        self.events = events

    def __len__(self) -> int:
        return len(self.events)

    @property
    def release_times(self) -> List[float]:
        return [e.t_start for e in self.events]

    def event_index_at(self, t: float) -> int:
        for e in self.events:
            if e.t_start <= t < e.t_end:
                return e.index
        return self.events[-1].index

    def event_at(self, t: float) -> PlumeEvent:
        return self.events[self.event_index_at(t)]

    @classmethod
    def from_config(cls, sc: ScheduleConfig, arena: ArenaConfig) -> "PlumeSchedule":
        if sc.events:
            sets = [[(tuple(p["mean"]), p.get("variance", sc.variance), p.get("weight", sc.weight))
                     for p in ev] for ev in sc.events]
        else:
            sets = generate_plume_sets(sc, arena)
        events = []
        for k, plumes in enumerate(sets):
            fld = GaussianPlumeField([p[0] for p in plumes], [p[1] for p in plumes],
                                     [p[2] for p in plumes], floor=0.0)
            events.append(PlumeEvent(k, k * sc.period, (k + 1) * sc.period, fld))
        return cls(events)


def generate_plume_sets(sc: ScheduleConfig, arena: ArenaConfig):
    """Random plume centres with separation constraints (reproducible via ``seed``)."""
    rng = np.random.default_rng(sc.seed)
    lo = np.array([arena.x_min + sc.wall_margin, arena.y_min + sc.wall_margin])
    hi = np.array([arena.x_max - sc.wall_margin, arena.y_max - sc.wall_margin])
    sets, prev = [], np.empty((0, 2))
    for _ in range(sc.n_events):
        for _attempt in range(1000):
            pts = []
            for _try in range(10000):
                c = rng.uniform(lo, hi)
                ok_same = all(np.linalg.norm(c - q) >= sc.min_plume_separation for q in pts)
                ok_prev = all(np.linalg.norm(c - q) >= sc.min_shift_from_previous for q in prev)
                if ok_same and ok_prev:
                    pts.append(c)
                    if len(pts) == sc.plumes_per_event:
                        break
            if len(pts) == sc.plumes_per_event:
                break
        else:
            raise RuntimeError("could not place plumes; relax the separation constraints")
        sets.append([(tuple(np.round(c, 3)), sc.variance, sc.weight) for c in pts])
        prev = np.array(pts)
    return sets
