"""Tests for the switching-plume mission (allocation, safety, schedule, cap)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plume_coverage.allocation import run_cbaa
from plume_coverage.config import ArenaConfig, MissionConfig, ScheduleConfig
from plume_coverage.mission import MissionSimulation, summarize_mission
from plume_coverage.safety import barrier_filter
from plume_coverage.schedule import PlumeSchedule
from plume_coverage.voronoi import delaunay_neighbors


def test_cbaa_respects_cap_and_fills_slots():
    rng = np.random.default_rng(3)
    for _ in range(20):
        P = rng.uniform([-1.5, -0.9], [1.5, 0.9], size=(10, 2))
        means = rng.uniform([-1.2, -0.6], [1.2, 0.6], size=(2, 2))
        assign, rounds = run_cbaa(P, [means] * 10, delaunay_neighbors(P), robots_per_plume=3)
        assert (assign == 0).sum() == 3 and (assign == 1).sum() == 3
        assert (assign == -1).sum() == 4
        assert rounds < 50


def test_cbaa_prefers_nearby_robots():
    P = np.array([[-1.0, 0.0], [-1.1, 0.1], [-0.9, -0.1], [1.0, 0.0], [1.1, 0.1], [0.9, -0.1]])
    means = np.array([[-1.0, 0.0], [1.0, 0.0]])
    assign, _ = run_cbaa(P, [means] * 6, delaunay_neighbors(P), robots_per_plume=3)
    assert assign.tolist() == [0, 0, 0, 1, 1, 1]


def test_barrier_blocks_head_on_approach():
    u = barrier_filter(np.array([0.2, 0.0]), np.array([0.0, 0.0]), np.array([[0.17, 0.0]]),
                       safety_distance=0.17, gamma=10.0)
    assert u[0] <= 1e-9  # h = 0 -> no approach allowed


def test_no_entry_zone_pushes_robot_out():
    u = barrier_filter(np.zeros(2), np.array([0.1, 0.0]), np.empty((0, 2)), 0.17, 10.0,
                       zone_centers=np.array([[0.0, 0.0]]), zone_radii=np.array([0.5]))
    assert u[0] > 0  # moves away from the zone centre


def test_collision_constraint_has_priority_over_no_entry_zone():
    """Inside a no-entry zone with a robot in the way out: the robot must not approach it."""
    u = barrier_filter(np.zeros(2), np.array([0.1, 0.0]), np.array([[0.27, 0.0]]), 0.17, 10.0,
                       zone_centers=np.array([[0.0, 0.0]]), zone_radii=np.array([0.5]))
    assert u[0] <= 1e-9           # h = 0 with the neighbour -> no motion towards it, even to leave the zone


def test_schedule_constraints():
    sc = ScheduleConfig(n_events=6, seed=5)
    arena = ArenaConfig()
    sch = PlumeSchedule.from_config(sc, arena)
    prev = None
    for ev in sch.events:
        m = ev.field.means
        assert np.linalg.norm(m[0] - m[1]) >= sc.min_plume_separation - 1e-3
        assert np.all(m[:, 0] >= arena.x_min + sc.wall_margin - 1e-3)
        if prev is not None:
            d = np.linalg.norm(m[:, None] - prev[None], axis=2)
            assert d.min() >= sc.min_shift_from_previous - 1e-3
        prev = m


def test_short_mission_never_exceeds_cap():
    cfg = MissionConfig()
    cfg.schedule.n_events = 2
    cfg.schedule.period = 25.0
    sim = MissionSimulation(cfg)
    log = sim.run(verbose=False)
    assert log["near_count"].max() <= cfg.tasks.robots_per_plume
    assert log["min_distance"].min() >= cfg.safety.safety_distance - 0.01
    s = summarize_mission(log, sim.event_log, cfg)
    for e in s["events"]:
        for p in e["plumes"]:
            assert p["all_trackers_arrived_s"] is not None
