"""Tests for Step 2: measurement model, alignment, consensus, detection, full mission."""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plume_coverage.config import ArenaConfig, EstimatorConfig, EstimationMissionConfig
from plume_coverage.density import GaussianPlumeField
from plume_coverage.estimation import (PlumeEstimator, DataMap, align_permutation, measurement_model,
                                       metropolis_weights, NS)
from plume_coverage.allocation import GossipAllocator
from plume_coverage.estimation_mission import (EstimationMissionSimulation, summarize_estimation,
                                               summarize_switching, make_truth_schedule, gmm_error,
                                               team_estimate, coverage_history)


def make_est():
    return PlumeEstimator(EstimatorConfig(), ArenaConfig(), K=2, weight=1.0, floor=0.02, noise_std=0.05)


def set_fume(est, m, mu, var, std=0.03):
    sl = slice(NS * m, NS * m + NS)
    est.x[sl] = [mu[0], mu[1], np.log(var)]
    est.P[sl, :] = 0
    est.P[:, sl] = 0
    est.P[sl, sl] = np.diag([std ** 2, std ** 2, 0.01])
    est.confirmed[m] = True


def test_jacobian_matches_finite_difference():
    x = np.array([0.4, 0.1, np.log(0.06), -0.7, -0.3, np.log(0.07)])
    p = np.array([0.3, 0.25])
    act = np.array([True, True])
    _, H = measurement_model(x, p, act, 1.0, 0.02)
    num = np.array([(measurement_model(x + e, p, act, 1, 0.02)[0] - measurement_model(x - e, p, act, 1, 0.02)[0])
                    / 2e-6 for e in np.eye(6) * 1e-6])
    assert np.abs(H - num).max() < 1e-6


def test_alignment_swaps_labels():
    a, b = make_est(), make_est()
    set_fume(a, 0, (-1, 0), 0.05); set_fume(a, 1, (1, 0), 0.05)
    set_fume(b, 0, (1, 0.02), 0.05); set_fume(b, 1, (-1, 0.01), 0.05)
    assert align_permutation(*a.snapshot(), *b.snapshot(), 2) == (1, 0)


def test_alignment_with_partial_knowledge():
    a, b = make_est(), make_est()
    set_fume(a, 0, (-1, 0), 0.05)                      # A knows only fume at (-1, 0), in slot 0
    set_fume(b, 1, (-1, 0), 0.05)                      # B knows the same fume, in slot 1
    assert align_permutation(*a.snapshot(), *b.snapshot(), 2) == (1, 0)


def test_consensus_adopts_missing_fume_into_free_slot():
    a, b = make_est(), make_est()
    set_fume(a, 0, (-1, 0), 0.05)
    set_fume(b, 0, (1, 0.5), 0.06); set_fume(b, 1, (-1, 0), 0.05)
    a.consensus(0.5, [b.snapshot()], [0.5])
    assert a.confirmed.all()
    np.testing.assert_allclose(a.means()[0], [-1, 0], atol=1e-6)
    np.testing.assert_allclose(a.means()[1], [1, 0.5], atol=1e-6)


def test_consensus_averages_estimates():
    a, b = make_est(), make_est()
    set_fume(a, 0, (0.0, 0.0), 0.05); set_fume(b, 0, (0.1, 0.0), 0.05)
    a.consensus(0.5, [b.snapshot()], [0.5])
    np.testing.assert_allclose(a.means()[0], [0.05, 0.0], atol=1e-9)


def test_duplicate_fumes_are_merged():
    a = make_est()
    set_fume(a, 0, (0.0, 0.0), 0.05, std=0.02)
    set_fume(a, 1, (0.1, 0.0), 0.05, std=0.05)
    a._sanitize()
    assert a.confirmed.tolist() == [True, False]


def test_detection_from_buffer():
    true = GaussianPlumeField([[0.5, 0.2]], [0.05], [1.0], floor=0.02)
    rng = np.random.default_rng(0)
    est = make_est()
    for k in range(200):
        p = rng.uniform([-1.5, -0.9], [1.5, 0.9])
        if k % 2 == 0:
            p = np.array([0.5, 0.2]) + rng.normal(0, 0.25, 2)
        est.add_sample(p, true(p[None])[0] + rng.normal(0, 0.05))
    assert est.maybe_detect(10.0)
    m = int(np.flatnonzero(est.confirmed)[0])
    assert np.linalg.norm(est.means()[m] - [0.5, 0.2]) < 0.1


def test_refit_on_measurement_map_reaches_true_gmm():
    """Least-squares refit on the measurement map (gossiped readings) moves a coarse estimate
    (grid-fit quality: 6 cm off, sigma^2 on a grid value) to the true GMM, ||err|| < 1e-2."""
    truth = GaussianPlumeField([[-0.6, 0.3], [0.8, -0.2]], [0.06, 0.075], [1.0, 1.0], floor=0.02)
    rng = np.random.default_rng(1)
    est = make_est()
    for _ in range(3000):                                   # readings spread over the arena
        p = rng.uniform([-1.6, -1.0], [1.6, 1.0])
        est.data.add(p, truth(p[None])[0] + rng.normal(0, 0.05), 0.0)
    est.x[:] = [-0.55, 0.34, np.log(0.07), 0.75, -0.17, np.log(0.05)]   # coarse starting estimate
    est.confirmed[:] = True
    assert est.maybe_refit(1.0)
    th = np.r_[est.means()[0], est.variances()[0], est.means()[1], est.variances()[1]]
    true_th = np.r_[truth.means[0], truth.variances[0], truth.means[1], truth.variances[1]]
    assert np.linalg.norm(th - true_th) < 1e-2
    assert not est.maybe_refit(1.5)                         # at most once per refit_period
    assert np.all(np.linalg.eigvalsh(est.P) > 0)            # covariance stays positive definite


def test_metropolis_weights_rows_sum_to_one():
    nb = [{1, 2}, {0}, {0}]
    for w_self, ws in metropolis_weights(nb):
        assert abs(w_self + sum(ws) - 1.0) < 1e-12 and w_self >= 0


def test_data_map_merge_never_double_counts():
    a, b = DataMap(0.05), DataMap(0.05)
    for _ in range(3):
        a.add(np.array([0.01, 0.01]), 0.5, 0.0)
    b.add(np.array([0.02, 0.02]), 0.1, 0.0)
    b.merge(a); b.merge(a); a.merge(b)
    _, z, n = a.arrays()
    assert n.tolist() == [3] and abs(z[0] - 0.5) < 1e-12


def test_validation_drops_phantom_and_vetoes_it():
    est = make_est()
    set_fume(est, 0, (0.5, 0.5), 0.05)
    for dx in np.linspace(-0.1, 0.1, 5):            # the team measured background at the centre
        est.data.add(np.array([0.5 + dx, 0.5]), 0.02, 1.0)
    assert est.validate(2.0)
    assert not est.confirmed[0] and est.is_vetoed(np.array([0.5, 0.5]))


def test_gossip_allocator_enforces_cap_and_heals():
    N, cap = 5, 3
    al = [GossipAllocator(i, N, cap, expiry=30, hysteresis=1.3) for i in range(N)]
    means, ok = np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([True, False])
    roles = [-1] * N
    for t in range(5):                               # everyone hears everyone
        msgs = [a.message() for a in al]
        for i, a in enumerate(al):
            a.merge([msgs[j] for j in range(N) if j != i])
            bids = np.array([1.0 + 0.1 * i, 0.0])
            roles[i] = a.decide(float(t), means, ok, bids, roles[i])
    assert sum(r == 0 for r in roles) == cap          # strongest three keep the fume
    assert roles[0] == -1 and roles[1] == -1


def test_gossip_allocator_ignores_stale_weak_claims_when_rejoining():
    """Six robots listed on a fume (three strong, three stale weak claims of robots out of range):
    a robot ranked 4th leaves and must not rejoin by 'beating' a stale weak claim."""
    cap = 3
    a = GossipAllocator(robot_id=9, n_robots=10, cap=cap, expiry=30.0, hysteresis=1.3)
    centre = np.array([0.0, 0.3])
    for x, b in [(0, 4.6), (4, 4.8), (7, 4.5), (1, 1.9), (2, 1.6), (8, 2.0)]:
        a.ts[x], a.c[x], a.bid[x] = 9.0, centre, b
    means, ok = np.array([centre, [1.0, 0.1]]), np.array([True, False])
    assert a.decide(10.0, means, ok, np.array([3.06, 0.0]), role=0) == -1          # leaves, stays out
    assert a.decide(10.1, means, ok, np.array([3.06, 0.0]), role=-1) == -1
    assert a.decide(10.2, means, ok, np.array([6.0, 0.0]), role=-1) == 0           # 6.0 > 1.3 * 4.5


def test_short_mission_estimates_both_fumes():
    """Easy version, Voronoi-neighbour communication, 20 s: no roles are ever assigned, no
    consensus (robots' estimates differ), yet both fumes are detected and some robot has each
    fume within 10 cm from its own readings."""
    warnings.filterwarnings("ignore")
    cfg = EstimationMissionConfig()
    cfg.controller.comm_radius = None
    cfg.safety.sensing_radius = 0.5
    cfg.truth.n_events = 1
    cfg.duration = 20.0
    assert cfg.allocation_mode == "none" and cfg.estimator.consensus_iterations == 0
    assert cfg.estimator.explore_mode == "lloyd" and not cfg.tasks.enforce_cap
    sim = EstimationMissionSimulation(cfg)
    log = sim.run(verbose=False)
    assert not (log["roles_true"] >= 0).any()                       # nobody ever becomes a tracker
    s = summarize_estimation(log, sim.truth, cfg, sim.auction_log)
    for f in s["fumes"]:
        assert f["first_detection_s"] is not None
    err = np.linalg.norm(log["est_means"][-1] - sim.truth.means[None], axis=2)   # (N, K)
    assert np.all(np.nanmin(err, axis=0) < 0.10)
    assert s["min_interrobot_distance_m"] >= cfg.safety.safety_distance - 0.01


def test_range_limited_mission_estimates_both_fumes():
    """Easy version with the 0.4 m range (one 60 s release): the mission runs safely without
    roles or no-entry zones. Documents the known limitation: range-limited Lloyd cells are
    0.2 m discs, so isolated robots stop moving and coverage stays well below 100 %."""
    warnings.filterwarnings("ignore")
    cfg = EstimationMissionConfig()
    cfg.truth.n_events = 1
    sim = EstimationMissionSimulation(cfg)
    log = sim.run(verbose=False)
    assert not (log["roles_true"] >= 0).any()
    assert log["min_distance"].min() >= cfg.safety.safety_distance - 0.01
    assert log["confirmed"][-1].any()                               # some robot found a fume
    from plume_coverage.estimation_mission import coverage_history
    _, _, frac, _ = coverage_history(log, cfg)
    assert 0.3 < frac[-1] < 0.95                                     # partial coverage only


def test_heading_arrow_follows_direction_of_travel():
    from plume_coverage.visualization_estimation import headings_from_velocity, robot_glyphs
    V = np.zeros((4, 1, 2))
    V[1, 0] = [0.0, 0.1]          # moves north
    V[3, 0] = [-0.1, 0.0]         # later moves west; step 2 stopped -> keeps north
    H = headings_from_velocity(V)
    np.testing.assert_allclose(H[:, 0], [np.pi / 2, np.pi / 2, np.pi / 2, np.pi])   # step 0 backfilled
    bodies, _, _, (ax, ay) = robot_glyphs(np.array([[0.0, 0.0]]), np.array([0.0]), np.array([-1]), K=2)
    assert max(v for v in ax if v is not None) > 0.055            # arrow tip pokes past the rim
    assert len(bodies[-1][0]) > 0 and len(bodies[0][0]) == 0      # surveyor body drawn in its group


# ---------------------------------------------------------------------------
# Switching fumes (three releases of 60 s by default)
# ---------------------------------------------------------------------------

def test_release_schedule_defaults_to_three_new_pairs():
    cfg = EstimationMissionConfig()
    assert cfg.mission_time == 180.0 and cfg.truth.n_events == 3
    truths = make_truth_schedule(cfg)
    assert len(truths) == 3
    single = EstimationMissionConfig()
    single.truth.n_events = 1
    first = make_truth_schedule(single)[0]
    np.testing.assert_allclose(truths[0].means, first.means)          # release 1 = the old single truth
    np.testing.assert_allclose(truths[0].variances, first.variances)
    lo, hi = cfg.truth.variance_range
    for a, b in zip(truths[:-1], truths[1:]):
        d = np.linalg.norm(a.means[:, None] - b.means[None], axis=2)
        assert d.min() >= cfg.truth.min_shift_from_previous - 1e-9     # new fumes away from the old ones
        assert np.all((b.variances >= lo) & (b.variances <= hi))


def _fake_log(T=3, N=3):
    K = 2
    log = {"t": np.arange(T, dtype=float), "event": np.zeros(T, int),
           "est_means": np.full((T, N, K, 2), np.nan), "est_vars": np.full((T, N, K), np.nan),
           "confirmed": np.zeros((T, N, K), bool), "roles_true": np.full((T, N), -1)}
    return log


def test_gmm_error_uses_trackers_and_is_nan_until_detected():
    truth = GaussianPlumeField([[0.0, 0.0], [1.0, 0.0]], [0.05, 0.06])
    log = _fake_log()
    # step 1: only fume 1 known -> NaN error
    log["confirmed"][1, :, 0] = True
    log["est_means"][1, :, 0] = [0.0, 0.0]
    log["est_vars"][1, :, 0] = 0.05
    # step 2: both known; robot 0 tracks fume 1 exactly, robot 2 holds a stale copy of fume 1
    log["confirmed"][2] = True
    log["est_means"][2, :, 0] = [[0.0, 0.0], [0.0, 0.0], [0.3, 0.0]]
    log["est_vars"][2, :, 0] = 0.05
    log["est_means"][2, :, 1] = [1.0, 0.0]
    log["est_vars"][2, :, 1] = 0.06
    log["roles_true"][2] = [0, 1, -1]
    _, _, e_trk = gmm_error(log, truth, "trackers")
    _, _, e_all = gmm_error(log, truth, "all")
    assert np.isnan(e_trk[0]) and np.isnan(e_trk[1])
    assert e_trk[2] < 1e-12                       # trackers exact
    assert abs(e_all[2] - 0.1) < 1e-12            # mean of fume-1 x over all = 0.1
    mu, var = team_estimate(log, "trackers")
    np.testing.assert_allclose(mu[2], [[0.0, 0.0], [1.0, 0.0]])


def test_switching_mission_reestimates_after_each_release():
    """Two releases of 25 s (Voronoi-neighbour communication): at the switch every robot forgets
    the old fumes; the summary has one entry per release; with the least-squares refit the team
    estimate of release 1 drops below 1e-2. (Whether release 2's pair is found within 25 s depends
    on where the robots happen to stand at the switch: Lloyd-only robots can stall.)"""
    warnings.filterwarnings("ignore")
    cfg = EstimationMissionConfig()
    cfg.controller.comm_radius = None
    cfg.safety.sensing_radius = 0.5
    cfg.truth.n_events = 2
    cfg.truth.period = 25.0
    sim = EstimationMissionSimulation(cfg)
    assert len(sim.truths) == 2
    log = sim.run(verbose=False)
    assert abs(log["t"][-1] - 50.0) < cfg.dt
    k = int(round(25.0 / cfg.dt))
    assert log["event"][k - 1] == 0 and log["event"][k] == 1
    assert log["confirmed"][k - 1].any() and not log["confirmed"][k].any()     # knowledge reset
    s = summarize_switching(log, sim.truths, cfg, sim.auction_log)
    assert s["n_releases"] == 2 and s["gmm_estimate_source"] == "all"
    for r in s["releases"]:
        np.testing.assert_allclose(r["true_theta"][:2], sim.truths[r["release"] - 1].means[0], atol=1e-3)
    r1 = s["releases"][0]                         # with the least-squares refit, release 1 converges
    assert r1["both_fumes_detected_s"] is not None
    assert r1["time_to_gmm_error_below_threshold_s"] is not None and r1["gmm_norm_error_final"] < 1e-2
    assert s["min_interrobot_distance_m"] >= cfg.safety.safety_distance - 0.01


def test_html_side_panel_follows_frames(tmp_path):
    """Short two-release run: every frame has a side panel; the table fills release by release."""
    import json
    import re
    from plume_coverage.visualization_estimation import write_estimation_html
    warnings.filterwarnings("ignore")
    cfg = EstimationMissionConfig()
    cfg.controller.comm_radius = None
    cfg.safety.sensing_radius = 0.5
    cfg.truth.n_events = 2
    cfg.truth.period = 6.0
    sim = EstimationMissionSimulation(cfg)
    log = sim.run(verbose=False)
    path = write_estimation_html(log, sim.domain, sim.truths, cfg, str(tmp_path / "a.html"), frames_per_second=1)
    page = open(path, encoding="utf-8").read()
    panels = json.loads(re.search(r"var PANELS = (\{.*?\});</script>", page, re.S).group(1))
    steps = re.findall(r'"label":\s*"([0-9.]+)"', page)
    assert set(steps) == set(panels)                               # one panel per slider step
    first, last = panels[min(panels, key=float)], panels[max(panels, key=float)]
    assert "release 1 of 2" in first and "not released yet" in first
    assert "release 2 of 2" in last and "not released yet" not in last
    import inspect
    import plume_coverage.visualization_estimation as viz
    assert "trail" not in inspect.getsource(viz).lower()           # trails were removed
    assert '"fillcolor":"#e53935"' in page.replace(" ", "")        # coverage-view red cells are in the figure
    assert "var FRAMEINFO" in page and '"redraw":false' in page.replace(" ", "")   # redraw-free playback
    fig, _, info = viz.build_estimation_animation(log, sim.domain, sim.truths, cfg, frames_per_second=1)
    assert {d.type for d in fig.data} == {"scatter"}               # no heatmaps (they vanish while playing)
    assert all(d.type == "scatter" for fr in fig.frames for d in fr.data)
    assert len(fig.layout.images) == 2 and [im.visible for im in fig.layout.images] == [True, False]
    assert {v["r"] for v in info.values()} == {0, 1}
    assert page.count('"source":"data:image') == 2             # one fume-field image per release
    assert "arena sensed since release" in first


def test_coverage_view_resets_at_each_release():
    """Cumulative sensed cells: green (0 %) at the first step of every release, never decreasing
    within a release, and only cells within the coverage radius of a robot turn red."""
    cfg = EstimationMissionConfig()
    cfg.truth.n_events = 2
    T, N = 7, 2
    log = {"t": np.arange(T) * cfg.dt, "event": np.array([0, 0, 0, 0, 1, 1, 1]),
           "positions": np.zeros((T, N, 2))}
    log["positions"][:, 0] = [-1.0, 0.0]
    log["positions"][:, 1] = [1.0, 0.0]
    log["positions"][2:4, 1] = [1.0, 0.5]                       # robot 1 moves up during release 1
    xs, ys, frac, maps = coverage_history(log, cfg, keep_steps=range(T))
    assert len(xs) == 64 and len(ys) == 40                       # 0.05 m cells in 3.2 x 2.0 m
    assert frac[0] == 0 and frac[4] == 0                         # fully green at each release start
    assert np.all(np.diff(frac[0:4]) >= 0) and np.all(np.diff(frac[4:]) >= 0)
    assert frac[3] > frac[1] > 0
    X, Y = np.meshgrid(xs, ys)
    d = np.minimum(np.hypot(X + 1.0, Y), np.hypot(X - 1.0, Y))
    np.testing.assert_array_equal(maps[1], d <= 0.4)             # exactly the cells within 0.4 m
    np.testing.assert_array_equal(maps[5], d <= 0.4)             # the 0.5 m excursion was forgotten
    cfg.coverage_radius = 0.1
    _, _, f2, _ = coverage_history(log, cfg)
    assert f2[1] < frac[1]


def test_lloyd_frontier_motion_never_stalls():
    """Lloyd + frontier (sensing radius 0.2 m, communication 0.4 m), one 20 s release: every robot
    keeps moving (no Lloyd stall), both fumes are detected, and the robots stay apart."""
    warnings.filterwarnings("ignore")
    import os
    cfg = EstimationMissionConfig.from_json(os.path.join(os.path.dirname(__file__), "..", "configs",
                                                         "step2_lloyd_frontier.json"))
    assert cfg.estimator.motion == "lloyd_frontier" and cfg.estimator.visit_radius == 0.2
    cfg.truth.n_events = 1
    cfg.duration = 20.0
    sim = EstimationMissionSimulation(cfg)
    log = sim.run(verbose=False)
    speed = np.linalg.norm(log["velocities"], axis=2)
    path = speed.sum(axis=0) * cfg.dt
    assert speed.mean() > 0.05 and np.all(path > 0.5)            # nobody stalls
    assert log["confirmed"][-1].any(axis=0).all()                 # both fumes known to some robot
    assert log["min_distance"].min() >= cfg.safety.safety_distance - 0.015
