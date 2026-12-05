"""Unit tests for Step 1 (known-density decentralized Lloyd coverage)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plume_coverage import (ArenaConfig, ExperimentConfig, GaussianPlumeField, GridDomain,
                            LloydCoverageController, CoverageSimulation)
from plume_coverage.voronoi import delaunay_neighbors, local_cell_mask, radius_neighbors
from plume_coverage.dynamics import saturate_speed, si_to_uni
from plume_coverage.metrics import coverage_cost


@pytest.fixture
def domain():
    return GridDomain(ArenaConfig(grid_resolution=0.02))


# --- density ---------------------------------------------------------------

def test_density_peak_and_floor():
    f = GaussianPlumeField([[0, 0], [1, 0]], [0.05, 0.05], [1.0, 0.5], floor=0.02)
    assert f(np.array([[0.0, 0.0]]))[0] == pytest.approx(1.02, abs=1e-3)
    far = f(np.array([[100.0, 100.0]]))[0]
    assert far == pytest.approx(0.02)


def test_density_weights_scale_peaks():
    f = GaussianPlumeField([[-1, 0], [1, 0]], [0.01, 0.01], [1.0, 3.0], floor=0.0)
    v = f(np.array([[-1.0, 0.0], [1.0, 0.0]]))
    assert v[1] / v[0] == pytest.approx(3.0, rel=1e-6)


def test_density_rejects_bad_params():
    with pytest.raises(ValueError):
        GaussianPlumeField([[0, 0]], [-0.1])
    with pytest.raises(ValueError):
        GaussianPlumeField([[0, 0], [1, 1]], [0.1])


# --- voronoi / decentralization ---------------------------------------------

def test_local_cells_partition_domain(domain):
    rng = np.random.default_rng(0)
    P = rng.uniform([-1.5, -0.9], [1.5, 0.9], size=(10, 2))
    nbrs = delaunay_neighbors(P)
    counts = np.zeros(domain.points.shape[0], dtype=int)
    for i in range(len(P)):
        counts += local_cell_mask(P[i], P[list(nbrs[i])], domain.points)
    # every grid point belongs to at least one cell; ties on edges are rare
    assert counts.min() >= 1
    assert (counts == 1).mean() > 0.99


def test_neighbor_only_cell_equals_full_cell(domain):
    """A cell computed from Delaunay neighbours only == cell computed from all robots."""
    rng = np.random.default_rng(1)
    P = rng.uniform([-1.5, -0.9], [1.5, 0.9], size=(10, 2))
    nbrs = delaunay_neighbors(P)
    for i in range(len(P)):
        local = local_cell_mask(P[i], P[list(nbrs[i])], domain.points)
        others = np.delete(P, i, axis=0)
        full = local_cell_mask(P[i], others, domain.points)
        assert np.array_equal(local, full)


def test_radius_neighbors_symmetric():
    P = np.array([[0, 0], [0.5, 0], [2.0, 0]])
    n = radius_neighbors(P, 0.6)
    assert n[0] == {1} and n[1] == {0} and n[2] == set()


# --- controller --------------------------------------------------------------

def test_single_robot_goes_to_density_centroid(domain):
    f = GaussianPlumeField([[0.5, -0.3]], [0.02], floor=0.0)
    ctrl = LloydCoverageController(domain, f, gain=1.0)
    out = ctrl.compute(np.array([-1.0, 0.5]), np.empty((0, 2)))
    np.testing.assert_allclose(out.centroid, [0.5, -0.3], atol=0.01)
    np.testing.assert_allclose(out.velocity, out.centroid - np.array([-1.0, 0.5]))


def test_uniform_density_symmetric_pair(domain):
    f = GaussianPlumeField([[0, 0]], [1.0], weights=[0.0], floor=1.0)  # uniform
    ctrl = LloydCoverageController(domain, f)
    left = ctrl.compute(np.array([-0.1, 0.0]), np.array([[0.1, 0.0]]))
    np.testing.assert_allclose(left.centroid, [-0.8, 0.0], atol=0.02)


def test_set_density_swaps_field(domain):
    f1 = GaussianPlumeField([[-1, 0]], [0.02], floor=0.0)
    f2 = GaussianPlumeField([[1, 0]], [0.02], floor=0.0)
    ctrl = LloydCoverageController(domain, f1)
    c1 = ctrl.compute(np.zeros(2), np.empty((0, 2))).centroid
    ctrl.set_density(f2)
    c2 = ctrl.compute(np.zeros(2), np.empty((0, 2))).centroid
    assert c1[0] < -0.9 and c2[0] > 0.9


# --- dynamics ----------------------------------------------------------------

def test_saturation_keeps_direction():
    u = saturate_speed(np.array([[3.0, 4.0], [0.01, 0.0]]), 0.2)
    np.testing.assert_allclose(np.linalg.norm(u[0]), 0.2)
    np.testing.assert_allclose(u[0] / np.linalg.norm(u[0]), [0.6, 0.8])
    np.testing.assert_allclose(u[1], [0.01, 0.0])


def test_si_to_uni_forward_motion():
    vw = si_to_uni(np.array([[0.1, 0.0]]), np.array([[0, 0, 0.0]]))
    np.testing.assert_allclose(vw, [[0.1, 0.0]])


# --- end-to-end --------------------------------------------------------------

def test_simulation_decreases_cost_and_converges():
    cfg = ExperimentConfig()
    cfg.sim.max_time = 60.0
    sim = CoverageSimulation(cfg)
    log = sim.run(verbose=False)
    H = log["cost"]
    assert H[-1] < H[0]
    # gradient descent: cost should be (numerically) non-increasing
    assert np.all(np.diff(H) <= 1e-4)
    assert log["max_centroid_error"][-1] < cfg.sim.convergence_tol
    # speed limit respected
    assert np.linalg.norm(log["velocities"], axis=2).max() <= cfg.robots.max_speed + 1e-9
    # robots stay in the arena
    P = log["positions"]
    assert P[..., 0].min() >= cfg.arena.x_min and P[..., 0].max() <= cfg.arena.x_max


def test_coverage_cost_zero_when_robot_everywhere():
    pts = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert coverage_cost(pts, pts, np.ones(2), 1.0) == pytest.approx(0.0)
