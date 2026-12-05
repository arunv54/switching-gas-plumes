"""Step 2 — complete project with switching fumes: three releases of 60 s each (3 min in total).
Every minute the old pair of fumes vanishes and a new pair with four new unknowns
(mu1, sigma1^2, mu2, sigma2^2) appears; the robots are told that a release happened (not the
values), re-detect, re-estimate and re-cover. The HTML shows the actual and the estimated GMM
live next to the animation, and a per-release table (time until ||theta_hat - theta||_2 < 1e-2,
estimate at the end of the minute, actual values) that follows the slider.

Examples
--------
    python scripts/run_estimation.py
    python scripts/run_estimation.py --config configs/step2_default.json
    python scripts/run_estimation.py --truth-seed 5 --init corner
    python scripts/run_estimation.py --noise 0.15 --no-explore --no-open
    python scripts/run_estimation.py --releases 1 --period 60      # a single static pair
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from datetime import datetime

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plume_coverage.config import EstimationMissionConfig  # noqa: E402
from plume_coverage.estimation_mission import (EstimationMissionSimulation,  # noqa: E402
                                               summarize_switching)
from plume_coverage.visualization_estimation import (write_estimation_html,  # noqa: E402
                                                     save_estimation_figures)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--truth-seed", type=int, default=None, help="seed for the hidden fume locations/variances")
    ap.add_argument("--robot-seed", type=int, default=None, help="seed for the initial robot positions")
    ap.add_argument("--init", choices=["random", "corner", "line"], default=None)
    ap.add_argument("--noise", type=float, default=None, help="sensor noise std")
    ap.add_argument("--duration", type=float, default=None,
                    help="mission length (s); default = releases x period (3 x 60 s)")
    ap.add_argument("--releases", type=int, default=None, help="number of fume releases (default 3)")
    ap.add_argument("--period", type=float, default=None, help="seconds per release (default 60)")
    ap.add_argument("--estimate", choices=["trackers", "all"], default=None,
                    help="robot GMM estimate used for the error: each fume's trackers (default) or all robots")
    ap.add_argument("--comm-radius", type=float, default=None, help="limited communication range (m)")
    ap.add_argument("--no-explore", action="store_true", help="ablation: surveyors do not explore")
    ap.add_argument("--no-share", action="store_true", help="ablation: no measurement sharing for detection")
    ap.add_argument("--no-cap", action="store_true", help="ablation: no no-entry zones")
    ap.add_argument("--fps", type=float, default=3.0, help="animation frames per simulated second")
    ap.add_argument("--out", type=str, default="results")
    ap.add_argument("--no-open", action="store_true")
    return ap.parse_args()


def main():
    a = parse_args()
    cfg = EstimationMissionConfig.from_json(a.config) if a.config else EstimationMissionConfig()
    if a.truth_seed is not None: cfg.truth.seed = a.truth_seed
    if a.robot_seed is not None: cfg.robots.seed = a.robot_seed
    if a.init is not None: cfg.robots.init_mode = a.init
    if a.noise is not None: cfg.sensor.noise_std = a.noise
    if a.duration is not None: cfg.duration = a.duration
    if a.releases is not None: cfg.truth.n_events = a.releases
    if a.period is not None: cfg.truth.period = a.period
    if a.estimate is not None: cfg.gmm_estimate_source = a.estimate
    if a.comm_radius is not None: cfg.controller.comm_radius = a.comm_radius
    if a.no_explore: cfg.estimator.explore = False
    if a.no_share: cfg.estimator.share_measurements = False
    if a.no_cap: cfg.tasks.enforce_cap = False

    out_dir = os.path.join(a.out, f"{cfg.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    cfg.to_json(os.path.join(out_dir, "config.json"))

    sim = EstimationMissionSimulation(cfg)
    print(f"Hidden truth (the robots never see this): {len(sim.truths)} release(s) of {cfg.truth.period:g} s")
    for e, tr in enumerate(sim.truths):
        terms = ", ".join(f"mu{m + 1} = {tr.means[m].round(3).tolist()}, s{m + 1}^2 = {tr.variances[m]:.4f}"
                          for m in range(tr.n_plumes))
        print(f"  release {e + 1} (from t = {e * cfg.truth.period:g} s): {terms}")
    log = sim.run()
    summary = summarize_switching(log, sim.truths, cfg, sim.auction_log)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "auctions.json"), "w") as f:
        json.dump(sim.auction_log, f, indent=2)
    np.savez_compressed(os.path.join(out_dir, "log.npz"), **log,
                        true_means=np.stack([tr.means for tr in sim.truths]),
                        true_variances=np.stack([tr.variances for tr in sim.truths]))

    html = write_estimation_html(log, sim.domain, sim.truths, cfg, os.path.join(out_dir, "animation.html"),
                                 frames_per_second=a.fps, page_title=cfg.name)
    pngs = save_estimation_figures(log, sim.domain, sim.truths, cfg, out_dir)

    def fmt(v, unit=" s"):
        return "-" if v is None else f"{v:.1f}{unit}"

    thr = summary["gmm_error_threshold"]
    print(f"\nGMM estimate per release (theta_hat = {summary['gmm_estimate_source']} average; "
          f"times from the release)")
    for r in summary["releases"]:
        print(f"  release {r['release']} ({r['t_start_s']:.0f}-{r['t_end_s']:.0f} s): "
              f"||theta_hat - theta|| < {thr:g} after {fmt(r['time_to_gmm_error_below_threshold_s'])}, "
              f"final {r['gmm_norm_error_final']} (all-robot average {r['gmm_norm_error_final_all_robots_avg']}), "
              f"both fumes detected {fmt(r['both_fumes_detected_s'])}")
        print(f"     actual   theta = {r['true_theta']}")
        print(f"     estimate theta = {r['final_theta_estimate']}")
        for fm in r["fumes"]:
            print(f"     fume {fm['fume']}: known by all {fmt(fm['known_by_all_robots_s'])}, "
                  f"3 trackers at fume {fmt(fm['three_trackers_at_fume_s'])}, max robots within 2σ after "
                  f"localisation {fm['max_robots_within_2sigma_after_localized']}")
    print(f"  min inter-robot distance {summary['min_interrobot_distance_m']} m, {len(sim.auction_log)} auctions")
    print(f"\nOutputs in {out_dir}")
    for p in [html, *pngs]:
        print("  ", p)
    if not a.no_open:
        webbrowser.open("file://" + os.path.abspath(html))


if __name__ == "__main__":
    main()
