"""Step 1: decentralized Lloyd coverage with a known two-plume density.

Examples
--------
    python scripts/run_step1.py                       # defaults (Robotarium-sized arena)
    python scripts/run_step1.py --init corner --seed 3
    python scripts/run_step1.py --comm-radius 0.8     # limited-range communication
    python scripts/run_step1.py --config configs/step1_default.json --no-open
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plume_coverage import ExperimentConfig, CoverageSimulation  # noqa: E402
from plume_coverage.metrics import summarize                      # noqa: E402
from plume_coverage.visualization import make_animation, save_static_figures  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=str, default=None, help="JSON config file (overrides defaults)")
    ap.add_argument("--n-robots", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--init", choices=["random", "corner", "line"], default=None)
    ap.add_argument("--comm-radius", type=float, default=None,
                    help="limited communication radius (m); default: Voronoi neighbours")
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--max-time", type=float, default=None)
    ap.add_argument("--frames", type=int, default=150, help="animation frames")
    ap.add_argument("--out", type=str, default="results", help="output root directory")
    ap.add_argument("--no-open", action="store_true", help="don't open the animation in a browser")
    return ap.parse_args()


def main():
    a = parse_args()
    cfg = ExperimentConfig.from_json(a.config) if a.config else ExperimentConfig()
    if a.n_robots is not None: cfg.robots.n_robots = a.n_robots
    if a.seed is not None: cfg.robots.seed = a.seed
    if a.init is not None: cfg.robots.init_mode = a.init
    if a.comm_radius is not None: cfg.controller.comm_radius = a.comm_radius
    if a.gain is not None: cfg.controller.gain = a.gain
    if a.max_time is not None: cfg.sim.max_time = a.max_time

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(a.out, f"{cfg.name}_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    cfg.to_json(os.path.join(out_dir, "config.json"))

    sim = CoverageSimulation(cfg)
    print(sim.density)
    log = sim.run()

    summary = summarize(log, sim.density.means, sim.density.variances, cfg.sim.convergence_tol)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(os.path.join(out_dir, "log.npz"), **log)

    fig = make_animation(log, sim.domain, sim.phi_grid, sim.density, cfg.arena, n_frames=a.frames)
    html = os.path.join(out_dir, "animation.html")
    fig.write_html(html, include_plotlyjs=True, auto_play=False)
    pngs = save_static_figures(log, sim.domain, sim.phi_grid, sim.density, cfg.arena, out_dir)

    print("\nSummary")
    for k, v in summary.items():
        print(f"  {k:38s} {v}")
    print(f"\nOutputs in {out_dir}:")
    for p in [html, *pngs, os.path.join(out_dir, "summary.json"), os.path.join(out_dir, "log.npz")]:
        print("  ", p)
    if not a.no_open:
        webbrowser.open("file://" + os.path.abspath(html))


if __name__ == "__main__":
    main()
