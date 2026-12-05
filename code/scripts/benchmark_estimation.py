"""Batch evaluation of the Step 2 mission over several hidden-fume layouts (for the analysis stage).

Examples
--------
    python scripts/benchmark_estimation.py --seeds 1 2 3 4 5 6 7 8
    python scripts/benchmark_estimation.py --seeds 1 2 3 --variant no_explore
    python scripts/benchmark_estimation.py --seeds 1 2 3 --variant noise15 --init corner

Writes one CSV row per (seed, fume) to results/benchmark_<variant>_<timestamp>.csv
and prints mean / worst values.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import warnings
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from plume_coverage.config import EstimationMissionConfig  # noqa: E402
from plume_coverage.estimation_mission import EstimationMissionSimulation, summarize_estimation  # noqa: E402

VARIANTS = {
    "default": {},                                   # range-limited robots (0.4 m)
    "voronoi_comm": {"controller.comm_radius": None, "safety.sensing_radius": 0.5},
    "no_explore": {"estimator.explore": False},
    "no_share": {"estimator.share_measurements": False},
    "no_cap": {"tasks.enforce_cap": False},
    "noise15": {"sensor.noise_std": 0.15},
    "comm08": {"controller.comm_radius": 0.8},
    "comm02": {"controller.comm_radius": 0.2, "safety.sensing_radius": 0.2},
}


def apply(cfg, overrides):
    for key, val in overrides.items():
        obj, attr = key.split(".")
        setattr(getattr(cfg, obj), attr, val)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--variant", choices=list(VARIANTS), default="default")
    ap.add_argument("--init", choices=["random", "corner", "line"], default="random")
    ap.add_argument("--out", type=str, default="results")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"benchmark_{a.variant}_{a.init}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    fields = ["seed", "fume", "true_variance", "final_position_error_max_m", "final_variance_rel_error_max",
              "first_detection_s", "known_by_all_robots_s", "all_robots_within_5cm_15pct_s",
              "three_trackers_at_fume_s", "max_robots_within_2sigma_after_localized", "min_interrobot_distance_m"]
    rows = []
    for seed in a.seeds:
        cfg = EstimationMissionConfig()
        cfg.truth.seed = seed
        cfg.truth.n_events = 1          # benchmark one static pair of fumes per layout (60 s)
        cfg.duration = 60.0
        cfg.robots.init_mode = a.init
        apply(cfg, VARIANTS[a.variant])
        sim = EstimationMissionSimulation(cfg)
        log = sim.run(verbose=False)
        s = summarize_estimation(log, sim.truth, cfg, sim.auction_log)
        for f in s["fumes"]:
            row = {k: f.get(k) for k in fields if k in f}
            row.update(seed=seed, fume=f["fume"], min_interrobot_distance_m=s["min_interrobot_distance_m"])
            rows.append(row)
            print({k: row[k] for k in fields}, flush=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def stat(key):
        vals = [r[key] for r in rows]
        ok = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        fails = len(vals) - len(ok)
        if not ok:
            return "n/a"
        worst = np.min(ok) if key.startswith("min_") else np.max(ok)
        return f"mean {np.mean(ok):.4g}, worst {worst:.4g}" + (f", missing {fails}" if fails else "")

    print(f"\n{a.variant} / {a.init}: {len(a.seeds)} layouts, {len(rows)} fumes")
    for k in fields[3:]:
        print(f"  {k:45s} {stat(k)}")
    print(f"CSV: {path}")


if __name__ == "__main__":
    main()
