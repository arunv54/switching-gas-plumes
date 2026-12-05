"""Switching-fume mission: 3 releases (one per minute), at most 3 robots per fume.

Examples
--------
    python scripts/run_mission.py
    python scripts/run_mission.py --config configs/mission_default.json
    python scripts/run_mission.py --seed 4 --events 3 --period 60 --no-open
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

from plume_coverage.config import MissionConfig                       # noqa: E402
from plume_coverage.mission import MissionSimulation, summarize_mission  # noqa: E402
from plume_coverage.visualization_mission import (make_mission_animation,  # noqa: E402
                                                  save_mission_figures)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None, help="seed for the plume locations")
    ap.add_argument("--robot-seed", type=int, default=None, help="seed for the initial robot positions")
    ap.add_argument("--init", choices=["random", "corner", "line"], default=None)
    ap.add_argument("--events", type=int, default=None, help="number of releases")
    ap.add_argument("--period", type=float, default=None, help="seconds between releases")
    ap.add_argument("--cap", type=int, default=None, help="max robots per fume")
    ap.add_argument("--no-cap", action="store_true", help="disable the no-entry barrier (ablation)")
    ap.add_argument("--fps", type=float, default=2.0, help="animation frames per simulated second")
    ap.add_argument("--out", type=str, default="results")
    ap.add_argument("--no-open", action="store_true")
    return ap.parse_args()


def main():
    a = parse_args()
    cfg = MissionConfig.from_json(a.config) if a.config else MissionConfig()
    if a.seed is not None: cfg.schedule.seed = a.seed
    if a.robot_seed is not None: cfg.robots.seed = a.robot_seed
    if a.init is not None: cfg.robots.init_mode = a.init
    if a.events is not None: cfg.schedule.n_events = a.events
    if a.period is not None: cfg.schedule.period = a.period
    if a.cap is not None: cfg.tasks.robots_per_plume = a.cap
    if a.no_cap: cfg.tasks.enforce_cap = False

    out_dir = os.path.join(a.out, f"{cfg.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    cfg.to_json(os.path.join(out_dir, "config.json"))

    sim = MissionSimulation(cfg)
    for ev in sim.schedule.events:
        print(f"release {ev.index + 1} at t = {ev.t_start:5.1f} s: centres {ev.field.means.round(2).tolist()}")
    log = sim.run()
    summary = summarize_mission(log, sim.event_log, cfg)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "events.json"), "w") as f:
        json.dump(sim.event_log, f, indent=2)
    np.savez_compressed(os.path.join(out_dir, "log.npz"), **log)

    fig = make_mission_animation(log, sim.domain, sim.schedule, cfg, frames_per_second=a.fps)
    html = os.path.join(out_dir, "animation.html")
    fig.write_html(html, include_plotlyjs=True, auto_play=False)
    pngs = save_mission_figures(log, sim.domain, sim.schedule, cfg, out_dir)

    print(f"\nmin inter-robot distance: {summary['min_interrobot_distance_m']} m")
    print(f"{'release':>7} {'fume':>4} {'trackers':>12} {'1st arrival':>12} {'all arrived':>12} {'max at fume':>12}")
    for e in summary["events"]:
        for p in e["plumes"]:
            fa = p["first_robot_arrival_s"]; ta = p["all_trackers_arrived_s"]
            print(f"{e['event'] + 1:>7} {p['plume'] + 1:>4} {str(p['trackers']):>12} "
                  f"{(f'{fa:.1f} s' if fa is not None else '-'):>12} {(f'{ta:.1f} s' if ta is not None else '-'):>12} "
                  f"{str(p['max_robots_at_plume_after_arrival']):>12}")
    print(f"\nOutputs in {out_dir}")
    for p in [html, *pngs]:
        print("  ", p)
    if not a.no_open:
        webbrowser.open("file://" + os.path.abspath(html))


if __name__ == "__main__":
    main()
