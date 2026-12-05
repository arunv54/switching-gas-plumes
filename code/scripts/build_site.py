"""Build the GitHub Pages site: re-run every case shown on the poster and write the web pages.

    python scripts/build_site.py [--site <folder>] [--jobs 2]

Writes, into the site folder (default: the parent of this repository's code/ folder):
  simulations/<case>.html   one interactive animation per case (plotly.js from the CDN, ~20 MB each)
  simulations/summary.json  the per-release numbers used on the landing page
  index.html                the landing page the poster's QR code points to

Every case uses the same three fume releases (pinned in the configs) and the same start positions.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, CODE)

SCENARIOS = [  # (config stem, file tag, label)
    ("step2_lloyd_frontier", "comm04_random", "Comm. 0.4 m · random start"),
    ("step2_lloyd_frontier_corner", "comm04_corner", "Comm. 0.4 m · corner start"),
    ("step2_lloyd_frontier_comm02", "comm02_random", "Comm. 0.2 m · random start"),
    ("step2_lloyd_frontier_comm02_corner", "comm02_corner", "Comm. 0.2 m · corner start"),
]
SIZES = [4, 6, 8, 10]


def cases():
    out = []
    for stem, tag, label in SCENARIOS:
        for n in SIZES:
            out.append({"file": f"{tag}_{n}robots", "config": f"{stem}_samegmm_n{n}.json",
                        "title": f"{label} · {n} robots", "scenario": tag, "n": n,
                        "group": "main" if n == 10 else "team"})
    out.append({"file": "ablation_lloyd_only_comm04_random_10robots", "config": "step2_lloyd_only_samegmm_n10.json",
                "title": "Lloyd only, no frontier pull · Comm. 0.4 m · random start · 10 robots",
                "scenario": "comm04_random", "n": 10, "group": "ablation"})
    return out


def run_case(args):
    case, sim_dir = args
    from plume_coverage.config import EstimationMissionConfig
    from plume_coverage.estimation_mission import EstimationMissionSimulation, summarize_switching
    from plume_coverage.visualization_estimation import write_estimation_html
    cfg = EstimationMissionConfig.from_dict(json.load(open(os.path.join(CODE, "configs", case["config"]))))
    sim = EstimationMissionSimulation(cfg)
    log = sim.run(verbose=False)
    s = summarize_switching(log, sim.truths, cfg, sim.auction_log)
    path = os.path.join(sim_dir, case["file"] + ".html")
    write_estimation_html(log, sim.domain, sim.truths, cfg, path, frames_per_second=3.0,
                          page_title=case["title"], include_plotlyjs="cdn")
    rel = [{"detected": r["both_fumes_detected_s"], "t": r["time_to_gmm_error_below_threshold_s"],
            "final": r["gmm_norm_error_final"], "sensed": r["arena_covered_fraction_end"]} for r in s["releases"]]
    print(f"  {case['file']:45s} {os.path.getsize(path) / 1e6:5.1f} MB", flush=True)
    return case["file"], {"title": case["title"], "releases": rel, "min_distance": s["min_interrobot_distance_m"]}


# ------------------------------------------------------------------ landing page
def ok(r):
    return r["final"] is not None and r["final"] < 0.01


def fmt_t(r):
    return f"{r['t']:.1f} s" if ok(r) and r["t"] is not None else "—"


def build_index(site, summary):
    C = {c["file"]: c for c in cases()}

    def card(stem):
        c, s = C[stem], summary[stem]
        times = " · ".join(f"R{i + 1} {fmt_t(r)}" for i, r in enumerate(s["releases"]))
        conv = sum(ok(r) for r in s["releases"])
        return (f'<a class="card" href="simulations/{stem}.html">'
                f'<span class="play">▶</span><span class="ct">{html.escape(c["title"].replace(" · 10 robots", ""))}</span>'
                f'<span class="cs">Error &lt; 0.01: {times}</span>'
                f'<span class="cs">{conv} of 3 releases converged</span></a>')

    main = "\n".join(card(f"{tag}_10robots") for _, tag, _ in SCENARIOS)
    rows = []
    for _, tag, label in SCENARIOS:
        cells = []
        for n in SIZES:
            stem = f"{tag}_{n}robots"
            conv = sum(ok(r) for r in summary[stem]["releases"])
            cells.append(f'<td><a href="simulations/{stem}.html">▶ {n}</a><small>{conv}/3 ✓</small></td>')
        rows.append(f'<tr><th>{html.escape(label.replace("Comm. ", ""))}</th>{"".join(cells)}</tr>')
    grid = "\n".join(rows)
    abl = summary["ablation_lloyd_only_comm04_random_10robots"]
    abl_sensed = " / ".join(f"{100 * r['sensed']:.0f} %" for r in abl["releases"])

    page = TEMPLATE.replace("{{MAIN}}", main).replace("{{GRID}}", grid).replace("{{ABL_SENSED}}", abl_sensed)
    with open(os.path.join(site, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(page)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Decentralized Coverage and Estimation of Switching Gas Plumes</title>
<meta name="description" content="MAE 6870 project: ten robots find, estimate and cover gas fumes that switch location every 60 s.">
<style>
  :root { --red:#B31B1B; --ink:#2b211d; --muted:#6b6b6b; --line:#e6e1de; --bg:#fbfaf9; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Calibri,Roboto,Arial,sans-serif;
         color:var(--ink); background:var(--bg); line-height:1.5; }
  header { background:var(--red); color:#fff; padding:28px 18px 24px; }
  header h1 { margin:0 0 6px; font-size:clamp(1.45rem,4.6vw,2.3rem); line-height:1.15; }
  header p { margin:2px 0; opacity:.95; }
  .tag { font-style:italic; font-weight:600; }
  main { max-width:880px; margin:0 auto; padding:8px 16px 40px; }
  h2 { color:var(--red); font-size:1.3rem; margin:30px 0 8px; }
  h3 { font-size:1.05rem; margin:20px 0 8px; }
  figure { margin:14px 0; }
  figure img { width:100%; height:auto; border:1px solid var(--line); border-radius:8px; background:#fff; }
  figcaption { color:var(--muted); font-size:.9rem; margin-top:4px; }
  ol.loop { padding-left:22px; margin:6px 0; } ol.loop li { margin:3px 0; }
  ul.res li { margin:6px 0; }
  .note { background:#fff; border:1px solid var(--line); border-left:0; border-radius:8px; padding:10px 14px;
          font-size:.93rem; color:var(--muted); }
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; }
  .card { display:flex; flex-direction:column; gap:3px; text-decoration:none; color:var(--ink); background:#fff;
          border:1px solid var(--line); border-radius:10px; padding:14px 14px 12px; position:relative; }
  .card:hover, .card:focus { border-color:var(--red); }
  .card .play { position:absolute; right:12px; top:10px; color:var(--red); font-size:1.2rem; }
  .card .ct { font-weight:700; padding-right:24px; }
  .card .cs { font-size:.88rem; color:var(--muted); }
  table { border-collapse:collapse; width:100%; background:#fff; border:1px solid var(--line); border-radius:10px;
          overflow:hidden; font-size:.95rem; }
  th, td { padding:9px 8px; border-bottom:1px solid var(--line); text-align:center; }
  thead th { background:var(--red); color:#fff; font-weight:600; }
  tbody th { text-align:left; font-weight:600; white-space:nowrap; }
  td a { color:var(--red); font-weight:700; text-decoration:none; display:block; white-space:nowrap; }
  td small { color:var(--muted); display:block; white-space:nowrap; }
  td, thead th { padding:9px 4px; }
  .links a { color:var(--red); font-weight:600; }
  footer { color:var(--muted); font-size:.85rem; text-align:center; padding:20px 16px 36px; }
</style>
</head>
<body>
<header>
  <h1>Decentralized Coverage and Estimation of Switching Gas Plumes</h1>
  <p class="tag">Find, Estimate, Cover: Short-Range Robot Teams Track Switching Gas Leaks</p>
  <p>Arunkumar V · Sibley School of Mechanical and Aerospace Engineering, Cornell University · MAE 6870, Fall 2026</p>
</header>
<main>

<h2>In one minute</h2>
<p>Ten robots must <b>find</b> two hidden gas fumes, <b>estimate</b> each fume's centre and spread, and keep the
whole 3.2 m × 2.0 m arena <b>sensed</b>. Every 60 s the old fumes vanish and two new ones appear somewhere else
(3 releases, 180 s). Each robot carries one noisy point gas sensor and talks only to teammates within its
communication radius (0.4 m or 0.2 m). There is no leader and no global map.</p>

<figure>
  <img src="assets/snapshots.jpg" alt="Four snapshots of the simulation: start, fumes detected, error below 0.01, new release re-estimated">
  <figcaption>Communication 0.4 m, random start, 10 robots. Grey = not yet sensed since the last release; blue rings =
  the team's estimate, dashed rings = the hidden truth.</figcaption>
</figure>

<h2>How each robot works</h2>
<ol class="loop">
  <li><b>Sense</b> the gas concentration at its own position.</li>
  <li><b>Share</b> its readings and visited-area map with neighbours in range.</li>
  <li><b>Detect</b> new fumes with a grid fit; checks reject false ones.</li>
  <li><b>Estimate</b> with an EKF plus a least-squares fit on all shared readings (once per second).</li>
  <li><b>Move</b> with Lloyd coverage plus a pull towards unexplored areas (frontier).</li>
  <li><b>Stay safe</b> with a barrier filter (0.17 m safety distance).</li>
</ol>
<p>At each new release the robots forget the old fumes and start a new search.</p>

<h2>Key results</h2>
<ul class="res">
  <li><b>Local rules are enough.</b> With 10 robots and 0.4 m links, both fumes are estimated to error &lt; 0.01
      within 27 s of every release, with no leader.</li>
  <li><b>The frontier pull is essential.</b> Lloyd coverage alone senses only about 35–54 % of the arena and misses
      fumes; with the pull, 90 % is sensed in 13–25 s.</li>
  <li><b>More robots help, but short links limit the gain.</b> With 0.4 m links the median time to error &lt; 0.01
      falls from 39 s (4 robots) to 11 s (10 robots). With 0.2 m links extra robots hold rough copies of the
      estimate, so 6 robots (21 s) beat 8 (37 s) and 10 (27 s).</li>
</ul>

<h2>Watch the simulations</h2>
<div class="note">Each animation opens in your browser (about 20 MB, best on Wi-Fi; turn your phone sideways).
Press <b>▶ Play</b> or drag the time slider. The view shows the robots, the hidden fumes, the team's estimate,
the area sensed so far and a live table of the error for each release.</div>

<h3>Main results · 10 robots</h3>
<div class="cards">
{{MAIN}}
</div>

<h3>Team size · same fumes and start positions</h3>
<table>
  <thead><tr><th>Scenario</th><th>4</th><th>6</th><th>8</th><th>10</th></tr></thead>
  <tbody>
{{GRID}}
  </tbody>
</table>
<p class="note">Tap a robot count to open that run. ✓ = releases (of 3) whose error ended below 0.01.</p>
<figure>
  <img src="assets/team_size.png" alt="Median time per release versus team size, and why short links slow larger teams">
  <figcaption>Why larger teams are not always faster with 0.2 m links: more robots hold more rough copies of the estimate.</figcaption>
</figure>

<h3>Ablation · Lloyd only, no frontier pull</h3>
<div class="cards">
  <a class="card" href="simulations/ablation_lloyd_only_comm04_random_10robots.html"><span class="play">▶</span>
    <span class="ct">Lloyd coverage only · Comm. 0.4 m · random start</span>
    <span class="cs">Arena sensed at the end of each release: {{ABL_SENSED}}</span></a>
</div>

<h2>Poster and code</h2>
<p class="links"><a href="poster/MAE6870_poster.pdf">Poster (PDF)</a> ·
  <a id="repo" href="https://github.com/">Code on GitHub</a></p>

</main>
<footer>MAE 6870 Engineering Collective Intelligence, Cornell University, Fall 2026.
Thanks to Prof. Anastasia Bizyaeva for guidance.</footer>
<script>
  // link to the repository that hosts this page (https://USER.github.io/REPO/ -> https://github.com/USER/REPO)
  (function () {
    var h = location.hostname, p = location.pathname.split('/').filter(Boolean);
    var m = h.match(/^([^.]+)\.github\.io$/);
    if (m) { document.getElementById('repo').href = 'https://github.com/' + m[1] + '/' + (p[0] || (m[1] + '.github.io')); }
  })();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default=os.path.abspath(os.path.join(CODE, "..")))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--index-only", action="store_true", help="rebuild index.html from simulations/summary.json")
    a = ap.parse_args()
    sim_dir = os.path.join(a.site, "simulations")
    os.makedirs(sim_dir, exist_ok=True)
    spath = os.path.join(sim_dir, "summary.json")
    if a.index_only:
        summary = json.load(open(spath))
    else:
        print(f"running {len(cases())} cases -> {sim_dir}")
        with Pool(a.jobs) as pool:
            summary = dict(pool.map(run_case, [(c, sim_dir) for c in cases()]))
        json.dump(summary, open(spath, "w"), indent=1)
    build_index(a.site, summary)
    print("wrote", os.path.join(a.site, "index.html"))


if __name__ == "__main__":
    main()
