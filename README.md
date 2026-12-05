# Decentralized Coverage and Estimation of Switching Gas Plumes

**MAE 6870 Engineering Collective Intelligence, Cornell University, Fall 2026** · Arunkumar V

Ten robots must find two hidden gas fumes, estimate each fume's centre and spread, and keep the whole
3.2 m × 2.0 m arena sensed. Every 60 s the old fumes vanish and two new ones appear elsewhere (3 releases,
180 s). Each robot has one noisy point gas sensor and talks only to teammates within 0.4 m (or 0.2 m).
There is no leader and no global map.

**Live page (poster QR code):** `https://<your-github-username>.github.io/switching-gas-plumes/`

![Simulation snapshots](assets/snapshots.jpg)

## Key results

- **Local rules are enough.** With 10 robots and 0.4 m links, both fumes are estimated to error < 0.01 within
  27 s of every release, with no leader.
- **The frontier pull is essential.** Lloyd coverage alone senses only about 35–54 % of the arena and misses
  fumes; with the pull, 90 % is sensed in 13–25 s.
- **More robots help, but short links limit the gain.** With 0.4 m links the median time to error < 0.01 falls
  from 39 s (4 robots) to 11 s (10 robots). With 0.2 m links, 6 robots (21 s) beat 8 (37 s) and 10 (27 s),
  because extra robots hold rough copies of the estimate.

## Interactive simulations

Open them from the live page, or directly once GitHub Pages is on:
`https://<your-github-username>.github.io/switching-gas-plumes/simulations/<file>.html`

| Scenario | 4 robots | 6 robots | 8 robots | 10 robots |
|---|---|---|---|---|
| Comm. 0.4 m · random start | `comm04_random_4robots` | `comm04_random_6robots` | `comm04_random_8robots` | `comm04_random_10robots` |
| Comm. 0.4 m · corner start | `comm04_corner_4robots` | `comm04_corner_6robots` | `comm04_corner_8robots` | `comm04_corner_10robots` |
| Comm. 0.2 m · random start | `comm02_random_4robots` | `comm02_random_6robots` | `comm02_random_8robots` | `comm02_random_10robots` |
| Comm. 0.2 m · corner start | `comm02_corner_4robots` | `comm02_corner_6robots` | `comm02_corner_8robots` | `comm02_corner_10robots` |

Ablation (Lloyd coverage only, no frontier pull, 10 robots, 0.4 m, random start):
`ablation_lloyd_only_comm04_random_10robots`

All runs use the same three fume releases (pinned in the configs) and the same start positions; the 10-robot
runs are the ones shown in Figs. 3–4 and Table 1 of the poster.

## Publish with GitHub Pages and make the QR code

1. Create a **public** repository named `switching-gas-plumes` on GitHub.
2. Upload the **contents** of this folder so that `index.html` is at the top level of the repository. On the
   website (*Add file → Upload files*) GitHub accepts files up to 25 MB and 100 files per upload; every file
   here is smaller than that, so upload `code/` and `simulations/` in separate batches if needed.
   With git: `git init && git add . && git commit -m "Poster site" && git branch -M main &&
   git remote add origin https://github.com/<your-github-username>/switching-gas-plumes.git && git push -u origin main`
3. *Settings → Pages → Build and deployment*: Source **Deploy from a branch**, Branch **main**, folder **/ (root)** → Save.
4. After a minute or two the site is live at `https://<your-github-username>.github.io/switching-gas-plumes/`.
   Open it on your phone once to check, then turn that link into a QR code and paste it into the poster's QR box.

## Folder contents

| Path | What it is |
|---|---|
| `index.html` | Landing page (overview, results, links to every simulation) |
| `simulations/` | 17 interactive animations (plotly.js loads from its CDN) and `summary.json` |
| `assets/` | Images used by the landing page |
| `poster/` | Poster PDF |
| `code/` | The simulation code (`plume_coverage` package, configs, scripts, tests) |
| `.nojekyll` | Tells GitHub Pages to serve the files as they are |

## Reproduce

```
cd code
pip install -r requirements.txt
python scripts/build_site.py          # re-runs all 17 cases, rewrites simulations/ and index.html (~10 min)
python scripts/run_estimation.py --config configs/step2_lloyd_frontier.json   # one run with plots
```
