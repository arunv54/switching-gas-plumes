# Decentralized GMM Estimation with Lloyd Coverage — the "easy" (simple-set) version — `Final_project_multi_agent_easy`

**MAE 6870 — Engineering Collective Intelligence (Fall 2026), Final Project**
Author: Arunkumar V

![Easy version — Lloyd-only robots, coverage view, live GMM estimate and per-release table](docs/images/simp_frame.png)

*Frame of `animation.html` for **Lloyd + frontier** (sensing radius 0.2 m, communication 0.4 m), t = 128 s, 8 s into release 3: robots keep moving towards their frontier targets (×), the coverage view (0.2 m sensing discs) fills in, and the table shows ‖θ̂ − θ‖₂ < 10⁻² after 7.5 s and 8.0 s in releases 1 and 2. Same visualization as `Final_project_multi_agent_simp`; the green circles in the arena are the 0.4 m communication range.*

---

## 1. What this version is

A **stripped-down copy** of `Final_project_multi_agent_simp` built to answer:

> *With only a simple set of algorithms — estimation, gossip, Lloyd coverage control and safety — how long does the team take to estimate the GMM and cover the area?*

The task is unchanged: 10 robots, a 3.2 m × 2.0 m arena, noisy point concentration sensors (noise σ = 0.05), a **0.4 m** sensing/communication range, **three fume releases of 60 s** (a new hidden GMM every minute; the robots are told *when* a release happens, not the new values). Hidden fumes, start positions and seeds are identical to the `simp` runs, so the numbers compare directly.

The GMM the robots estimate (known: w = 1, ε = 0.02):

φ(q) = ε + exp(−‖q − μ₁‖² / 2σ₁²) + exp(−‖q − μ₂‖² / 2σ₂²),  θ = [μ₁ₓ, μ₁ᵧ, σ₁², μ₂ₓ, μ₂ᵧ, σ₂²]

## 2. Algorithms used (and removed)

| # | Job | Algorithm |
|---|---|---|
| 1 | Model | **GMM**: 2 isotropic fumes + known floor; unknowns μ₁, σ₁², μ₂, σ₂² |
| 2 | Estimate | **EKF per robot** on [μ₁, log σ₁², μ₂, log σ₂²] with the robot's own readings (outlier gating, negative evidence) |
| 3 | Refine | **Least-squares refit** (once per second): every robot fits its confirmed fumes to **all readings in its measurement map — its own and the gossiped ones** (see 2.2) |
| 4 | Find / reject fumes | **Grid-fit detection** on the measurement map + **validation / vetoes** |
| 5 | Share data | **Gossip** with robots in range: measurement maps, visit maps, vetoes |
| 6 | Move: search *and* cover | **Lloyd coverage control** (Cortés et al. 2004), all 10 robots, range-limited Voronoi cells, density **φᵢ(q) = own estimated GMM + w_s (ε_s + staleness(q))** (see 2.1) |
| 7 | Safety | **Barrier filter** for robot–robot distance (≥ 0.17 m) + speed limit 0.2 m/s |
| 8 | Motion | **Single integrator** p ← p + dt·u |
| 9 | Switching fumes | **Release reset** at t = 60 s and 120 s (every robot forgets its fumes and maps) |

**Removed** (switched off): consensus on information, gossip allocator / CBAA (no roles: no trackers, no surveyors), go-to-goal, per-fume Lloyd, no-entry zones and the "≤ 3 robots per fume" cap, frontier exploration and the messenger role.

### 2.1 The Lloyd density

Every robot runs u = −k(p − C), C = centroid of its Voronoi cell weighted by

φᵢ(q) = Σₘ exp(−‖q − μ̂ᵢ,ₘ‖² / 2σ̂ᵢ,ₘ²) + w_s · (ε_s + staleness(q))

- first term: the robot's **own** estimated fumes (strength 1) → robots are pulled onto the fumes they know;
- second term (w_s = 1, ε_s = 0.05): **areas nobody has sensed recently** weigh more; staleness ∈ [0, 1] = time since last visit / 15 s, from the gossiped visit map. Before a fume is known only this term exists, so Lloyd itself does the search (persistent coverage);
- with the **0.4 m** range a robot only hears neighbours within 0.4 m and its cell is cut to a **0.2 m disc** (Cortés' r-limited cells, exact when the communication radius is 2r); with **Voronoi-neighbour communication** (idealized) each robot uses its full Voronoi cell.

### 2.2 The least-squares refit (the change that fixes the error)

Without consensus, a robot's EKF only learns from the readings it takes itself, so most robots keep the coarse grid-fit guess (5 cm centre grid, σ² ∈ {0.03, 0.05, 0.07, 0.10}). The refit uses data the robots **already share**:

- once per second, each robot solves a weighted nonlinear least-squares problem (trust-region, `scipy.optimize.least_squares`) for θ of its confirmed fumes, starting from its current estimate;
- data: every cell of its measurement map (cell-averaged readings, own + gossiped), weight √(readings in the cell) / noise σ;
- bounds: centres inside the arena, σ² ∈ [0.01, 0.3] m²;
- the fit is accepted only if it explains the data better than the current estimate; it then replaces the estimate and (JᵀJ)⁻¹ (+ 10⁻⁵) replaces its covariance, so the EKF keeps refining from there.

The estimate reported is **θ̂ = average over all robots that know each fume** (no trackers).

## 3. Results

### 3.1 Three releases × 60 s, with the refit (`python scripts/run_estimation.py --config configs/<file>.json`)

| Run | Both fumes detected after (R1 / R2 / R3) | Time to ‖θ̂ − θ‖₂ < 10⁻² | ‖θ̂ − θ‖₂ at the end of each minute | Arena sensed |
|---|---|---|---|---|
| **Voronoi-neighbour comm** (`step2_voronoi_comm.json`) | 12.7 / 5.8 / 0.5 s | **12.7 / 6.8 / 8.2 s** | **0.0037 / 0.0082 / 0.0005** | 100 % |
| **0.4 m range, random start** (`step2_default.json`) | 2.9 / 21.4 / 2.9 s | **19.9 s** / never / never | **0.0037** / undefined / 0.099 | 63–73 % |
| **0.4 m range, corner start** (`step2_corner_start.json`) | never | never | undefined (only fume 1 of release 1 is found) | 24–32 % |

Example (Voronoi run, release 3): truth μ₁ = (0.979, 0.111), σ₁² = 0.0776, μ₂ = (−0.072, 0.355), σ₂² = 0.0762; robots' estimate μ̂₁ = (0.979, 0.111), σ̂₁² = 0.0778, μ̂₂ = (−0.072, 0.355), σ̂₂² = 0.0759.

### 3.2 Effect of each change (one 60 s release, release 1's fumes)

| Scenario | Simple set, no refit | + least-squares refit | + refit + fine 0.1 m visit footprint |
|---|---|---|---|
| 0.4 m, random start | never < 10⁻²; 0.62 at 60 s | **< 10⁻² at 19.9 s; 0.0036 at 60 s** | < 10⁻² at 53.5 s; 0.0026 at 60 s; robots move 3× more (1 never moves instead of 5); 81 % sensed instead of 72 % |
| 0.4 m, corner start | second fume never found | second fume never found | second fume found late; 0.20 at 60 s |
| Voronoi comm | 0.12 at 60 s | **< 10⁻² at 12.7 s; 0.0036 at 60 s** | robots settle in an even spread; second fume never found |

For comparison, the **full system** (`simp`, frontier search + consensus + trackers) gets below 10⁻² after 39.1 / 7.1 / 50.1 s (random start) and 39.9 / 27.5 / 33.9 s (corner start), ending every release at 0.003–0.007, with the 0.4 m range.

### 3.3 What the results say

1. **The refit is what makes the estimate accurate.** Pooling the shared readings in one fit removes the coarse grid values and gives every robot an estimate as good as the data that reached it. With Voronoi communication the simple set now converges in **7–13 s** per release, faster than the full system.
2. **Moving more does not make the values more correct.** A finer visit footprint (0.1 m instead of the coarse 0.6 m block the robots mark now) gives the 0.2 m Lloyd disc a gradient, so the robots move about 3× more at 0.4 m range, but the estimate was not better: it only helps finding a fume no robot would otherwise reach (corner start), and with Voronoi communication it makes the robots settle in an even spread and miss a fume. The coverage view's radius is display only and never affects the robots.
3. **With the 0.4 m range, range-limited Lloyd stalls.** A robot's cell is a 0.2 m disc inside the area it has just marked as visited, so the density in its cell is flat and u = 0; staleness then grows evenly around it, so an isolated robot stays put (mean speed 0.005 m/s, 5 of 10 robots never move). The refit cannot invent data that was never collected:
   - release 2 (random start): the only robot that "knows" two fumes has only seen fume 2; detection put a second fume next to that bump and the refit split the one bump between two Gaussians;
   - release 3: robots see fume 1 from one side only, so its centre and σ² drift (0.099);
   - corner start: the team never reaches the far fume;
   - a robot standing still on a fume collects readings in too few distinct 5 cm cells (< 10) to pass the detection check, so even a fume under a robot may not be found.
4. **For the report:** with communication that is not range-limited, *estimation + gossip + refit + Lloyd* is enough (≈ 10 s per release, error 10⁻³–10⁻²). With a 0.4 m range, Lloyd-only motion is the bottleneck; the full system's frontier search (or a larger, approximate Lloyd cell) is needed to get the data.

### 3.4 Lloyd + frontier with a 0.2 m sensing radius (fixes the stall at 0.4 m)

Lloyd alone stalls at a 0.4 m range because each robot's cell is a 0.2 m disc that it has just sensed itself: no gradient, so u = 0. The fix keeps Lloyd and adds a **frontier pull from the start**:

u_i = k_L (C_i − p_i) + β · (1 − φ̂_i(p_i)) · (f_i − p_i) / ‖f_i − p_i‖

- **Lloyd term:** range-limited Lloyd with φ = own estimated GMM + staleness (as before) — spreads the robots and pulls them onto known fumes.
- **Frontier term (β = 0.15 m/s):** f_i = the robot's frontier target, the best stale spot on its (gossiped) visit map, nearby, and not where a neighbour is already heading; re-chosen every 4 s or when reached. No fume avoidance and no no-entry zones (no cap).
- **(1 − φ̂_i(p_i))** weakens the frontier pull where the robot's own estimated concentration is high, so a robot on a fume mostly stays and samples it while robots in empty areas go exploring.
- **Sensing radius 0.2 m:** the visit footprint (fine 0.05 m map, circular), the Lloyd cell and the coverage view use 0.2 m. With 0.4 m communication this is Cortés' exact r-limited setting (communication = 2r). The gas sensor still reads at the robot's position only.
- Unchanged: pooled least-squares refit, gossip, EKF, detection, safety, 3 × 60 s releases, θ̂ = all-robot average.

Configs: `step2_lloyd_frontier.json` (random start) and `step2_lloyd_frontier_corner.json` (corner); for comparison also with the **communication range itself at 0.2 m** (cell 0.1 m): `step2_lloyd_frontier_comm02.json`, `step2_lloyd_frontier_comm02_corner.json`.

| Run | Time to ‖θ̂ − θ‖₂ < 10⁻² (R1 / R2 / R3) | ‖θ̂ − θ‖₂ at the end of each minute | Both fumes detected | Arena sensed at end (90 % after) | Min distance |
|---|---|---|---|---|---|
| **Sensing 0.2 m, comm 0.4 m, random start** | **7.5 / 8.0 / 26.7 s** | **0.0007 / 0.0026 / 0.0023** | 2.3 / 6.3 / 3.1 s | 100 / 100 / 100 % (14.9 / 13.7 / 14.9 s) | 0.164 m |
| **Sensing 0.2 m, comm 0.4 m, corner start** | **13.3 / 9.1 / 16.6 s** | **0.0028 / 0.0014 / 0.0030** | 12.8 / 8.0 / 5.4 s | 100 / 100 / 99 % (25.1 / 13.3 / 17.2 s) | 0.170 m |
| Comm 0.2 m, random start | 19.0 / 14.5 / 29.8 s | 0.0035 / 0.0017 / 0.0083 | 2.9 / 11.1 / 17.3 s | 100 / 99 / 96 % (31.4 / 17.3 / 39.6 s) | 0.161 m |
| Comm 0.2 m, corner start | 24.0 s / never / 58.0 s | 0.0010 / 0.54 / 0.0092 | 24.0 / 5.0 / 6.0 s | 97 / 98 / 95 % (45.1 / 30.1 / 51.8 s) | 0.170 m |

For comparison (same truth and starts): **Lloyd only + refit, 0.4 m** — < 10⁻² only in release 1 (19.9 s), never from the corner, 24–73 % of the arena sensed, mean speed 0.003 m/s. **Full system** (`simp`) — 39.1 / 7.1 / 50.1 s (random) and 39.9 / 27.5 / 33.9 s (corner).

What the results say:

1. **Moving to the uncovered spots fixes it.** With the frontier pull no robot stalls (mean speed 0.10–0.12 m/s instead of 0.003), the whole arena is sensed within 13–25 s of each release, both fumes are found within 2–13 s, and the pooled refit gets **every release below 10⁻² within 7–27 s** (random start) and **9–17 s** (corner start), ending at 0.0007–0.003. That is faster than the full system in 5 of 6 releases, with fewer algorithms (no consensus, no allocation, no trackers).
2. **Communication 0.2 m is slower but still works in 5 of 6 releases** (14–58 s): gossip reaches fewer robots, so the pooled data spreads more slowly. Its one failure (corner, release 2) is a single robot holding a phantom second fume pinned at the wall (−1.16, −1.00); the two robots that know fume 2 have it within 0.002, but the all-robot average is pulled off (0.54). A robust team estimate (median instead of mean) would remove this.
3. The error can briefly rise above 10⁻² after the first crossing (new robots arriving with coarse detections enter the average); the table therefore also reports the error at the end of each minute.
4. **For the report:** estimation + gossip + pooled refit + **Lloyd with a frontier pull** is enough for the task with a 0.4 m communication range: Lloyd gives the spacing and the gathering on fumes, the frontier term gives the sweep, the refit gives the accuracy.

## 4. Configuration (differences from `simp`)

| Parameter | Value here | Meaning |
|---|---|---|
| `allocation_mode` | `none` | no roles; every robot runs the same Lloyd controller |
| `estimator.consensus_iterations` | 0 | consensus on information off |
| `estimator.explore_mode` | `lloyd` | Lloyd for every robot (no frontier exploration) |
| `estimator.surveyor_density` | `gmm_stale` | φ = own GMM + w_s (ε_s + staleness) |
| `estimator.stale_weight`, `estimator.explore_eps` | 1.0, 0.05 | w_s and ε_s |
| `estimator.refit` | true | least-squares refit on the measurement map |
| `estimator.refit_period`, `refit_var_bounds`, `refit_cov_floor`, `refit_max_nfev` | 1 s, [0.01, 0.3] m², 10⁻⁵, 50 | refit settings |
| `estimator.visit_cell`, `estimator.visit_radius` | 0.2 m, 0.15 m | visit footprint (coarse: marks a 3 × 3 block); `0.05`, `0.1` = fine circular footprint (Section 3.2) |
| `estimator.motion` | `lloyd` (`lloyd_frontier` in the `step2_lloyd_frontier*` configs) | Lloyd only, or Lloyd + frontier pull (Section 3.4) |
| `estimator.frontier_gain`, `estimator.frontier_avoid_fumes` | 0.15 m/s, false | β of the frontier pull; frontier targets do not avoid known fumes |
| `coverage_radius` | 0.2 m in the `step2_lloyd_frontier*` configs | sensing radius used for the coverage view |
| `estimator.messenger_bonus` | 0 | no messenger role |
| `tasks.enforce_cap` | false | no no-entry zones, no cap |
| `gmm_estimate_source` | `all` | θ̂ = average over all robots that know each fume |

Everything else (truth schedule, sensor, EKF, detection, gossip, safety, 3 × 60 s releases, coverage view) is as in `simp`. Setting the switches back (`allocation_mode: "auto"`, `consensus_iterations: 1`, `explore_mode: "auto"`, `surveyor_density: "exploration"`, `messenger_bonus: 0.8`, `enforce_cap: true`, `gmm_estimate_source: "trackers"`, `refit: false`) restores the full system; its code is still in the files but switched off.

## 5. Running

```bash
pip install -r requirements.txt
python scripts/run_estimation.py --config configs/step2_voronoi_comm.json     # idealized communication
python scripts/run_estimation.py --config configs/step2_default.json          # 0.4 m range, random start
python scripts/run_estimation.py --config configs/step2_corner_start.json     # 0.4 m range, corner start
python scripts/run_estimation.py --config configs/step2_lloyd_frontier.json          # Lloyd + frontier, sensing 0.2 m, comm 0.4 m
python scripts/run_estimation.py --config configs/step2_lloyd_frontier_corner.json   #   ... corner start
python scripts/run_estimation.py --config configs/step2_lloyd_frontier_comm02.json   # Lloyd + frontier, comm 0.2 m
python scripts/run_estimation.py --config configs/step2_lloyd_frontier_comm02_corner.json
python -m pytest -q                                                            # 42 tests
```

To try the fine visit footprint, set `"visit_cell": 0.05, "visit_radius": 0.1` in the config's `estimator` section. A run takes about 1.5–3 min plus about 20 s for the HTML (≈ 26–28 MB). Outputs go to `results/<name>_<timestamp>/`: `animation.html` (interactive animation with the coverage view, live GMM panel and per-release table), `gmm_error.png`, `estimation_convergence.png`, `trajectories.png`, `coverage_metrics.png`, `summary.json`, `log.npz`, `config.json`.

## 6. Repository

Same folder structure as `simp` (`plume_coverage/`, `scripts/`, `configs/`, `tests/`, `docs/`). Changes for the easy version:

- `plume_coverage/estimation.py`: `PlumeEstimator.maybe_refit` (least-squares refit on the measurement map).
- `plume_coverage/density.py`: `LloydSearchField` (own GMM + staleness); `VisitMap.visit` marks a circular footprint when the map is fine.
- `plume_coverage/estimation_mission.py`: `allocation_mode = "none"` skips allocation; every robot uses `LloydSearchField`; the refit runs after detection each step; `motion = "lloyd_frontier"` adds the frontier pull to Lloyd (Section 3.4); frontier targets ignore no-entry zones when the cap is off and only avoid known fumes if `frontier_avoid_fumes`.
- `plume_coverage/config.py`: the easy defaults above (Step 1 / 1b keep their own settings, including the cap).
- `plume_coverage/visualization_estimation.py`: no cap line, no tracker legend entries, plot titles for the all-robot estimate; "frontier target" and "communication range" legend labels in the Lloyd + frontier runs.
- `tests/test_estimation.py`: refit test (recovers the true GMM from a coarse start to < 10⁻²); the Step 2 mission tests check the easy behaviour (no roles, no consensus, detection, knowledge reset at a release, convergence of release 1 with the refit, safety, partial coverage at 0.4 m); Lloyd + frontier test (no robot stalls, both fumes found, safe distances); component tests unchanged.

Step 1 (Lloyd with a known density) and Step 1b (known switching fumes + CBAA) are unchanged; see the `simp` README for them.
