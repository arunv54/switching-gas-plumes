"""Configuration dataclasses for the plume-coverage simulation.

Default values are chosen to match the Robotarium testbed so that the
standalone simulation can later be ported with minimal changes:

* arena:      x in [-1.6, 1.6] m, y in [-1.0, 1.0] m
* time step:  0.033 s (Robotarium control loop, ~30 Hz)
* speed cap:  0.2 m/s (Robotarium linear-velocity limit)
* robot size: ~0.11 m diameter (GRITSBot X)
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple
import json


@dataclass
class ArenaConfig:
    """Rectangular workspace Q = [x_min, x_max] x [y_min, y_max] (metres)."""

    x_min: float = -1.6
    x_max: float = 1.6
    y_min: float = -1.0
    y_max: float = 1.0
    grid_resolution: float = 0.02  # spacing of the integration grid (m)

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min


@dataclass
class PlumeConfig:
    """One isotropic Gaussian plume: w * exp(-||q - mu||^2 / (2 sigma^2))."""

    mean: Tuple[float, float]
    variance: float  # sigma^2 (m^2), a single number -> round plume
    weight: float = 1.0


@dataclass
class DensityConfig:
    """Importance field phi(q) = floor + sum_i w_i exp(-||q-mu_i||^2 / 2 sigma_i^2)."""

    plumes: List[PlumeConfig] = field(
        default_factory=lambda: [
            PlumeConfig(mean=(-0.8, 0.45), variance=0.06, weight=1.0),
            PlumeConfig(mean=(0.85, -0.4), variance=0.06, weight=1.0),
        ]
    )
    floor: float = 0.02  # small constant background density (epsilon)


@dataclass
class RobotConfig:
    n_robots: int = 10
    max_speed: float = 0.2      # m/s, Robotarium linear-velocity limit
    robot_radius: float = 0.055  # m, used for spawn spacing and safety metric
    init_mode: str = "random"    # "random" | "corner" | "line"
    init_margin: float = 0.15    # keep spawn points away from the walls (m)
    seed: Optional[int] = 7


@dataclass
class ControllerConfig:
    gain: float = 1.0  # k in u = -k (p - C), units 1/s
    # Communication model for the decentralized controller:
    #   None  -> each robot talks to its Voronoi (Delaunay) neighbours,
    #            so its locally computed cell equals the exact Voronoi cell.
    #   float -> each robot only hears robots within this radius (m) and uses
    #            the r-limited Voronoi cell V_j ∩ B(p_j, r/2) (Cortes et al. 2005).
    comm_radius: Optional[float] = None


@dataclass
class SimConfig:
    dt: float = 0.033            # s
    max_time: float = 60.0       # s
    convergence_tol: float = 0.01   # stop when max_j ||p_j - C_j|| < tol (m)
    stop_on_convergence: bool = True
    log_every: int = 1           # store state every N steps


@dataclass
class ExperimentConfig:
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    density: DensityConfig = field(default_factory=DensityConfig)
    robots: RobotConfig = field(default_factory=RobotConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    name: str = "step1_known_density"

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        dens = d.get("density", {})
        plumes = [PlumeConfig(mean=tuple(p["mean"]), variance=p["variance"],
                              weight=p.get("weight", 1.0))
                  for p in dens.get("plumes", [])] or DensityConfig().plumes
        return cls(
            arena=ArenaConfig(**d.get("arena", {})),
            density=DensityConfig(plumes=plumes, floor=dens.get("floor", 0.02)),
            robots=RobotConfig(**d.get("robots", {})),
            controller=ControllerConfig(**d.get("controller", {})),
            sim=SimConfig(**d.get("sim", {})),
            name=d.get("name", "experiment"),
        )

    @classmethod
    def from_json(cls, path: str) -> "ExperimentConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))


# ---------------------------------------------------------------------------
# Mission (switching plumes + role allocation)
# ---------------------------------------------------------------------------

@dataclass
class ScheduleConfig:
    """Plume releases: every ``period`` seconds the old plumes vanish and a new set appears."""

    n_events: int = 3
    period: float = 60.0              # s between releases
    plumes_per_event: int = 2
    variance: float = 0.06            # sigma^2 of every generated plume (m^2)
    weight: float = 1.0
    wall_margin: float = 0.35         # keep plume centres this far from the walls (m)
    min_plume_separation: float = 1.0  # between plumes of the same release (m)
    min_shift_from_previous: float = 0.7  # new plumes appear away from the old ones (m)
    seed: Optional[int] = 11
    # Optional explicit releases: list of lists of PlumeConfig-like dicts.
    # If given, overrides the random generation.
    events: Optional[list] = None


@dataclass
class TaskConfig:
    robots_per_plume: int = 3         # max (and target) number of trackers per plume
    tracker_floor: float = 0.0        # floor of a tracker's density (0 -> pure plume)
    survey_floor: float = 0.02        # floor of the surveyors' density
    survey_exclusion_scale: float = 1.5  # surveyors avoid plume discs of radius ~ scale*sigma
    near_plume_sigmas: float = 2.0    # "at the fume" = within this many sigma of a centre
    enforce_cap: bool = True          # no-entry barrier around plumes for non-assigned robots
    no_entry_margin: float = 0.05     # no-entry radius = near_plume_sigmas*sigma + margin (m)


@dataclass
class SafetyConfig:
    enabled: bool = True
    safety_distance: float = 0.17     # m, centre-to-centre (Robotarium default)
    sensing_radius: float = 0.5       # robots within this range are considered (m)
    barrier_gain: float = 10.0        # gamma in  h_dot >= -gamma h


@dataclass
class MissionConfig:
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    robots: RobotConfig = field(default_factory=RobotConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    tasks: TaskConfig = field(default_factory=TaskConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    dt: float = 0.033
    name: str = "mission_switching_plumes"

    @property
    def total_time(self) -> float:
        return self.schedule.n_events * self.schedule.period

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "MissionConfig":
        return cls(
            arena=ArenaConfig(**d.get("arena", {})),
            robots=RobotConfig(**d.get("robots", {})),
            controller=ControllerConfig(**d.get("controller", {})),
            schedule=ScheduleConfig(**d.get("schedule", {})),
            tasks=TaskConfig(**d.get("tasks", {})),
            safety=SafetyConfig(**d.get("safety", {})),
            dt=d.get("dt", 0.033),
            name=d.get("name", "mission"),
        )

    @classmethod
    def from_json(cls, path: str) -> "MissionConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))


# ---------------------------------------------------------------------------
# Step 2: full mission with on-board estimation + consensus
# ---------------------------------------------------------------------------

@dataclass
class TruthConfig:
    """True (hidden) fumes. Robots never read these values directly."""

    n_plumes: int = 2
    variance_range: Tuple[float, float] = (0.04, 0.09)  # sigma^2 drawn uniformly (m^2)
    weight: float = 1.0                # known to the robots
    floor: float = 0.02                # known background level
    wall_margin: float = 0.35
    min_plume_separation: float = 1.0
    seed: Optional[int] = 3
    plumes: Optional[list] = None      # explicit [{"mean": [x, y], "variance": v}, ...] (one release)
                                       # or a list of such lists (one per release)
    # switching fumes: every `period` seconds the old fumes vanish and a new pair appears
    n_events: int = 3                  # number of releases (1 = a single static pair)
    period: float = 60.0               # s per release
    min_shift_from_previous: float = 0.7  # new fumes appear this far (m) from the previous ones


@dataclass
class SensorConfig:
    noise_std: float = 0.05            # ~5 % of the plume peak (peak ~ 1.0)
    seed: Optional[int] = 21


@dataclass
class EstimatorConfig:
    # EKF on x = [mu1x, mu1y, log s1^2, mu2x, mu2y, log s2^2]
    prior_variance: float = 0.06               # initial guess for sigma^2 at detection
    init_pos_std: float = 0.15                 # std of a detected centre at initialisation (m)
    unconfirmed_pos_std: float = 1.0           # std of a not-yet-detected centre (m)
    init_logvar_std: float = 0.5
    q_pos: float = 1e-6                        # process noise (random walk) per step, m^2
    q_logvar: float = 1e-5
    consensus_iterations: int = 0              # consensus rounds per control step (easy version: 0 = off)
    # detection (grid fit on the shared measurement buffer)
    buffer_size: int = 400
    buffer_every: int = 3                      # store every n-th own reading in the buffer
    share_measurements: bool = True            # neighbours exchange recent readings for detection
    detect_threshold: float = 0.15             # reading above floor needed to trigger detection
    detect_grid: float = 0.05                  # candidate-centre grid (m)
    detect_variances: Tuple[float, ...] = (0.03, 0.05, 0.07, 0.10)
    redetect_period: float = 1.0               # s between detection attempts for missing fumes
    min_samples: int = 30                      # readings in the buffer before any detection
    merge_distance: float = 0.4                # two estimated centres closer than this = same fume
    # negative evidence: a modelled fume that predicts a strong reading where the robot reads
    # background is falsified, dropped and vetoed (veto shared with neighbours)
    falsify_predicted: float = 0.5             # predicted fume contribution above which we test
    falsify_measured: float = 0.15             # measured (z - floor) below which the test fails
    falsify_steps: int = 10                    # consecutive failures before dropping the fume
    veto_radius: float = 0.35                  # no fume may be (re)created this close to a veto (m)
    veto_time: float = 20.0                    # s a veto stays active
    # evidence clock: last time anyone physically measured support for a fume (shared by max)
    forget_after: float = 1e9                  # s without evidence before the estimate is inflated
    forget_q_pos: float = 2e-4                 # position variance added per step while unsupported (m^2)
    relax_gate_std: float = 0.2                # own centre std above which far neighbour info is accepted
    drop_after: float = 1e9                    # s without evidence (and not localised) -> drop (off)
    wall_drop_steps: int = 30                  # centre pinned at the arena wall this many steps -> phantom
    # gossiped measurement map (cell-averaged readings, merged on contact) -> detection + validation
    use_data_map: bool = True
    data_cell: float = 0.05                    # m
    refit: bool = True                         # least-squares refit of the GMM on the measurement map
    refit_period: float = 1.0                  # s between refits
    refit_var_bounds: Tuple[float, float] = (0.01, 0.3)   # sigma^2 bounds of the fit (m^2)
    refit_cov_floor: float = 1e-5              # added to the fitted covariance (keeps the EKF responsive)
    refit_max_nfev: int = 50                   # max function evaluations per refit
    validate_period: float = 1.0               # s between validations of the model against the map
    validate_radius_sigmas: float = 1.0        # cells within this many sigma of a fume centre are tested
    validate_min_cells: int = 3                # measured cells needed for a verdict
    validate_max_mean: float = 0.3             # mean (z - floor) below this near the centre -> phantom
    min_support: int = 10                      # high readings needed around a detected centre
    variance_bounds: Tuple[float, float] = (0.02, 0.15)  # plausible sigma^2 range (m^2)
    stale_time: float = 6.0                    # s; a fume not localised by then may be moved
    min_sse_gain: float = 0.5                  # SSE reduction needed to confirm a detection
    localized_std: float = 0.10                # centre std below this -> fume "localised" (m)
    density_update_every: int = 3              # recompute coverage density every n steps
    # exploration (surveyors)
    explore: bool = True                       # surveyors weight unvisited areas higher
    visit_cell: float = 0.2                    # visit-map cell size (m)
    visit_radius: float = 0.15                 # area marked as "seen" around a robot (m)
    stale_horizon: float = 15.0                # s after which an area counts as fully unexplored
    explore_mode: str = "lloyd"                # "lloyd" | "frontier" | "auto" (easy version: Lloyd only)
    surveyor_density: str = "gmm_stale"        # Lloyd density: "gmm_stale" = own GMM + staleness (easy)
                                               # | "exploration" = staleness away from known fumes
    stale_weight: float = 1.0                  # w_s of the staleness term in the gmm_stale density
    explore_eps: float = 0.05                  # eps_s: weight of recently sensed areas
    frontier_replan: float = 4.0               # s before a surveyor re-picks its exploration target
    frontier_reached: float = 0.15             # m; target counts as reached
    frontier_distance_weight: float = 0.25     # score penalty per metre of travel
    frontier_crowd_radius: float = 0.6         # m; avoid targets near neighbours' targets
    motion: str = "lloyd"                      # robots without a fume role: "lloyd" (Lloyd only) or
                                               # "lloyd_frontier": u = Lloyd + beta (1 - phi_hat(p)) frontier direction
    frontier_gain: float = 0.15                # beta (m/s): strength of the frontier pull in "lloyd_frontier"
    frontier_avoid_fumes: bool = False         # lower frontier scores near known fumes (full system: True)
    messenger_bonus: float = 0.0               # surveyors: bonus for visiting a tracker team (off) ...
    messenger_period: float = 15.0             # ... not met for this long (s) -> relays information


@dataclass
class EstimationMissionConfig:
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    robots: RobotConfig = field(default_factory=RobotConfig)
    # range-limited robots: communicate with / detect other robots only within 0.4 m
    controller: ControllerConfig = field(default_factory=lambda: ControllerConfig(comm_radius=0.4))
    truth: TruthConfig = field(default_factory=TruthConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    tasks: TaskConfig = field(default_factory=lambda: TaskConfig(enforce_cap=False))   # easy: no cap
    safety: SafetyConfig = field(default_factory=lambda: SafetyConfig(sensing_radius=0.4))
    duration: Optional[float] = None           # s; None -> truth.n_events * truth.period
    dt: float = 0.033
    auction_period: float = 1.0                # s between decentralized re-auctions
    auction_hysteresis: float = 1.3            # bid multiplier for keeping the current fume
    bid_std: float = 0.3                       # async: bid on fumes whose centre std is below this (m)
    allocation_mode: str = "none"              # "none" (easy: no roles) | "sync" | "async" | "auto"
    status_expiry: float = 30.0                # s; gossip allocation: ignore status reports older than this
    claim_expiry: float = 120.0                # s; async safety net: forget claims not refreshed this long
    tracker_goto_gain: float = 1.0             # go-to-fume gain while far from the assigned fume
    gmm_error_threshold: float = 1e-2          # "estimated" when ||theta_hat - theta||_2 drops below this
    gmm_estimate_source: str = "all"           # theta_hat = mean over every robot that knows the fume
    coverage_cell: float = 0.05                # cell size (m) of the coverage view (cells turn red once sensed)
    coverage_radius: Optional[float] = None    # footprint radius (m) of the coverage view; None = sensing range
    name: str = "step2_estimation_mission"

    @property
    def range_limited(self) -> bool:
        return self.controller.comm_radius is not None

    @property
    def mission_time(self) -> float:
        return float(self.duration) if self.duration is not None else self.truth.n_events * self.truth.period

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "EstimationMissionConfig":
        tr = dict(d.get("truth", {}))
        if "variance_range" in tr:
            tr["variance_range"] = tuple(tr["variance_range"])
        est = dict(d.get("estimator", {}))
        for key in ("detect_variances", "variance_bounds", "refit_var_bounds"):
            if key in est:
                est[key] = tuple(est[key])
        keys = ("duration", "dt", "auction_period", "auction_hysteresis", "name", "bid_std", "allocation_mode",
                "status_expiry", "claim_expiry", "tracker_goto_gain", "gmm_error_threshold",
                "gmm_estimate_source", "coverage_cell",
                "coverage_radius")
        return cls(
            arena=ArenaConfig(**d.get("arena", {})),
            robots=RobotConfig(**d.get("robots", {})),
            controller=ControllerConfig(**d.get("controller", {})),
            truth=TruthConfig(**tr),
            sensor=SensorConfig(**d.get("sensor", {})),
            estimator=EstimatorConfig(**est),
            tasks=TaskConfig(**{"enforce_cap": False, **d.get("tasks", {})}),
            safety=SafetyConfig(**d.get("safety", {})),
            **{k: d[k] for k in keys if k in d},
        )

    @classmethod
    def from_json(cls, path: str) -> "EstimationMissionConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))
