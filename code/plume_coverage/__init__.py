"""plume_coverage — decentralized multi-robot coverage of gas-plume importance fields.

Step 1: Lloyd / centroidal-Voronoi coverage with a *known* Gaussian-mixture density.
"""

from .config import (ArenaConfig, PlumeConfig, DensityConfig, RobotConfig,
                     ControllerConfig, SimConfig, ExperimentConfig)
from .density import GaussianPlumeField
from .domain import GridDomain
from .controller import LloydCoverageController
from .agent import Robot
from .simulator import CoverageSimulation, initial_positions

__all__ = [
    "ArenaConfig", "PlumeConfig", "DensityConfig", "RobotConfig", "ControllerConfig",
    "SimConfig", "ExperimentConfig", "GaussianPlumeField", "GridDomain",
    "LloydCoverageController", "Robot", "CoverageSimulation", "initial_positions",
]

__version__ = "0.1.0"
