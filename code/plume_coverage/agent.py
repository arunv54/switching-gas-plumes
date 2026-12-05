"""A single robot agent.

Each agent owns its state and runs its own controller instance on the
messages (neighbour positions) it receives. The simulator only delivers
messages and integrates the dynamics; it never computes a robot's control.
"""

from __future__ import annotations

from typing import Dict
import numpy as np

from .controller import LloydCoverageController, ControlOutput


class Robot:
    def __init__(self, robot_id: int, position: np.ndarray, controller: LloydCoverageController):
        self.id = robot_id
        self.position = np.asarray(position, dtype=float).copy()
        self.controller = controller
        self.inbox: Dict[int, np.ndarray] = {}
        self.last_output: ControlOutput | None = None

    # --- communication -----------------------------------------------------
    def broadcast(self) -> np.ndarray:
        """Message sent to neighbours: just this robot's position (Step 1)."""
        return self.position.copy()

    def receive(self, sender_id: int, message: np.ndarray) -> None:
        self.inbox[sender_id] = np.asarray(message, dtype=float)

    def clear_inbox(self) -> None:
        self.inbox.clear()

    # --- control -----------------------------------------------------------
    def compute_control(self) -> ControlOutput:
        nbrs = (np.array(list(self.inbox.values())) if self.inbox
                else np.empty((0, 2)))
        self.last_output = self.controller.compute(self.position, nbrs)
        return self.last_output
