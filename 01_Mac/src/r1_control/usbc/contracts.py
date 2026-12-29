"""Shared observation and motion outcomes. Pixels in the current exposure."""

from dataclasses import dataclass
import numpy as np


class Replan(Exception):
    pass


class Unreachable(Replan):
    pass


@dataclass
class Face:
    corners: np.ndarray
    center: np.ndarray
    slot: bool
    quality: float
    rim: object = None
    edge: object = None
    inferred: bool = False
    recenter_only: bool = False
    confidence: float = 0.0
    radius: float = 0.0
    measured_marks: int = 0

    @property
    def axis(self):
        return (self.corners[2:] - self.corners[:2]).mean(0)
