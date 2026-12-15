"""Dry friction with optional physical normal reflection on an interval."""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class ControlTask:
    horizon: float = 8.0
    delta: float = .05
    gamma: float = .4
    kappa: float = 1.0
    sigma: float = .2
    action_limit: float = 2.5
    effort_weight: float = .05
    terminal_weight: float = .5
    discount_rate: float = 0.0
    initial_bound: float = 1.0
    cap: Optional[float] = None

    def __post_init__(self):
        numeric = [self.horizon, self.delta, self.gamma, self.kappa, self.sigma,
                   self.action_limit, self.effort_weight, self.terminal_weight,
                   self.discount_rate, self.initial_bound]
        if not np.all(np.isfinite(numeric)) or min(numeric) < 0:
            raise ValueError("Physical parameters must be finite and nonnegative")
        if min(self.horizon, self.delta, self.sigma, self.action_limit, self.initial_bound) <= 0:
            raise ValueError("Time, noise, action and initial scales must be positive")
        if not np.isclose(self.horizon/self.delta, round(self.horizon/self.delta), atol=1e-10, rtol=0):
            raise ValueError("Horizon must be an integer number of decisions")
        if any(t < self.horizon and not np.isclose(t/self.delta, round(t/self.delta), atol=1e-10, rtol=0)
               for t in (2., 4., 6.)):
            raise ValueError("Reference changes must align with decisions")
        if self.cap is not None and (not np.isfinite(self.cap) or self.cap <= 0 or self.initial_bound > self.cap):
            raise ValueError("Initial support must be inside the physical interval")

    @property
    def decisions(self):
        return int(round(self.horizon/self.delta))

    def reference(self, t):
        t = np.asarray(t)
        return np.select([t < 2-1e-12, t < 4-1e-12, t < 6-1e-12], [0., .7, 0.], default=-.7)


@dataclass(frozen=True)
class GridConfig:
    bound: float = 2.0
    cells: int = 401
    actions: int = 41

    def __post_init__(self):
        if not np.isfinite(self.bound) or self.bound <= 0:
            raise ValueError("Grid bound must be positive")
        for name, value in [("cells", self.cells), ("actions", self.actions)]:
            if not isinstance(value, (int, np.integer)) or value < 3 or value % 2 == 0:
                raise ValueError(name+" must be odd and at least three")


def prox(z, h, task):
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Positive finite proximal step required")
    z = np.asarray(z, dtype=float)
    x = np.sign(z)*np.maximum(np.abs(z)-h*task.kappa, 0)/(1+h*task.gamma)
    return x if task.cap is None else np.clip(x, -task.cap, task.cap)
