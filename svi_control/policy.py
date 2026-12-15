"""Saved time-indexed selectors and a separately tuned classical controller."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from .model import ControlTask


class GridPolicy:
    def __init__(self, task, grid, action_grid, action_indices, values, metadata=None):
        self.task = task
        self.grid = np.asarray(grid, dtype=float)
        self.action_grid = np.asarray(action_grid, dtype=float)
        self.action_indices = np.asarray(action_indices, dtype=np.int64)
        self.values = np.asarray(values, dtype=float)
        self.metadata = metadata or {}
        if self.action_indices.shape != (task.decisions, len(self.grid)) or self.values.shape != (task.decisions+1, len(self.grid)):
            raise ValueError("Saved selector/value dimensions disagree with task")
        if np.any(np.diff(self.grid) <= 0) or not np.all(np.isfinite(self.values)):
            raise ValueError("Invalid grid or values")
        if np.any(self.action_indices < 0) or np.any(self.action_indices >= len(self.action_grid)):
            raise ValueError("Invalid action indices")
        self.midpoints = (self.grid[1:]+self.grid[:-1])/2

    def action(self, j, x):
        if not isinstance(j, (int, np.integer)) or not 0 <= j < self.task.decisions:
            raise ValueError("Invalid decision index")
        x = np.asarray(x)
        if not np.all(np.isfinite(x)):
            raise ValueError("Nonfinite state")
        index = np.searchsorted(self.midpoints, x, side="right")
        return self.action_grid[self.action_indices[j, index]]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, task=json.dumps(asdict(self.task)), grid=self.grid,
                            action_grid=self.action_grid, action_indices=self.action_indices,
                            values=self.values, metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(ControlTask(**json.loads(str(data["task"]))), data["grid"],
                       data["action_grid"], data["action_indices"], data["values"],
                       json.loads(str(data["metadata"])))


class ProportionalPolicy:
    def __init__(self, task, gain, compensation):
        self.task, self.gain, self.compensation = task, gain, compensation

    def action(self, j, x):
        r = float(self.task.reference(j*self.task.delta))
        return np.clip(self.gain*(r-x)+self.task.gamma*r+
                       self.compensation*self.task.kappa*np.sign(r),
                       -self.task.action_limit, self.task.action_limit)


class ZeroPolicy:
    def action(self, j, x):
        return np.zeros_like(x)
