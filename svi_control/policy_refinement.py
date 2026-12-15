"""Interpolate a coarse feedback table onto a declared finer action set.

This optional reconstruction is applied equally to proximal and finite-volume
policies. It changes the deployed policy, and is not a new Bellman optimum.
"""
import numpy as np
from pathlib import Path
from .policy import GridPolicy


def parabolic_action_table(action_values, action_grid):
    """Local quadratic action reconstruction; no global optimality is assumed."""
    actions = np.asarray(action_grid)
    q = np.asarray(action_values)
    index = np.argmin(q, axis=0)
    columns = np.arange(q.shape[1])
    left, right = np.maximum(index-1, 0), np.minimum(index+1, len(actions)-1)
    low, middle, high = q[left, columns], q[index, columns], q[right, columns]
    denominator = low-2*middle+high
    valid = (index > 0)&(index < len(actions)-1)&(denominator > 1e-14)
    offset = np.zeros(len(index))
    np.divide(.5*(actions[1]-actions[0])*(low-high), denominator,
              out=offset, where=valid)
    return actions[index]+np.clip(offset, -.5*(actions[1]-actions[0]), .5*(actions[1]-actions[0]))


def save_parabolic_table(policy, path):
    """Save the optional reconstructed actions separately from the base policy."""
    path = Path(path)
    np.save(path, policy.parabolic_action_table, allow_pickle=False)


class InterpolatedActionPolicy:
    def __init__(self, policy, actions=81, parabolic=False):
        if not isinstance(actions, (int, np.integer)) or actions < 3 or actions % 2 == 0:
            raise ValueError("An odd action count of at least three is required")
        self.base_policy = policy
        self.task = policy.task
        self.grid = policy.grid
        self.action_grid = np.linspace(-self.task.action_limit, self.task.action_limit, actions)
        self.midpoints = (self.action_grid[1:]+self.action_grid[:-1])/2
        self.table = (policy.parabolic_action_table if parabolic else
                      policy.action_grid[policy.action_indices])
        self.metadata = {**policy.metadata,
                         "reconstruction": "linear interpolation of selected actions, nearest allowed-action quantization",
                         "reconstruction_actions": actions}
        self.metadata["parabolic_action_reconstruction"] = parabolic

    def action(self, j, x):
        if not isinstance(j, (int, np.integer)) or not 0 <= j < self.task.decisions:
            raise ValueError("Invalid decision index")
        x = np.asarray(x)
        if not np.all(np.isfinite(x)):
            raise ValueError("Nonfinite state")
        interpolated = np.interp(x, self.grid, self.table[j])
        indices = np.searchsorted(self.midpoints, interpolated, side="right")
        return self.action_grid[indices]
