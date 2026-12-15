"""Independent finite-volume control reference for scalar dry-friction SVIs.

Adapted from ``svi_rl_project/svi_rl/dp.py`` in this workspace.  This method
does not use the proximal transition construction.  A reversible finite-volume
CTMC approximates the diffusion, and matrix exponentials integrate each held
action over the physical decision interval.  A finite physical cap gives a
normal reflecting boundary; otherwise the outer zero flux is truncation only.
"""
from dataclasses import asdict
import time

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags, eye
from scipy.sparse.linalg import expm_multiply

from .policy import GridPolicy


def _validate(task, config):
    if task.sigma <= 0:
        raise ValueError("The finite-volume diffusion reference requires positive noise")
    if task.initial_bound > config.bound:
        raise ValueError("The initial distribution must lie inside the grid domain")
    if task.cap is not None and not np.isclose(config.bound, task.cap, rtol=0, atol=1e-12):
        raise ValueError("The grid boundary must equal the physical reflecting cap")


def _bernoulli(z):
    """Stable evaluation of B(z)=z/(exp(z)-1), including its removable zero."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    small = np.abs(z) < 1e-5
    large = z > 50
    very_negative = z < -50
    middle = ~(small | large | very_negative)
    out[small] = 1-z[small]/2+z[small]**2/12-z[small]**4/720
    out[large] = z[large]*np.exp(-z[large])/(1-np.exp(-z[large]))
    out[very_negative] = -z[very_negative]/(1-np.exp(z[very_negative]))
    out[middle] = z[middle]/np.expm1(z[middle])
    return out


def finite_volume_generator(task, config, action):
    """Return cell centers, backward generator, and invariant cell masses.

    Rates satisfy detailed balance with exp(-U/D), where
    U(x)=gamma*x*x/2+kappa*abs(x)-action*x and D=sigma*sigma/2.
    All interior edges are active, including both neighbors of the kink.
    Only the two outer faces have zero flux.
    """
    _validate(task, config)
    if not np.isfinite(action) or abs(action) > task.action_limit+1e-12:
        raise ValueError("Action outside the actuator range")
    dx = 2*config.bound/config.cells
    x = -config.bound+dx*(np.arange(config.cells)+.5)
    potential = .5*task.gamma*x*x+task.kappa*np.abs(x)-action*x
    diffusion = .5*task.sigma**2
    difference = np.diff(potential)/diffusion
    right = diffusion/dx**2*_bernoulli(difference)
    left = diffusion/dx**2*_bernoulli(-difference)
    diagonal = -np.r_[right, 0.]-np.r_[0., left]
    generator = diags([left, diagonal, right], [-1, 0, 1], format="csr")
    log_mass = -potential/diffusion
    masses = np.exp(log_mass-log_mass.max())
    masses /= masses.sum()
    return x, generator, masses


def interval_operator(task, config, action):
    """CTMC transition and exact discounted integrated moments over delta.

    The integral columns are E integral exp(-beta*s) [1,X_s,X_s^2] ds.
    Floating-point matrix exponential error is checked and recorded.  No
    decision is introduced at a simulation substep.
    """
    x, generator, _ = finite_volume_generator(task, config, action)
    n = config.cells
    shifted = generator-task.discount_rate*eye(n, format="csr")
    columns = csr_matrix(np.column_stack((np.ones(n), x, x*x)))
    augmented = bmat([[shifted, columns], [csr_matrix((3, n)), csr_matrix((3, 3))]], format="csr")
    matrix = expm_multiply(task.delta*augmented, np.eye(n+3),
                           traceA=task.delta*shifted.diagonal().sum())
    discount = np.exp(-task.discount_rate*task.delta)
    transition = matrix[:n, :n]/discount
    integrals = matrix[:n, n:]
    minimum = float(transition.min())
    row_error = float(np.max(np.abs(transition.sum(axis=1)-1)))
    if minimum < -1e-10 or row_error > 1e-9:
        raise FloatingPointError("Matrix exponential failed Markov kernel checks")
    transition = np.maximum(transition, 0.)
    transition /= transition.sum(axis=1, keepdims=True)
    return transition, integrals, {
        "minimum_unadjusted_transition": minimum,
        "maximum_unadjusted_row_error": row_error,
    }


def initial_cell_masses(task, config):
    """Exact Uniform[-initial_bound, initial_bound] overlap with each cell."""
    _validate(task, config)
    if task.initial_bound == 0:
        masses = np.zeros(config.cells)
        masses[config.cells//2] = 1.
        return masses
    edges = np.linspace(-config.bound, config.bound, config.cells+1)
    lengths = np.maximum(0., np.minimum(edges[1:], task.initial_bound)
                         -np.maximum(edges[:-1], -task.initial_bound))
    return lengths/(2*task.initial_bound)


def solve_finite_volume(task, config):
    """Solve and audit the finite-state, finite-action Bellman recursion."""
    _validate(task, config)
    start = time.perf_counter()
    action_grid = np.linspace(-task.action_limit, task.action_limit, config.actions)
    grid, _, _ = finite_volume_generator(task, config, 0.)
    transitions = np.empty((config.actions, config.cells, config.cells))
    integrals = np.empty((config.actions, config.cells, 3))
    row_error, minimum_transition = 0., 1.
    # The physical potential and interval are symmetric, so Q(-a)=S Q(a) S.
    # Reuse this exact identity; the first integrated state moment changes sign.
    for index in range(config.actions//2, config.actions):
        action = action_grid[index]
        transition, integral, diagnostic = interval_operator(task, config, action)
        transitions[index] = transition
        integrals[index] = integral
        opposite = config.actions-1-index
        if opposite != index:
            transitions[opposite] = transition[::-1, ::-1]
            integrals[opposite] = integral[::-1]*np.array([1., -1., 1.])
        row_error = max(row_error, diagnostic["maximum_unadjusted_row_error"])
        minimum_transition = min(minimum_transition, diagnostic["minimum_unadjusted_transition"])
    semigroup_seconds = time.perf_counter()-start
    n = task.decisions
    values = np.empty((n+1, config.cells))
    selectors = np.empty((n, config.cells), dtype=np.int64)
    values[n] = task.terminal_weight*(grid-float(task.reference(task.horizon)))**2
    discount = np.exp(-task.discount_rate*task.delta)
    bellman_start = time.perf_counter()
    stage_costs = {}
    for reference in np.unique(task.reference(np.arange(n)*task.delta)):
        stage_costs[float(reference)] = (
            integrals[:, :, 2]-2*reference*integrals[:, :, 1]
            +(reference**2+task.effort_weight*action_grid[:, None]**2)*integrals[:, :, 0]
        )
    for j in range(n-1, -1, -1):
        costs = stage_costs[float(task.reference(j*task.delta))]
        q_values = costs+discount*(transitions@values[j+1])
        selectors[j] = np.argmin(q_values, axis=0)
        values[j] = q_values[selectors[j], np.arange(config.cells)]
    bellman_seconds = time.perf_counter()-bellman_start
    masses = initial_cell_masses(task, config)
    initial_value = float(masses@values[0])
    forward_cost = 0.
    max_edge_mass = float(masses[[0, -1]].sum())
    max_outer_mass = float(masses[np.abs(grid)>.8*config.bound].sum())
    for j in range(n):
        indices = selectors[j]
        costs = stage_costs[float(task.reference(j*task.delta))]
        forward_cost += discount**j*float(masses@costs[indices, np.arange(config.cells)])
        chosen = transitions[indices, np.arange(config.cells), :]
        masses = masses@chosen
        max_edge_mass = max(max_edge_mass, float(masses[[0, -1]].sum()))
        max_outer_mass = max(max_outer_mass, float(masses[np.abs(grid)>.8*config.bound].sum()))
    forward_cost += discount**n*float(masses@values[n])
    physical = task.cap is not None
    metadata = {
        "method": "exponentially fitted finite-volume CTMC and fixed-clock Bellman recursion",
        "source": "adapted from svi_rl_project/svi_rl/dp.py",
        "task": asdict(task), "config": asdict(config), "grid_config": asdict(config),
        "state_spacing": 2*config.bound/config.cells,
        "action_spacing": float(action_grid[1]-action_grid[0]),
        "boundary": "physical normal reflection" if physical else "artificial zero-flux truncation",
        "kink": "active interior transitions across zero; no internal reflection",
        "initial_law": "fixed uniform distribution; exact cell-overlap masses",
        "cost_integration": "matrix-exponential integrated moments, action held throughout delta",
        "semigroup_symmetry": "negative-action operators reused by exact spatial reflection",
        "selector": "nearest cell center, endpoint action outside grid without clipping the plant",
        "initial_value": initial_value, "forward_policy_value": forward_cost,
        "bellman_forward_absolute_difference": abs(initial_value-forward_cost),
        "max_decision_edge_cell_mass": max_edge_mass,
        "max_decision_outer_20pct_mass": max_outer_mass,
        "max_transition_row_error_before_roundoff_correction": row_error,
        "minimum_transition_before_roundoff_correction": minimum_transition,
        "semigroup_seconds": semigroup_seconds, "bellman_seconds": bellman_seconds,
        "total_seconds": time.perf_counter()-start,
        "limitations": [
            "Numerical finite-state/action optimum, not an exact continuous-SVI optimum.",
            "No rigorous state/action discretization or domain-truncation certificate.",
            "Decision-time cell occupancy is not continuous-time boundary local time.",
        ],
    }
    return GridPolicy(task, grid, action_grid, selectors, values, metadata)
