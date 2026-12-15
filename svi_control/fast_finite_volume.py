"""Sparse uniformization reference for the finite-volume control problem.

This solves the same finite-state CTMC as ``finite_volume.py``.  It accelerates
its held-action operator construction by positive uniformization on a short
interval and sparse doubling.  It does not use the proximal dynamics.
"""
from dataclasses import asdict
import time
import numpy as np
from scipy.sparse import eye, vstack
from scipy.special import gammainc

from .finite_volume import finite_volume_generator, initial_cell_masses
from .policy import GridPolicy
from .policy_refinement import parabolic_action_table


def _compress(matrix, threshold):
    """Drop tiny nonnegative entries and renormalize, recording rowwise mass."""
    matrix = matrix.tocsr()
    matrix.sum_duplicates()
    if np.min(matrix.data, initial=0.) < -1e-14:
        raise FloatingPointError("Uniformization must preserve nonnegative kernels")
    matrix.data = np.maximum(matrix.data, 0.)
    before = np.asarray(matrix.sum(axis=1)).ravel()
    dropped = matrix.copy()
    mask = matrix.data < threshold
    dropped.data[~mask] = 0.
    lost = np.asarray(dropped.sum(axis=1)).ravel()
    matrix.data[mask] = 0.
    matrix.eliminate_zeros()
    after = np.asarray(matrix.sum(axis=1)).ravel()
    if np.any(after <= 0):
        raise FloatingPointError("Compression removed an entire probability row")
    matrix.data /= np.repeat(after, np.diff(matrix.indptr))
    # When the incoming matrix is stochastic, this normalization changes each
    # row by exactly twice its removed mass in l1. Roundoff is separate.
    return matrix, float(np.max(lost)), float(np.max(np.abs(before-1.)))


def uniformized_interval_operator(task, config, action, threshold=1e-14,
                                 poisson_tolerance=1e-16, base_mean=.5):
    """Transition and discounted moments, with conservative truncation bounds.

    ``transition_l1_error_bound`` and ``moment_error_bound`` propagate only
    Poisson truncation and nonnegative sparsification errors; IEEE roundoff is
    monitored but not rigorously enclosed. Returned moments integrate [1,x,x²].
    """
    if not np.isfinite(threshold) or threshold < 0 or threshold > 1e-6:
        raise ValueError("Compression threshold must lie in [0,1e-6]")
    if not 0 < poisson_tolerance < 1e-6 or not 0 < base_mean <= 2:
        raise ValueError("Invalid uniformization parameters")
    grid, generator, _ = finite_volume_generator(task, config, action)
    n = len(grid)
    rate = float(np.max(-generator.diagonal()))
    beta = task.discount_rate
    alpha = rate+beta
    squarings = max(0, int(np.ceil(np.log2(max(alpha*task.delta/base_mean, 1.)))))
    duration = task.delta/(2**squarings)
    mean = rate*duration
    discounted_mean = alpha*duration
    # gammainc(k+1,z) is Pr[Poisson(z)>k]. It avoids subtracting a CDF from1.
    cutoff = 0
    while gammainc(cutoff+1, discounted_mean) > poisson_tolerance:
        cutoff += 1
    uniform = eye(n, format="csr")+generator/rate
    if np.min(uniform.data, initial=0.) < -1e-14:
        raise FloatingPointError("Invalid uniformization rate")
    uniform.data = np.maximum(uniform.data, 0.)
    powers = eye(n, format="csr")
    probability = np.exp(-mean)
    transition = probability*powers
    features = np.column_stack((np.ones(n), grid, grid*grid))
    feature_powers = features.copy()
    moments = gammainc(1, discounted_mean)/alpha*feature_powers
    ratio = rate/alpha
    discounted_power = 1.
    for k in range(1, cutoff+1):
        powers = powers@uniform
        probability *= mean/k
        transition = transition+probability*powers
        feature_powers = uniform@feature_powers
        discounted_power *= ratio
        moments += gammainc(k+1, discounted_mean)/alpha*discounted_power*feature_powers
    poisson_tail = float(gammainc(cutoff+1, mean))
    cost_tail = float(gammainc(cutoff+1, discounted_mean))
    # Normalize the truncated Poisson mixture before probability compression.
    mixture_mass = 1-poisson_tail
    transition = transition/mixture_mass
    transition, dropped, row_error = _compress(transition, threshold)
    transition_error = 2*poisson_tail+2*dropped
    feature_norms = np.max(np.abs(features), axis=0)
    moment_error = duration*cost_tail*feature_norms
    maximum_dropped = dropped
    max_row_error = row_error
    for _ in range(squarings):
        discount = np.exp(-beta*duration)
        # Compose the affine discounted reward map while the action stays fixed.
        moment_error = (1+discount)*moment_error+discount*transition_error*np.max(np.abs(moments), axis=0)
        moments = moments+discount*(transition@moments)
        transition, dropped, row_error = _compress(transition@transition, threshold)
        transition_error = 2*transition_error+2*dropped
        maximum_dropped = max(maximum_dropped, dropped)
        max_row_error = max(max_row_error, row_error)
        duration *= 2
    return transition, moments, {
        "uniformization_rate": rate, "short_interval": task.delta/(2**squarings),
        "squarings": squarings, "poisson_cutoff": cutoff,
        "poisson_tail": poisson_tail, "compression_threshold": threshold,
        "maximum_compressed_row_mass": maximum_dropped,
        "maximum_row_error_before_normalization": max_row_error,
        "transition_l1_error_bound_excluding_roundoff": float(transition_error),
        "moment_error_bound_excluding_roundoff": moment_error.tolist(),
        "nonzeros": int(transition.nnz),
    }


def build_operators(task, config, threshold=1e-14,
                    poisson_tolerance=1e-16, base_mean=.5):
    """Return grid, actions, CSR transitions, integrated moments and metadata.

    This reusable independent reference can evaluate arbitrary saved selectors
    on the same CTMC without recomputing Bellman optimization.
    """
    started = time.perf_counter()
    actions = np.linspace(-task.action_limit, task.action_limit, config.actions)
    grid, _, _ = finite_volume_generator(task, config, 0.)
    transitions = [None]*config.actions
    moments = np.empty((config.actions, config.cells, 3))
    diagnostics = []
    for index in range(config.actions//2, config.actions):
        transition, integral, diagnostic = uniformized_interval_operator(
            task, config, actions[index], threshold, poisson_tolerance, base_mean)
        transitions[index] = transition
        moments[index] = integral
        opposite = config.actions-1-index
        if opposite != index:
            transitions[opposite] = transition[::-1, ::-1].tocsr()
            moments[opposite] = integral[::-1]*[1., -1., 1.]
        diagnostics.append(diagnostic)
    return grid, actions, transitions, moments, {
        "build_seconds": time.perf_counter()-started,
        "action_diagnostics": diagnostics,
        "maximum_transition_l1_error_bound_excluding_roundoff": max(d["transition_l1_error_bound_excluding_roundoff"] for d in diagnostics),
        "maximum_moment_error_bound_excluding_roundoff": np.max([d["moment_error_bound_excluding_roundoff"] for d in diagnostics], axis=0).tolist(),
        "maximum_row_error_before_normalization": max(d["maximum_row_error_before_normalization"] for d in diagnostics),
        "maximum_compressed_row_mass": max(d["maximum_compressed_row_mass"] for d in diagnostics),
    }


def solve_fast_finite_volume(task, config, threshold=1e-14,
                             poisson_tolerance=1e-16, base_mean=.5):
    """Solve the independent CTMC using sparse precomputed held-action maps."""
    started = time.perf_counter()
    grid, actions, transitions, moments, operator_metadata = build_operators(
        task, config, threshold, poisson_tolerance, base_mean)
    batched = vstack(transitions, format="csr")
    del transitions
    setup_seconds = time.perf_counter()-started
    n = task.decisions
    values = np.empty((n+1, config.cells))
    selectors = np.empty((n, config.cells), dtype=np.int64)
    parabolic = np.empty((n, config.cells))
    values[-1] = task.terminal_weight*(grid-float(task.reference(task.horizon)))**2
    discount = np.exp(-task.discount_rate*task.delta)
    stage_costs = {}
    for reference in np.unique(task.reference(np.arange(n)*task.delta)):
        stage_costs[float(reference)] = (moments[:, :, 2]-2*reference*moments[:, :, 1]
            +(reference**2+task.effort_weight*actions[:, None]**2)*moments[:, :, 0])
    bellman_start = time.perf_counter()
    for j in range(n-1, -1, -1):
        candidates = stage_costs[float(task.reference(j*task.delta))]+discount*batched.dot(
            values[j+1]).reshape(config.actions, config.cells)
        selectors[j] = np.argmin(candidates, axis=0)
        parabolic[j] = parabolic_action_table(candidates, actions)
        values[j] = candidates[selectors[j], np.arange(config.cells)]
    bellman_seconds = time.perf_counter()-bellman_start
    initial_value = float(initial_cell_masses(task, config)@values[0])
    max_transition_error = operator_metadata["maximum_transition_l1_error_bound_excluding_roundoff"]
    moment_errors = np.asarray(operator_metadata["maximum_moment_error_bound_excluding_roundoff"])
    # Standard finite-horizon Bellman perturbation for this bounded CTMC.
    propagated = 0.
    for j in range(n-1, -1, -1):
        reference = float(task.reference(j*task.delta))
        cost_error = moment_errors[2]+2*abs(reference)*moment_errors[1]+(
            reference**2+task.effort_weight*task.action_limit**2)*moment_errors[0]
        propagated = cost_error+discount*max_transition_error*np.max(np.abs(values[j+1]))+discount*propagated
    metadata = {
        "method": "finite-volume CTMC with sparse uniformization and held-action doubling",
        "task": asdict(task), "config": asdict(config),
        "initial_value": initial_value, "setup_seconds": setup_seconds,
        "semigroup_seconds": setup_seconds, "bellman_seconds": bellman_seconds,
        "total_seconds": time.perf_counter()-started,
        "state_spacing": 2*config.bound/config.cells,
        "action_spacing": float(actions[1]-actions[0]),
        "maximum_transition_l1_error_bound_excluding_roundoff": max_transition_error,
        "maximum_moment_error_bound_excluding_roundoff": moment_errors.tolist(),
        "value_error_bound_vs_exact_same_ctmc_excluding_roundoff": float(propagated),
        "maximum_row_error_before_normalization": operator_metadata["maximum_row_error_before_normalization"],
        "maximum_compressed_row_mass": operator_metadata["maximum_compressed_row_mass"],
        "compression_threshold": threshold, "poisson_tolerance": poisson_tolerance,
        "base_mean": base_mean, "batched_kernel_nonzeros": int(batched.nnz),
        "boundary": "physical normal reflection" if task.cap is not None else "artificial zero-flux truncation",
        "control_clock": "action held throughout delta; sparse squaring adds no control decisions",
        "limitations": ["This accelerates an existing finite-state CTMC approximation, not the exact SVI.",
                        "Error bounds enclose Poisson truncation and kernel compression, not IEEE roundoff.",
                        "No continuous-SVI state/action/domain discretization certificate is claimed."]}
    policy = GridPolicy(task, grid, actions, selectors, values, metadata)
    policy.parabolic_action_table = parabolic
    return policy
