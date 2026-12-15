"""Precomputed sparse held-action operators for proximal dynamic programming.

Binary composition replaces repeated microstep propagation at every Bellman
stage.  It preserves the original finite-grid control problem, apart from
explicitly bounded probability pruning and floating-point arithmetic.  The
compression estimate does not bound the SVI discretization error.
"""
from dataclasses import asdict, dataclass
import time

import numpy as np
from scipy.sparse import csr_matrix, eye, vstack

from .policy import GridPolicy
from .policy_refinement import parabolic_action_table
from .proximal_dp import proximal_kernel, uniform_nodal_masses


@dataclass
class AffineOperator:
    transition: object
    moments: np.ndarray
    discount: float
    kernel_error: float
    moment_error: np.ndarray
    steps: int


def compress_probability(matrix, tolerance):
    """Prune small probabilities, normalize rows, and measure the L1 change.

    For a stochastic input with discarded row mass d, the induced infinity
    norm change is 2*d.  The measured bound below also includes the observed
    pre-normalization row-sum deviation.  Matrix products contain no negative
    terms; negative probabilities therefore indicate an implementation error.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Pruning tolerance must be finite and nonnegative")
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    if not np.all(np.isfinite(matrix.data)) or np.any(matrix.data < 0):
        raise FloatingPointError("Probability products must remain nonnegative")
    original_sum = np.asarray(matrix.sum(axis=1)).ravel()
    remove = matrix.data < tolerance
    removed = np.bincount(np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr)),
                          weights=np.where(remove, matrix.data, 0.), minlength=matrix.shape[0])
    matrix.data[remove] = 0.
    matrix.eliminate_zeros()
    retained = np.asarray(matrix.sum(axis=1)).ravel()
    if np.any(retained <= 0):
        raise ValueError("Pruning removed every probability in a row")
    matrix.data /= np.repeat(retained, np.diff(matrix.indptr))
    matrix.sort_indices()
    change = float(np.max(removed+np.abs(1-retained)))
    return matrix, {
        "maximum_dropped_row_mass": float(np.max(removed)),
        "maximum_row_error_before_normalization": float(np.max(np.abs(original_sum-1))),
        "induced_infinity_norm_change_bound": change,
    }


def compose(left, right, tolerance, diagnostics):
    """Compose left interval followed by right interval, holding one action."""
    moments = left.moments+left.discount*(left.transition@right.moments)
    moment_error = left.moment_error+left.discount*(right.moment_error+
                    left.kernel_error*np.max(np.abs(right.moments), axis=0))
    transition, audit = compress_probability(left.transition@right.transition, tolerance)
    diagnostics.append(audit)
    return AffineOperator(transition, moments, left.discount*right.discount,
                          left.kernel_error+right.kernel_error+
                          audit["induced_infinity_norm_change_bound"],
                          moment_error, left.steps+right.steps)


def held_action_operator(task, grid, action, substeps, prune_tolerance=1e-14):
    """Return P_h^m and h*sum(q_h P_h)^k applied to [1,x,x²]."""
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("Substeps must be a positive integer")
    if not np.isfinite(prune_tolerance) or prune_tolerance < 0:
        raise ValueError("Pruning tolerance must be finite and nonnegative")
    h = task.delta/substeps
    kernel, base_audit = proximal_kernel(task, grid, action, h)
    base = AffineOperator(kernel, h*np.column_stack((np.ones(len(grid)), grid, grid**2)),
                          float(np.exp(-task.discount_rate*h)), 0., np.zeros(3), 1)
    result = None
    remaining = int(substeps)
    diagnostics = []
    while remaining:
        if remaining & 1:
            result = base if result is None else compose(result, base, prune_tolerance, diagnostics)
        remaining >>= 1
        if remaining:
            base = compose(base, base, prune_tolerance, diagnostics)
    audit = {
        "microstep_kernel": base_audit,
        "compositions": len(diagnostics),
        "maximum_dropped_row_mass_per_composition": max(
            (d["maximum_dropped_row_mass"] for d in diagnostics), default=0.),
        "maximum_row_error_before_normalization": max(
            (d["maximum_row_error_before_normalization"] for d in diagnostics), default=0.),
        "interval_kernel_l1_error_bound": result.kernel_error,
        "interval_moment_sup_error_bounds": result.moment_error.tolist(),
        "nonzeros": result.transition.nnz,
    }
    return result, audit


def solve_fast_proximal(task, config, substeps, prune_tolerance=1e-14):
    """Solve the same proximal MDP using precomputed interval operators."""
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("Substeps must be a positive integer")
    if not np.isfinite(prune_tolerance) or prune_tolerance < 0:
        raise ValueError("Pruning tolerance must be finite and nonnegative")
    if task.cap is not None and not np.isclose(config.bound, task.cap, rtol=0, atol=1e-12):
        raise ValueError("State grid must match the physical reflecting boundary")
    if task.initial_bound > config.bound:
        raise ValueError("Initial support lies outside numerical state domain")
    started = time.perf_counter()
    grid = np.linspace(-config.bound, config.bound, config.cells)
    grid[config.cells//2] = 0.
    actions = np.linspace(-task.action_limit, task.action_limit, config.actions)
    kernels = [None]*config.actions
    moments = np.empty((config.actions, config.cells, 3))
    kernel_errors = np.empty(config.actions)
    moment_errors = np.empty((config.actions, 3))
    audits = []
    for index in range(config.actions//2, config.actions):
        operator, audit = held_action_operator(task, grid, actions[index], substeps, prune_tolerance)
        kernels[index] = operator.transition
        moments[index] = operator.moments
        kernel_errors[index] = operator.kernel_error
        moment_errors[index] = operator.moment_error
        opposite = config.actions-1-index
        if opposite != index:
            kernels[opposite] = operator.transition[::-1, ::-1].tocsr()
            moments[opposite] = operator.moments[::-1]*np.array([1., -1., 1.])
            kernel_errors[opposite] = operator.kernel_error
            moment_errors[opposite] = operator.moment_error
        audits.append(audit)
    # One matrix-vector multiplication evaluates all actions against the same
    # continuation function.  No m-fold repetition occurs in the Bellman loop.
    batched = vstack(kernels, format="csr")
    del kernels
    operator_seconds = time.perf_counter()-started
    n = task.decisions
    values = np.empty((n+1, config.cells))
    selectors = np.empty((n, config.cells), dtype=np.int64)
    targets = np.empty((n, config.cells))
    values[-1] = task.terminal_weight*(grid-float(task.reference(task.horizon)))**2
    discount = float(np.exp(-task.discount_rate*task.delta))
    stage_costs = {}
    stage_errors = {}
    for reference in np.unique(task.reference(np.arange(n)*task.delta)):
        coefficients = np.column_stack((reference**2+task.effort_weight*actions**2,
                                       np.full(config.actions, -2*reference), np.ones(config.actions)))
        stage_costs[float(reference)] = np.einsum("anc,ac->an", moments, coefficients)
        stage_errors[float(reference)] = np.sum(moment_errors*np.abs(coefficients), axis=1)
    bellman_start = time.perf_counter()
    value_error = 0.
    for j in range(n-1, -1, -1):
        reference = float(task.reference(j*task.delta))
        continuation_norm = float(np.max(np.abs(values[j+1])))
        local_error = float(np.max(stage_errors[reference]+discount*kernel_errors*continuation_norm))
        value_error = local_error+discount*value_error
        action_values = stage_costs[reference]+discount*(batched@values[j+1]).reshape(config.actions, config.cells)
        targets[j] = parabolic_action_table(action_values, actions)
        selectors[j] = np.argmin(action_values, axis=0)
        values[j] = action_values[selectors[j], np.arange(config.cells)]
    bellman_seconds = time.perf_counter()-bellman_start
    weights = uniform_nodal_masses(grid, task.initial_bound)
    initial_value = float(weights@values[0])
    storage_bytes = batched.data.nbytes+batched.indices.nbytes+batched.indptr.nbytes
    metadata = {
        "method": "binary-composed sparse held-action proximal Bellman operator",
        "task": asdict(task), "config": asdict(config), "substeps": substeps,
        "h": task.delta/substeps, "spacing": float(grid[1]-grid[0]),
        "action_spacing": float(actions[1]-actions[0]), "initial_value": initial_value,
        "operator_seconds": operator_seconds, "setup_seconds": operator_seconds,
        "bellman_seconds": bellman_seconds, "total_seconds": time.perf_counter()-started,
        "prune_tolerance": prune_tolerance,
        "parabolic_action_reconstruction_available": True,
        "maximum_dropped_row_mass_per_composition": max(a["maximum_dropped_row_mass_per_composition"] for a in audits),
        "maximum_microstep_row_error_before_normalization": max(a["microstep_kernel"]["maximum_row_error"] for a in audits),
        "maximum_composition_row_error_before_normalization": max(a["maximum_row_error_before_normalization"] for a in audits),
        "maximum_interval_kernel_l1_error_bound": float(kernel_errors.max()),
        "maximum_interval_moment_sup_error_bounds": moment_errors.max(axis=0).tolist(),
        "compression_only_value_sup_error_bound": value_error,
        "compression_only_deployed_policy_loss_bound": 2*value_error,
        "compression_bound_scope": "Relative to the original finite-state proximal MDP, treating sparse algebra as exact; excludes floating-point, Gaussian-tail, and SVI state/time/domain errors.",
        "kernel_nonzeros": int(batched.nnz), "kernel_storage_bytes": int(storage_bytes),
        "semigroup_symmetry": "negative actions reuse exact spatial reflection; integrated first moment changes sign",
        "control_clock": "one action held throughout all substeps; minimization only every delta",
        "running_cost": "same discounted left-rectangle rule as original proximal MDP",
        "initial_law": "fixed uniform; exact integration of piecewise-linear initial value",
        "physical_boundary": task.cap,
        "boundary_treatment": "physical joint proximal reflection" if task.cap is not None else "artificial clamping in solver; unbounded deployment is not clipped",
        "limitations": ["Compression estimates are not continuous-SVI error certificates.",
                        "Interval precomputation increases kernel storage relative to microstep propagation.",
                        "State and action discretizations are unchanged from the original proximal solver."]}
    policy = GridPolicy(task, grid, actions, selectors, values, metadata)
    policy.parabolic_action_table = targets
    return policy
