"""Symmetric drift/heat splitting for held-action dry-friction control.

The autonomous deterministic SVI flow is piecewise affine.  Gaussian heat is
integrated exactly against linear interpolation of the final half-flow; normal
reflection uses the Gaussian image expansion instead of clipping a heat step.
This is a numerical candidate, not a claimed weak-order theorem for nonsmooth
reflected dynamics.  State interpolation, splitting, cost quadrature and action
discretization still contribute error.
"""
from dataclasses import asdict
import time

import numpy as np
from scipy.sparse import coo_matrix, vstack
from scipy.special import gammainc, ndtr

from .fast_proximal import AffineOperator, compose, compress_probability
from .policy import GridPolicy
from .policy_refinement import parabolic_action_table
from .proximal_dp import _normal_interval, uniform_nodal_masses


def _flow_branches(task, action, duration):
    """Affine (lower,upper,slope,offset) branches before optional clipping."""
    if not np.isfinite(duration) or duration < 0 or not np.isfinite(action):
        raise ValueError("Flow time and action must be finite")
    if abs(action) > task.action_limit+1e-12:
        raise ValueError("Flow action outside actuator range")
    decay = np.exp(-task.gamma*duration)
    if decay == 0:
        raise ValueError("Flow time-damping product exceeds supported floating-point range")
    gain = -np.expm1(-task.gamma*duration)/task.gamma if task.gamma else duration
    inverse_gain = gain/decay
    a = abs(action)
    threshold = task.kappa
    lower = -(a+threshold)*inverse_gain
    if a <= threshold:
        upper = (threshold-a)*inverse_gain
        branches = [(-np.inf, lower, decay, (a+threshold)*gain),
                    (lower, upper, 0., 0.),
                    (upper, np.inf, decay, (a-threshold)*gain)]
    else:
        branches = [(-np.inf, lower, decay, (a+threshold)*gain),
                    (lower, 0., decay*(a-threshold)/(a+threshold), (a-threshold)*gain),
                    (0., np.inf, decay, (a-threshold)*gain)]
    if action < 0:
        branches = [(-upper, -lower, slope, -offset)
                    for lower, upper, slope, offset in reversed(branches)]
    return branches


def deterministic_flow(x, duration, task, action):
    """Exact autonomous scalar SVI flow, including crossing/sticking/caps."""
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("Flow state must be finite")
    result = np.empty_like(x)
    for lower, upper, slope, offset in _flow_branches(task, action, duration):
        mask = (x >= lower) & (x <= upper)
        result[mask] = slope*x[mask]+offset
    return result if task.cap is None else np.clip(result, -task.cap, task.cap)


def _discount_integral(rate, duration, power=0):
    """Integral exp(-rate*s)*s**power ds, stably for small time/rate."""
    duration = np.asarray(duration, dtype=float)
    if rate == 0:
        return duration**(power+1)/(power+1)
    factorial = (1., 1., 2.)[power]
    return factorial*gammainc(power+1, rate*duration)/rate**(power+1)


def deterministic_integrated_moments(x, duration, task, action):
    """Exact discounted [1,X,X²] moments along autonomous drift trajectories.

    Zero crossings and physical-boundary arrivals split the integration into
    exponential (or linear when gamma=0) and constant segments.  This does not
    approximate the diffusion contribution; it is used inside operator
    splitting with a separate heat expectation.
    """
    _flow_branches(task, action, duration)  # shared input validation
    initial = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(initial)):
        raise ValueError("Integrated flow state must be finite")
    shape = initial.shape
    state = initial.reshape(-1).copy()
    if task.cap is not None and np.any(np.abs(state) > task.cap+1e-12):
        raise ValueError("Integrated physical flow must start inside its interval")
    elapsed = np.zeros_like(state)
    remaining = np.full_like(state, duration)
    moments = np.zeros((len(state), 3))
    beta, gamma = task.discount_rate, task.gamma
    for _ in range(4):
        active = remaining > 0
        if not np.any(active):
            break
        direction = np.sign(state)
        direction = np.where(direction == 0, np.sign(action), direction)
        force = action-task.kappa*direction
        at_zero = state == 0
        force = np.where(at_zero & (abs(action) <= task.kappa), 0., force)
        velocity = force-gamma*state
        pinned = np.zeros_like(active)
        if task.cap is not None:
            pinned = ((state >= task.cap) & (velocity >= 0)) | ((state <= -task.cap) & (velocity <= 0))
        force = np.where(pinned, gamma*state, force)
        velocity = np.where(pinned, 0., velocity)
        zero_time = np.full_like(state, np.inf)
        crossing = active & (state*force < 0) & ~pinned
        if gamma:
            zero_time[crossing] = np.log1p(-gamma*state[crossing]/force[crossing])/gamma
        else:
            zero_time[crossing] = -state[crossing]/force[crossing]
        boundary_time = np.full_like(state, np.inf)
        boundary_target = np.zeros_like(state)
        if task.cap is not None:
            positive = active & (force > gamma*task.cap) & (state < task.cap)
            negative = active & (force < -gamma*task.cap) & (state > -task.cap)
            approaching = (positive | negative) & ~pinned
            boundary_target = np.where(positive, task.cap, -task.cap)
            distance = boundary_target-state
            if gamma:
                fraction = gamma*distance[approaching]/velocity[approaching]
                boundary_time[approaching] = -np.log1p(-fraction)/gamma
            else:
                boundary_time[approaching] = distance[approaching]/velocity[approaching]
        length = np.minimum(remaining, np.minimum(zero_time, boundary_time))
        length = np.where(active, np.maximum(length, 0.), 0.)
        g0 = _discount_integral(beta, length)
        if gamma:
            equilibrium = force/gamma
            deviation = state-equilibrium
            g1 = _discount_integral(beta+gamma, length)
            g2 = _discount_integral(beta+2*gamma, length)
            integrated_first = equilibrium*g0+deviation*g1
            integrated_second = equilibrium**2*g0+2*equilibrium*deviation*g1+deviation**2*g2
            next_state = equilibrium+deviation*np.exp(-gamma*length)
        else:
            time_first = _discount_integral(beta, length, 1)
            time_second = _discount_integral(beta, length, 2)
            integrated_first = state*g0+force*time_first
            integrated_second = state**2*g0+2*state*force*time_first+force**2*time_second
            next_state = state+force*length
        discount = np.exp(-beta*elapsed)
        moments += discount[:, None]*np.column_stack((g0, integrated_first, integrated_second))
        hit_zero = active & np.isfinite(zero_time) & (zero_time <= length+1e-14)
        hit_boundary = active & np.isfinite(boundary_time) & (boundary_time <= length+1e-14) & ~hit_zero
        state = np.where(hit_zero, 0., next_state)
        state = np.where(hit_boundary, boundary_target, state)
        elapsed += length
        remaining = np.maximum(duration-elapsed, 0.)
        remaining = np.where(remaining < 8*np.finfo(float).eps*max(1., duration), 0., remaining)
    if np.any(remaining > 1e-12):
        raise FloatingPointError("Deterministic flow did not exhaust its event segments")
    moments[:, 0] = _discount_integral(beta, duration)
    return moments.reshape(shape+(3,))


def _pullback_nodes(task, grid, action, duration):
    """All breakpoints of y -> I[f](deterministic_flow(y))."""
    branches = _flow_branches(task, action, duration)
    points = []
    for lower, upper, slope, offset in branches:
        if slope > 0:
            roots = (grid-offset)/slope
            points.extend(roots[(roots >= lower-1e-12) & (roots <= upper+1e-12)])
        if np.isfinite(lower): points.append(lower)
        if np.isfinite(upper): points.append(upper)
    if task.cap is None:
        # Outermost roots map to the grid endpoints; the interpolant is
        # constant outside them, so its Gaussian tails are exact atoms here.
        roots = []
        for lower, upper, slope, offset in branches:
            if slope > 0:
                candidates = (grid[[0, -1]]-offset)/slope
                roots.extend(candidates[(candidates >= lower-1e-12) & (candidates <= upper+1e-12)])
        left, right = min(roots), max(roots)
    else:
        left, right = -task.cap, task.cap
    points = np.asarray(points, dtype=float)
    points = points[(points > left) & (points < right)]
    # Near-duplicate branch/grid preimages cause ill-conditioned tiny cells.
    # Merge only at a few ulps of the state scale; account for this in the
    # declared floating-point limitation rather than a discretization rate.
    points = np.sort(np.r_[left, points, right])
    keep = np.r_[True, np.diff(points) > 32*np.finfo(float).eps*max(1., abs(left), abs(right))]
    nodes = points[keep]
    if nodes[-1] != right:
        nodes[-1] = right
    return nodes


def _gaussian_hat_entries(nodes, means, std, tail_sigma):
    """Sparse Gaussian expectation of hats on a nonuniform finite interval."""
    count = len(nodes)
    first = np.clip(np.searchsorted(nodes, means-tail_sigma*std, side="right")-1, 0, count-2)
    last = np.clip(np.searchsorted(nodes, means+tail_sigma*std, side="left"), 1, count-1)
    widths = last-first
    rows = np.repeat(np.arange(len(means)), widths)
    offsets = np.arange(int(widths.sum()))-np.repeat(np.cumsum(widths)-widths, widths)
    intervals = np.repeat(first, widths)+offsets
    lower, upper = nodes[intervals], nodes[intervals+1]
    lo, hi = (lower-means[rows])/std, (upper-means[rows])/std
    mass = _normal_interval(lo, hi)
    phi_difference = (np.exp(-.5*lo*lo)-np.exp(-.5*hi*hi))/np.sqrt(2*np.pi)
    left = ((upper-means[rows])*mass-std*phi_difference)/(upper-lower)
    right = ((means[rows]-lower)*mass+std*phi_difference)/(upper-lower)
    weights = np.r_[left, right]
    minimum = float(weights.min(initial=0))
    if minimum < -1e-10:
        raise FloatingPointError("Gaussian hat integration produced a negative weight")
    return np.r_[rows, rows], np.r_[intervals, intervals+1], np.maximum(weights, 0.), minimum


def splitting_kernel(task, grid, action, h, tail_sigma=9., cost_nodes=False, return_heat=False):
    """Exact heat expectation of the interpolated final drift half-step.

    No interpolation is performed at the first drift half-step or at the heat
    state: Gaussian integration uses the final-flow preimages of the state grid.
    For a physical interval, the heat law is reflected Brownian motion and has
    no endpoint atoms.  Final deterministic clipping and finite-grid nodal
    interpolation can still assign probability to endpoint nodes.
    """
    grid = np.asarray(grid, dtype=float)
    if (not np.isfinite(h) or h <= 0 or not np.isfinite(tail_sigma) or tail_sigma < 6
            or len(grid) < 3 or not np.all(np.diff(grid) > 0)
            or not np.all(np.isfinite(grid))):
        raise ValueError("Invalid grid or splitting step")
    if task.cap is not None and (not np.isclose(grid[0], -task.cap, rtol=0, atol=1e-12)
                               or not np.isclose(grid[-1], task.cap, rtol=0, atol=1e-12)):
        raise ValueError("Grid must match the physical reflected interval")
    half = h/2
    means = deterministic_flow(grid, half, task, action)
    nodes = _pullback_nodes(task, grid, action, half)
    if cost_nodes:
        # Refine cost interpolation independently of the possibly stretched
        # inverse-flow mesh.  Means also make the zero-noise drift reward
        # exact at the starting grid nodes, apart from artificial outer tails.
        extra = np.r_[grid, means]
        extra = extra[(extra > nodes[0]) & (extra < nodes[-1])]
        points = np.sort(np.r_[nodes, extra])
        keep = np.r_[True, np.diff(points) > 32*np.finfo(float).eps*max(1., abs(nodes[0]), abs(nodes[-1]))]
        nodes = points[keep]
    std = task.sigma*np.sqrt(h)
    rows, columns, weights = [], [], []
    minimum = 0.
    if task.cap is None:
        image_means = [means]
        images = 0
        omitted_images = 0.
    else:
        bound = task.cap
        images = max(1, int(np.ceil(tail_sigma*std/(4*bound))))
        image_means = []
        for k in range(-images, images+1):
            image_means.extend([means-4*k*bound, -means-2*bound-4*k*bound])
        # The included image preimages cover [-(4K+3)B,(4K+1)B].
        omitted_images = float(2*ndtr(-4*images*bound/std))
    for image_mean in image_means:
        row, column, weight, raw_minimum = _gaussian_hat_entries(nodes, image_mean, std, tail_sigma)
        rows.append(row); columns.append(column); weights.append(weight)
        minimum = min(minimum, raw_minimum)
    if task.cap is None:
        rows.extend([np.arange(len(grid)), np.arange(len(grid))])
        columns.extend([np.zeros(len(grid), dtype=int), np.full(len(grid), len(nodes)-1)])
        weights.extend([ndtr((nodes[0]-means)/std), ndtr((means-nodes[-1])/std)])
    heat = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
                      shape=(len(grid), len(nodes))).tocsr()
    flowed = np.clip(deterministic_flow(nodes, half, task, action), grid[0], grid[-1])
    left_index = np.clip(np.searchsorted(grid, flowed, side="right")-1, 0, len(grid)-2)
    fraction = np.clip((flowed-grid[left_index])/(grid[left_index+1]-grid[left_index]), 0., 1.)
    interpolation = coo_matrix((np.column_stack((1-fraction, fraction)).ravel(),
                                (np.repeat(np.arange(len(nodes)), 2),
                                 np.column_stack((left_index, left_index+1)).ravel())),
                               shape=(len(nodes), len(grid))).tocsr()
    kernel = heat@interpolation
    mass = np.asarray(kernel.sum(axis=1)).ravel()
    row_error = float(np.max(np.abs(mass-1)))
    if row_error > 1e-9:
        raise FloatingPointError("Splitting heat kernel failed its mass check")
    kernel, correction = compress_probability(kernel, 0.)
    audit = {
        "maximum_row_error_before_normalization": row_error,
        "minimum_hat_weight_before_roundoff_correction": minimum,
        "gaussian_tail_probability_bound_per_image": float(2*ndtr(-tail_sigma)),
        "omitted_reflection_image_probability_bound": omitted_images,
        "image_pairs_each_side": images,
        "pullback_nodes": len(nodes), "nonzeros": kernel.nnz,
        "row_normalization_change_bound": correction["induced_infinity_norm_change_bound"],
    }
    if return_heat:
        heat.data /= np.repeat(mass, np.diff(heat.indptr))
        return kernel, audit, heat, nodes
    return kernel, audit


def splitting_interval_operator(task, grid, action, substeps, prune_tolerance=1e-14, cost_rule="trapezoid"):
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("Substeps must be a positive integer")
    h = task.delta/substeps
    if cost_rule not in ("trapezoid", "drift_exact"):
        raise ValueError("Unknown splitting running-cost rule")
    discount = float(np.exp(-task.discount_rate*h))
    features = np.column_stack((np.ones(len(grid)), grid, grid**2))
    if cost_rule == "drift_exact":
        kernel, kernel_audit, heat, nodes = splitting_kernel(task, grid, action, h, cost_nodes=True, return_heat=True)
        first = deterministic_integrated_moments(grid, h/2, task, action)
        second = deterministic_integrated_moments(nodes, h/2, task, action)
        micro_moments = first+np.exp(-task.discount_rate*h/2)*(heat@second)
    else:
        kernel, kernel_audit = splitting_kernel(task, grid, action, h)
        micro_moments = h/2*(features+discount*(kernel@features))
    base = AffineOperator(kernel, micro_moments, discount,
                          0., np.zeros(3), 1)
    result, remaining, audits = None, int(substeps), []
    while remaining:
        if remaining & 1:
            result = base if result is None else compose(result, base, prune_tolerance, audits)
        remaining >>= 1
        if remaining:
            base = compose(base, base, prune_tolerance, audits)
    return result, {"microstep": kernel_audit, "composition_count": len(audits),
                    "maximum_dropped_row_mass_per_composition": max(
                        (a["maximum_dropped_row_mass"] for a in audits), default=0.)}


def solve_reflection_split(task, config, substeps, prune_tolerance=1e-14, cost_rule="trapezoid"):
    """Symmetric drift/heat candidate with a fixed physical action clock."""
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("Substeps must be a positive integer")
    if not np.isfinite(prune_tolerance) or prune_tolerance < 0:
        raise ValueError("Invalid pruning tolerance")
    if cost_rule not in ("trapezoid", "drift_exact"):
        raise ValueError("Unknown splitting running-cost rule")
    if task.cap is not None and not np.isclose(config.bound, task.cap, rtol=0, atol=1e-12):
        raise ValueError("Numerical interval must match physical boundary")
    if task.initial_bound > config.bound:
        raise ValueError("Initial support outside numerical domain")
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
        operator, audit = splitting_interval_operator(task, grid, actions[index], substeps, prune_tolerance, cost_rule)
        kernels[index], moments[index] = operator.transition, operator.moments
        kernel_errors[index], moment_errors[index] = operator.kernel_error, operator.moment_error
        opposite = config.actions-1-index
        if opposite != index:
            kernels[opposite] = operator.transition[::-1, ::-1].tocsr()
            moments[opposite] = operator.moments[::-1]*[1., -1., 1.]
            kernel_errors[opposite], moment_errors[opposite] = operator.kernel_error, operator.moment_error
        audits.append(audit)
    batched = vstack(kernels, format="csr")
    del kernels
    setup_seconds = time.perf_counter()-started
    n = task.decisions
    values = np.empty((n+1, config.cells))
    selectors = np.empty((n, config.cells), dtype=np.int64)
    targets = np.empty((n, config.cells))
    values[-1] = task.terminal_weight*(grid-float(task.reference(task.horizon)))**2
    discount = float(np.exp(-task.discount_rate*task.delta))
    costs, cost_errors = {}, {}
    for reference in np.unique(task.reference(np.arange(n)*task.delta)):
        coefficients = np.column_stack((reference**2+task.effort_weight*actions**2,
                                       np.full(config.actions, -2*reference), np.ones(config.actions)))
        costs[float(reference)] = np.einsum("anc,ac->an", moments, coefficients)
        cost_errors[float(reference)] = np.sum(moment_errors*np.abs(coefficients), axis=1)
    bellman_started = time.perf_counter()
    value_error = 0.
    for j in range(n-1, -1, -1):
        reference = float(task.reference(j*task.delta))
        local_error = np.max(cost_errors[reference]+discount*kernel_errors*np.max(np.abs(values[j+1])))
        value_error = float(local_error)+discount*value_error
        action_values = costs[reference]+discount*(batched@values[j+1]).reshape(config.actions, config.cells)
        targets[j] = parabolic_action_table(action_values, actions)
        selectors[j] = np.argmin(action_values, axis=0)
        values[j] = action_values[selectors[j], np.arange(config.cells)]
    bellman_seconds = time.perf_counter()-bellman_started
    initial_value = float(uniform_nodal_masses(grid, task.initial_bound)@values[0])
    metadata = {
        "method": "symmetric exact drift/reflected-heat splitting with pullback Gaussian integration",
        "task": asdict(task), "config": asdict(config), "substeps": substeps,
        "h": task.delta/substeps, "spacing": float(grid[1]-grid[0]),
        "action_spacing": float(actions[1]-actions[0]), "initial_value": initial_value,
        "setup_seconds": setup_seconds, "operator_seconds": setup_seconds,
        "bellman_seconds": bellman_seconds, "total_seconds": time.perf_counter()-started,
        "prune_tolerance": prune_tolerance,
        "parabolic_action_reconstruction_available": True,
        "maximum_microstep_row_error_before_normalization": max(a["microstep"]["maximum_row_error_before_normalization"] for a in audits),
        "maximum_dropped_row_mass_per_composition": max(a["maximum_dropped_row_mass_per_composition"] for a in audits),
        "maximum_interval_kernel_l1_error_bound": float(kernel_errors.max()),
        "compression_only_value_sup_error_bound": value_error,
        "compression_only_deployed_policy_loss_bound": 2*value_error,
        "compression_bound_scope": "Relative only to the uncompressed splitting-grid MDP; excludes splitting, quadrature, interpolation, Gaussian-tail and floating-point errors.",
        "kernel_nonzeros": int(batched.nnz),
        "kernel_storage_bytes": int(batched.data.nbytes+batched.indices.nbytes+batched.indptr.nbytes),
        "physical_boundary": task.cap,
        "boundary_treatment": ("Gaussian image law for physical reflected Brownian heat; exact capped deterministic flow" if task.cap is not None
                               else "unbounded Gaussian heat with artificial value and, for drift_exact, cost endpoint extrapolation"),
        "control_clock": "same action throughout delta; all drift and heat substeps use that action",
        "cost_rule": cost_rule,
        "running_cost": ("discounted trapezoidal quadrature within each splitting microstep" if cost_rule == "trapezoid"
                         else "exact discounted deterministic-half-flow moments; heat expectation uses positive linear interpolation of those moments"),
        "interpolation": "only final continuation; deterministic-flow pullback breakpoints integrated analytically",
        "limitations": ["No nonsmooth reflected weak-order claim is made.",
                        "Heat endpoint law is continuous, but final deterministic flow and nodal interpolation can assign endpoint probability.",
                        "Splitting-grid values are not continuous-SVI optimal values."]}
    policy = GridPolicy(task, grid, actions, selectors, values, metadata)
    policy.parabolic_action_table = targets
    return policy
