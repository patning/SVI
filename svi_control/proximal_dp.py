"""Fixed-clock proximal Bellman recursion with analytic Gaussian integration.

The scalar proximal map is piecewise affine.  Its Gaussian pushforward has
an atom at zero and, on a bounded grid, endpoint atoms.  We integrate every
piecewise-linear interpolation basis exactly, up to normal-CDF roundoff.
This is a monotone Markov-chain approximation: interpolation is applied after
every microstep.  It is not an exact continuous-state SVI transition.
"""
from dataclasses import asdict
import time

import numpy as np
from scipy.sparse import block_diag, coo_matrix
from scipy.special import ndtr

from .policy import GridPolicy


def _normal_interval(lo, hi):
    """Normal probability with cancellation avoided in the right tail."""
    return np.where(lo > 0, ndtr(-lo)-ndtr(-hi), ndtr(hi)-ndtr(lo))


def uniform_nodal_masses(grid, initial_bound):
    """Integrals of linear hat functions against a fixed uniform initial law."""
    grid = np.asarray(grid, dtype=float)
    if initial_bound < 0 or initial_bound > grid[-1]+1e-12:
        raise ValueError("Initial support must lie within the state grid")
    if initial_bound == 0:
        weights = np.zeros(len(grid))
        weights[np.argmin(np.abs(grid))] = 1.
        return weights
    lower = np.maximum(grid[:-1], -initial_bound)
    upper = np.minimum(grid[1:], initial_bound)
    length = np.maximum(upper-lower, 0.)
    midpoint = (upper+lower)/2
    spacing = np.diff(grid)
    weights = np.zeros(len(grid))
    weights[:-1] += length*(grid[1:]-midpoint)/spacing
    weights[1:] += length*(midpoint-grid[:-1])/spacing
    return weights/(2*initial_bound)


def proximal_kernel(task, grid, action, h, tail_sigma=9.):
    """Return CSR P with P f(x)=E[I f(clip(prox(x+ha+noise)))].

    The grid contains both endpoints and zero.  Clipping is physical when
    ``task.cap`` is set and artificial truncation otherwise.  Gaussian tails
    beyond ``tail_sigma`` standard deviations can omit at most twice the
    normal tail per row; final normalization removes floating-point residue.
    Exact endpoint and zero atoms are always included.
    """
    grid = np.asarray(grid, dtype=float)
    n = len(grid)
    if n < 3 or n % 2 != 1 or not np.all(np.diff(grid) > 0):
        raise ValueError("Use an odd increasing state grid")
    if not np.isclose(grid[n//2], 0, atol=1e-12) or not np.allclose(
            np.diff(grid), grid[1]-grid[0], rtol=1e-10, atol=1e-13):
        raise ValueError("The kernel requires a uniform state grid containing zero")
    if (not np.all(np.isfinite([h, tail_sigma, action])) or h <= 0
            or tail_sigma < 6 or abs(action) > task.action_limit+1e-12):
        raise ValueError("Invalid step, Gaussian-tail range, or action")
    if task.cap is not None and not np.isclose(grid[-1], task.cap):
        raise ValueError("Physical cap and grid bound must agree")
    scale = 1+h*task.gamma
    threshold = h*task.kappa
    mu = grid+h*action
    std = task.sigma*np.sqrt(h)
    dx = grid[1]-grid[0]
    soft = lambda z: np.sign(z)*np.maximum(np.abs(z)-threshold, 0)/scale
    if std == 0:
        y = np.clip(soft(mu), grid[0], grid[-1])
        indices = np.clip(np.searchsorted(grid, y, side="right")-1, 0, n-2)
        fraction = np.clip((y-grid[indices])/dx, 0., 1.)
        rows = np.repeat(np.arange(n), 2)
        columns = np.column_stack((indices, indices+1)).ravel()
        weights = np.column_stack((1-fraction, fraction)).ravel()
        matrix = coo_matrix((weights, (rows, columns)), shape=(n, n)).tocsr()
        matrix.eliminate_zeros()
        return matrix, {"maximum_row_error": 0., "minimum_raw_weight": 0.,
                        "gaussian_tail_probability_bound": 0., "nonzeros": matrix.nnz}

    # Restrict continuous-density integrals to target intervals intersecting
    # mu +/- tail_sigma*std.  Their full intervals are integrated, not clipped.
    ymin = soft(mu-tail_sigma*std)
    ymax = soft(mu+tail_sigma*std)
    first = np.clip(np.searchsorted(grid, ymin, side="right")-1, 0, n-2)
    last = np.clip(np.searchsorted(grid, ymax, side="left"), 1, n-1)
    counts = last-first
    source = np.repeat(np.arange(n), counts)
    offsets = np.arange(int(counts.sum()))-np.repeat(np.cumsum(counts)-counts, counts)
    intervals = np.repeat(first, counts)+offsets
    lower = grid[intervals]
    upper = grid[intervals+1]
    # Zero is a grid node, so each open interval lies on one affine branch.
    sign = np.where(upper <= 1e-13, -1., 1.)
    zlo = scale*lower+sign*threshold
    zhi = scale*upper+sign*threshold
    lo = (zlo-mu[source])/std
    hi = (zhi-mu[source])/std
    mass = _normal_interval(lo, hi)
    phi_difference = (np.exp(-.5*lo*lo)-np.exp(-.5*hi*hi))/np.sqrt(2*np.pi)
    moment = ((mu[source]-sign*threshold)*mass+std*phi_difference)/scale
    left = (upper*mass-moment)/dx
    right = (moment-lower*mass)/dx
    zero = _normal_interval((-threshold-mu)/std, (threshold-mu)/std)
    left_atom = ndtr((scale*grid[0]-threshold-mu)/std)
    right_atom = ndtr((mu-scale*grid[-1]-threshold)/std)
    rows = np.r_[source, source, np.arange(n), np.arange(n), np.arange(n)]
    columns = np.r_[intervals, intervals+1, np.full(n, n//2), np.zeros(n, dtype=int), np.full(n, n-1)]
    weights = np.r_[left, right, zero, left_atom, right_atom]
    minimum = float(weights.min(initial=0))
    if minimum < -1e-10:
        raise FloatingPointError("Gaussian interpolation integral produced negative weight")
    weights = np.maximum(weights, 0.)
    matrix = coo_matrix((weights, (rows, columns)), shape=(n, n)).tocsr()
    matrix.eliminate_zeros()
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    row_error = float(np.max(np.abs(row_sums-1)))
    if row_error > 1e-9:
        raise FloatingPointError("Proximal kernel failed probability-mass check")
    matrix.data /= np.repeat(row_sums, np.diff(matrix.indptr))
    return matrix, {"maximum_row_error": row_error, "minimum_raw_weight": minimum,
                    "gaussian_tail_probability_bound": float(2*ndtr(-tail_sigma)),
                    "nonzeros": matrix.nnz}


def solve_proximal(task, config, substeps):
    """Solve a finite-state proximal MDP with exactly held physical actions."""
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("Substeps must be a positive integer")
    if config.cells % 2 != 1 or config.actions % 2 != 1:
        raise ValueError("State and action grids must contain zero")
    if task.cap is not None and not np.isclose(config.bound, task.cap):
        raise ValueError("State grid must match the physical reflecting boundary")
    if task.initial_bound > config.bound:
        raise ValueError("Initial support lies outside numerical state domain")
    start = time.perf_counter()
    grid = np.linspace(-config.bound, config.bound, config.cells)
    grid[config.cells//2] = 0.
    actions = np.linspace(-task.action_limit, task.action_limit, config.actions)
    h = task.delta/substeps
    kernels = []
    max_row_error = 0.
    min_weight = 0.
    for action in actions:
        kernel, diagnostic = proximal_kernel(task, grid, action, h)
        kernels.append(kernel)
        max_row_error = max(max_row_error, diagnostic["maximum_row_error"])
        min_weight = min(min_weight, diagnostic["minimum_raw_weight"])
    batched = block_diag(kernels, format="csr")
    del kernels
    setup_seconds = time.perf_counter()-start
    n = task.decisions
    values = np.empty((n+1, config.cells))
    selectors = np.empty((n, config.cells), dtype=np.int64)
    values[-1] = task.terminal_weight*(grid-float(task.reference(task.horizon)))**2
    local_discount = np.exp(-task.discount_rate*h)
    stage_costs = {}
    for reference in np.unique(task.reference(np.arange(n)*task.delta)):
        stage_costs[float(reference)] = h*((grid[None, :]-reference)**2
                                         +task.effort_weight*actions[:, None]**2)
    bellman_start = time.perf_counter()
    for j in range(n-1, -1, -1):
        costs = stage_costs[float(task.reference(j*task.delta))]
        continuation = np.broadcast_to(values[j+1], (config.actions, config.cells)).copy()
        for _ in range(substeps):
            continuation = costs+local_discount*batched.dot(continuation.ravel()).reshape(config.actions, config.cells)
        selectors[j] = np.argmin(continuation, axis=0)
        values[j] = continuation[selectors[j], np.arange(config.cells)]
    bellman_seconds = time.perf_counter()-bellman_start
    weights = uniform_nodal_masses(grid, task.initial_bound)
    initial_value = float(weights@values[0])
    metadata = {
        "method": "proximal Bellman with analytic Gaussian integration of linear nodal interpolation",
        "task": asdict(task), "config": asdict(config), "substeps": substeps, "h": h,
        "spacing": float(grid[1]-grid[0]), "action_spacing": float(actions[1]-actions[0]),
        "initial_value": initial_value, "setup_seconds": setup_seconds,
        "bellman_seconds": bellman_seconds, "total_seconds": time.perf_counter()-start,
        "maximum_kernel_row_error_before_normalization": max_row_error,
        "minimum_kernel_weight_before_roundoff_correction": min_weight,
        "gaussian_tail_probability_bound_per_microstep": float(2*ndtr(-9.)),
        "batched_kernel_nonzeros": int(batched.nnz),
        "physical_boundary": task.cap,
        "boundary_treatment": ("physical interval reflection via joint proximal map" if task.cap is not None
                               else "artificial endpoint clamping for grid truncation; deployment remains unbounded"),
        "control_clock": "one action selected per delta and held across all proximal microsteps",
        "running_cost": "left rectangle with physical exponential discount at every microstep",
        "zero_atom": "finite-step proximal probability mass; not a continuous-time sticking claim",
        "initial_law": "fixed uniform; exact integration of piecewise-linear initial value",
        "selector": "nearest state node; endpoint action outside grid without projecting deployment state",
        "limitations": ["Discrete interpolated MDP value is not the exact SVI optimum.",
                        "State interpolation creates an additional approximation at every microstep.",
                        "No rigorous global discretization or deployed-policy error certificate is asserted."]}
    return GridPolicy(task, grid, actions, selectors, values, metadata)
