"""Independent fitted finite-volume CTMC on a reflecting two-dimensional simplex.

The dual cell of each triangular-grid node is its axis-aligned square, clipped
to ``x >= 0, x[0]+x[1] <= cap``.  Areas and shared face lengths enter the rates
explicitly. Positive uniformization and sparse doubling integrate each held
action over the physical decision interval, independently of the proximal SVI
construction. This implementation requires positive isotropic diffusion; that
restriction is not a claim that finite volumes cannot treat degenerate models.
"""
from dataclasses import asdict, dataclass
import time

import numpy as np
from scipy.sparse import bmat, block_diag, coo_matrix, csr_matrix, diags, eye, vstack
from scipy.sparse.linalg import expm_multiply
from scipy.special import gammainc

from .coupled import CoupledPolicy, fixed_actions, simplex_grid
from .finite_volume import _bernoulli
from .fast_finite_volume import _compress


@dataclass
class FVGeometry:
    points: np.ndarray
    index: np.ndarray
    spacing: float
    volumes: np.ndarray
    edge_first: np.ndarray
    edge_second: np.ndarray
    face_lengths: np.ndarray
    swap: np.ndarray


def finite_volume_geometry(n, cap=1.):
    """Return exact clipped-square volumes and axial face lengths.

    ``n`` is the number of nodes on each coordinate axis, so spacing is
    cap/(n-1). Interior sloped-wall cells share full-length axial faces with
    their neighbors; the wall touches those faces only at an endpoint.
    Neighboring nodes along the sloped wall have zero-length dual contact.
    """
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer at least two")
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("cap must be finite and positive")
    points, index = simplex_grid(n, cap)
    h = cap/(n-1)
    coordinates = np.rint(points/h).astype(int)
    i, j = coordinates.T
    volumes = np.full(len(points), h*h)
    volumes[(i == 0) | (j == 0) | (i+j == n-1)] *= .5
    volumes[(i == 0) & (j == 0)] = h*h/4
    volumes[((i == n-1) & (j == 0)) | ((j == n-1) & (i == 0))] = h*h/8
    first, second, lengths = [], [], []
    for axis in (0, 1):
        valid = i+j < n-1
        left = np.flatnonzero(valid)
        other = coordinates[valid].copy()
        other[:, axis] += 1
        right = index[other[:, 0], other[:, 1]]
        center = points[valid]
        # Shared face is orthogonal to axis, centered halfway between nodes.
        midpoint = center[:, axis]+h/2
        transverse = center[:, 1-axis]
        lower = np.maximum(0., transverse-h/2)
        upper = np.minimum(transverse+h/2, cap-midpoint)
        face = np.maximum(0., upper-lower)
        if np.any(face <= 0):
            raise ArithmeticError("An adjacent pair has no positive shared face")
        first.append(left)
        second.append(right)
        lengths.append(face)
    swap = index[j, i]
    return FVGeometry(points, index, h, volumes, np.concatenate(first),
                      np.concatenate(second), np.concatenate(lengths), swap)


def finite_volume_generator(task, n, action, geometry=None):
    """Return ``(backward_generator, invariant_masses, geometry)``.

    The reversible masses are proportional to volume*exp(-U/D), with
    U=gamma*||x||^2/2+kappa*|x[0]-x[1]|-action.x and D=sigma^2/2.
    All physical exterior faces have zero flux, including the sloped wall.
    """
    if not np.isfinite(task.sigma) or task.sigma <= 0:
        raise ValueError("This isotropic finite-volume baseline requires sigma > 0")
    action = np.asarray(action, dtype=float)
    if action.shape != (2,) or not np.all(np.isfinite(action)):
        raise ValueError("action must be a finite two-vector")
    if np.any(np.abs(action) > task.action_limit+1e-12):
        raise ValueError("action lies outside the actuator bounds")
    geometry = finite_volume_geometry(n, task.cap) if geometry is None else geometry
    if geometry.index.shape != (n, n) or not np.isclose(
            geometry.spacing*(n-1), task.cap, rtol=0, atol=1e-12):
        raise ValueError("Geometry does not match n and the physical simplex")
    x = geometry.points
    potential = (.5*task.gamma*np.sum(x*x, axis=1)
                 +task.kappa*np.abs(x[:, 0]-x[:, 1])-x@action)
    diffusion = .5*task.sigma**2
    first, second = geometry.edge_first, geometry.edge_second
    jump = (potential[second]-potential[first])/diffusion
    conductance = diffusion*geometry.face_lengths/geometry.spacing
    forward = conductance/geometry.volumes[first]*_bernoulli(jump)
    backward = conductance/geometry.volumes[second]*_bernoulli(-jump)
    size = len(x)
    generator = coo_matrix((np.r_[forward, backward],
                           (np.r_[first, second], np.r_[second, first])),
                          shape=(size, size)).tocsr()
    generator -= diags(np.asarray(generator.sum(axis=1)).ravel(), format="csr")
    log_mass = np.log(geometry.volumes)-potential/diffusion
    masses = np.exp(log_mass-log_mass.max())
    masses /= masses.sum()
    return generator, masses, geometry


def uniformized_interval_operator(generator, rewards, duration, discount_rate=0.,
                                  threshold=1e-14, poisson_tolerance=1e-16,
                                  base_mean=.5):
    """Return P, discounted integrated reward columns, and algebraic diagnostics.

    Each reward column is an arbitrary function on the CTMC states; no reward
    derivative or polynomial representation is required. A one-dimensional
    reward vector produces a one-dimensional integral. Error bounds cover
    Poisson truncation and kernel compression relative to this CTMC, excluding
    floating-point enclosure and spatial SVI discretization.
    """
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    if not np.isfinite(discount_rate) or discount_rate < 0:
        raise ValueError("discount_rate must be finite and nonnegative")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1e-6:
        raise ValueError("threshold must lie in [0,1e-6]")
    if not 0 < poisson_tolerance < 1e-6 or not 0 < base_mean <= 2:
        raise ValueError("Invalid uniformization parameters")
    generator = generator.tocsr()
    size = generator.shape[0]
    if generator.shape != (size, size) or not np.all(np.isfinite(generator.data)):
        raise ValueError("generator must be a finite square matrix")
    reward = np.asarray(rewards, dtype=float)
    vector = reward.ndim == 1
    if vector:
        reward = reward[:, None]
    if reward.ndim != 2 or reward.shape[0] != size or not np.all(np.isfinite(reward)):
        raise ValueError("rewards must have one finite row per state")
    rate = float(np.max(-generator.diagonal(), initial=0.))
    row_defect = float(np.max(np.abs(np.asarray(generator.sum(axis=1)).ravel()), initial=0.))
    offdiagonal = generator-diags(generator.diagonal(), format="csr")
    if np.min(offdiagonal.data, initial=0.) < -1e-13 or row_defect > 1e-11*max(1., rate):
        raise ValueError("generator must have nonnegative off-diagonals and zero row sums")
    if rate == 0:
        transition = eye(size, format="csr")
        weight = duration if discount_rate == 0 else -np.expm1(-discount_rate*duration)/discount_rate
        integral = weight*reward
        diagnostic = {"uniformization_rate": 0., "squarings": 0, "poisson_cutoff": 0,
                      "transition_l1_error_bound_excluding_roundoff": 0.,
                      "reward_error_bounds_excluding_roundoff": np.zeros(reward.shape[1]).tolist(),
                      "maximum_compressed_row_mass": 0.,
                      "maximum_row_error_before_normalization": 0., "nonzeros": size}
        return transition, integral[:, 0] if vector else integral, diagnostic
    alpha = rate+discount_rate
    squarings = max(0, int(np.ceil(np.log2(max(alpha*duration/base_mean, 1.)))))
    short = duration/(2**squarings)
    mean = rate*short
    discounted_mean = alpha*short
    cutoff = 0
    while gammainc(cutoff+1, discounted_mean) > poisson_tolerance:
        cutoff += 1
    uniform = eye(size, format="csr")+generator/rate
    if np.min(uniform.data, initial=0.) < -1e-13:
        raise ArithmeticError("Invalid uniformization rate")
    uniform.data = np.maximum(uniform.data, 0.)
    uniform.eliminate_zeros()
    power = eye(size, format="csr")
    probability = np.exp(-mean)
    transition = probability*power
    feature_power = reward.copy()
    integral = gammainc(1, discounted_mean)/alpha*feature_power
    ratio_power = 1.
    for k in range(1, cutoff+1):
        power = power@uniform
        probability *= mean/k
        transition = transition+probability*power
        feature_power = uniform@feature_power
        ratio_power *= rate/alpha
        integral += gammainc(k+1, discounted_mean)/alpha*ratio_power*feature_power
    poisson_tail = float(gammainc(cutoff+1, mean))
    transition /= 1-poisson_tail
    transition, dropped, row_error = _compress(transition, threshold)
    transition_error = 2*poisson_tail+2*dropped
    reward_error = short*float(gammainc(cutoff+1, discounted_mean))*np.max(np.abs(reward), axis=0)
    max_dropped, max_row_error = dropped, row_error
    elapsed = short
    for _ in range(squarings):
        discount = np.exp(-discount_rate*elapsed)
        reward_error = ((1+discount)*reward_error
                        +discount*transition_error*np.max(np.abs(integral), axis=0))
        integral += discount*(transition@integral)
        transition, dropped, row_error = _compress(transition@transition, threshold)
        transition_error = 2*transition_error+2*dropped
        max_dropped = max(max_dropped, dropped)
        max_row_error = max(max_row_error, row_error)
        elapsed *= 2
    diagnostic = {"uniformization_rate": rate, "short_interval": short,
                  "squarings": squarings, "poisson_cutoff": cutoff,
                  "poisson_tail": poisson_tail, "compression_threshold": threshold,
                  "transition_l1_error_bound_excluding_roundoff": float(transition_error),
                  "reward_error_bounds_excluding_roundoff": reward_error.tolist(),
                  "maximum_compressed_row_mass": max_dropped,
                  "maximum_row_error_before_normalization": max_row_error,
                  "nonzeros": int(transition.nnz)}
    return transition, integral[:, 0] if vector else integral, diagnostic


def build_fv_operators(task, n, prune_tolerance=1e-14,
                       poisson_tolerance=1e-16, base_mean=.5):
    """Return points, index, actions, held-action kernels, costs, metadata.

    Costs are a dictionary keyed by reference-vector tuples; each value has
    shape (number_of_actions, number_of_states). Coordinate exchange reuses
    exact symmetry of the domain and potential while transforming arbitrary
    reference costs, so only six of the nine action kernels need construction.
    """
    started = time.perf_counter()
    geometry = finite_volume_geometry(n, task.cap)
    points, index = geometry.points, geometry.index
    actions = fixed_actions(task)
    phase_times = {}
    for j in range(task.decisions):
        instant = j*task.delta
        phase_times.setdefault(tuple(np.asarray(task.reference(instant), dtype=float)), instant)
    phases = list(phase_times)
    phase_count = len(phases)
    transitions = [None]*len(actions)
    interval_costs = {phase: np.empty((len(actions), len(points))) for phase in phases}
    audits = []
    action_lookup = {tuple(a): i for i, a in enumerate(actions)}
    for a_index, action in enumerate(actions):
        if transitions[a_index] is not None:
            continue
        other = action_lookup[tuple(action[::-1])]
        generator, _, _ = finite_volume_generator(task, n, action, geometry)
        rewards = np.column_stack([
            task.running_cost(points, action, phase_times[phase]) for phase in phases])
        if other != a_index:
            swapped = np.column_stack([
                task.running_cost(points[:, ::-1], action[::-1], phase_times[phase])
                for phase in phases])
            rewards = np.column_stack((rewards, swapped))
        transition, integrals, audit = uniformized_interval_operator(
            generator, rewards, task.delta, task.discount_rate,
            prune_tolerance, poisson_tolerance, base_mean)
        transitions[a_index] = transition
        for k, phase in enumerate(phases):
            interval_costs[phase][a_index] = integrals[:, k]
        if other != a_index:
            transitions[other] = transition[geometry.swap, :][:, geometry.swap].tocsr()
            for k, phase in enumerate(phases):
                interval_costs[phase][other] = integrals[geometry.swap, phase_count+k]
        audits.append(dict(audit, action=action.tolist(), mirrored_action_index=int(other)))
    metadata = {
        "method": "coupled simplex finite-volume CTMC with positive uniformization and sparse doubling",
        "task": asdict(task), "n": int(n), "states": len(points),
        "spacing": geometry.spacing, "volume_sum": float(geometry.volumes.sum()),
        "operator_seconds": time.perf_counter()-started,
        "prune_tolerance": prune_tolerance, "poisson_tolerance": poisson_tolerance,
        "base_mean": base_mean, "action_diagnostics": audits,
        "maximum_transition_l1_error_bound_excluding_roundoff": max(
            d["transition_l1_error_bound_excluding_roundoff"] for d in audits),
        "maximum_reward_error_bound_excluding_roundoff": max(
            max(d["reward_error_bounds_excluding_roundoff"]) for d in audits),
        "kernel_nonzeros": sum(p.nnz for p in transitions),
        "kernel_storage_bytes": sum(p.data.nbytes+p.indices.nbytes+p.indptr.nbytes for p in transitions),
        "boundary": "zero exterior flux on the physical triangular domain",
        "control_clock": "one action held over delta; no intermediate optimization",
        "running_cost": "CTMC-integrated task.running_cost; no cost derivatives",
        "symmetry": "coordinate exchange, with corresponding reward-coordinate transform",
        "limitations": ["A finite-state approximation, not an exact SVI semigroup.",
                        "Positive isotropic diffusion is required by this implementation only.",
                        "Algebraic bounds exclude spatial error and rigorous floating-point enclosure."]}
    return points, index, actions, transitions, interval_costs, metadata


def solve_coupled_fv(task, n, prune_tolerance=1e-14,
                     poisson_tolerance=1e-16, base_mean=.5):
    """Solve fixed-clock Bellman recursion and retain shared Q interpolation."""
    started = time.perf_counter()
    points, index, actions, transitions, costs, metadata = build_fv_operators(
        task, n, prune_tolerance, poisson_tolerance, base_mean)
    batched = vstack(transitions, format="csr")
    size, count = len(points), len(actions)
    values = np.empty((task.decisions+1, size))
    values[-1] = task.terminal_cost(points)
    selectors = np.empty((task.decisions, size), dtype=np.int64)
    action_values = np.empty((task.decisions, count, size))
    discount = np.exp(-task.discount_rate*task.delta)
    setup_seconds = time.perf_counter()-started
    bellman_start = time.perf_counter()
    propagated = 0.
    for j in range(task.decisions-1, -1, -1):
        phase = tuple(np.asarray(task.reference(j*task.delta), dtype=float))
        candidates = costs[phase]+discount*(batched@values[j+1]).reshape(count, size)
        action_values[j] = candidates
        selectors[j] = candidates.argmin(axis=0)
        values[j] = candidates[selectors[j], np.arange(size)]
        propagated = (metadata["maximum_reward_error_bound_excluding_roundoff"]
                      +discount*metadata["maximum_transition_l1_error_bound_excluding_roundoff"]
                      *np.max(np.abs(values[j+1]))+discount*propagated)
    metadata.update({"setup_seconds": setup_seconds,
                     "bellman_seconds": time.perf_counter()-bellman_start,
                     "total_seconds": time.perf_counter()-started,
                     "same_ctmc_value_error_bound_excluding_roundoff": float(propagated),
                     "error_scope": "Poisson/compression error of the discrete-node Bellman values only; the interpolated-Q deployed policy is not certified."})
    return CoupledPolicy(task, points, index, actions, selectors, values, metadata,
                         action_values, transitions, costs)


def build_fv_action_operators(task, n):
    """Prepare sparse generators and integrated costs without forming kernels.

    Integrated reward columns are obtained from a sparse augmented exponential
    action. The augmentation's constant coordinates are scaled so that its
    column norm does not grow artificially with the number of state/action
    pairs. This is an exact algebraic similarity scaling, not an approximation.
    The returned generators discretize exactly the same CTMC as
    :func:`build_fv_operators`.
    """
    started = time.perf_counter()
    geometry = finite_volume_geometry(n, task.cap)
    points, index = geometry.points, geometry.index
    actions = fixed_actions(task)
    phase_times = {}
    for j in range(task.decisions):
        instant = j*task.delta
        phase_times.setdefault(tuple(np.asarray(task.reference(instant), dtype=float)), instant)
    phases = list(phase_times)
    generators = [finite_volume_generator(task, n, action, geometry)[0] for action in actions]
    stacked = block_diag(generators, format="csr")
    reward = np.concatenate([
        np.column_stack([task.running_cost(points, action, phase_times[phase]) for phase in phases])
        for action in actions], axis=0)
    size, count = reward.shape
    scale = np.maximum(np.sum(np.abs(reward), axis=0), 1.)
    shifted = stacked-task.discount_rate*eye(size, format="csr")
    augmented = bmat([[shifted, csr_matrix(reward/scale)],
                      [csr_matrix((count, size)), csr_matrix((count, count))]], format="csr")
    initial = np.zeros((size+count, count))
    initial[size:] = np.diag(scale)
    integral = expm_multiply(task.delta*augmented, initial,
                             traceA=task.delta*float(shifted.diagonal().sum()))[:size]
    if not np.all(np.isfinite(integral)):
        raise FloatingPointError("Reward exponential action produced nonfinite costs")
    interval_costs = {phase: integral[:, k].reshape(len(actions), len(points))
                      for k, phase in enumerate(phases)}
    metadata = {
        "method": "coupled simplex finite-volume CTMC with matrix-free exponential actions",
        "task": asdict(task), "n": int(n), "states": len(points),
        "spacing": geometry.spacing, "volume_sum": float(geometry.volumes.sum()),
        "operator_seconds": time.perf_counter()-started,
        "generator_nonzeros": int(stacked.nnz),
        "generator_storage_bytes": int(stacked.data.nbytes+stacked.indices.nbytes+stacked.indptr.nbytes),
        "explicit_transition_kernels": False,
        "boundary": "zero exterior flux on the physical triangular domain",
        "control_clock": "one action held over delta; no intermediate optimization",
        "running_cost": "augmented exponential action integrates task.running_cost on the same CTMC",
        "reward_augmentation_column_scales": scale.tolist(),
        "error_scope": "No certified floating-point bound; agreement checked against independent dense exponential and explicit CTMC kernels.",
        "limitations": ["A finite-state approximation, not an exact SVI semigroup.",
                        "Positive isotropic diffusion is required by this implementation only.",
                        "Public scipy.sparse.linalg.expm_multiply controls numerical action accuracy; no SVI error bound is claimed."]}
    return points, index, actions, generators, interval_costs, metadata


def _prepare_action_evolution(generators, duration, strategy):
    """Cache constant sparse matrices and positive Poisson coefficients."""
    if strategy == "separate":
        matrices = [duration*g for g in generators]
        return {"strategy": strategy, "matrices": matrices,
                "traces": [float(g.diagonal().sum()) for g in matrices]}
    generator = block_diag(generators, format="csr")
    if strategy == "block":
        matrix = duration*generator
        return {"strategy": strategy, "matrix": matrix,
                "trace": float(matrix.diagonal().sum())}
    rate = float(np.max(-generator.diagonal(), initial=0.))
    if rate == 0:
        return {"strategy": strategy, "matrix": eye(generator.shape[0], format="csr"),
                "weights": np.ones(1), "pieces": 1, "truncation_l1_bound": 0.}
    # Keeping the short Poisson mean <=128 avoids underflow in exp(-mean).
    pieces = max(1, int(np.ceil(rate*duration/128.)))
    mean = rate*duration/pieces
    cutoff = 0
    while gammainc(cutoff+1, mean) > 1e-16:
        cutoff += 1
    weights = np.empty(cutoff+1)
    weights[0] = np.exp(-mean)
    for k in range(1, cutoff+1):
        weights[k] = weights[k-1]*mean/k
    weights /= weights.sum()
    uniform = eye(generator.shape[0], format="csr")+generator/rate
    uniform.data = np.maximum(uniform.data, 0.)
    uniform.eliminate_zeros()
    return {"strategy": strategy, "matrix": uniform, "weights": weights,
            "pieces": pieces, "truncation_l1_bound": float(2*pieces*gammainc(cutoff+1, mean))}


def _apply_action_evolution(evolution, value, count):
    if evolution["strategy"] == "separate":
        return np.array([expm_multiply(g, value, traceA=t)
                         for g, t in zip(evolution["matrices"], evolution["traces"])])
    continuation = np.tile(value, count) if value.ndim == 1 else np.tile(value, (count, 1))
    shape = (count, len(value))+value.shape[1:]
    if evolution["strategy"] == "block":
        return expm_multiply(evolution["matrix"], continuation,
                              traceA=evolution["trace"]).reshape(shape)
    weights, uniform = evolution["weights"], evolution["matrix"]
    for _ in range(evolution["pieces"]):
        power = continuation
        result = weights[0]*power
        for weight in weights[1:]:
            power = uniform@power
            result += weight*power
        continuation = result
    return continuation.reshape(shape)


def fv_action_values(policy, value):
    """Apply all held-action transitions to one continuation value vector.

    A vector returns shape (number_of_actions, number_of_states); a matrix of
    reward columns returns (number_of_actions, number_of_states, columns).
    Neither output includes running cost or discount. The policy must come from ``solve_coupled_fv_action``;
    its attached generators/evolution object are intentionally not serialized
    by the common policy artifact format.
    """
    value = np.asarray(value, dtype=float)
    if value.ndim not in (1, 2) or value.shape[0] != len(policy.points) or not np.all(np.isfinite(value)):
        raise ValueError("value must be finite with one row per state")
    if not hasattr(policy, "continuation_operator"):
        raise ValueError("policy does not carry matrix-free FV operators")
    return _apply_action_evolution(policy.continuation_operator, value, len(policy.actions))


def solve_coupled_fv_action(task, n, strategy="uniformization"):
    """Bellman recursion using sparse exponential actions, with no full P.

    ``strategy='uniformization'`` caches a positive truncated Poisson series
    on a block-diagonal generator, applying only sparse matrix-vector products
    during Bellman recursion. ``'block'`` uses a public ``expm_multiply`` call
    on that block generator at each stage; ``'separate'`` uses nine such calls.
    Both alternatives are retained for correctness/performance comparisons.
    Both return the same shared barycentric-Q policy representation as the
    explicit-kernel solver. ``policy.transitions`` is intentionally None.
    """
    if strategy not in ("uniformization", "block", "separate"):
        raise ValueError("strategy must be 'uniformization', 'block' or 'separate'")
    started = time.perf_counter()
    points, index, actions, generators, costs, metadata = build_fv_action_operators(task, n)
    size, count = len(points), len(actions)
    evolution = _prepare_action_evolution(generators, task.delta, strategy)
    values = np.empty((task.decisions+1, size))
    values[-1] = task.terminal_cost(points)
    selectors = np.empty((task.decisions, size), dtype=np.int64)
    action_values = np.empty((task.decisions, count, size))
    discount = np.exp(-task.discount_rate*task.delta)
    setup_seconds = time.perf_counter()-started
    bellman_start = time.perf_counter()
    for j in range(task.decisions-1, -1, -1):
        continuation = _apply_action_evolution(evolution, values[j+1], count)
        phase = tuple(np.asarray(task.reference(j*task.delta), dtype=float))
        candidates = costs[phase]+discount*continuation
        if not np.all(np.isfinite(candidates)):
            raise FloatingPointError("Bellman exponential action produced nonfinite values")
        action_values[j] = candidates
        selectors[j] = candidates.argmin(axis=0)
        values[j] = candidates[selectors[j], np.arange(size)]
    metadata.update({"exponential_action_strategy": strategy,
                     "setup_seconds": setup_seconds,
                     "bellman_seconds": time.perf_counter()-bellman_start})
    policy = CoupledPolicy(task, points, index, actions, selectors, values, metadata,
                            action_values, None, costs)
    policy.generators = generators
    policy.continuation_operator = evolution
    if strategy == "uniformization":
        metadata.update({"poisson_terms_per_piece": len(evolution["weights"]),
                         "poisson_pieces_per_interval": evolution["pieces"],
                         "transition_truncation_l1_bound_excluding_roundoff": evolution["truncation_l1_bound"]})
    metadata["total_seconds"] = time.perf_counter()-started
    return policy
