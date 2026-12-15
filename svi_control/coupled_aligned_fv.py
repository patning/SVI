"""Finite volumes aligned with the fusion line of the coupled simplex SVI.

The similarity coordinates s=x1+x2, d=x1-x2 separate motion tangential and
normal to x1=x2. The domain is 0<=s<=cap, |d|<=s, diffusion coefficient is
sigma**2, and the fitted potential is twice the physical potential. This
avoids suppressing s-diffusion through cross-kink fitted axial edges. It does
not remove all spatial discretization error or provide an SVI error bound.
"""
from dataclasses import asdict, dataclass
import time

import numpy as np
from scipy.sparse import bmat, block_diag, coo_matrix, csr_matrix, diags, eye, vstack
from scipy.sparse.linalg import expm_multiply
from scipy.spatial import Delaunay

from .coupled import CoupledPolicy, fixed_actions
from .finite_volume import _bernoulli
from .coupled_finite_volume import (uniformized_interval_operator,
                                    _prepare_action_evolution, _apply_action_evolution)


@dataclass
class AlignedGeometry:
    points: np.ndarray
    transformed_points: np.ndarray
    index: np.ndarray
    spacing: float
    volumes: np.ndarray
    edge_first: np.ndarray
    edge_second: np.ndarray
    face_lengths: np.ndarray
    swap: np.ndarray


def aligned_geometry(n, cap=1.):
    """Exact clipped-square geometry on s=i*h, d=j*h, -i<=j<=i.

    There are n**2 nodes; ``index[i,j+n-1]`` indexes a node. Volumes are in
    transformed coordinates and sum to cap**2; physical volumes are half as
    large. The constant Jacobian cancels when forming normalized masses.
    """
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer at least two")
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("cap must be finite and positive")
    coordinate = np.array([(i, j) for i in range(n) for j in range(-i, i+1)], dtype=int)
    i, j = coordinate.T
    h = cap/(n-1)
    transformed = h*coordinate
    points = np.column_stack(((transformed[:, 0]+transformed[:, 1])/2,
                              (transformed[:, 0]-transformed[:, 1])/2))
    index = np.full((n, 2*n-1), -1, dtype=np.int64)
    index[i, j+n-1] = np.arange(len(points))
    volumes = np.full(len(points), h*h)
    volumes[(np.abs(j) == i) | (i == n-1)] *= .5
    volumes[i == 0] = h*h/4
    volumes[(i == n-1) & (np.abs(j) == i)] = h*h/8
    # s-directed shared face: fixed s halfway between nodes, d clipped to
    # the wedge. Even wall/apex connections have a full transverse face.
    valid_s = i < n-1
    first_s = np.flatnonzero(valid_s)
    second_s = index[i[valid_s]+1, j[valid_s]+n-1]
    midpoint_s = (i[valid_s]+.5)*h
    lower_d = np.maximum((j[valid_s]-.5)*h, -midpoint_s)
    upper_d = np.minimum((j[valid_s]+.5)*h, midpoint_s)
    face_s = upper_d-lower_d
    # d-directed shared face: fixed d, s clipped below by |d| and above by cap.
    valid_d = j < i
    first_d = np.flatnonzero(valid_d)
    second_d = index[i[valid_d], j[valid_d]+1+n-1]
    midpoint_d = (j[valid_d]+.5)*h
    lower_s = np.maximum((i[valid_d]-.5)*h, np.abs(midpoint_d))
    upper_s = np.minimum((i[valid_d]+.5)*h, cap)
    face_d = upper_s-lower_s
    faces = np.r_[face_s, face_d]
    if np.any(faces <= 0):
        raise ArithmeticError("Adjacent aligned cells require positive shared faces")
    return AlignedGeometry(points, transformed, index, h, volumes,
                           np.r_[first_s, first_d], np.r_[second_s, second_d],
                           faces, index[i, -j+n-1])


def aligned_generator(task, n, action, geometry=None):
    """Return generator, reversible masses, geometry for the aligned CTMC."""
    if not np.isfinite(task.sigma) or task.sigma <= 0:
        raise ValueError("This fitted aligned baseline requires sigma > 0")
    action = np.asarray(action, dtype=float)
    if action.shape != (2,) or not np.all(np.isfinite(action)):
        raise ValueError("action must be a finite two-vector")
    if np.any(np.abs(action) > task.action_limit+1e-12):
        raise ValueError("action exceeds the physical actuator bound")
    geometry = aligned_geometry(n, task.cap) if geometry is None else geometry
    if geometry.index.shape != (n, 2*n-1) or not np.isclose(
            geometry.spacing*(n-1), task.cap, rtol=0, atol=1e-12):
        raise ValueError("Geometry disagrees with the requested physical domain")
    s, d = geometry.transformed_points.T
    potential = (.5*task.gamma*(s*s+d*d)+2*task.kappa*np.abs(d)
                 -(action[0]+action[1])*s-(action[0]-action[1])*d)
    diffusion = task.sigma**2
    first, second = geometry.edge_first, geometry.edge_second
    jump = (potential[second]-potential[first])/diffusion
    conductance = diffusion*geometry.face_lengths/geometry.spacing
    forward = conductance/geometry.volumes[first]*_bernoulli(jump)
    backward = conductance/geometry.volumes[second]*_bernoulli(-jump)
    size = len(s)
    generator = coo_matrix((np.r_[forward, backward],
                           (np.r_[first, second], np.r_[second, first])),
                          shape=(size, size)).tocsr()
    generator -= diags(np.asarray(generator.sum(axis=1)).ravel(), format="csr")
    log_mass = np.log(geometry.volumes)-potential/diffusion
    masses = np.exp(log_mass-log_mass.max())
    masses /= masses.sum()
    return generator, masses, geometry


class AlignedPolicy(CoupledPolicy):
    """Shared nine-action Q argmin, interpolated on an aligned triangulation.

    Save/load uses the common policy artifact format; inherited ``load``
    constructs this subclass and reconstructs the Delaunay triangulation.
    Attached finite-volume operators are intentionally not serialized.
    """
    def __init__(self, task, points, index, actions, action_indices, values, metadata=None,
                 action_values=None, transitions=None, interval_costs=None):
        super().__init__(task, points, index, actions, action_indices, values, metadata,
                         action_values, transitions, interval_costs)
        self.geometry = aligned_geometry(len(index), task.cap)
        if not np.array_equal(self.index, self.geometry.index) or not np.allclose(
                self.points, self.geometry.points, rtol=0, atol=2e-14):
            raise ValueError("Policy points/index do not describe an aligned grid")
        self.volumes = self.geometry.volumes
        self.transformed_points = self.geometry.transformed_points
        self.triangulation = Delaunay(self.transformed_points)
        # SciPy computes these affine transforms lazily; charge their setup to
        # policy construction rather than the first independent evaluation.
        self.triangulation.transform
        self.metadata["coordinate_system"] = "sum_gap"
        self.metadata["policy_reconstruction"] = "Delaunay barycentric Q interpolation in (s,d), then argmin over the common nine physical actions"

    def interpolation_weights(self, states):
        states = np.asarray(states, dtype=float)
        if states.ndim < 1 or states.shape[-1] != 2 or not np.all(np.isfinite(states)):
            raise ValueError("states must have a finite final axis of length two")
        tolerance = 5e-12*max(1., self.task.cap)
        if np.any(states < -tolerance) or np.any(states.sum(axis=-1) > self.task.cap+tolerance):
            raise ValueError("Interpolation states lie outside the physical simplex")
        corrected = np.maximum(states, 0.)
        total = corrected.sum(axis=-1, keepdims=True)
        corrected = corrected/np.maximum(total/self.task.cap, 1.)
        flat = corrected.reshape(-1, 2)
        transformed = np.column_stack((flat[:, 0]+flat[:, 1], flat[:, 0]-flat[:, 1]))
        simplex = self.triangulation.find_simplex(transformed, tol=1e-10)
        if np.any(simplex < 0):
            raise FloatingPointError("A physical simplex point has no aligned interpolation cell")
        affine = self.triangulation.transform[simplex]
        first = np.einsum("nij,nj->ni", affine[:, :2, :], transformed-affine[:, 2, :])
        weights = np.column_stack((first, 1-first.sum(axis=1)))
        if np.min(weights, initial=0.) < -1e-9:
            raise FloatingPointError("Invalid aligned barycentric weights")
        weights = np.maximum(weights, 0.)
        weights /= weights.sum(axis=1, keepdims=True)
        shape = states.shape[:-1]+(3,)
        return self.triangulation.simplices[simplex].reshape(shape), weights.reshape(shape)

    def action(self, j, states):
        if not isinstance(j, (int, np.integer)) or not 0 <= j < self.task.decisions:
            raise ValueError("Invalid decision index")
        states = np.asarray(states, dtype=float)
        indices, weights = self.interpolation_weights(states)
        if self.action_values is not None:
            q = np.sum(np.take(self.action_values[j], indices, axis=1)*weights, axis=-1)
            chosen = np.argmin(q, axis=0)
        else:
            distance = np.sum((self.points[indices]-states[..., None, :])**2, axis=-1)
            nearest = np.take_along_axis(indices, np.argmin(distance, axis=-1)[..., None], axis=-1)[..., 0]
            chosen = self.action_indices[j, nearest]
        return self.actions[chosen]


def _phases(task):
    phases = {}
    for j in range(task.decisions):
        t = j*task.delta
        phases.setdefault(tuple(np.asarray(task.reference(t), dtype=float)), t)
    return phases


def _metadata(task, n, geometry, started, explicit):
    return {"method": "aligned finite-volume CTMC with "+("explicit held-action kernels" if explicit else "matrix-free uniformization actions"),
            "coordinate_system": "sum_gap", "task": asdict(task), "n": int(n),
            "states": len(geometry.points), "spacing": geometry.spacing,
            "transformed_volume_sum": float(geometry.volumes.sum()),
            "physical_volume_sum": float(.5*geometry.volumes.sum()),
            "transformed_diffusion_coefficient": task.sigma**2,
            "operator_seconds": time.perf_counter()-started,
            "explicit_transition_kernels": explicit,
            "boundary": "zero exterior flux on the transformed wedge and cap, equivalent to normal physical reflection",
            "control_clock": "one physical action held throughout delta",
            "running_cost": "CTMC integral of the unchanged physical L1 tracking and L1 effort cost",
            "limitations": ["Finite-state approximation; no continuous-SVI error certificate.",
                            "Alignment preserves interior tangential noise but does not remove other spatial errors.",
                            "Floating-point errors are not enclosed rigorously."]}


def build_aligned_fv_operators(task, n, prune_tolerance=1e-14,
                               poisson_tolerance=1e-16, base_mean=.5):
    """Return physical points,index,actions,explicit kernels,phase costs,metadata."""
    started = time.perf_counter()
    geometry = aligned_geometry(n, task.cap)
    points, index = geometry.points, geometry.index
    actions = fixed_actions(task)
    phases = _phases(task)
    count = len(phases)
    kernels = [None]*len(actions)
    costs = {phase: np.empty((len(actions), len(points))) for phase in phases}
    lookup = {tuple(a): i for i, a in enumerate(actions)}
    audits = []
    for a_index, action in enumerate(actions):
        if kernels[a_index] is not None:
            continue
        other = lookup[tuple(action[::-1])]
        generator, _, _ = aligned_generator(task, n, action, geometry)
        rewards = np.column_stack([task.running_cost(points, action, t) for t in phases.values()])
        if other != a_index:
            rewards = np.column_stack((rewards, np.column_stack([
                task.running_cost(points[:, ::-1], action[::-1], t) for t in phases.values()])))
        transition, integrals, audit = uniformized_interval_operator(
            generator, rewards, task.delta, task.discount_rate,
            prune_tolerance, poisson_tolerance, base_mean)
        kernels[a_index] = transition
        for k, phase in enumerate(phases):
            costs[phase][a_index] = integrals[:, k]
        if other != a_index:
            kernels[other] = transition[geometry.swap, :][:, geometry.swap].tocsr()
            for k, phase in enumerate(phases):
                costs[phase][other] = integrals[geometry.swap, count+k]
        audits.append(dict(audit, action=action.tolist()))
    metadata = _metadata(task, n, geometry, started, True)
    metadata.update({"action_diagnostics": audits, "prune_tolerance": prune_tolerance,
                     "poisson_tolerance": poisson_tolerance, "base_mean": base_mean,
                     "kernel_nonzeros": sum(p.nnz for p in kernels),
                     "kernel_storage_bytes": sum(p.data.nbytes+p.indices.nbytes+p.indptr.nbytes for p in kernels),
                     "maximum_transition_l1_error_bound_excluding_roundoff": max(
                         a["transition_l1_error_bound_excluding_roundoff"] for a in audits),
                     "maximum_reward_error_bound_excluding_roundoff": max(
                         max(a["reward_error_bounds_excluding_roundoff"]) for a in audits)})
    return points, index, actions, kernels, costs, metadata


def _build_aligned_actions(task, n):
    started = time.perf_counter()
    geometry = aligned_geometry(n, task.cap)
    points, index = geometry.points, geometry.index
    actions = fixed_actions(task)
    phases = _phases(task)
    generators = [aligned_generator(task, n, action, geometry)[0] for action in actions]
    stacked = block_diag(generators, format="csr")
    reward = np.concatenate([np.column_stack([task.running_cost(points, a, t)
                                              for t in phases.values()]) for a in actions], axis=0)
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
        raise FloatingPointError("Nonfinite integrated aligned-CTMC rewards")
    costs = {phase: integral[:, k].reshape(len(actions), len(points)) for k, phase in enumerate(phases)}
    metadata = _metadata(task, n, geometry, started, False)
    metadata.update({"generator_nonzeros": int(stacked.nnz),
                     "generator_storage_bytes": int(stacked.data.nbytes+stacked.indices.nbytes+stacked.indptr.nbytes)})
    return points, index, actions, generators, costs, metadata


def solve_aligned_fv(task, n, matrix_free=True, prune_tolerance=1e-14,
                      poisson_tolerance=1e-16, base_mean=.5):
    """Solve the aligned CTMC with explicit kernels or matrix-free actions.

    The result is an ``AlignedPolicy`` with ``.volumes`` in transformed
    coordinates. Matrix-free policies attach ``.generators`` and
    ``.continuation_operator`` and work with the existing ``fv_action_values``
    helper, including multiple right-hand sides. Explicit policies retain P.
    """
    started = time.perf_counter()
    if matrix_free:
        points, index, actions, operators, costs, metadata = _build_aligned_actions(task, n)
        evolution = _prepare_action_evolution(operators, task.delta, "uniformization")
        transitions = None
    else:
        points, index, actions, operators, costs, metadata = build_aligned_fv_operators(
            task, n, prune_tolerance, poisson_tolerance, base_mean)
        batched = vstack(operators, format="csr")
        transitions = operators
    size, count = len(points), len(actions)
    values = np.empty((task.decisions+1, size))
    values[-1] = task.terminal_cost(points)
    selectors = np.empty((task.decisions, size), dtype=np.int64)
    action_values = np.empty((task.decisions, count, size))
    discount = np.exp(-task.discount_rate*task.delta)
    setup_seconds = time.perf_counter()-started
    bellman_start = time.perf_counter()
    for j in range(task.decisions-1, -1, -1):
        if matrix_free:
            continuation = _apply_action_evolution(evolution, values[j+1], count)
        else:
            continuation = (batched@values[j+1]).reshape(count, size)
        phase = tuple(np.asarray(task.reference(j*task.delta), dtype=float))
        action_values[j] = costs[phase]+discount*continuation
        selectors[j] = action_values[j].argmin(axis=0)
        values[j] = action_values[j, selectors[j], np.arange(size)]
    metadata.update({"setup_seconds": setup_seconds,
                     "bellman_seconds": time.perf_counter()-bellman_start,
                     "initial_law": "uniform physical simplex approximated by normalized clipped dual-cell volumes"})
    policy = AlignedPolicy(task, points, index, actions, selectors, values, metadata,
                            action_values, transitions, costs)
    if matrix_free:
        policy.generators = operators
        policy.continuation_operator = evolution
        metadata.update({"exponential_action_strategy": "uniformization",
                         "poisson_terms_per_piece": len(evolution["weights"]),
                         "poisson_pieces_per_interval": evolution["pieces"],
                         "transition_truncation_l1_bound_excluding_roundoff": evolution["truncation_l1_bound"]})
    metadata["initial_value_uniform_simplex"] = float((policy.volumes/policy.volumes.sum())@values[0])
    metadata["total_seconds"] = time.perf_counter()-started
    return policy
