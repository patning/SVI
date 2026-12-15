"""Proximal SVI transitions with interpolation that preserves the fusion line.

On odd physical triangular grids, square cells intersecting x1=x2 are split
along that line. The positive affine interpolation then represents |x1-x2|
exactly and never remaps a fused point to nodes with a nonzero coordinate gap.
All other dynamics, quadrature, action clocks and cost rules match coupled.py.
This removes one spatial remapping artifact; it does not certify SVI accuracy.
"""
from dataclasses import asdict
import time

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.sparse import csr_matrix, vstack

from .coupled import (CoupledPolicy, barycentric_weights, fixed_actions,
                       fold_triangle, prox, simplex_grid, uniform_simplex_weights)
from .fast_proximal import AffineOperator, compose, compress_probability


def _validate_grid(index):
    n = len(index)
    if n < 3 or n % 2 != 1 or np.shape(index) != (n, n):
        raise ValueError("Fusion-preserving interpolation requires an odd n>=3 so the cap/fusion intersection is a node")
    return n


def fusion_barycentric_weights(states, index, cap=1.):
    """Positive affine-exact weights that also reproduce |x1-x2| exactly.

    Interior cells i=j use their ascending diagonal. Other cells retain the
    original descending split. Odd n ensures the fusion/cap intersection is
    a grid node; on an even unchanged grid the claimed global property would
    be impossible in the final boundary triangle.
    """
    n = _validate_grid(index)
    indices, weights = barycentric_weights(states, index, cap)
    states = np.maximum(np.asarray(states, dtype=float), 0.)
    states = states/np.maximum(states.sum(axis=-1, keepdims=True)/cap, 1.)
    coordinate = states*((n-1)/cap)
    cell = np.minimum(np.floor(coordinate).astype(np.int64), n-2)
    fraction = coordinate-cell
    i, j = cell[..., 0], cell[..., 1]
    u, v = fraction[..., 0], fraction[..., 1]
    fusion_cell = (i == j)&(i+j < n-2)
    lower = u >= v
    lower_indices = np.stack((index[i, j], index[i+1, j], index[i+1, j+1]), axis=-1)
    upper_indices = np.stack((index[i, j], index[i, j+1], index[i+1, j+1]), axis=-1)
    lower_weights = np.stack((1-u, u-v, v), axis=-1)
    upper_weights = np.stack((1-v, v-u, u), axis=-1)
    replacement_indices = np.where(lower[..., None], lower_indices, upper_indices)
    replacement_weights = np.where(lower[..., None], lower_weights, upper_weights)
    indices = np.where(fusion_cell[..., None], replacement_indices, indices)
    weights = np.maximum(np.where(fusion_cell[..., None], replacement_weights, weights), 0.)
    if np.any(indices < 0):
        raise FloatingPointError("Fusion triangulation selected a nonphysical node")
    weights /= weights.sum(axis=-1, keepdims=True)
    return indices, weights


def fusion_uniform_weights(index):
    """Exact uniform-area integrals of the changed nodal interpolation basis."""
    n = _validate_grid(index)
    weights = uniform_simplex_weights(index)
    triangle_contribution = 1/(3*(n-1)**2)
    for i in range((n-1)//2):
        weights[[index[i, i], index[i+1, i+1]]] += triangle_contribution
        weights[[index[i+1, i], index[i, i+1]]] -= triangle_contribution
    return weights


class FusionPolicy(CoupledPolicy):
    """Common nine-action Q minimization using the fusion-preserving triangles."""
    def __init__(self, task, points, index, actions, action_indices, values, metadata=None,
                 action_values=None, transitions=None, interval_costs=None):
        _validate_grid(index)
        super().__init__(task, points, index, actions, action_indices, values, metadata,
                         action_values, transitions, interval_costs)
        self.metadata["grid"] = "fusion_aligned"
        self.metadata["policy_reconstruction"] = "fusion-preserving barycentric Q interpolation then argmin over the common nine physical actions"

    def action(self, j, states):
        if not isinstance(j, (int, np.integer)) or not 0 <= j < self.task.decisions:
            raise ValueError("Invalid decision index")
        indices, weights = fusion_barycentric_weights(states, self.index, self.task.cap)
        if self.action_values is not None:
            q = np.sum(np.take(self.action_values[j], indices, axis=1)*weights, axis=-1)
            chosen = np.argmin(q, axis=0)
        else:
            distance = np.sum((self.points[indices]-np.asarray(states)[..., None, :])**2, axis=-1)
            nearest = np.take_along_axis(indices, np.argmin(distance, axis=-1)[..., None], axis=-1)[..., 0]
            chosen = self.action_indices[j, nearest]
        return self.actions[chosen]


def fusion_kernel(task, points, index, action, h, quadrature=7, method="proximal_euler"):
    """One held-action SVI microstep with the changed interpolation only."""
    _validate_grid(index)
    if not isinstance(quadrature, (int, np.integer)) or quadrature < 1:
        raise ValueError("Quadrature order must be a positive integer")
    action = np.asarray(action, dtype=float)
    if action.shape != (2,) or not np.all(np.isfinite(action)):
        raise ValueError("The held action must have two finite coordinates")
    nodes, weights = hermgauss(quadrature)
    noise = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 2)*np.sqrt(2.)
    probability = np.outer(weights, weights).ravel()/np.pi
    probability /= probability.sum()
    if method == "proximal_euler":
        mapped = prox(points[:, None, :]+h*action+task.sigma*np.sqrt(h)*noise[None, :, :], h, task)
    elif method == "reflected_split":
        drift = prox(points+.5*h*action, .5*h, task)
        heat = fold_triangle(drift[:, None, :]+task.sigma*np.sqrt(h)*noise[None, :, :], task.cap)
        mapped = prox(heat+.5*h*action, .5*h, task)
    else:
        raise ValueError("Unknown coupled SVI transition method")
    columns, interpolation = fusion_barycentric_weights(mapped, index, task.cap)
    row = np.broadcast_to(np.arange(len(points))[:, None, None], columns.shape)
    entries = interpolation*probability[None, :, None]
    kernel = csr_matrix((entries.ravel(), (row.ravel(), columns.ravel())), shape=(len(points), len(points)))
    kernel, audit = compress_probability(kernel, 0.)
    audit.update({"quadrature_order_per_axis": int(quadrature),
                  "quadrature_points": int(quadrature**2), "scheme": method,
                  "interpolation": "fusion_aligned", "nonzeros": int(kernel.nnz),
                  "quadrature_error_bound": None})
    return kernel, audit


def build_fusion_svi_operators(task, n, substeps=4, quadrature=7,
                               prune_tolerance=1e-14, method="proximal_euler"):
    """Return the standard six-item held-action operator tuple.

    Discounted trapezoidal reward integration, binary interval composition,
    and six-kernel coordinate symmetry are unchanged from the old SVI method.
    """
    if not isinstance(n, (int, np.integer)) or n < 3 or n % 2 != 1:
        raise ValueError("The fusion-aligned grid requires odd n>=3")
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("Substeps must be a positive integer")
    if not np.isfinite(prune_tolerance) or prune_tolerance < 0:
        raise ValueError("Pruning tolerance must be finite and nonnegative")
    started = time.perf_counter()
    points, index = simplex_grid(n, task.cap)
    actions = fixed_actions(task)
    phase_times = (0., task.horizon/2)
    keys = [tuple(task.reference(t)) for t in phase_times]
    costs = {key: np.empty((len(actions), len(points))) for key in keys}
    transitions, audits = [None]*len(actions), []
    lattice = np.rint(points*((n-1)/task.cap)).astype(np.int64)
    swap = index[lattice[:, 1], lattice[:, 0]]
    lookup = {tuple(a): i for i, a in enumerate(actions)}
    h = task.delta/substeps
    q = float(np.exp(-task.discount_rate*h))
    for a_index, action in enumerate(actions):
        if transitions[a_index] is not None:
            continue
        other = lookup[tuple(action[::-1])]
        kernel, kernel_audit = fusion_kernel(task, points, index, action, h, quadrature, method)
        rewards = np.column_stack([task.running_cost(points, action, t) for t in phase_times])
        if other != a_index:
            rewards = np.column_stack((rewards, np.column_stack([
                task.running_cost(points[:, ::-1], action[::-1], t) for t in phase_times])))
        moments = .5*h*(rewards+q*(kernel@rewards))
        base = AffineOperator(kernel, moments, q, 0., np.zeros(rewards.shape[1]), 1)
        result, remaining, composition_audits = None, int(substeps), []
        while remaining:
            if remaining & 1:
                result = base if result is None else compose(result, base, prune_tolerance, composition_audits)
            remaining >>= 1
            if remaining:
                base = compose(base, base, prune_tolerance, composition_audits)
        transitions[a_index] = result.transition
        for k, key in enumerate(keys):
            costs[key][a_index] = result.moments[:, k]
        if other != a_index:
            transitions[other] = result.transition[swap, :][:, swap].tocsr()
            for k, key in enumerate(keys):
                costs[key][other] = result.moments[swap, len(keys)+k]
        audits.append({"microstep": kernel_audit, "compositions": len(composition_audits),
                       "maximum_dropped_row_mass": max((a["maximum_dropped_row_mass"] for a in composition_audits), default=0.),
                       "interval_kernel_l1_error_bound": result.kernel_error,
                       "interval_cost_sup_error_bounds": result.moment_error.tolist(),
                       "action": action.tolist(), "mirrored_action_index": int(other)})
    metadata = {"method": "fusion_"+method, "base_scheme": method,
                "grid": "fusion_aligned", "task": asdict(task), "n": int(n),
                "state_count": len(points), "action_count": len(actions),
                "substeps": int(substeps), "quadrature": int(quadrature), "h": h,
                "spacing": task.cap/(n-1), "prune_tolerance": prune_tolerance,
                "operator_seconds": time.perf_counter()-started,
                "kernel_nonzeros": sum(p.nnz for p in transitions), "action_audits": audits,
                "control_clock": "one held action per delta; no minimization within interval",
                "running_cost": "L1 tracking plus L1 effort; discounted trapezoidal microstep quadrature",
                "symmetry": "coordinate exchange with transformed reward columns; six kernels for nine actions",
                "fusion_interpolation": "exact affine and absolute-gap reproduction on odd grids; fused points use only fused nodes",
                "error_scope": "compression diagnostics only; exclude Gaussian quadrature, state/time discretization and floating-point errors",
                "splitting_scope": "two implicit proximal drift half-steps and folded isotropic reflected heat; no second-order claim",
                "physical_domain": "x1>=0, x2>=0, x1+x2<=cap"}
    return points, index, actions, transitions, costs, metadata


def solve_fusion_svi(task, n, substeps=4, quadrature=7,
                      method="proximal_euler", prune_tolerance=1e-14):
    started = time.perf_counter()
    points, index, actions, transitions, costs, metadata = build_fusion_svi_operators(
        task, n, substeps, quadrature, prune_tolerance, method)
    batched = vstack(transitions, format="csr")
    values = np.empty((task.decisions+1, len(points)))
    values[-1] = task.terminal_cost(points)
    selectors = np.empty((task.decisions, len(points)), dtype=np.int64)
    action_values = np.empty((task.decisions, len(actions), len(points)))
    q = float(np.exp(-task.discount_rate*task.delta))
    bellman_start = time.perf_counter()
    for j in range(task.decisions-1, -1, -1):
        key = tuple(task.reference(j*task.delta))
        action_values[j] = costs[key]+q*(batched@values[j+1]).reshape(len(actions), len(points))
        selectors[j] = np.argmin(action_values[j], axis=0)
        values[j] = action_values[j, selectors[j], np.arange(len(points))]
    metadata["bellman_seconds"] = time.perf_counter()-bellman_start
    metadata["initial_value_uniform_simplex"] = float(fusion_uniform_weights(index)@values[0])
    metadata["initial_law"] = "uniform physical simplex; exact integration of the fusion-triangulation nodal interpolant"
    policy = FusionPolicy(task, points, index, actions, selectors, values, metadata,
                           action_values, transitions, costs)
    metadata["total_seconds"] = time.perf_counter()-started
    return policy
