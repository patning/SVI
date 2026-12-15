"""A coupled two-dimensional SVI on a triangular convex domain.

The joint proximal map is exact. Gaussian quadrature, state interpolation,
time stepping and probability compression remain numerical approximations;
none of the diagnostics below certifies a continuous-SVI control error.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.sparse import csr_matrix, vstack

from .fast_proximal import AffineOperator, compose, compress_probability


@dataclass(frozen=True)
class CoupledTask:
    horizon: float = 2.0
    delta: float = .1
    gamma: float = .4
    kappa: float = 1.0
    sigma: float = .25
    cap: float = 1.0
    action_limit: float = 2.0
    effort_weight: float = .05
    terminal_weight: float = .5
    discount_rate: float = 0.0

    def __post_init__(self):
        parameters = np.array(list(asdict(self).values()), dtype=float)
        if not np.all(np.isfinite(parameters)) or np.any(parameters < 0):
            raise ValueError("Parameters must be finite and nonnegative")
        if min(self.horizon, self.delta, self.cap, self.action_limit) <= 0:
            raise ValueError("Horizon, decision interval, cap and action limit must be positive")
        intervals = self.horizon/self.delta
        if not np.isclose(intervals, round(intervals), rtol=0, atol=1e-10):
            raise ValueError("Horizon must be an integer number of decisions")
        if int(round(intervals)) % 2:
            raise ValueError("The halfway reference switch must align with the decision clock")

    @property
    def decisions(self):
        return int(round(self.horizon/self.delta))

    def reference(self, t):
        t = np.asarray(t, dtype=float)
        first = t < self.horizon/2-1e-12
        return np.stack((np.where(first, .75, .15), np.where(first, .15, .75)), axis=-1)

    def running_cost(self, points, action, t):
        return (np.sum(np.abs(np.asarray(points)-self.reference(t)), axis=-1)
                + self.effort_weight*np.sum(np.abs(action), axis=-1))

    def terminal_cost(self, points):
        return self.terminal_weight*np.sum(np.abs(np.asarray(points)-self.reference(self.horizon)), axis=-1)


def _states(points):
    points = np.asarray(points, dtype=float)
    if points.ndim < 1 or points.shape[-1] != 2 or not np.all(np.isfinite(points)):
        raise ValueError("States must have a finite final coordinate axis of length two")
    return points


def prox(z, h, task):
    """Exact prox of h*(gamma*|x|²/2+kappa*|x1-x2|+I_C).

    Sorting preserves the input coordinate order by symmetry. In sum/gap
    coordinates the objective is isotropic squared distance from
    (sum(z)/c, (abs(z1-z2)-2*h*kappa)/c), c=1+h*gamma, on
    0 <= gap <= sum <= cap. First truncating the gap target below at zero,
    then pooling a violated sum/gap order and clipping to [0,cap], is the
    exact Euclidean projection onto that ordered interval. The transformation
    multiplies both squared coordinates by the same factor, so restoring the
    sign and transforming back gives the joint proximal minimizer.
    """
    if not np.isfinite(h) or h <= 0:
        raise ValueError("The proximal step must be positive and finite")
    z = _states(z)
    c = 1+h*task.gamma
    difference = z[..., 0]-z[..., 1]
    total = (z[..., 0]+z[..., 1])/c
    gap = np.maximum(np.abs(difference)-2*h*task.kappa, 0.)/c
    pooled = .5*(total+gap)
    violated = total < gap
    total = np.clip(np.where(violated, pooled, total), 0., task.cap)
    gap = np.clip(np.where(violated, pooled, gap), 0., task.cap)
    signed_gap = np.sign(difference)*gap
    return np.stack((.5*(total+signed_gap), .5*(total-signed_gap)), axis=-1)


coupled_prox = prox


def fold_triangle(states, cap=1.0):
    """Fold Gaussian endpoints to the exact isotropic Neumann heat quotient.

    The square [0,cap]^2 is obtained by independent triangular-wave folds.
    Its anti-diagonal reflection identifies its two triangular halves. This
    map applied to x+sigma*sqrt(h)*N(0,I) has the triangular reflected heat
    transition; quadrature and interpolation used to approximate it are not
    exact. The construction is specific to this right-isosceles triangle.
    """
    states = _states(states)
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("The cap must be positive and finite")
    square = cap-np.abs(np.mod(states, 2*cap)-cap)
    reflected = cap-square[..., ::-1]
    return np.where((np.sum(square, axis=-1) > cap)[..., None], reflected, square)


def simplex_grid(n, cap=1.0):
    """Endpoint-inclusive triangular grid; n is the node count on each axis."""
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("At least two nodes per axis are required")
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("The cap must be positive and finite")
    coordinates = np.array([(i, j) for i in range(n) for j in range(n-i)], dtype=np.int64)
    index = np.full((n, n), -1, dtype=np.int64)
    index[coordinates[:, 0], coordinates[:, 1]] = np.arange(len(coordinates))
    return coordinates*(cap/(n-1)), index


def fixed_actions(task):
    return np.array([(a, b) for a in (-task.action_limit, 0., task.action_limit)
                     for b in (-task.action_limit, 0., task.action_limit)])


def barycentric_weights(states, index, cap=1.0):
    """Three nodal indices and nonnegative affine-exact weights on C.

    Each full lattice square is split along its descending diagonal. The
    simplex boundary is already an edge of this triangulation. Points outside
    the physical domain are rejected, apart from roundoff-sized deviations.
    """
    states = _states(states)
    n = len(index)
    if np.shape(index) != (n, n) or n < 2 or not np.isfinite(cap) or cap <= 0:
        raise ValueError("Invalid triangular index or cap")
    tolerance = 5e-12*max(1., cap)
    if np.any(states < -tolerance) or np.any(np.sum(states, axis=-1) > cap+tolerance):
        raise ValueError("Interpolation states lie outside the physical simplex")
    states = np.maximum(states, 0.)
    total = np.sum(states, axis=-1, keepdims=True)
    states = states/np.maximum(total/cap, 1.)
    coordinate = states*((n-1)/cap)
    cell = np.minimum(np.floor(coordinate).astype(np.int64), n-2)
    fraction = coordinate-cell
    i, j = cell[..., 0], cell[..., 1]
    u, v = fraction[..., 0], fraction[..., 1]
    upper = (u+v > 1.) & (i+j < n-2)
    lower_indices = np.stack((index[i, j], index[i+1, j], index[i, j+1]), axis=-1)
    upper_indices = np.stack((index[i+1, j+1], index[i+1, j], index[i, j+1]), axis=-1)
    indices = np.where(upper[..., None], upper_indices, lower_indices)
    lower_weights = np.stack((1-u-v, u, v), axis=-1)
    upper_weights = np.stack((u+v-1, 1-v, 1-u), axis=-1)
    weights = np.maximum(np.where(upper[..., None], upper_weights, lower_weights), 0.)
    if np.any(indices < 0):
        # On a lattice boundary vertex, the square's other vertices can be
        # outside C but their barycentric weights must vanish exactly.
        if np.any(weights[indices < 0] > 1e-10):
            raise FloatingPointError("Triangulation selected a nonphysical vertex")
        indices = np.where(indices < 0, 0, indices)
    weights /= np.sum(weights, axis=-1, keepdims=True)
    return indices, weights


def interpolation_matrix(states, index, cap=1.0):
    indices, weights = barycentric_weights(states, index, cap)
    indices, weights = indices.reshape(-1, 3), weights.reshape(-1, 3)
    matrix = csr_matrix((weights.ravel(), (np.repeat(np.arange(len(indices)), 3), indices.ravel())),
                        shape=(len(indices), int(np.max(index))+1))
    matrix.eliminate_zeros()
    return matrix


def uniform_simplex_weights(index):
    """Exact uniform-area integrals of piecewise-linear nodal basis functions."""
    n = len(index)
    masses = np.zeros(n*(n+1)//2)
    for i in range(n-1):
        for j in range(n-1-i):
            masses[[index[i, j], index[i+1, j], index[i, j+1]]] += 1.
            if i+j < n-2:
                masses[[index[i+1, j+1], index[i+1, j], index[i, j+1]]] += 1.
    return masses/np.sum(masses)


def proximal_kernel(task, points, index, action, h, quadrature=7, method="proximal_euler"):
    """Positive tensor Gauss--Hermite proximal step with barycentric remapping."""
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
    columns, interpolation = barycentric_weights(mapped, index, task.cap)
    row = np.broadcast_to(np.arange(len(points))[:, None, None], columns.shape)
    entries = interpolation*probability[None, :, None]
    kernel = csr_matrix((entries.ravel(), (row.ravel(), columns.ravel())), shape=(len(points), len(points)))
    kernel, audit = compress_probability(kernel, 0.)
    audit.update({"quadrature_order_per_axis": int(quadrature), "quadrature_points": int(quadrature**2),
                  "scheme": method, "nonzeros": int(kernel.nnz),
                  "quadrature_error_bound": None})
    return kernel, audit


def build_svi_operators(task, n, substeps=4, quadrature=7, prune_tolerance=1e-14, method="proximal_euler"):
    """Build fixed-clock transitions and discounted L1 interval rewards.

    Return points,index,actions,transitions,interval_costs,metadata. Cost keys
    are reference tuples and each cost array has shape (9,number_of_nodes).
    Actions are frozen through the whole interval, including binary powers.
    """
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
    action_lookup = {tuple(a): i for i, a in enumerate(actions)}
    h = task.delta/substeps
    q = float(np.exp(-task.discount_rate*h))
    for action_index, action in enumerate(actions):
        if transitions[action_index] is not None:
            continue
        other = action_lookup[tuple(action[::-1])]
        kernel, kernel_audit = proximal_kernel(task, points, index, action, h, quadrature, method)
        rewards = np.column_stack([task.running_cost(points, action, t) for t in phase_times])
        if other != action_index:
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
        transitions[action_index] = result.transition
        for k, key in enumerate(keys):
            costs[key][action_index] = result.moments[:, k]
        if other != action_index:
            transitions[other] = result.transition[swap, :][:, swap].tocsr()
            for k, key in enumerate(keys):
                costs[key][other] = result.moments[swap, len(keys)+k]
        audits.append({"microstep": kernel_audit, "compositions": len(composition_audits),
                       "maximum_dropped_row_mass": max((a["maximum_dropped_row_mass"] for a in composition_audits), default=0.),
                       "interval_kernel_l1_error_bound": result.kernel_error,
                       "interval_cost_sup_error_bounds": result.moment_error.tolist(),
                       "action": action.tolist(), "mirrored_action_index": int(other)})
    metadata = {"method": method, "task": asdict(task),
                "n": int(n), "state_count": len(points), "action_count": len(actions),
                "substeps": int(substeps), "quadrature": int(quadrature), "h": h,
                "spacing": task.cap/(n-1), "prune_tolerance": prune_tolerance,
                "operator_seconds": time.perf_counter()-started,
                "kernel_nonzeros": sum(p.nnz for p in transitions), "action_audits": audits,
                "control_clock": "one held action per delta; no minimization within interval",
                "running_cost": "L1 tracking plus L1 effort; discounted trapezoidal microstep quadrature",
                "symmetry": "coordinate exchange with transformed reward columns; six kernels for nine actions",
                "policy_reconstruction": "barycentric action-value interpolation then argmin over the shared nine actions",
                "error_scope": "compression diagnostics only; exclude Gaussian quadrature, state/time discretization and floating-point errors",
                "splitting_scope": "reflected_split uses two implicit proximal drift half-steps and folded isotropic reflected heat; no second-order claim",
                "physical_domain": "x1>=0, x2>=0, x1+x2<=cap"}
    return points, index, actions, transitions, costs, metadata


class CoupledPolicy:
    def __init__(self, task, points, index, actions, action_indices, values, metadata=None,
                 action_values=None, transitions=None, interval_costs=None):
        self.task, self.grid = task, _states(points)
        self.points, self.index = self.grid, np.asarray(index, dtype=np.int64)
        self.action_grid = np.asarray(actions, dtype=float)
        self.actions = self.action_grid
        self.action_indices = np.asarray(action_indices, dtype=np.int64)
        self.values = np.asarray(values, dtype=float)
        self.action_values = None if action_values is None else np.asarray(action_values, dtype=float)
        self.metadata = {} if metadata is None else metadata
        self.transitions, self.interval_costs = transitions, interval_costs
        if self.action_indices.shape != (task.decisions, len(points)) or self.values.shape != (task.decisions+1, len(points)):
            raise ValueError("Policy selector/value shape disagrees with task and state grid")
        if self.action_values is not None and self.action_values.shape != (task.decisions, len(actions), len(points)):
            raise ValueError("Action-value shape disagrees with task, actions and state grid")
        if (not np.all(np.isfinite(self.values)) or np.any(self.action_indices < 0)
                or np.any(self.action_indices >= len(actions))
                or (self.action_values is not None and not np.all(np.isfinite(self.action_values)))):
            raise ValueError("Nonfinite values or invalid selectors")

    def action(self, j, states):
        if not isinstance(j, (int, np.integer)) or not 0 <= j < self.task.decisions:
            raise ValueError("Invalid decision index")
        indices, weights = barycentric_weights(states, self.index, self.task.cap)
        if self.action_values is not None:
            q = np.sum(np.take(self.action_values[j], indices, axis=1)*weights, axis=-1)
            chosen = np.argmin(q, axis=0)
        else:
            distance = np.sum((self.grid[indices]-np.asarray(states)[..., None, :])**2, axis=-1)
            nearest = np.take_along_axis(indices, np.argmin(distance, axis=-1)[..., None], axis=-1)[..., 0]
            chosen = self.action_indices[j, nearest]
        return self.action_grid[chosen]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, task=json.dumps(asdict(self.task)), points=self.grid, index=self.index,
                            actions=self.action_grid, action_indices=self.action_indices, values=self.values,
                            action_values=np.array([]) if self.action_values is None else self.action_values,
                            metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            q = data["action_values"]
            return cls(CoupledTask(**json.loads(str(data["task"]))), data["points"], data["index"],
                       data["actions"], data["action_indices"], data["values"],
                       json.loads(str(data["metadata"])), None if q.size == 0 else q)


def solve_coupled_svi(task, n, substeps=4, quadrature=7, prune_tolerance=1e-14, method="proximal_euler"):
    started = time.perf_counter()
    points, index, actions, transitions, costs, metadata = build_svi_operators(
        task, n, substeps, quadrature, prune_tolerance, method)
    batched = vstack(transitions, format="csr")
    values = np.empty((task.decisions+1, len(points)))
    selectors = np.empty((task.decisions, len(points)), dtype=np.int64)
    action_values = np.empty((task.decisions, len(actions), len(points)))
    values[-1] = task.terminal_cost(points)
    q = float(np.exp(-task.discount_rate*task.delta))
    bellman_start = time.perf_counter()
    for j in range(task.decisions-1, -1, -1):
        key = tuple(task.reference(j*task.delta))
        action_values[j] = costs[key]+q*(batched@values[j+1]).reshape(len(actions), len(points))
        selectors[j] = np.argmin(action_values[j], axis=0)
        values[j] = action_values[j, selectors[j], np.arange(len(points))]
    metadata["bellman_seconds"] = time.perf_counter()-bellman_start
    metadata["initial_value_uniform_simplex"] = float(uniform_simplex_weights(index)@values[0])
    metadata["initial_law"] = "uniform physical simplex; exact integration of the nodal value interpolant"
    policy = CoupledPolicy(task, points, index, actions, selectors, values, metadata,
                           action_values, transitions, costs)
    metadata["total_seconds"] = time.perf_counter()-started
    return policy
