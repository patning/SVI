"""Original coupled comparison, fixed four-case suite, and evaluator refinements."""
from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np
from svi_control.coupled import CoupledTask, prox, solve_coupled_svi
from svi_control.coupled_aligned_fv import (
    solve_aligned_fv, aligned_geometry, _build_aligned_actions)
from svi_control.coupled_finite_volume import (
    _prepare_action_evolution, _apply_action_evolution)
from .common import comparisons, stats, timed_builds, write_json
from .paired_rollouts import evaluate

METHODS = ('FV-DP', 'Joint', 'Split')


def cases():
    base = CoupledTask(kappa=4, action_limit=8, effort_weight=.0125)
    return {
        'original': base,
        'zero_friction': replace(base, kappa=0, action_limit=2, effort_weight=.05),
        'weak_friction': replace(base, kappa=1, action_limit=2, effort_weight=.05),
        'strong_noise_coupling': replace(base, kappa=6, sigma=.5,
                                         action_limit=12, effort_weight=.05/6),
        'boundary_discounted': replace(base, cap=.9, discount_rate=.2),
    }


def build(task, method, n, substeps=4, quadrature=7):
    if method == 'FV-DP':
        policy = solve_aligned_fv(task, n, matrix_free=True)
    else:
        policy = solve_coupled_svi(
            task, n, substeps=substeps, quadrature=quadrature,
            method='proximal_euler' if method == 'Joint' else 'reflected_split')
    return policy, policy.metadata


def bridge_rollouts(policies, paths, coarse_steps, seed, bridge_seed):
    """Three nested resolutions, preserving the original two-level paths."""
    task = policies[0].task
    levels = (coarse_steps, 2*coarse_steps, 4*coarse_steps)
    rng, bridge = np.random.default_rng(seed), np.random.default_rng(bridge_seed)
    initial = rng.random((paths, 2))
    outside = initial.sum(axis=1) > 1
    initial[outside] = 1-initial[outside]
    initial *= task.cap
    states = [np.repeat(initial[:, None, :], len(policies), axis=1) for _ in levels]
    costs = np.zeros((3, paths, len(policies)))
    violations = np.zeros(3)
    for j in range(task.decisions):
        parent = rng.standard_normal((2*coarse_steps, paths, 2))
        extra = bridge.standard_normal(parent.shape)
        fine = np.empty((4*coarse_steps, paths, 2))
        fine[::2], fine[1::2] = (parent+extra)/np.sqrt(2), (parent-extra)/np.sqrt(2)
        increments = [parent.reshape(coarse_steps, 2, paths, 2).sum(axis=1)/np.sqrt(2),
                      parent, fine]
        for level, count in enumerate(levels):
            h = task.delta/count
            x = states[level]
            actions = np.stack([p.action(j, x[:, k]) for k, p in enumerate(policies)], axis=1)
            old = task.running_cost(x, actions, j*task.delta)
            for step in range(count):
                x = prox(x+h*actions+task.sigma*np.sqrt(h)*increments[level][step, :, None, :], h, task)
                new = task.running_cost(x, actions, j*task.delta)
                discount = np.exp(-task.discount_rate*(j*task.delta+step*h))
                costs[level] += .5*h*discount*(old+np.exp(-task.discount_rate*h)*new)
                old = new
                violations[level] = max(violations[level], float(np.maximum(-x, 0).max()),
                                        float(np.maximum(x.sum(axis=-1)-task.cap, 0).max()))
            states[level] = x
        print(f'Paired refinement interval {j+1}/{task.decisions}', flush=True)
    for level in range(3):
        costs[level] += np.exp(-task.discount_rate*task.horizon)*task.terminal_cost(states[level])
    return dict(paths=paths, seed=seed, bridge_seed=bridge_seed,
                substeps=list(levels), maximum_constraint_violations=violations.tolist()), costs


def evaluate_on_fv(task, policies, meshes):
    """Evaluate fixed deployed policies and the FV optimum on common generators."""
    rows = []
    for n in meshes:
        start = time.perf_counter()
        points, index, actions, generators, costs, metadata = _build_aligned_actions(task, n)
        evolution = _prepare_action_evolution(generators, task.delta, 'uniformization')
        value = np.repeat(task.terminal_cost(points)[:, None], len(policies)+1, axis=1)
        nodes = np.arange(len(points))
        selectors = []
        for j in range(task.decisions):
            row = []
            for policy in policies:
                error = np.max(np.abs(policy.action(j, points)[:, None, :]-actions[None, :, :]), axis=2)
                selected = error.argmin(axis=1)
                assert error[nodes, selected].max() < 1e-12
                row.append(selected)
            selectors.append(row)
        q = np.exp(-task.discount_rate*task.delta)
        for j in reversed(range(task.decisions)):
            continuation = _apply_action_evolution(evolution, value, len(actions))
            av = costs[tuple(task.reference(j*task.delta))][:, :, None]+q*continuation
            value[:, 0] = av[:, :, 0].min(axis=0)
            for k in range(len(policies)):
                value[:, k+1] = av[selectors[j][k], nodes, k+1]
        geometry = aligned_geometry(n, task.cap)
        weights = geometry.volumes/geometry.volumes.sum()
        means = weights@value
        rows.append(dict(n=n, states=len(points), optimum=float(means[0]),
                         policy_costs=means[1:].tolist(),
                         excess_percent=(100*(means[1:]/means[0]-1)).tolist(),
                         seconds=time.perf_counter()-start, metadata=metadata))
        assert min(rows[-1]['excess_percent']) > -1e-7
        print(f'Common FV evaluator n={n}: {means[1:]}', flush=True)
    return rows


def run(output, quick=False, extended=False, repeats=5, case=None):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    summary = dict(mode='smoke' if quick else 'paper', methods=METHODS, cases={})
    for number, (name, task) in enumerate(cases().items()):
        if case is not None and name != case:
            continue
        destination = output/name; destination.mkdir(exist_ok=True)
        if quick:
            task = replace(task, horizon=.4)
        meshes = (9, 9, 9) if quick else ((65, 49, 49) if name == 'original' else (33, 49, 49))
        builders = {method: (lambda method=method, n=n: build(
            task, method, n, substeps=2 if quick else 4, quadrature=3 if quick else 7))
            for method, n in zip(METHODS, meshes)}
        policies, timing = timed_builds(builders, 1 if quick else repeats, 88130+number)
        for method, policy in zip(METHODS, policies):
            policy.save(destination/(method+'.npz'))
        write_json(destination/'timing.json', timing)
        paths = 32 if quick else (4096 if name == 'original' else 2048)
        steps = 8 if quick else (512 if name == 'original' else 256)
        seed = 73020 if name == 'original' else 113000+number-1
        start = time.perf_counter()
        if extended and name in ('original', 'strong_noise_coupling'):
            evaluation, costs = bridge_rollouts(policies, paths, steps, seed,
                                                93020 if name == 'original' else 213002)
        else:
            evaluation, costs = evaluate(policies, paths=paths, coarse_steps=steps, seed=seed)
        margin, conditions = (.005, 4) if name == 'original' else (.01, 16)
        levels = [comparisons(c, margin=margin, conditions=conditions) for c in costs]
        changes = []
        for lo in range(len(costs)-1):
            delta = costs[lo+1]-costs[lo]
            changes.append([dict(method=METHODS[k], cost_change=stats(delta[:, k]),
                                 difference_change=stats(delta[:, k]-delta[:, 0]),
                                 lower_contrast_change=stats(delta[:, k]-(1-margin)*delta[:, 0]),
                                 upper_contrast_change=stats(delta[:, k]-(1+margin)*delta[:, 0]))
                            for k in (1, 2)])
        row = dict(task=asdict(task), resolutions=list(meshes), evaluation=evaluation,
                   comparisons=levels, refinement_changes=changes,
                   evaluation_seconds=time.perf_counter()-start,
                   build_median_seconds=timing['median_seconds'],
                   speedups={m: timing['median_seconds']['FV-DP']/timing['median_seconds'][m]
                             for m in ('Joint', 'Split')})
        if extended and name in ('original', 'strong_noise_coupling'):
            references = [9, 13] if quick else ([49, 65, 81] if name == 'original' else [33, 49, 65])
            row['alternative_fv'] = evaluate_on_fv(task, policies, references)
        np.savez_compressed(destination/'paths.npz', costs=costs, methods=METHODS)
        write_json(destination/'comparison.json', row)
        summary['cases'][name] = row
        write_json(output/'summary.json', summary)
        print(name, {m: r['cost']['mean'] for m, r in zip(METHODS, levels[-1]['rows'])}, flush=True)
    return summary
