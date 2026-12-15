"""Calibrate EMPS dynamics from real data and compare constructed policies."""
from dataclasses import asdict, replace
import gc
import hashlib
import os
from pathlib import Path
import time

import numpy as np
from svi_control import emps
from .common import comparisons, timed_builds, write_json

METHODS = ('prox', 'split', 'fv')


def tune_feedback(task, quick=False):
    """Use the reserved reference segment and independent tuning paths."""
    validation = replace(task, horizon=8.84, reference_values=tuple(task.reference_values[800:]))
    if quick:
        validation = replace(validation, horizon=.4, reference_values=validation.reference_values[:21])
    gains = [2, 5, 10, 20, 40, 80]  # Original proportional-feedback menu.
    compensation = [0, .5, 1, 1.5]
    menu = [(g, c) for g in gains for c in compensation]
    candidates = [emps.PPolicy(validation, g, c) for g, c in menu]
    scores, _, _ = emps.rollout(validation, candidates, paths=16 if quick else 128,
                                substeps=20, seed=7321)
    winner = int(np.argmin([r['mean_cost'] for r in scores]))
    g, c = menu[winner]
    return (g, c), dict(seed=7321, validation_interval=[16, 24.84],
                        selected_gain=g, selected_compensation=c,
                        candidates=[dict(gain=g, compensation=c, **s)
                                    for (g, c), s in zip(menu, scores)])


def expanded_feedback(task, output, quick=False):
    validation = replace(task, horizon=8.84, reference_values=tuple(task.reference_values[800:]))
    if quick:
        validation = replace(validation, horizon=.4, reference_values=validation.reference_values[:21])
    menu = [(g, c) for g in (40, 60, 80, 100, 120, 160, 240, 320) for c in (0, .5, 1, 1.5)]
    scores, _, _ = emps.rollout(validation, [emps.PPolicy(validation, g, c) for g, c in menu],
                                paths=16 if quick else 128, substeps=20, seed=7321)
    winner = int(np.argmin([r['mean_cost'] for r in scores]))
    write_json(output/'expanded_feedback.json', dict(
        selected_gain=menu[winner][0], selected_compensation=menu[winner][1],
        candidates=[dict(gain=g, compensation=c, **s) for (g, c), s in zip(menu, scores)]))
    return menu[winner]


def domain_check(task, policies, output, quick):
    """Hold the deployment rule fixed when comparing narrow and wide grids."""
    _, reference, metadata = emps.build(task, 'fv', 81 if quick else 3201, 81, 1, bound=4.)
    optimum = float(np.interp(0., reference['grid'], reference['values'][0]))
    rows = []
    specs = [(41, 4), (41, 2), (81, 1)] if quick else [(401, 64), (401, 2), (801, 1)]
    for method, narrow, (cells, substeps) in zip(METHODS, policies, specs):
        wide, raw, build_metadata = emps.build(task, method, cells, 21, substeps, bound=4.)
        del raw
        path = output/(method+'_wide.npz')
        emps.save_policy(wide, path)
        wide = emps.LoadedPolicy(path, task)
        old_cost = emps.evaluate_on_reference(task, narrow, reference)
        new_cost = emps.evaluate_on_reference(task, wide, reference)
        rows.append(dict(method=method, narrow_cost=old_cost, wide_cost=new_cost,
                         difference=new_cost-old_cost, wide_build=build_metadata))
    write_json(output/'domain_sensitivity.json', dict(reference=metadata, optimum=optimum, rows=rows))


def run(output, data_dir=None, quick=False, extended=False, repeats=3):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if data_dir:
        os.environ['SVI_EMPS_DATA_DIR'] = str(Path(data_dir).resolve())
    source = Path(os.environ.get('SVI_EMPS_DATA_DIR', emps.ROOT/'data'/'emps'))/'DATA_EMPS.mat'
    if not source.is_file():
        raise FileNotFoundError('Obtain DATA_EMPS.mat from the EMPS benchmark and use --data-dir DIRECTORY. See README.md.')
    write_json(output/'data_source.json', dict(
        filename=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source='https://www.nonlinearbenchmark.org/benchmarks/emps',
        attribution='A. Janot, M. Gautier and M. Brunot, Data Set and Reference Models of EMPS (2019)'))
    fit, full_task, _ = emps.calibrate()
    write_json(output/'calibration.json', fit)
    task = full_task
    if quick:
        task = replace(task, horizon=.4, reference_values=tuple(task.reference_values[:21]))
    write_json(output/'task.json', asdict(task))
    # The published selected configurations are fixed, not selected anew from test outcomes.
    specs = [(41, 4), (41, 2), (81, 1)] if quick else [(201, 64), (201, 2), (401, 1)]
    def construct(method, cells, substeps):
        policy, raw, metadata = emps.build(task, method, cells, 21, substeps)
        del raw
        return policy, metadata
    builders = {method: (lambda method=method, n=n, m=m: construct(method, n, m))
                for method, (n, m) in zip(METHODS, specs)}
    policies, timing = timed_builds(builders, 1 if quick else repeats, 91235)
    write_json(output/'timing.json', timing)
    for method, policy in zip(METHODS, policies):
        emps.save_policy(policy, output/(method+'_selected.npz'))
    # Load the saved tables to use exactly the paper's lower-action midpoint convention.
    policies = [emps.LoadedPolicy(output/(method+'_selected.npz'), task) for method in METHODS]
    (gain, compensation), tuning = tune_feedback(full_task, quick)
    write_json(output/'feedback_tuning.json', tuning)
    baseline = emps.PPolicy(task, gain, compensation)
    names = [*METHODS, 'proportional']
    result = dict(mode='smoke' if quick else 'paper', methods=names, task=asdict(task),
                  build_median_seconds=timing['median_seconds'], levels=[],
                  speedups={m: timing['median_seconds']['fv']/timing['median_seconds'][m]
                            for m in ('prox', 'split')},
                  interpretation='Control simulations of a real-data-calibrated working model; not new physical EMPS trials.')
    paths = 32 if quick else 512
    for steps in ([20] if quick else [20, 40, 80]):
        start = time.perf_counter()
        metrics, costs, trace = emps.rollout(task, [*policies, baseline], paths=paths,
                                            substeps=steps, seed=9191)
        row = dict(substeps=steps, paths=paths, seed=9191, metrics=dict(zip(names, metrics)),
                   comparisons=comparisons(costs.T, reference=2, tested=(0, 1)),
                   seconds=time.perf_counter()-start)
        result['levels'].append(row)
        np.savez_compressed(output/f'paths_{steps}.npz', costs=costs, trace=trace, methods=names)
        write_json(output/'summary.json', result)
        print('EMPS', steps, {n: r['mean_cost'] for n, r in zip(names, metrics)}, flush=True)
    if extended:
        from . import emps_checks, emps_residuals
        checks = output/'checks'; checks.mkdir(exist_ok=True)
        emps_checks.refined_rollout(task, policies, checks, paths=paths)
        for bound, cells in ([(2., 81), (4., 81)] if quick else
                             [(2., 801), (2., 1601), (2., 3201), (4., 3201)]):
            emps_checks.fv(task, policies, checks, bound, cells)
            gc.collect()
        emps_checks.diagnostics(task, checks)
        emps_residuals.run(checks, fit)
        expanded = expanded_feedback(full_task, checks, quick)
        metrics, costs, _ = emps.rollout(task, [*policies, baseline, emps.PPolicy(task, *expanded)],
                                        paths=paths, substeps=80, seed=9191)
        write_json(checks/'expanded_feedback_evaluation.json', dict(
            methods=[*names, 'expanded_proportional'], metrics=metrics,
            comparisons=comparisons(costs.T, reference=2, tested=(0, 1))))
        domain_check(task, policies, checks, quick)
    return result
