"""Reproduce local geometry, transition-law, and remapping experiments."""
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
from svi_control.coupled import CoupledTask, solve_coupled_svi, barycentric_weights
from svi_control.coupled_fusion_svi import solve_fusion_svi, fusion_barycentric_weights
from . import kernels, remapping, structural
from .common import write_json
from .coupled import evaluate_on_fv


def ablation(output, quick):
    task = CoupledTask(kappa=4, action_limit=8, effort_weight=.0125,
                       horizon=.4 if quick else 2.)
    n, m, q = (9, 2, 3) if quick else (33, 4, 7)
    rows, policies = [], []
    for method in ('proximal_euler', 'reflected_split'):
        for aligned in (False, True):
            builder = solve_fusion_svi if aligned else solve_coupled_svi
            weights = fusion_barycentric_weights if aligned else barycentric_weights
            start = time.perf_counter()
            policy = builder(task, n, substeps=m, quadrature=q, method=method, prune_tolerance=1e-14)
            seconds = time.perf_counter()-start
            policies.append(policy)
            rows.append(dict(method=method, triangulation='fusion_aligned' if aligned else 'descending',
                             n=n, substeps=m, quadrature=q, seconds=seconds,
                             csr_bytes=sum(p.data.nbytes+p.indices.nbytes+p.indptr.nbytes for p in policy.transitions),
                             nonzeros=sum(p.nnz for p in policy.transitions),
                             local_moments=remapping.raw_and_remapped(
                                 task, np.array([.25, .25]), policy.index, np.zeros(2), task.delta/m, q, method, weights)))
    references = evaluate_on_fv(task, policies, [9] if quick else [33, 49])
    write_json(output/'ablation.json', dict(task=asdict(task), rows=rows, references=references,
               timing_scope='Single descriptive build per configuration, excluding evaluation.'))


def run(output, quick=False):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    structural.run(output)
    remapping.OUT = output
    remapping.geometry()
    remapping.variance_scaling()
    if not quick:
        kernels.run(output)
        remapping.fixed_action()
        remapping.heat_refinement()
    ablation(output, quick)
