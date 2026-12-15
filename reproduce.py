#!/usr/bin/env python3
"""Run the paper's core experiments without archived results or policy files."""
import argparse
import os
from pathlib import Path

# Set before importing NumPy/SciPy; all timing is serial with one BLAS thread.
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=('coupled', 'emps', 'diagnostics', 'all'))
    parser.add_argument('--quick', action='store_true', help='Small smoke run, not paper-scale results.')
    parser.add_argument('--extended', action='store_true', help='Include finer rollout/FV evaluators and EMPS sensitivity checks.')
    parser.add_argument('--data-dir', type=Path, help='Directory containing the original DATA_EMPS.mat.')
    parser.add_argument('--output', type=Path, help='Result directory (default: results or results_smoke).')
    parser.add_argument('--repeats', type=int, help='Fresh timed builds: default 5 coupled, 3 EMPS; quick mode uses 1.')
    parser.add_argument('--case', choices=('original', 'zero_friction', 'weak_friction',
                                          'strong_noise_coupling', 'boundary_discounted'),
                        help='Optional single coupled case.')
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.case and args.experiment not in ('coupled', 'all'):
        parser.error('--case applies to coupled experiments')
    root = Path(__file__).resolve().parent
    if args.experiment in ('emps', 'all'):
        data = args.data_dir or Path(os.environ.get('SVI_EMPS_DATA_DIR', root/'data'/'emps'))
        if not (data/'DATA_EMPS.mat').is_file():
            parser.error('DATA_EMPS.mat is required. Obtain the original EMPS data and pass --data-dir DIRECTORY; see README.md.')
    output = (args.output or root/('results_smoke' if args.quick else 'results')).resolve()
    output.mkdir(parents=True, exist_ok=True)
    from threadpoolctl import threadpool_limits
    from experiments.common import environment, write_json
    with threadpool_limits(limits=1):
        # Each experiment retains its own environment record across separate runs.
        selected = ('coupled', 'emps', 'diagnostics') if args.experiment == 'all' else (args.experiment,)
        for name in selected:
            destination = output/name
            write_json(destination/'environment.json', environment())
            if name == 'coupled':
                from experiments.coupled import run
                run(destination, args.quick, args.extended, args.repeats or 5, args.case)
            elif name == 'emps':
                from experiments.emps import run
                run(destination, args.data_dir, args.quick, args.extended, args.repeats or 3)
            else:
                from experiments.diagnostics import run
                run(destination, args.quick)
    print(f'Results saved to {output}', flush=True)


if __name__ == '__main__':
    main()
