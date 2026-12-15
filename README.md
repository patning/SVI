# Interpretable Models for Reinforcement Learning in Constrained Control

Core experiment code for the paper by Ning Ning, Department of Statistics,
Texas A&M University (patning@tamu.edu).

## Setup

Use Python 3.9–3.12 on macOS or Linux (the original environment used Python 3.9.13).
From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce

```bash
# Small installation check, without external data:
python reproduce.py coupled --quick

# Original coupled comparison and the fixed four-case suite:
python reproduce.py coupled

# EMPS real-data-calibrated control:
python reproduce.py emps --data-dir /path/to/emps

# Local geometry, stationary laws, heat propagation, and remapping:
python reproduce.py diagnostics

# Add the paper's finer evaluators and sensitivity checks:
python reproduce.py coupled --extended
python reproduce.py emps --extended --data-dir /path/to/emps
```

`all` runs all three experiment groups. `--quick` reduces the numerical workload
and produces smoke-test results, not the paper's numerical values. `--case`
selects one coupled case; `--repeats` changes the timing repetitions.
`--output DIRECTORY` changes the result destination.

For EMPS, obtain `DATA_EMPS.mat` from the
[original EMPS benchmark](https://www.nonlinearbenchmark.org/benchmarks/emps).
Data attribution: A. Janot, M. Gautier and M. Brunot, *Data Set and Reference Models
of EMPS* (2019).
The directory passed to `--data-dir` must contain that file directly. Raw data
are not bundled. Calibration uses the first 16 seconds; proportional feedback
is tuned on the reserved reference segment with separate simulation seeds.
The resulting control comparison is simulated under a real-data-calibrated
working model, not a new hardware experiment.

| Experiment | Fixed paper configurations |
|---|---|
| Original coupled comparison | FV-DP resolution 65; Joint/Split resolution 49, 4 substeps, 7 Hermite nodes per coordinate; 4,096 paired paths at 512/1,024 rollout substeps |
| Four-case coupled suite | FV-DP resolution 33; Joint/Split resolution 49, 4 substeps, 7 nodes; 2,048 paired paths at 256/512 rollout substeps |
| EMPS | Joint: 201 states, 64 substeps; Split: 201 states, 2 substeps; FV-DP: 401 states; 21 optimization actions and 81 deployed actions; 512 paired paths at 20/40/80 rollout substeps |
| Extended evaluation | Original coupled: 2,048 substeps and FV-DP resolutions 49/65/81; strong-noise suite: 1,024 substeps and resolutions 33/49/65; EMPS: 160 substeps, FV-DP grids 801/1,601/3,201, domain and calibration checks |

Results are written to `results/` (`results_smoke/` with `--quick`): JSON
summaries contain policy costs, paired uncertainty, feasibility checks and
timings; NPZ files contain generated policies and trajectory costs. Timing
records retain every repetition and the current hardware/software environment.
Build times exclude calibration, feedback tuning, evaluation and disk writes.
Run timings without other heavy workloads. Absolute times and historical
speedup ratios depend on hardware, software and implementation version.

`svi_control/` contains the numerical solvers; `experiments/` contains the
compact reproduction drivers. They rebuild the fixed published configurations
from scratch. Historical candidate searches, archived outputs, manuscript files
and publication-figure styling are intentionally omitted. All four suite cases
and both favorable and unfavorable comparisons are reported. Statistical
intervals describe simulation sampling uncertainty, not discretization or
calibration error.
