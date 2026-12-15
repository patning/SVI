# Interpretable Models for Reinforcement Learning in Constrained Control

Core experiment code for the paper by Ning Ning, Department of Statistics,
Texas A&M University (patning@tamu.edu).

[Overview](#overview) · [Results](#results-from-the-paper) · [Setup](#setup) · [Reproduce](#reproduce)

## Overview

Stochastic variational inequalities (SVIs) model state dynamics with explicit
nonsmooth interactions and convex constraints. The paper develops two planners
that use this structure to construct feedback policies:

- **Joint proximal SVI (Joint)** combines nonsmooth forces and feasibility in
  one proximal minimization.
- **Splitting SVI (Split)** alternates constrained deterministic evolution and
  reflected diffusion.

Both construct transition models and accumulated costs for actions held between
prescribed observation times. Backward Bellman planning then determines the
feedback policy that selects each action.

![Figure 1: Physical SVI dynamics lead to held-action transition models, backward Bellman planning, and a feedback policy at fixed observation times.](docs/figures/svi_tracking_workflow.png)

**Figure 1 — Interpretable dynamics and policy construction.** The coupled
benchmark illustrates how specified interactions and state constraints enter the
planning model. The tracking response is schematic.
[View the vector PDF](docs/figures/svi_tracking_workflow.pdf).

## Results from the paper

The results below are the paper's recorded comparisons. Smaller expected total
cost is better. The comparator is fitted finite-volume dynamic programming
(FV-DP). Construction times measure offline policy building and exclude rollout
evaluation; timings on another machine will differ.

### Policy-construction time — Table 1

| Experiment | Frozen comparison | FV-DP / Joint time | FV-DP / Split time |
|---|---|---:|---:|
| Original coupled | FV-DP: n = 65; Joint/Split: n = 49 | 38.24× | 32.85× |
| Zero friction | FV-DP: n = 33; Joint/Split: n = 49 | 0.418× | 0.420× |
| Weak friction | Same grid sizes; coupling strength 1 | 0.519× | 0.500× |
| Strong noise/coupling | Same grid sizes; coupling strength 6, noise amplitude 0.5 | 3.821× | 3.276× |
| Boundary, discounted | Capacity 0.9; discount rate 0.2 | 5.489× | 4.559× |
| Electromechanical positioning system (EMPS) | Same calibrated dynamics and frozen policies | 2.38× | 2.97× |

Adapted from the main-text Table 1. **Ratios above one favor the SVI planner**;
ratios below one favor FV-DP. For the coupled
meshes, resolution n gives n² FV-DP states and n(n + 1)/2 Joint or Split states.
The original-coupled row uses the later common timing batch. The original-coupled
and boundary entries are raw timing ratios; cost-equivalence outcomes depend on
the benchmark and evaluator.

### Coupled tracking benchmarks — Figure 2

![Figure 2: Construction-time ratios and policy-cost differences for all four coupled benchmarks, with the plus-or-minus one-percent cost-comparison band.](docs/figures/performance_fixed_suite.png)

**Figure 2 — Fixed four-case comparison.** Times use five-repeat build medians;
costs use 2,048 shared simulation paths at 512 integration substeps per decision.
The shaded ±1% band is the comparison margin. E/NE indicate whether paired
equivalence is established, in Joint/Split order.
[View the vector PDF](docs/figures/performance_fixed_suite.pdf).

The strong-noise/coupling case combines **3.821× and 3.276× faster construction**
with the declared mean-cost equivalence for Joint and Split. FV-DP builds faster
in the zero- and weak-friction cases. In the boundary case, SVI cost estimates
are 2.6–2.9% lower, outside the symmetric equivalence band.

### Control calibrated from real data — Figure 3

![Figure 3: EMPS policy construction times and rollout cost differences, alongside absolute-cost changes under finite-volume evaluator refinement.](docs/figures/performance_emps.png)

**Figure 3 — EMPS planning and evaluation.** Both SVI policies meet the paired
±1% mean-cost equivalence criterion relative to FV-DP on 512 shared paths at
160 substeps per decision. The right panel shows how absolute FV-DP-evaluated
costs approach the rollout levels as the evaluation grid is refined.
[View the vector PDF](docs/figures/performance_emps.pdf).

The following table collects the EMPS results described in main-text Section 6.2.

| Planner | Policy build time (s) | Speedup vs FV-DP | Mean-cost reduction vs tuned proportional feedback |
|---|---:|---:|---:|
| Joint | 0.401 | 2.38× | 15.25% |
| Split | 0.322 | 2.97× | 15.73% |
| FV-DP | 0.956 | 1.00× | 15.54% |

The feedback reductions use the original 512-path comparison at 80 substeps,
while Figure 3 shows the subsequent 160-substep evaluation. All three planners
use reference preview; the proportional policy uses current tracking error and
friction compensation. These are control simulations of a real-data-calibrated
EMPS model. The SVI-specific benefit is faster policy construction at comparable
evaluated mean cost.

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
from scratch. `docs/figures/` contains PNG previews and the original PDFs of the
three main-text figures shown above. Historical candidate searches, archived
experiment outputs, manuscript source and figure-generation scripts are omitted.
All four suite cases and both favorable and unfavorable comparisons are reported.
Statistical intervals describe simulation sampling uncertainty, not discretization
or calibration error.
