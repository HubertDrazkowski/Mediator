# Causal bandits with mediator feedback

This repository reproduces the experiments comparing Causal Tsallis-INF with classical and mediator-feedback bandit algorithms. It includes the simulation code, fixed designs, recorded regret observations, and scripts to generate the paper figures and tables.

## Reproduce the figures and tables offline

Use Python 3.12. Run the following from the repository root in an isolated Python environment.

~~~sh
python reproduce.py verify
python -m pip install numpy matplotlib
python reproduce.py report
~~~

After installation this route requires no network access, compiler, R installation or individual student records. It computes the statistics from the recorded observations, checks the 45 entries of the online table and writes the figures and summaries to **`results/paper/reference/`**. Open `online-summary.csv`, `graph-comparisons.csv` and `appendix/appendix.txt` for the main numerical comparisons. Use `--no-plots` to skip the figure PDFs.

## Run the learners from seeds

For fresh simulations, use a C++17 compiler and Python development headers. On macOS the native code uses Accelerate. On Linux it uses CBLAS and LP64 BLAS/LAPACK with development headers. Use a NumPy wheel that includes the NumPy random and math libraries. STAR preparation additionally requires base R with `Rscript` on PATH. The simulation programs do not use GPUs.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py smoke --jobs 2
python -m pytest -q
~~~

The smoke run compiles the numerical code, exercises the pilot, the structured studies, both graph families and the appendix studies, and validates the output sizes. Main-study smoke trajectories use 200 rounds. The appendix uses one seed per setting and a short timing check. Add `--fetch-star` or `--source-rda path/to/STAR.rda` to include STAR. The default smoke run includes STAR if a verified local export already exists.

For the full set of simulations, run

~~~sh
python reproduce.py full --jobs 4 --fetch-star
~~~

This command downloads the public AER STAR dataset once, verifies its checksum before opening it with R and keeps the local export in `data/STAR.csv`. Use `--source-rda path/to/STAR.rda` for an offline copy. If the verified CSV already exists, omit both options. See [STAR preparation](STAR.md). No student records are distributed here.

The full run can take hours. Allow several GB of working space and limit jobs to available CPU cores. The driver sets each BLAS library to one thread. Use [the tested versions](requirements-tested.txt) for the numerical environment used in validation. The version ranges in [requirements.txt](requirements.txt) allow other compatible installations.

Fresh paper outputs go to **`results/paper/fresh/`**. The report computes statistics from the new endpoints. It compares them with the saved observations in `comparison-to-reference.csv`, including absolute errors and differences in medians. A change in floating-point arithmetic can change an action draw and the rest of that trajectory. The timing benchmark measures the local machine. The reference report preserves the originally measured times.

## Experiment map

| Experiment | Design | Output in the paper results folder |
| --- | --- | --- |
| Stationary and switching losses | 80 actions, 30 mediators, 30 paired runs | `E_main.pdf` |
| Three dimensions and three loss schedules | 30 paired runs per setting, 30,000 rounds | `E.pdf` |
| Known random graphs | 70 stationary, 30 switching as in the main comparison | `R.pdf` |
| Matched random graphs | Both schedules on the same 30 or 70 graphs | `R30.pdf`, `R70.pdf`, `graph-comparisons.csv` |
| Adaptation | Both orientations of three complete graphs, 30 paired runs, 50,000 rounds | `A.pdf` |
| Project STAR | Five paired runs, 20,000 rounds | `STAR_log.pdf` |
| Online estimation | Six structured settings, two graph schedules, six complete-graph settings, STAR | `online-summary.csv`, `online-summary.tex` |
| All methods under known and estimated mechanisms | Known, 500 initial pairs and 2,000 initial pairs | `M.pdf`, `R70-online.pdf`, `A-online-all.pdf`, `STAR-online.pdf` |
| Fractional RV and additional paired runs | 1,000 two-action seeds and 500 additional structured seeds | `appendix/frv_summary.csv`, `appendix/confirmation_summary.csv` |
| Channel capacity and optimal-action coverage | 30 and 20 paired seeds, respectively | `appendix/capacity_summary.csv`, `appendix/coverage_summary.csv` |
| Regularization constants and computation | Analytic constants, paired timings and matched solver decisions | `appendix/constants_summary.csv`, `appendix/timing_summary.csv`, `appendix/accuracy_summary.csv` |

The rows of `summary.csv` give method-level means, medians and sample counts by panel. Read [the analysis notes](analysis/README.md) for panel keys, algorithm names and the three graph comparisons. The online table is plain LaTeX using `booktabs`.

## Coefficient pilot

The preliminary grid contains 0.7, 0.5, 1, 1.5 and 2, with one run per coefficient. The exact pilot seed and learner variant were not recorded. The [reconstruction](configs/pilot.json) uses the first stationary design (80 actions, 30 mediators), the default fractional RV estimator with τ = 0.0001, and the same seed 8201 at all five coefficients. Its output is separate from the archived evidence. The paper experiments fix c = 0.7 independently of the outcome of this reconstruction.

~~~sh
python -m replication.build_native
python scripts/pilot.py
~~~

See `results/pilot/pilot.csv`. The columns include both sampled and policy pseudo-regret. Use `--seed`, `--algorithm` or `--coefficients` to change those choices. With a single trajectory per value the ordering can be sensitive to the seed.

## Run individual studies or resume

The following commands are the components of a full run. Prepare STAR before the combined extended run.

~~~sh
python -m replication.build_native
python run_experiments.py --config configs/e1.json --jobs 4
python run_experiments.py --config configs/online.json --jobs 4
python extended/run.py --jobs 4 --compare
python reproduce.py summarize
python appendix/run.py full --jobs 4 --output results/paper/fresh/appendix
~~~

- The structured runner stores a plan in each of `results/e1/` and `results/online/`. It verifies input and implementation hashes on resume. Reissue the same command after an interruption. A local `STOP` file in the corresponding output folder requests a checkpoint. Remove that marker before resuming. Inspect `failures.csv` for failed tasks. Use a new working copy for a changed design.
- The [extended runner](extended/README.md) supports individual graph families and STAR. Its per-trial checkpoints allow the combined command to reuse completed runs. The combined command produces `results/extended/all.csv`.
- `summarize` uses complete fresh structured and extended results. It rejects missing or partial observations. Appendix simulations generate their summaries separately. See [appendix commands and estimands](appendix/README.md).
- All run outputs, local cohort exports and compiled objects stay under ignored paths. The source checksums in `MANIFEST.sha256` cover the distributed files.
