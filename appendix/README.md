# Appendix experiments

Run these commands from the repository root.

```sh
python appendix/run.py report
python appendix/run.py smoke
python appendix/run.py full --jobs 3
```

| Command | Work | Default output |
| --- | --- | --- |
| `report` | Read the six CSVs in `archive/` and recompute the paper summaries | `results/appendix-report/` |
| `smoke` | Compile every driver and run one seed per setting, with shorter timing trials | `results/appendix-smoke/` |
| `full` | Recreate the experiments and compute summaries from the fresh runs | `results/appendix-full/` |

Each command writes `appendix.txt` and machine-readable `*_summary.csv` files. Choose a different folder with `--output DIR`. To select one study use `--study frv`, `--study confirmation`, `--study capacity`, `--study coverage` or `--study timing`. Repeating a command replaces the corresponding generated files. Use separate folders for different modes.

Python and NumPy suffice for `report`. The two simulation modes also use a C++17 compiler with POSIX threads, selected by `CXX` (default `c++`). Only the timing study requires BLAS, CBLAS and LP64 LAPACK. Its default linker options are `-framework Accelerate` on macOS and `-llapack -lblas` on Linux. For installations with OpenBLAS, set `BLAS_LIBS="-lopenblas"` as needed. Temporary directories must allow executable files. All simulation inputs are generated locally. The `--jobs` setting controls independent trials in the FRV, coverage and confirmation studies. The timing benchmark runs serially with one BLAS thread.

## What each study measures

| Study | Seed IDs, inclusive | Horizon | Outputs |
| --- | --- | ---: | --- |
| `frv` | 183001–184000 | 100,000 | Two-action RV and FRV, paired bootstrap intervals and late cutoff frequencies |
| `confirmation` | 94001–94500 | 30,000 | Extra paired runs on the 80-action, 30-mediator stationary and switching problems |
| `capacity` | 8201–8230 | 100,000 | Five channel parameters and nine algorithm settings, paired difference at s = 0.02 |
| `coverage` | 251001–251020 | 100,000 | Twelve instances, five methods and eight checkpoints per path, including the two reported horizons |
| `timing` | 10301–10310 | 30,000 | Microseconds per round and a separate matched-history check in `accuracy.csv` |

- **Fractional RV.** Within each coverage regime and smoothing parameter, bootstrap with replacement over the 1,000 whole RV/FRV pairs. The analysis uses 30,000 replicates with NumPy seed 7443 and percentile limits at 2.5% and 97.5%. Differences use RV minus FRV. The late cutoff frequency uses the change in the cumulative count of rounds below the threshold between rounds 10,000 and 100,000.
- **Additional paired runs.** Each seed and loss schedule determines one PCG64 stream, shared across the two smoothing parameters and both estimators. In the CSV, `hard` is threshold RV and `fractional` is FRV. The relative reduction uses the two unrounded sampled-action means. The extra 500 seeds exclude the original 30.
- **Capacity.** The EXP and EXP-A columns with suffix `_upper` use the upper bound 1. The adjacent columns use the exact capacity s². The paired interval uses a Student quantile with 29 degrees of freedom. Sampled regret equals the count of suboptimal actions times 0.1s. The report recovers the integer counts before averaging to keep rounding accurate at decimal ties.
- **Coverage.** The table uses `policy_regret`, the cumulative probability of the second action weighted by its gap. The standard error uses the sample standard deviation over 20 seeds divided by the square root of 20. Both checkpoints come from the same trajectory. The summary records all five variants and their mean increases since round 10,000.
- **Timing.** The benchmark rotates five methods, uses 1,000 warm-up rounds and measures ten paired trials for each mechanism. The reported medians exclude random number generation and solver construction. In the separate check, both FRV solvers receive the same cumulative scores at each round of the reduced solver's trajectory. The full check covers 600,000 decisions. Wall-clock timings vary with system load and hardware.

The calibration paragraph reports a fixed coefficient of 0.7 and smoothing parameters of 0.0001 and 0.1. The package evaluates the numerical constants for both values of the complexity indicator in `constants_summary.csv`. The single-run coefficient pilot can be reconstructed with `python scripts/pilot.py`. The [configuration](../configs/pilot.json) contains the five coefficients. The original seed and exact learner variant were not recorded. See the [pilot notes](../README.md#coefficient-pilot) for the assumptions used in this reconstruction.

## Verification

The full and smoke simulations compute policies without using archived outcomes. If reference files are present, the report also lists the number and maximum size of endpoint discrepancies above an absolute tolerance of 1e-7. The one-seed smoke run checks the implementation and omits uncertainty intervals. It uses 1,000 measured rounds per timing run and checks 2,000 matched decisions in total.

On the reference platform, the full simulation reproduced the archived FRV, confirmation, capacity, coverage and matched-history accuracy CSVs exactly. The maximum policy total variation distance was about 4.49 × 10⁻⁶. The archived timing CSV supplies the published timing values. Floating-point differences across compilers, BLAS libraries and processors can alter an action draw and the rest of a sampled trajectory.
