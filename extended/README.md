# Additional online experiments

Run these commands from the repository root. The full command executes all methods with the paper's horizons and seeds. Prepare STAR as described in [STAR.md](../STAR.md) first.

```sh
python extended/run.py --smoke
python extended/run.py --smoke --study star
python extended/run.py --jobs 4 --compare
```

The first smoke check runs 200 rounds for a matched pair of random graph schedules and both orientations of the smallest complete graph. It needs no external data. The second runs one STAR seed over 200 rounds. Smoke outputs go to `results/extended-smoke/`.

Use `--study random`, `--study transpose`, `--study star` or `--study synthetic` to run a subset. Subsets produce `results/extended/<study>.csv`. The default full study combines all trials in `results/extended/all.csv` for the main analysis. A completed trial contains the known and estimated comparisons on one environment and seed. The driver reuses completed trials in `results/extended/trials/`, so rerunning an interrupted job repeats only unfinished trials. Add `--fresh` after changing any part of the simulator. Avoid concurrent invocations over the same trial directory.

The C++17 loops compile locally under `build/extended/`. The build uses CBLAS and LP64 LAPACK on Linux, and Accelerate on macOS, together with the Python development headers and the NumPy wheel's headers and static libraries. The compiler defaults to `c++`. Use `CXX`, `CXXFLAGS` and `BLAS_LIBS` to point to a different toolchain.

## Design

| Study | Scenarios | Trajectory seeds | Rounds |
| --- | --- | --- | ---: |
| random | 70 graphs, each under stationary and deterministic switching losses | 8201 | 30,000 |
| transpose | Both complete-graph orientations at 8, 12 and 16 vertices | 10401–10430 | 50,000 |
| star | Whole-record sampling within the chosen class type | 27001–27005 | 20,000 |

The runner generates each random graph using the original 50-graph and 20-graph batches. Both schedules on a graph share the same random draws and initial sample. All methods with the same environment and seed use the same calibration pairs. The first 500 pairs of the 2,000-pair sample form the smaller sample. Initial actions are uniform. The initial data contain no losses. Counts through the last completed round determine the smoothed mechanism for action choice and loss estimation. PE switches designs at phase boundaries.

The stored field `n` equals 0 for known mechanisms and 500 or 2000 for the two online conditions. The simulation includes 325 environment and seed combinations, 14 methods and three conditions, producing 13,650 rows. CUCB2 has 320 inapplicable entries on sparse known mechanisms. The online version uses a positive smoothed matrix. Classical Tsallis-INF ignores the mechanism and shares one realized regret across all three conditions. The random-graph `value` field divides cumulative pseudo-regret by expected uniform-play regret for that graph. For the other studies, `value` equals cumulative pseudo-regret.

The executable reconstructs all draws from seeds. Only `--compare` reads the recorded results in `data/extended.csv`. It checks the full design, compares cumulative pseudo-regrets to an absolute tolerance of 1e-7 and writes a CSV of differences next to the newly simulated results. The fixed and online implementations retain the summation orders of their respective runs. Floating-point differences between libraries and architectures can change sampled paths. The comparison never replaces new observations with archived values.

