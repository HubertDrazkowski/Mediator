# Project STAR

The empirical benchmark uses the [STAR data in AER](https://raw.githubusercontent.com/cran/AER/master/data/STAR.rda) from Tennessee's randomized class-size study. See the [AER documentation](https://cran.r-universe.dev/AER/doc/manual.html#STAR) for field definitions. The repository excludes student-level data.

## Prepare the data

Run from the root of this repository with Python dependencies installed and base R's `Rscript` on your path. No R packages are needed.

```sh
python scripts/fetch_star.py
```

For offline preparation with a previously downloaded copy, run

```sh
python scripts/fetch_star.py --source-rda path/to/STAR.rda
```

Both commands verify the file before loading it with R. The script exports four ordered fields to `data/STAR.csv` and writes `data/STAR.provenance.json`. A previously verified CSV can be reused without network access. Keep the generated data directory private. The simulator reads the local CSV and never downloads records during a run.

| Verification | SHA-256 |
| --- | --- |
| Source RData | `9e597f8096550185acb7917e6b087a45815574b0f2a4d770222395dd85a4b7b1` |
| Normalized rows in source order | `942180c2c1891b9c566ddd7c3d8633bc16e55397048d0c9fa71b975f9f301dcb` |

If the public mirror changes, supply the matching source file through `--source-rda`. The loader in `replication/star.py` verifies the ordered rows, cohort and quartiles.

## Check the cohort

Of 11,598 source records, 6,325 have observed kindergarten class type. The three actions are regular, regular with an aide, and small. For the 5,786 complete kindergarten reading and mathematics scores, we compute their within-student mean and determine pooled quartile cutpoints of 435, 457.5 and 482 before filtering on first-grade outcomes. Ties enter the upper bin. A missing kindergarten mean defines a fifth mediator.

After retaining students with both first-grade scores, the action counts are 1,456, 1,503 and 1,339. These 4,298 records include 299 missing kindergarten means. Loss equals one minus the empirical midrank CDF of the first-grade mean, evaluated against the 3,999 students with both means. The mean action losses are approximately 0.51799, 0.52712 and 0.45995.

Each round draws one whole record with replacement from the selected action. Regret uses the empirical action means. The estimated variants observe only action–mediator pairs during initialization. All conditions use five paired seeds, 27001–27005, and 20,000 evaluation rounds.
