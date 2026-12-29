"""Assemble the manuscript outputs, keeping new simulations separate from reference data."""
from collections import defaultdict
import csv
import math
from pathlib import Path
import numpy as np

from .table import render
from .methods import DIMS, GUIDE, MODES, na, order, tag

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FITS_N = (0, 500, 2000)
GRAPH = ("random_stationary", "random_deterministic_baseline_switching")
COMPLETE = [f"transpose_{side}_n{v}" for side in ("vertex", "edge") for v in (8, 12, 16)]
EXTRA = [*GRAPH, *COMPLETE, "star_stationary"]
BASE = "Tsallis-INF"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def e1_endpoints(results):
    """Select the final checkpoint of every structured run. Never use a partial run."""
    for experiment in ("e1", "online"):
        path = results / experiment / "results.csv"
        for row in read(path):
            if int(row["checkpoint"]) != 30000:
                continue
            if row["status"] != "ok" or int(row["stopped_round"]) != 30000:
                raise ValueError(f"Incomplete or failed trajectory in {path.name}: {row['task_id']}")
            panel = "_".join([experiment, row["n_actions"], row["n_contexts"],
                              row["mode"], row["mechanism_mode"]])
            regret = row["cumulative_pseudo_regret"]
            yield dict(panel=panel, scenario_id=row["scenario_id"], seed=row["seed"],
                       horizon=30000, algorithm=row["algorithm"], n=row["calibration_n"],
                       regret=regret, normalizer=1, value=regret)


def design():
    """Panel ID -> (initial pairs, horizon, algorithms, seed set, number of units)."""
    design = {}
    seeds = set(range(8201, 8231))
    for i in range(len(DIMS)):
        for j in range(len(MODES)):
            p = tag(i, j)
            design[p] = (0, 30000, order(p), seeds, 30)
            if j < 2:
                for k, n in enumerate(FITS_N):
                    p = tag(i, j, k)
                    design[p] = (n, 30000, order(p), seeds, 30)
    for p in EXTRA:
        if p in GRAPH:
            horizon, group, units = 30000, {8201}, 70
        elif p in COMPLETE:
            horizon, group, units = 50000, set(range(10401, 10431)), 30
        else:
            horizon, group, units = 20000, set(range(27001, 27006)), 5
        for n in FITS_N:
            design[f"{p}__fit{n}"] = (n, horizon, order("online_"), group, units)
    return design


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table_groups():
    for j in range(2):
        for i, (a, z) in enumerate(DIMS):
            yield f"{a}x{z}_{MODES[j]}", [tag(i, j, k) for k in range(3)]
    for p in EXTRA:
        yield p, [f"{p}__fit{n}" for n in FITS_N]


class Study:
    """One validated endpoint per (panel, method, scenario, replicate)."""
    def __init__(self, rows):
        self.raw = defaultdict(dict)
        self.plan = design()
        normalizers = {}
        for r in rows:
            panel, algo, n = r["panel"], r["algorithm"], int(r["n"])
            if panel in EXTRA:
                panel += f"__fit{n}"
            require(panel in self.plan, f"Unexpected panel {panel}")
            count, horizon, algorithms, seeds, _ = self.plan[panel]
            seed = int(r["seed"])
            require(n == count and int(r["horizon"]) == horizon and seed in seeds
                    and algo in algorithms, f"Unexpected run in {panel} for {algo} seed {seed}")
            identity = (seed, r["scenario_id"].removesuffix("__switching"))
            group = self.raw[panel, algo]
            require(identity not in group, f"Duplicate: {panel} {algo} {identity}")
            den = float(r["normalizer"])
            require(math.isfinite(den) and den > 0, "Invalid normalizer")
            if panel.startswith("random_"):
                ref = normalizers.setdefault(identity, den)
                require(math.isclose(den, ref, rel_tol=1e-8), "Unmatched graph normalizers")
            else:
                require(den == 1, "Only random graphs are normalized")
            if na(panel, algo):
                require(not r["regret"] and not r["value"], "Expected inapplicable CUCB2")
                group[identity] = None
                continue
            value = float(r["regret"]) / den
            require(math.isfinite(value) and value >= 0 and
                    math.isclose(value, float(r["value"]), abs_tol=1e-10),
                    f"Invalid endpoint: {panel} {algo} {identity}")
            group[identity] = value
        for p, (_, _, algorithms, seeds, units) in self.plan.items():
            group = self.raw[p, GUIDE]
            require(len(group) == units and {k[0] for k in group} == seeds,
                    f"Expected {units} complete runs for {p}, found {len(group)}")
            for a in algorithms:
                require(self.raw[p, a].keys() == group.keys(), f"Unpaired: {p} {a}")
        for setting, panels in table_groups():
            for p in panels[1:]:
                require(self.raw[p, GUIDE].keys() == self.raw[panels[0], GUIDE].keys(),
                        f"Different units across sample sizes: {setting}")
        require(len(normalizers) == 70, "Both schedules must use the same 70 graph IDs")
        for p in EXTRA:
            for a in order(p):
                self.raw[p, a] = self.raw[f"{p}__fit0", a]
        self.references = {p: float(np.median(self.get(p, GUIDE))) for p, a in self.raw if a == GUIDE}

    def get(self, panel, algorithm):
        pairs = self.raw[panel, algorithm]
        return np.array([v for _, v in sorted(pairs.items()) if v is not None])

    def summary(self):
        results = []
        for p, (n, horizon, algorithms, _, _) in self.plan.items():
            for a in algorithms:
                x = self.get(p, a)
                results.append(dict(panel=p, initial_pairs=n or "known", horizon=horizon,
                                    algorithm=a, units=len(x), normalized=int(p.startswith("random_")),
                                    mean=float(x.mean()) if len(x) else "",
                                    median=float(np.median(x)) if len(x) else ""))
        return results

    def reductions(self):
        rows = []
        for i, (name, panels) in enumerate(table_groups(), 1):
            row = dict(row=i, setting=name)
            for column, panel in zip(("known", "500", "2000"), panels):
                baseline = float(np.median(self.get(panel, BASE)))
                require(baseline > 0, "Reduction is undefined for zero median baseline")
                row[column] = f"{100 * (1 - self.references[panel] / baseline):.1f}"
            rows.append(row)
        return rows


class GraphView:
    """The paper uses the 30-graph subset for some known-M comparisons only."""
    def __init__(self, study, sizes):
        self.study = study
        self.sizes = dict(zip(GRAPH, sizes))
        self.subset = set((DATA / "switching-30.txt").read_text().splitlines())
        require(len(self.subset) == 30 and self.subset <= {k[1] for k in study.raw[GRAPH[0], GUIDE]},
                "Unexpected 30-graph selection")
        self.references = {p: float(np.median(self.get(p, GUIDE))) for p in GRAPH}

    def get(self, panel, algorithm):
        pairs = self.study.raw[panel, algorithm]
        return np.array([v for (_, sid), v in sorted(pairs.items()) if v is not None and
                         (self.sizes[panel] == 70 or sid in self.subset)])


def graph_results(study, out, plot):
    results = []
    for name, sizes in [("R", (70, 30)), ("R30", (30, 30)), ("R70", (70, 70))]:
        view = GraphView(study, sizes)
        for p, size in zip(GRAPH, sizes):
            for a in order(p):
                v = view.get(p, a)
                if len(v):
                    require(len(v) == size, "Incorrect graph count")
                    results.append(dict(figure=name, panel=p, graphs=size, algorithm=a,
                                        median=float(np.median(v)), mean=float(np.mean(v))))
        if plot:
            from .figures import Plot
            Plot(view, out).pair(random=True, name=name)
    write(out / "graph-comparisons.csv", results)


def compare(study, out):
    """Report numerical differences for every method, not just the highlighted estimates."""
    reference = Study([*read(DATA / "e1.csv"), *read(DATA / "extended.csv")])
    comparison = []
    for p, (_, _, algorithms, _, _) in study.plan.items():
        for a in algorithms:
            x = study.raw[p, a]
            y = reference.raw[p, a]
            require(x.keys() == y.keys(), f"Unmatched run IDs for {p}, {a}")
            if na(p, a):
                continue
            errors = np.array([abs(x[i]-y[i]) for i in x])
            comparison.append(dict(panel=p, algorithm=a, units=len(x),
                                   within_1e_7=int((errors <= 1e-7).sum()),
                                   max_absolute_error=float(max(errors)),
                                   median_difference=float(np.median(list(x.values())) -
                                                           np.median(list(y.values())))))
    write(out / "comparison-to-reference.csv", comparison)
    print("Endpoints within 1e-7 of reference:",
          sum(r["within_1e_7"] for r in comparison), "of", sum(r["units"] for r in comparison))


def report(out, fresh=False, plot=True):
    out.mkdir(parents=True, exist_ok=True)
    if fresh:
        results = ROOT / "results"
        base = list(e1_endpoints(results))
        extra = list(read(results / "extended" / "all.csv"))
    else:
        base, extra = list(read(DATA / "e1.csv")), list(read(DATA / "extended.csv"))
    require((len(base), len(extra)) == (11070, 13650),
            f"Need 11,070 structured and 13,650 extended records. Found {len(base)} and {len(extra)}")
    study = Study(base + extra)
    write(out / "summary.csv", study.summary())
    rows = study.reductions()
    write(out / "online-summary.csv", rows)
    (out / "online-summary.tex").write_text(render(rows), encoding="utf-8")
    expected = list(read(DATA / "reductions.csv"))
    require(len(expected) == 15, "Invalid manuscript table")
    matches = sum(r[col] == e[col] for r, e in zip(rows, expected) for col in ("known","500","2000"))
    print(f"Online table: {matches}/45 printed cells match the manuscript.")
    if fresh:
        write(out / "e1.csv", base)
        compare(study, out)
    else:
        require(matches == 45, "Archived reductions disagree with the manuscript")
    graph_results(study, out, plot)
    if plot:
        from .figures import Plot
        from . import online
        charts = Plot(study, out)
        charts.pair()
        charts.matrix()
        charts.transposed(False)
        charts.empirical()
        charts.fitted()
        online.random_graphs(study, out)
        online.adaptive(study, out)
        online.star(study, out)
    return study

