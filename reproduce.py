"""Reproduce the paper from recorded endpoints or by rerunning the learners."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PAPER = RESULTS / "paper"
for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "build" / "matplotlib"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True


def run(*arguments):
    print(">", "python", *arguments, flush=True)
    subprocess.run([sys.executable, "-B", *map(str, arguments)], cwd=ROOT, check=True)


def verify():
    manifest = ROOT / "MANIFEST.sha256"
    files = manifest.read_text(encoding="utf-8").splitlines()
    for line in files:
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or changed release file: {name}")
    print(f"Verified {len(files)} release files.")


def report(fresh, plot):
    from analysis.report import report as summarize
    path = PAPER / ("fresh" if fresh else "reference")
    summarize(path, fresh=fresh, plot=plot)
    print("Wrote", path.relative_to(ROOT), flush=True)


def check_tasks(study, smoke):
    dirname = ("smoke_" if smoke else "") + study
    folder = RESULTS / dirname
    horizon = 200 if smoke else 30000
    with (folder / "results.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["checkpoint"]) == horizon]
    expected = {"e1": 39, "online": 84} if smoke else {"e1": 3510, "online": 7560}
    bad = [r["task_id"] for r in rows if r["status"] != "ok"
           or int(r["stopped_round"]) != horizon or not r["cumulative_pseudo_regret"]]
    if bad or len(rows) != expected[study]:
        raise SystemExit(f"Incomplete {study} run. Inspect {dirname}/failures.csv and raw/ "
                         f"({len(rows)} rows, {len(bad)} incomplete).")


def check_extended(star=False):
    """Check that the requested methods ran at the smoke horizon."""
    path = RESULTS / "extended-smoke" / ("star.csv" if star else "all.csv")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    panels = {r["panel"] for r in rows}
    expected = {"star_stationary"} if star else {
        "transpose_vertex_n8", "transpose_edge_n8", "random_stationary",
        "random_deterministic_baseline_switching",
    }
    cells = {(r["panel"], r["algorithm"], r["n"]) for r in rows}
    available = sum(bool(r["regret"]) for r in rows)
    if (panels != expected or len(rows) != len(expected)*42 or len(cells) != len(rows)
            or available != (42 if star else 164) or any(r["horizon"] != "200" for r in rows)):
        raise SystemExit(f"Incomplete smoke results in {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "report", "smoke", "full", "summarize"],
                        help="Check files, analyze saved runs, test solvers, rerun all, or replot completed runs")
    parser.add_argument("--jobs", type=int, default=2, help="Worker count for simulations")
    parser.add_argument("--no-plots", action="store_true", help="Skip paper PDF rendering")
    star = parser.add_mutually_exclusive_group()
    star.add_argument("--source-rda", type=Path, help="Prepare STAR from a local verified AER file")
    star.add_argument("--fetch-star", action="store_true", help="Prepare STAR from the public AER source")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if (args.fetch_star or args.source_rda) and args.command not in ("full", "smoke"):
        parser.error("STAR preparation is only relevant for simulation")
    if args.command == "verify":
        verify()
        return
    if args.command == "report":
        report(False, not args.no_plots)
        run("appendix/run.py", "report", "--output", "results/paper/reference/appendix")
        return
    if args.command == "summarize":
        report(True, not args.no_plots)
        return
    smoke = args.command == "smoke"
    if args.source_rda:
        run("scripts/fetch_star.py", "--source-rda", args.source_rda.resolve())
    elif args.fetch_star:
        run("scripts/fetch_star.py")
    has_star = (ROOT / "data" / "STAR.csv").is_file()
    if not smoke and not has_star:
        parser.error("For a full run, add --fetch-star or --source-rda PATH, or prepare data/STAR.csv first.")
    if has_star:
        run("scripts/fetch_star.py")  # validates the existing export without accessing the network
    run("-m", "replication.build_native")
    flags = ["--jobs", str(args.jobs)] + (["--smoke"] if smoke else [])
    run("scripts/pilot.py", *(["--smoke"] if smoke else []))
    for name in ("e1", "online"):
        run("run_experiments.py", "--config", f"configs/{name}.json", *flags)
        check_tasks(name, smoke)
    run("extended/run.py", *flags)
    if smoke:
        check_extended()
    if smoke and has_star:
        run("extended/run.py", *flags, "--study", "star")
        check_extended(star=True)
    if not smoke:
        report(True, not args.no_plots)
    appendix = "results/appendix-smoke" if smoke else "results/paper/fresh/appendix"
    run("appendix/run.py", args.command, "--jobs", args.jobs, "--output", appendix)
    if smoke:
        print("Smoke checks passed." if has_star else
              "Synthetic smoke checks passed. STAR was skipped because no cohort was supplied.")


if __name__ == "__main__":
    main()

