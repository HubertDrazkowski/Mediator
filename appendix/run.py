"""Reproduce the two-action studies, additional paired runs and timing results."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import confirmation

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "archive"
STUDIES = ("frv", "confirmation", "capacity", "coverage", "timing")


def build(name, work):
    """Compile one driver, keeping executables and shared objects out of the sources."""
    target = work / name
    flags = ["-O3", "-std=c++17", "-pthread"]
    if name == "timing":
        defaults = "-framework Accelerate" if sys.platform == "darwin" else "-llapack -lblas"
        flags.extend(shlex.split(os.environ.get("BLAS_LIBS", defaults)))
    if name == "confirmation":
        flags.extend(["-fPIC", "-dynamiclib" if sys.platform == "darwin" else "-shared"])
        target = target.with_suffix(".so")
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    src = ROOT / "src" / (name + ".cpp")
    subprocess.run([*compiler, str(src), *flags, "-o", str(target)], check=True)
    return target


def simulate(studies, destination, jobs, smoke):
    env = os.environ.copy()
    for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[key] = "1"
    with tempfile.TemporaryDirectory() as temp:
        for name in studies:
            print("Simulating", name, flush=True)
            executable = build(name, Path(temp))
            with tempfile.TemporaryDirectory(dir=destination) as folder:
                staging = Path(folder)
                output = staging / f"{name}.csv"
                if name == "confirmation":
                    confirmation.replay(executable, output, jobs, smoke)
                else:
                    if name == "timing":
                        passes = [("timing", ["bench"]), ("accuracy", ["check"])]
                        if smoke:
                            for _, args in passes:
                                args.append("smoke")
                    elif name == "frv":
                        passes = [(name, [1 if smoke else 1000, 100000, jobs, .1, 183001, 1e-8])]
                    elif name == "coverage":
                        passes = [(name, [1 if smoke else 20, 251001, jobs, 1e-10])]
                    elif name == "capacity":
                        passes = [(name, [8201, 1 if smoke else 30, 100000, 1e-6])]
                    else:
                        raise ValueError(f"Unknown experiment {name}")
                    for stem, args in passes:
                        with (staging / f"{stem}.csv").open("w") as stream:
                            subprocess.run([str(executable), *map(str, args)], stdout=stream, env=env, check=True)
                for data in staging.glob("*.csv"):
                    data.replace(destination / data.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("report", "smoke", "full"))
    parser.add_argument("--jobs", type=int, default=2, help="Worker count for FRV, coverage and confirmation")
    parser.add_argument("--study", choices=STUDIES, help="Run a single study")
    parser.add_argument("--output", type=Path, help="Directory for CSVs and report")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    destination = (args.output or ROOT.parent / "results" / ("appendix-" + args.mode)).resolve()
    if destination == ROOT or ROOT in destination.parents:
        parser.error("Choose an output directory outside the appendix sources")
    destination.mkdir(parents=True, exist_ok=True)
    studies = [args.study] if args.study else STUDIES
    source = REFERENCE
    if args.mode != "report":
        simulate(studies, destination, args.jobs, args.mode == "smoke")
        source = destination
    from reports import summarize
    summarize(source, destination, studies, args.mode, REFERENCE)


if __name__ == "__main__":
    main()
