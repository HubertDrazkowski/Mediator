"""Reconstruct the stationary coefficient pilot with one common seed per grid point."""
import argparse
import math
import os
from pathlib import Path
import sys
import tempfile

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from replication.configuration import load_config
from replication.io import read_json, write_csv
from replication.runner import prepare, run_one


def run(settings, smoke=False):
    """Reuse the stationary paper learner without consulting the reference endpoints."""
    cfg = load_config("configs/e1.json")
    method = settings["algorithm"]
    seed = settings["seed"]
    horizon = 200 if smoke else int(settings["horizon"])
    if method not in ("frv_0.0001", "frv_0.1", "smooth_0.0001", "smooth_0.1"):
        raise ValueError("Choose one CTsallis-INF variant from the paper")
    if type(seed) is not int or seed < 0 or horizon <= 0:
        raise ValueError("Invalid pilot seed or horizon")
    grid = list(settings["coefficients"])
    if not grid or len(set(grid)) != len(grid) or any(c <= 0 or not math.isfinite(c) for c in grid):
        raise ValueError("Supply unique, finite, positive values of c")
    cfg.update(seeds=[seed], dimensions=[settings["dimensions"]], modes=["stationary"],
               horizon=horizon, checkpoints=[horizon], algorithms=[method], jobs=1)
    target = ROOT / "results" / ("pilot-smoke" if smoke else "pilot")
    target.mkdir(exist_ok=True, parents=True)
    records = []
    for c in grid:
        cfg["algorithm_overrides"] = {method: {"c": float(c)}}
        with tempfile.TemporaryDirectory(dir=target) as folder:
            cfg["output"] = Path(folder).relative_to(ROOT).as_posix()
            out = prepare(cfg)
            task, = read_json(out / "manifest.json")["tasks"]
            if task["seed"] != seed or task["spec"]["c"] != float(c):
                raise ValueError("Pilot plan does not match the requested coefficient and seed")
            status = run_one(task, out)
            record = read_json(out / "raw" / (task["task_id"] + ".json"))
            if status != "ok" or record["stopped_round"] != horizon:
                raise RuntimeError(record.get("reason", "Incomplete pilot trajectory"))
            a, z = settings["dimensions"]
            records.append(dict(c=c, algorithm=method, seed=seed, actions=a, mediators=z,
                                horizon=horizon, mode="stationary", regret=record["final_regret"],
                                policy_regret=record["final_policy_regret"]))
            print(f"c={c}, sampled pseudo-regret={record['final_regret']:.6g}")
    write_csv(target / "pilot.csv", records)
    print("Wrote", (target / "pilot.csv").relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="200 rounds per value")
    parser.add_argument("--coefficients", nargs="+", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--algorithm")
    args = parser.parse_args()
    settings = read_json(ROOT / "configs" / "pilot.json")
    for option in ("coefficients", "seed", "algorithm"):
        if getattr(args, option) is not None:
            settings[option] = getattr(args, option)
    run(settings, args.smoke)

