"""Regenerate every result, table and figure:  python scripts/run_all.py [--quick] [--skip-bench]

Order matters: E1 writes the tuned parameters that E3-E5 and E7 read. The runtime benchmark runs
last and alone so that it is not disturbed by the parallel experiments."""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def run(cmd, cwd=ROOT):
    t0 = time.time()
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)
    return time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    a = ap.parse_args()
    q = ["--quick"] if a.quick else []
    timings = {}
    steps = [("tests", [PY, "-m", "pytest", "-q", "tests"]),
             ("e1", [PY, "experiments/e1_main_grid.py"] + q),
             ("e2", [PY, "experiments/e2_sweeps.py"] + q),
             ("e3", [PY, "experiments/e3_mechanism.py"] + q),
             ("e4", [PY, "experiments/e4_psf_mismatch.py"] + q),
             ("e5", [PY, "experiments/e5_boundary.py"] + q),
             ("e7", [PY, "experiments/e7_psf_baseline.py"] + q),
             ("e8", [PY, "experiments/e8_lr_noise_models.py"] + q)]
    if not a.skip_bench:
        steps.append(("bench", [PY, "scripts/bench_frame.py", "--budget", "25"]
                      + (["--quick", "--repeats", "3", "--out", "results/bench_quick.json"] if a.quick else [])))
    steps.append(("assets", [PY, "experiments/make_assets.py"] + q))
    if importlib.util.find_spec("pytest") is None:
        print("pytest not installed: skipping the test step (pip install pytest)")
        steps = steps[1:]
    for name, cmd in steps:
        timings[name] = round(run(cmd), 1)
    json.dump(timings, open(os.path.join(ROOT, "results", "run_all_timings.json"), "w"), indent=2)
    print("\ntimings (s):", timings)
