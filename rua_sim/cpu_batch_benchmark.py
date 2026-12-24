"""Fair CPU-parallel MuJoCo batch benchmark for comparison with MJWarp."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
from mujoco.batch import Batch

from .gpu_benchmark import _warp_xml


def _run(model: mj.MjModel, controls: np.ndarray, nworld: int, steps: int, nthread: int):
    batch = Batch(model, nsim=nworld, nthread=nthread, persistent=True)
    batch.bind("ctrl")[:] = np.broadcast_to(controls, (nworld, model.nu))
    for _ in range(20):
        batch.step(nstep=1)
    start = perf_counter()
    for _ in range(steps):
        batch.step(nstep=1)
    elapsed = perf_counter() - start
    return elapsed


def benchmark(
    steps: int = 1000,
    distractors: int = 12,
    batches: tuple[int, ...] = (1, 8, 32, 128, 512),
    threads: tuple[int, ...] = (1, 4, 12),
    repeats: int = 3,
):
    if steps < 1 or repeats < 1 or not batches or not threads:
        raise ValueError("steps, repeats, batches and threads must be positive")
    model = mj.MjModel.from_xml_string(_warp_xml(distractors))
    controls = np.linspace(-0.05, 0.05, model.nu, dtype=np.float64)
    rows = []
    for nthread in threads:
        for nworld in batches:
            elapsed = [
                _run(model, controls, int(nworld), steps, int(nthread))
                for _ in range(repeats)
            ]
            median = float(np.median(elapsed))
            rows.append(
                {
                    "nthread": int(nthread),
                    "nworld": int(nworld),
                    "steps": int(steps),
                    "elapsed_s": median,
                    "world_steps_per_s": float(nworld * steps / median),
                    "samples": int(repeats),
                }
            )
    return {
        "success": True,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mujoco": mj.__version__,
        "model": {
            "nq": model.nq,
            "nv": model.nv,
            "nu": model.nu,
            "ngeom": model.ngeom,
            "nbody": model.nbody,
            "distractors": int(distractors),
            "sleep": False,
        },
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "cpu_count": os.cpu_count(),
        "cpu_available_threads": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        "batches": rows,
        "timing": "MuJoCo Batch persistent CPU threads, 20-step warmup, median wall time",
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--distractors", type=int, default=12)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128, 512])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 12])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    options = vars(args).copy()
    options.pop("output", None)
    result = benchmark(**options)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
