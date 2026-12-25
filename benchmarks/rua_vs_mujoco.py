"""Same-task, same-thread comparison of the MuJoCo reference path and RUA-Sim."""

from __future__ import annotations

import argparse
import json
import os
import platform
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

import mujoco as mj
import numpy as np

from rua_sim.panda_env import PandaWorkcell, panda_pick_and_place
from rua_sim.panda_scene import PandaConfig
from rua_sim.pool import quota_workers, worker_affinity_initializer


MODES = {
    # Unoptimized MuJoCo reference path. It uses the same task API and model,
    # but disables sleep and calls mj_step once for every 2 ms step.
    "mujoco_original": {"sleep": False, "reference": True},
    # Isolates Python per-step launch overhead from the sleep optimization.
    "mujoco_native_no_sleep": {"sleep": False, "reference": False},
    # RUA-Sim CPU path. It enables sleep and native multi-step stepping.
    "rua_sim_cpu": {"sleep": True, "reference": False},
}


def _run_group(
    config: PandaConfig,
    mode: str,
    workers: int,
    seeds: list[int],
    *,
    pin_workers=False,
):
    options = MODES[mode]
    local = threading.local()

    def run(seed: int):
        if not hasattr(local, "env"):
            local.env = PandaWorkcell(config, reference=options["reference"])
        env = local.env
        env.reset(seed)
        for action in panda_pick_and_place(env):
            env.execute(action, return_state=False)
        metrics = env.metrics()
        return bool(metrics["success"]), float(metrics["reward"])

    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix=f"{mode}-{workers}",
        initializer=worker_affinity_initializer(workers) if pin_workers else None,
    ) as pool:
        # Warm up model/data creation and the worker pool before timing.
        warmup = [pool.submit(run, 100000 + index) for index in range(workers)]
        for future in warmup:
            future.result()
        start = perf_counter()
        futures = [pool.submit(run, seed) for seed in seeds]
        results = [future.result() for future in futures]
        elapsed = perf_counter() - start
    successes = sum(success for success, _ in results)
    return {
        "episodes": len(seeds),
        "successes": successes,
        "reward_mean": float(np.mean([reward for _, reward in results])),
        "elapsed_s": float(elapsed),
        "episodes_per_s": float(len(seeds) / elapsed),
    }


def benchmark(
    workers: tuple[int, ...] = (1, 4, 12),
    episodes_per_worker: int = 8,
    repeats: int = 5,
    distractors: int = 12,
    pin_workers: bool = False,
):
    if any(worker < 1 for worker in workers) or episodes_per_worker < 1 or repeats < 1:
        raise ValueError("workers, episodes_per_worker and repeats must be positive")
    config = PandaConfig(distractors=distractors, sleep=True)
    rows = []
    for worker_count in workers:
        seeds = list(range(worker_count * episodes_per_worker))
        for mode, options in MODES.items():
            run_rows = []
            for repeat in range(repeats):
                # Keep the task distribution identical across all modes.
                run_rows.append(
                    _run_group(
                        PandaConfig(distractors=distractors, sleep=options["sleep"]),
                        mode,
                        worker_count,
                        [seed + repeat * len(seeds) for seed in seeds],
                        pin_workers=pin_workers,
                    )
                )
            rows.append(
                {
                    "mode": mode,
                    "workers": worker_count,
                    "episodes": len(seeds),
                    "successes": [row["successes"] for row in run_rows],
                    "elapsed_s_median": float(median(row["elapsed_s"] for row in run_rows)),
                    "episodes_per_s_median": float(
                        median(row["episodes_per_s"] for row in run_rows)
                    ),
                    "reward_mean": float(median(row["reward_mean"] for row in run_rows)),
                    "repeats": repeats,
                }
            )
    return {
        "success": all(all(value == row["episodes"] for value in row["successes"]) for row in rows),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mujoco": mj.__version__,
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "cpu_available_threads": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        "cpu_quota_workers": quota_workers(),
        "task": {
            "name": "Panda pick-and-place",
            "distractors": distractors,
            "timestep_s": 0.002,
            "same_actions": True,
            "same_model_geometry": True,
        },
        "modes": MODES,
        "rows": rows,
        "interpretation": {
            "mujoco_original": "unoptimized reference path with one mj_step call per 2 ms step",
            "mujoco_native_no_sleep": "native nstep without sleep, isolates Python launch overhead",
            "rua_sim_cpu": "sleep plus native nstep, the main same-resource RUA-Sim comparison",
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 12])
    parser.add_argument("--episodes-per-worker", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--distractors", type=int, default=12)
    parser.add_argument(
        "--pin-workers",
        action="store_true",
        help="pin workers only when the container exposes a dedicated CPU set",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    options = vars(args).copy()
    output = options.pop("output")
    result = benchmark(**options)
    text = json.dumps(result, indent=2, allow_nan=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)
