"""CPU and optional RGB-D benchmark for v0.2 Panda rollouts."""

from __future__ import annotations

import platform
from concurrent.futures import as_completed
from pathlib import Path
from time import perf_counter_ns

import mujoco as mj
import numpy as np

from .panda_env import PandaWorkcell, panda_pick_and_place
from .panda_scene import PandaConfig, compile_model
from .pool import PandaRolloutPool


def stats(values):
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples": len(values),
    }


def timed(fn, repeats=1):
    values = []
    for _ in range(repeats):
        start = perf_counter_ns()
        fn()
        values.append((perf_counter_ns() - start) / 1e6)
    return stats(values)


def episode(env, seed=0, observe=False, mode="layered"):
    env.reset(seed)
    for action in panda_pick_and_place(env):
        env.execute(action)
        if observe:
            env.observe("front", width=384, height=288, mode=mode)
    if not env.metrics()["success"]:
        raise AssertionError(f"Panda episode failed with seed {seed}")


def benchmark(repeats=15, trials=16, workers=4, distractors=12):
    cfg = PandaConfig(distractors=distractors)
    env = PandaWorkcell(cfg)
    reference = PandaWorkcell(
        PandaConfig(distractors=distractors, sleep=False), reference=True
    )
    result = {
        "platform": platform.system() + " / " + platform.machine(),
        "python": platform.python_version(),
        "mujoco": mj.__version__,
        "nq": env.model.nq,
        "nv": env.model.nv,
        "ngeom": env.model.ngeom,
        "distractors": distractors,
        "timestep_s": env.model.opt.timestep,
    }
    with __import__("tempfile").TemporaryDirectory() as directory:
        cache = Path(directory)
        compile_model(cfg, cache)
        result["load"] = {
            "compile_xml": timed(lambda: compile_model(cfg), repeats),
            "load_mjb": timed(lambda: compile_model(cfg, cache), repeats),
            "new_data": timed(lambda: mj.MjData(env.model), repeats),
            "new_workcell": timed(lambda: PandaWorkcell(cfg), repeats),
            "reset": timed(lambda: env.reset(0), repeats),
            "snapshot_restore": timed(lambda: env.restore(env.snapshot()), repeats),
        }
    for seed in range(trials):
        env.reset(seed)
        reference.reset(seed)
        for action in panda_pick_and_place(env):
            env.execute(action)
            reference.execute(action)
            np.testing.assert_allclose(
                env.data.qpos, reference.data.qpos, atol=5e-5, rtol=0
            )
        if not env.metrics()["success"] or not reference.metrics()["success"]:
            raise AssertionError("Panda reference trial failed")
    result["quality"] = {
        "trials": trials,
        "successes": trials,
        "max_goal_distance_mm": float(env.metrics()["distance"] * 1000),
    }
    cases = {"reference_awake_python": reference, "sleep_native": env}
    times = {key: [] for key in cases}
    for seed in range(repeats):
        for key, world in cases.items():
            times[key].append(
                timed(lambda world=world, seed=seed: episode(world, seed))["median_ms"]
            )
    result["physics_episode"] = {key: stats(values) for key, values in times.items()}
    result["physics_episode"]["speedup"] = float(
        np.median(times["reference_awake_python"]) / np.median(times["sleep_native"])
    )
    jobs = max(8, workers * 4)
    result["pool"] = {"jobs": jobs}
    for count in sorted({1, workers}):
        with PandaRolloutPool(count, cfg) as pool:

            def run_group():
                futures = [pool.submit(i) for i in range(jobs)]
                if not all(f.result()["success"] for f in as_completed(futures)):
                    raise AssertionError("Panda pool task failed")

            run_group()
            duration = timed(run_group, 5)
            result["pool"][str(count)] = {
                **duration,
                "episodes_per_second": 1000 * jobs / duration["median_ms"],
            }
    return result


def benchmark_rgb(repeats=15):
    with PandaWorkcell() as env:
        result = {
            "resolution": [384, 288],
            "mujoco": mj.__version__,
            "first": timed(lambda: env.observe("front")),
        }
        for mode in ("flat", "layered", "full"):
            result[mode] = timed(
                lambda mode=mode: env.observe("front", mode=mode), repeats
            )
        result["episode"] = timed(lambda: episode(env, 0, True, "layered"), repeats)
        result["success"] = env.metrics()["success"]
        return result
