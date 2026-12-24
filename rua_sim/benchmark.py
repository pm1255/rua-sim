"""Measure startup separately from steady state. No GUI or policy model."""

from __future__ import annotations

import platform
import subprocess
import sys
import tempfile
from concurrent.futures import as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import mujoco as mj
import numpy as np

from .env import Workcell, pick_and_place, settled
from .pool import RolloutPool
from .scene import SceneConfig, compile_model


def summary(values):
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples": len(values),
    }


def timed(fn, repeats=1):
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        fn()
        times.append((perf_counter_ns() - start) / 1e6)
    return summary(times)


def startup(cfg):
    source = (
        """
from time import perf_counter_ns as clock
start = clock()
from rua_sim import Workcell, SceneConfig
imported = clock()
env = Workcell(%r)
ready = clock()
print((imported-start)/1e6, (ready-imported)/1e6)
"""
        % cfg
    )
    samples = []
    for _ in range(5):
        text = subprocess.check_output([sys.executable, "-c", source], text=True)
        samples.append([float(x) for x in text.strip().splitlines()[-1].split()])
    samples = np.array(samples)
    return {
        "import": summary(samples[:, 0]),
        "first_env_after_import": summary(samples[:, 1]),
        "import_to_ready": summary(samples.sum(axis=1)),
    }


def run_episode(env, seed=0):
    env.reset(seed)
    for action in pick_and_place(env):
        env.execute(action)
    if not env.metrics()["success"]:
        raise AssertionError(f"Failed scripted trial for seed {seed}")


def verify_trials(fast, base, count):
    max_position_mm = max_q = max_placement_mm = 0.0
    for seed in range(count):
        fast.reset(seed)
        base.reset(seed)
        for action in pick_and_place(base):
            for env in (fast, base):
                env.execute(action)
            diff = fast.data.qpos[:13] - base.data.qpos[:13]
            max_position_mm = max(
                max_position_mm, float(np.linalg.norm(diff[6:9]) * 1e3)
            )
            max_q = max(max_q, float(abs(diff).max()))
            if (
                fast.lifted != base.lifted
                or fast.metrics()["success"] != base.metrics()["success"]
            ):
                raise AssertionError(
                    f"Task flags diverged at seed {seed} / tool {fast.turns}"
                )
        if not fast.metrics()["success"]:
            raise AssertionError(f"Unsuccessful grasp, seed {seed}")
        max_placement_mm = max(max_placement_mm, fast.metrics()["distance"] * 1e3)
    if max_position_mm > 0.01:
        raise AssertionError(f"Block position differs by {max_position_mm} mm")
    return dict(
        successes=count,
        trials=count,
        max_block_delta_mm_at_tool_boundary=max_position_mm,
        max_arm_and_object_qpos_difference=max_q,
        max_final_goal_distance_mm=max_placement_mm,
    )


def benchmark(repeats=15, trials=16, workers=4, distractors=16):
    if min(repeats, trials, workers) < 1:
        raise ValueError("Provide positive repeats, trials and workers")
    cfg = SceneConfig(distractors=distractors)
    fresh = startup(cfg)
    env = Workcell(cfg)
    base = Workcell(replace(cfg, sleep=False), reference=True)
    ref = Workcell(cfg, reference=True)
    m = env.model
    result = {
        "platform": platform.system() + " / " + platform.machine(),
        "python": platform.python_version(),
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "geoms": m.ngeom,
        "distractors": distractors,
        "timestep_s": m.opt.timestep,
        "fresh_process": fresh,
    }
    with tempfile.TemporaryDirectory() as directory:
        p = Path(directory)
        compile_model(cfg, p)
        snap = env.snapshot()
        result["load"] = {
            "compile_xml": timed(lambda: compile_model(cfg), repeats),
            "load_mjb": timed(lambda: compile_model(cfg, p), repeats),
            "allocate_data": timed(lambda: mj.MjData(m), repeats),
            "initial_data_and_settle_180_steps": timed(
                lambda: settled.__wrapped__(m), repeats
            ),
            "warm_world": timed(lambda: Workcell(cfg), repeats),
            "reset_randomized": timed(lambda: env.reset(3), repeats),
            "snapshot": timed(env.snapshot, repeats),
            "restore": timed(lambda: env.restore(snap), repeats),
        }
    result["quality"] = verify_trials(env, base, trials)
    samples = {"awake_python": [], "sleep_python": [], "sleep_native": []}
    envs = dict(zip(samples, (base, ref, env)))
    rng = np.random.default_rng(42)
    for e in envs.values():
        run_episode(e)
    for seed in range(repeats):
        for key in rng.permutation(list(samples)):
            samples[key].append(
                timed(lambda: run_episode(envs[key], seed))["median_ms"]
            )
    result["physics_episode"] = {
        key: summary(values) for key, values in samples.items()
    }
    result["physics_episode"]["simulated_seconds"] = env.data.time
    result["physics_episode"]["speedup_vs_awake_python"] = float(
        np.median(samples["awake_python"]) / np.median(samples["sleep_native"])
    )
    jobs = max(16, workers * 4)
    result["pool"] = {"jobs": jobs}
    for n in sorted({1, workers}):
        with RolloutPool(n, cfg) as pool:

            def group():
                futures = [pool.submit(i) for i in range(jobs)]
                if not all(f.result()["success"] for f in as_completed(futures)):
                    raise AssertionError("Worker failed scripted pick")

            group()
            stats = timed(group, 5)
            result["pool"][str(n)] = {
                **stats,
                "episodes_per_second": 1000 * jobs / stats["median_ms"],
            }
    return result


def benchmark_rgb(repeats=15):
    """Timing includes readback. Full shadows and flat lighting are separate modes."""
    if repeats < 1:
        raise ValueError("Provide positive repeats")
    with Workcell() as env:
        result = {
            "resolution": [384, 288],
            "mujoco": mj.__version__,
            "first_full_including_gl": timed(env.observe),
        }
        for mode in ["full", "flat", "layered"]:

            def read():
                return env.observe(mode=mode)

            result[mode + "_first_after_gl"] = timed(read)
            result[mode + "_warm"] = timed(read, repeats)
        count = 0
        max_rgb, max_z = 0, 0.0
        for action in pick_and_place(env):
            env.execute(action)
            for name in ("front", "top", "side", "wrist"):
                ref = env.observe(name, mode="flat", depth=True)
                out = env.observe(name, mode="layered", depth=True)
                max_rgb = max(
                    max_rgb, int(abs(ref["rgb"].astype(int) - out["rgb"]).max())
                )
                max_z = max(max_z, float(abs(ref["depth"] - out["depth"]).max()))
                count += 1
        result.update(
            views_compared=count,
            max_rgb_diff=max_rgb,
            max_depth_diff_m=max_z,
            success=env.metrics()["success"],
        )
        if max_rgb or max_z > 1e-5 or not result["success"]:
            raise AssertionError(f"Layer comparison failed: {result}")
        # Compare equal sensor schedules, and include moving foreground,
        # reset, planning, contact dynamics, all 12 RGB readbacks and reward.
        with Workcell(SceneConfig(sleep=False), reference=True) as baseline:
            variants = {
                "awake_python_flat": (baseline, "flat"),
                "sleep_native_flat": (env, "flat"),
                "sleep_native_layered": (env, "layered"),
                "sleep_native_full": (env, "full"),
            }

            def episode(world, mode, seed):
                world.reset(seed)
                for command in pick_and_place(world):
                    world.execute(command)
                    world.observe(mode=mode)
                if not world.metrics()["success"]:
                    raise AssertionError("Visual episode failed")

            times = {key: [] for key in variants}
            for args in variants.values():
                episode(*args, 0)
            rng = np.random.default_rng(123)
            for seed in range(repeats):
                for key in rng.permutation(list(variants)):
                    stats = timed(lambda: episode(*variants[key], seed))
                    times[key].append(stats["median_ms"])
            result["episode_12_rgb"] = {k: summary(t) for k, t in times.items()}
        return result
