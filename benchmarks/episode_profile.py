"""Profile one RUA-Sim Panda episode by pipeline stage.

The MuJoCo C API reports a complete physics step. Collision detection and
constraint solving run inside that call, so this profiler reports them as the
``physics_step`` stage instead of inventing a split that MuJoCo does not expose
through its Python API.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import mujoco as mj
import numpy as np

from rua_sim.panda_env import PandaWorkcell, panda_pick_and_place
from rua_sim.panda_scene import PandaConfig


def _clock():
    return perf_counter_ns()


def profile_once(env, seed: int, observe: bool, mode: str):
    totals = defaultdict(float)
    counts = defaultdict(int)
    original_step = mj.mj_step
    original_reset = env.reset
    original_ik = env.inverse_kinematics
    original_state = env.state
    original_metrics = env.metrics
    original_observe = env.observe

    def record(name, start):
        totals[name] += (_clock() - start) / 1e6

    def timed_step(model, data, nstep=1):
        start = _clock()
        result = original_step(model, data, nstep=nstep)
        record("physics_step", start)
        counts["physics_calls"] += 1
        counts["physics_substeps"] += int(nstep)
        return result

    def timed_reset(*args, **kwargs):
        start = _clock()
        result = original_reset(*args, **kwargs)
        record("reset", start)
        return result

    def timed_ik(*args, **kwargs):
        start = _clock()
        result = original_ik(*args, **kwargs)
        record("inverse_kinematics", start)
        counts["ik_calls"] += 1
        return result

    def timed_state(*args, **kwargs):
        start = _clock()
        result = original_state(*args, **kwargs)
        record("state_read", start)
        counts["state_reads"] += 1
        return result

    def timed_metrics(*args, **kwargs):
        start = _clock()
        result = original_metrics(*args, **kwargs)
        record("metrics", start)
        counts["metrics_calls"] += 1
        return result

    def timed_observe(*args, **kwargs):
        start = _clock()
        result = original_observe(*args, **kwargs)
        record("render_observe", start)
        counts["observations"] += 1
        return result

    started = _clock()
    mj.mj_step = timed_step
    env.reset = timed_reset
    env.inverse_kinematics = timed_ik
    env.state = timed_state
    env.metrics = timed_metrics
    env.observe = timed_observe
    try:
        env.reset(seed)
        plan_start = _clock()
        actions = panda_pick_and_place(env)
        record("action_plan", plan_start)
        # Exclude reset/settling from MuJoCo's internal timer averages.
        env.data.timer.duration[:] = 0
        env.data.timer.number[:] = 0
        action_times = []
        for action in actions:
            action_start = _clock()
            env.execute(action)
            action_times.append((_clock() - action_start) / 1e6)
            if observe:
                env.observe("front", width=384, height=288, mode=mode)
        final_metrics = env.metrics()
    finally:
        mj.mj_step = original_step
        env.reset = original_reset
        env.inverse_kinematics = original_ik
        env.state = original_state
        env.metrics = original_metrics
        env.observe = original_observe

    wall_ms = (_clock() - started) / 1e6
    totals["action_execute"] = float(np.sum(action_times))
    mujoco_timers = {
        name: {
            "total_ms": float(env.data.timer.duration[index] * 1000.0),
            "count": int(env.data.timer.number[index]),
        }
        for index, name in enumerate(mj.mjTIMERSTRING)
        if int(env.data.timer.number[index]) > 0
    }
    accounted = (
        totals["reset"]
        + totals["action_plan"]
        + totals["action_execute"]
        + totals["render_observe"]
        + totals["metrics"]
    )
    totals["python_pipeline_overhead"] = max(0.0, wall_ms - accounted)
    return {
        "wall_ms": float(wall_ms),
        "simulated_seconds": float(env.data.time),
        "actions": len(actions),
        "success": bool(final_metrics["success"]),
        "stages_ms": {key: float(value) for key, value in totals.items()},
        "counts": dict(counts),
        "mujoco_timers": mujoco_timers,
        "action_ms": [float(value) for value in action_times],
    }


def profile(
    repeats=15,
    distractors=12,
    observe=False,
    mode="layered",
    solver="Newton",
    tolerance=1e-9,
    iterations=None,
    collision_mode="full",
):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    # Construct once so model compilation and first MjData allocation are not
    # mixed into the steady-state episode measurement.
    env = PandaWorkcell(
        PandaConfig(
            distractors=distractors,
            solver=solver,
            tolerance=tolerance,
            iterations=iterations,
            collision_mode=collision_mode,
        )
    )
    samples = [profile_once(env, seed=i, observe=observe, mode=mode) for i in range(repeats)]
    env.close()
    walls = np.asarray([sample["wall_ms"] for sample in samples], dtype=float)
    stage_names = sorted({name for sample in samples for name in sample["stages_ms"]})
    stages = {
        name: {
            "median_ms": float(np.median([sample["stages_ms"].get(name, 0.0) for sample in samples])),
            "p95_ms": float(np.percentile([sample["stages_ms"].get(name, 0.0) for sample in samples], 95)),
        }
        for name in stage_names
    }
    return {
        "repeats": repeats,
        "distractors": distractors,
        "solver": solver,
        "tolerance": tolerance,
        "iterations": iterations,
        "collision_mode": collision_mode,
        "observe": observe,
        "render_mode": mode if observe else None,
        "wall_ms": {
            "median_ms": float(np.median(walls)),
            "p95_ms": float(np.percentile(walls, 95)),
            "episodes_per_second": float(1000.0 / np.median(walls)),
        },
        "stages": stages,
        "samples": samples,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--distractors", type=int, default=12)
    parser.add_argument("--observe", action="store_true")
    parser.add_argument("--mode", choices=("flat", "layered", "full"), default="layered")
    parser.add_argument("--solver", choices=("Newton", "PGS", "CG"), default="Newton")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--iterations", type=int)
    parser.add_argument(
        "--collision-mode",
        choices=(
            "full",
            "background_filtered",
            "background_disabled",
            "background_static",
        ),
        default="full",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = profile(
        args.repeats,
        args.distractors,
        args.observe,
        args.mode,
        args.solver,
        args.tolerance,
        args.iterations,
        args.collision_mode,
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
