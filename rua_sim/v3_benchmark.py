"""CPU reference benchmark for the v0.3 RUA execution layer."""

from __future__ import annotations

import platform
from pathlib import Path
from threading import local
from time import perf_counter_ns

import mujoco as mj
import numpy as np

from .active import ActiveSet
from .backend import available_backends
from .branch import BranchBatch
from .panda_env import GOAL, PandaWorkcell, panda_pick_and_place
from .panda_scene import PandaConfig
from .scheduler import ContinuousRolloutScheduler
from .trace import TraceCollector


def _timed(function, repeats):
    values = []
    for _ in range(int(repeats)):
        start = perf_counter_ns()
        function()
        values.append((perf_counter_ns() - start) / 1e6)
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples": len(values),
    }


def benchmark(
    repeats=3,
    trials=8,
    workers=4,
    branches=8,
    distractors=12,
    cache_dir: str | Path | None = None,
):
    if trials < 1 or branches < 1:
        raise ValueError("trials and branches must be positive")
    cfg = PandaConfig(distractors=distractors)
    env = PandaWorkcell(cfg, cache_dir=cache_dir)
    trace = TraceCollector()

    points = np.vstack((env.data.site("tcp").xpos, env.data.qpos[9:12], [*GOAL, 0.025]))
    with trace.stage("active_region"):
        active = ActiveSet.from_points(env.model, env.data, points, margin=0.08)

    batch = BranchBatch(env.model, branches)
    with trace.stage("branch_copy"):
        batch.fork(env.data, branches)
    for data in batch.data:
        data.ctrl[:8] = env.data.ctrl[:8]

    def step_branches():
        batch.fork(env.data, branches)
        for data in batch.data:
            mj.mj_step(env.model, data, nstep=2)

    branch_time = _timed(step_branches, repeats)
    branch_time["branches"] = branches

    state = local()

    def rollout(seed):
        if not hasattr(state, "env"):
            state.env = PandaWorkcell(cfg, cache_dir=cache_dir)
        world = state.env
        world.reset(seed)
        for action in panda_pick_and_place(world):
            world.execute(action)
        if not world.metrics()["success"]:
            raise AssertionError(f"Panda v0.3 rollout failed for seed {seed}")
        return world.metrics()

    jobs = max(int(workers) * 2, int(trials))
    scheduler = ContinuousRolloutScheduler(workers, trace=trace)
    try:
        def run_group():
            futures = [scheduler.submit(rollout, i) for i in range(jobs)]
            return [future.result() for future in futures]

        run_group()
        queue_time = _timed(run_group, repeats)
        scheduler_stats = scheduler.stats()
    finally:
        scheduler.close()

    # Verify the same task path used by v0.2 before reporting throughput.
    for seed in range(trials):
        result = rollout(seed)
        if not result["success"]:
            raise AssertionError(f"Panda v0.3 quality trial failed for seed {seed}")

    return {
        "version": "0.3.0",
        "platform": platform.system() + " / " + platform.machine(),
        "python": platform.python_version(),
        "mujoco": mj.__version__,
        "model": {"nq": env.model.nq, "nv": env.model.nv, "ngeom": env.model.ngeom},
        "backend": [info.as_dict() for info in available_backends()],
        "active_region": active.diagnostics(),
        "branch_copy": branch_time,
        "continuous_queue": {
            **queue_time,
            "jobs_per_group": jobs,
            "workers": int(workers),
            "episodes_per_second": float(1000 * jobs / queue_time["median_ms"]),
            "scheduler": scheduler_stats,
        },
        "quality": {"trials": int(trials), "successes": int(trials)},
        "trace": trace.summary(),
        "success": True,
    }

