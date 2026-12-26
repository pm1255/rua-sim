"""Per-task LIBERO episode profiler.

This runner keeps one result row per task and one timing row per episode. It
separates policy time from environment time and instruments the MuJoCo Python
step and robosuite-style ``sim.render`` when those calls are available. MuJoCo
collision detection and constraint solving remain nested inside
``physics_time_s`` because the public Python API exposes them through the
single ``mj_step`` call.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

from rua_sim.libero_adapter import (
    LiberoEnvAdapter,
    Pi05PolicyAdapter,
    load_callable,
    make_libero_env,
)


def _sync_device(device: str):
    if not device.startswith("cuda"):
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _vram(device: str):
    if not device.startswith("cuda"):
        return None
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
    }


def _reset_peak_vram(device: str):
    if device.startswith("cuda"):
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()


def _task_ids(suite: str, requested: list[str]):
    if requested != ["all"]:
        return [int(value) for value in requested]
    try:
        from libero.libero import benchmark
    except ImportError as exc:
        raise RuntimeError(
            "--tasks all needs LIBERO installed, or pass explicit task ids"
        ) from exc
    task_suite = benchmark.get_benchmark_dict()[suite]()
    return list(range(int(task_suite.n_tasks)))


def _task_metadata(suite: str, task_id: int):
    """Return stable task labels for human-readable per-task reports."""
    try:
        from libero.libero import benchmark

        task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
        return str(getattr(task, "name", task_id)), str(
            getattr(task, "language", "")
        )
    except Exception:
        return str(task_id), ""


def _percentile(values, percentile):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, int(round((percentile / 100) * (len(ordered) - 1))))
    return ordered[index]


def _summary(rows, key):
    values = [float(row[key]) for row in rows]
    return {
        "median_s": float(median(values)),
        "p95_s": float(_percentile(values, 95)),
        "total_s": float(sum(values)),
    }


def _timer_group(timers, names):
    """Sum exact MuJoCo timer names into a readable module bucket."""
    return float(sum(float(timers.get(name, 0.0)) for name in names))


class _Instrumentation:
    """Best-effort instrumentation for MuJoCo and robosuite calls."""

    def __init__(self, adapted_env):
        self.adapted_env = adapted_env
        self.physics_s = 0.0
        self.physics_calls = 0
        self.physics_substeps = 0
        self.render_s = 0.0
        self.render_calls = 0
        self.controller_s = 0.0
        self.controller_calls = 0
        self.sim_forward_s = 0.0
        self.sim_forward_calls = 0
        self.sim_step_s = 0.0
        self.sim_step_calls = 0
        self._patched = []

    @staticmethod
    def _sim_from(raw_env):
        seen = set()
        current = raw_env
        for _ in range(4):
            if current is None or id(current) in seen:
                return None
            seen.add(id(current))
            sim = getattr(current, "sim", None)
            if sim is not None:
                return sim
            current = getattr(current, "env", None)
        return None

    def _patch(self, owner, name, replacement):
        if owner is None or not hasattr(owner, name):
            return False
        original = getattr(owner, name)
        try:
            setattr(owner, name, replacement)
        except Exception:
            return False
        self._patched.append((owner, name, original))
        return True

    def start(self):
        try:
            import mujoco
        except ImportError:
            mujoco = None
        if mujoco is not None and hasattr(mujoco, "mj_step"):
            original = mujoco.mj_step

            def timed_step(*args, **kwargs):
                nstep = int(kwargs.get("nstep", 1))
                if len(args) >= 3:
                    nstep = int(args[2])
                started = perf_counter()
                result = original(*args, **kwargs)
                self.physics_s += perf_counter() - started
                self.physics_calls += 1
                self.physics_substeps += nstep
                return result

            if self._patch(mujoco, "mj_step", timed_step):
                pass

        sim = self._sim_from(self.adapted_env.env)
        if sim is not None and callable(getattr(sim, "step", None)):
            class_original_step = getattr(type(sim), "step")

            def timed_class_step(owner, *args, **kwargs):
                started = perf_counter()
                try:
                    return class_original_step(owner, *args, **kwargs)
                finally:
                    self.sim_step_s += perf_counter() - started
                    self.sim_step_calls += 1

            self._patch(type(sim), "step", timed_class_step)
        if sim is not None and callable(getattr(sim, "forward", None)):
            class_original_forward = getattr(type(sim), "forward")

            def timed_class_forward(owner, *args, **kwargs):
                started = perf_counter()
                try:
                    return class_original_forward(owner, *args, **kwargs)
                finally:
                    self.sim_forward_s += perf_counter() - started
                    self.sim_forward_calls += 1

            self._patch(type(sim), "forward", timed_class_forward)
        if sim is not None and callable(getattr(sim, "render", None)):
            # LIBERO's hard reset may replace the MjSim instance. Patching the
            # class keeps the render timer attached to the replacement too.
            class_original_render = getattr(type(sim), "render")

            def timed_class_render(owner, *args, **kwargs):
                started = perf_counter()
                try:
                    return class_original_render(owner, *args, **kwargs)
                finally:
                    self.render_s += perf_counter() - started
                    self.render_calls += 1

            self._patch(type(sim), "render", timed_class_render)

        # robosuite's OSC controller runs once per MuJoCo substep. Measure it
        # separately because it otherwise appears inside the broad
        # ``env_nonphysics_nonrender`` bucket.
        raw = self.adapted_env.env
        current = raw
        seen = set()
        robots = None
        for _ in range(4):
            if current is None or id(current) in seen:
                break
            seen.add(id(current))
            robots = getattr(current, "robots", None)
            if robots is not None:
                break
            current = getattr(current, "env", None)
        patched_controller_types = set()
        for robot in robots or ():
            controller = getattr(robot, "controller", None)
            if controller is None or type(controller) in patched_controller_types:
                continue
            original_controller = getattr(type(controller), "run_controller", None)
            if not callable(original_controller):
                continue

            def timed_controller(owner, *args, _original=original_controller, **kwargs):
                started = perf_counter()
                try:
                    return _original(owner, *args, **kwargs)
                finally:
                    self.controller_s += perf_counter() - started
                    self.controller_calls += 1

            if self._patch(type(controller), "run_controller", timed_controller):
                patched_controller_types.add(type(controller))

    def reset_counters(self):
        self.physics_s = 0.0
        self.physics_calls = 0
        self.physics_substeps = 0
        self.render_s = 0.0
        self.render_calls = 0
        self.controller_s = 0.0
        self.controller_calls = 0
        self.sim_forward_s = 0.0
        self.sim_forward_calls = 0
        self.sim_step_s = 0.0
        self.sim_step_calls = 0
        sim = self._sim_from(self.adapted_env.env)
        data = getattr(sim, "data", None) if sim is not None else None
        timer = getattr(data, "timer", None)
        if timer is not None:
            try:
                timer.duration[:] = 0
                timer.number[:] = 0
            except Exception:
                pass

    def snapshot(self):
        physics_time = self.physics_s if self.physics_calls else self.sim_step_s
        physics_calls = self.physics_calls if self.physics_calls else self.sim_step_calls
        result = {
            "physics_time_s": float(physics_time),
            "physics_calls": int(physics_calls),
            "physics_substeps": int(self.physics_substeps),
            "sim_step_time_s": float(self.sim_step_s),
            "sim_step_calls": int(self.sim_step_calls),
            "render_time_s": float(self.render_s),
            "render_calls": int(self.render_calls),
            "controller_time_s": float(self.controller_s),
            "controller_calls": int(self.controller_calls),
            "sim_forward_time_s": float(self.sim_forward_s),
            "sim_forward_calls": int(self.sim_forward_calls),
        }
        sim = self._sim_from(self.adapted_env.env)
        data = getattr(sim, "data", None) if sim is not None else None
        timer = getattr(data, "timer", None)
        names = getattr(__import__("mujoco"), "mjTIMERSTRING", ())
        if timer is not None:
            result["mujoco_timers_s"] = {
                name: float(timer.duration[index])
                for index, name in enumerate(names)
                if index < len(timer.number) and int(timer.number[index]) > 0
            }
        else:
            result["mujoco_timers_s"] = {}
        return result

    def close(self):
        for owner, name, original in reversed(self._patched):
            try:
                setattr(owner, name, original)
            except Exception:
                pass
        self._patched.clear()


def evaluate_task(
    env_factory,
    policy_factory,
    *,
    suite,
    task_id,
    checkpoint,
    device,
    episodes,
    max_steps,
    seed,
    camera_height,
    camera_width,
    camera_sampling_rate=None,
):
    task_started = perf_counter()
    task_name, task_language = _task_metadata(suite, task_id)
    env_construct_started = perf_counter()
    env = LiberoEnvAdapter(
        env_factory(
            suite=suite,
            task_id=task_id,
            seed=seed,
            camera_height=camera_height,
            camera_width=camera_width,
            camera_sampling_rate=camera_sampling_rate,
        ),
        task_id=task_id,
    )
    env_construct_s = perf_counter() - env_construct_started
    policy_started = perf_counter()
    policy = Pi05PolicyAdapter.from_factory(
        policy_factory, checkpoint=checkpoint, device=device
    )
    policy_load_s = perf_counter() - policy_started
    instrumentation = _Instrumentation(env)
    instrumentation.start()
    episodes_rows = []
    try:
        _reset_peak_vram(device)
        for episode in range(episodes):
            episode_seed = seed + episode
            episode_started = perf_counter()
            reset_started = perf_counter()
            observation = env.reset(episode_seed)
            _sync_device(device)
            reset_s = perf_counter() - reset_started
            instrumentation.reset_counters()
            policy_s = 0.0
            env_step_s = 0.0
            metrics_s = 0.0
            total_steps = 0
            total_chunks = 0
            chunk_lengths = []
            rollout_started = perf_counter()
            for _ in range(max_steps):
                _sync_device(device)
                infer_started = perf_counter()
                actions = policy.act_chunk(observation)
                _sync_device(device)
                policy_s += perf_counter() - infer_started
                step_started = perf_counter()
                observation, _, done, _, executed = env.step_chunk(actions)
                env_step_s += perf_counter() - step_started
                total_chunks += 1
                chunk_lengths.append(executed)
                total_steps += executed
                if done:
                    break
            metrics_started = perf_counter()
            metrics = env.metrics()
            metrics_s = perf_counter() - metrics_started
            rollout_s = perf_counter() - rollout_started
            episode_s = perf_counter() - episode_started
            instrumented = instrumentation.snapshot()
            timers = instrumented.get("mujoco_timers_s", {})
            collision_s = _timer_group(
                timers, ("pos_collision", "col_broadphase", "col_narrowphase")
            )
            constraint_s = _timer_group(timers, ("constraint", "pos_project"))
            forward_s = float(timers.get("forward", 0.0))
            nonphysics_s = max(
                0.0,
                env_step_s
                - instrumented["physics_time_s"]
                - instrumented["render_time_s"],
            )
            episodes_rows.append(
                {
                    "episode": episode,
                    "seed": episode_seed,
                    "success": bool(metrics["success"]),
                    "steps": total_steps,
                    "chunks": total_chunks,
                    "mean_chunk_length": sum(chunk_lengths) / len(chunk_lengths)
                    if chunk_lengths
                    else 0.0,
                    "episode_time_s": episode_s,
                    "rollout_time_s": rollout_s,
                    "reset_time_s": reset_s,
                    "policy_time_s": policy_s,
                    "env_step_time_s": env_step_s,
                    "physics_time_s": instrumented["physics_time_s"],
                    "render_time_s": instrumented["render_time_s"],
                    "env_nonphysics_nonrender_s": nonphysics_s,
                    "controller_time_s": instrumented["controller_time_s"],
                    "sim_forward_time_s": instrumented["sim_forward_time_s"],
                    "env_nonphysics_nonrender_noncontroller_s": max(
                        0.0,
                        nonphysics_s - instrumented["controller_time_s"],
                    ),
                    "collision_time_s": collision_s,
                    "constraint_time_s": constraint_s,
                    "forward_time_s": forward_s,
                    "mujoco_step_timer_s": float(timers.get("step", 0.0)),
                    "mujoco_forward_timer_s": float(timers.get("forward", 0.0)),
                    "metrics_time_s": metrics_s,
                    **instrumented,
                }
            )
    finally:
        instrumentation.close()
        policy.close()
        env.close()

    stage_keys = (
        "episode_time_s",
        "rollout_time_s",
        "reset_time_s",
        "policy_time_s",
        "env_step_time_s",
        "physics_time_s",
        "render_time_s",
        "env_nonphysics_nonrender_s",
        "controller_time_s",
        "env_nonphysics_nonrender_noncontroller_s",
        "sim_forward_time_s",
        "collision_time_s",
        "constraint_time_s",
        "forward_time_s",
        "metrics_time_s",
    )
    stage_summary = {key: _summary(episodes_rows, key) for key in stage_keys}
    episode_median = stage_summary["episode_time_s"]["median_s"]
    nested_timer_keys = {
        "collision_time_s",
        "constraint_time_s",
        "forward_time_s",
    }
    nested_controller_keys = {"sim_forward_time_s"}
    forward_timer_median = _summary(episodes_rows, "mujoco_forward_timer_s")[
        "median_s"
    ]
    for key in stage_keys[1:]:
        if key in nested_timer_keys:
            stage_summary[key]["nested_in_physics"] = True
            stage_summary[key]["share_of_mujoco_forward_timer"] = (
                stage_summary[key]["median_s"] / forward_timer_median
                if forward_timer_median
                else 0.0
            )
        elif key in nested_controller_keys:
            stage_summary[key]["nested_in_controller"] = True
            controller_median = stage_summary["controller_time_s"]["median_s"]
            stage_summary[key]["share_of_controller"] = (
                stage_summary[key]["median_s"] / controller_median
                if controller_median
                else 0.0
            )
        else:
            stage_summary[key]["share_of_episode"] = (
                stage_summary[key]["median_s"] / episode_median
                if episode_median
                else 0.0
            )
    return {
        "task_id": task_id,
        "task_name": task_name,
        "task_language": task_language,
        "episodes": episodes,
        "successes": sum(int(row["success"]) for row in episodes_rows),
        "success_rate": sum(int(row["success"]) for row in episodes_rows) / episodes,
        "task_load_time_s": env_construct_s + policy_load_s,
        "task_total_time_s": perf_counter() - task_started,
        "env_construct_time_s": env_construct_s,
        "policy_load_time_s": policy_load_s,
        "stages": stage_summary,
        "episodes_detail": episodes_rows,
        "vram": _vram(device),
    }


def evaluate(
    *,
    suite="libero_10",
    tasks=("all",),
    checkpoint=None,
    policy_factory=None,
    env_factory=None,
    device="cuda",
    episodes=10,
    max_steps=500,
    seed=0,
    camera_height=256,
    camera_width=256,
    camera_sampling_rate=None,
):
    if policy_factory is None:
        raise ValueError("policy_factory is required")
    env_callable = load_callable(env_factory) if env_factory else make_libero_env
    policy_callable = load_callable(policy_factory)
    task_ids = _task_ids(suite, list(tasks))
    rows = []
    for task_id in task_ids:
        rows.append(
            evaluate_task(
                env_callable,
                policy_callable,
                suite=suite,
                task_id=task_id,
                checkpoint=checkpoint,
                device=device,
                episodes=episodes,
                max_steps=max_steps,
                seed=seed + task_id * 10000,
                camera_height=camera_height,
                camera_width=camera_width,
                camera_sampling_rate=camera_sampling_rate,
            )
        )
    return {
        "suite": suite,
        "tasks": task_ids,
        "episodes_per_task": episodes,
        "max_steps": max_steps,
        "checkpoint": checkpoint,
        "policy_factory": policy_factory,
        "device": device,
        "platform": platform.platform(),
        "success_rate": sum(row["successes"] for row in rows)
        / sum(row["episodes"] for row in rows),
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--checkpoint")
    parser.add_argument("--policy-factory", required=True)
    parser.add_argument("--env-factory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-height", type=int, default=256)
    parser.add_argument("--camera-width", type=int, default=256)
    parser.add_argument("--camera-sampling-rate", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output
    parameters = vars(args).copy()
    parameters.pop("output", None)
    result = evaluate(**parameters)
    text = json.dumps(result, indent=2, allow_nan=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
