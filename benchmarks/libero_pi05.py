"""Evaluate a pi05-style policy on LIBERO through RUA-Sim-compatible timing.

The runner intentionally uses import strings for the environment and policy.
This keeps the repository runnable without a particular LIBERO or OpenPI fork.
Example after installing those project dependencies::

    python benchmarks/libero_pi05.py --suite libero_10 --tasks all \
      --checkpoint /models/pi05 --policy-factory my_project.pi05:load
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

from rua_sim.libero_adapter import (
    LiberoEnvAdapter,
    Pi05PolicyAdapter,
    make_libero_env,
    load_callable,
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
    if not device.startswith("cuda"):
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _task_ids(env_factory, suite: str, requested: list[str]):
    if requested != ["all"]:
        return [int(value) for value in requested]
    # LIBERO exposes n_tasks through the suite. Probe this without constructing
    # a rendering environment when the default factory is used.
    try:
        from libero.libero import benchmark
        suite_obj = benchmark.get_benchmark_dict()[suite]()
        return list(range(int(suite_obj.n_tasks)))
    except ImportError as exc:
        raise RuntimeError(
            "--tasks all needs LIBERO installed, or pass explicit task ids"
        ) from exc


def run_task(
    env_factory,
    policy_factory,
    *,
    suite: str,
    task_id: int,
    checkpoint: str | None,
    device: str,
    episodes: int,
    max_steps: int,
    seed: int,
    env_kwargs: dict,
):
    env = LiberoEnvAdapter(
        env_factory(suite=suite, task_id=task_id, seed=seed, **env_kwargs),
        task_id=task_id,
    )
    policy = Pi05PolicyAdapter.from_factory(
        policy_factory, checkpoint=checkpoint, device=device
    )
    _reset_peak_vram(device)
    successes = 0
    total_steps = 0
    total_chunks = 0
    chunk_lengths = []
    policy_time = 0.0
    step_time = 0.0
    episode_times = []
    try:
        for episode in range(episodes):
            observation = env.reset(seed + episode)
            _sync_device(device)
            started = perf_counter()
            for _ in range(max_steps):
                _sync_device(device)
                infer_started = perf_counter()
                actions = policy.act_chunk(observation)
                _sync_device(device)
                policy_time += perf_counter() - infer_started
                step_started = perf_counter()
                observation, _, done, _, executed = env.step_chunk(actions)
                step_time += perf_counter() - step_started
                total_chunks += 1
                chunk_lengths.append(executed)
                total_steps += executed
                if done:
                    break
            episode_times.append(perf_counter() - started)
            successes += int(env.metrics()["success"])
    finally:
        policy.close()
        env.close()
    return {
        "task_id": task_id,
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes,
        "steps": total_steps,
        "chunks": total_chunks,
        "mean_chunk_length": sum(chunk_lengths) / len(chunk_lengths)
        if chunk_lengths
        else 0.0,
        "episode_time_s_median": sorted(episode_times)[len(episode_times) // 2],
        "policy_time_s": policy_time,
        "env_step_time_s": step_time,
        "policy_steps_per_s": total_steps / policy_time if policy_time else None,
        "env_steps_per_s": total_steps / step_time if step_time else None,
        "vram": _vram(device),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--tasks", nargs="+", default=["all"], help="task ids or all")
    parser.add_argument("--checkpoint")
    parser.add_argument("--policy-factory", required=True, help="module:callable")
    parser.add_argument("--env-factory", help="optional module:callable")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-height", type=int, default=256)
    parser.add_argument("--camera-width", type=int, default=256)
    parser.add_argument("--camera-sampling-rate", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    env_factory = load_callable(args.env_factory) if args.env_factory else make_libero_env
    policy_factory = load_callable(args.policy_factory)
    task_ids = _task_ids(env_factory, args.suite, args.tasks)
    rows = []
    for task_id in task_ids:
        rows.append(
            run_task(
                env_factory,
                policy_factory,
                suite=args.suite,
                task_id=task_id,
                checkpoint=args.checkpoint,
                device=args.device,
                episodes=args.episodes,
                max_steps=args.max_steps,
                seed=args.seed + task_id * 10000,
                env_kwargs={
                    "camera_height": args.camera_height,
                    "camera_width": args.camera_width,
                    "camera_sampling_rate": args.camera_sampling_rate,
                },
            )
        )
    result = {
        "suite": args.suite,
        "tasks": task_ids,
        "checkpoint": args.checkpoint,
        "policy_factory": args.policy_factory,
        "device": args.device,
        "episodes_per_task": args.episodes,
        "max_steps": args.max_steps,
        "rows": rows,
        "success_rate": sum(row["successes"] for row in rows)
        / sum(row["episodes"] for row in rows),
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
