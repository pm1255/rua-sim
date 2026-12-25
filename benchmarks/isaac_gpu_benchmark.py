"""Headless Isaac Sim GPU-PhysX benchmark with a hard GPU validity gate.

This script is intentionally separate from the headline Panda comparison. It
uses a documented contact-load tier with one target and twelve distractor
boxes per world. The result is accepted only when Isaac reports a CUDA physics
device and GPU dynamics is enabled. A CPU fallback is returned as a failure so
it cannot be compared with the RUA-Sim CUDA result by accident.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np


def _start_app():
    from isaacsim import SimulationApp

    return SimulationApp(
        {
            "headless": True,
            "renderer": "None",
            "physics_gpu": 0,
            "multi_gpu": False,
        }
    )


def _make_world(nworld: int, distractors: int, timestep: float):
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid

    world = World(physics_dt=timestep, rendering_dt=timestep, stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    side = max(1, int(np.ceil(np.sqrt(nworld))))
    spacing = 2.5
    for index in range(nworld):
        row, col = divmod(index, side)
        base_x = (col - side / 2.0) * spacing
        base_y = (row - side / 2.0) * spacing
        count = distractors + 1
        for body in range(count):
            x = base_x + 0.08 * (body % 4)
            y = base_y + 0.08 * (body // 4)
            z = 0.08 + 0.12 * (body % 3)
            world.scene.add(
                DynamicCuboid(
                    prim_path=f"/World/W{index}/B{body}",
                    name=f"w{index}_b{body}",
                    position=np.array([x, y, z], dtype=np.float32),
                    size=0.08,
                    color=np.array([0.3, 0.5, 0.8], dtype=np.float32),
                )
            )
    world.reset()
    physics = world.get_physics_context()
    physics.enable_gpu_dynamics(True)
    if physics.device != "cuda" or not physics.is_gpu_dynamics_enabled():
        raise RuntimeError(
            f"Isaac GPU gate failed: device={physics.device!r}, "
            f"gpu_dynamics={physics.is_gpu_dynamics_enabled()}"
        )
    return world


def benchmark(
    steps: int = 1000,
    warmup_steps: int = 20,
    distractors: int = 12,
    batches: tuple[int, ...] = (1, 8, 32, 128, 512),
):
    if steps < 1 or warmup_steps < 0 or distractors < 0 or not batches:
        raise ValueError("steps, warmup_steps, distractors and batches must be valid")

    app = _start_app()
    try:
        rows = []
        for nworld in batches:
            try:
                world = _make_world(int(nworld), distractors, 0.002)
            except Exception as exc:
                return {
                    "success": False,
                    "reason": str(exc),
                    "backend": "isaac_sim_gpu_physx",
                    "device": "cpu_or_unavailable",
                    "platform": platform.platform(),
                }
            for _ in range(warmup_steps):
                world.step(render=False)
            start = perf_counter()
            for _ in range(steps):
                world.step(render=False)
            elapsed = perf_counter() - start
            rows.append(
                {
                    "nworld": int(nworld),
                    "steps": int(steps),
                    "wall_time_s": float(elapsed),
                    "gpu_steps_per_s": float(int(nworld) * steps / elapsed),
                }
            )
            world.clear()
        return {
            "success": True,
            "backend": "isaac_sim_gpu_physx",
            "device": "cuda:0",
            "platform": platform.platform(),
            "task": {
                "asset_tier": "contact_equivalent_box_load",
                "timestep_s": 0.002,
                "distractors": int(distractors),
                "render": False,
                "policy_inference": False,
            },
            "batches": rows,
        }
    finally:
        app.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--distractors", type=int, default=12)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128, 512])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = benchmark(
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        distractors=args.distractors,
        batches=tuple(args.batches),
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if not result.get("success"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
