"""Optional MuJoCo Warp batch benchmark for the Panda reference scene.

MuJoCo Warp 3.17 does not accept MuJoCo's sleep annotations. The benchmark
therefore uses the same Panda geometry with sleep annotations removed and
reports the CPU baseline for that exact model. GPU timings replay one captured
CUDA graph per physics step so Python launch overhead is not mistaken for
physics cost.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
from time import perf_counter

import mujoco as mj
import numpy as np

from .panda_scene import PandaConfig, scene_xml


def _warp_xml(distractors: int, collision_mode: str = "full") -> str:
    """Return a Panda MJCF accepted by MuJoCo Warp 3.17."""

    return (
        scene_xml(
            PandaConfig(
                distractors=distractors,
                sleep=False,
                collision_mode=collision_mode,
            )
        )
        .replace('<flag sleep="disable"/>', "")
        .replace(' sleep="never"', "")
    )


def _cpu_batch(model: mj.MjModel, controls: np.ndarray, nworld: int, steps: int) -> float:
    data = [mj.MjData(model) for _ in range(nworld)]
    for item in data:
        item.ctrl[:] = controls
    for _ in range(20):
        for item in data:
            mj.mj_step(model, item)
    start = perf_counter()
    for _ in range(steps):
        for item in data:
            mj.mj_step(model, item)
    return float(perf_counter() - start)


def benchmark(
    steps: int = 500,
    distractors: int = 12,
    batches: tuple[int, ...] = (1, 8, 32, 128, 512),
    device: str = "cuda:0",
    validation_steps: int = 500,
    collision_mode: str = "full",
):
    """Compare serial MuJoCo CPU worlds with CUDA-graph MuJoCo Warp worlds."""

    if importlib.util.find_spec("mujoco_warp") is None or importlib.util.find_spec("warp") is None:
        return {
            "success": False,
            "reason": "mujoco_warp and warp-lang are required for the GPU benchmark",
        }
    if (
        steps < 1
        or validation_steps < 1
        or not batches
        or any(int(batch) < 1 for batch in batches)
    ):
        raise ValueError("steps, validation_steps and batches must be positive")

    import mujoco_warp as mjw
    import warp as wp

    wp.init()
    if not wp.is_cuda_available():
        return {"success": False, "reason": "Warp cannot access a CUDA device"}

    xml = _warp_xml(distractors, collision_mode=collision_mode)
    model = mj.MjModel.from_xml_string(xml)
    controls = np.linspace(-0.05, 0.05, model.nu, dtype=np.float32)

    with wp.ScopedDevice(device):
        warp_model = mjw.put_model(model)

        # Compare a short controlled trajectory before measuring throughput.
        cpu_data = mj.MjData(model)
        cpu_data.ctrl[:] = controls
        gpu_data = mjw.put_data(model, mj.MjData(model), nworld=1, nconmax=256, njmax=512)
        control_device = wp.array(controls[None, :], dtype=wp.float32, device=device)
        wp.copy(gpu_data.ctrl, control_device)
        max_abs_qpos = 0.0
        max_abs_qvel = 0.0
        final_abs_qpos = 0.0
        final_abs_qvel = 0.0
        recovered = mj.MjData(model)
        for _ in range(validation_steps):
            mj.mj_step(model, cpu_data)
            mjw.step(warp_model, gpu_data)
            wp.synchronize()
            mjw.get_data_into(recovered, model, gpu_data)
            final_abs_qpos = float(np.max(np.abs(cpu_data.qpos - recovered.qpos)))
            final_abs_qvel = float(np.max(np.abs(cpu_data.qvel - recovered.qvel)))
            max_abs_qpos = max(max_abs_qpos, final_abs_qpos)
            max_abs_qvel = max(max_abs_qvel, final_abs_qvel)
        validation = {
            "steps": int(validation_steps),
            "max_abs_qpos": max_abs_qpos,
            "max_abs_qvel": max_abs_qvel,
            "final_abs_qpos": final_abs_qpos,
            "final_abs_qvel": final_abs_qvel,
        }

        rows = []
        for batch in batches:
            nworld = int(batch)
            cpu_elapsed = _cpu_batch(model, controls, nworld, steps)
            data = mjw.put_data(
                model,
                mj.MjData(model),
                nworld=nworld,
                nconmax=256,
                njmax=512,
            )
            repeated_controls = np.broadcast_to(controls, (nworld, model.nu)).copy()
            control_device = wp.array(repeated_controls, dtype=wp.float32, device=device)
            wp.copy(data.ctrl, control_device)
            with wp.ScopedCapture() as capture:
                mjw.step(warp_model, data)
            for _ in range(20):
                wp.capture_launch(capture.graph)
            wp.synchronize()
            start = perf_counter()
            for _ in range(steps):
                wp.capture_launch(capture.graph)
                wp.synchronize()
            gpu_elapsed = perf_counter() - start
            cpu_steps = nworld * steps / cpu_elapsed
            gpu_steps = nworld * steps / gpu_elapsed
            rows.append(
                {
                    "nworld": nworld,
                    "steps": int(steps),
                    "cpu_steps_per_s": float(cpu_steps),
                    "gpu_steps_per_s": float(gpu_steps),
                    "speedup": float(gpu_steps / cpu_steps),
                    "cpu_elapsed_s": float(cpu_elapsed),
                    "gpu_elapsed_s": float(gpu_elapsed),
                }
            )

    try:
        warp_version = importlib.metadata.version("warp-lang")
        mjwarp_version = importlib.metadata.version("mujoco-warp")
    except importlib.metadata.PackageNotFoundError:
        warp_version = mjwarp_version = "unknown"
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {
        "success": True,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mujoco": mj.__version__,
        "mujoco_warp": mjwarp_version,
        "warp_lang": warp_version,
        "device": device,
        "cpu_affinity": affinity,
        "cpu_count": os.cpu_count(),
        "cpu_available_threads": len(affinity) if affinity is not None else None,
        "model": {
            "nq": model.nq,
            "nv": model.nv,
            "nu": model.nu,
            "ngeom": model.ngeom,
            "nbody": model.nbody,
            "distractors": int(distractors),
            "sleep": False,
            "collision_mode": collision_mode,
        },
        "validation": validation,
        "batches": rows,
        "timing": "steady-state CUDA graph replay, excluding first-run JIT compilation",
    }
