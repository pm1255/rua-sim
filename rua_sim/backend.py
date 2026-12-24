"""Explicit backend discovery for CPU reference and future GPU execution."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util

import mujoco as mj


@dataclass(frozen=True)
class BackendInfo:
    name: str
    available: bool
    device_count: int
    reason: str

    def as_dict(self):
        return {
            "name": self.name,
            "available": self.available,
            "device_count": self.device_count,
            "reason": self.reason,
        }


class CPUBackend:
    """Reference backend with the same step contract as future GPU backends."""

    name = "cpu"

    def step(self, model: mj.MjModel, data: mj.MjData, nstep=1):
        mj.mj_step(model, data, nstep=int(nstep))
        return data


class WarpBackend:
    """Placeholder for the optional MuJoCo Warp adapter.

    v0.3 deliberately exposes discovery and a stable failure mode. The actual
    Warp kernels will be enabled only after the 4x4090 host passes trajectory
    and contact consistency tests.
    """

    name = "mujoco_warp"

    def __init__(self):
        if importlib.util.find_spec("mujoco_warp") is None:
            raise RuntimeError(
                "mujoco_warp is not installed. Run GPU setup before selecting this backend."
            )
        raise NotImplementedError(
            "The v0.3 Warp adapter is a discovery scaffold. GPU kernels are enabled after host validation."
        )


def available_backends():
    result = [
        BackendInfo("cpu", True, 1, "MuJoCo CPU reference backend is always available")
    ]
    warp = importlib.util.find_spec("mujoco_warp") is not None
    cuda = False
    devices = 0
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            cuda = bool(torch.cuda.is_available())
            devices = int(torch.cuda.device_count())
        except Exception as exc:  # optional probe must never break CPU startup
            reason = f"PyTorch probe failed: {exc}"
        else:
            reason = "MuJoCo Warp and CUDA are available" if warp and cuda else (
                "CUDA is available but MuJoCo Warp is missing" if cuda else
                "CUDA is unavailable to this process"
            )
    else:
        reason = "PyTorch is not installed"
    result.append(BackendInfo("mujoco_warp", warp and cuda, devices, reason))
    return tuple(result)


def select_backend(name="auto"):
    name = str(name).lower()
    if name == "cpu":
        return CPUBackend()
    if name == "mujoco_warp":
        return WarpBackend()
    if name != "auto":
        raise ValueError("backend must be one of auto, cpu, mujoco_warp")
    return CPUBackend()

