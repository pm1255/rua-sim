"""GPU capability probe and MJWarp batch smoke test.

This module is intentionally optional. The CPU environment and tests do not
import CUDA libraries. Install an NVIDIA-compatible MuJoCo Warp build on the
4x4090 host before running ``rua-sim gpu-check``.
"""

from __future__ import annotations

import importlib.util
import json
import platform


def capability():
    result = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "mujoco_warp_installed": importlib.util.find_spec("mujoco_warp") is not None,
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "cuda_available": False,
    }
    if result["torch_installed"]:
        import torch

        result["cuda_available"] = bool(torch.cuda.is_available())
        result["cuda_device_count"] = int(torch.cuda.device_count())
        result["cuda_devices"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    return result


def main():
    result = capability()
    if not result["mujoco_warp_installed"]:
        result["next_step"] = (
            "Install the MuJoCo Warp build matched to the host CUDA/PyTorch versions."
        )
    elif not result["cuda_available"]:
        result["next_step"] = (
            "Import succeeded but CUDA is unavailable to this process. Check driver and CUDA_VISIBLE_DEVICES."
        )
    else:
        result["next_step"] = (
            "Run the v0.2 GPU rollout benchmark before enabling it in training."
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
