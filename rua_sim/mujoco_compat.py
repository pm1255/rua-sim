"""Small compatibility helpers for the MuJoCo Python bindings."""

from __future__ import annotations

import numpy as np


def copy_data(mujoco, dst, model, src):
    """Copy mutable MuJoCo state across wheel versions.

    Recent bindings expose ``mj_copyData`` while some older wheels omit that
    wrapper.  The fallback copies the state-bearing arrays and recomputes
    derived kinematics.  It is used for reset and speculative snapshots, not
    inside the normal physics loop.
    """
    native = getattr(mujoco, "mj_copyData", None)
    if callable(native):
        native(dst, model, src)
        return dst

    for name in (
        "qpos",
        "qvel",
        "act",
        "ctrl",
        "qacc_warmstart",
        "qfrc_applied",
        "xfrc_applied",
        "mocap_pos",
        "mocap_quat",
        "userdata",
    ):
        target = getattr(dst, name, None)
        value = getattr(src, name, None)
        if isinstance(target, np.ndarray) and isinstance(value, np.ndarray):
            if target.shape == value.shape:
                target[...] = value
    if hasattr(dst, "time") and hasattr(src, "time"):
        dst.time = src.time
    mujoco.mj_forward(model, dst)
    return dst
