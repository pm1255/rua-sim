"""Compile, share and optionally persist the built-in MuJoCo workcell."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco as mj


def _compile_xml(xml: str) -> mj.MjModel:
    """Compile RUA-Sim XML with a compatibility fallback for older MuJoCo.

    The sleep flag and per-body sleep attributes are available in newer
    MuJoCo builds.  LeRobot containers may ship an older wheel, where those
    attributes are rejected by the XML schema.  Removing only those optional
    attributes keeps the scene and its dynamics otherwise unchanged.
    """
    try:
        return mj.MjModel.from_xml_string(xml)
    except ValueError as exc:
        if "unrecognized attribute: 'sleep'" not in str(exc):
            raise
        compatible = re.sub(r'<flag\s+sleep="(?:enable|disable)"\s*/>', "", xml)
        compatible = re.sub(r'\s+sleep="[^"]+"', "", compatible)
        return mj.MjModel.from_xml_string(compatible)


@dataclass(frozen=True)
class SceneConfig:
    distractors: int = 16
    sleep: bool = True
    detailed: bool = True

    def __post_init__(self):
        if type(self.distractors) is not int or not 0 <= self.distractors <= 48:
            raise ValueError("distractors must be an integer in [0, 48]")


def scene_xml(cfg: SceneConfig) -> str:
    trim = []
    for side in (-1, 1):
        for x in (0.25, 0.363):
            trim.append(
                f'<geom class="trim" size=".002 .223 .0002" pos="{side * x} 0 0" material="tray"/>'
            )
        for y in (-0.222, 0.222):
            trim.append(
                f'<geom class="trim" size=".058 .002 .0002" pos="{side * 0.306} {y} 0" material="tray"/>'
            )
        if cfg.detailed:
            for i in range(51):
                width = 0.009 if i % 5 == 0 else 0.004
                trim.append(
                    f'<geom class="trim" size="{width} .00065 .0002" pos="{side * 0.217} {i * 0.01 - 0.25} 0" material="tile"/>'
                )
            for i in range(12):
                for j in range(9):
                    x, y = side * (0.254 + i * 0.0095), 0.105 + j * 0.012
                    trim.append(
                        f'<geom class="trim" type="cylinder" size=".0023 .0002" pos="{x} {y} 0" material="tray"/>'
                    )
    loose = []
    for i in range(cfg.distractors):
        side = 1 if i % 2 else -1
        x = side * (0.269 + (i // 2 % 3) * 0.037)
        y = -0.189 + (i // 6) * 0.038
        mat = ("ivory", "slate", "tray", "tile")[i % 4]
        loose.append(
            f'<body name="piece{i}" pos="{x} {y} .012"><freejoint/>'
            f'<geom size=".013 .013 .012" mass=".032" material="{mat}"/></body>'
        )
    template = Path(__file__).with_name("workcell.xml").read_text(encoding="utf-8")
    return (
        template.replace("__SLEEP__", "enable" if cfg.sleep else "disable")
        .replace("__DETAIL__", "".join(trim))
        .replace("__DISTRACTORS__", "".join(loose))
    )


def compile_model(cfg: SceneConfig, cache_dir: Path | None = None) -> mj.MjModel:
    xml = scene_xml(cfg)
    if cache_dir is None:
        return _compile_xml(xml)
    # Only this self-contained scene is cached. There are no external assets.
    tag = f"{mj.__version__}:{platform.system()}:{platform.machine()}:"
    key = hashlib.sha256((tag + xml).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.mjb"
    if path.is_file():
        return mj.MjModel.from_binary_path(str(path))
    model = _compile_xml(xml)
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
        tmp_path = Path(tmp) / "model.mjb"
        mj.mj_saveModel(model, str(tmp_path))
        os.replace(tmp_path, path)
    return model


@lru_cache(maxsize=8)
def shared_model(cfg: SceneConfig, cache_dir: Path | None = None) -> mj.MjModel:
    """Treat as read-only. Each simulation owns its own MjData."""
    return compile_model(cfg, cache_dir)
