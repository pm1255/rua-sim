"""A mesh-free Panda-compatible workcell.

The joint order and ranges follow the public Franka Panda MJCF.  Primitive
collision and visual shapes keep this asset self-contained and fast enough for
CPU rollouts.  Replace this file with the Menagerie mesh asset when detailed
appearance is required.
"""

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
    """Compile Panda XML and fall back when an older MuJoCo lacks sleep."""
    try:
        return mj.MjModel.from_xml_string(xml)
    except ValueError as exc:
        if "unrecognized attribute: 'sleep'" not in str(exc):
            raise
        compatible = re.sub(r'<flag\s+sleep="(?:enable|disable)"\s*/>', "", xml)
        compatible = re.sub(r'\s+sleep="[^"]+"', "", compatible)
        return mj.MjModel.from_xml_string(compatible)


@dataclass(frozen=True)
class PandaConfig:
    distractors: int = 12
    sleep: bool = True
    detailed: bool = False
    solver: str = "Newton"
    tolerance: float = 1e-9
    iterations: int | None = None
    collision_mode: str = "full"

    def __post_init__(self):
        if type(self.distractors) is not int or not 0 <= self.distractors <= 32:
            raise ValueError("distractors must be an integer in [0, 32]")
        if self.solver not in {"Newton", "PGS", "CG"}:
            raise ValueError("solver must be Newton, PGS or CG")
        if not isinstance(self.tolerance, (int, float)) or self.tolerance <= 0:
            raise ValueError("tolerance must be positive")
        if self.iterations is not None and (
            type(self.iterations) is not int or self.iterations < 1
        ):
            raise ValueError("iterations must be a positive integer or None")
        if self.collision_mode not in {
            "full",
            "background_filtered",
            "background_disabled",
            "background_static",
        }:
            raise ValueError(
                "collision_mode must be full, background_filtered, background_disabled or background_static"
            )


TEMPLATE = r"""<mujoco model="RUA-Sim Panda">
  <compiler angle="radian" autolimits="true"/>
  <option timestep=".002" integrator="implicitfast" solver="__SOLVER__" cone="elliptic" tolerance="__TOLERANCE__" __ITERATIONS__>
    <flag sleep="__SLEEP__"/>
  </option>
  <statistic center=".35 0 .25" extent="1.1"/>
  <visual><global offwidth="960" offheight="720"/><quality shadowsize="2048" offsamples="0"/><map znear=".01" zfar="10"/></visual>
  <asset>
    <material name="white" rgba=".88 .91 .92 1" specular=".45" shininess=".35"/>
    <material name="dark" rgba=".08 .10 .12 1" specular=".25"/>
    <material name="green" rgba=".05 .8 .55 1"/>
    <material name="orange" rgba=".95 .25 .035 1"/>
    <material name="table" rgba=".46 .56 .61 1"/>
    <material name="tray" rgba=".17 .25 .30 1"/>
  </asset>
  <default>
    <joint damping="1" armature=".08" axis="0 0 1"/>
    <geom friction=".8 .004 .0002" solref=".006 1" solimp=".95 .99 .001" contype="1" conaffinity="3"/>
    <default class="visual"><geom contype="0" conaffinity="0" group="2" mass="0"/></default>
    <default class="finger"><joint type="slide" axis="0 1 0" range="0 .04" damping=".4" armature=".006"/></default>
  </default>
  <worldbody>
    <light pos="-.5 -.5 1.3" dir=".35 .3 -1" type="directional" diffuse=".6 .58 .55"/>
    <light pos=".5 .2 1" dir="-.3 -.2 -1" type="directional" diffuse=".25 .3 .35" castshadow="false"/>
    <camera name="front" pos=".92 -1.08 .72" xyaxes=".76 .65 0 -.25 .29 .925" fovy="45"/>
    <camera name="top" pos=".35 0 1.25" fovy="52"/>
    <camera name="wrist" pos="0 -.12 .11" xyaxes="1 0 0 0 .68 .73" fovy="72"/>
    <geom type="plane" size="5 5 .1" pos="0 0 -.1" material="dark"/>
    <geom name="table" type="box" size=".55 .42 .035" pos=".32 0 -.035" material="table"/>
    <geom class="visual" type="box" size=".27 .002 .001" pos=".32 -.39 .002" material="green"/>
    <geom class="visual" type="box" size=".06 .06 .001" pos=".52 -.15 .004" material="green"/>
    <geom class="visual" type="box" size=".052 .052 .001" pos=".52 -.15 .006" material="tray"/>
    <body name="link0" pos="0 0 0">
      <geom type="cylinder" size=".09 .05" pos="0 0 .05" material="dark" mass="1.2"/>
      <body name="link1" pos="0 0 .1">
        <joint name="joint1" range="-2.8973 2.8973"/>
        <geom type="cylinder" size=".055 .12" pos="0 0 .12" material="white" mass="1.1"/>
        <body name="link2" pos="0 0 .333" quat="1 -1 0 0">
          <joint name="joint2" range="-1.7628 1.7628"/>
          <geom type="capsule" fromto="0 0 -.11 0 0 .12" size=".045" material="white" mass=".8"/>
          <body name="link3" pos="0 -.316 0" quat="1 1 0 0">
            <joint name="joint3" range="-2.8973 2.8973"/>
            <geom type="capsule" fromto="0 0 -.12 0 0 .12" size=".045" material="white" mass=".8"/>
            <body name="link4" pos=".0825 0 0" quat="1 1 0 0">
              <joint name="joint4" range="-3.0718 -.0698"/>
              <geom type="capsule" fromto="0 0 -.16 0 0 .16" size=".04" material="white" mass=".8"/>
              <body name="link5" pos="-.0825 .384 0" quat="1 -1 0 0">
                <joint name="joint5" range="-2.8973 2.8973"/>
                <geom type="capsule" fromto="0 0 -.09 0 0 .09" size=".036" material="dark" mass=".35"/>
                <body name="link6" quat="1 1 0 0">
                  <joint name="joint6" range="-.0175 3.7525"/>
                  <geom type="capsule" fromto="0 0 -.08 0 0 .08" size=".035" material="white" mass=".35"/>
                  <body name="link7" pos=".088 0 0" quat="1 1 0 0">
                    <joint name="joint7" range="-2.8973 2.8973"/>
                    <geom type="capsule" fromto="0 0 -.06 0 0 .06" size=".032" material="white" mass=".2"/>
                    <body name="hand" pos="0 0 .107" quat=".9238795 0 0 -.3826834">
                      <geom type="box" size=".045 .055 .02" pos="0 0 0" material="dark" mass=".25"/>
                      <site name="tcp" pos="0 0 .12" size=".003" rgba=".05 1 .5 1"/>
                      <camera name="panda_wrist" pos="0 -.09 .12" xyaxes="1 0 0 0 .7 .72" fovy="72"/>
                      <body name="left_finger" pos="0 -.025 .0584">
                        <joint name="finger_joint1" class="finger" axis="0 -1 0"/>
                        <geom type="box" size=".012 .012 .045" pos="0 0 .025" material="white" mass=".025"/>
                        <geom name="left_pad" type="box" size=".013 .012 .009" pos="0 .004 .063" material="dark" mass=".01"/>
                      </body>
                      <body name="right_finger" pos="0 .025 .0584">
                        <joint name="finger_joint2" class="finger" axis="0 1 0"/>
                        <geom type="box" size=".012 .012 .045" pos="0 0 .025" material="white" mass=".025"/>
                        <geom name="right_pad" type="box" size=".013 .012 .009" pos="0 .004 .063" material="dark" mass=".01"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="block" pos=".35 -.04 .025" sleep="never">
      <freejoint/><geom name="cube" type="box" size=".025 .025 .025" material="orange" mass=".08"/>
      <geom class="visual" type="box" size=".015 .003 .0002" pos="0 0 .025" material="white"/>
    </body>
    __DISTRACTORS__
  </worldbody>
  <tendon><fixed name="split"><joint joint="finger_joint1" coef=".5"/><joint joint="finger_joint2" coef=".5"/></fixed></tendon>
  <equality><joint joint1="finger_joint1" joint2="finger_joint2" solimp=".95 .99 .001" solref=".005 1"/></equality>
  <contact>__EXCLUDES__</contact>
  <actuator>
    <position name="motor1" joint="joint1" kp="2200" kv="60"/>
    <position name="motor2" joint="joint2" kp="2200" kv="60"/>
    <position name="motor3" joint="joint3" kp="1800" kv="50"/>
    <position name="motor4" joint="joint4" kp="1800" kv="50"/>
    <position name="motor5" joint="joint5" kp="900" kv="32"/>
    <position name="motor6" joint="joint6" kp="900" kv="32"/>
    <position name="motor7" joint="joint7" kp="650" kv="24"/>
    <position name="gripper" tendon="split" kp="5000" kv="35" ctrlrange="0 .04"/>
  </actuator>
</mujoco>"""


def scene_xml(config: PandaConfig) -> str:
    pieces = []
    for i in range(config.distractors):
        side = -1 if i % 2 == 0 else 1
        x = 0.16 + 0.09 * (i // 2 % 3)
        y = -0.30 + 0.075 * (i // 6)
        collision = {
            "background_filtered": ' contype="2" conaffinity="1"',
            "background_disabled": ' contype="0" conaffinity="0"',
            "background_static": ' contype="0" conaffinity="0"',
        }.get(config.collision_mode, "")
        freejoint = "" if config.collision_mode == "background_static" else "<freejoint/>"
        pieces.append(
            f'<body name="piece{i}" pos="{side * x} {y} .015">{freejoint}<geom type="box" size=".014 .014 .015" mass=".03" material="tray"{collision}/></body>'
        )
    robot = [
        "link0",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "link7",
        "hand",
        "left_finger",
        "right_finger",
    ]
    excludes = []
    for i, first in enumerate(robot):
        for second in robot[i + 1 :]:
            excludes.append(f'<exclude body1="{first}" body2="{second}"/>')
    iterations = "" if config.iterations is None else f'iterations="{config.iterations}"'
    return (
        TEMPLATE.replace("__SLEEP__", "enable" if config.sleep else "disable")
        .replace("__SOLVER__", config.solver)
        .replace("__TOLERANCE__", f"{config.tolerance:g}")
        .replace("__ITERATIONS__", iterations)
        .replace("__DISTRACTORS__", "".join(pieces))
        .replace("__EXCLUDES__", "".join(excludes))
    )


def compile_model(config: PandaConfig, cache_dir: Path | None = None) -> mj.MjModel:
    xml = scene_xml(config)
    if cache_dir is None:
        return _compile_xml(xml)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        (f"{mj.__version__}:{platform.system()}:{platform.machine()}:" + xml).encode()
    ).hexdigest()
    path = cache_dir / f"panda-{key}.mjb"
    if path.is_file():
        return mj.MjModel.from_binary_path(str(path))
    model = _compile_xml(xml)
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
        tmp_path = Path(tmp) / "model.mjb"
        mj.mj_saveModel(model, str(tmp_path))
        os.replace(tmp_path, path)
    return model


@lru_cache(maxsize=8)
def shared_panda_model(
    config: PandaConfig, cache_dir: Path | None = None
) -> mj.MjModel:
    """Return a read-only compiled model for independent MjData owners."""
    return compile_model(config, cache_dir)
