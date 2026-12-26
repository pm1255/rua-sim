"""High-level tools for a contact-driven SCARA pick-and-place task. SI units."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from pathlib import Path

import mujoco as mj
import numpy as np

from .scene import SceneConfig, shared_model
from .trajectory import validate_trajectory
from .mujoco_compat import copy_data

GOAL = (0.128, -0.055)
HOME = (0.0, -0.025, 0.145, 0.042)  # x, y, z, half aperture
OPEN, CLOSED = 0.042, 0.015


@dataclass(frozen=True)
class Snapshot:
    model: mj.MjModel
    data: mj.MjData
    command: tuple[float, ...]
    lifted: bool
    turns: int


def inverse_kinematics(points):
    """One elbow branch, constant world yaw. points is (n, 4)."""
    x, y, z, gap = np.asarray(points, dtype=float).T
    y = y - 0.24
    c = (x * x + y * y - 0.235**2 - 0.215**2) / (2 * 0.235 * 0.215)
    if (
        not np.isfinite(points).all()
        or (abs(c) > 0.99).any()
        or (z < 0.021).any()
        or (z > 0.16).any()
        or (y >= -0.08).any()
        or (gap < 0.005).any()
        or (gap > 0.046).any()
    ):
        raise ValueError(
            "Outside workspace, vertical range [0.021, 0.16] m or gripper limits"
        )
    q2 = np.arccos(c)
    q1 = np.arctan2(y, x) - np.arctan2(0.215 * np.sin(q2), 0.235 + 0.215 * c)
    return np.column_stack([q1, q2, z, -q1 - q2, gap, gap])


@lru_cache(maxsize=8)
def settled(model):
    d = mj.MjData(model)
    d.qpos[:6] = d.ctrl[:] = inverse_kinematics([HOME])[0]
    mj.mj_step(model, d, nstep=180)
    d.time = 0.0
    mj.mj_forward(model, d)
    if d.warning.number.any():
        raise RuntimeError("Unstable initialization")
    return d


class Workcell:
    """A single independent rollout. Do not mutate model or share data across threads."""

    def __init__(
        self,
        config=SceneConfig(),
        *,
        seed=0,
        cache_dir=None,
        reference=False,
        control_hz=100,
    ):
        directory = Path(cache_dir).resolve() if cache_dir is not None else None
        self.model = shared_model(config, directory)
        self.data = mj.MjData(self.model)
        self.reference = reference
        if not np.isfinite(control_hz) or control_hz <= 0:
            raise ValueError("control_hz must be positive")
        physics_hz = 1.0 / self.model.opt.timestep
        substeps = physics_hz / float(control_hz)
        if abs(substeps - round(substeps)) > 1e-9 or substeps < 1:
            raise ValueError(
                "control_hz must divide the MuJoCo physics frequency exactly"
            )
        self.control_hz = float(control_hz)
        self.physics_substeps = int(round(substeps))
        self._profile = {
            "control_updates": 0,
            "physics_steps": 0,
            "forward_calls": 0,
            "kinematic_samples": 0,
        }
        self._camera = None
        self._cube = self.model.geom("cube").id
        self._pads = {self.model.geom(name).id for name in ("left_pad", "right_pad")}
        self.reset(seed)

    def reset(self, seed=0):
        """Cheap independent reset. Use None for the nominal, centered scene."""
        for key in self._profile:
            self._profile[key] = 0
        if seed is not None:
            rng = np.random.default_rng(seed)
        copy_data(mj, self.data, self.model, settled(self.model))
        if seed is not None:
            self.data.qpos[6:8] += rng.uniform(-0.025, 0.025, 2)
            mj.mj_forward(self.model, self.data)
            self._profile["forward_calls"] += 1
        self.command, self.lifted, self.turns = HOME, False, 0
        return self.state()

    def snapshot(self) -> Snapshot:
        copy = mj.MjData(self.model)
        copy_data(mj, copy, self.model, self.data)
        return Snapshot(self.model, copy, self.command, self.lifted, self.turns)

    def restore(self, s: Snapshot):
        if s.model is not self.model:
            raise ValueError("Snapshot belongs to another model")
        copy_data(mj, self.data, self.model, s.data)
        self.command, self.lifted, self.turns = s.command, s.lifted, s.turns
        return self.state()

    def state(self):
        """Proprioception only. No object ground truth is sent to the policy."""
        return {
            "tcp": self.data.site("tcp").xpos.copy(),
            "joints": self.data.qpos[:6].copy(),
            "width": float(self.data.qpos[4:6].sum()),
            "time": self.data.time,
            "turns": self.turns,
        }

    def metrics(self):
        """Privileged evaluation, kept separate from agent observations."""
        xyz = self.data.qpos[6:9]
        distance = float(np.linalg.norm(xyz[:2] - GOAL))
        success = bool(
            self.lifted
            and distance < 0.025
            and abs(xyz[2] - 0.022) < 0.002
            and self.data.qpos[4:6].min() > 0.03
            and np.linalg.norm(self.data.qvel[6:12]) < 0.04
        )
        return {
            "block": xyz.copy(),
            "distance": distance,
            "lifted": bool(self.lifted),
            "success": success,
            "reward": float(success),
        }

    def _execute(self, target, duration, *, return_state=True):
        if not np.isfinite(duration) or not 0.01 <= duration <= 10:
            raise ValueError("Duration must be in [0.01, 10] seconds")
        # Plan the entire command before advancing. The low-level control rate
        # is configurable while the MuJoCo physics rate stays unchanged.
        n = ceil(duration * self.control_hz)
        t = np.arange(1, n + 1, dtype=float)[:, None] / n
        w = t * t * t * (10 + t * (-15 + 6 * t))
        points = np.asarray(self.command) + w * (np.asarray(target) - self.command)
        points[-1] = target
        controls = inverse_kinematics(points)
        d, m = self.data, self.model
        for ctrl in controls:
            d.ctrl[:] = ctrl
            self._profile["control_updates"] += 1
            if self.reference:
                for _ in range(self.physics_substeps):
                    mj.mj_step(m, d)
            else:
                mj.mj_step(m, d, nstep=self.physics_substeps)
            self._profile["physics_steps"] += self.physics_substeps
            if not self.lifted and d.qpos[8] > 0.075 and d.qpos[4:6].max() < 0.03:
                # A flying or pushed cube cannot satisfy the grasp requirement.
                touched = set()
                for a, b in d.contact.geom:
                    if a == self._cube:
                        touched.add(b)
                    elif b == self._cube:
                        touched.add(a)
                self.lifted = self._pads <= touched
        mj.mj_forward(m, d)
        self._profile["forward_calls"] += 1
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise RuntimeError(
                "Simulation became unstable, restore a snapshot or reset"
            )
        self.turns += 1
        self.command = tuple(target)
        return self.state() if return_state else None

    def execute_task_chunk(
        self,
        targets,
        *,
        physics=True,
        dt=None,
        render_every=0,
        render_callback=None,
        return_states=False,
    ):
        """Execute a pre-interpolated SCARA chunk in task-space.

        ``targets`` has shape ``[time, 4]`` for x, y, z and gripper gap. The
        dynamic path applies each target once per control period. The
        kinematic path converts the whole chunk to joint positions and only
        runs ``mj_forward`` at the supplied samples.
        """

        if type(render_every) is not int or render_every < 0:
            raise ValueError("render_every must be a non-negative integer")
        if render_callback is not None and render_every == 0:
            raise ValueError("render_every must be positive when a callback is set")
        values = validate_trajectory(targets, width=4)
        controls = inverse_kinematics(values)
        if not physics:
            return self.playback_qpos(
                controls,
                dt=dt,
                render_every=render_every,
                render_callback=render_callback,
                return_states=return_states,
            )
        if dt is not None:
            raise ValueError("dt is controlled by the MuJoCo physics timestep")
        states = [] if return_states else None
        for index, ctrl in enumerate(controls):
            self.data.ctrl[:] = ctrl
            self._profile["control_updates"] += 1
            if self.reference:
                for _ in range(self.physics_substeps):
                    mj.mj_step(self.model, self.data)
            else:
                mj.mj_step(self.model, self.data, nstep=self.physics_substeps)
            self._profile["physics_steps"] += self.physics_substeps
            if not self.lifted and self.data.qpos[8] > 0.075 and self.data.qpos[4:6].max() < 0.03:
                touched = set()
                for a, b in self.data.contact.geom:
                    if a == self._cube:
                        touched.add(b)
                    elif b == self._cube:
                        touched.add(a)
                self.lifted = self._pads <= touched
            if render_callback is not None and index % render_every == 0:
                render_callback(self, index)
            if states is not None:
                states.append(self.state())
        self.command = tuple(values[-1])
        self.turns += 1
        if self.data.warning.number.any() or not np.isfinite(self.data.qpos).all():
            raise RuntimeError("Simulation became unstable")
        return states if states is not None else self.state()

    def predict_task_chunk(self, targets, *, physics=False, source_data=None):
        """Predict a task-space chunk on a private MuJoCo state branch."""

        values = validate_trajectory(targets, width=4)
        controls = inverse_kinematics(values)
        branch = source_data if source_data is not None else mj.MjData(self.model)
        if source_data is None:
            copy_data(mj, branch, self.model, self.data)
        elif getattr(branch, "model", None) is not self.model:
            raise ValueError("source_data belongs to another model")
        trajectory = np.repeat(branch.qpos[None, :], len(controls), axis=0)
        if not physics:
            trajectory[:, :6] = controls
            branch.qpos[:] = trajectory[-1]
            mj.mj_forward(self.model, branch)
            return {
                "qpos": branch.qpos.copy(),
                "qvel": branch.qvel.copy(),
                "tcp": branch.site("tcp").xpos.copy(),
                "trajectory": trajectory,
                "time": float(branch.time),
            }
        samples = []
        for control in controls:
            branch.ctrl[:] = control
            if physics:
                mj.mj_step(self.model, branch, nstep=self.physics_substeps)
            else:
                branch.qpos[:6] = control
                mj.mj_forward(self.model, branch)
            samples.append(branch.qpos.copy())
        return {
            "qpos": branch.qpos.copy(),
            "qvel": branch.qvel.copy(),
            "tcp": branch.site("tcp").xpos.copy(),
            "trajectory": np.stack(samples),
            "time": float(branch.time),
        }

    def execute_chunk(self, actions, *, return_state=True):
        """Execute a sequence of tool actions and copy state only once."""

        if actions is None:
            raise ValueError("actions must be a non-empty sequence")
        actions = tuple(actions)
        if not actions:
            return self.state() if return_state else None
        for action in actions:
            self.execute(action, return_state=False)
        return self.state() if return_state else None

    def playback_qpos(
        self,
        trajectory,
        *,
        dt=None,
        render_every=0,
        render_callback=None,
        return_states=False,
    ):
        """Replay a precomputed qpos trajectory without running dynamics.

        Width ``model.nq`` means full MuJoCo qpos. Width 6 means the six
        actuated SCARA joints, with the current cube state left untouched.
        This mode is intended for visual trajectory playback and open-loop
        data generation. It does not solve contacts or move the cube through
        physical interaction.
        """

        if render_every is None:
            render_every = 0
        if type(render_every) is not int or render_every < 0:
            raise ValueError("render_every must be a non-negative integer")
        if render_callback is not None and render_every == 0:
            raise ValueError("render_every must be positive when a callback is set")
        values = validate_trajectory(trajectory)
        if values.shape[1] not in (6, self.model.nq):
            raise ValueError(f"trajectory width must be 6 or {self.model.nq}")
        if dt is not None and (not np.isfinite(dt) or dt <= 0):
            raise ValueError("dt must be positive")
        states = [] if return_states else None
        for index, sample in enumerate(values):
            if values.shape[1] == self.model.nq:
                self.data.qpos[:] = sample
            else:
                self.data.qpos[:6] = sample
            if dt is not None:
                self.data.time += float(dt)
            mj.mj_forward(self.model, self.data)
            self._profile["forward_calls"] += 1
            self._profile["kinematic_samples"] += 1
            if render_callback is not None and index % render_every == 0:
                render_callback(self, index)
            if states is not None:
                states.append(self.state())
        return states if states is not None else self.state()

    def profile(self):
        """Return low-level execution counters since construction/reset."""

        return dict(self._profile)

    def move_to(self, x, y, z, duration=None, *, return_state=True):
        """Move the gripper center, preserving its commanded aperture."""
        target = (float(x), float(y), float(z), self.command[3])
        if duration is None:
            duration = max(
                0.28, 2.0 * np.linalg.norm(np.subtract(target[:3], self.command[:3]))
            )
        return self._execute(target, duration, return_state=return_state)

    def grip(self, close=True, duration=0.20, *, return_state=True):
        return self._execute(
            (*self.command[:3], CLOSED if close else OPEN),
            duration,
            return_state=return_state,
        )

    def wait(self, seconds=0.12, *, return_state=True):
        return self._execute(self.command, seconds, return_state=return_state)

    def execute(self, action: dict, *, return_state=True):
        """Accept JSON tool arguments, without evaluating arbitrary Python."""
        if not isinstance(action, dict):
            raise ValueError("Expected a tool call dictionary")
        args = action.copy()
        tool = args.pop("tool", None)
        if tool == "move_to":
            return self.move_to(**args, return_state=return_state)
        if tool == "open" or tool == "close":
            return self.grip(close=tool == "close", **args, return_state=return_state)
        if tool == "wait":
            return self.wait(**args, return_state=return_state)
        raise ValueError(f"Unknown tool: {tool}")

    def observe(
        self, camera="front", *, width=384, height=288, depth=False, mode="full"
    ):
        """State and a fresh image, with lazily created offscreen graphics."""
        from .camera import Camera

        if self._camera is None:
            self._camera = Camera(self.model)
        return {
            **self.state(),
            **self._camera.capture(self.data, camera, width, height, depth, mode),
        }

    def prefetch_cameras(
        self, cameras=("front", "top"), *, width=384, height=288
    ):
        """Pre-render fixed-camera backgrounds for later layered observations."""
        from .camera import Camera

        if self._camera is None:
            self._camera = Camera(self.model)
        return self._camera.prefetch(self.data, cameras, width, height)

    def close(self):
        if self._camera is not None:
            self._camera.close()
            self._camera = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def pick_and_place(env):
    """Scripted evaluation policy using privileged cube coordinates, not a learned policy."""
    x, y = map(float, env.metrics()["block"][:2])
    gx, gy = GOAL

    def move(x, y, z, duration):
        return {"tool": "move_to", "x": x, "y": y, "z": z, "duration": duration}

    return [
        move(x, y, 0.115, 0.40),
        move(x, y, 0.025, 0.44),
        {"tool": "wait", "seconds": 0.10},
        {"tool": "close"},
        {"tool": "wait", "seconds": 0.1},
        move(x, y, 0.117, 0.44),
        move(gx, gy, 0.117, 0.88),
        move(gx, gy, 0.025, 0.44),
        {"tool": "wait", "seconds": 0.10},
        {"tool": "open"},
        move(gx, gy, 0.14, 0.45),
        {"tool": "wait", "seconds": 0.18},
    ]
