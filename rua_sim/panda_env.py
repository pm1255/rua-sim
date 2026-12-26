"""Franka Panda-compatible RUA-Sim environment with contact validation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from pathlib import Path

import mujoco as mj
import numpy as np

from .panda_scene import PandaConfig, shared_panda_model
from .trajectory import validate_trajectory
from .mujoco_compat import copy_data

PANDA_HOME = np.array([0.0, -0.4, 0.0, -2.25, 0.0, 1.85, 0.75, 0.04], dtype=float)
BLOCK = (0.35, -0.04)
GOAL = (0.52, -0.15)
OPEN, CLOSED = 0.04, 0.002


@dataclass(frozen=True)
class PandaSnapshot:
    model: mj.MjModel
    data: mj.MjData
    command: tuple[float, ...]
    lifted: bool
    turns: int


@lru_cache(maxsize=8)
def settled(model):
    d = mj.MjData(model)
    d.qpos[:8] = PANDA_HOME
    d.ctrl[:8] = PANDA_HOME
    mj.mj_step(model, d, nstep=250)
    d.time = 0
    mj.mj_forward(model, d)
    if d.warning.number.any():
        raise RuntimeError("Unstable Panda initialization")
    return d


class PandaWorkcell:
    """One independent Panda rollout. Model is read-only and data is private."""

    def __init__(
        self,
        config=PandaConfig(),
        *,
        seed=0,
        cache_dir=None,
        reference=False,
        control_hz=100,
    ):
        self.config = config
        self.model = shared_panda_model(
            config, Path(cache_dir).resolve() if cache_dir else None
        )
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
        # Reuse IK workspaces across action calls. Creating MjData and Jacobian
        # arrays in every IK solve shows up in high-throughput rollouts.
        self._ik_probe = mj.MjData(self.model)
        self._ik_jacp = np.zeros((3, self.model.nv), dtype=float)
        self._ik_jacr = np.zeros((3, self.model.nv), dtype=float)
        self._ik_eye = np.eye(3, dtype=float)
        self._ctrl_buffer = np.empty(8, dtype=float)
        self._site = self.model.site("tcp").id
        self._cube = self.model.geom("cube").id
        # The long finger collision bars make first contact, while the dark
        # fingertip pads carry friction after contact.
        self._finger_bodies = {
            self.model.body("left_finger").id,
            self.model.body("right_finger").id,
        }
        self.reset(seed)

    def reset(self, seed=0):
        for key in self._profile:
            self._profile[key] = 0
        copy_data(mj, self.data, self.model, settled(self.model))
        if seed is not None:
            rng = np.random.default_rng(seed)
            self.data.qpos[9:11] += rng.uniform(-0.025, 0.025, 2)
            mj.mj_forward(self.model, self.data)
            self._profile["forward_calls"] += 1
        self.command = (*self.data.qpos[:7].copy(), OPEN)
        self.data.ctrl[:8] = self.command
        self.lifted = False
        self.turns = 0
        return self.state()

    def snapshot(self):
        data = mj.MjData(self.model)
        copy_data(mj, data, self.model, self.data)
        return PandaSnapshot(self.model, data, self.command, self.lifted, self.turns)

    def restore(self, snapshot):
        if snapshot.model is not self.model:
            raise ValueError("Snapshot belongs to another model")
        copy_data(mj, self.data, self.model, snapshot.data)
        self.command, self.lifted, self.turns = (
            snapshot.command,
            snapshot.lifted,
            snapshot.turns,
        )
        return self.state()

    def state(self):
        return {
            "tcp": self.data.site("tcp").xpos.copy(),
            "joints": self.data.qpos[:7].copy(),
            "width": float(self.data.qpos[7] + self.data.qpos[8]),
            "time": float(self.data.time),
            "turns": self.turns,
        }

    def metrics(self):
        xyz = self.data.qpos[9:12]
        distance = float(np.linalg.norm(xyz[:2] - GOAL))
        success = bool(
            self.lifted
            and distance < 0.03
            and abs(xyz[2] - 0.025) < 0.003
            and self.data.qpos[7] + self.data.qpos[8] > 0.026
            and np.linalg.norm(self.data.qvel[9:15]) < 0.05
        )
        return {
            "block": xyz.copy(),
            "distance": distance,
            "lifted": self.lifted,
            "success": success,
            "reward": float(success),
        }

    def inverse_kinematics(self, target, seed=None):
        """Damped least-squares position IK, returning 7 joint positions."""
        target = np.asarray(target, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("target must be a finite XYZ vector")
        q = np.array(self.data.qpos[:7] if seed is None else seed, dtype=float)
        probe = self._ik_probe
        for _ in range(80):
            probe.qpos[:7] = q
            probe.qpos[9:16] = self.data.qpos[9:16]
            mj.mj_forward(self.model, probe)
            err = target - probe.site(self._site).xpos
            if np.linalg.norm(err) < 5e-5:
                return q
            mj.mj_jacSite(
                self.model, probe, self._ik_jacp, self._ik_jacr, self._site
            )
            j = self._ik_jacp[:, :7]
            # Damped least squares avoids violent jumps near a singular pose.
            dq = j.T @ np.linalg.solve(j @ j.T + 2e-4 * self._ik_eye, err)
            q = np.clip(
                q + 0.85 * dq, self.model.jnt_range[:7, 0], self.model.jnt_range[:7, 1]
            )
        raise ValueError(f"Target is outside Panda workspace: {target.tolist()}")

    def _execute(self, target, duration, gap=None, *, return_state=True):
        if not np.isfinite(duration) or not 0.01 <= duration <= 10:
            raise ValueError("Duration must be in [0.01, 10] seconds")
        if gap is None:
            gap = self.command[7]
        q_target = self.inverse_kinematics(target)
        q_start = np.asarray(self.command[:7])
        q_delta = q_target - q_start
        n = ceil(duration * self.control_hz)
        for index in range(1, n + 1):
            t = index / n
            s = t * t * t * (10 + t * (-15 + 6 * t))
            self._ctrl_buffer[:7] = q_start + s * q_delta
            self._ctrl_buffer[7] = gap
            self.data.ctrl[:8] = self._ctrl_buffer
            self._profile["control_updates"] += 1
            if self.reference:
                for _ in range(self.physics_substeps):
                    mj.mj_step(self.model, self.data)
            else:
                mj.mj_step(self.model, self.data, nstep=self.physics_substeps)
            self._profile["physics_steps"] += self.physics_substeps
            self._update_lifted()
        self.command = (*q_target, float(gap))
        self.turns += 1
        if self.data.warning.number.any() or not np.isfinite(self.data.qpos).all():
            raise RuntimeError("Panda simulation became unstable")
        return self.state() if return_state else None

    def _update_lifted(self):
        if (
            self.lifted
            or self.data.qpos[11] <= 0.075
            or self.data.qpos[7] + self.data.qpos[8] >= 0.03
        ):
            return
        touched = set()
        for a, b in self.data.contact.geom:
            if a == self._cube:
                touched.add(self.model.geom_bodyid[b])
            if b == self._cube:
                touched.add(self.model.geom_bodyid[a])
        self.lifted = self._finger_bodies <= touched

    def execute_joint_chunk(
        self,
        targets,
        *,
        physics=True,
        dt=None,
        render_every=0,
        render_callback=None,
        return_states=False,
    ):
        """Execute a pre-interpolated Panda action chunk.

        ``targets`` has shape ``[time, 8]`` for seven joint targets followed by
        gripper gap, or ``[time, 7]`` when the current gap should be held. In
        dynamic mode each target is applied once and the configured number of
        MuJoCo substeps is advanced. In kinematic mode the chunk is passed to
        :meth:`playback_qpos`, which skips dynamics and contact solving.
        """

        if type(render_every) is not int or render_every < 0:
            raise ValueError("render_every must be a non-negative integer")
        if render_callback is not None and render_every == 0:
            raise ValueError("render_every must be positive when a callback is set")
        values = validate_trajectory(targets)
        if values.shape[1] not in (7, 8):
            raise ValueError("joint chunk must have width 7 or 8")
        if not physics:
            return self.playback_qpos(
                values if values.shape[1] == 8 else np.column_stack(
                    (values, np.full(len(values), self.command[7]))
                ),
                dt=dt,
                render_every=render_every,
                render_callback=render_callback,
                return_states=return_states,
            )
        if dt is not None:
            raise ValueError("dt is controlled by the MuJoCo physics timestep")
        gap = float(self.command[7])
        states = [] if return_states else None
        for index, target in enumerate(values):
            self._ctrl_buffer[:7] = target[:7]
            if values.shape[1] == 8:
                gap = float(target[7])
            self._ctrl_buffer[7] = gap
            self.data.ctrl[:8] = self._ctrl_buffer
            self._profile["control_updates"] += 1
            if self.reference:
                for _ in range(self.physics_substeps):
                    mj.mj_step(self.model, self.data)
            else:
                mj.mj_step(self.model, self.data, nstep=self.physics_substeps)
            self._profile["physics_steps"] += self.physics_substeps
            self._update_lifted()
            if render_callback is not None and index % render_every == 0:
                render_callback(self, index)
            if states is not None:
                states.append(self.state())
        self.command = (*self._ctrl_buffer[:7].copy(), gap)
        self.turns += 1
        if self.data.warning.number.any() or not np.isfinite(self.data.qpos).all():
            raise RuntimeError("Panda simulation became unstable")
        return states if states is not None else self.state()

    def predict_joint_chunk(self, targets, *, physics=False, source_data=None):
        """Predict a joint chunk on an independent ``MjData`` branch.

        The live environment is never mutated. Kinematic prediction is the
        default because it is cheap enough to overlap with real execution and
        rendering. Dynamic prediction is available for accuracy checks, but it
        duplicates the physical rollout and should not be used as a speed path.
        """

        values = validate_trajectory(targets)
        if values.shape[1] not in (7, 8):
            raise ValueError("joint chunk must have width 7 or 8")
        branch = source_data if source_data is not None else mj.MjData(self.model)
        if source_data is None:
            copy_data(mj, branch, self.model, self.data)
        elif getattr(branch, "model", None) is not self.model:
            raise ValueError("source_data belongs to another model")
        if not physics:
            trajectory = np.repeat(branch.qpos[None, :], len(values), axis=0)
            trajectory[:, :7] = values[:, :7]
            if values.shape[1] == 8:
                trajectory[:, 7:9] = values[:, 7, None]
            else:
                trajectory[:, 7:9] = branch.qpos[7]
            branch.qpos[:] = trajectory[-1]
            mj.mj_forward(self.model, branch)
            return {
                "qpos": branch.qpos.copy(),
                "qvel": branch.qvel.copy(),
                "tcp": branch.site(self._site).xpos.copy(),
                "trajectory": trajectory,
                "time": float(branch.time),
            }
        gap = float(branch.qpos[7])
        samples = []
        for target in values:
            if values.shape[1] == 8:
                gap = float(target[7])
            if physics:
                branch.ctrl[:7] = target[:7]
                branch.ctrl[7] = gap
                mj.mj_step(self.model, branch, nstep=self.physics_substeps)
            else:
                branch.qpos[:7] = target[:7]
                branch.qpos[7:9] = gap
                mj.mj_forward(self.model, branch)
            samples.append(branch.qpos.copy())
        return {
            "qpos": branch.qpos.copy(),
            "qvel": branch.qvel.copy(),
            "tcp": branch.site(self._site).xpos.copy(),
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
        """Replay a precomputed full-state or robot-joint trajectory.

        Width ``nq`` is interpreted as full MuJoCo qpos. Width 8 is interpreted
        as seven Panda joint positions followed by gripper gap. The kinematic
        path calls ``mj_forward`` once per supplied sample and skips controllers,
        integration and contact solving, making it suitable for RUA trajectory
        playback and visual data generation.
        """

        if render_every is None:
            render_every = 0
        if type(render_every) is not int or render_every < 0:
            raise ValueError("render_every must be a non-negative integer")
        if render_callback is not None and render_every == 0:
            raise ValueError("render_every must be positive when a callback is set")
        values = validate_trajectory(trajectory)
        if values.shape[1] not in (8, self.model.nq):
            raise ValueError(f"trajectory width must be 8 or {self.model.nq}")
        if dt is not None and (not np.isfinite(dt) or dt <= 0):
            raise ValueError("dt must be positive")
        states = [] if return_states else None
        for index, sample in enumerate(values):
            if values.shape[1] == self.model.nq:
                self.data.qpos[:] = sample
            else:
                self.data.qpos[:7] = sample[:7]
                self.data.qpos[7:9] = sample[7]
            if dt is not None:
                self.data.time += float(dt)
            mj.mj_forward(self.model, self.data)
            self._profile["forward_calls"] += 1
            self._profile["kinematic_samples"] += 1
            if render_callback is not None and index % render_every == 0:
                render_callback(self, index)
            if states is not None:
                states.append(self.state())
        if values.shape[1] == 8:
            self.command = (*values[-1, :7], float(values[-1, 7]))
            self.data.ctrl[:8] = self.command
        elif values.shape[1] == self.model.nq:
            self.command = (*self.data.qpos[:7].copy(), float(self.data.qpos[7]))
            self.data.ctrl[:8] = self.command
        return states if states is not None else self.state()

    def profile(self):
        """Return low-level execution counters since construction/reset."""

        return dict(self._profile)

    def move_to(self, x, y, z, duration=None, *, return_state=True):
        target = np.array([x, y, z], dtype=float)
        if duration is None:
            duration = max(
                0.3, 2 * np.linalg.norm(target - self.data.site(self._site).xpos)
            )
        return self._execute(target, duration, return_state=return_state)

    def grip(self, close=True, duration=0.20, *, return_state=True):
        return self._execute(
            self.data.site(self._site).xpos,
            duration,
            CLOSED if close else OPEN,
            return_state=return_state,
        )

    def wait(self, seconds=0.12, *, return_state=True):
        return self._execute(
            self.data.site(self._site).xpos, seconds, return_state=return_state
        )

    def execute(self, action, *, return_state=True):
        if not isinstance(action, dict):
            raise ValueError("Expected a tool call dictionary")
        args = action.copy()
        tool = args.pop("tool", None)
        if tool == "move_to":
            return self.move_to(**args, return_state=return_state)
        if tool in ("open", "close"):
            return self.grip(close=tool == "close", **args, return_state=return_state)
        if tool == "wait":
            return self.wait(**args, return_state=return_state)
        raise ValueError(f"Unknown tool: {tool}")

    def observe(
        self, camera="front", *, width=384, height=288, depth=False, mode="full"
    ):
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


def panda_pick_and_place(env):
    x, y = env.metrics()["block"][:2]
    gx, gy = GOAL

    def move(x, y, z, duration):
        return {
            "tool": "move_to",
            "x": float(x),
            "y": float(y),
            "z": z,
            "duration": duration,
        }

    return [
        move(x, y, 0.15, 0.6),
        move(x, y, 0.055, 0.5),
        {"tool": "close"},
        {"tool": "wait", "seconds": 0.12},
        move(x, y, 0.18, 0.55),
        move(gx, gy, 0.18, 0.9),
        move(gx, gy, 0.055, 0.55),
        {"tool": "wait", "seconds": 0.12},
        {"tool": "open"},
        move(gx, gy, 0.20, 0.5),
        {"tool": "wait", "seconds": 0.15},
    ]
