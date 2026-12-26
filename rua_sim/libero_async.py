"""Asynchronous speculative execution for LIBERO action chunks.

The authoritative LIBERO environment remains the source of truth.  A second
private environment receives a copy of the MuJoCo state and rolls the current
chunk without camera observables.  It can therefore prepare the next policy
input while the authoritative environment performs its real step loop.  The
predicted action is committed only when the two states agree.

This module is optional.  It imports LIBERO and MuJoCo only when an executor
is constructed, so the base package remains importable without either stack.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Mapping

import numpy as np


def _copy_value(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return {key: _copy_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_value(item) for item in value)
    return value


def _capture_data_arrays(data):
    """Copy mutable MuJoCo arrays, including solver warm-start buffers."""

    snapshot = {}
    for name in dir(data):
        try:
            value = getattr(data, name)
        except (AttributeError, TypeError):
            continue
        if isinstance(value, np.ndarray) and value.size:
            snapshot[name] = value.copy()
    return snapshot


def _contact_signature(env):
    """Return a stable contact signature when the backend exposes contacts."""

    try:
        data = env.sim.data
        contacts = []
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            geom1 = getattr(contact, "geom1", None)
            geom2 = getattr(contact, "geom2", None)
            if geom1 is not None and geom2 is not None:
                contacts.append(tuple(sorted((int(geom1), int(geom2)))))
        return tuple(sorted(contacts))
    except (AttributeError, TypeError, IndexError):
        return None


@dataclass(frozen=True)
class LiberoAsyncResult:
    """Timing and validation information for one action chunk."""

    observation: Any
    actual_observation: Any
    next_actions: Any
    accepted: bool
    replan_required: bool
    deviation: float
    state_deviation: float
    threshold: float
    preview_seconds: float
    policy_seconds: float
    execution_seconds: float
    post_execution_wait_seconds: float
    overlap_seconds: float
    preview_error: str | None = None

    def as_dict(self):
        return {
            "accepted": bool(self.accepted),
            "replan_required": bool(self.replan_required),
            "deviation": float(self.deviation),
            "state_deviation": float(self.state_deviation),
            "threshold": float(self.threshold),
            "preview_seconds": float(self.preview_seconds),
            "policy_seconds": float(self.policy_seconds),
            "execution_seconds": float(self.execution_seconds),
            "post_execution_wait_seconds": float(self.post_execution_wait_seconds),
            "overlap_seconds": float(self.overlap_seconds),
            "next_action_ready": self.next_actions is not None,
            "preview_error": self.preview_error,
        }


class LiberoAsyncChunkExecutor:
    """Run a policy call on a private LIBERO preview during real execution.

    Parameters
    ----------
    real
        A :class:`rua_sim.libero_adapter.LiberoEnvAdapter` wrapping the
        authoritative environment.
    shadow
        A second environment for the same task and scene.  It is initialized
        once and synchronized from the authoritative MuJoCo state before each
        preview.
    policy
        Object exposing ``act_chunk(observation)``.  The call is made on the
        preview worker and is discarded when the state check fails.
    camera_size
        Size used for predicted RGB observations.  The real observation's
        image shape is used when possible.
    """

    def __init__(
        self,
        real,
        shadow,
        policy,
        *,
        workers: int = 1,
        camera_size: tuple[int, int] = (256, 256),
        render_prediction: bool = True,
    ):
        if workers != 1:
            raise ValueError("LIBERO shadow execution currently requires one worker")
        self.real = real
        self.shadow = shadow
        self.policy = policy
        self.camera_size = tuple(int(value) for value in camera_size)
        if len(self.camera_size) != 2 or min(self.camera_size) < 1:
            raise ValueError("camera_size must contain positive height and width")
        self.render_prediction = bool(render_prediction)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rua-libero")
        self._closed = False
        self._disable_shadow_images()
        self.stats = {
            "chunks": 0,
            "accepted": 0,
            "rejected": 0,
            "replans": 0,
            "preview_errors": 0,
            "preview_seconds": 0.0,
            "policy_seconds": 0.0,
            "execution_seconds": 0.0,
            "post_execution_wait_seconds": 0.0,
            "overlap_seconds": 0.0,
        }

    def _disable_shadow_images(self):
        inner = getattr(self.shadow.env, "env", self.shadow.env)
        for name, observable in getattr(inner, "_observables", {}).items():
            if not str(name).endswith("_image"):
                continue
            setter = getattr(observable, "set_enabled", None)
            if callable(setter):
                setter(False)
            setter = getattr(observable, "set_active", None)
            if callable(setter):
                setter(False)
            if hasattr(observable, "_enabled"):
                observable._enabled = False
            if hasattr(observable, "_active"):
                observable._active = False

    def _copy_state_to_shadow(self, state, data_snapshot=None):
        copied = deepcopy(state)
        self.shadow.env.sim.set_state(copied)
        if data_snapshot:
            target_data = self.shadow.env.sim.data
            for name, value in data_snapshot.items():
                try:
                    target = getattr(target_data, name)
                    target[...] = value
                except (AttributeError, TypeError, ValueError):
                    continue
        self.shadow.env.sim.forward()
        # Robosuite OSC controllers cache Jacobians, mass matrices, joint
        # state and end-effector pose outside ``MjData``.  Refresh those
        # caches after copying the MuJoCo state, otherwise a shadow rollout
        # starts with the shadow environment's previous controller state.
        current = self.shadow.env
        robots = None
        for _ in range(4):
            robots = getattr(current, "robots", None)
            if robots is not None:
                break
            current = getattr(current, "env", None)
        for robot in robots or ():
            controller = getattr(robot, "controller", None)
            updater = getattr(controller, "update", None)
            if callable(updater):
                try:
                    updater(force=True)
                except TypeError:
                    updater()
        # Robosuite's step counter is bookkeeping rather than physical state.
        # Keep it aligned when the wrapper exposes one.
        for name in ("_elapsed_steps", "_step_count"):
            if hasattr(self.real.env, name) and hasattr(self.shadow.env, name):
                try:
                    setattr(self.shadow.env, name, getattr(self.real.env, name))
                except Exception:
                    pass

    def _get_shadow_observation(self, base_observation):
        inner = getattr(self.shadow.env, "env", self.shadow.env)
        getter = getattr(inner, "_get_observations", None)
        if callable(getter):
            try:
                observation = getter(force_update=True)
            except TypeError:
                observation = getter()
        else:
            observation = self.shadow.observe()
        if not isinstance(observation, Mapping):
            observation = base_observation
        result = _copy_value(observation)
        if not isinstance(result, dict):
            result = dict(result)
        if self.render_prediction:
            height, width = self.camera_size
            camera_names = {
                "agentview_image": "agentview",
                "robot0_eye_in_hand_image": "robot0_eye_in_hand",
            }
            for key, camera in camera_names.items():
                if not isinstance(base_observation, Mapping) or key not in base_observation:
                    continue
                try:
                    frame = self.shadow.env.sim.render(
                        camera_name=camera, width=width, height=height
                    )
                    # ``MjSim.render`` already uses the same orientation as
                    # the raw LIBERO image observable.  The LeRobot adapter
                    # applies its existing flip later, exactly as in the
                    # baseline path.
                    result[key] = np.asarray(frame).copy()
                except Exception:
                    result[key] = _copy_value(base_observation[key])
        else:
            for key, value in base_observation.items():
                if str(key).endswith("_image"):
                    result[key] = _copy_value(value)
        return result

    def _preview(self, state, data_snapshot, actions, base_observation):
        started = perf_counter()
        self._copy_state_to_shadow(state, data_snapshot)
        done = False
        for action in actions:
            _, _, done, _ = self.shadow.step(action)
            if done:
                break
        observation = self._get_shadow_observation(base_observation)
        qpos = np.asarray(self.shadow.env.sim.data.qpos, dtype=float).copy()
        qvel = np.asarray(self.shadow.env.sim.data.qvel, dtype=float).copy()
        contacts = _contact_signature(self.shadow.env)
        return {
            "observation": observation,
            "qpos": qpos,
            "qvel": qvel,
            "contacts": contacts,
            "preview_seconds": perf_counter() - started,
        }

    def _preview_and_policy(self, state, data_snapshot, actions, base_observation):
        preview = self._preview(state, data_snapshot, actions, base_observation)
        started = perf_counter()
        next_actions = self._call_policy(preview["observation"])
        preview["next_actions"] = next_actions
        preview["policy_seconds"] = perf_counter() - started
        return preview

    def _call_policy(self, observation):
        method = getattr(self.policy, "act_chunk", None)
        if callable(method):
            return method(observation)
        if callable(self.policy):
            return self.policy(observation)
        raise TypeError("policy must expose act_chunk(observation) or be callable")

    @staticmethod
    def _state_deviation(actual_env, prediction):
        actual_qpos = np.asarray(actual_env.env.sim.data.qpos, dtype=float)
        actual_qvel = np.asarray(actual_env.env.sim.data.qvel, dtype=float)
        qpos_error = float(np.linalg.norm(actual_qpos - prediction["qpos"]))
        qvel_error = float(np.linalg.norm(actual_qvel - prediction["qvel"]))
        return qpos_error, qvel_error

    def execute(
        self,
        actions,
        observation,
        *,
        threshold: float = 0.03,
        replan: Callable[[Any], Any] | None = None,
    ):
        """Execute one real chunk while preparing the next action chunk.

        ``replan`` receives the authoritative observation when the preview is
        rejected or the worker fails.  If it is omitted, ``policy.act_chunk``
        is called on that authoritative observation.
        """

        if self._closed:
            raise RuntimeError("executor is closed")
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and non-negative")
        values = tuple(actions)
        if not values:
            raise ValueError("actions must contain at least one action")

        # MjSimState is mutable in some robosuite versions.  Copy it before
        # the authoritative environment starts mutating its data object.
        state = deepcopy(self.real.env.sim.get_state())
        data_snapshot = {}
        source_data = self.real.env.sim.data
        data_snapshot = _capture_data_arrays(source_data)
        worker_started = perf_counter()
        future: Future = self._pool.submit(
            self._preview_and_policy, state, data_snapshot, values, observation
        )
        execution_started = perf_counter()
        actual_observation, reward, done, info, executed = self.real.step_chunk(values)
        execution_seconds = perf_counter() - execution_started

        wait_started = perf_counter()
        preview_error = None
        try:
            preview = future.result()
        except BaseException as exc:
            preview = None
            preview_error = f"{type(exc).__name__}: {exc}"
        post_execution_wait = perf_counter() - wait_started
        worker_total = perf_counter() - worker_started

        accepted = False
        deviation = float("inf")
        state_deviation = float("inf")
        next_actions = None
        if preview is not None:
            qpos_error, qvel_error = self._state_deviation(self.real, preview)
            deviation = qpos_error
            state_deviation = max(qpos_error, qvel_error)
            actual_contacts = _contact_signature(self.real.env)
            contacts_match = (
                preview["contacts"] is None
                or actual_contacts is None
                or preview["contacts"] == actual_contacts
            )
            accepted = state_deviation <= float(threshold) and contacts_match
            if accepted:
                next_actions = preview.get("next_actions")

        if not accepted:
            self.stats["rejected"] += 1
            self.stats["replans"] += 1
            if replan is not None:
                next_actions = replan(actual_observation)
            else:
                next_actions = self._call_policy(actual_observation)
        else:
            self.stats["accepted"] += 1

        preview_seconds = float(preview.get("preview_seconds", 0.0)) if preview else 0.0
        policy_seconds = float(preview.get("policy_seconds", 0.0)) if preview else 0.0
        overlap = max(0.0, min(execution_seconds, worker_total))
        self.stats["chunks"] += 1
        self.stats["preview_seconds"] += preview_seconds
        self.stats["policy_seconds"] += policy_seconds
        self.stats["execution_seconds"] += execution_seconds
        self.stats["post_execution_wait_seconds"] += post_execution_wait
        self.stats["overlap_seconds"] += overlap
        result = LiberoAsyncResult(
            observation=actual_observation,
            actual_observation=actual_observation,
            next_actions=next_actions,
            accepted=accepted,
            replan_required=not accepted,
            deviation=deviation,
            state_deviation=state_deviation,
            threshold=float(threshold),
            preview_seconds=preview_seconds,
            policy_seconds=policy_seconds,
            execution_seconds=execution_seconds,
            post_execution_wait_seconds=post_execution_wait,
            overlap_seconds=overlap,
            preview_error=preview_error,
        )
        return result, reward, done, info, executed

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
