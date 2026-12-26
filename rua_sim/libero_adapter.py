"""Optional adapters for LIBERO environments and pi05-style policies.

The base RUA-Sim install does not import LIBERO, OpenPI, or PyTorch. Those
packages are loaded only when an adapter is constructed, so physics-only users
keep the small dependency surface and fast process startup.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import inspect
from pathlib import Path
from typing import Any, Callable, Mapping


_ROBOSUITE_MUJOCO_PATCHED = False
_FORWARD_DEDUP_CLASSES: set[type] = set()


def _patch_robosuite_mujoco_compat():
    """Make robosuite 1.4's address helpers work with MuJoCo 3.17 arrays.

    The legacy wrapper compares a NumPy scalar from ``jnt_type`` with the
    newer MuJoCo enum using tuple membership. That comparison returns false
    even for a hinge joint. Casting the one-element values to Python ints
    preserves the old API and keeps the patch local to LIBERO construction.
    """
    global _ROBOSUITE_MUJOCO_PATCHED
    if _ROBOSUITE_MUJOCO_PATCHED:
        return
    try:
        import mujoco
        from robosuite.utils.binding_utils import MjData, MjModel
    except ImportError:
        return

    def as_int(value):
        try:
            return int(value)
        except TypeError:
            return int(value[0])

    def get_joint_qpos_addr(self, name):
        joint_id = as_int(self.joint_name2id(name))
        joint_type = as_int(self.jnt_type[joint_id])
        joint_addr = as_int(self.jnt_qposadr[joint_id])
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            ndim = 7
        elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            ndim = 4
        else:
            if joint_type not in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                raise AssertionError(f"unsupported MuJoCo joint type {joint_type}")
            ndim = 1
        return joint_addr if ndim == 1 else (joint_addr, joint_addr + ndim)

    def get_joint_qvel_addr(self, name):
        joint_id = as_int(self.joint_name2id(name))
        joint_type = as_int(self.jnt_type[joint_id])
        joint_addr = as_int(self.jnt_dofadr[joint_id])
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            ndim = 6
        elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            ndim = 3
        else:
            if joint_type not in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                raise AssertionError(f"unsupported MuJoCo joint type {joint_type}")
            ndim = 1
        return joint_addr if ndim == 1 else (joint_addr, joint_addr + ndim)

    MjModel.get_joint_qpos_addr = get_joint_qpos_addr
    MjModel.get_joint_qvel_addr = get_joint_qvel_addr
    if not hasattr(MjData, "qM"):
        # robosuite 1.4 passes ``data.qM`` to the old three-argument
        # ``mj_fullM(model, dst, qM)`` API. MuJoCo 3.17 stores the matrix on
        # the data object and exposes ``mj_fullM(model, data, dst)``.
        MjData.qM = property(lambda self: self._data)
        original_full_m = mujoco.mj_fullM

        def compatible_full_m(model, second, third):
            if hasattr(third, "qpos") and hasattr(third, "qvel"):
                return original_full_m(model, third, second)
            return original_full_m(model, second, third)

        mujoco.mj_fullM = compatible_full_m
    _ROBOSUITE_MUJOCO_PATCHED = True


def _enable_forward_dedup(env):
    """Skip the redundant ``sim.forward`` before a MuJoCo substep.

    Robosuite calls ``sim.forward`` at the top of every control substep even
    though the preceding ``sim.step`` has already produced a fully forwarded
    state.  The controller still receives a normal forward call when it needs
    fresh Jacobians.  The wrapper only consumes the one redundant call after
    each successful ``sim.step`` and leaves all other forward calls unchanged.
    """

    current = env
    seen = set()
    sim = None
    for _ in range(4):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        sim = getattr(current, "sim", None)
        if sim is not None:
            break
        current = getattr(current, "env", None)
    if sim is None:
        return False
    cls = type(sim)
    if cls in _FORWARD_DEDUP_CLASSES:
        sim._rua_forward_dedup = True
        return True
    original_forward = getattr(cls, "forward", None)
    original_step = getattr(cls, "step", None)
    if not callable(original_forward) or not callable(original_step):
        return False

    def dedup_forward(owner, *args, **kwargs):
        if getattr(owner, "_rua_forward_dedup", False) and getattr(
            owner, "_rua_skip_forward", False
        ):
            owner._rua_skip_forward = False
            return None
        return original_forward(owner, *args, **kwargs)

    def mark_after_step(owner, *args, **kwargs):
        result = original_step(owner, *args, **kwargs)
        if getattr(owner, "_rua_forward_dedup", False):
            owner._rua_skip_forward = True
        return result

    try:
        setattr(cls, "forward", dedup_forward)
        setattr(cls, "step", mark_after_step)
    except Exception:
        return False
    _FORWARD_DEDUP_CLASSES.add(cls)
    sim._rua_forward_dedup = True
    sim._rua_skip_forward = False
    return True


class OptionalDependencyError(RuntimeError):
    """Raised when an optional LIBERO or policy dependency is unavailable."""


def load_callable(spec: str) -> Callable[..., Any]:
    """Load ``module:attribute`` and verify that it is callable."""
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError("Expected a callable spec in the form module:attribute")
    module_name, attribute = spec.split(":", 1)
    if not module_name or not attribute:
        raise ValueError("Expected a callable spec in the form module:attribute")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise OptionalDependencyError(
            f"Cannot import {module_name!r}. Install the optional LIBERO/pi05 "
            "dependencies or use a local factory module."
        ) from exc
    value: Any = module
    for name in attribute.split("."):
        value = getattr(value, name)
    if not callable(value):
        raise TypeError(f"{spec!r} does not refer to a callable")
    return value


def _call_factory(factory: Callable[..., Any], **kwargs):
    """Call a user factory while accepting factories with smaller signatures."""
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(**kwargs)
    accepted = {
        key: value
        for key, value in kwargs.items()
        if key in signature.parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
    }
    return factory(**accepted)


def make_libero_env(
    suite: str = "libero_10",
    task_id: int = 0,
    *,
    seed: int | None = None,
    camera_height: int = 256,
    camera_width: int = 256,
    camera_sampling_rate: float | None = None,
    deduplicate_forward: bool = False,
    render_mode: str | None = None,
    env_factory: Callable[..., Any] | None = None,
    **kwargs,
):
    """Construct a LIBERO task or delegate construction to ``env_factory``.

    The default follows the public LIBERO task-suite layout. A factory is
    recommended for forks that expose a different environment constructor.
    """
    if env_factory is not None:
        return _call_factory(
            env_factory,
            suite=suite,
            task_id=task_id,
            seed=seed,
            camera_height=camera_height,
            camera_width=camera_width,
            render_mode=render_mode,
            **kwargs,
        )
    try:
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
    except ImportError as exc:
        raise OptionalDependencyError(
            "LIBERO is not installed. Install the LIBERO environment in the "
            "evaluation container or pass a project-specific --env-factory."
        ) from exc
    _patch_robosuite_mujoco_compat()
    suites = benchmark.get_benchmark_dict()
    if suite not in suites:
        raise KeyError(f"Unknown LIBERO suite {suite!r}. Available: {sorted(suites)}")
    task_suite = suites[suite]()
    if not 0 <= task_id < task_suite.n_tasks:
        raise IndexError(f"task_id {task_id} outside suite with {task_suite.n_tasks} tasks")
    task = task_suite.get_task(task_id)
    # LIBERO stores task names relative to its configured BDDL root. Passing
    # that relative name directly to OffScreenRenderEnv works only when the
    # current working directory happens to be the package root. Resolve it
    # through LIBERO's own path configuration so remote evaluation is stable.
    try:
        from libero.libero import get_libero_path

        bddl_root = Path(get_libero_path("bddl_files"))
    except (AttributeError, KeyError, TypeError):
        bddl_root = Path(__file__).resolve().parent
    bddl = bddl_root / task.problem_folder / task.bddl_file
    options = {
        "bddl_file_name": str(bddl),
        "camera_heights": camera_height,
        "camera_widths": camera_width,
    }
    if render_mode is not None:
        options["render_mode"] = render_mode
    options.update(kwargs)
    env = OffScreenRenderEnv(**options)
    if deduplicate_forward:
        env._rua_forward_dedup_requested = True
        _enable_forward_dedup(env)
    if camera_sampling_rate is not None:
        if camera_sampling_rate <= 0:
            raise ValueError("camera_sampling_rate must be positive")
        # LIBERO's camera observables are sampled once per high-level control
        # step by default.  A lower rate keeps the last frame while MuJoCo and
        # the controller continue to advance, which is the safe render
        # decimation mode used by RUA-LIBERO experiments.
        sampling_timestep = 1.0 / float(camera_sampling_rate)
        for name, observable in getattr(env.env, "_observables", {}).items():
            if name.endswith("_image"):
                observable._sampling_timestep = sampling_timestep
    if seed is not None:
        try:
            env.seed(seed)
        except AttributeError:
            pass
    return env


class LiberoEnvAdapter:
    """Normalize common Gym and LIBERO reset/step protocols."""

    def __init__(self, env: Any, *, task_id: int | None = None, task_name: str = ""):
        self.env = env
        self.task_id = task_id
        self.task_name = task_name
        self._observation = None
        self._last_info: dict[str, Any] = {}
        self._last_reward = 0.0
        self._last_success = False

    @property
    def action_space(self):
        return getattr(self.env, "action_space", None)

    @property
    def observation_space(self):
        return getattr(self.env, "observation_space", None)

    def reset(self, seed: int | None = None):
        try:
            result = self.env.reset(seed=seed) if seed is not None else self.env.reset()
        except TypeError:
            if seed is not None:
                seed_method = getattr(self.env, "seed", None)
                if callable(seed_method):
                    seed_method(seed)
            result = self.env.reset()
        self._last_info = {}
        self._last_reward = 0.0
        self._last_success = False
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], Mapping):
            self._observation, info = result
            self._last_info = dict(info)
        else:
            self._observation = result
        if getattr(self.env, "_rua_forward_dedup_requested", False):
            _enable_forward_dedup(self.env)
        return self._observation

    def step(self, action):
        result = self.env.step(action)
        if not isinstance(result, tuple) or len(result) not in (4, 5):
            raise RuntimeError("LIBERO environment must return a 4- or 5-tuple from step")
        if len(result) == 5:
            observation, reward, terminated, truncated, info = result
            done = bool(terminated or truncated)
        else:
            observation, reward, done, info = result
            terminated, truncated = bool(done), False
        self._observation = observation
        self._last_reward = float(reward)
        self._last_info = dict(info) if isinstance(info, Mapping) else {}
        self._last_success = self._extract_success(self._last_info)
        # LIBERO's raw OffScreenRenderEnv does not consistently put the
        # success flag into ``info``. The official LeRobot wrapper calls
        # ``check_success`` after every step, so do the same here. This also
        # prevents a successful task from consuming the remainder of an
        # action chunk and then being reported as a failure.
        if not self._last_success:
            checker = getattr(self.env, "check_success", None)
            if callable(checker):
                try:
                    self._last_success = bool(checker())
                except Exception:
                    self._last_success = False
        if self._last_success:
            self._last_info["is_success"] = True
            done = True
        return observation, float(reward), bool(done), self._last_info

    def step_chunk(self, actions):
        """Apply a finite action chunk and stop as soon as the episode ends.

        The return value mirrors :meth:`step`, with an additional executed
        action count.  Keeping the loop here gives benchmark runners a single
        place to measure chunk dispatch overhead while preserving the original
        LIBERO step contract.
        """
        last = (self._observation, self._last_reward, False, self._last_info)
        executed = 0
        for action in actions:
            last = self.step(action)
            executed += 1
            if last[2]:
                break
        return (*last, executed)

    def step_chunk_fast(self, actions):
        """Execute a chunk with one lightweight wrapper per raw step.

        LIBERO's raw ``OffScreenRenderEnv.step`` already performs the full
        controller and MuJoCo update.  The regular adapter additionally copies
        the info mapping and runs the generic Gym protocol normalization on
        every substep.  This path keeps the raw observation object, checks
        LIBERO success at the same substep boundary, and performs the adapter
        bookkeeping once per chunk.  It preserves the exact raw action and
        physics sequence.
        """

        values = tuple(actions)
        if not values:
            return self._observation, self._last_reward, False, self._last_info, 0
        observation = self._observation
        reward = self._last_reward
        info = self._last_info
        done = False
        executed = 0
        checker = getattr(self.env, "check_success", None)
        for action in values:
            result = self.env.step(action)
            if not isinstance(result, tuple) or len(result) not in (4, 5):
                raise RuntimeError("LIBERO environment must return a 4- or 5-tuple from step")
            if len(result) == 5:
                observation, reward, terminated, truncated, raw_info = result
                done = bool(terminated or truncated)
            else:
                observation, reward, done, raw_info = result
                done = bool(done)
            info = raw_info if isinstance(raw_info, Mapping) else {}
            executed += 1
            success = self._extract_success(info)
            if not success and callable(checker):
                try:
                    success = bool(checker())
                except Exception:
                    success = False
            if success:
                info = dict(info)
                info["is_success"] = True
                done = True
            if done:
                break
        self._observation = observation
        self._last_reward = float(reward)
        self._last_info = info if isinstance(info, dict) else dict(info)
        self._last_success = bool(self._extract_success(self._last_info))
        return observation, float(reward), bool(done), self._last_info, executed

    def observe(self):
        for name in ("get_observation", "observe"):
            method = getattr(self.env, name, None)
            if callable(method):
                self._observation = method()
                return self._observation
        return self._observation

    def metrics(self):
        success = self._last_success
        for name in ("get_success", "is_success"):
            method = getattr(self.env, name, None)
            if callable(method):
                try:
                    success = bool(method())
                except TypeError:
                    pass
                break
        return {
            "success": bool(success),
            "reward": float(self._last_info.get("reward", self._last_reward)),
            "info": dict(self._last_info),
        }

    @staticmethod
    def _extract_success(info: Mapping[str, Any]) -> bool:
        for key in ("success", "is_success", "task_success"):
            if key in info:
                return bool(info[key])
        return False

    def close(self):
        close = getattr(self.env, "close", None)
        if callable(close):
            close()


class Pi05PolicyAdapter:
    """Call a pi05/OpenPI policy through a small stable interface."""

    def __init__(self, policy: Any, *, device: str = "cpu"):
        self.policy = policy
        self.device = device

    @classmethod
    def from_factory(
        cls,
        factory: str | Callable[..., Any],
        *,
        checkpoint: str | None = None,
        device: str = "cpu",
        **kwargs,
    ):
        callable_factory = load_callable(factory) if isinstance(factory, str) else factory
        policy = _call_factory(
            callable_factory, checkpoint=checkpoint, device=device, **kwargs
        )
        return cls(policy, device=device)

    def act(self, observation):
        for name in ("predict", "act", "infer"):
            method = getattr(self.policy, name, None)
            if callable(method):
                output = method(observation)
                return self._unwrap_action(output)
        if callable(self.policy):
            return self._unwrap_action(self.policy(observation))
        raise TypeError("pi05 policy must expose predict, act, infer, or __call__")

    def act_chunk(self, observation):
        """Return a policy-provided action chunk when one is available.

        Policies that only expose the standard single-action API remain
        supported and produce a one-action chunk.  This avoids silently
        calling a large vision-language policy multiple times when it already
        returned a complete chunk.
        """
        for name in (
            "predict_chunk",
            "act_chunk",
            "infer_chunk",
            "select_action_chunk",
        ):
            method = getattr(self.policy, name, None)
            if callable(method):
                return self._normalize_chunk(self._unwrap_action(method(observation)))
        return self._normalize_chunk(self.act(observation))

    @staticmethod
    def _unwrap_action(output):
        if isinstance(output, Mapping):
            for key in ("action", "actions", "command"):
                if key in output:
                    return output[key]
        if isinstance(output, tuple) and output:
            return output[0]
        return output

    @staticmethod
    def _normalize_chunk(output):
        """Convert common tensor/array outputs to an iterable action chunk."""
        try:
            import torch
        except ImportError:
            torch = None
        if torch is not None and isinstance(output, torch.Tensor):
            output = output.detach().cpu().numpy()
        elif hasattr(output, "detach") and hasattr(output, "cpu"):
            output = output.detach().cpu().numpy()
        try:
            import numpy as np

            array = np.asarray(output)
        except Exception:
            return [output]
        if array.ndim == 0:
            return [array.item()]
        if array.ndim == 1:
            return [array]
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        return [item for item in array]

    def close(self):
        close = getattr(self.policy, "close", None)
        if callable(close):
            close()


@dataclass(frozen=True)
class BenchmarkDependencyInfo:
    suite: str
    task_id: int
    checkpoint: str | None
    device: str

