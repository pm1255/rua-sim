"""Bounded concurrency with one mutable world per worker, no per-batch barrier."""

from concurrent.futures import ThreadPoolExecutor
from itertools import count
import math
import os
from threading import Lock, local

import numpy as np

from .env import Workcell, pick_and_place
from .panda_env import PandaWorkcell, panda_pick_and_place
from .panda_scene import PandaConfig
from .scene import SceneConfig


def quota_workers_from_text(value):
    """Convert a cgroup v2 ``cpu.max`` value to usable worker count."""
    fields = str(value).strip().split()
    if not fields or fields[0] == "max":
        return None
    if len(fields) < 2:
        return None
    try:
        quota, period = int(fields[0]), int(fields[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, math.ceil(quota / period))


def quota_workers():
    """Return the cgroup CPU quota as a worker count when available."""
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            value = open(path, encoding="utf-8").read()
        except OSError:
            continue
        if path.endswith("cpu.cfs_quota_us"):
            try:
                quota = int(value.strip())
                period = int(
                    open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8").read()
                )
                value = f"{quota} {period}"
            except (OSError, ValueError):
                continue
        result = quota_workers_from_text(value)
        if result is not None:
            return result
    return None


def resolve_workers(workers=None, *, maximum=4):
    """Resolve an explicit count or select a safe count from cgroup quota."""
    if workers is None or workers == "auto":
        quota = quota_workers()
        if quota is not None:
            return min(maximum, quota)
        if hasattr(os, "sched_getaffinity"):
            return min(maximum, max(1, len(os.sched_getaffinity(0))))
        return maximum
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer or auto")
    return workers


def affinity_groups(workers, affinity=None):
    """Assign one allowed CPU to each worker in round-robin order.

    MuJoCo physics calls are single-threaded per environment. Pinning each
    rollout worker to one CPU avoids migration and makes throughput comparisons
    less sensitive to scheduler decisions. The helper returns empty groups on
    platforms without Linux affinity support.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if affinity is None:
        if not hasattr(os, "sched_getaffinity"):
            return ()
        affinity = sorted(os.sched_getaffinity(0))
    cores = tuple(int(core) for core in affinity)
    if not cores:
        return ()
    return tuple((cores[index % len(cores)],) for index in range(workers))


def worker_affinity_initializer(workers, affinity=None):
    """Return a safe ThreadPoolExecutor initializer for CPU pinning."""
    groups = affinity_groups(workers, affinity)
    if not groups or not hasattr(os, "sched_setaffinity"):
        return None
    next_worker = count()
    lock = Lock()

    def initialize():
        with lock:
            index = next(next_worker)
        try:
            os.sched_setaffinity(0, set(groups[index % len(groups)]))
        except (AttributeError, OSError, PermissionError):
            # Keep the pool usable on restricted containers and non-Linux hosts.
            pass

    return initialize


class RolloutPool:
    def __init__(
        self, workers=None, config=SceneConfig(), *, cache_dir=None, pin_workers=False
    ):
        workers = resolve_workers(workers)
        self.config = config
        self.cache_dir = cache_dir
        self._local = local()
        # Compile/settle once before any workers can race on the first request.
        Workcell(config, cache_dir=cache_dir)
        initializer = (
            worker_affinity_initializer(workers) if pin_workers else None
        )
        self._pool = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="rua",
            initializer=initializer,
        )

    def _run(self, seed, actions):
        if not hasattr(self._local, "env"):
            self._local.env = Workcell(self.config, cache_dir=self.cache_dir)
        env = self._local.env
        env.reset(seed)
        if actions is None:
            actions = pick_and_place(env)
        env.execute_chunk(actions)
        return {"seed": seed, **env.state(), **env.metrics()}

    def submit(self, seed, actions=None):
        """Return a Future. Each job resets its worker and runs an isolated episode."""
        if actions is not None:
            actions = tuple(dict(a) for a in actions)
        return self._pool.submit(self._run, seed, actions)

    def _run_task_chunk(self, seed, targets, physics):
        if not hasattr(self._local, "env"):
            self._local.env = Workcell(self.config, cache_dir=self.cache_dir)
        env = self._local.env
        env.reset(seed)
        env.execute_task_chunk(targets, physics=physics, return_states=False)
        return {"seed": seed, **env.state(), **env.metrics(), "profile": env.profile()}

    def submit_task_chunk(self, seed, targets, *, physics=True):
        """Submit one pre-interpolated SCARA chunk to the continuous pool."""

        values = np.array(targets, dtype=float, copy=True)
        if values.ndim != 2 or values.shape[1] != 4 or not np.isfinite(values).all():
            raise ValueError("targets must be a finite [time, 4] array")
        return self._pool.submit(self._run_task_chunk, seed, values, bool(physics))

    def close(self):
        self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class PandaRolloutPool:
    """Continuous queue of isolated Panda episodes.

    A worker owns its MjData and is reused across episodes. The shared Panda
    model is read-only. This queue deliberately returns only JSON-friendly
    metrics so an RL actor can transfer results without serializing MjData.
    """

    def __init__(
        self,
        workers=None,
        config=None,
        *,
        cache_dir=None,
        pin_workers=False,
        sleep_mode="configured",
    ):
        workers = resolve_workers(workers)
        if sleep_mode not in {"configured", "auto", "enabled", "disabled"}:
            raise ValueError(
                "sleep_mode must be configured, auto, enabled or disabled"
            )
        if config is not None:
            self.config = config
        elif sleep_mode == "auto":
            # The current server measurements favor sleep through four workers
            # and native no-sleep stepping at higher concurrency. Keep this
            # policy opt-in until a new hardware sweep selects a threshold.
            self.config = PandaConfig(sleep=workers <= 4)
        else:
            self.config = PandaConfig(sleep=sleep_mode != "disabled")
        self.cache_dir = cache_dir
        self._local = local()
        PandaWorkcell(self.config, cache_dir=cache_dir)
        initializer = (
            worker_affinity_initializer(workers) if pin_workers else None
        )
        self._pool = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="rua-panda",
            initializer=initializer,
        )

    def _run(self, seed, actions):
        if not hasattr(self._local, "env"):
            self._local.env = PandaWorkcell(self.config, cache_dir=self.cache_dir)
        env = self._local.env
        env.reset(seed)
        env.execute_chunk(
            panda_pick_and_place(env) if actions is None else actions,
            return_state=False,
        )
        return {"seed": seed, **env.state(), **env.metrics()}

    def submit(self, seed, actions=None):
        if actions is not None:
            actions = tuple(dict(action) for action in actions)
        return self._pool.submit(self._run, seed, actions)

    def _run_joint_chunk(self, seed, targets, physics):
        if not hasattr(self._local, "env"):
            self._local.env = PandaWorkcell(self.config, cache_dir=self.cache_dir)
        env = self._local.env
        env.reset(seed)
        env.execute_joint_chunk(targets, physics=physics, return_states=False)
        return {"seed": seed, **env.state(), **env.metrics(), "profile": env.profile()}

    def submit_joint_chunk(self, seed, targets, *, physics=True):
        """Submit one pre-interpolated Panda chunk to the continuous pool."""

        values = np.array(targets, dtype=float, copy=True)
        if values.ndim != 2 or values.shape[1] not in (7, 8) or not np.isfinite(values).all():
            raise ValueError("targets must be a finite [time, 7] or [time, 8] array")
        return self._pool.submit(self._run_joint_chunk, seed, values, bool(physics))

    def close(self):
        self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
