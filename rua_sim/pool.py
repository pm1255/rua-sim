"""Bounded concurrency with one mutable world per worker, no per-batch barrier."""

from concurrent.futures import ThreadPoolExecutor
from itertools import count
import os
from threading import Lock, local

from .env import Workcell, pick_and_place
from .panda_env import PandaWorkcell, panda_pick_and_place
from .panda_scene import PandaConfig
from .scene import SceneConfig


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
        self, workers=4, config=SceneConfig(), *, cache_dir=None, pin_workers=True
    ):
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
        for action in actions:
            env.execute(action)
        return {"seed": seed, **env.state(), **env.metrics()}

    def submit(self, seed, actions=None):
        """Return a Future. Each job resets its worker and runs an isolated episode."""
        if actions is not None:
            actions = tuple(dict(a) for a in actions)
        return self._pool.submit(self._run, seed, actions)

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
        workers=4,
        config=None,
        *,
        cache_dir=None,
        pin_workers=True,
        sleep_mode="configured",
    ):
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
        for action in panda_pick_and_place(env) if actions is None else actions:
            env.execute(action, return_state=False)
        return {"seed": seed, **env.state(), **env.metrics()}

    def submit(self, seed, actions=None):
        if actions is not None:
            actions = tuple(dict(action) for action in actions)
        return self._pool.submit(self._run, seed, actions)

    def close(self):
        self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
