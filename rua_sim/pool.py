"""Bounded concurrency with one mutable world per worker, no per-batch barrier."""

from concurrent.futures import ThreadPoolExecutor
from threading import local

from .env import Workcell, pick_and_place
from .panda_env import PandaWorkcell, panda_pick_and_place
from .panda_scene import PandaConfig
from .scene import SceneConfig


class RolloutPool:
    def __init__(self, workers=4, config=SceneConfig(), *, cache_dir=None):
        self.config = config
        self.cache_dir = cache_dir
        self._local = local()
        # Compile/settle once before any workers can race on the first request.
        Workcell(config, cache_dir=cache_dir)
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rua")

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

    def __init__(self, workers=4, config=None, *, cache_dir=None):
        self.config = config or PandaConfig()
        self.cache_dir = cache_dir
        self._local = local()
        PandaWorkcell(self.config, cache_dir=cache_dir)
        self._pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="rua-panda"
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
