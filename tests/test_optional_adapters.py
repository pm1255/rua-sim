import sys
import types

import pytest

from rua_sim.libero_adapter import (
    LiberoEnvAdapter,
    Pi05PolicyAdapter,
    OptionalDependencyError,
    load_callable,
)


class FakeEnv:
    def __init__(self):
        self.steps = 0

    def reset(self, seed=None):
        self.steps = 0
        return {"image": seed}

    def step(self, action):
        self.steps += 1
        return {"step": self.steps, "action": action}, 0.0, self.steps >= 2, {"success": self.steps >= 2}


def test_libero_adapter_normalizes_gym4_protocol():
    env = LiberoEnvAdapter(FakeEnv(), task_id=3)
    assert env.reset(7)["image"] == 7
    _, _, done, info = env.step([1, 2])
    assert not done and not info["success"]
    _, _, done, _ = env.step([1, 2])
    assert done and env.metrics()["success"]


def test_policy_adapter_unwraps_action_mapping():
    policy = Pi05PolicyAdapter(lambda observation: {"action": observation + 1})
    assert policy.act(3) == 4


def test_load_callable_reports_missing_module():
    with pytest.raises(OptionalDependencyError):
        load_callable("module_that_does_not_exist_ruarun:factory")

