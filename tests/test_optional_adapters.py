import sys
import types

import numpy as np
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


def test_libero_adapter_executes_action_chunk_until_done():
    env = LiberoEnvAdapter(FakeEnv(), task_id=3)
    env.reset()
    observation, reward, done, info, executed = env.step_chunk(
        [np.array([1]), np.array([2]), np.array([3])]
    )
    assert observation["step"] == 2
    assert reward == 0.0
    assert done is True
    assert info["success"] is True
    assert executed == 2


def test_policy_adapter_unwraps_action_mapping():
    policy = Pi05PolicyAdapter(lambda observation: {"action": observation + 1})
    assert policy.act(3) == 4


def test_policy_adapter_normalizes_action_chunk():
    class ChunkPolicy:
        def predict_chunk(self, observation):
            return {"actions": np.array([[1.0, 2.0], [3.0, 4.0]])}

    chunk = Pi05PolicyAdapter(ChunkPolicy()).act_chunk(None)
    assert len(chunk) == 2
    np.testing.assert_array_equal(chunk[0], np.array([1.0, 2.0]))


def test_load_callable_reports_missing_module():
    with pytest.raises(OptionalDependencyError):
        load_callable("module_that_does_not_exist_ruarun:factory")

