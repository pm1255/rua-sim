import numpy as np
import pytest

from rua_sim import PandaConfig, PandaRolloutPool, PandaWorkcell, panda_pick_and_place
from rua_sim.pool import affinity_groups, quota_workers_from_text, resolve_workers


def run_episode(env, seed=0):
    env.reset(seed)
    for action in panda_pick_and_place(env):
        env.execute(action)
    return env.metrics()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 9])
def test_panda_pick_place(seed):
    env = PandaWorkcell(seed=seed)
    metrics = run_episode(env, seed)
    assert metrics["success"]
    assert metrics["distance"] < 0.03
    assert metrics["block"][2] == pytest.approx(0.025, abs=0.003)
    assert not env.data.warning.number.any()


def test_panda_native_multistep_matches_reference():
    fast = PandaWorkcell(seed=0)
    reference = PandaWorkcell(seed=0, reference=True)
    for action in panda_pick_and_place(fast):
        fast.execute(action)
        reference.execute(action)
        np.testing.assert_allclose(
            fast.data.qpos, reference.data.qpos, rtol=0, atol=1e-7
        )
        np.testing.assert_allclose(
            fast.data.qvel, reference.data.qvel, rtol=0, atol=1e-7
        )
    assert fast.metrics()["success"] == reference.metrics()["success"]


def test_panda_execute_fast_path_skips_state_copy():
    env = PandaWorkcell(seed=0)
    action = panda_pick_and_place(env)[0]
    assert env.execute(action, return_state=False) is None
    assert env.turns == 1 and env.data.time > 0


def test_panda_snapshot_branch():
    env = PandaWorkcell()
    plan = panda_pick_and_place(env)
    for action in plan[:4]:
        env.execute(action)
    snap = env.snapshot()
    first = env.metrics()["block"].copy()
    env.restore(snap)
    np.testing.assert_array_equal(first, env.metrics()["block"])
    assert env.turns == 4 and env.model is snap.model
    with pytest.raises(ValueError):
        PandaWorkcell(PandaConfig(0)).restore(snap)


def test_panda_pool_isolates_workers():
    with PandaRolloutPool(2) as pool:
        jobs = [pool.submit(i) for i in range(4)]
        results = [job.result() for job in jobs]
    assert all(result["success"] for result in results)
    assert {result["seed"] for result in results} == {0, 1, 2, 3}


def test_affinity_groups_are_deterministic():
    assert affinity_groups(5, [44, 45]) == ((44,), (45,), (44,), (45,), (44,))


def test_cpu_quota_resolves_workers():
    assert quota_workers_from_text("200000 100000") == 2
    assert quota_workers_from_text("max 100000") is None
    assert resolve_workers(3) == 3


def test_panda_pool_auto_sleep_policy():
    with PandaRolloutPool(4, sleep_mode="auto") as low:
        assert low.config.sleep
    with PandaRolloutPool(8, sleep_mode="auto") as high:
        assert not high.config.sleep


def test_panda_models_are_shared_and_data_is_private():
    first, second = PandaWorkcell(), PandaWorkcell()
    assert first.model is second.model
    assert first.data is not second.data
    original = second.data.qpos.copy()
    first.execute(panda_pick_and_place(first)[0])
    np.testing.assert_array_equal(original, second.data.qpos)


def test_panda_cache(tmp_path):
    env = PandaWorkcell(cache_dir=tmp_path)
    assert list(tmp_path.glob("panda-*.mjb"))
    assert run_episode(env)["success"]
