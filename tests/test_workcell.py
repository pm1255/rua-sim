import numpy as np
import pytest

from rua_sim import RolloutPool, Workcell, SceneConfig, pick_and_place
from rua_sim.scene import compile_model


def test_model_is_shared_but_rollouts_are_independent():
    a = Workcell()
    b = Workcell()
    assert a.model is b.model
    assert a.data is not b.data
    before = b.data.qpos.copy()
    a.execute(pick_and_place(a)[0])
    np.testing.assert_array_equal(before, b.data.qpos)
    assert b.turns == 0
    assert "block" not in b.state()
    assert b._camera is None


def test_reset_restores_only_simulation_state():
    env = Workcell(seed=14)
    initial = env.data.qpos.copy()
    for action in pick_and_place(env):
        env.execute(action)
    assert env.metrics()["success"]
    env.reset(15)
    assert not np.array_equal(initial, env.data.qpos)
    env.reset(14)
    np.testing.assert_array_equal(initial, env.data.qpos)
    assert env.turns == 0 and env.data.time == 0 and not env.lifted
    assert env.data.nv_awake == 12
    assert env.data.nv_awake < env.model.nv


def test_branches_restore_grasp_and_task_state():
    env = Workcell()
    plan = pick_and_place(env)
    for a in plan[:6]:
        env.execute(a)
    assert env.lifted
    assert env.metrics()["block"][2] > 0.1
    snap = env.snapshot()
    env.grip(False)
    env.wait(0.3)
    assert not env.metrics()["success"] and env.metrics()["block"][2] < 0.03
    ends = []
    for _ in range(2):
        env.restore(snap)
        assert env.turns == 6 and env.lifted
        for a in plan[6:]:
            env.execute(a)
        ends.append(env.data.qpos.copy())
        assert env.metrics()["success"]
    np.testing.assert_array_equal(*ends)
    with pytest.raises(ValueError):
        Workcell(SceneConfig(0)).restore(snap)


@pytest.mark.parametrize("seed", [0, 9, 31])
def test_optimized_against_awake_single_step(seed):
    fast = Workcell(seed=seed)
    slow = Workcell(SceneConfig(sleep=False), seed=seed, reference=True)
    for a in pick_and_place(slow):
        fast.execute(a)
        slow.execute(a)
        np.testing.assert_allclose(
            fast.data.qpos[:13], slow.data.qpos[:13], rtol=0, atol=1e-7
        )
        assert fast.metrics()["success"] == slow.metrics()["success"]
    assert fast.metrics()["distance"] < 0.003 and fast.metrics()["success"]
    assert fast.model.neq == 0  # no grasp welds
    assert not fast.data.warning.number.any()


def test_bad_calls_do_not_advance_physics():
    env = Workcell()
    before = env.data.qpos.copy()
    for action in [
        dict(tool="move_to", x=3, y=0, z=0.1),
        dict(tool="move_to", x=np.nan, y=0, z=0.1),
        dict(tool="wait", seconds=-1),
        dict(tool="invalid"),
    ]:
        with pytest.raises(ValueError):
            env.execute(action)
    assert not env.turns and env.data.time == 0
    np.testing.assert_array_equal(before, env.data.qpos)


def test_gripper_contact_and_release():
    env = Workcell()
    actions = pick_and_place(env)
    for a in actions[:6]:
        env.execute(a)
    m = env.model
    names = {m.geom(i).name for i in env.data.contact.geom.flatten()}
    assert {"cube", "left_pad", "right_pad"} <= names
    assert not env.metrics()["success"]
    env.grip(False)
    env.wait(0.3)
    assert env.metrics()["block"][2] < 0.025


def test_binary_cache(tmp_path):
    full = compile_model(SceneConfig(), tmp_path)
    from_file = compile_model(SceneConfig(), tmp_path)
    assert len(list(tmp_path.glob("*.mjb"))) == 1
    np.testing.assert_array_equal(full.qpos0, from_file.qpos0)
    compile_model(SceneConfig(0), tmp_path)
    assert len(list(tmp_path.glob("*.mjb"))) == 2
    env = Workcell(cache_dir=tmp_path)
    for action in pick_and_place(env):
        env.execute(action)
    assert env.metrics()["success"]


def test_pool_resets_between_jobs():
    with RolloutPool(2) as pool:
        futures = [pool.submit(seed) for seed in range(4)]
        error = pool.submit(4, [{"tool": "bad"}])
        empty = pool.submit(5, [])
        for future in futures:
            assert future.result()["success"]
        with pytest.raises(ValueError):
            error.result()
        assert not empty.result()["lifted"] and empty.result()["time"] == 0


def test_serial_and_native_controls_identical():
    a = Workcell()
    b = Workcell(reference=True)
    for step in pick_and_place(a):
        a.execute(step)
        b.execute(step)
        np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
        np.testing.assert_array_equal(a.data.qvel, b.data.qvel)
