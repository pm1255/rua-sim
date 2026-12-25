import numpy as np

from rua_sim.panda_env import PandaWorkcell, panda_pick_and_place
from rua_sim.panda_scene import PandaConfig


def test_static_background_preserves_robot_trajectory():
    baseline = PandaWorkcell(PandaConfig(), seed=7)
    optimized = PandaWorkcell(
        PandaConfig(collision_mode="background_static"), seed=7
    )
    assert optimized.model.nq == 16
    assert optimized.model.nv == 15
    assert baseline.model.nq == 100
    assert baseline.model.nv == 87

    for action in panda_pick_and_place(baseline):
        baseline.execute(action)
        optimized.execute(action)

    for name in (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
        "finger_joint1",
        "finger_joint2",
    ):
        first = baseline.model.jnt_qposadr[baseline.model.joint(name).id]
        second = optimized.model.jnt_qposadr[optimized.model.joint(name).id]
        np.testing.assert_allclose(
            baseline.data.qpos[first], optimized.data.qpos[second], atol=1e-10, rtol=0
        )
    assert baseline.metrics()["success"] and optimized.metrics()["success"]
