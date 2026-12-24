import os
import numpy as np
import pytest

from rua_sim import Workcell, pick_and_place

pytestmark = pytest.mark.skipif(
    os.getenv("RUA_TEST_GL") != "1",
    reason="Requires offscreen OpenGL. Set RUA_TEST_GL=1.",
)


def test_layered_across_motion_and_reset():
    with Workcell() as env:
        snap = env.snapshot()
        for a in pick_and_place(env):
            env.execute(a)
            for name in ("front", "wrist"):
                expected = env.observe(name, mode="flat", depth=True)
                actual = env.observe(name, mode="layered", depth=True)
                np.testing.assert_array_equal(expected["rgb"], actual["rgb"])
                np.testing.assert_allclose(
                    expected["depth"], actual["depth"], atol=1e-5
                )
        assert env._camera.hits == 11 and env._camera.misses == 1
        assert env.metrics()["success"]
        env.restore(snap)
        img = env.observe(mode="layered")["rgb"]
        assert img.shape == (288, 384, 3)
        assert img.dtype == np.uint8 and img.std() > 10
        np.testing.assert_array_equal(img, env.observe(mode="flat")["rgb"])
        env.reset(17)
        np.testing.assert_array_equal(
            env.observe(mode="layered")["rgb"], env.observe(mode="flat")["rgb"]
        )


def test_depth_shadows_and_multiple_contexts():
    with Workcell() as env:
        full = env.observe("top", mode="full", depth=True)
        assert env.model.vis.quality.offsamples == 0
        assert full["depth"].dtype == np.float32
        assert np.isfinite(full["depth"]).all()
        assert abs(float(full["depth"][180, 150]) - 0.92) < 0.003
        flat = env.observe("top", mode="flat")["rgb"]
        assert np.any(flat != full["rgb"])
        np.testing.assert_array_equal(
            full["rgb"], env.observe("top", mode="full")["rgb"]
        )
    assert env._camera is None


def test_prefetch_fixed_camera_layers():
    with Workcell() as env:
        assert env.prefetch_cameras(("front", "side", "top")) == 3
        image = env.observe("front", mode="layered", depth=True)
        assert image["rgb"].shape == (288, 384, 3)
        assert env._camera.hits == 1 and env._camera.misses == 3
