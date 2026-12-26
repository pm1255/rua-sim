import os
import platform

import numpy as np
import pytest

from rua_sim import (
    AsyncChunkExecutor,
    AsyncPreviewRenderer,
    PandaRolloutPool,
    PandaWorkcell,
    Workcell,
    panda_pick_and_place,
    pick_and_place,
    quintic_blend,
    resample_keyframes,
)


def test_quintic_chunk_has_exact_endpoint_and_no_duplicate_start():
    values = quintic_blend([0.0, 1.0], [1.0, 3.0], 5)
    assert values.shape == (5, 2)
    np.testing.assert_array_equal(values[-1], [1.0, 3.0])
    assert not np.array_equal(values[0], [0.0, 1.0])


def test_resample_keyframes_has_expected_segment_count():
    values = resample_keyframes(
        [[0.0], [1.0], [2.0]], [0.1, 0.2], frequency=10
    )
    assert values.shape == (3, 1)
    np.testing.assert_array_equal(values[[0, -1], 0], [1.0, 2.0])


@pytest.mark.parametrize("factory, plan", [
    (Workcell, pick_and_place),
    (PandaWorkcell, panda_pick_and_place),
])
def test_execute_chunk_matches_segmented_execution(factory, plan):
    chunked = factory(seed=3)
    segmented = factory(seed=3)
    actions = plan(chunked)
    chunked.execute_chunk(actions, return_state=False)
    for action in plan(segmented):
        if isinstance(segmented, PandaWorkcell):
            segmented.execute(action, return_state=False)
        else:
            segmented.execute(action)
    np.testing.assert_allclose(chunked.data.qpos, segmented.data.qpos, atol=1e-10)
    assert chunked.metrics()["success"] == segmented.metrics()["success"]


def test_control_frequency_changes_update_count_but_preserves_panda_success():
    fast = PandaWorkcell(seed=0, control_hz=50)
    fast.execute_chunk(panda_pick_and_place(fast), return_state=False)
    assert fast.metrics()["success"]
    assert fast.profile()["control_updates"] < 300
    assert fast.profile()["physics_steps"] >= 2000


def test_kinematic_playback_skips_physics_steps_and_supports_render_decimation():
    env = PandaWorkcell(seed=0)
    trajectory = np.vstack((env.command, np.asarray(env.command) + 0.01))
    seen = []
    env.playback_qpos(
        trajectory,
        dt=0.01,
        render_every=2,
        render_callback=lambda _env, index: seen.append(index),
    )
    assert seen == [0]
    assert env.profile()["physics_steps"] == 0
    assert env.profile()["kinematic_samples"] == 2
    assert env.data.time == pytest.approx(0.02)


def test_numeric_action_chunks_have_dynamic_and_kinematic_paths():
    panda = PandaWorkcell(seed=0)
    start = np.asarray(panda.command)
    targets = np.vstack((start, start + np.array([0.01, 0, 0, 0, 0, 0, 0, 0])))
    panda.execute_joint_chunk(targets, physics=False, dt=0.01)
    assert panda.profile()["physics_steps"] == 0
    assert panda.profile()["kinematic_samples"] == 2

    workcell = Workcell(seed=0)
    points = np.vstack((workcell.command, np.asarray(workcell.command)))
    workcell.execute_task_chunk(points, physics=True)
    assert workcell.profile()["control_updates"] == 2
    assert workcell.profile()["physics_steps"] == 10


def test_parallel_pool_accepts_numeric_joint_chunks():
    env = PandaWorkcell(seed=0)
    targets = np.tile(np.asarray(env.command), (3, 1))
    with PandaRolloutPool(workers=2) as pool:
        result = pool.submit_joint_chunk(0, targets, physics=False).result()
    assert result["profile"]["physics_steps"] == 0
    assert result["profile"]["kinematic_samples"] == 3


def test_async_speculation_accepts_small_error_and_replans_large_error():
    env = PandaWorkcell(seed=0)
    start = np.asarray(env.command)
    target = start.copy()
    target[0] += 0.02
    chunk = np.linspace(start, target, 8)
    with AsyncChunkExecutor(env, workers=2) as runner:
        accepted = runner.execute_joint_chunk(
            chunk,
            threshold=0.5,
            next_policy=lambda preview: preview["trajectory"].shape,
        )
    assert accepted.accepted
    assert accepted.next_action == (8, env.model.nq)

    env.reset(0)
    with AsyncChunkExecutor(env, workers=2) as runner:
        rejected = runner.execute_joint_chunk(
            chunk,
            threshold=0.0,
            replan=lambda _state: "fresh-plan",
        )
    assert rejected.replan_required
    assert rejected.next_action == "fresh-plan"


def test_async_dynamic_preview_matches_the_same_chunk():
    env = PandaWorkcell(seed=0)
    start = np.asarray(env.command)
    target = start.copy()
    target[0] += 0.01
    chunk = np.linspace(start, target, 6)
    with AsyncChunkExecutor(env, workers=2, preview_physics=True) as runner:
        result = runner.execute_joint_chunk(chunk, threshold=1e-9, physics=True)
    assert result.accepted
    assert result.deviation == pytest.approx(0.0, abs=1e-12)


@pytest.mark.skipif(
    os.getenv("RUA_TEST_GL") != "1" or platform.system() == "Darwin",
    reason="Requires Linux offscreen OpenGL for the threaded preview renderer",
)
def test_async_preview_renderer_uses_a_dedicated_context():
    env = PandaWorkcell(seed=0)
    start = np.asarray(env.command)
    prediction = env.predict_joint_chunk(np.tile(start, (2, 1)))
    frames = []
    with AsyncPreviewRenderer(env.model) as renderer:
        future = renderer.submit(
            prediction,
            width=64,
            height=64,
            mode="flat",
            frame_callback=lambda frame, index: frames.append((index, frame["rgb"].shape)),
        )
        assert future.result() == 2
    assert frames == [(0, (64, 64, 3)), (1, (64, 64, 3))]

