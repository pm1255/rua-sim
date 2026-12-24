import time

import mujoco as mj
import numpy as np
import pytest

from rua_sim import (
    ActiveRegion,
    ActiveSet,
    BranchBatch,
    ContinuousRolloutScheduler,
    PandaWorkcell,
    TraceCollector,
)
from rua_sim.backend import CPUBackend, available_backends


def test_branch_batch_copies_and_steps_private_states():
    env = PandaWorkcell(seed=0)
    batch = BranchBatch(env.model, capacity=2)
    branches = batch.fork(env.data, 2)
    assert batch.size == 2 and branches[0] is not branches[1]
    original = branches[1].qpos.copy()
    branches[0].qpos[9] += 0.01
    assert branches[0].qpos[9] != branches[1].qpos[9]
    mj.mj_forward(env.model, branches[0])
    snap = batch.snapshot(0)
    branches[0].qpos[9] += 0.03
    batch.restore(snap, index=0)
    np.testing.assert_array_equal(branches[0].qpos, snap.data.qpos)
    np.testing.assert_array_equal(branches[1].qpos, original)


def test_branch_batch_rejects_other_model():
    first, second = PandaWorkcell(), PandaWorkcell()
    # The cache normally shares a model, so use a distinct configuration.
    second = PandaWorkcell(config=second.config.__class__(distractors=0))
    with pytest.raises(ValueError):
        BranchBatch(first.model).fork(second.data)


def test_active_region_selects_geometry_and_is_conservative():
    env = PandaWorkcell(seed=0)
    points = np.vstack((env.data.site("tcp").xpos, env.data.qpos[9:12]))
    region = ActiveRegion.from_points(points, margin=0.20)
    active = ActiveSet(env.model, env.data, region)
    assert active.geom_ids
    assert active.render_mask().dtype == bool
    assert active.render_mask().sum() == len(active.geom_ids)
    assert active.contains_geom(env.model.geom("cube").id)
    assert all(len(pair) == 2 for pair in active.candidate_pairs)
    report = active.diagnostics()
    assert report["geom_count"] == len(active.geom_ids)


def test_trace_and_scheduler_record_queue_and_rollout():
    trace = TraceCollector()
    with trace.stage("test"):
        time.sleep(0.001)
    with ContinuousRolloutScheduler(2, trace=trace) as scheduler:
        jobs = [scheduler.submit(lambda value: value * 2, i) for i in range(4)]
        assert [job.result() for job in jobs] == [0, 2, 4, 6]
        stats = scheduler.stats()
    assert stats["completed"] == 4
    assert stats["failed"] == 0
    assert stats["trace"]["queue_wait"]["count"] == 4
    assert stats["trace"]["rollout"]["count"] == 4
    assert "test" in trace.summary()


def test_scheduler_counts_failures():
    with ContinuousRolloutScheduler(1) as scheduler:
        future = scheduler.submit(lambda: (_ for _ in ()).throw(ValueError("bad")))
        with pytest.raises(ValueError):
            future.result()
        assert scheduler.stats()["failed"] == 1


def test_cpu_backend_and_discovery():
    env = PandaWorkcell(seed=0)
    CPUBackend().step(env.model, env.data, nstep=1)
    assert env.data.time > 0
    infos = available_backends()
    assert infos[0].name == "cpu" and infos[0].available

