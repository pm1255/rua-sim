import pytest

from rua_sim import (
    IsaacSimAccelConfig,
    IsaacSimStepScheduler,
    IsaacSimTiming,
    enable_gpu_dynamics,
)


class FakeContext:
    def __init__(self):
        self.calls = []

    def step(self, *, render):
        self.calls.append(render)
        return len(self.calls)


class FakeWorld:
    def __init__(self):
        self.enabled = None

    def set_gpu_dynamics_enabled(self, enabled):
        self.enabled = enabled


def test_isaac_launch_config_is_headless_and_render_light():
    config = IsaacSimAccelConfig(physics_threads=8, render_every=4)
    assert config.launch_config()["headless"]
    assert config.launch_config()["renderer"] == "MinimalRendering"
    assert config.carb_settings()["/persistent/physics/numThreads"] == 8


def test_step_scheduler_renders_only_on_requested_cadence():
    context = FakeContext()
    scheduler = IsaacSimStepScheduler(render_every=3)
    for _ in range(4):
        scheduler.step(context)
    scheduler.step(context, render=True)
    assert context.calls == [False, False, True, False, True]
    assert scheduler.physics_steps == 5 and scheduler.render_steps == 2


def test_gpu_dynamics_and_timing_helpers():
    world = FakeWorld()
    assert enable_gpu_dynamics(world) and world.enabled
    timing = IsaacSimTiming()
    timing.start("physics")
    timing.stop("physics")
    assert timing.summary()["physics"]["count"] == 1

