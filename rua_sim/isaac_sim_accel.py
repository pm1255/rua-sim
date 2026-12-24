"""Isaac Sim acceleration helpers with lazy optional dependencies.

Isaac Sim must be launched before importing most Omniverse modules. This file
therefore contains only plain Python configuration and calls user-provided
simulation objects through small protocols. It can be imported in the base
RUA-Sim environment without Isaac Sim installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any


@dataclass(frozen=True)
class IsaacSimAccelConfig:
    """Safe launch and physics settings for an RL rollout process."""

    headless: bool = True
    disable_viewport_updates: bool = True
    renderer: str = "MinimalRendering"
    physics_gpu: int = 0
    multi_gpu: bool = False
    limit_cpu_threads: int | None = 16
    physics_threads: int | None = None
    enable_gpu_dynamics: bool = True
    render_every: int = 0

    def __post_init__(self):
        if self.physics_gpu < 0:
            raise ValueError("physics_gpu must be non-negative")
        if self.limit_cpu_threads is not None and self.limit_cpu_threads < 1:
            raise ValueError("limit_cpu_threads must be positive or None")
        if self.physics_threads is not None and self.physics_threads < 1:
            raise ValueError("physics_threads must be positive or None")
        if self.render_every < 0:
            raise ValueError("render_every must be non-negative")
        if self.renderer not in {"MinimalRendering", "RayTracedLighting", "RealTimePathTracing"}:
            raise ValueError("unsupported Isaac Sim renderer")

    def launch_config(self) -> dict[str, Any]:
        """Return a dictionary suitable for ``SimulationApp``."""
        config = {
            "headless": self.headless,
            "disable_viewport_updates": self.disable_viewport_updates,
            "renderer": self.renderer,
            "physics_gpu": self.physics_gpu,
            "multi_gpu": self.multi_gpu,
        }
        if self.limit_cpu_threads is not None:
            config["limit_cpu_threads"] = self.limit_cpu_threads
        return config

    def carb_settings(self) -> dict[str, Any]:
        """Return optional Carbonite settings to apply after app launch."""
        settings = {}
        if self.physics_threads is not None:
            settings["/persistent/physics/numThreads"] = self.physics_threads
        return settings


def enable_gpu_dynamics(world: Any, enabled: bool = True) -> bool:
    """Enable PhysX GPU dynamics when the supplied world exposes the API."""
    method = getattr(world, "set_gpu_dynamics_enabled", None)
    if not callable(method):
        raise TypeError(
            "world must expose set_gpu_dynamics_enabled(enabled). "
            "Use the Isaac Sim World or an Isaac Lab simulation wrapper."
        )
    method(bool(enabled))
    return bool(enabled)


class IsaacSimStepScheduler:
    """Decouple physics stepping from expensive rendering.

    ``render_every=0`` keeps all steps physics-only. A positive value renders
    every Nth requested observation step. Passing ``render=True`` to ``step``
    forces one rendered frame for a policy observation.
    """

    def __init__(self, render_every: int = 0):
        if type(render_every) is not int or render_every < 0:
            raise ValueError("render_every must be a non-negative integer")
        self.render_every = render_every
        self.physics_steps = 0
        self.render_steps = 0

    def step(self, simulation_context: Any, *, render: bool = False):
        should_render = bool(render)
        if not should_render and self.render_every:
            should_render = (self.physics_steps + 1) % self.render_every == 0
        method = getattr(simulation_context, "step", None)
        if not callable(method):
            raise TypeError("simulation_context must expose step(render=...)" )
        try:
            result = method(render=should_render)
        except TypeError:
            # Older Isaac Sim wrappers may not accept the keyword. They still
            # receive the best-effort call so the adapter remains usable.
            result = method()
        self.physics_steps += 1
        self.render_steps += int(should_render)
        return result


class IsaacSimTiming:
    """Small phase timer for physics, rendering, policy and queue intervals."""

    def __init__(self):
        self._starts: dict[str, float] = {}
        self.seconds: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def start(self, phase: str):
        self._starts[phase] = perf_counter()

    def stop(self, phase: str):
        started = self._starts.pop(phase, None)
        if started is None:
            raise RuntimeError(f"phase {phase!r} was not started")
        self.seconds[phase] = self.seconds.get(phase, 0.0) + perf_counter() - started
        self.counts[phase] = self.counts.get(phase, 0) + 1

    def summary(self):
        return {
            phase: {
                "seconds": self.seconds[phase],
                "count": self.counts[phase],
                "mean_seconds": self.seconds[phase] / self.counts[phase],
            }
            for phase in self.seconds
        }

