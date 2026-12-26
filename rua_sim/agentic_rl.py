"""Reusable components for the LIBERO Agentic RL comparison.

This module keeps the sampler, replay records and timing counters independent
of a particular VLM serving stack.  The official trainer can provide the model
callables while RUA-Sim provides the environment and measurement contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .agentic_trace import AgenticTrace


@dataclass
class PolicyOutput:
    """A policy result with enough metadata for replay correction."""

    action_chunk: Any
    logprob: float | None = None
    policy_version: str | None = None
    mode: str = "baseline"
    confidence: float | None = None
    raw_response: Any = None


@dataclass
class SamplerMetrics:
    """Timing and routing counters for one rollout collection window."""

    policy_time_s: float = 0.0
    environment_time_s: float = 0.0
    preprocessing_time_s: float = 0.0
    validation_time_s: float = 0.0
    queue_time_s: float = 0.0
    policy_calls: int = 0
    fast_calls: int = 0
    slow_calls: int = 0
    fallback_calls: int = 0
    rollback_calls: int = 0
    environment_steps: int = 0
    episodes: int = 0
    successes: int = 0

    @property
    def wall_time_s(self) -> float:
        return (
            self.policy_time_s
            + self.environment_time_s
            + self.preprocessing_time_s
            + self.validation_time_s
            + self.queue_time_s
        )

    @property
    def episodes_per_second(self) -> float:
        return self.episodes / max(self.wall_time_s, 1e-9)

    @property
    def successful_episodes_per_second(self) -> float:
        return self.successes / max(self.wall_time_s, 1e-9)


class ReplayBuffer:
    """Small in-memory replay buffer for agentic event records.

    Offline converted traces and online sampler traces are kept separate by
    the ``source`` field.  Callers can therefore use converted episodes for
    warm-starting without treating them as exact on-policy samples.
    """

    def __init__(self, capacity: int = 100_000):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._records: list[dict[str, Any]] = []

    def add_trace(self, trace: AgenticTrace, *, source: str = "online") -> int:
        added = 0
        for event in trace.events:
            record = event.to_record()
            record["source"] = source
            record["task"] = trace.task
            record["episode_success"] = trace.success
            self.add(record)
            added += 1
        return added

    def add(self, record: Mapping[str, Any]) -> None:
        self._records.append(dict(record))
        overflow = len(self._records) - self.capacity
        if overflow > 0:
            del self._records[:overflow]

    def __len__(self) -> int:
        return len(self._records)

    def records(self, *, source: str | None = None) -> list[dict[str, Any]]:
        if source is None:
            return list(self._records)
        return [record for record in self._records if record.get("source") == source]

    def sample(self, batch_size: int, *, source: str | None = None, seed: int = 0) -> list[dict[str, Any]]:
        records = self.records(source=source)
        if batch_size < 0:
            raise ValueError("batch_size must be non-negative")
        if not records or batch_size == 0:
            return []
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(records), size=min(batch_size, len(records)), replace=False)
        return [records[int(index)] for index in indices]


class DualModeSampler:
    """Route observations through a fast policy and an optional slow policy.

    ``fast_policy`` and ``slow_policy`` receive ``(observation, context)`` and
    return a :class:`PolicyOutput` or a compatible mapping.  The validator is
    called before a fast result is committed to the environment.  A failed
    validation triggers the slow policy and increments the fallback counter.
    """

    def __init__(
        self,
        fast_policy: Callable[[Any, Mapping[str, Any]], PolicyOutput | Mapping[str, Any]],
        slow_policy: Callable[[Any, Mapping[str, Any]], PolicyOutput | Mapping[str, Any]] | None = None,
        *,
        validator: Callable[[PolicyOutput, Any, Mapping[str, Any]], bool] | None = None,
        uncertainty_threshold: float | None = None,
    ):
        self.fast_policy = fast_policy
        self.slow_policy = slow_policy
        self.validator = validator
        self.uncertainty_threshold = uncertainty_threshold
        self.metrics = SamplerMetrics()

    @staticmethod
    def _normalize(value: PolicyOutput | Mapping[str, Any], *, default_mode: str) -> PolicyOutput:
        if isinstance(value, PolicyOutput):
            return value
        return PolicyOutput(
            action_chunk=value["action_chunk"],
            logprob=value.get("logprob"),
            policy_version=value.get("policy_version"),
            mode=str(value.get("mode", default_mode)),
            confidence=value.get("confidence"),
            raw_response=value.get("raw_response"),
        )

    def sample(self, observation: Any, context: Mapping[str, Any] | None = None) -> PolicyOutput:
        context = context or {}
        started = perf_counter()
        fast = self._normalize(self.fast_policy(observation, context), default_mode="fast")
        self.metrics.policy_time_s += perf_counter() - started
        self.metrics.policy_calls += 1
        self.metrics.fast_calls += 1
        needs_slow = False
        if self.uncertainty_threshold is not None and fast.confidence is not None:
            needs_slow = fast.confidence < self.uncertainty_threshold
        if self.validator is not None and not self.validator(fast, observation, context):
            needs_slow = True
        if not needs_slow or self.slow_policy is None:
            return fast
        started = perf_counter()
        slow = self._normalize(self.slow_policy(observation, context), default_mode="slow")
        self.metrics.policy_time_s += perf_counter() - started
        self.metrics.policy_calls += 1
        self.metrics.slow_calls += 1
        self.metrics.fallback_calls += 1
        return slow


def record_episode_metrics(metrics: SamplerMetrics, *, steps: int, success: bool) -> None:
    metrics.episodes += 1
    metrics.environment_steps += int(steps)
    metrics.successes += int(bool(success))

