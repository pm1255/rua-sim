"""Small, thread-safe timing utilities for RUA rollout pipelines."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns

import numpy as np


@dataclass(frozen=True)
class StageSummary:
    """JSON-friendly aggregate for one named stage."""

    count: int
    total_ms: float
    mean_ms: float
    p95_ms: float

    def as_dict(self):
        return {
            "count": self.count,
            "total_ms": self.total_ms,
            "mean_ms": self.mean_ms,
            "p95_ms": self.p95_ms,
        }


class TraceCollector:
    """Collect stage timings without adding a dependency to the rollout path.

    A collector can be shared by scheduler worker threads. The stored values
    are durations in milliseconds and are intentionally kept small enough for
    short CPU reference runs. A production service can replace this class with
    a ring buffer while preserving the ``record`` and ``stage`` methods.
    """

    def __init__(self):
        self._values: dict[str, list[float]] = {}
        self._lock = Lock()

    def record(self, name: str, duration_ms: float):
        if not name or not np.isfinite(duration_ms) or duration_ms < 0:
            raise ValueError("name must be non-empty and duration_ms must be finite")
        with self._lock:
            self._values.setdefault(str(name), []).append(float(duration_ms))

    @contextmanager
    def stage(self, name: str):
        start = perf_counter_ns()
        try:
            yield
        finally:
            self.record(name, (perf_counter_ns() - start) / 1e6)

    def summary(self):
        with self._lock:
            snapshot = {name: tuple(values) for name, values in self._values.items()}
        return {
            name: StageSummary(
                count=len(values),
                total_ms=float(np.sum(values)),
                mean_ms=float(np.mean(values)),
                p95_ms=float(np.percentile(values, 95)),
            ).as_dict()
            for name, values in snapshot.items()
        }

    def clear(self):
        with self._lock:
            self._values.clear()

