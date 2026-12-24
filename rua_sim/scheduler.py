"""Continuous, observable rollout scheduling for RUA actors."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter_ns

from .trace import TraceCollector


class ContinuousRolloutScheduler:
    """Submit independent jobs without a batch barrier.

    Jobs start as workers become available. Queue wait and execution time are
    recorded separately so policy latency can be distinguished from simulator
    latency in a training run.
    """

    def __init__(self, workers=1, *, trace=None, thread_name_prefix="rua-v3"):
        workers = int(workers)
        if workers < 1:
            raise ValueError("workers must be at least one")
        self.trace = trace or TraceCollector()
        self._pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix=thread_name_prefix
        )
        self._lock = Lock()
        self._submitted = 0
        self._completed = 0
        self._failed = 0
        self._closed = False

    def submit(self, function, /, *args, **kwargs):
        with self._lock:
            if self._closed:
                raise RuntimeError("scheduler is closed")
            self._submitted += 1
        submitted_ns = perf_counter_ns()

        def run():
            queue_ms = (perf_counter_ns() - submitted_ns) / 1e6
            self.trace.record("queue_wait", queue_ms)
            started_ns = perf_counter_ns()
            try:
                result = function(*args, **kwargs)
            except BaseException:
                with self._lock:
                    self._failed += 1
                raise
            else:
                with self._lock:
                    self._completed += 1
                return result
            finally:
                self.trace.record(
                    "rollout", (perf_counter_ns() - started_ns) / 1e6
                )

        return self._pool.submit(run)

    def submit_many(self, jobs):
        """Submit ``(callable, args, kwargs)`` records and return futures."""

        futures = []
        for function, args, kwargs in jobs:
            futures.append(self.submit(function, *tuple(args), **dict(kwargs)))
        return futures

    def stats(self):
        with self._lock:
            submitted, completed, failed = (
                self._submitted,
                self._completed,
                self._failed,
            )
        return {
            "submitted": submitted,
            "completed": completed,
            "failed": failed,
            "in_flight": submitted - completed - failed,
            "trace": self.trace.summary(),
        }

    def close(self, wait=True):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._pool.shutdown(wait=wait)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

