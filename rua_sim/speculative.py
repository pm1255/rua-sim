"""Asynchronous speculative execution for RUA action chunks.

The simulator still executes real contact dynamics sequentially. This module
speculates on a private state branch while the real chunk is running, allowing
render preparation or the next policy call to overlap with execution. The
prediction is accepted only after a deviation check against the real state.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class SpeculativeResult:
    """Outcome of one real chunk and its speculative preview."""

    prediction: dict
    actual_state: dict
    deviation: float
    threshold: float
    accepted: bool
    replan_required: bool
    next_action: object = None
    prediction_seconds: float = 0.0
    execution_seconds: float = 0.0

    def as_dict(self):
        return {
            "deviation": float(self.deviation),
            "threshold": float(self.threshold),
            "accepted": bool(self.accepted),
            "replan_required": bool(self.replan_required),
            "prediction_seconds": float(self.prediction_seconds),
            "execution_seconds": float(self.execution_seconds),
            "next_action_ready": self.next_action is not None,
        }


class AsyncChunkExecutor:
    """Overlap a private preview and the next policy call with real execution.

    ``env`` must provide ``snapshot``, ``execute_joint_chunk`` and
    ``predict_joint_chunk`` for Panda, or the corresponding task-chunk methods
    for SCARA. The preview defaults to kinematic mode because it is cheap and
    does not duplicate a full physics rollout.
    """

    def __init__(self, env, *, workers=2, preview_physics=False):
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be a positive integer")
        self.env = env
        self.preview_physics = bool(preview_physics)
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rua-spec")
        self._closed = False

    def _submit_preview(self, targets, *, task_space):
        # Snapshot on the caller thread before real execution mutates env.data.
        source = self.env.snapshot().data
        function = (
            self.env.predict_task_chunk if task_space else self.env.predict_joint_chunk
        )
        started = perf_counter()

        def run():
            result = function(
                targets,
                physics=self.preview_physics,
                source_data=source,
            )
            result["prediction_seconds"] = perf_counter() - started
            return result

        return self._pool.submit(run)

    @staticmethod
    def _deviation(actual, prediction):
        actual_q = np.asarray(actual.data.qpos)
        predicted_q = np.asarray(prediction["qpos"])
        if actual_q.shape != predicted_q.shape:
            raise ValueError("prediction and actual qpos shapes differ")
        return float(np.linalg.norm(actual_q - predicted_q))

    def execute_joint_chunk(
        self,
        targets,
        *,
        threshold=0.03,
        next_policy=None,
        preview_callback=None,
        replan=None,
        physics=True,
        **kwargs,
    ):
        """Execute a Panda chunk with speculative preview and optional replan.

        ``next_policy`` receives the predicted preview dictionary. If the real
        state deviates beyond ``threshold``, its output is discarded and
        ``replan`` receives the actual final state instead. The simulator does
        not own an LLM context, so context deletion is deliberately left to the
        caller's ``replan`` callback.
        """

        return self._execute(
            targets,
            threshold=threshold,
            next_policy=next_policy,
            preview_callback=preview_callback,
            replan=replan,
            physics=physics,
            task_space=False,
            **kwargs,
        )

    def execute_task_chunk(
        self,
        targets,
        *,
        threshold=0.03,
        next_policy=None,
        preview_callback=None,
        replan=None,
        physics=True,
        **kwargs,
    ):
        """SCARA counterpart of :meth:`execute_joint_chunk`."""

        return self._execute(
            targets,
            threshold=threshold,
            next_policy=next_policy,
            preview_callback=preview_callback,
            replan=replan,
            physics=physics,
            task_space=True,
            **kwargs,
        )

    def _execute(
        self,
        targets,
        *,
        threshold,
        next_policy,
        preview_callback,
        replan,
        physics,
        task_space,
        **kwargs,
    ):
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and non-negative")
        if self._closed:
            raise RuntimeError("executor is closed")
        prediction_future = self._submit_preview(targets, task_space=task_space)
        next_future: Future | None = None
        if next_policy is not None:

            def infer_next():
                prediction = prediction_future.result()
                if preview_callback is not None:
                    preview_callback(prediction)
                return next_policy(prediction)

            next_future = self._pool.submit(infer_next)
        elif preview_callback is not None:
            next_future = self._pool.submit(
                lambda: preview_callback(prediction_future.result())
            )

        started = perf_counter()
        if task_space:
            actual_state = self.env.execute_task_chunk(
                targets, physics=physics, **kwargs
            )
        else:
            actual_state = self.env.execute_joint_chunk(
                targets, physics=physics, **kwargs
            )
        execution_seconds = perf_counter() - started
        prediction = prediction_future.result()
        prediction_seconds = float(prediction.pop("prediction_seconds", 0.0))
        deviation = self._deviation(self.env, prediction)
        accepted = deviation <= float(threshold)
        next_action = None
        if accepted and next_future is not None and next_policy is not None:
            next_action = next_future.result()
        elif not accepted and replan is not None:
            if next_future is not None and not next_future.done():
                next_future.cancel()
            next_action = replan(actual_state)
        return SpeculativeResult(
            prediction=prediction,
            actual_state=actual_state,
            deviation=deviation,
            threshold=float(threshold),
            accepted=accepted,
            replan_required=not accepted,
            next_action=next_action,
            prediction_seconds=prediction_seconds,
            execution_seconds=execution_seconds,
        )

    def close(self):
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

