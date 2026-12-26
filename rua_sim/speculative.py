"""Asynchronous speculative execution for RUA action chunks.

The simulator still executes real contact dynamics sequentially. This module
speculates on a private state branch while the real chunk is running, allowing
render preparation or the next policy call to overlap with execution. The
prediction is accepted only after a deviation check against the real state.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import platform
from time import perf_counter

import numpy as np

from .trajectory import validate_trajectory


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


class AsyncPreviewRenderer:
    """Dedicated rendering thread for predicted qpos trajectories.

    The renderer owns its own ``MjData`` and ``Camera``. This avoids using a
    live environment camera from the prediction worker, which would violate
    the camera thread-affinity contract. A callback can consume frames without
    retaining a whole chunk in memory.
    """

    def __init__(self, model, *, threaded=None):
        self.model = model
        # macOS CGL contexts must be created and used on the main thread. Linux
        # EGL contexts can safely use the dedicated worker used by this class.
        self.threaded = platform.system() != "Darwin" if threaded is None else bool(threaded)
        self._pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="rua-preview")
            if self.threaded
            else None
        )
        self._camera = None
        self._data = None
        self._closed = False
        if not self.threaded:
            self._init_context()

    def _init_context(self):
        if self._camera is None:
            from .camera import Camera
            import mujoco as mj

            self._camera = Camera(self.model)
            self._data = mj.MjData(self.model)

    def submit(
        self,
        prediction,
        *,
        camera="front",
        width=384,
        height=288,
        depth=False,
        mode="layered",
        stride=1,
        frame_callback=None,
    ):
        """Render a predicted qpos trajectory on the dedicated worker."""

        if self._closed:
            raise RuntimeError("renderer is closed")
        if type(stride) is not int or stride < 1:
            raise ValueError("stride must be a positive integer")
        trajectory = validate_trajectory(prediction["trajectory"])
        if trajectory.shape[1] != self.model.nq:
            raise ValueError("prediction trajectory width must equal model.nq")
        trajectory = trajectory.copy()
        arguments = (
            trajectory,
            camera,
            int(width),
            int(height),
            bool(depth),
            mode,
            int(stride),
            frame_callback,
        )
        if self.threaded:
            return self._pool.submit(self._render, *arguments)
        future = Future()
        try:
            future.set_result(self._render(*arguments))
        except BaseException as exc:
            future.set_exception(exc)
        return future

    def _render(
        self,
        trajectory,
        camera,
        width,
        height,
        depth,
        mode,
        stride,
        frame_callback,
    ):
        self._init_context()
        import mujoco as mj

        frames = [] if frame_callback is None else None
        indices = range(0, len(trajectory), stride)
        count = 0
        for index in indices:
            self._data.qpos[:] = trajectory[index]
            mj.mj_forward(self.model, self._data)
            frame = self._camera.capture(
                self._data, camera, width, height, depth, mode
            )
            if frame_callback is None:
                frames.append(frame)
            else:
                frame_callback(frame, index)
            count += 1
        return frames if frame_callback is None else count

    def _close_worker(self):
        if self._camera is not None:
            self._camera.close()
            self._camera = None
            self._data = None

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.threaded:
            self._pool.submit(self._close_worker).result()
            self._pool.shutdown(wait=True)
        else:
            self._close_worker()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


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

    def execute_joint_chunk_adaptive(
        self,
        targets,
        *,
        checkpoint=8,
        threshold=0.03,
        next_policy=None,
        preview_callback=None,
        replan=None,
        physics=True,
        **kwargs,
    ):
        """Execute a joint chunk in checkpoints and stop on large deviation.

        Shorter checkpoints detect contact errors earlier, at the cost of more
        snapshots and deviation checks. The returned list contains one result
        per executed checkpoint. If a checkpoint is rejected, execution stops
        and its ``next_action`` comes from ``replan`` when supplied.
        """

        values = validate_trajectory(targets)
        if values.shape[1] not in (7, 8):
            raise ValueError("joint chunk must have width 7 or 8")
        if type(checkpoint) is not int or checkpoint < 1:
            raise ValueError("checkpoint must be a positive integer")
        return self._execute_adaptive(
            values,
            checkpoint=checkpoint,
            threshold=threshold,
            next_policy=next_policy,
            preview_callback=preview_callback,
            replan=replan,
            physics=physics,
            task_space=False,
            **kwargs,
        )

    def execute_task_chunk_adaptive(
        self,
        targets,
        *,
        checkpoint=8,
        threshold=0.03,
        next_policy=None,
        preview_callback=None,
        replan=None,
        physics=True,
        **kwargs,
    ):
        """SCARA counterpart of :meth:`execute_joint_chunk_adaptive`."""

        values = validate_trajectory(targets, width=4)
        if type(checkpoint) is not int or checkpoint < 1:
            raise ValueError("checkpoint must be a positive integer")
        return self._execute_adaptive(
            values,
            checkpoint=checkpoint,
            threshold=threshold,
            next_policy=next_policy,
            preview_callback=preview_callback,
            replan=replan,
            physics=physics,
            task_space=True,
            **kwargs,
        )

    def _execute_adaptive(
        self,
        values,
        *,
        checkpoint,
        threshold,
        next_policy,
        preview_callback,
        replan,
        physics,
        task_space,
        **kwargs,
    ):
        """Predict once, then compare each real segment with its preview."""

        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and non-negative")
        prediction_future = self._submit_preview(values, task_space=task_space)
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

        prediction = None
        prediction_seconds = 0.0
        results = []
        for start in range(0, len(values), checkpoint):
            end = min(len(values), start + checkpoint)
            started = perf_counter()
            if task_space:
                actual_state = self.env.execute_task_chunk(
                    values[start:end], physics=physics, **kwargs
                )
            else:
                actual_state = self.env.execute_joint_chunk(
                    values[start:end], physics=physics, **kwargs
                )
            execution_seconds = perf_counter() - started
            if prediction is None:
                prediction = prediction_future.result()
                prediction_seconds = float(prediction.pop("prediction_seconds", 0.0))
            predicted_q = prediction["trajectory"][end - 1]
            deviation = float(
                np.linalg.norm(np.asarray(self.env.data.qpos) - predicted_q)
            )
            accepted = deviation <= float(threshold)
            checkpoint_prediction = dict(prediction)
            checkpoint_prediction["qpos"] = predicted_q.copy()
            checkpoint_prediction["trajectory"] = prediction["trajectory"][:end]
            next_action = None
            if not accepted:
                if next_future is not None and not next_future.done():
                    next_future.cancel()
                if replan is not None:
                    next_action = replan(actual_state)
            elif end == len(values) and next_future is not None and next_policy is not None:
                next_action = next_future.result()
            result = SpeculativeResult(
                prediction=checkpoint_prediction,
                actual_state=actual_state,
                deviation=deviation,
                threshold=float(threshold),
                accepted=accepted,
                replan_required=not accepted,
                next_action=next_action,
                prediction_seconds=prediction_seconds,
                execution_seconds=execution_seconds,
            )
            results.append(result)
            if not accepted:
                break
        return results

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

