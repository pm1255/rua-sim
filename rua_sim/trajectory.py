"""Trajectory utilities shared by the lightweight RUA execution paths.

The functions in this module deliberately operate on NumPy arrays only. They
prepare an action chunk once, then let a simulator consume the result at a
lower observation or rendering rate.
"""

from __future__ import annotations

import numpy as np


def quintic_blend(start, end, count: int) -> np.ndarray:
    """Return ``count`` smooth samples from ``start`` to ``end``.

    The first sample is excluded and the final sample is exactly ``end``.
    Zero velocity and acceleration are implied at both segment boundaries.
    """

    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    first = np.asarray(start, dtype=float)
    last = np.asarray(end, dtype=float)
    if first.shape != last.shape or first.ndim != 1:
        raise ValueError("start and end must be one-dimensional arrays of equal shape")
    t = np.arange(1, count + 1, dtype=float) / count
    blend = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
    return first[None, :] + blend[:, None] * (last - first)[None, :]


def validate_trajectory(values, *, width: int | None = None) -> np.ndarray:
    """Validate and copy a finite ``[time, state]`` trajectory."""

    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] < 1:
        raise ValueError("trajectory must have shape [time, state]")
    if width is not None and array.shape[1] != width:
        raise ValueError(f"trajectory must have width {width}")
    if not np.isfinite(array).all():
        raise ValueError("trajectory must contain only finite values")
    return np.ascontiguousarray(array)


def resample_keyframes(keyframes, durations, *, frequency: float) -> np.ndarray:
    """Create one smooth action trajectory from keyframes and segment durations.

    ``keyframes`` has shape ``[segments + 1, state]``. Each segment is sampled
    at ``frequency`` and the first keyframe is omitted so adjacent segments do
    not duplicate a state.
    """

    points = validate_trajectory(keyframes)
    durations = np.asarray(durations, dtype=float)
    if durations.shape != (points.shape[0] - 1,):
        raise ValueError("durations must contain one value per keyframe segment")
    if not np.isfinite(durations).all() or (durations <= 0).any():
        raise ValueError("durations must be finite and positive")
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("frequency must be positive")
    segments = []
    for start, end, duration in zip(points[:-1], points[1:], durations):
        count = max(1, int(np.ceil(float(duration) * frequency)))
        segments.append(quintic_blend(start, end, count))
    return np.concatenate(segments, axis=0)

