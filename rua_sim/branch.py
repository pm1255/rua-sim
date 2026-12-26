"""Branching state batches that reuse one compiled MuJoCo model."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco as mj

from .mujoco_compat import copy_data


@dataclass(frozen=True)
class BranchSnapshot:
    """An independent copy of one ``MjData`` state."""

    model: mj.MjModel
    data: mj.MjData


class BranchBatch:
    """Copy one state into several private ``MjData`` branches.

    The model remains shared and read-only. Each branch owns all mutable solver,
    contact and sleep state, so a branch can be advanced independently. This
    is useful for short RUA action candidates that share a long prefix.
    """

    def __init__(self, model: mj.MjModel, capacity: int = 1):
        if capacity < 1:
            raise ValueError("capacity must be at least one")
        self.model = model
        self._data = [mj.MjData(model) for _ in range(int(capacity))]
        self._count = 0

    @property
    def size(self):
        return self._count

    @property
    def data(self):
        """Return the active branch data as an immutable tuple."""

        return tuple(self._data[: self._count])

    def _grow(self, count):
        while len(self._data) < count:
            self._data.append(mj.MjData(self.model))

    def fork(self, source: mj.MjData, count: int | None = None):
        """Copy ``source`` into ``count`` branches and return their data.

        Branches share no mutable state with the source or with one another.
        Calling ``fork`` again reuses the allocated ``MjData`` objects.
        """

        if getattr(source, "model", None) is not self.model:
            raise ValueError("source belongs to another model")
        count = self._count if count is None else int(count)
        if count < 1:
            raise ValueError("count must be at least one")
        self._grow(count)
        for data in self._data[:count]:
            copy_data(mj, data, self.model, source)
        self._count = count
        return self.data

    def snapshot(self, index: int = 0):
        if not 0 <= index < self._count:
            raise IndexError("branch index is outside the active batch")
        data = mj.MjData(self.model)
        copy_data(mj, data, self.model, self._data[index])
        return BranchSnapshot(self.model, data)

    def restore(self, snapshot: BranchSnapshot, *, index: int | None = None):
        if snapshot.model is not self.model:
            raise ValueError("snapshot belongs to another model")
        if index is None:
            if self._count < 1:
                raise ValueError("fork a batch before restoring all branches")
            targets = self._data[: self._count]
        else:
            if not 0 <= index < self._count:
                raise IndexError("branch index is outside the active batch")
            targets = [self._data[index]]
        for data in targets:
            copy_data(mj, data, self.model, snapshot.data)
        return self.data if index is None else self._data[index]

    def map(self, function, actions=None):
        """Apply a callable to every branch and return its results.

        ``function`` receives ``(data, action)`` when ``actions`` is supplied,
        and ``(data)`` otherwise. The callable may mutate its branch in place.
        """

        if self._count < 1:
            raise ValueError("fork a batch before mapping it")
        if actions is None:
            return tuple(function(data) for data in self._data[: self._count])
        actions = tuple(actions)
        if len(actions) != self._count:
            raise ValueError("actions length must equal the branch count")
        return tuple(
            function(data, action)
            for data, action in zip(self._data[: self._count], actions)
        )

