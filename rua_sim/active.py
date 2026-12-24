"""Conservative active-region queries for rendering and collision planning."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco as mj
import numpy as np


@dataclass(frozen=True)
class ActiveRegion:
    """Axis-aligned world-space box used to select relevant geometry."""

    center: tuple[float, float, float]
    half_extent: tuple[float, float, float]

    def __post_init__(self):
        center = np.asarray(self.center, dtype=float)
        half_extent = np.asarray(self.half_extent, dtype=float)
        if center.shape != (3,) or half_extent.shape != (3,):
            raise ValueError("center and half_extent must be XYZ vectors")
        if not np.isfinite(center).all() or not np.isfinite(half_extent).all():
            raise ValueError("region values must be finite")
        if np.any(half_extent <= 0):
            raise ValueError("half_extent values must be positive")
        object.__setattr__(self, "center", tuple(float(x) for x in center))
        object.__setattr__(
            self, "half_extent", tuple(float(x) for x in half_extent)
        )

    @classmethod
    def from_points(cls, points, margin=0.05, min_extent=0.01):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError("points must have shape (N, 3) and N must be positive")
        if not np.isfinite(points).all():
            raise ValueError("points must be finite")
        if margin < 0 or min_extent <= 0:
            raise ValueError("margin must be non-negative and min_extent positive")
        lower, upper = points.min(axis=0), points.max(axis=0)
        extent = np.maximum((upper - lower) / 2 + float(margin), float(min_extent))
        return cls(tuple((lower + upper) / 2), tuple(extent))

    @property
    def lower(self):
        return np.asarray(self.center) - np.asarray(self.half_extent)

    @property
    def upper(self):
        return np.asarray(self.center) + np.asarray(self.half_extent)

    def contains(self, points):
        points = np.asarray(points, dtype=float)
        return np.all(
            (points >= self.lower) & (points <= self.upper), axis=-1
        )


class ActiveSet:
    """Geometry and body ids inside a conservative active region.

    This class only queries current geometry positions. It never mutates
    ``MjModel`` collision masks or sleep flags, which keeps shared model data
    safe and preserves exact MuJoCo contact semantics.
    """

    def __init__(self, model: mj.MjModel, data: mj.MjData, region: ActiveRegion):
        if getattr(data, "model", None) is not model:
            raise ValueError("data belongs to another model")
        self.model = model
        self.data = data
        self.region = region
        self.refresh()

    @classmethod
    def from_points(cls, model, data, points, margin=0.05, min_extent=0.01):
        return cls(model, data, ActiveRegion.from_points(points, margin, min_extent))

    def refresh(self):
        positions = np.asarray(self.data.geom_xpos)
        mask = self.region.contains(positions)
        self._geom_ids = tuple(int(i) for i in np.flatnonzero(mask))
        self._body_ids = tuple(
            int(i) for i in np.unique(self.model.geom_bodyid[list(self._geom_ids)])
        ) if self._geom_ids else ()
        self._candidate_pairs = self._broadphase_pairs(positions)
        return self

    def _broadphase_pairs(self, positions):
        """Return conservative collision candidates without changing MuJoCo.

        Geometry extents are approximated by the norm of each geom's size
        vector. The result is an advisory broad phase for a future selective
        collision or renderer path. MuJoCo remains the source of truth for the
        narrow phase and contact forces.
        """

        pairs = []
        for offset, first in enumerate(self._geom_ids):
            for second in self._geom_ids[offset + 1 :]:
                if self.model.geom_bodyid[first] == self.model.geom_bodyid[second]:
                    continue
                if not (
                    self.model.geom_contype[first] & self.model.geom_conaffinity[second]
                    or self.model.geom_contype[second]
                    & self.model.geom_conaffinity[first]
                ):
                    continue
                radius_first = float(np.linalg.norm(self.model.geom_size[first]))
                radius_second = float(np.linalg.norm(self.model.geom_size[second]))
                if np.all(
                    np.abs(positions[first] - positions[second])
                    <= radius_first + radius_second + 1e-9
                ):
                    pairs.append((int(first), int(second)))
        return tuple(pairs)

    @property
    def geom_ids(self):
        return self._geom_ids

    @property
    def body_ids(self):
        return self._body_ids

    @property
    def candidate_pairs(self):
        """Conservative broad-phase geom pairs inside the active region."""

        return self._candidate_pairs

    def contains_geom(self, geom_id):
        return int(geom_id) in self._geom_ids

    def render_mask(self):
        """Boolean mask suitable for a future selective renderer."""

        mask = np.zeros(self.model.ngeom, dtype=bool)
        mask[list(self._geom_ids)] = True
        return mask

    def diagnostics(self):
        return {
            "center": list(self.region.center),
            "half_extent": list(self.region.half_extent),
            "geom_count": len(self._geom_ids),
            "body_count": len(self._body_ids),
            "geom_ids": list(self._geom_ids),
            "body_ids": list(self._body_ids),
            "candidate_pair_count": len(self._candidate_pairs),
            "nv_awake": int(getattr(self.data, "nv_awake", self.model.nv)),
        }

