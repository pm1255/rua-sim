"""On-demand RGB-D. A renderer and its bounded background cache belong to one thread."""

from collections import OrderedDict
from copy import copy
import threading

import mujoco as mj
import numpy as np

# MuJoCo 3.17 exposes the platform-specific offscreen context through the
# classic rendering helper rather than as ``mujoco.GLContext``.  Keeping the
# import here lets the same camera code select EGL on headless Linux and the
# native context on macOS.
from mujoco.rendering.classic import gl_context


class Camera:
    def __init__(self, model):
        self.model = model
        self.owner = threading.get_ident()
        self.cache = OrderedDict()
        self.hits = self.misses = 0
        self.cam = mj.MjvCamera()
        self.cam.type = mj.mjtCamera.mjCAMERA_FIXED
        self.options = mj.MjvOption()
        self.scene = mj.MjvScene(model, maxgeom=model.ngeom + 128)
        self.gl = gl_context.GLContext(
            model.vis.global_.offwidth, model.vis.global_.offheight
        )
        self.contexts = {}

    def _activate(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError(
                "Camera must be used and closed from the creating thread"
            )
        self.gl.make_current()

    def close(self):
        self._activate()
        for ctx in self.contexts.values():
            ctx.free()
        self.contexts.clear()
        self.gl.free()
        self.cache.clear()

    def _draw(self, data, rect, category, depth, shadows):
        mj.mjv_updateScene(
            self.model, data, self.options, None, self.cam, category, self.scene
        )
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = shadows
        mj.mjr_render(rect, self.scene, self.ctx)
        rgb = np.empty((rect.height, rect.width, 3), np.uint8)
        z = np.empty(rgb.shape[:2], np.float32) if depth else None
        mj.mjr_readPixels(rgb, z, rect, self.ctx)
        return rgb, z

    def _set_context(self, samples):
        """Select the offscreen context used by a capture or cache fill."""
        if samples not in self.contexts:
            model = copy(self.model) if samples else self.model
            if samples:
                model.vis.quality.offsamples = samples
            ctx = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_100)
            ctx.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZERONEAR
            self.contexts[samples] = ctx
        self.ctx = self.contexts[samples]
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)

    def _cache_static(self, data, camera_id, width, height):
        """Render one fixed camera's static layer into the bounded cache."""
        key = (camera_id, width, height)
        if key in self.cache:
            self.cache.move_to_end(key)
            return False
        self.misses += 1
        rect = mj.MjrRect(0, 0, width, height)
        self.cache[key] = self._draw(
            data, rect, mj.mjtCatBit.mjCAT_STATIC, True, False
        )
        if len(self.cache) > 6:
            self.cache.popitem(last=False)
        return True

    def prefetch(self, data, cameras, width=384, height=288):
        """Fill static layers for fixed cameras before the first observation.

        This is useful when an agent may switch between nearby fixed cameras.
        Moving cameras are skipped because their background changes with the
        robot pose. The returned count is the number of newly cached layers.
        """
        if not (
            1 <= width <= self.model.vis.global_.offwidth
            and 1 <= height <= self.model.vis.global_.offheight
        ):
            raise ValueError("Resolution exceeds the model's offscreen buffer")
        self._activate()
        self._set_context(0)
        cached = 0
        for name in tuple(cameras):
            camera_id = self.model.camera(name).id
            if self.model.cam_bodyid[camera_id] != 0:
                continue
            self.cam.fixedcamid = camera_id
            cached += int(self._cache_static(data, camera_id, width, height))
        return cached

    def capture(self, data, name, width, height, depth, mode):
        if mode not in ("full", "flat", "layered"):
            raise ValueError("Expected mode full, flat or layered")
        if not (
            1 <= width <= self.model.vis.global_.offwidth
            and 1 <= height <= self.model.vis.global_.offheight
        ):
            raise ValueError("Resolution exceeds the model's offscreen buffer")
        self._activate()
        camera_id = self.model.camera(name).id
        # MSAA mixes edge samples, so only the full path uses it. Never
        # mutate the model shared with physics workers.
        samples = 4 if mode == "full" else 0
        self._set_context(samples)
        self.cam.fixedcamid = camera_id
        rect = mj.MjrRect(0, 0, width, height)
        # The camera attached to the wrist moves continuously. Never use a stale pose.
        if mode == "layered" and self.model.cam_bodyid[camera_id] == 0:
            key = (camera_id, width, height)
            if key not in self.cache:
                self._cache_static(data, camera_id, width, height)
            else:
                self.hits += 1
                self.cache.move_to_end(key)
            bg, z_bg = self.cache[key]
            rgb, z = self._draw(data, rect, mj.mjtCatBit.mjCAT_DYNAMIC, True, False)
            behind = z_bg < z
            np.copyto(rgb.view("V3")[..., 0], bg.view("V3")[..., 0], where=behind)
            if depth:
                np.minimum(z, z_bg, out=z)
        else:
            rgb, z = self._draw(
                data, rect, mj.mjtCatBit.mjCAT_ALL, depth, mode == "full"
            )
        result = {"rgb": np.ascontiguousarray(rgb[::-1])}
        if depth:
            near = self.model.vis.map.znear * self.model.stat.extent
            far = self.model.vis.map.zfar * self.model.stat.extent
            # Perspective camera depth in metres along the optical axis.
            result["depth"] = (
                near / (1 - z[::-1].astype(np.float64) * (1 - near / far))
            ).astype(np.float32)
        return result
