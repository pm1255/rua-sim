"""Run the Panda pick-and-place example and optionally save RGB frames."""

from pathlib import Path

from .panda_env import PandaWorkcell, panda_pick_and_place


def run_demo(output=None, *, seed=0, mode="full", camera="front", cache_dir=None):
    from PIL import Image

    folder = Path(output) if output is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    with PandaWorkcell(seed=seed, cache_dir=cache_dir) as env:
        frames = {0, 2, 4, 6, 10}
        if folder is not None:
            view = env.observe(camera, width=800, height=600, mode=mode)
            Image.fromarray(view["rgb"]).save(folder / "step-00.png")
        for index, action in enumerate(panda_pick_and_place(env), 1):
            env.execute(action)
            if folder is not None and index in frames:
                view = env.observe(camera, width=800, height=600, mode=mode)
                Image.fromarray(view["rgb"]).save(folder / f"step-{index:02}.png")
        return {
            "seed": seed,
            "success": env.metrics()["success"],
            "distance_mm": 1000 * env.metrics()["distance"],
            "seconds": env.data.time,
        }
