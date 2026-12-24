"""Example manipulation episode with optional image export."""

from pathlib import Path

from .env import Workcell, pick_and_place


def run_demo(output=None, *, seed=0, mode="full", camera="front", cache_dir=None):
    if output is not None:
        from PIL import Image

        output = Path(output)
        output.mkdir(exist_ok=True, parents=True)
    with Workcell(seed=seed, cache_dir=cache_dir) as env:
        path = []

        def record(index):
            info = env.metrics()
            path.append(
                {
                    "step": index,
                    "time": env.data.time,
                    "block_xyz": info["block"].tolist(),
                    "width": env.state()["width"],
                }
            )
            if output is not None and index in {0, 4, 6, 7, 12}:
                rgb = env.observe(camera, width=800, height=600, mode=mode)["rgb"]
                Image.fromarray(rgb).save(output / f"step-{index:02}.png")

        record(0)
        for index, action in enumerate(pick_and_place(env), 1):
            env.execute(action)
            record(index)
        return {
            "seed": seed,
            "success": env.metrics()["success"],
            "seconds": env.data.time,
            "distance_mm": 1000 * env.metrics()["distance"],
            "trace": path,
        }
