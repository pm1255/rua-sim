"""Compare steady-state GPU physics JSON from RUA-Sim and Isaac Sim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _index(payload):
    rows = {}
    for row in payload.get("batches", []):
        world = int(row["nworld"])
        speed = row.get("gpu_steps_per_s", row.get("world_steps_per_s"))
        if speed is None:
            raise ValueError(f"batch {world} has no GPU/world steps per second")
        rows[world] = {
            "steps": int(row["steps"]),
            "steps_per_s": float(speed),
        }
    if not rows:
        raise ValueError("benchmark JSON has no batches")
    return rows


def compare(rua, isaac):
    """Return only resource-matched rows shared by both backends."""
    left, right = _index(rua), _index(isaac)
    if set(left) != set(right):
        raise ValueError(
            f"world counts differ, RUA-Sim={sorted(left)}, Isaac={sorted(right)}"
        )
    rows = []
    for world in sorted(left):
        if left[world]["steps"] != right[world]["steps"]:
            raise ValueError(f"step counts differ at world count {world}")
        rua_speed = left[world]["steps_per_s"]
        isaac_speed = right[world]["steps_per_s"]
        rows.append(
            {
                "nworld": world,
                "steps": left[world]["steps"],
                "rua_steps_per_s": rua_speed,
                "isaac_steps_per_s": isaac_speed,
                "isaac_over_rua": isaac_speed / rua_speed,
                "rua_over_isaac": rua_speed / isaac_speed,
            }
        )
    return {
        "success": bool(rua.get("success") and isaac.get("success")),
        "rua_device": rua.get("device"),
        "isaac_device": isaac.get("device", isaac.get("physics_gpu")),
        "worlds": rows,
        "contract": {
            "same_world_counts": True,
            "same_step_counts": True,
            "rendering_included": False,
            "policy_inference_included": False,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--rua", type=Path, required=True)
    parser.add_argument("--isaac", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = compare(json.loads(args.rua.read_text()), json.loads(args.isaac.read_text()))
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
