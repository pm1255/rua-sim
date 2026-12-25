import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="rua-sim", description="RUA-Sim manipulation and performance experiments"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    demo = sub.add_parser(
        "demo", help="Run a physical pick-and-place. No display needed by default."
    )
    demo.add_argument(
        "--images", type=Path, help="Write five PNG frames using offscreen graphics"
    )
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--mode", choices=["full", "layered", "flat"], default="full")
    demo.add_argument(
        "--camera", choices=["front", "side", "wrist", "top"], default="front"
    )
    demo.add_argument("--cache-dir", type=Path)
    panda_demo = sub.add_parser("panda-demo", help="Run the v0.2 Panda pick-and-place")
    panda_demo.add_argument("--images", type=Path)
    panda_demo.add_argument("--seed", type=int, default=0)
    panda_demo.add_argument(
        "--mode", choices=["full", "layered", "flat"], default="full"
    )
    panda_demo.add_argument(
        "--camera", choices=["front", "top", "wrist", "panda_wrist"], default="front"
    )
    panda_demo.add_argument("--cache-dir", type=Path)
    bench = sub.add_parser(
        "bench", help="Measure startup, reset, accuracy and throughput"
    )
    bench.add_argument("--trials", type=int, default=16)
    bench.add_argument("--workers", type=int, default=4)
    bench.add_argument("--distractors", type=int, default=16)
    graphics = sub.add_parser(
        "bench-rgb", help="Measure offscreen rendering and verify layered RGB-D"
    )
    panda = sub.add_parser("bench-panda", help="Measure v0.2 Panda CPU rollouts")
    panda.add_argument("--trials", type=int, default=16)
    panda.add_argument("--workers", type=int, default=4)
    panda.add_argument("--distractors", type=int, default=12)
    panda_rgb = sub.add_parser("bench-panda-rgb", help="Measure v0.2 Panda RGB-D")
    v3 = sub.add_parser(
        "bench-v3", help="Measure v0.3 active-region, branch and continuous-queue CPU paths"
    )
    v3.add_argument("--trials", type=int, default=8)
    v3.add_argument("--workers", type=int, default=4)
    v3.add_argument("--branches", type=int, default=8)
    v3.add_argument("--distractors", type=int, default=12)
    gpu = sub.add_parser("bench-gpu", help="Measure optional MuJoCo Warp CUDA-graph batches")
    gpu.add_argument("--steps", type=int, default=500)
    gpu.add_argument("--distractors", type=int, default=12)
    gpu.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128, 512])
    gpu.add_argument("--device", default="cuda:0")
    gpu.add_argument("--validation-steps", type=int, default=500)
    gpu.add_argument(
        "--collision-mode",
        choices=("full", "background_filtered", "background_disabled", "background_static"),
        default="full",
    )
    cpu_batch = sub.add_parser(
        "bench-cpu-batch", help="Measure MuJoCo official CPU-parallel Batch"
    )
    cpu_batch.add_argument("--steps", type=int, default=1000)
    cpu_batch.add_argument("--distractors", type=int, default=12)
    cpu_batch.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128, 512])
    cpu_batch.add_argument("--threads", type=int, nargs="+", default=[1, 4, 12])
    cpu_batch.add_argument("--repeats", type=int, default=3)
    sub.add_parser("gpu-check", help="Probe optional CUDA and MuJoCo Warp support")
    for p in (bench, graphics, panda, panda_rgb, v3):
        p.add_argument("--repeats", type=int, default=15)
    for p in (demo, panda_demo, bench, graphics, panda, panda_rgb, v3, gpu, cpu_batch):
        p.add_argument("--output", type=Path, help="Save JSON to this path")
    args = vars(parser.parse_args())
    action = args.pop("action")
    dest = args.pop("output", None)
    if action == "demo":
        from .demo import run_demo

        result = run_demo(args.pop("images"), **args)
    elif action == "panda-demo":
        from .panda_demo import run_demo

        result = run_demo(args.pop("images"), **args)
    elif action == "bench":
        from .benchmark import benchmark

        result = benchmark(**args)
    elif action == "bench-panda":
        from .panda_benchmark import benchmark

        result = benchmark(**args)
    elif action == "bench-panda-rgb":
        from .panda_benchmark import benchmark_rgb

        result = benchmark_rgb(**args)
    elif action == "bench-v3":
        from .v3_benchmark import benchmark

        result = benchmark(**args)
    elif action == "gpu-check":
        from .gpu import capability

        result = capability()
    elif action == "bench-gpu":
        from .gpu_benchmark import benchmark

        result = benchmark(**args)
    elif action == "bench-cpu-batch":
        from .cpu_batch_benchmark import benchmark

        result = benchmark(**args)
    else:
        from .benchmark import benchmark_rgb

        result = benchmark_rgb(**args)
    text = json.dumps(result, indent=2, allow_nan=False)
    if dest:
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(text + "\n", encoding="utf-8")
    print(text)
    if result.get("success") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
