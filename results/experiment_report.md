# RUA-Sim v0.3 first single-GPU experiment

Hardware and commands are recorded in `experiment_manifest.json`.

## Current measurements

| Path | Result |
|---|---:|
| CPU reference awake Python rollout | 209.1–209.7 ms/episode |
| CPU sleep/native optimized rollout | 77.4–77.7 ms/episode |
| CPU rollout speedup | 2.70x |
| Continuous queue, 4 workers | 30.62 episodes/s |
| Active-region queue, 4 workers | 37.28 episodes/s |
| First 384x288 EGL RGB frame | 96.3 ms |
| Stable flat RGB frame | 0.221 ms |
| Stable layered RGB-D frame | 0.411 ms |
| Layered RGB-D pick-and-place episode | 82.8 ms |
| GPU batch speedup at 1 / 8 / 32 / 128 / 512 worlds | 0.181x / 1.428x / 5.240x / 21.573x / 74.402x |
| GPU 512-world throughput | 757,126 world-steps/s |

All 64 CPU Panda trials and all 16 v0.3 trials succeeded. The 1000-step GPU trajectory check completed with maximum absolute errors of `4.02e-8` in qpos and `2.38e-6` in qvel.

With `MUJOCO_GL=egl` and `RUA_TEST_GL=1`, the complete graphics test suite passed with 29 tests. The layered RGB-D path matched the flat reference in the existing pixel and depth checks.

These results establish internal MuJoCo backend profiling only. They do not establish the simulator-to-simulator speedup of RUA-Sim over an unmodified MuJoCo or Isaac Sim task. The headline comparison must use the benchmark contract in `benchmarks/README.md`.

## Main RUA-Sim versus MuJoCo comparison

The same Panda task, action sequence, model geometry, episode count, and worker count were run on the same 12-CPU-thread container. `mujoco_original` disables sleep and calls one `mj_step` per 2 ms step. `rua_sim_cpu` enables RUA-Sim sleep and native multi-step execution.

| Worker threads | MuJoCo episodes/s | RUA-Sim episodes/s | RUA-Sim speedup | Success |
|---:|---:|---:|---:|---:|
| 1 | 4.76 | 12.99 | **2.73x** | 100% / 100% |
| 4 | 16.23 | 34.64 | **2.13x** | 100% / 100% |
| 12 | 13.84 | 22.05 | **1.59x** | 100% / 100% |

The 12-thread result is lower because the container reaches CPU contention. The ablation shows why RUA-Sim is faster. Sleep contributes most of the gain at 1 and 4 workers, while native multi-step stepping becomes more important at 12 workers. The active-region query is not included in this headline because the current implementation is conservative and does not yet change collision filtering.

### v0.3.1 low-risk fast path

The optimized run reuses Panda IK workspaces and control buffers, avoids a
per-action state copy in rollout workers, and removes one redundant final
forward pass. The comparison still uses the same 12-CPU-thread container,
Panda geometry, seeds, action sequence, and three repeats. Every row completed
all episodes successfully.

| Worker threads | MuJoCo original episodes/s | RUA-Sim episodes/s | RUA-Sim speedup | Success |
|---:|---:|---:|---:|---:|
| 1 | 5.01 | 14.50 | **2.90x** | 100% / 100% |
| 4 | 19.30 | 52.07 | **2.70x** | 100% / 100% |
| 12 | 28.38 | 40.57 | **1.43x** | 100% / 100% |

The no-sleep native MuJoCo ablation reaches 49.93 episodes/s at 12 workers,
which shows that sleep is less helpful after the CPU is saturated. The result
does not support a general 10x or 100x CPU claim. Large batched GPU workloads
remain the route to much higher throughput, while online single-task control
is limited by contact solving, Python scheduling, and observation transfer.

Raw data is in
[`experiment_rua_vs_mujoco_optimized.json`](experiment_rua_vs_mujoco_optimized.json).

### Reconnected container quota check

After reconnecting, the container exposed 192 logical CPUs but its cgroup
`cpu.max` was `200000 100000`, which is a two-CPU quota. Running four or twelve
workers under that quota added contention and reduced throughput. With BLAS
threads set to one, the same task produced these medians:

| Worker threads | MuJoCo original episodes/s | RUA-Sim episodes/s | Success |
|---:|---:|---:|---:|
| 1 | 4.99 | 14.53 | 100% / 100% |
| 2 | 9.75 | **27.57** | 100% / 100% |
| 3 | 9.08 | 24.84 | 100% / 100% |
| 4 | 7.29 | 18.94 | 100% / 100% |

The current container should therefore use two simulation workers. The rollout
pool now reads cgroup CPU quota when `workers=None`, while explicit worker
counts remain available for dedicated hosts.

### Safe observation prefetch

`Workcell.prefetch_cameras()` and `PandaWorkcell.prefetch_cameras()` fill the
static background cache for fixed cameras before an agent requests its first
image. Later `layered` observations redraw dynamic bodies and composite them
over the cached background. Moving wrist cameras are skipped because their
background changes with pose. The cache is bounded to six camera-resolution
keys per environment.

## Parallel resource-matched comparison

The first GPU benchmark used a serial CPU loop over all worlds. A second benchmark now uses MuJoCo's official `mujoco.batch.Batch` with persistent CPU threads on the same host. The container has a 12-CPU affinity set, even though the host exposes 192 logical CPUs.

| CPU batch threads | GPU speedup at 512 worlds |
|---:|---:|
| 1 | 66.65x |
| 4 | 17.04x |
| 12 | **6.71x** |

The 12-thread row is the appropriate same-container parallel CPU comparison. Both paths use the same model, 512 worlds, 1000 physics steps, warmup, and no rendering or policy inference. The CPU and GPU are different device classes, so “same hardware resources” means the same server and container allocation. It does not mean equal CPU and GPU silicon or equal power budget.
