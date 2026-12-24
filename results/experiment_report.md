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

## Parallel resource-matched comparison

The first GPU benchmark used a serial CPU loop over all worlds. A second benchmark now uses MuJoCo's official `mujoco.batch.Batch` with persistent CPU threads on the same host. The container has a 12-CPU affinity set, even though the host exposes 192 logical CPUs.

| CPU batch threads | GPU speedup at 512 worlds |
|---:|---:|
| 1 | 66.65x |
| 4 | 17.04x |
| 12 | **6.71x** |

The 12-thread row is the appropriate same-container parallel CPU comparison. Both paths use the same model, 512 worlds, 1000 physics steps, warmup, and no rendering or policy inference. The CPU and GPU are different device classes, so “same hardware resources” means the same server and container allocation. It does not mean equal CPU and GPU silicon or equal power budget.
