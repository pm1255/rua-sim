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

These results establish the MuJoCo CPU-to-RUA-Sim and GPU batch baselines. They do not establish an Isaac Sim speedup or full visual-policy parity yet.
