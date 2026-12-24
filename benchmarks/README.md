# Simulator-to-simulator benchmark

This benchmark answers one question

> For the same task, observation contract, environment count, hardware budget,
> and quality target, how much faster is RUA-Sim than the original simulator?

## Compared systems

| ID | System | Required mode |
|---|---|---|
| `mujoco_original` | Unmodified MuJoCo task and wrapper | CPU batch and the original rendering path |
| `rua_sim` | RUA-Sim optimized task | CPU and GPU paths selected by the same workload manifest |
| `isaac_sim_original` | Original Isaac Sim or Isaac Lab task | PhysX and the original renderer |

The existing `reference_awake_python`, `mujoco.batch.Batch`, and MJWarp runs are
backend profiling data. They are kept as diagnostics and are not the headline
simulator comparison.

## Canonical task

The first common task is Panda/Franka pick-and-place. It uses a table, one cube,
12 distractors, a 2 ms physics step, a 100 Hz control interface, and a 384x288
RGB-D front camera. The action and observation schemas are fixed in
`task_contract.json`. Isaac assets must be mapped to the same contract before
their measurements are accepted.

## Resource contract

Each run records the full CPU affinity, CPU thread count, GPU UUID, GPU memory,
process count, environment count, power profile, software versions, and cache
state. The first comparison uses one RTX 4090 and the same 12-CPU-thread
container allocation. No system gets extra worker processes or additional GPUs.

## Measurement tracks

1. `startup` measures import, asset load, scene creation, reset, and first step.
2. `physics` measures environment stepping without rendering or policy inference.
3. `state_observation` includes state, reward, reset, and nonvisual observations.
4. `rgbd` includes the same camera count, resolution, depth format, and cadence.
5. `rollout` includes the same policy checkpoint and inference device.
6. `training` includes rollout collection and the same optimizer update budget.

Every track reports median, p95 latency, throughput, VRAM, system memory, CPU
utilization, and task metrics. A speedup is reported only when both systems pass
the same success-rate, reward, trajectory, contact, and RGB-D quality gates.

## Quality gates

- 1000 identical-control state rollouts
- 1000 seeded task episodes
- success rate difference no larger than 1 percentage point
- reward and episode-length confidence intervals overlap
- end-effector and object pose error below the task threshold
- RGB-D error reported separately for exact pixels and task-relevant masks

If a renderer or asset changes visual fidelity, that result is placed in a
separate fidelity tier and is not merged with the equal-fidelity headline.
