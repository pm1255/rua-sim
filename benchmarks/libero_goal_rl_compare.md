# LIBERO-Goal Agentic RL comparison

This protocol compares the original Agentic RL sampler with the optimized
RUA-Sim sampler. Both runs must use the same Fast-RUA SFT checkpoint, task
split, initial states, seed list, number of groups, response budget, camera
resolution and learner updates.

## Runs

The baseline uses the original Agentic RL loop and the original simulator.
The simulator-only run uses the same policy and rollout settings with RUA-Sim.
The full run uses RUA-Sim, direct-perception keypoint replay, the fast/slow
sampler, and score-centering. The fast and slow policies share the same input
modality. A converted episode never receives synthetic `find` or `measure`
calls unless those calls were present in the source trajectory.

Use `libero_goal` only for the first smoke run. The official Fast-RUA recipe
uses terminal success as the reward and groups multiple rollouts per sampled
initial state. Keep the group size unchanged across all variants.

## Required metrics

Each run writes one JSONL row per learner update with these fields.

```text
variant
seed
update
episodes
successes
environment_steps
rollout_wall_s
policy_inference_s
environment_step_s
learner_update_s
weight_sync_s
replay_io_s
episodes_per_second
successful_episodes_per_second
fast_calls
slow_calls
fallback_calls
rollback_calls
fallback_rate
success_rate
policy_version
```

Report learning curves against both learner update and wall-clock time. Report
deployment latency separately with batch size one and with the same fast/slow
routing threshold used during rollout. Training wall time includes learner
updates and weight synchronization, while deployment latency does not.

## Fairness checks

- Pin the same CPU worker count and GPU allocation.
- Use the same task IDs, initial-state files and random seeds.
- Keep reward computation and episode limits identical.
- Keep the same model checkpoint and tokenizer.
- Save behavior policy versions and log-probabilities for every online sample.
- Treat converted offline records as warm-start data, not exact on-policy data,
  when behavior log-probabilities are unavailable.
- Compare time to a fixed success target and cost per successful episode.

