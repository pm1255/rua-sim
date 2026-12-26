from rua_sim.agentic_rl import DualModeSampler, PolicyOutput, ReplayBuffer
from rua_sim.agentic_trace import EpisodeStep, convert_episode


def test_replay_keeps_offline_and_online_records_separate():
    trace = convert_episode([
        EpisodeStep({"robot0_eef_pos": [0, 0, 0]}, [0, 0, 0, -1], done=True),
    ], task="goal")
    buffer = ReplayBuffer(capacity=4)
    buffer.add_trace(trace, source="offline_derived")
    buffer.add({"event_type": "online", "source": "online"})
    assert len(buffer.records(source="offline_derived")) == 1
    assert len(buffer.records(source="online")) == 1


def test_dual_mode_sampler_falls_back_after_validation_failure():
    calls = []

    def fast(obs, context):
        calls.append("fast")
        return PolicyOutput(action_chunk=[[0]], confidence=0.9)

    def slow(obs, context):
        calls.append("slow")
        return PolicyOutput(action_chunk=[[1]], mode="slow")

    sampler = DualModeSampler(fast, slow, validator=lambda out, obs, ctx: False)
    result = sampler.sample({}, {})
    assert result.action_chunk == [[1]]
    assert calls == ["fast", "slow"]
    assert sampler.metrics.fallback_calls == 1
