import numpy as np

from rua_sim.agentic_trace import EpisodeStep, convert_episode


def test_converter_keeps_action_chunks_and_detects_events():
    records = [
        EpisodeStep({"robot0_eef_pos": np.zeros(3)}, [0, 0, 0, -1], 0.0),
        EpisodeStep({"robot0_eef_pos": np.zeros(3)}, [0, 0, 0, 1], 0.0),
        EpisodeStep({"robot0_eef_pos": np.array([0.03, 0, 0])}, [0, 0, 0, 1], 0.5, True, {"success": True}),
    ]
    trace = convert_episode(records, task="pick and place")
    assert trace.episode_length == 3
    assert trace.success is True
    assert [event.event_type for event in trace.events] == ["episode_start", "gripper_transition", "success"]
    assert trace.events[1].action_chunk == [[0.0, 0.0, 0.0, 1.0]]
    assert trace.events[-1].terminal is True
    assert trace.events[0].perception_mode == "direct_image"
    assert trace.events[0].perception_tools == []
    assert trace.events[0].observation_frame_keys == []


def test_converter_preserves_behavior_metadata():
    records = [
        {
            "observation": {"robot0_eef_pos": [0, 0, 0]},
            "action": [0, 0, 0, 0],
            "behavior_policy_version": "v7",
            "behavior_mode": "fast",
            "behavior_logprob": -0.2,
            "info": {"phase": "approach"},
        },
        {
            "observation": {"robot0_eef_pos": [0, 0, 0]},
            "action": [0, 0, 0, 0],
            "behavior_policy_version": "v7",
            "behavior_mode": "fast",
            "behavior_logprob": -0.3,
            "done": True,
        },
    ]
    trace = convert_episode(records)
    record = trace.replay_records()[0]
    assert record["behavior_policy_version"] == "v7"
    assert record["behavior_mode"] == "fast"
    assert record["behavior_logprob"] == -0.2
    assert trace.replay_records()[-1]["behavior_logprob"] == -0.3


def test_direct_perception_keeps_frame_references_without_synthetic_tools():
    records = [
        {
            "observation": {
                "agentview_image": np.zeros((4, 4, 3), dtype=np.uint8),
                "robot0_eye_in_hand_image": np.zeros((4, 4, 3), dtype=np.uint8),
                "robot0_eef_pos": [0, 0, 0],
            },
            "action": [0, 0, 0, 0],
            "done": True,
        }
    ]
    event = convert_episode(records).events[0]
    assert event.observation_frame_keys == ["agentview_image", "robot0_eye_in_hand_image"]
    assert event.observation_summary == {}
    assert event.perception_tools == []
