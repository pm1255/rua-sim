"""Convert low-level episodes into compact agentic replay records.

The converter keeps the original action sequence available through each
event's ``action_chunk``.  This is important for off-policy correction and
score-centering.  Keypoints provide a compact agentic view of the episode,
while the low-level chunk remains the source of truth for physics replay. The
default conversion keeps direct visual perception. It does not synthesize
``find`` or ``measure`` tool calls or replace camera frames with geometry
computed by the converter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


@dataclass
class EpisodeStep:
    """One recorded environment step.

    ``observation`` may contain NumPy arrays.  The converter does not mutate
    the observation and only copies the selected state fields into summaries.
    """

    observation: Mapping[str, Any]
    action: Any
    reward: float = 0.0
    done: bool = False
    info: Mapping[str, Any] = field(default_factory=dict)
    behavior_policy_version: str | None = None
    behavior_mode: str | None = None
    behavior_logprob: float | None = None


@dataclass
class AgenticEvent:
    """A compact event spanning one or more low-level control steps."""

    event_type: str
    start_step: int
    end_step: int
    observation_summary: dict[str, Any]
    observation_frame_keys: list[str]
    action_chunk: list[list[float]]
    reward_sum: float
    terminal: bool
    source: str = "derived"
    behavior_policy_version: str | None = None
    behavior_mode: str | None = None
    behavior_logprob: float | None = None
    perception_mode: str = "direct_image"
    perception_tools: list[str] = field(default_factory=list)

    @property
    def length(self) -> int:
        return self.end_step - self.start_step + 1

    def to_record(self) -> dict[str, Any]:
        """Return a JSON-compatible replay record."""

        return asdict(self)


@dataclass
class AgenticTrace:
    """Both the compressed agentic events and their low-level source."""

    events: list[AgenticEvent]
    episode_length: int
    task: str | None = None
    success: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def replay_records(self) -> list[dict[str, Any]]:
        return [event.to_record() for event in self.events]


def _as_float_list(value: Any) -> list[float]:
    array = np.asarray(value, dtype=float)
    return array.reshape(-1).tolist()


def _state_summary(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Keep proprioception and object poses while dropping image tensors."""

    summary: dict[str, Any] = {}
    for key, value in observation.items():
        key_lower = str(key).lower()
        if "image" in key_lower or "rgb" in key_lower or "depth" in key_lower:
            continue
        try:
            array = np.asarray(value)
        except Exception:
            continue
        if array.size == 0 or array.size > 256:
            continue
        if np.issubdtype(array.dtype, np.number):
            summary[str(key)] = array.reshape(-1).astype(float).tolist()
    return summary


def _frame_keys(observation: Mapping[str, Any]) -> list[str]:
    """Return references to original visual observations.

    The replay buffer can use these keys to load the original frames from its
    observation store. The converter does not serialize or alter image data.
    """

    return [
        str(key)
        for key in observation
        if any(token in str(key).lower() for token in ("image", "rgb", "depth"))
    ]


def _position_changes(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
    threshold: float,
) -> list[str]:
    changed: list[str] = []
    for key, value in current.items():
        if not str(key).endswith("_pos") or key not in previous:
            continue
        try:
            before = np.asarray(previous[key], dtype=float)
            after = np.asarray(value, dtype=float)
        except Exception:
            continue
        if before.shape == after.shape and before.size and float(np.linalg.norm(after - before)) >= threshold:
            changed.append(str(key))
    return changed


def _explicit_event(info: Mapping[str, Any]) -> str | None:
    for key in ("agentic_event", "event_type", "phase", "subgoal"):
        value = info.get(key)
        if value is not None and str(value):
            return str(value)
    if bool(info.get("is_success", False)) or bool(info.get("success", False)):
        return "success"
    return None


def convert_episode(
    steps: Iterable[EpisodeStep | Mapping[str, Any]],
    *,
    task: str | None = None,
    gripper_index: int = -1,
    gripper_threshold: float = 0.25,
    object_motion_threshold: float = 0.015,
    perception_mode: str = "direct_image",
    perception_tools: Sequence[str] | None = None,
    include_state_summary: bool = False,
) -> AgenticTrace:
    """Convert a low-level episode into event-level agentic records.

    Boundaries are created by explicit phase metadata, gripper transitions,
    meaningful object motion, and the terminal step.  The converter is
    deliberately deterministic so demonstrations can be regenerated without
    inventing hidden reasoning or perception tool calls. By default, original
    camera frames remain the model's perception source. Numeric state summaries
    can be enabled explicitly when they were part of the original policy input.
    """

    normalized: list[EpisodeStep] = []
    for item in steps:
        if isinstance(item, EpisodeStep):
            normalized.append(item)
            continue
        normalized.append(
            EpisodeStep(
                observation=item["observation"],
                action=item["action"],
                reward=float(item.get("reward", 0.0)),
                done=bool(item.get("done", False)),
                info=item.get("info", {}),
                behavior_policy_version=item.get("behavior_policy_version"),
                behavior_mode=item.get("behavior_mode"),
                behavior_logprob=item.get("behavior_logprob"),
            )
        )
    if not normalized:
        return AgenticTrace(events=[], episode_length=0, task=task)

    boundaries: dict[int, str] = {0: "episode_start"}
    previous_gripper: float | None = None
    previous_observation: Mapping[str, Any] | None = None
    for index, step in enumerate(normalized):
        explicit = _explicit_event(step.info)
        if explicit:
            boundaries[index] = explicit
        action = _as_float_list(step.action)
        if action:
            gripper = action[gripper_index]
            if previous_gripper is not None and abs(gripper - previous_gripper) >= gripper_threshold:
                boundaries.setdefault(index, "gripper_transition")
            previous_gripper = gripper
        if previous_observation is not None:
            changed = _position_changes(previous_observation, step.observation, object_motion_threshold)
            if changed:
                boundaries.setdefault(index, "object_motion")
        previous_observation = step.observation
        if step.done:
            boundaries[index] = "success" if _explicit_event(step.info) == "success" else "episode_end"

    starts = sorted(boundaries)
    events: list[AgenticEvent] = []
    for offset, start in enumerate(starts):
        end = starts[offset + 1] - 1 if offset + 1 < len(starts) else len(normalized) - 1
        segment = normalized[start : end + 1]
        first = segment[0]
        behavior_versions = {step.behavior_policy_version for step in segment if step.behavior_policy_version}
        behavior_modes = {step.behavior_mode for step in segment if step.behavior_mode}
        logprobs = [step.behavior_logprob for step in segment if step.behavior_logprob is not None]
        events.append(
            AgenticEvent(
                event_type=boundaries[start],
                start_step=start,
                end_step=end,
                observation_summary=(
                    _state_summary(first.observation) if include_state_summary else {}
                ),
                observation_frame_keys=_frame_keys(first.observation),
                action_chunk=[_as_float_list(step.action) for step in segment],
                reward_sum=float(sum(step.reward for step in segment)),
                terminal=bool(segment[-1].done),
                behavior_policy_version=next(iter(behavior_versions), None),
                behavior_mode=next(iter(behavior_modes), None),
                behavior_logprob=float(sum(logprobs)) if logprobs else None,
                perception_mode=perception_mode,
                perception_tools=list(perception_tools or ()),
            )
        )
    success = any(event.event_type == "success" for event in events)
    return AgenticTrace(events=events, episode_length=len(normalized), task=task, success=success)


def convert_records(
    records: Sequence[Mapping[str, Any]], **kwargs: Any
) -> AgenticTrace:
    """Convenience wrapper for JSON-like episode records."""

    return convert_episode(records, **kwargs)
