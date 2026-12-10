"""Normalize raw agent traces and benchmark rows without leaking gold labels."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .contracts import EvaluationCase, EvidenceEvent, ReferenceCase

_WHO_AND_WHEN_REFERENCE_KEYS = frozenset(
    {
        "mistake_agent",
        "mistake_step",
        "mistake_reason",
        "groundtruth",
        "ground_truth",
        "correct_answer",
        "is_correct",
        "is_corrected",
    }
)


def _embedded_reference_key(value: Any) -> str | None:
    """Reject gold annotation fields before trace steps reach judge inputs."""
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, float) and not math.isfinite(current):
            raise ValueError("Trace history contains a non-finite number")
        if isinstance(current, dict):
            for key, child in current.items():
                if key in _WHO_AND_WHEN_REFERENCE_KEYS:
                    return key
                pending.append(child)
        elif isinstance(current, list):
            pending.extend(current)
    return None


def _extract_actor(item: Mapping[str, Any]) -> tuple[str | None, str | None]:
    role = item.get("role") if isinstance(item.get("role"), str) else None
    for key in ("agent", "name", "actor"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), role
    if role:
        actor = role.split(" (", 1)[0].strip()
        return (actor or None), role
    return None, None


def normalize_trace(
    case_id: str,
    task: str,
    history: Sequence[Mapping[str, Any]],
    *,
    summary: str | None = None,
    step_summaries: Mapping[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvaluationCase:
    """Convert arbitrary history steps into a validated EvaluationCase."""
    if not history:
        raise ValueError("Trace history must be a non-empty sequence")

    events: list[EvidenceEvent] = []
    for pos, item in enumerate(history):
        if not isinstance(item, Mapping):
            raise ValueError(f"Trace step at position {pos} must be a mapping")
        actor, role = _extract_actor(item)
        raw_id = item.get("id")
        if raw_id is None and "step" in item:
            raw_id = item.get("step")
        event_id = f"message_{pos + 1}"
        source_id = str(raw_id) if raw_id is not None else None
        raw_step = item.get("step")
        source_step = (
            raw_step
            if isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step >= 0
            else pos
        )

        content = item.get("content") if "content" in item else dict(item)
        if step_summaries is not None:
            for lookup in (event_id, source_id, str(pos + 1), str(source_step)):
                if lookup is not None and lookup in step_summaries:
                    content = step_summaries[lookup]
                    break

        events.append(
            EvidenceEvent(
                id=event_id,
                index=pos + 1,
                actor=actor,
                role=role,
                content=content,
                source_step=source_step,
                source_id=source_id,
            )
        )

    return EvaluationCase(
        case_id=case_id,
        task=task,
        events=events,
        summary=summary,
        metadata=metadata or {},
    )


def normalize_who_and_when_row(row: Mapping[str, Any]) -> tuple[EvaluationCase, ReferenceCase]:
    """Convert one labeled Who&When row, keeping gold labels strictly in ReferenceCase."""
    history = row["history"]
    if not isinstance(history, list) or not history:
        raise ValueError("Who&When history must be a non-empty list")

    events: list[EvidenceEvent] = []
    for source_step, message in enumerate(history):
        if not isinstance(message, dict):
            raise ValueError(f"Who&When history item {source_step} must be an object")
        reference_key = _embedded_reference_key(message)
        if reference_key is not None:
            raise ValueError(
                f"Who&When history item {source_step} contains reference field {reference_key!r}"
            )
        actor, role = _extract_actor(message)
        if not actor:
            raise ValueError(f"Who&When history item {source_step} has no actor")
        source_id = message.get("id")
        events.append(
            EvidenceEvent(
                id=f"message_{source_step + 1}",
                index=source_step + 1,
                actor=actor,
                role=role,
                content=message,
                source_step=source_step,
                source_id=str(source_id) if source_id is not None else None,
            )
        )

    raw_case_id = row["question_ID"]
    if isinstance(raw_case_id, bool) or not isinstance(raw_case_id, (str, int)):
        raise ValueError("Who&When question_ID must be a string or integer")
    case_id = str(raw_case_id).strip()
    if not case_id:
        raise ValueError("Who&When question_ID must be non-empty")
    case = EvaluationCase(case_id=case_id, task=row["question"], events=events)

    raw_step = row["mistake_step"]
    if isinstance(raw_step, bool):
        raise ValueError("Who&When mistake_step must be an integer")
    try:
        source_step = int(raw_step)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Who&When mistake_step must be an integer") from exc
    if source_step != raw_step and str(source_step) != str(raw_step).strip():
        raise ValueError("Who&When mistake_step must be an integer")
    if not 0 <= source_step < len(events):
        raise ValueError("Who&When mistake_step is outside the history")

    reference_agent = row["mistake_agent"]
    if not isinstance(reference_agent, str) or not reference_agent.strip():
        raise ValueError("Who&When mistake_agent must be non-empty")
    reference_agent = reference_agent.strip()
    if events[source_step].actor != reference_agent:
        raise ValueError(
            f"Who&When mistake_agent {reference_agent!r} does not match "
            f"the actor at mistake_step {source_step}: {events[source_step].actor!r}"
        )
    reference = ReferenceCase(
        case_id=case.case_id,
        labels={"agent": reference_agent, "step": source_step + 1},
    )
    return case, reference
