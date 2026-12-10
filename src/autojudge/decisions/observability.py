"""Langfuse generation and trace instrumentation for Decisions execution."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

from autojudge.utils.langfuse_utils import (
    check_langfuse_env,
    is_instrumentation_enabled,
    setup_langfuse_instrumentation,
)

_MAX_TRACE_STATE_CHARS = 200_000


def _get_langfuse_client() -> Any:
    if not is_instrumentation_enabled() and check_langfuse_env():
        setup_langfuse_instrumentation()
    if not is_instrumentation_enabled():
        return None
    try:
        from langfuse import get_client

        return get_client()
    except Exception:
        return None


def _ascii_200(value: str | None) -> str | None:
    if value is None:
        return None
    ascii_text = value.encode("ascii", errors="ignore").decode("ascii").strip()
    return ascii_text[:200] if ascii_text else None


def _scalar_str_metadata(metadata: dict[str, Any] | None) -> dict[str, str] | None:
    if not metadata:
        return None
    result: dict[str, str] = {}
    for key, val in metadata.items():
        if val is None or not isinstance(val, (str, int, float, bool)):
            continue
        k = _ascii_200(str(key))
        v = _ascii_200(str(val))
        if k and v is not None:
            result[k] = v
    return result or None


@dataclass
class _TraceHandle:
    trace_id: str | None = None
    _client: Any = field(default=None, repr=False)
    _observation: Any = field(default=None, repr=False)
    _input: Any = field(default=None, repr=False)

    def set_output(self, output: Any) -> None:
        if self._observation is not None and hasattr(self._observation, "update"):
            self._observation.update(output=output)
        if self._client is not None and hasattr(self._client, "set_current_trace_io"):
            self._client.set_current_trace_io(input=self._input, output=output)

    def score(self, name: str, value: float | str, comment: str | None = None) -> None:
        if self._client is not None and self.trace_id and hasattr(self._client, "create_score"):
            self._client.create_score(
                trace_id=self.trace_id,
                name=name,
                value=value,
                comment=comment,
            )


@contextmanager
def decision_trace(
    *,
    name: str,
    session_id: str | None = None,
    tags: list[str] | None = None,
    input_data: Any = None,
    metadata: dict[str, Any] | None = None,
    flush: bool = True,
) -> Iterator[_TraceHandle]:
    """Create a root Langfuse observation/trace spanning planning and Decision calls."""
    client = _get_langfuse_client()
    if client is None or not hasattr(client, "start_as_current_observation"):
        yield _TraceHandle()
        return

    try:
        from langfuse import propagate_attributes
    except Exception:
        propagate_attributes = None  # type: ignore[assignment]

    str_meta = _scalar_str_metadata(metadata)
    clean_tags = [t for t in (_ascii_200(tag) for tag in (tags or [])) if t] or None
    clean_session = _ascii_200(session_id)
    clean_trace_name = _ascii_200(name)
    prop_ctx = (
        propagate_attributes(
            session_id=clean_session,
            trace_name=clean_trace_name,
            tags=clean_tags,
            metadata=str_meta,
        )
        if propagate_attributes is not None
        and any(x is not None for x in (clean_session, clean_trace_name, clean_tags, str_meta))
        else nullcontext()
    )

    try:
        with client.start_as_current_observation(
            name=name,
            as_type="span",
            input=input_data,
            metadata=metadata,
        ) as obs:
            with prop_ctx:
                trace_id = (
                    client.get_current_trace_id()
                    if hasattr(client, "get_current_trace_id")
                    else None
                ) or getattr(obs, "trace_id", None)
                handle = _TraceHandle(
                    trace_id=trace_id,
                    _client=client,
                    _observation=obs,
                    _input=input_data,
                )
                try:
                    yield handle
                except Exception as exc:
                    if hasattr(obs, "update"):
                        obs.update(level="ERROR", status_message=str(exc))
                    raise
    finally:
        if flush and hasattr(client, "flush"):
            client.flush()


def score_langfuse_trace(
    trace_id: str | None,
    scores: dict[str, float],
    *,
    comment: str | None = None,
) -> None:
    """Attach numeric evaluation scores to a recorded Langfuse trace ID."""
    if not trace_id or not scores:
        return
    client = _get_langfuse_client()
    if client is None or not hasattr(client, "create_score"):
        return
    for name, value in scores.items():
        client.create_score(trace_id=trace_id, name=name, value=float(value), comment=comment)
    if hasattr(client, "flush"):
        client.flush()


def _bounded_trace_state(state: dict[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(state, ensure_ascii=False, allow_nan=False)
    if len(encoded) <= _MAX_TRACE_STATE_CHARS:
        return state
    events = state.get("events")
    return {
        "case_id": state.get("case_id"),
        "task": state.get("task"),
        "event_count": len(events) if isinstance(events, list) else 0,
        "state_truncated": True,
        "state_chars": len(encoded),
    }


def record_decision_response(
    observation: Any,
    raw: dict[str, Any],
    *,
    decisions: dict[str, Any] | None = None,
) -> None:
    """Attach provider usage, provider-reported cost, and validated decisions."""
    if observation is None:
        return
    usage = raw.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    tokens = {
        target: usage[source]
        for source, target in (("input_tokens", "input"), ("output_tokens", "output"))
        if type(usage.get(source)) is int and usage[source] >= 0
    }
    output_payload = dict(raw)
    if decisions is not None:
        output_payload["decisions"] = decisions
    update: dict[str, Any] = {"output": output_payload, "usage_details": tokens}
    cost = usage.get("cost")
    if (
        isinstance(cost, (int, float))
        and not isinstance(cost, bool)
        and math.isfinite(cost)
        and cost >= 0
    ):
        update["cost_details"] = {"total": float(cost)}
    if isinstance(raw.get("model"), str):
        update["model"] = raw["model"]
    observation.update(**update)


@contextmanager
def decision_generation(
    *,
    stage: str,
    batch_id: str,
    attempt: int,
    model: str,
    state: dict[str, Any],
    questions: dict[str, dict[str, Any]],
) -> Iterator[Any]:
    """Record one physical Decisions HTTP attempt under the active Langfuse trace."""
    client = _get_langfuse_client()
    if client is None or not hasattr(client, "start_as_current_observation"):
        yield None
        return

    with client.start_as_current_observation(
        name=f"decision-{stage}-{batch_id}-attempt-{attempt}",
        as_type="generation",
        model=model,
        input={
            "model": model,
            "state": _bounded_trace_state(state),
            "questions": questions,
        },
        metadata={
            "stage": stage,
            "batch_id": batch_id,
            "attempt": attempt,
            "question_count": len(questions),
            "question_ids": list(questions),
        },
    ) as observation:
        try:
            yield observation
        except Exception as exc:
            raw = getattr(exc, "raw_response", None)
            if isinstance(raw, dict):
                record_decision_response(observation, raw)
            observation.update(level="ERROR", status_message=str(exc))
            raise
