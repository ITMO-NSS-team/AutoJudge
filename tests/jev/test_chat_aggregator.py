"""Offline checks for the chat-model aggregator contract."""

from __future__ import annotations

import json
from typing import Any

import pytest

from autojudge.jev.aggregator import AggregationDecision, ChatAggregator
from autojudge.jev.contracts import TargetSpec
from autojudge.jev.engine import Candidate


def _target(*, allow_none: bool = False) -> TargetSpec:
    return TargetSpec(
        id="origin_message",
        question="Which event first caused the failure?",
        source="events",
        allow_none=allow_none,
    )


def _candidates() -> list[Candidate]:
    return [
        Candidate(key="c_1", id="event_1", description="Event 1 by Alice"),
        Candidate(key="c_2", id="event_2", description="Event 2 by Bob"),
    ]


def _aggregator(decision: Any) -> tuple[ChatAggregator, list[dict[str, Any]]]:
    aggregator = object.__new__(ChatAggregator)
    aggregator.model = "google/gemini-2.5-flash"
    aggregator._usage = None
    captured: list[dict[str, Any]] = []

    async def fake_run_agent(prompt: str) -> Any:
        captured.append(json.loads(prompt))
        return decision

    aggregator._run_agent = fake_run_agent  # type: ignore[method-assign]
    return aggregator, captured


@pytest.mark.asyncio
async def test_chat_aggregator_sends_candidates_and_findings() -> None:
    aggregator, captured = _aggregator(
        AggregationDecision(
            selected_ids=["event_1"],
            rationale="The first event introduces the wrong claim.",
        )
    )
    findings = [
        {
            "name": "SCOPE",
            "question": "Which event introduces the wrong claim?",
            "status": "ok",
            "selected_ids": ["event_1"],
        }
    ]

    status, selected_ids, error, stage = await aggregator.choose(
        state={"task": "Find the mistake", "prior_judgments": findings},
        target=_target(),
        candidates=_candidates(),
        allow_none=False,
    )

    assert (status, selected_ids, error) == ("ok", ["event_1"], None)
    payload = captured[0]
    assert payload["candidates"] == [
        {"id": "event_1", "description": "Event 1 by Alice"},
        {"id": "event_2", "description": "Event 2 by Bob"},
    ]
    assert payload["evidence"]["prior_judgments"] == findings
    assert payload["target"]["id"] == "origin_message"
    assert stage["status"] == "ok"
    assert stage["model"] == "google/gemini-2.5-flash"
    assert stage["cost_complete"] is False


@pytest.mark.asyncio
async def test_chat_aggregator_rejects_no_match_for_mandatory_target() -> None:
    aggregator, _ = _aggregator(
        AggregationDecision(none=True, rationale="No candidate is supported.")
    )

    status, selected_ids, error, stage = await aggregator.choose(
        state={"task": "Find the mistake"},
        target=_target(allow_none=False),
        candidates=_candidates(),
        allow_none=False,
    )

    assert status == "error"
    assert selected_ids == []
    assert error is not None and "no-match" in error
    assert stage["status"] == "error"
    assert stage["error"] == error


@pytest.mark.asyncio
async def test_chat_aggregator_allows_explicit_no_match() -> None:
    aggregator, _ = _aggregator(
        AggregationDecision(none=True, rationale="No candidate is supported.")
    )

    status, selected_ids, error, _ = await aggregator.choose(
        state={"task": "Find the mistake"},
        target=_target(allow_none=True),
        candidates=_candidates(),
        allow_none=True,
    )

    assert (status, selected_ids, error) == ("none", [], None)


@pytest.mark.asyncio
async def test_chat_aggregator_rejects_unknown_or_multiple_ids() -> None:
    unknown, _ = _aggregator(
        AggregationDecision(selected_ids=["missing"], rationale="Unknown id.")
    )
    status, _, error, _ = await unknown.choose(
        state={"task": "Find the mistake"},
        target=_target(),
        candidates=_candidates(),
        allow_none=False,
    )
    assert status == "error"
    assert error is not None and "unknown" in error

    multiple, _ = _aggregator(
        AggregationDecision(
            selected_ids=["event_1", "event_2"], rationale="Two candidates."
        )
    )
    status, _, error, _ = await multiple.choose(
        state={"task": "Find the mistake"},
        target=_target(),
        candidates=_candidates(),
        allow_none=False,
    )
    assert status == "error"
    assert error is not None and "single-choice" in error
