"""Engine checks for chat aggregation over Jev specialist findings."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from autojudge.jev.client import JEV_MODEL
from autojudge.jev.contracts import (
    EvaluationCase,
    EvaluationSpec,
    EvidenceEvent,
    JudgePlan,
    MetricSpec,
    SpecialistPlan,
    TargetSpec,
)
from autojudge.jev.engine import JevEvaluator


def _case_and_spec() -> tuple[EvaluationCase, EvaluationSpec]:
    case = EvaluationCase(
        case_id="failed-attempt",
        task="Find the first decisive mistake",
        events=[
            EvidenceEvent(id="event_1", index=1, actor="Alice", content="First event"),
            EvidenceEvent(id="event_2", index=2, actor="Bob", content="Second event"),
        ],
    )
    spec = EvaluationSpec(
        benchmark_id="attribution",
        taxonomy="Find the first causal mistake",
        targets=[
            TargetSpec(
                id="origin_message",
                question="Which event first caused the failure?",
                source="events",
                allow_none=False,
            )
        ],
        metrics=[
            MetricSpec(
                id="step_accuracy",
                target="origin_message",
                projection="index",
                label="step",
            )
        ],
    )
    return case, spec


def _plan() -> JudgePlan:
    return JudgePlan(
        specialists=[
            SpecialistPlan(
                name="SCOPE_A",
                target_id="origin_message",
                question="Check scope A.",
            ),
            SpecialistPlan(
                name="SCOPE_B",
                target_id="origin_message",
                question="Check scope B.",
            ),
        ]
    )


class _FakeAggregator:
    model = "fake-chat-aggregator"

    def __init__(self, selected_ids: list[str]) -> None:
        self.selected_ids = selected_ids
        self.calls: list[dict[str, Any]] = []

    async def choose(
        self,
        *,
        state: dict[str, Any],
        target: Any,
        candidates: list[Any],
        allow_none: bool,
    ) -> tuple[str, list[str], str | None, dict[str, Any]]:
        self.calls.append(
            {
                "state": state,
                "target": target,
                "candidates": candidates,
                "allow_none": allow_none,
            }
        )
        return (
            "ok",
            self.selected_ids,
            None,
            {
                "model": self.model,
                "elapsed_seconds": 0.25,
                "cost_usd": 0.05,
                "recorded_cost_usd": 0.05,
                "cost_complete": True,
                "cost_source": "catalog_estimate",
                "input_tokens": 100,
                "output_tokens": 10,
                "status": "ok",
                "error": None,
            },
        )


def _transport() -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        criteria = payload["questions"]["q"]["criteria"]
        return httpx.Response(
            200,
            json={
                "model": JEV_MODEL,
                "answers": {
                    "q": {
                        "type": "choice",
                        "choice": "c_1",
                        "probabilities": {key: 1.0 / len(criteria) for key in criteria},
                    }
                },
                "usage": {"input_tokens": 10, "output_tokens": 1, "cost": 0.01},
            },
        )

    return httpx.MockTransport(respond)


@pytest.mark.asyncio
async def test_engine_runs_chat_aggregator_over_same_specialist_findings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "autojudge.jev.client.decision_connection",
        lambda: ("https://example.test/api/alpha/decisions", "test-key"),
    )
    case, spec = _case_and_spec()
    aggregator = _FakeAggregator(["event_2"])

    async with httpx.AsyncClient(transport=_transport()) as client:
        result = await JevEvaluator(client, max_attempts=1).evaluate(
            case, spec, _plan(), aggregator=aggregator
        )

    assert result["status"] == "ok"
    assert len(result["calls"]) == 2
    assert result["answers"]["origin_message"]["selected_ids"] == ["event_2"]
    assert [item["answer"]["selected_ids"] for item in result["findings"]] == [
        ["event_1"],
        ["event_1"],
    ]

    assert len(aggregator.calls) == 1
    seen = aggregator.calls[0]
    assert [item["selected_ids"] for item in seen["state"]["prior_judgments"]] == [
        ["event_1"],
        ["event_1"],
    ]
    first_finding = seen["state"]["prior_judgments"][0]
    assert first_finding["probabilities"] == pytest.approx(
        {"event_1": 1.0 / 3.0, "event_2": 1.0 / 3.0}
    )
    assert first_finding["none_probability"] == pytest.approx(1.0 / 3.0)
    assert seen["allow_none"] is False
    assert {candidate.id for candidate in seen["candidates"]} == {"event_1", "event_2"}

    assert result["jev_recorded_cost_usd"] == pytest.approx(0.02)
    assert result["aggregator"]["model"] == "fake-chat-aggregator"
    assert result["aggregator"]["recorded_cost_usd"] == pytest.approx(0.05)
    assert result["recorded_cost_usd"] == pytest.approx(0.07)
    assert result["cost_usd"] == pytest.approx(0.07)
    assert result["cost_complete"] is True


@pytest.mark.asyncio
async def test_engine_rejects_unknown_chat_aggregator_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "autojudge.jev.client.decision_connection",
        lambda: ("https://example.test/api/alpha/decisions", "test-key"),
    )
    case, spec = _case_and_spec()
    aggregator = _FakeAggregator(["missing"])

    async with httpx.AsyncClient(transport=_transport()) as client:
        result = await JevEvaluator(client, max_attempts=1).evaluate(
            case, spec, _plan(), aggregator=aggregator
        )

    assert result["status"] == "error"
    assert result["answers"]["origin_message"]["status"] == "error"
    assert "unknown" in (result["answers"]["origin_message"]["error"] or "")
    assert result["aggregator"]["status"] == "ok"


def test_top_probabilities_keeps_five_highest_without_none() -> None:
    from autojudge.jev.engine import _top_probabilities

    probabilities = {f"event_{index}": index / 10 for index in range(1, 8)}
    top = _top_probabilities(probabilities)
    assert top == {
        "event_7": 0.7,
        "event_6": 0.6,
        "event_5": 0.5,
        "event_4": 0.4,
        "event_3": 0.3,
    }
