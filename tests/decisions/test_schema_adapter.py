"""Tests for SchemaAdapter and EvaluationSpec compilation and verdict assembly."""

from __future__ import annotations

import pytest

from autojudge.decisions.contracts import EvaluationSpec, MetricSpec, Option, TargetSpec
from autojudge.decisions.normalization import normalize_trace
from autojudge.decisions.schema_adapter import (
    SchemaAdaptationError,
    adapt_evaluation_spec,
    adapt_output_schema,
    assemble_verdict,
)


def _sample_schema() -> dict:
    return {
        "type": "object",
        "required": ["verdict", "mistake_step", "mistake_agent", "is_recoverable", "rationale"],
        "properties": {
            "verdict": {"type": "string", "enum": ["pass", "fail"]},
            "mistake_step": {"type": "integer"},
            "mistake_agent": {"type": "string"},
            "is_recoverable": {"type": "boolean"},
            "rationale": {"type": "string"},
        },
    }


def test_adapt_schema_for_decisions_vs_chat():
    schema = _sample_schema()

    dec_plan = adapt_output_schema(schema, aggregator_backend="decisions")
    assert dec_plan.omitted_fields == {
        "rationale": "Free-text generation is unsupported by decision aggregator"
    }
    assert "rationale" not in dec_plan.adapted_schema["properties"]
    assert "rationale" not in dec_plan.adapted_schema["required"]
    target_ids = [t.id for t in dec_plan.targets]
    assert "origin_event" in target_ids
    assert "verdict" in target_ids
    assert "is_recoverable" in target_ids

    # step and agent share one linked events target
    step_binding = next(b for b in dec_plan.bindings if b.field_name == "mistake_step")
    agent_binding = next(b for b in dec_plan.bindings if b.field_name == "mistake_agent")
    assert step_binding.target_id == agent_binding.target_id == "origin_event"
    assert step_binding.projection == "index"
    assert agent_binding.projection == "actor"

    chat_plan = adapt_output_schema(schema, aggregator_backend="chat")
    assert chat_plan.omitted_fields == {}
    assert "rationale" in chat_plan.adapted_schema["properties"]
    assert "rationale" in chat_plan.adapted_schema["required"]


def test_protected_fields_cannot_be_omitted_by_decisions_adapter():
    bad_verdict_schema = {
        "type": "object",
        "required": ["verdict"],
        "properties": {"verdict": {"type": "string"}},
    }
    with pytest.raises(SchemaAdaptationError, match="Protected field 'verdict'"):
        adapt_output_schema(bad_verdict_schema, aggregator_backend="decisions")

    only_free_text = {
        "type": "object",
        "required": ["explanation"],
        "properties": {"explanation": {"type": "string"}},
    }
    with pytest.raises(SchemaAdaptationError, match="no decision-compatible fields"):
        adapt_output_schema(only_free_text, aggregator_backend="decisions")

    # Chat aggregator accepts free-text-only schemas cleanly
    chat_plan = adapt_output_schema(only_free_text, aggregator_backend="chat")
    assert len(chat_plan.targets) == 1
    assert chat_plan.targets[0].id == "overall_assessment"


def test_assemble_verdict_projects_linked_fields_and_validates():
    plan = adapt_output_schema(_sample_schema(), aggregator_backend="decisions")
    case = normalize_trace(
        "c1",
        "Check task",
        [
            {"id": 1, "agent": "Planner", "content": "plan"},
            {"id": 2, "agent": "Coder", "content": "bug"},
        ],
    )
    target_answers = {
        "origin_event": {
            "status": "ok",
            "selected": [
                {
                    "id": case.events[1].id,
                    "actor": case.events[1].actor,
                    "index": case.events[1].index,
                    "source_step": case.events[1].source_step,
                    "source_id": case.events[1].source_id,
                }
            ],
        },
        "verdict": {"status": "ok", "selected": [{"id": "fail"}]},
        "is_recoverable": {"status": "ok", "selected": [{"id": "false"}]},
    }
    verdict = assemble_verdict(target_answers, plan)
    assert verdict == {
        "verdict": "fail",
        "mistake_step": 2,
        "mistake_agent": "Coder",
        "is_recoverable": False,
    }


def test_adapt_evaluation_spec_passthrough():
    spec = EvaluationSpec(
        benchmark_id="webarena",
        taxonomy="WebArena check",
        targets=[
            TargetSpec(
                id="success",
                question="Was the task successful?",
                source="options",
                options=[
                    Option(id="Successful", description="Yes"),
                    Option(id="Unsuccessful", description="No"),
                ],
            )
        ],
        metrics=[
            MetricSpec(
                id="success_f1",
                target="success",
                kind="binary_f1",
                projection="id",
                label="success",
                positive_id="Successful",
            )
        ],
    )
    plan = adapt_evaluation_spec(spec, aggregator_backend="decisions")
    assert len(plan.targets) == 1
    assert plan.targets[0].id == "success"
    assert plan.bindings[0].projection == "id"
