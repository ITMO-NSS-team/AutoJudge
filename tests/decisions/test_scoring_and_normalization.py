"""Tests for trace normalization, gold leak checks, and benchmark scoring."""

from __future__ import annotations

import pytest

from autojudge.decisions.contracts import (
    EvaluationSpec,
    MetricSpec,
    Option,
    ReferenceCase,
    TargetSpec,
)
from autojudge.decisions.normalization import normalize_trace, normalize_who_and_when_row
from autojudge.decisions.scoring import aggregate_metric_scores, score_case_answers


def test_normalize_trace_with_step_summaries():
    history = [
        {"id": 10, "agent": "Planner", "content": "very long original planner step"},
        {"id": 20, "role": "Coder (-> Verifier)", "content": "very long original coder step"},
    ]
    case = normalize_trace(
        "case_summary",
        "Solve task",
        history,
        step_summaries={"10": "Short plan", "message_2": "Short code"},
    )
    assert [ev.id for ev in case.events] == ["message_1", "message_2"]
    assert [ev.actor for ev in case.events] == ["Planner", "Coder"]
    assert [ev.content for ev in case.events] == ["Short plan", "Short code"]


def test_normalize_who_and_when_rejects_embedded_gold():
    valid_row = {
        "question_ID": "ww_42",
        "question": "Fix bug",
        "history": [
            {"role": "Planner", "content": "Step 0"},
            {"name": "Coder", "content": "Step 1"},
        ],
        "mistake_step": 1,
        "mistake_agent": "Coder",
    }
    case, ref = normalize_who_and_when_row(valid_row)
    assert case.case_id == "ww_42"
    assert ref.labels == {"agent": "Coder", "step": 2}

    leaky_row = {
        **valid_row,
        "history": [
            {"role": "Planner", "content": "ok"},
            {"name": "Coder", "content": "bad", "mistake_step": 1},
        ],
    }
    with pytest.raises(ValueError, match="reference field 'mistake_step'"):
        normalize_who_and_when_row(leaky_row)


def test_score_case_answers_and_aggregate():
    case = normalize_trace(
        "c1",
        "Task",
        [
            {"id": 1, "agent": "Planner", "content": "a"},
            {"id": 2, "agent": "Coder", "content": "b"},
        ],
    )
    spec = EvaluationSpec(
        benchmark_id="combo",
        taxonomy="Combo",
        targets=[
            TargetSpec(id="origin", question="Origin?", source="events", cardinality="one"),
            TargetSpec(
                id="success",
                question="Success?",
                source="options",
                options=[Option(id="Yes", description="Yes"), Option(id="No", description="No")],
            ),
            TargetSpec(
                id="spans", question="Spans?", source="events", cardinality="many", allow_none=True
            ),
        ],
        metrics=[
            MetricSpec(
                id="agent_acc", target="origin", kind="exact", projection="actor", label="agent"
            ),
            MetricSpec(
                id="step_acc", target="origin", kind="exact", projection="index", label="step"
            ),
            MetricSpec(
                id="succ_f1",
                target="success",
                kind="binary_f1",
                projection="id",
                label="success",
                positive_id="Yes",
            ),
            MetricSpec(id="span_f1", target="spans", kind="set_f1", projection="id", label="spans"),
        ],
    )
    ref = ReferenceCase(
        case_id="c1",
        labels={"agent": "Coder", "step": 2, "success": "Yes", "spans": ["message_1", "message_2"]},
    )
    answers = {
        "origin": {"status": "ok", "selected": [{"id": "message_2"}]},
        "success": {"status": "ok", "selected": [{"id": "Yes"}]},
        "spans": {"status": "ok", "selected": [{"id": "message_2"}]},
    }
    row_scores = score_case_answers(answers, case, spec, ref)
    assert row_scores["agent_acc"]["value"] == 1.0
    assert row_scores["step_acc"]["value"] == 1.0
    assert row_scores["succ_f1"]["value"] == 1.0
    assert row_scores["span_f1"]["value"] == pytest.approx(2 / 3)

    agg = aggregate_metric_scores([row_scores], spec)
    assert agg["agent_acc"]["value"] == 1.0
    assert agg["succ_f1"]["value"] == 1.0
    assert agg["span_f1"]["micro_f1"] == pytest.approx(2 / 3)
