"""Tests for benchmark-grouped Markdown taxonomies, specs, and chat schemas."""

from __future__ import annotations

import pytest

from autojudge.decisions import (
    load_benchmark_chat_schema,
    load_benchmark_spec,
    load_benchmark_taxonomy,
)
from autojudge.decisions.benchmarks import _extract_json_object
from examples.decisions.run_ww_hand_summaries import CHAT_VERDICT_SCHEMA, WHO_AND_WHEN_SPEC


def test_load_who_and_when_benchmark_assets() -> None:
    taxonomy = load_benchmark_taxonomy("who_and_when")
    spec = load_benchmark_spec("who_and_when")
    schema = load_benchmark_chat_schema("who_and_when")

    assert taxonomy.startswith("Identify the first message containing the decisive causal mistake")
    assert spec.benchmark_id == "who_and_when"
    assert spec.taxonomy == taxonomy
    assert [t.id for t in spec.targets] == ["origin_event"]
    assert [m.id for m in spec.metrics] == ["agent_accuracy", "step_accuracy"]
    assert schema["required"] == ["mistake_step", "mistake_agent", "rationale"]
    assert WHO_AND_WHEN_SPEC == spec
    assert CHAT_VERDICT_SCHEMA == schema


def test_chat_schema_loader_returns_fresh_dict() -> None:
    first = load_benchmark_chat_schema("who_and_when")
    first["required"].append("extra")
    second = load_benchmark_chat_schema("who_and_when")
    assert second["required"] == ["mistake_step", "mistake_agent", "rationale"]


def test_invalid_or_unknown_benchmark_raises() -> None:
    with pytest.raises(ValueError):
        load_benchmark_taxonomy("../prompts")
    with pytest.raises(FileNotFoundError):
        load_benchmark_spec("nonexistent_benchmark")


def test_extract_json_object_requires_single_object_block() -> None:
    with pytest.raises(ValueError):
        _extract_json_object("# No block here", source="test.MD")
    with pytest.raises(ValueError):
        _extract_json_object("```json\n{}\n```\n```json\n{}\n```", source="test.MD")
    with pytest.raises(TypeError):
        _extract_json_object("```json\n[1, 2]\n```", source="test.MD")
