"""Loader for benchmark-grouped Markdown taxonomies, specs, and chat JSON schemas."""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from autojudge.decisions.contracts import EvaluationSpec

_BENCHMARKS_DIR = Path(__file__).resolve().parent
_BENCHMARK_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_JSON_BLOCK_RE = re.compile(r"```json[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)


def _benchmark_dir(benchmark: str) -> Path:
    if not _BENCHMARK_NAME_RE.match(benchmark):
        raise ValueError(f"Invalid benchmark name: {benchmark!r}")
    path = _BENCHMARKS_DIR / benchmark
    if not path.is_dir():
        raise FileNotFoundError(f"Unknown decision benchmark: {benchmark!r}")
    return path


@cache
def _read_md(benchmark: str, filename: str) -> str:
    path = _benchmark_dir(benchmark) / filename
    return path.read_text(encoding="utf-8").rstrip("\r\n")


def _extract_json_object(markdown: str, *, source: str) -> dict[str, Any]:
    matches = _JSON_BLOCK_RE.findall(markdown)
    if len(matches) != 1:
        raise ValueError(f"{source}: expected exactly one ```json code block, found {len(matches)}")
    parsed = json.loads(matches[0])
    if not isinstance(parsed, dict):
        raise TypeError(f"{source}: JSON block must be an object")
    return parsed


def load_benchmark_taxonomy(benchmark: str) -> str:
    """Load the taxonomy text from `<benchmark>/TAXONOMY.MD`."""
    return _read_md(benchmark, "TAXONOMY.MD")


def load_benchmark_spec(benchmark: str) -> EvaluationSpec:
    """Load and validate `EvaluationSpec` from `<benchmark>/SPEC.MD` + `TAXONOMY.MD`."""
    data = _extract_json_object(_read_md(benchmark, "SPEC.MD"), source=f"{benchmark}/SPEC.MD")
    data.setdefault("taxonomy", load_benchmark_taxonomy(benchmark))
    return EvaluationSpec.model_validate(data)


def load_benchmark_chat_schema(benchmark: str) -> dict[str, Any]:
    """Load and validate the Draft 2020-12 chat verdict schema from `<benchmark>/CHAT_SCHEMA.MD`."""
    schema = _extract_json_object(
        _read_md(benchmark, "CHAT_SCHEMA.MD"), source=f"{benchmark}/CHAT_SCHEMA.MD"
    )
    Draft202012Validator.check_schema(schema)
    return schema


__all__ = [
    "load_benchmark_chat_schema",
    "load_benchmark_spec",
    "load_benchmark_taxonomy",
]
