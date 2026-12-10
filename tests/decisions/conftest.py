"""Test fixtures preventing tests from sending telemetry to real Langfuse."""

from __future__ import annotations

import os

import pytest

os.environ["LANGFUSE_TRACING_ENABLED"] = "false"


@pytest.fixture(autouse=True)
def _disable_real_langfuse(monkeypatch: pytest.MonkeyPatch):
    import autojudge.utils.langfuse_utils as lf_utils

    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    monkeypatch.setattr(lf_utils, "_instrumentation_enabled", False)
    monkeypatch.setattr(lf_utils, "langfuse", None)
    yield
    monkeypatch.setattr(lf_utils, "_instrumentation_enabled", False)
    monkeypatch.setattr(lf_utils, "langfuse", None)
