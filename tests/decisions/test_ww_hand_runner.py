"""Tests for OpenCode Go / Jev env config and Who&When Hand summarized runner."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autojudge.decisions.observability import decision_trace, score_langfuse_trace
from autojudge.decisions.transport import DecisionTransport
from autojudge.model_connection import (
    DecisionTransportConfig,
    chat_api_key,
    chat_extra_settings,
    chat_model_profile,
    chat_provider,
    is_custom_chat_gateway,
    meta_reasoning_effort,
    meta_reasoning_enabled,
    opencode_base_url,
    opencode_session_id,
)
from autojudge.utils import langfuse_utils
from examples.decisions.run_ww_hand_summaries import (
    load_ww_hand_clean,
    load_ww_hand_summarized,
    run_evaluation,
)


def test_opencode_go_and_jev_aliases_in_model_connection():
    env_v1 = {
        "OPENCODE_BASE_URL": "https://opencode.ai/inference/go/openai/v1/",
        "OPENCODE_API_KEY": "oc-secret",
        "OPENROUTER_API_KEY": "or-secret",
    }
    assert opencode_base_url(env_v1) == "https://opencode.ai/inference/go/openai/v1"
    assert is_custom_chat_gateway(env_v1) is True
    assert chat_api_key(env_v1) == "oc-secret"
    provider = chat_provider("oc-secret", env=env_v1)
    assert str(provider.base_url).rstrip("/") == "https://opencode.ai/inference/go/openai/v1"
    assert provider.client.default_headers["x-opencode-session"] == opencode_session_id(env_v1)

    env_sess = {**env_v1, "OPENCODE_SESSION_ID": "sess-custom-1"}
    provider_sess = chat_provider("oc-secret", env=env_sess)
    assert provider_sess.client.default_headers["x-opencode-session"] == "sess-custom-1"

    profile = chat_model_profile(env_v1)
    assert profile is not None
    assert profile["default_structured_output_mode"] == "prompted"
    assert profile["supports_json_schema_output"] is False

    oc_settings = chat_extra_settings(env_sess)
    assert oc_settings["extra_headers"]["User-Agent"] == "autojudge/0.1.0"
    assert oc_settings["extra_headers"]["x-opencode-session"] == "sess-custom-1"
    assert "extra_body" not in oc_settings

    omni_settings = chat_extra_settings({"OMNIROUTE_BASE_URL": "http://127.0.0.1:20128"})
    assert omni_settings == {"extra_body": {"reasoning": {"enabled": False}}}

    # Strips /chat/completions suffix when provided in OpenCode endpoint form
    env_cc = {
        "OPENCODE_BASE_URL": "https://opencode.ai/inference/go/openai/v1/chat/completions",
        "OPENCODE_API_KEY": "oc-secret",
    }
    assert opencode_base_url(env_cc) == "https://opencode.ai/inference/go/openai/v1"

    # JEV_DECISIONS_URL / JEV_API_KEY aliases work without falling back to OpenCode/OpenRouter keys
    jev_cfg = DecisionTransportConfig.from_env(
        {
            "JEV_DECISIONS_URL": "https://routerai.ru/api/v1/decisions",
            "JEV_API_KEY": "jev-secret",
            "JEV_MODEL": "typesafe/jev-1.14",
            "OPENCODE_API_KEY": "oc-secret",
            "OPENROUTER_API_KEY": "or-secret",
        }
    )
    assert jev_cfg.endpoint == "https://routerai.ru/api/v1/decisions"
    assert jev_cfg.api_key == "jev-secret"

    jev_no_key = DecisionTransportConfig.from_env(
        {
            "JEV_DECISIONS_URL": "https://routerai.ru/api/v1/decisions",
            "JEV_MODEL": "typesafe/jev-1.14",
            "OPENCODE_API_KEY": "oc-secret",
            "OPENROUTER_API_KEY": "or-secret",
        }
    )
    assert jev_no_key.api_key is None

    assert meta_reasoning_effort({"META_AGENT_REASONING": "low"}) == "low"
    assert meta_reasoning_effort({"META_AGENT_REASONING": "off"}) is None
    assert meta_reasoning_enabled({"META_AGENT_REASONING": "low"}) is True
    assert chat_extra_settings({"META_AGENT_REASONING": "low"}) == {
        "extra_body": {"reasoning": {"effort": "low"}}
    }
    assert chat_extra_settings(
        {"OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1", "META_AGENT_REASONING": "minimal"}
    ) == {"extra_body": {"reasoning": {"effort": "minimal"}}}
    assert chat_extra_settings(
        {"OMNIROUTE_BASE_URL": "http://127.0.0.1:20128", "META_AGENT_REASONING": "minimal"}
    ) == {"extra_body": {"reasoning": {"effort": "minimal"}}}


def _write_synthetic_ww_dataset(root: Path) -> tuple[Path, Path]:
    raw_dir = root / "raw"
    sum_dir = root / "sum"
    raw_dir.mkdir(parents=True)
    sum_dir.mkdir(parents=True)

    rows = [
        {
            "question_ID": "case-a",
            "question": "Fix query A",
            "history": [
                {"name": "Planner", "role": "Planner", "content": "RAW_A_0"},
                {"name": "Coder", "role": "Coder", "content": "RAW_A_1"},
            ],
            "mistake_step": 1,
            "mistake_agent": "Coder",
        },
        {
            "question_ID": "case-b",
            "question": "Fix query B",
            "history": [
                {"name": "Planner", "role": "Planner", "content": "RAW_B_0"},
                {"name": "Verifier", "role": "Verifier", "content": "RAW_B_1"},
            ],
            "mistake_step": 0,
            "mistake_agent": "Planner",
        },
        {
            "question_ID": "case-bad-strict",
            "question": "Out of range",
            "history": [
                {"name": "Planner", "role": "Planner", "content": "RAW_C_0"},
            ],
            "mistake_step": 5,
            "mistake_agent": "Planner",
        },
    ]
    for row in rows:
        qid = row["question_ID"]
        (raw_dir / f"{qid}_hc.json").write_text(json.dumps(row), encoding="utf-8")
        summaries = [
            {
                "id": f"{qid}_{idx + 1}",
                "name": msg["name"],
                "role": msg["role"],
                "content_summary": f"SUM_{qid}_{idx}",
            }
            for idx, msg in enumerate(row["history"])
        ]
        (sum_dir / f"{qid}.json").write_text(
            json.dumps({"step_by_step_summary": summaries}), encoding="utf-8"
        )
    return raw_dir, sum_dir


def test_load_ww_hand_summarized_cohorts_and_gold_isolation(tmp_path: Path):
    raw_dir, sum_dir = _write_synthetic_ww_dataset(tmp_path)

    strict = load_ww_hand_summarized(raw_dir, sum_dir, cohort="strict50")
    assert [c.case_id for c in strict.cases] == ["case-a", "case-b"]
    assert len(strict.skipped_in_strict) == 1
    assert strict.cases[0].summarized_case.events[1].content == "SUM_case-a_1"
    assert strict.cases[0].raw_case.events[1].content["content"] == "RAW_A_1"
    assert strict.cases[0].reference.labels == {"agent": "Coder", "step": 2}

    all_cases = load_ww_hand_summarized(raw_dir, sum_dir, cohort="all58")
    assert [c.case_id for c in all_cases.cases] == ["case-a", "case-b", "case-bad-strict"]


@pytest.mark.asyncio
async def test_run_evaluation_shared_resume_and_stop_rule(tmp_path: Path):
    raw_dir, sum_dir = _write_synthetic_ww_dataset(tmp_path)
    out_dir = tmp_path / "out"

    planner_calls = 0

    def planner_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal planner_calls
        planner_calls += 1
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool.name,
                    args={
                        "specialists": [
                            {
                                "name": "CAUSAL_CHECK",
                                "question_kind": "noul",
                                "refine_on_positive": True,
                                "question": "Is there a causal bug?",
                            },
                            {
                                "name": "STEP_CHECK",
                                "question_kind": "choice",
                                "target_id": "origin_event",
                                "question": "Which step introduced the mistake?",
                            },
                        ]
                    },
                )
            ]
        )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        case_id = payload["state"]["case_id"]
        chosen_key = "c_2" if case_id == "case-a" else "c_1"
        answers: dict[str, Any] = {}
        for qid, qspec in payload["questions"].items():
            if qspec["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.9}
            else:
                probs = {k: (0.9 if k == chosen_key else 0.05) for k in qspec["criteria"]}
                answers[qid] = {"type": "choice", "choice": chosen_key, "probabilities": probs}
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": answers,
                "usage": {"input_tokens": 100, "output_tokens": 2, "cost": 0.001},
            },
        )

    cfg = DecisionTransportConfig(endpoint="https://mock.local/decisions", model="mock-decision")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        metrics = await run_evaluation(
            summaries_dir=sum_dir,
            raw_dir=raw_dir,
            cohort="strict50",
            planning_mode="shared",
            aggregator="decisions",
            specialist_count=2,
            output_dir=out_dir,
            transport=DecisionTransport(cfg, client=client),
            meta_model_override=FunctionModel(planner_fn),
        )

    assert planner_calls == 1
    assert metrics["total_cases"] == 2
    assert metrics["completed_cases"] == 2
    assert metrics["agent_accuracy"] == pytest.approx(1.0)
    assert metrics["step_accuracy"] == pytest.approx(1.0)
    assert metrics["joint_exact_accuracy"] == pytest.approx(1.0)
    assert (out_dir / "REPORT.MD").exists()

    # Resume must reuse saved contract.json and skip completed cases (0 new HTTP calls)
    http_calls_after = 0

    def fail_if_called(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls_after
        http_calls_after += 1
        raise AssertionError("Should not invoke Decisions on resume of completed run")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called)) as client:
        resumed = await run_evaluation(
            summaries_dir=sum_dir,
            raw_dir=raw_dir,
            cohort="strict50",
            planning_mode="shared",
            aggregator="decisions",
            specialist_count=2,
            output_dir=out_dir,
            resume=True,
            transport=DecisionTransport(cfg, client=client),
            meta_model_override=FunctionModel(planner_fn),
        )
    assert http_calls_after == 0
    assert planner_calls == 1
    assert resumed["completed_cases"] == 2

    # Stop-rule halts remaining cases after consecutive HTTP errors
    err_dir = tmp_path / "err_out"
    err_calls = 0

    def always_401(_req: httpx.Request) -> httpx.Response:
        nonlocal err_calls
        err_calls += 1
        return httpx.Response(401, text="bad key")

    async with httpx.AsyncClient(transport=httpx.MockTransport(always_401)) as client:
        stopped = await run_evaluation(
            summaries_dir=sum_dir,
            raw_dir=raw_dir,
            cohort="all58",
            planning_mode="direct",
            aggregator="decisions",
            concurrency=1,
            max_consecutive_errors=1,
            output_dir=err_dir,
            transport=DecisionTransport(cfg, client=client),
        )
    assert err_calls == 1
    assert stopped["failed_cases"] == 3
    assert stopped["stopped_reason"] == "consecutive_errors>=1"


def test_langfuse_env_accepts_base_url_and_disabled_flag(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://10.32.11.42:30080")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")

    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    assert langfuse_utils.check_langfuse_env() is False

    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    assert langfuse_utils.langfuse_base_url() == "http://10.32.11.42:30080"
    assert langfuse_utils.check_langfuse_env() is True


def test_decision_trace_and_score_with_fake_langfuse(monkeypatch: pytest.MonkeyPatch):
    events: list[tuple[str, Any]] = []

    class _FakeObservation:
        def __init__(self, trace_id: str) -> None:
            self.trace_id = trace_id

        def update(self, **kwargs: Any) -> None:
            events.append(("obs_update", kwargs))

    class _FakeClient:
        def start_as_current_observation(self, **kwargs: Any):
            events.append(("start_obs", kwargs))
            obs = _FakeObservation("trace-abc-123")

            @contextmanager
            def _cm():
                yield obs

            return _cm()

        def get_current_trace_id(self) -> str:
            return "trace-abc-123"

        def set_current_trace_io(self, **kwargs: Any) -> None:
            events.append(("trace_io", kwargs))

        def create_score(self, **kwargs: Any) -> None:
            events.append(("create_score", kwargs))

        def flush(self) -> None:
            events.append(("flush", None))

    fake_client = _FakeClient()
    monkeypatch.setattr(
        "autojudge.decisions.observability._get_langfuse_client", lambda: fake_client
    )

    with decision_trace(
        name="decision-eval:case-a",
        session_id="sess-1",
        tags=["autojudge", "hand_clean"],
        input_data={"case_id": "case-a"},
        metadata={"cohort": "all58"},
    ) as handle:
        assert handle.trace_id == "trace-abc-123"
        handle.set_output({"verdict": "ok"})

    score_langfuse_trace(
        handle.trace_id, {"agent_accuracy": 1.0, "step_accuracy": 0.0}, comment="check"
    )

    event_names = [e[0] for e in events]
    assert "start_obs" in event_names
    assert "obs_update" in event_names
    assert "trace_io" in event_names
    assert event_names.count("create_score") == 2
    assert event_names.count("flush") == 2


def _write_clean_and_full_dataset(
    root: Path, *, leak_gold_in_clean: bool = False
) -> tuple[Path, Path]:
    clean_dir = root / "clean"
    full_dir = root / "full"
    clean_dir.mkdir(parents=True)
    full_dir.mkdir(parents=True)

    rows = [
        {
            "question_ID": "case-1",
            "trace_id": "case-1_hc",
            "question": "Find mistake 1",
            "history": [
                {"role": "Orchestrator", "content": "step 0"},
                {"role": "Coder", "content": "bad step 1"},
            ],
            "mistake_step": 1,
            "mistake_agent": "Coder",
        },
        {
            "question_ID": "case-2",
            "trace_id": "case-2_hc",
            "question": "Find mistake 2",
            "history": [
                {"role": "Orchestrator", "content": "bad step 0"},
                {"role": "WebSurfer", "content": "step 1"},
            ],
            "mistake_step": 0,
            "mistake_agent": "Orchestrator",
        },
        {
            "question_ID": "case-3-relaxed",
            "trace_id": "case-3-relaxed_hc",
            "question": "Find mistake 3",
            "history": [
                {"role": "WebSurfer", "content": "bad case step 0"},
            ],
            "mistake_step": 0,
            "mistake_agent": "Websurfer",
        },
    ]
    for idx, row in enumerate(rows):
        fname = f"{row['question_ID']}_hc.json"
        (full_dir / fname).write_text(json.dumps(row), encoding="utf-8")
        clean_row: dict[str, Any] = {
            "trace_id": row["trace_id"],
            "question": row["question"],
            "history": row["history"],
        }
        if leak_gold_in_clean and idx == 0:
            clean_row["mistake_agent"] = "Coder"
        (clean_dir / fname).write_text(json.dumps(clean_row), encoding="utf-8")
    return clean_dir, full_dir


@pytest.mark.asyncio
async def test_load_clean_and_pilot_to_full_resume(tmp_path: Path):
    leak_clean, leak_full = _write_clean_and_full_dataset(
        tmp_path / "leaked", leak_gold_in_clean=True
    )
    with pytest.raises(ValueError, match="reference field"):
        load_ww_hand_clean(leak_clean, leak_full, cohort="all58")

    clean_dir, full_dir = _write_clean_and_full_dataset(tmp_path / "valid")
    loaded_all = load_ww_hand_clean(clean_dir, full_dir, cohort="all58")
    assert [c.case_id for c in loaded_all.cases] == ["case-1", "case-2", "case-3-relaxed"]
    assert [c.is_strict_aligned for c in loaded_all.cases] == [True, True, False]
    assert loaded_all.cases[0].summarized_case.events[0].content == "step 0"

    loaded_strict = load_ww_hand_clean(clean_dir, full_dir, cohort="strict50")
    assert [c.case_id for c in loaded_strict.cases] == ["case-1", "case-2"]

    out_dir = tmp_path / "out_clean"
    seen_ids: list[str] = []

    def planner_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool.name,
                    args={
                        "specialists": [
                            {
                                "name": "CAUSAL_CHECK",
                                "question_kind": "noul",
                                "refine_on_positive": False,
                                "question": "Is there a causal bug?",
                            },
                            {
                                "name": "STEP_CHECK",
                                "question_kind": "choice",
                                "target_id": "origin_event",
                                "question": "Which step introduced the mistake?",
                            },
                        ]
                    },
                )
            ]
        )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        cid = payload["state"]["case_id"]
        if cid not in seen_ids:
            seen_ids.append(cid)
        chosen_key = "c_2" if cid == "case-1" else "c_1"
        answers: dict[str, Any] = {}
        for qid, qspec in payload["questions"].items():
            if qspec["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.9}
            else:
                probs = {k: (0.9 if k == chosen_key else 0.05) for k in qspec["criteria"]}
                answers[qid] = {"type": "choice", "choice": chosen_key, "probabilities": probs}
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": answers,
                "usage": {"input_tokens": 50, "output_tokens": 2, "cost": 0.001},
            },
        )

    cfg = DecisionTransportConfig(endpoint="https://mock.local/decisions", model="mock-decision")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        pilot = await run_evaluation(
            clean_dir=clean_dir,
            raw_dir=full_dir,
            cohort="all58",
            planning_mode="shared",
            aggregator="decisions",
            specialist_count=2,
            limit=1,
            output_dir=out_dir,
            langfuse_session_id="test-session-clean",
            transport=DecisionTransport(cfg, client=client),
            meta_model_override=FunctionModel(planner_fn),
        )
    assert pilot["total_cases"] == 1
    assert pilot["completed_cases"] == 1
    assert seen_ids == ["case-1"]

    seen_ids.clear()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        full_metrics = await run_evaluation(
            clean_dir=clean_dir,
            raw_dir=full_dir,
            cohort="all58",
            planning_mode="shared",
            aggregator="decisions",
            specialist_count=2,
            output_dir=out_dir,
            resume=True,
            transport=DecisionTransport(cfg, client=client),
            meta_model_override=FunctionModel(planner_fn),
        )
    assert seen_ids == ["case-2", "case-3-relaxed"]
    assert full_metrics["total_cases"] == 3
    assert full_metrics["completed_cases"] == 3
    assert full_metrics["langfuse_session_id"] == "test-session-clean"
    assert full_metrics["strict50_subset"]["total_cases"] == 2
    assert full_metrics["strict50_subset"]["joint_hits"] == 2
    case1_saved = json.loads((out_dir / "cases" / "case-1.json").read_text(encoding="utf-8"))
    assert "langfuse_trace_id" in case1_saved

    # Verify algo clean split path produces benchmark='who_and_when_algo_clean' & strict_subset
    algo_root = tmp_path / "algorithm_generated"
    algo_clean, algo_full = _write_clean_and_full_dataset(algo_root)
    algo_out = tmp_path / "out_algo"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        algo_metrics = await run_evaluation(
            clean_dir=algo_clean,
            raw_dir=algo_full,
            cohort="all",
            planning_mode="shared",
            aggregator="decisions",
            specialist_count=2,
            output_dir=algo_out,
            transport=DecisionTransport(cfg, client=client),
            meta_model_override=FunctionModel(planner_fn),
        )
    assert algo_metrics["benchmark"] == "who_and_when_algo_clean"
    assert algo_metrics["strict_subset"]["total_cases"] == 2
    assert "## Strict Aligned Subset (2 cases)" in (algo_out / "REPORT.MD").read_text(
        encoding="utf-8"
    )


@pytest.mark.asyncio
async def test_run_evaluation_hybrid_persists_instruction_patch(tmp_path: Path):
    clean_dir, full_dir = _write_clean_and_full_dataset(tmp_path / "hybrid_ds")
    out_dir = tmp_path / "hybrid_out"

    def planner_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool.name,
                    args={
                        "specialists": [
                            {
                                "name": "CAUSAL_CHECK",
                                "question_kind": "noul",
                                "refine_on_positive": False,
                                "question": "Is there a causal bug?",
                            },
                            {
                                "name": "STEP_CHECK",
                                "question_kind": "choice",
                                "target_id": "origin_event",
                                "question": "Which step caused the mistake?",
                            },
                        ]
                    },
                )
            ]
        )

    def adapter_fn(msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        payload = json.loads(str(msgs[-1].parts[-1].content))
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool.name,
                    args={
                        "contract_hash": payload["contract_hash"],
                        "additions": {"CAUSAL_CHECK": "Verify Coder step carefully."},
                    },
                )
            ]
        )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        answers: dict[str, Any] = {}
        for qid, qspec in payload["questions"].items():
            if qspec["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.8}
            else:
                probs = {k: (0.9 if k == "c_2" else 0.05) for k in qspec["criteria"]}
                answers[qid] = {"type": "choice", "choice": "c_2", "probabilities": probs}
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": answers,
                "usage": {"input_tokens": 50, "output_tokens": 2, "cost": 0.001},
            },
        )

    cfg = DecisionTransportConfig(endpoint="https://mock.local/decisions", model="mock-decision")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        metrics = await run_evaluation(
            clean_dir=clean_dir,
            raw_dir=full_dir,
            cohort="all58",
            planning_mode="hybrid",
            aggregator="decisions",
            specialist_count=2,
            limit=1,
            output_dir=out_dir,
            transport=DecisionTransport(cfg, client=client),
            meta_model_override=FunctionModel(planner_fn),
            adapter_model_override=FunctionModel(adapter_fn),
        )

    assert metrics["completed_cases"] == 1
    saved = json.loads((out_dir / "cases" / "case-1.json").read_text(encoding="utf-8"))
    assert saved["instruction_patch"]["additions"] == {
        "CAUSAL_CHECK": "Verify Coder step carefully."
    }


@pytest.mark.asyncio
async def test_run_evaluation_uncertain_retrieval_persists_telemetry(tmp_path: Path):
    raw_dir, sum_dir = _write_synthetic_ww_dataset(tmp_path)
    out_dir = tmp_path / "out_uncertain"

    def planner_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool.name,
                    args={
                        "specialists": [
                            {
                                "name": "CAUSAL_CHECK",
                                "question_kind": "noul",
                                "refine_on_positive": False,
                                "question": "Is there a causal bug?",
                            },
                            {
                                "name": "STEP_CHECK",
                                "question_kind": "choice",
                                "target_id": "origin_event",
                                "question": "Which step introduced the mistake?",
                            },
                        ]
                    },
                )
            ]
        )

    def dec_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        case_id = payload["state"]["case_id"]
        answers: dict[str, Any] = {}
        for qid, qspec in payload["questions"].items():
            if qspec["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.8}
                continue
            if case_id == "case-a":
                base_probs = {"c_2": 0.55, "c_1": 0.40, "none": 0.05}
            else:
                base_probs = {"c_1": 0.90, "c_2": 0.05, "none": 0.05}
            probs = {k: base_probs[k] for k in qspec["criteria"] if k in base_probs}
            best = max(probs, key=lambda k: probs[k])
            answers[qid] = {"type": "choice", "choice": best, "probabilities": probs}
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": answers,
                "usage": {"input_tokens": 100, "output_tokens": 2, "cost": 0.001},
            },
        )

    chat_prompts: dict[str, str] = {}

    def chat_fn(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        prompt_text = str(msgs[-1].parts[-1].content)
        if "SUM_case-a_0" in prompt_text:
            chat_prompts["case-a"] = prompt_text
            verdict = {"mistake_step": 2, "mistake_agent": "Coder", "rationale": "Coder bug"}
        else:
            chat_prompts["case-b"] = prompt_text
            verdict = {"mistake_step": 1, "mistake_agent": "Planner", "rationale": "Planner bug"}
        return ModelResponse(parts=[TextPart(content=json.dumps(verdict))])

    cfg = DecisionTransportConfig(endpoint="https://mock.local/decisions", model="mock-decision")
    async with httpx.AsyncClient(transport=httpx.MockTransport(dec_handler)) as client:
        metrics = await run_evaluation(
            summaries_dir=sum_dir,
            raw_dir=raw_dir,
            cohort="strict50",
            planning_mode="shared",
            aggregator="chat",
            specialist_count=2,
            retrieval_top_k=1,
            retrieval_policy="uncertain",
            retrieval_max_prob=0.65,
            retrieval_min_margin=0.20,
            output_dir=out_dir,
            transport=DecisionTransport(cfg, client=client),
            meta_model_override=FunctionModel(planner_fn),
            chat_model_override=FunctionModel(chat_fn),
        )

    assert metrics["completed_cases"] == 2
    assert metrics["joint_exact_accuracy"] == pytest.approx(1.0)
    assert metrics["retrieval_triggered_cases"] == 1
    assert metrics["avg_steps_read"] == pytest.approx(1.0)

    assert "RAW_A_1" in chat_prompts["case-a"]
    assert "RAW_B_0" not in chat_prompts["case-b"]
    assert "RAW_B_1" not in chat_prompts["case-b"]

    case_a_saved = json.loads((out_dir / "cases" / "case-a.json").read_text(encoding="utf-8"))
    assert case_a_saved["retrieval"]["triggered"] is True
    assert case_a_saved["retrieval"]["steps_read"] == ["message_2"]

    case_b_saved = json.loads((out_dir / "cases" / "case-b.json").read_text(encoding="utf-8"))
    assert case_b_saved["retrieval"]["triggered"] is False
    assert case_b_saved["retrieval"]["steps_read"] == []

    report_text = (out_dir / "REPORT.MD").read_text(encoding="utf-8")
    assert "- Retrieval triggered: 1/2 (avg steps read: 1.00)" in report_text
