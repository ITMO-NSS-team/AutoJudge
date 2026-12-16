"""Tests for classic full-trace chat-judge runner on Who&When Hand-Crafted."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from examples.decisions.run_ww_hand_summaries import load_ww_hand_clean
from examples.who_and_when.run_ww_chat_judges import (
    OpenRouterChatClient,
    _strip_json_fences,
    generate_shared_pool,
    run_chat_evaluation,
)
from tests.decisions.test_ww_hand_runner import _write_clean_and_full_dataset


@pytest.mark.asyncio
async def test_shared_pool_schema_only_and_count_repair(tmp_path: Path):
    clean_dir, full_dir = _write_clean_and_full_dataset(tmp_path)
    loaded = load_ww_hand_clean(clean_dir, full_dir, cohort="all58")
    seen_requests: list[dict[str, Any]] = []
    attempt = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        body = json.loads(request.content)
        seen_requests.append(body)
        if attempt == 1:
            judges = [
                {"name": "SPEC_1", "instructions": "Check step 1.", "mcp_tools": []},
                {"name": "FINAL_AGGREGATOR", "instructions": "Aggregate.", "mcp_tools": []},
            ]
        else:
            judges = [
                {"name": "SPEC_1", "instructions": "Check step 1.", "mcp_tools": []},
                {"name": "SPEC_2", "instructions": "Check step 2.", "mcp_tools": []},
                {"name": "FINAL_AGGREGATOR", "instructions": "Aggregate.", "mcp_tools": []},
            ]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"judges": judges})}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.001},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenRouterChatClient(
            api_key="test-key",
            model="qwen/qwen3.5-9b",
            reasoning_effort="low",
            client=http_client,
        )
        pool, pool_calls = await generate_shared_pool(
            client, judge_count=2, sample_case=loaded.cases[0]
        )

    assert len(pool) == 3
    assert len(pool_calls) == 2
    assert attempt == 2
    user_msg = seen_requests[0]["messages"][1]["content"]
    assert "Find mistake 1" not in user_msg
    assert "bad step 1" not in user_msg
    rf = seen_requests[0]["response_format"]["json_schema"]["schema"]
    assert rf["properties"]["judges"]["minItems"] == 3
    assert rf["properties"]["judges"]["maxItems"] == 3
    assert seen_requests[0]["reasoning"] == {"enabled": True, "effort": "low"}


@pytest.mark.asyncio
async def test_run_chat_evaluation_2_and_8_judges_resume_and_cost(tmp_path: Path):
    clean_dir, full_dir = _write_clean_and_full_dataset(tmp_path / "ds")
    out2 = tmp_path / "out_2"
    stage_counts: dict[str, int] = {}
    agg_calls = 0

    def make_judges(n: int) -> list[dict[str, Any]]:
        items = [
            {"name": f"CHECK_{i}", "instructions": f"Inspect dimension {i}.", "mcp_tools": []}
            for i in range(n)
        ]
        items.append(
            {"name": "FINAL_AGGREGATOR", "instructions": "Pick root cause.", "mcp_tools": []}
        )
        return items

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal agg_calls
        body = json.loads(request.content)
        sys_text = body["messages"][0]["content"]
        user_text = body["messages"][1]["content"]
        if "judge_pool" in json.dumps(body.get("response_format", {})):
            stage = "pool"
            n_req = body["response_format"]["json_schema"]["schema"]["properties"]["judges"][
                "minItems"
            ]
            content = json.dumps({"judges": make_judges(n_req - 1)})
        elif "parent_nodes" in user_text:
            stage = "agg"
            assert "response_format" not in body
            assert body["temperature"] == pytest.approx(0.1)
            agg_calls += 1
            if "Find mistake 1" in user_text:
                if "previous_invalid_response" not in user_text:
                    content = json.dumps({"agent": "Coder", "step": 99, "reason": "bad step"})
                else:
                    content = json.dumps({"agent": "Coder", "step": 2, "reason": "step 2 error"})
            elif "Find mistake 2" in user_text:
                content = json.dumps({"agent": "Orchestrator", "step": 1, "reason": "step 1 error"})
            else:
                # Tests normalized agent_matches ("WebSurfer" vs truth "Websurfer")
                content = json.dumps({"agent": "WebSurfer", "step": 1, "reason": "ws error"})
        else:
            stage = "judge"
            assert "Inspect dimension" in sys_text
            content = json.dumps({"score": "poor", "justification": "found issue"})
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 50},
                    "completion_tokens_details": {"reasoning_tokens": 10},
                    "cost": 0.002,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        dry = await run_chat_evaluation(
            clean_dir=clean_dir,
            raw_dir=full_dir,
            cohort="all58",
            model="liquid/lfm-3-1.7b",
            judges=2,
            output_dir=out2,
            dry_run=True,
            http_client=client,
        )
        assert dry["dry_run"] is True
        assert dry["selected_cases"] == 3
        assert dry["strict_aligned_cases"] == 2
        assert dry["estimated_chat_calls"] == 10

        pilot = await run_chat_evaluation(
            clean_dir=clean_dir,
            raw_dir=full_dir,
            cohort="all58",
            model="liquid/lfm-3-1.7b",
            judges=2,
            limit=1,
            output_dir=out2,
            langfuse_session_id="sess-j2",
            http_client=client,
        )
        assert pilot["completed_cases"] == 1
        assert pilot["repairs"] == 1
        assert stage_counts == {"pool": 1, "judge": 2, "agg": 2}

        full = await run_chat_evaluation(
            clean_dir=clean_dir,
            raw_dir=full_dir,
            cohort="all58",
            model="liquid/lfm-3-1.7b",
            judges=2,
            resume=True,
            output_dir=out2,
            http_client=client,
        )

    assert stage_counts["pool"] == 1
    assert full["completed_cases"] == 3
    assert full["agent_hits"] == 2
    assert full["agent_ci_hits"] == 3
    assert full["agent_norm_hits"] == 3
    assert full["step_hits"] == 3
    assert full["joint_norm_hits"] == 3
    assert full["total_calls"] == 10
    assert full["pool_calls"] == 1
    assert full["total_recorded_cost_usd"] == pytest.approx(0.022)
    assert full["total_cost_complete"] is True
    assert full["strict50_subset"]["completed_cases"] == 2
    assert "Strict50 Aligned Subset" in (out2 / "REPORT.MD").read_text(encoding="utf-8")

    stage_counts.clear()
    out8 = tmp_path / "out_8"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res8 = await run_chat_evaluation(
            clean_dir=clean_dir,
            raw_dir=full_dir,
            cohort="all58",
            model="qwen/qwen3.5-9b",
            judges=8,
            limit=1,
            output_dir=out8,
            http_client=client,
        )
    assert res8["completed_cases"] == 1
    assert res8["judges"] == 8
    assert stage_counts["pool"] == 1
    assert stage_counts["judge"] == 8


def test_strip_json_fences_handles_nested_fences_in_json_strings():
    payload = {"judges": [{"name": "FINAL_AGGREGATOR", "instructions": "Use ```json\n{}\n```"}]}
    raw = json.dumps(payload)
    assert _strip_json_fences(raw) == payload
    fenced = f"```json\n{raw}\n```"
    assert _strip_json_fences(fenced) == payload


def test_strip_json_fences_handles_leading_and_trailing_prose():
    payload = {"agent": "Coder", "step": 2, "reason": "bad edit"}
    raw = json.dumps(payload)
    wrapped = f"Here is the final verdict:\n```json\n{raw}\n```\nDone analyzing."
    assert _strip_json_fences(wrapped) == payload


@pytest.mark.asyncio
async def test_empty_completion_retries_once_and_preserves_error_cost(tmp_path: Path):
    clean_dir, full_dir = _write_clean_and_full_dataset(tmp_path / "ds")

    def make_pool() -> list[dict[str, Any]]:
        return [
            {"name": "J1", "instructions": "Inspect trace.", "mcp_tools": []},
            {"name": "FINAL_AGGREGATOR", "instructions": "Pick root cause.", "mcp_tools": []},
        ]

    # Case 1: retry succeeds on empty completion and sums both calls' cost/usage.
    agg_attempts = 0

    def retry_ok_handler(request: httpx.Request) -> httpx.Response:
        nonlocal agg_attempts
        body = json.loads(request.content)
        user_text = body["messages"][1]["content"]
        if "judge_pool" in json.dumps(body.get("response_format", {})):
            content = json.dumps({"judges": make_pool()})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "cost": 0.001},
                },
            )
        if "parent_nodes" in user_text:
            agg_attempts += 1
            if agg_attempts == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                        "usage": {
                            "prompt_tokens": 300,
                            "completion_tokens": 4096,
                            "completion_tokens_details": {"reasoning_tokens": 4096},
                            "cost": 0.004,
                        },
                    },
                )
            content = json.dumps({"agent": "Coder", "step": "2", "reason": "fixed after retry"})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 60, "cost": 0.002},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"score":"poor"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 30, "cost": 0.002},
            },
        )

    out_ok = tmp_path / "out_ok"
    async with httpx.AsyncClient(transport=httpx.MockTransport(retry_ok_handler)) as client:
        res_ok = await run_chat_evaluation(
            clean_dir=clean_dir,
            raw_dir=full_dir,
            cohort="all58",
            model="qwen/qwen3.5-9b",
            judges=1,
            limit=1,
            output_dir=out_ok,
            http_client=client,
        )
    assert agg_attempts == 2
    assert res_ok["completed_cases"] == 1
    assert res_ok["total_calls"] == 3  # 1 judge + 2 aggregator attempts
    assert res_ok["total_recorded_cost_usd"] == pytest.approx(0.009)

    # Case 2: still empty after 1 retry -> error includes stage/tokens and saves partial cost.
    def always_empty_agg_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        user_text = body["messages"][1]["content"]
        if "judge_pool" in json.dumps(body.get("response_format", {})):
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps({"judges": make_pool()})}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "cost": 0.001},
                },
            )
        if "parent_nodes" in user_text:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": 400,
                        "completion_tokens": 8192,
                        "completion_tokens_details": {"reasoning_tokens": 8192},
                        "cost": 0.005,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"score":"poor"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 30, "cost": 0.002},
            },
        )

    out_err = tmp_path / "out_err"
    async with httpx.AsyncClient(transport=httpx.MockTransport(always_empty_agg_handler)) as client:
        res_err = await run_chat_evaluation(
            clean_dir=clean_dir,
            raw_dir=full_dir,
            cohort="all58",
            model="qwen/qwen3.5-9b",
            judges=1,
            limit=1,
            output_dir=out_err,
            http_client=client,
        )
    assert res_err["completed_cases"] == 0
    assert res_err["failed_cases"] == 1
    # Total includes pool (0.001) + judge (0.002) + 2 aggregator attempts (2 * 0.005).
    assert res_err["total_recorded_cost_usd"] == pytest.approx(0.013)
    case_rec = json.loads(next((out_err / "cases").glob("*.json")).read_text(encoding="utf-8"))
    assert case_rec["status"] == "error"
    assert "stage=aggregator" in case_rec["error"]
    assert "completion_tokens=8192" in case_rec["error"]
    assert case_rec["cost_summary"]["recorded_cost_usd"] == pytest.approx(0.012)
    assert len(case_rec["calls"]) == 3
