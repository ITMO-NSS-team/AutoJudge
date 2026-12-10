"""Tests for DecisionTransportConfig profiles, retries, splitting, batching, and windowing."""

from __future__ import annotations

import json
from contextlib import contextmanager
from unittest.mock import MagicMock

import httpx
import pytest

from autojudge.decisions.contracts import TargetSpec
from autojudge.decisions.normalization import normalize_trace
from autojudge.decisions.schema_adapter import candidates_for
from autojudge.decisions.transport import DecisionTransport
from autojudge.model_connection import DecisionTransportConfig


def test_config_profiles_and_credential_isolation():
    # 1. Generic self-hosted URL never falls back to OPENROUTER_API_KEY
    cfg = DecisionTransportConfig.from_env(
        {
            "DECISIONS_URL": "http://127.0.0.1:8008/v1/systemone",
            "OPENROUTER_API_KEY": "or-secret-should-not-leak",
            "DECISIONS_MODEL": "my-org/kev-local",
            "DECISIONS_SUPPORTS_CHOICE": "false",
            "DECISIONS_SPLIT_ON_HTTP_500": "true",
            "DECISIONS_MAX_CONCURRENT_REQUESTS": "1",
        }
    )
    assert cfg.endpoint == "http://127.0.0.1:8008/v1/systemone"
    assert cfg.api_key is None
    assert cfg.model == "my-org/kev-local"
    assert cfg.supports_choice is False
    assert cfg.split_on_http_500 is True
    assert cfg.max_concurrent_requests == 1

    # 2. OmniRoute profile enforces matching origin
    with pytest.raises(ValueError, match="same origin"):
        DecisionTransportConfig.from_env(
            {
                "OMNIROUTE_BASE_URL": "https://omni.internal:8443",
                "OMNIROUTE_DECISIONS_URL": "https://other.host:8443/decisions",
                "OMNIROUTE_API_KEY": "omni-key",
            }
        )
    omni = DecisionTransportConfig.from_env(
        {
            "OMNIROUTE_BASE_URL": "https://omni.internal:8443",
            "OMNIROUTE_DECISIONS_URL": "https://omni.internal:8443/api/decisions",
            "OMNIROUTE_API_KEY": "omni-key",
            "DECISIONS_MODEL": "typesafe/jev-1.14",
        }
    )
    assert omni.endpoint == "https://omni.internal:8443/api/decisions"
    assert omni.api_key == "omni-key"

    # 3. Missing endpoint or model fails explicitly instead of falling back to hardcoded defaults
    with pytest.raises(RuntimeError, match="DECISIONS_URL"):
        DecisionTransportConfig.from_env({"OPENROUTER_API_KEY": "or-key"})

    with pytest.raises(RuntimeError, match="DECISIONS_MODEL"):
        DecisionTransportConfig.from_env(
            {"DECISIONS_URL": "http://127.0.0.1:8008/v1/decisions"}
        )

    or_cfg = DecisionTransportConfig.from_env(
        {
            "OPENROUTER_DECISIONS_URL": "https://openrouter.ai/api/alpha/decisions",
            "OPENROUTER_API_KEY": "or-key",
            "DECISIONS_MODEL": "typesafe/jev-1.14",
        }
    )
    assert or_cfg.endpoint == "https://openrouter.ai/api/alpha/decisions"
    assert or_cfg.api_key == "or-key"


@pytest.mark.asyncio
async def test_capabilities_preflight_and_secret_redaction():
    cfg = DecisionTransportConfig(
        endpoint="http://127.0.0.1:8008/v1/decisions", model="mock-decision",
        api_key="super-secret-token-xyz",
        supports_choice=False,
    )
    transport = DecisionTransport(cfg)
    with pytest.raises(ValueError, match="DECISIONS_SUPPORTS_CHOICE=false"):
        transport.validate_questions(
            {"q1": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}}
        )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Unauthorized for bearer super-secret-token-xyz")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        t = DecisionTransport(
            DecisionTransportConfig(
                endpoint="https://mock.local/decisions", model="mock-decision",
                api_key="super-secret-token-xyz",
            ),
            client=client,
        )
        res = await t.decide(
            state={"task": "t"},
            questions={"q1": {"type": "noul", "instructions": "Check"}},
            stage="unit",
        )
    assert res.status == "error"
    assert res.error is not None
    assert "super-secret-token-xyz" not in res.error
    assert "[REDACTED]" in res.error or "401" in res.error


@pytest.mark.asyncio
async def test_retry_after_and_malformed_receipt_cost_recovery():
    calls = 0

    def retry_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14-20261014",
                "answers": {"q1": {"type": "noul", "noul": 0.77}},
                "usage": {"input_tokens": 10, "output_tokens": 1, "cost": 0.0012},
            },
        )

    cfg = DecisionTransportConfig(
        endpoint="https://mock.local/decisions", model="typesafe/jev-1.14",
        api_key="k",
        retry_delay_seconds=0.0,
        max_attempts=2,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(retry_handler)) as client:
        res = await DecisionTransport(cfg, client=client).decide(
            state={"task": "x"},
            questions={"q1": {"type": "noul", "instructions": "Check"}},
            stage="retry_test",
        )
    assert res.status == "ok"
    assert calls == 2
    assert res.recorded_cost_usd == pytest.approx(0.0012)
    # Attempt 1 returned 429 without a billing receipt, so completeness is honestly False.
    assert res.cost_complete is False
    assert res.cost_usd is None

    # Clean single-attempt call with receipt reports cost_complete=True
    async with httpx.AsyncClient(transport=httpx.MockTransport(retry_handler)) as client:
        clean_res = await DecisionTransport(cfg, client=client).decide(
            state={"task": "x"},
            questions={"q1": {"type": "noul", "instructions": "Check"}},
            stage="clean_test",
        )
    assert clean_res.status == "ok"
    assert clean_res.cost_complete is True
    assert clean_res.cost_usd == pytest.approx(0.0012)

    # Malformed body with valid usage.cost keeps recorded_cost_usd and sets cost_complete=False
    def bad_body(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {"wrong_id": {"type": "noul", "noul": 0.5}},
                "usage": {"input_tokens": 10, "output_tokens": 1, "cost": 0.0025},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_body)) as client:
        bad_res = await DecisionTransport(
            DecisionTransportConfig(
                endpoint="https://mock.local/decisions",
                model="mock-decision",
                max_attempts=1,
            ),
            client=client,
        ).decide(
            state={"task": "x"},
            questions={"q1": {"type": "noul", "instructions": "Check"}},
            stage="bad_body",
        )
    assert bad_res.status == "error"
    assert bad_res.recorded_cost_usd == pytest.approx(0.0025)
    assert bad_res.cost_complete is False
    assert bad_res.cost_usd is None


@pytest.mark.asyncio
async def test_batched_chunking_by_count_and_bytes():
    seen_chunks: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        qids = list(payload["questions"])
        seen_chunks.append(qids)
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": {qid: {"type": "noul", "noul": 0.4} for qid in qids},
                "usage": {"input_tokens": 50, "output_tokens": len(qids), "cost": 0.001},
            },
        )

    cfg = DecisionTransportConfig(
        endpoint="https://mock.local/decisions", model="mock-decision",
        batch_size=3,
        max_request_bytes=100_000,
    )
    questions = {f"q_{i}": {"type": "noul", "instructions": f"Check {i}"} for i in range(7)}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        answers, batches = await DecisionTransport(cfg, client=client).decide_batched(
            state={"task": "chunk"},
            questions=questions,
            stage="chunk_test",
        )
    assert len(batches) == 3
    assert [len(c) for c in seen_chunks] == [3, 3, 1]
    assert set(answers) == set(questions)


@pytest.mark.asyncio
async def test_recursive_split_on_overflow():
    seen_texts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        ev = payload["state"]["untrusted_evidence"]
        seen_texts.append(ev)
        if len(ev) > 1500:
            return httpx.Response(400, text="max_tokens_exceeded for input")
        prob = 0.88 if "NEEDLE_ERROR" in ev else 0.12
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": {"q1": {"type": "noul", "noul": prob}},
                "usage": {"input_tokens": 20, "output_tokens": 1, "cost": 0.0005},
            },
        )

    long_text = ("A" * 1100) + " NEEDLE_ERROR " + ("B" * 1100)
    cfg = DecisionTransportConfig(endpoint="https://mock.local/decisions", model="mock-decision")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await DecisionTransport(cfg, client=client).decide(
            state={"untrusted_evidence": long_text},
            questions={"q1": {"type": "noul", "instructions": "Find needle"}},
            stage="split_test",
        )
    assert res.status == "ok"
    assert res.answers["q1"]["noul"] == pytest.approx(0.88)
    assert len(res.evidence_fragments) >= 2
    assert res.recorded_cost_usd == pytest.approx(0.001)


@pytest.mark.asyncio
async def test_windowed_choice_screening_over_max_options():
    steps = [{"id": i, "agent": "AgentA", "content": f"Step {i}"} for i in range(1, 26)]
    case = normalize_trace("win_case", "Find error in 25 steps", steps)
    target = TargetSpec(id="origin", question="Which event?", source="events", cardinality="one")
    cands = candidates_for(case, target)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        payload = json.loads(request.content)
        criteria = payload["questions"]["q"]["criteria"]
        target_key = next((c.key for c in cands if c.id == "message_23"), None)
        assert target_key is not None
        if target_key in criteria:
            choice = target_key
            probs = {k: (0.9 if k == target_key else 0.01) for k in criteria}
        else:
            choice = "none"
            probs = {k: (0.9 if k == "none" else 0.01) for k in criteria}
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": {"q": {"type": "choice", "choice": choice, "probabilities": probs}},
                "usage": {"input_tokens": 100, "output_tokens": 2, "cost": 0.0002},
            },
        )

    cfg = DecisionTransportConfig(
        endpoint="https://mock.local/decisions", model="mock-decision",
        max_options=10,
        shortlist_per_window=2,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res, batch_calls = await DecisionTransport(cfg, client=client).select_one_windowed(
            case=case,
            taxonomy="",
            target=target,
            candidates=cands,
            instructions="Which event failed?",
            prior_judgments=[],
            allow_none=False,
            stage="win_test",
        )
    assert res["status"] == "ok"
    assert res["selected"][0]["id"] == "message_23"
    assert calls == 4  # 3 windows of 9 + 1 final shortlist call
    assert len(batch_calls) == 4


@pytest.mark.asyncio
async def test_langfuse_observation_records_receipt_without_headers(monkeypatch):
    from autojudge.decisions import observability as obs_mod

    recorded_obs: list[tuple[dict, dict]] = []

    class FakeClient:
        @contextmanager
        def start_as_current_observation(self, **kwargs):
            span = MagicMock()
            updates: dict = {}
            span.update.side_effect = lambda **ukw: updates.update(ukw)
            yield span
            recorded_obs.append((kwargs, updates))

    monkeypatch.setattr(obs_mod, "_get_langfuse_client", lambda: FakeClient())

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {"q1": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 33, "output_tokens": 1, "cost": 0.00042},
            },
        )

    cfg = DecisionTransportConfig(
        endpoint="https://mock.local/decisions",
        model="typesafe/jev-1.14",
        api_key="secret-xyz",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await DecisionTransport(cfg, client=client).decide(
            state={"task": "lf"},
            questions={"q1": {"type": "noul", "instructions": "Check"}},
            stage="lf_stage",
        )

    assert len(recorded_obs) == 1
    init_kwargs, update_kwargs = recorded_obs[0]
    assert init_kwargs["as_type"] == "generation"
    assert "secret-xyz" not in json.dumps(init_kwargs)
    assert update_kwargs["usage_details"] == {"input": 33, "output": 1}
    assert update_kwargs["cost_details"] == {"total": pytest.approx(0.00042)}


@pytest.mark.asyncio
async def test_recursive_event_split_on_cloudflare_422_overflow():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        events = payload["state"]["events"]
        calls.append(len(events))
        if len(events) > 2:
            body = {
                "error": {
                    "message": (
                        'HTTP 422: {"errors":[{"message":"AiError: AiError: '
                        'Request requires 72263 tokens; the maximum is 65529 (id)",'
                        '"code":3030}],"success":false,"result":{},"messages":[]}'
                    ),
                    "code": 422,
                }
            }
            return httpx.Response(422, json=body)
        has_bug = any("BUG_HERE" in ev["content"] for ev in events)
        return httpx.Response(
            200,
            json={
                "model": f"{payload['model']}-20261009",
                "answers": {
                    "origin": {
                        "type": "choice",
                        "choice": "c_3" if has_bug else "none",
                        "probabilities": {
                            "c_1": 0.05,
                            "c_2": 0.05,
                            "c_3": 0.91 if has_bug else 0.05,
                            "c_4": 0.05,
                            "none": 0.05 if has_bug else 0.85,
                        },
                    },
                    "check": {"type": "noul", "noul": 0.92 if has_bug else 0.11},
                },
                "usage": {"input_tokens": 500, "output_tokens": 2, "cost": 0.0015},
            },
        )

    events = [
        {"index": 1, "id": "message_1", "actor": "User", "content": "Start"},
        {"index": 2, "id": "message_2", "actor": "Planner", "content": "Step 2"},
        {"index": 3, "id": "message_3", "actor": "Coder", "content": "BUG_HERE wrong calc"},
        {"index": 4, "id": "message_4", "actor": "Coder", "content": "Done"},
    ]
    questions = {
        "origin": {
            "type": "choice",
            "instructions": "Which event introduced the bug?",
            "criteria": {
                "c_1": "Event 1",
                "c_2": "Event 2",
                "c_3": "Event 3",
                "c_4": "Event 4",
                "none": "None",
            },
        },
        "check": {"type": "noul", "instructions": "Bug present?"},
    }
    cfg = DecisionTransportConfig(
        endpoint="https://mock.local/decisions",
        model="cloudflare/clef-omni",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await DecisionTransport(cfg, client=client).decide(
            state={"events": events},
            questions=questions,
            stage="cf_422_split",
        )

    assert res.status == "ok"
    assert res.cost_complete is True
    assert calls == [4, 2, 2]
    assert len(res.evidence_fragments) >= 2
    assert res.answers["origin"]["choice"] == "c_3"
    assert res.answers["check"]["noul"] == pytest.approx(0.92)
    assert res.recorded_cost_usd == pytest.approx(0.003)
