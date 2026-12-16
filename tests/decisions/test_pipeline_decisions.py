"""End-to-end Pipeline tests with level batching, refine, retrieval, and accounting."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autojudge import AgentPool, Pipeline, PipelineBuilder
from autojudge.decisions.contracts import (
    DecisionPoolContract,
    SpecialistSpec,
    TargetSpec,
)
from autojudge.decisions.normalization import normalize_trace
from autojudge.decisions.runner import build_decision_pipeline, evaluate_with_decisions
from autojudge.decisions.schema_adapter import adapt_output_schema
from autojudge.decisions.transport import DecisionTransport
from autojudge.model_connection import DecisionTransportConfig
from autojudge.pipeline.node import AgentNode


def _trace_case(summary_mode: bool = False) -> tuple[Any, Any]:
    raw_steps = [
        {"id": 1, "agent": "Planner", "content": "Plan: compute revenue with refunds subtracted."},
        {
            "id": 2,
            "agent": "Coder",
            "content": "Loaded orders.csv with paid and refunded statuses.",
        },
        {
            "id": 3,
            "agent": "Coder",
            "content": "RAW_DETAIL: df = df[df.status == 'paid'] # dropped refunded rows!",
        },
        {"id": 4, "agent": "Verifier", "content": "Checked script exited 0."},
    ]
    raw_case = normalize_trace(
        "case_1", "Compute 2026 revenue subtracting refunded orders", raw_steps
    )
    if not summary_mode:
        return raw_case, None
    summarized = normalize_trace(
        "case_1",
        "Compute 2026 revenue subtracting refunded orders",
        raw_steps,
        step_summaries={
            "message_1": "Planner outlined steps.",
            "message_2": "Coder loaded data.",
            "message_3": "Coder ran filter query.",
            "message_4": "Verifier checked exit code.",
        },
    )
    return summarized, raw_case


def _verdict_schema() -> dict:
    return {
        "type": "object",
        "required": ["verdict", "mistake_step", "mistake_agent", "tags", "rationale"],
        "properties": {
            "verdict": {"type": "string", "enum": ["pass", "fail"]},
            "mistake_step": {"type": "integer"},
            "mistake_agent": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string", "enum": ["filter_bug", "crash"]}},
            "rationale": {"type": "string"},
        },
    }


@pytest.mark.asyncio
async def test_20_narrow_judges_coalesce_vs_unbatched_and_count_cost_once():
    case, _ = _trace_case()
    adapted = adapt_output_schema(_verdict_schema(), aggregator_backend="decisions")
    specialists = [
        SpecialistSpec(
            name=f"CHECK_{i:02d}",
            question_kind="noul" if i < 18 else "choice",
            target_id=None if i < 18 else "origin_event",
            refine_on_positive=(i < 2),
            question=f"Narrow diagnostic check #{i}",
        )
        for i in range(20)
    ]
    contract = DecisionPoolContract(
        planning_mode="shared",
        specialists=specialists,
        targets=adapted.targets,
        output_schema=adapted.original_schema,
        adapted_schema=adapted.adapted_schema,
        omitted_fields=adapted.omitted_fields,
    )

    recorded_batches: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        questions = payload["questions"]
        recorded_batches.append(questions)
        answers = {}
        for qid, qspec in questions.items():
            if qspec["type"] == "noul":
                # Only CHECK_00 triggers (>=0.5); CHECK_01 stays low (<0.5)
                if qid == "CHECK_00" or qid == "tags__c_1":
                    val = 0.91
                else:
                    val = 0.1
                answers[qid] = {"type": "noul", "noul": val}
            elif qid.endswith("__step"):
                answers[qid] = {
                    "type": "choice",
                    "choice": "c_3",
                    "probabilities": {"c_3": 0.85, "none": 0.1},
                }
            elif qid.endswith("__severity"):
                answers[qid] = {
                    "type": "choice",
                    "choice": "high",
                    "probabilities": {"high": 0.9, "low": 0.05},
                }
            elif qid == "verdict":
                answers[qid] = {
                    "type": "choice",
                    "choice": "c_2",
                    "probabilities": {"c_1": 0.05, "c_2": 0.95},
                }
            elif qid in {"origin_event", "CHECK_18", "CHECK_19"}:
                answers[qid] = {
                    "type": "choice",
                    "choice": "c_3",
                    "probabilities": {"c_3": 0.88, "c_2": 0.08},
                }
            else:
                first_k = next(iter(qspec["criteria"]))
                answers[qid] = {
                    "type": "choice",
                    "choice": first_k,
                    "probabilities": {first_k: 1.0},
                }
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": answers,
                "usage": {"input_tokens": 200, "output_tokens": len(questions), "cost": 0.01},
            },
        )

    # 1. Batched (batch_size=16): 20 specialists -> 2 batches + 1 refine (CHECK_00) + final calls
    cfg_batched = DecisionTransportConfig(
        endpoint="https://mock.local/decisions", model="mock-decision",
        batch_size=16,
        batch_same_state=True,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res_batched = await evaluate_with_decisions(
            contract,
            case,
            aggregator_backend="decisions",
            transport=DecisionTransport(cfg_batched, client=client),
        )

    assert len(res_batched.findings) == 20
    # Level 0 took 2 HTTP batches (16 + 4), refine took 1 batch for CHECK_00 ONLY (step + severity)
    assert len(recorded_batches[0]) + len(recorded_batches[1]) == 20
    refine_batch = recorded_batches[2]
    assert set(refine_batch) == {"CHECK_00__step", "CHECK_00__severity"}
    assert "CHECK_01__step" not in refine_batch
    assert res_batched.verdict == {
        "verdict": "fail",
        "mistake_step": 3,
        "mistake_agent": "Coder",
        "tags": ["filter_bug"],
    }
    assert res_batched.schema_adaptation["omitted_fields"] == {
        "rationale": "Free-text generation is unsupported by decision aggregator"
    }
    # Cost must equal 0.01 * number_of_batches (zero 20x double-counting!)
    num_batches = res_batched.cost_summary["decision_batches"]
    assert num_batches == len(recorded_batches)
    assert res_batched.cost_summary["recorded_cost_usd"] == pytest.approx(0.01 * num_batches)
    assert res_batched.cost_summary["cost_complete"] is True

    # 2. Unbatched (batch_same_state=False): 20 specialists make 20 individual calls
    recorded_batches.clear()
    cfg_unbatched = DecisionTransportConfig(
        endpoint="https://mock.local/decisions", model="mock-decision",
        batch_same_state=False,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res_unbatched = await evaluate_with_decisions(
            contract,
            case,
            aggregator_backend="decisions",
            transport=DecisionTransport(cfg_unbatched, client=client),
        )
    assert len(res_unbatched.findings) == 20
    assert res_unbatched.cost_summary["decision_batches"] >= 20
    assert res_unbatched.cost_summary["recorded_cost_usd"] == pytest.approx(
        0.01 * res_unbatched.cost_summary["decision_batches"]
    )


@pytest.mark.asyncio
async def test_chat_aggregator_repair_once_and_fail_twice():
    case, _ = _trace_case()
    simple_schema = {
        "type": "object",
        "required": ["verdict", "rationale"],
        "properties": {
            "verdict": {"type": "string", "enum": ["pass", "fail"]},
            "rationale": {"type": "string"},
        },
    }
    adapted = adapt_output_schema(simple_schema, aggregator_backend="chat")
    contract = DecisionPoolContract(
        planning_mode="shared",
        specialists=[SpecialistSpec(name="CHECK_01", question="Check rule?", question_kind="noul")],
        targets=adapted.targets,
        output_schema=adapted.original_schema,
        adapted_schema=adapted.adapted_schema,
    )

    def dec_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": {"CHECK_01": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 50, "output_tokens": 1, "cost": 0.002},
            },
        )

    # Repair succeeds on 2nd attempt and sums RunUsage
    calls = 0

    def repair_ok(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[TextPart(content="not valid json")])
        return ModelResponse(
            parts=[TextPart(content='```json\n{"verdict": "fail", "rationale": "Bug found"}\n```')]
        )

    cfg = DecisionTransportConfig(endpoint="https://mock.local/decisions", model="mock-decision")
    async with httpx.AsyncClient(transport=httpx.MockTransport(dec_handler)) as client:
        res = await evaluate_with_decisions(
            contract,
            case,
            aggregator_backend="chat",
            transport=DecisionTransport(cfg, client=client),
            chat_model_override=FunctionModel(repair_ok),
        )
    assert calls == 2
    assert res.verdict == {"verdict": "fail", "rationale": "Bug found"}
    assert res.trace.node_traces[-1].metadata["repairs"] == 1
    assert res.trace.node_traces[-1].usage.requests == 2

    # 2nd invalid attempt raises VerdictError
    def always_bad(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=json.dumps(simple_schema))])

    async with httpx.AsyncClient(transport=httpx.MockTransport(dec_handler)) as client:
        with pytest.raises(RuntimeError, match="still invalid after one repair attempt"):
            await evaluate_with_decisions(
                contract,
                case,
                aggregator_backend="chat",
                transport=DecisionTransport(cfg, client=client),
                chat_model_override=FunctionModel(always_bad),
            )


@pytest.mark.asyncio
async def test_two_pass_summary_retrieval_drilldown():
    summarized_case, raw_case = _trace_case(summary_mode=True)
    target = TargetSpec(id="origin_event", question="Which event failed?", source="events")
    contract = DecisionPoolContract(
        planning_mode="shared",
        specialists=[
            SpecialistSpec(
                name="STEP_LOCATOR",
                question="Which step caused failure?",
                question_kind="choice",
                target_id="origin_event",
            )
        ],
        targets=[target],
    )

    seen_events_per_call: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        events = payload["state"]["events"]
        seen_events_per_call.append([str(ev["content"]) for ev in events])
        answers = {}
        for qid, qspec in payload["questions"].items():
            base_probs = {"c_3": 0.7, "c_2": 0.25, "c_1": 0.03, "c_4": 0.01, "none": 0.01}
            probs = {k: base_probs[k] for k in qspec["criteria"] if k in base_probs}
            answers[qid] = {"type": "choice", "choice": "c_3", "probabilities": probs}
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
        pipeline = build_decision_pipeline(
            contract,
            summarized_case,
            aggregator_backend="decisions",
            transport=DecisionTransport(cfg, client=client),
            raw_case=raw_case,
            retrieval_top_k=2,
        )
        await pipeline.ainvoke(summarized_case.task)

    # Call 0: summarized; Call 1: retrieval drill-down (message_2, message_3); Call 2: aggregator
    assert len(seen_events_per_call) == 3
    assert "RAW_DETAIL" not in seen_events_per_call[0][2]
    assert "RAW_DETAIL" in seen_events_per_call[1][2]
    assert "RAW_DETAIL" in seen_events_per_call[2][2]
    assert pipeline.trace.node_traces[0].metadata["steps_read"] == ["message_2", "message_3"]


@pytest.mark.asyncio
async def test_direct_mode_and_chat_pipeline_backward_compatibility():
    # Direct mode (0 specialists)
    case, _ = _trace_case()
    simple_schema = {
        "type": "object",
        "required": ["verdict"],
        "properties": {"verdict": {"type": "string", "enum": ["pass", "fail"]}},
    }
    adapted = adapt_output_schema(simple_schema, aggregator_backend="decisions")
    direct_contract = DecisionPoolContract(
        planning_mode="direct",
        specialists=[],
        targets=adapted.targets,
        output_schema=adapted.original_schema,
        adapted_schema=adapted.adapted_schema,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": {
                    "verdict": {
                        "type": "choice",
                        "choice": "c_2",
                        "probabilities": {"c_1": 0.1, "c_2": 0.9},
                    }
                },
                "usage": {"input_tokens": 30, "output_tokens": 1, "cost": 0.0005},
            },
        )

    cfg = DecisionTransportConfig(endpoint="https://mock.local/decisions", model="mock-decision")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await evaluate_with_decisions(
            direct_contract,
            case,
            aggregator_backend="decisions",
            transport=DecisionTransport(cfg, client=client),
        )
    assert res.findings == []
    assert res.verdict == {"verdict": "fail"}
    assert res.cost_summary["decision_batches"] == 1

    # Standard AgentNode Chat Pipeline backward compatibility (without OPENROUTER_API_KEY)
    class FakeChatNode(AgentNode):
        def build_agent(self):
            from pydantic_ai import Agent

            a = Agent(
                model=FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])),
                instructions=self.instructions,
            )
            return a

    n1 = FakeChatNode(name="Worker", instructions="Do work", use_tools=False)
    n2 = FakeChatNode(name="Agg", instructions="Summarize", use_tools=False)
    pool = AgentPool([n1, n2])
    pipe: Pipeline = (
        PipelineBuilder().create_from_pool(pool, {"Worker": ["Agg"], "Agg": []}).build()
    )
    out = await pipe.ainvoke("test query")
    assert out == "ok"
    assert len(pipe.trace.node_traces) == 2


def test_chat_aggregator_defaults_and_prose_json_extraction():
    from autojudge.decisions.nodes import ChatAggregatorNode, _parse_json_reply

    plan = adapt_output_schema(
        {
            "type": "object",
            "required": ["mistake_step", "mistake_agent", "rationale"],
            "properties": {
                "mistake_step": {"type": "integer"},
                "mistake_agent": {"type": "string"},
                "rationale": {"type": "string"},
            },
        },
        aggregator_backend="chat",
    )
    node = ChatAggregatorNode(name="FINAL_AGGREGATOR", instructions="Agg", adapted_plan=plan)
    assert node.max_output_tokens == 16000

    parsed = _parse_json_reply(
        'Here is my verdict:\n{"mistake_step": 2, "mistake_agent": "Coder", "rationale": "ok"}'
    )
    assert parsed == {"mistake_step": 2, "mistake_agent": "Coder", "rationale": "ok"}


@pytest.mark.asyncio
async def test_chat_aggregator_raises_when_all_specialists_failed():
    from autojudge.decisions.nodes import ChatAggregatorNode, DecisionRuntimeContext
    from autojudge.pipeline.node_session import NodeExecution, NodeSession

    case = normalize_trace(
        "err_case",
        "Check failure handling",
        [{"id": 1, "agent": "Coder", "content": "Did step 1"}],
    )
    plan = adapt_output_schema(
        {
            "type": "object",
            "required": ["mistake_step", "mistake_agent", "rationale"],
            "properties": {
                "mistake_step": {"type": "integer"},
                "mistake_agent": {"type": "string"},
                "rationale": {"type": "string"},
            },
        },
        aggregator_backend="chat",
    )
    worker = AgentNode(name="ORIGIN_CHECK", instructions="Check", use_tools=False)
    agg = ChatAggregatorNode(name="FINAL_AGGREGATOR", instructions="Agg", adapted_plan=plan)
    agg.parents = [worker]
    ctx = DecisionRuntimeContext(case=case)
    session = NodeSession()
    session.add_node_execution(
        NodeExecution(
            node_id=worker.id,
            node_name=worker.name,
            output={"name": "ORIGIN_CHECK", "status": "error", "error": "HTTP 422 overflow"},
        )
    )
    ctx.bind_session(session)

    with pytest.raises(RuntimeError, match="All specialist decision calls failed"):
        await agg.execute("err_case", runtime_context=ctx)


@pytest.mark.asyncio
async def test_uncertain_retrieval_policy_gating_and_chat_aggregator_propagation():
    summarized_case, raw_case = _trace_case(summary_mode=True)
    verdict_schema = {
        "type": "object",
        "required": ["verdict", "rationale"],
        "properties": {
            "verdict": {"type": "string", "enum": ["pass", "fail"]},
            "rationale": {"type": "string"},
        },
    }
    adapted = adapt_output_schema(verdict_schema, aggregator_backend="chat")
    target = TargetSpec(id="origin_event", question="Which event failed?", source="events")
    contract = DecisionPoolContract(
        planning_mode="shared",
        specialists=[
            SpecialistSpec(
                name="STEP_LOCATOR",
                question="Which step caused failure?",
                question_kind="choice",
                target_id="origin_event",
            )
        ],
        targets=[target],
        output_schema=adapted.original_schema,
        adapted_schema=adapted.adapted_schema,
    )
    cfg = DecisionTransportConfig(endpoint="https://mock.local/decisions", model="mock-decision")

    async def _run(
        base_probs: dict[str, float],
        *,
        max_prob: float = 0.65,
        min_margin: float = 0.20,
    ) -> tuple[Any, list[str], int]:
        batches = 0
        chat_prompts: list[str] = []

        def dec_handler(request: httpx.Request) -> httpx.Response:
            nonlocal batches
            batches += 1
            payload = json.loads(request.content)
            answers = {}
            for qid, qspec in payload["questions"].items():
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

        def chat_fn(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            chat_prompts.append(str(msgs[-1].parts[-1].content))
            return ModelResponse(
                parts=[TextPart(content=json.dumps({"verdict": "fail", "rationale": "Coder bug"}))]
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(dec_handler)) as client:
            res = await evaluate_with_decisions(
                contract,
                summarized_case,
                adapted_plan=adapted,
                aggregator_backend="chat",
                transport=DecisionTransport(cfg, client=client),
                chat_model_override=FunctionModel(chat_fn),
                raw_case=raw_case,
                retrieval_top_k=2,
                retrieval_policy="uncertain",
                retrieval_max_prob=max_prob,
                retrieval_min_margin=min_margin,
            )
        return res, chat_prompts, batches

    # 1) Confident (p1=0.80, margin=0.70): skips retrieval & keeps summary events in ChatAggregator
    res_skip, prompts_skip, batches_skip = await _run(
        {"c_3": 0.80, "c_2": 0.10, "c_1": 0.05, "c_4": 0.03, "none": 0.02}
    )
    assert batches_skip == 1
    assert res_skip.retrieval_summary["triggered"] is False
    assert res_skip.retrieval_summary["steps_read"] == []
    assert "RAW_DETAIL" not in prompts_skip[0]

    # 2) Low p1 (p1=0.45, margin=0.35 >= 0.20): triggers via max_prob and updates ChatAggregator
    res_low_p1, prompts_low_p1, batches_low_p1 = await _run(
        {"c_3": 0.45, "c_2": 0.10, "c_1": 0.05, "c_4": 0.05, "none": 0.35}
    )
    assert batches_low_p1 == 2
    assert res_low_p1.retrieval_summary["triggered"] is True
    assert res_low_p1.retrieval_summary["steps_read"] == ["message_2", "message_3"]
    assert "RAW_DETAIL" in prompts_low_p1[0]

    # 3) Margin-only trigger (p1=0.55 >= 0.50, margin=0.13 < 0.20): triggers via min_margin
    res_margin, prompts_margin, batches_margin = await _run(
        {"c_3": 0.55, "c_2": 0.42, "c_1": 0.01, "c_4": 0.01, "none": 0.01},
        max_prob=0.50,
        min_margin=0.20,
    )
    assert batches_margin == 2
    assert res_margin.retrieval_summary["triggered"] is True
    assert res_margin.retrieval_summary["margin"] == pytest.approx(0.13)
    assert res_margin.retrieval_summary["steps_read"] == ["message_2", "message_3"]
    assert "RAW_DETAIL" in prompts_margin[0]

    with pytest.raises(ValueError, match="retrieval_max_prob"):
        build_decision_pipeline(
            contract,
            summarized_case,
            adapted_plan=adapted,
            retrieval_max_prob=1.5,
        )


def test_decisions_exports_and_final_contour_defaults(monkeypatch: pytest.MonkeyPatch):
    import inspect

    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.models.openrouter import OpenRouterModel

    import autojudge.decisions as decisions_mod
    from autojudge.decisions.nodes import ChatAggregatorNode
    from autojudge.decisions.runner import build_adapted_plan, prepare_decision_contract

    for symbol in decisions_mod.__all__:
        assert hasattr(decisions_mod, symbol)

    assert decisions_mod.DEFAULT_DECISIONS_MODEL == "typesafe/jev-1.14"
    assert decisions_mod.DEFAULT_DECISIONS_CHAT_MODEL == "deepseek/deepseek-v4.1-flash"
    assert decisions_mod.DEFAULT_PLANNING_MODE == "shared"
    assert decisions_mod.DEFAULT_AGGREGATOR_BACKEND == "chat"
    assert decisions_mod.DEFAULT_SPECIALIST_COUNT == 8

    assert inspect.signature(build_adapted_plan).parameters["aggregator_backend"].default == "chat"
    prep_params = inspect.signature(prepare_decision_contract).parameters
    assert prep_params["planning_mode"].default == "shared"
    assert prep_params["aggregator_backend"].default == "chat"
    assert prep_params["specialist_count"].default == 8
    assert prep_params["meta_model"].default == "deepseek/deepseek-v4.1-flash"

    pipe_params = inspect.signature(build_decision_pipeline).parameters
    assert pipe_params["aggregator_backend"].default == "chat"
    assert pipe_params["chat_aggregator_model"].default == "deepseek/deepseek-v4.1-flash"

    eval_params = inspect.signature(evaluate_with_decisions).parameters
    assert eval_params["aggregator_backend"].default == "chat"
    assert eval_params["adapter_model"].default == "deepseek/deepseek-v4.1-flash"
    assert eval_params["chat_aggregator_model"].default == "deepseek/deepseek-v4.1-flash"

    for var in (
        "OPENCODE_BASE_URL",
        "OPENCODE_API_KEY",
        "OMNIROUTE_BASE_URL",
        "OMNIROUTE_API_KEY",
        "OPENROUTER_BASE_URL",
        "AGENT_NODE_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")

    plan = adapt_output_schema(_verdict_schema(), aggregator_backend="chat")
    node = ChatAggregatorNode(name="FINAL_AGGREGATOR", instructions="Agg", adapted_plan=plan)
    assert node.model == "deepseek/deepseek-v4.1-flash"
    or_agent = node.build_agent()
    assert isinstance(or_agent.model, OpenRouterModel)
    assert or_agent.model.settings["openrouter_usage"] == {"include": True}

    monkeypatch.setenv("OPENCODE_BASE_URL", "https://opencode.ai/inference/go/openai/v1")
    monkeypatch.setenv("OPENCODE_API_KEY", "oc-test-key")
    oc_agent = node.build_agent()
    assert isinstance(oc_agent.model, OpenAIChatModel)
    assert not isinstance(oc_agent.model, OpenRouterModel)


@pytest.mark.asyncio
async def test_chat_aggregator_provider_receipt_cost_and_unknown_catalog_completeness():
    from pydantic_ai.usage import RequestUsage

    case, _ = _trace_case()
    simple_schema = {
        "type": "object",
        "required": ["verdict", "rationale"],
        "properties": {
            "verdict": {"type": "string", "enum": ["pass", "fail"]},
            "rationale": {"type": "string"},
        },
    }
    adapted = adapt_output_schema(simple_schema, aggregator_backend="chat")
    contract = DecisionPoolContract(
        planning_mode="shared",
        specialists=[SpecialistSpec(name="CHECK_01", question="Check rule?", question_kind="noul")],
        targets=adapted.targets,
        output_schema=adapted.original_schema,
        adapted_schema=adapted.adapted_schema,
    )

    def dec_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": {"CHECK_01": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 50, "output_tokens": 1, "cost": 0.002},
            },
        )

    cfg = DecisionTransportConfig(endpoint="https://mock.local/decisions", model="mock-decision")

    # 1. Exact OpenRouter receipts across 1 repair attempt (no catalog double-counting)
    repair_calls = 0

    def full_receipt_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal repair_calls
        repair_calls += 1
        if repair_calls == 1:
            return ModelResponse(
                parts=[TextPart(content="invalid json")],
                usage=RequestUsage(input_tokens=1000, output_tokens=100),
                provider_details={"cost": 0.0021},
            )
        return ModelResponse(
            parts=[TextPart(content='{"verdict": "fail", "rationale": "Bug found"}')],
            usage=RequestUsage(input_tokens=1200, output_tokens=80),
            provider_details={"cost": 0.0019},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(dec_handler)) as client:
        res_full = await evaluate_with_decisions(
            contract,
            case,
            aggregator_backend="chat",
            transport=DecisionTransport(cfg, client=client),
            chat_aggregator_model="openai/gpt-4o-mini",
            chat_model_override=FunctionModel(full_receipt_fn),
        )
    assert res_full.trace is not None
    assert res_full.trace.node_traces[-1].cost_source == "provider_receipt"
    assert res_full.trace.node_traces[-1].provider_cost_usd == pytest.approx(0.0040)
    assert res_full.cost_summary["chat_calls"] == 2
    assert res_full.cost_summary["by_source"]["provider_receipt"] == pytest.approx(0.0060)
    assert res_full.cost_summary["by_source"]["catalog_estimate"] == pytest.approx(0.0)
    assert res_full.cost_summary["recorded_cost_usd"] == pytest.approx(0.0060)
    assert res_full.cost_summary["cost_usd"] == pytest.approx(0.0060)
    assert res_full.cost_summary["cost_complete"] is True

    # 2. Partial receipt across 2 attempts marks cost_complete=False without catalog double-counting
    partial_calls = 0

    def partial_receipt_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal partial_calls
        partial_calls += 1
        if partial_calls == 1:
            return ModelResponse(
                parts=[TextPart(content="invalid json")],
                usage=RequestUsage(input_tokens=1000, output_tokens=100),
                provider_details={"cost": 0.0021},
            )
        return ModelResponse(
            parts=[TextPart(content='{"verdict": "fail", "rationale": "Bug found"}')],
            usage=RequestUsage(input_tokens=1200, output_tokens=80),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(dec_handler)) as client:
        res_partial = await evaluate_with_decisions(
            contract,
            case,
            aggregator_backend="chat",
            transport=DecisionTransport(cfg, client=client),
            chat_aggregator_model="openai/gpt-4o-mini",
            chat_model_override=FunctionModel(partial_receipt_fn),
        )
    assert res_partial.cost_summary["by_source"]["provider_receipt"] == pytest.approx(0.0041)
    assert res_partial.cost_summary["by_source"]["catalog_estimate"] == pytest.approx(0.0)
    assert res_partial.cost_summary["cost_complete"] is False
    assert res_partial.cost_summary["cost_usd"] is None

    # 3. Unknown catalog price with no provider receipt marks cost_complete=False honestly
    def unknown_price_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content='{"verdict": "fail", "rationale": "Bug found"}')],
            usage=RequestUsage(input_tokens=1000, output_tokens=80),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(dec_handler)) as client:
        res_unknown = await evaluate_with_decisions(
            contract,
            case,
            aggregator_backend="chat",
            transport=DecisionTransport(cfg, client=client),
            chat_aggregator_model="deepseek/deepseek-v4.1-flash",
            chat_model_override=FunctionModel(unknown_price_fn),
        )
    assert res_unknown.trace is not None
    assert res_unknown.trace.node_traces[-1].cost_source == "catalog_estimate"
    assert res_unknown.cost_summary["by_source"]["catalog_estimate"] == pytest.approx(0.0)
    assert res_unknown.cost_summary["cost_complete"] is False
    assert res_unknown.cost_summary["cost_usd"] is None
