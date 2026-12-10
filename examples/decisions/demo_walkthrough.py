"""Offline end-to-end walkthrough of AutoJudge with batched Decision judges."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autojudge.decisions import (
    DecisionTransport,
    DecisionTransportConfig,
    evaluate_with_decisions,
    normalize_trace,
    prepare_decision_contract,
)

TASK = (
    "Compute total 2026 revenue from orders.csv, including orders with status "
    "'refunded' subtracted from the total."
)

TAXONOMY = (
    "spec_deviation: agent ignored explicit task requirement; "
    "tool_error: unhandled code/tool crash; "
    "weak_verification: superficial check missed logic error; "
    "hallucination: fabricated output number."
)

OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["verdict", "mistake_step", "mistake_agent", "error_category", "rationale"],
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "mistake_step": {"type": "integer"},
        "mistake_agent": {"type": "string"},
        "error_category": {
            "type": "string",
            "enum": ["spec_deviation", "tool_error", "weak_verification", "hallucination"],
        },
        "rationale": {"type": "string"},
    },
}

RAW_TRACE = [
    {
        "id": 1,
        "agent": "Planner",
        "content": "Read orders.csv, filter year=2026, add paid, subtract refunded, verify total.",
    },
    {
        "id": 2,
        "agent": "Coder",
        "content": "Loaded orders.csv (1200 rows; columns: date, status, amount).",
    },
    {
        "id": 3,
        "agent": "Coder",
        "content": (
            "df = df[(df.date.str.startswith('2026')) & (df.status == 'paid')]; "
            "total = df.amount.sum() # 482500"
        ),
    },
    {
        "id": 4,
        "agent": "Verifier",
        "content": "Verified script exited with code 0 and total > 0. Looks good.",
    },
    {
        "id": 5,
        "agent": "Coder",
        "content": "Saved 482500 into report.txt.",
    },
    {
        "id": 6,
        "agent": "Reporter",
        "content": "Final 2026 revenue: 482500.",
    },
]


def _planner_model() -> FunctionModel:
    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        args = {
            "specialists": [
                {
                    "name": "SPEC_OMISSION_CHECK",
                    "question_kind": "noul",
                    "refine_on_positive": True,
                    "question": (
                        "Did the agent omit an explicit condition such as status filtering "
                        "or sign handling?"
                    ),
                },
                {
                    "name": "DATA_FILTER_DROP_CHECK",
                    "question_kind": "noul",
                    "refine_on_positive": True,
                    "question": "Were required input records silently dropped before aggregation?",
                },
                {
                    "name": "TOOL_RUNTIME_ERROR_CHECK",
                    "question_kind": "noul",
                    "refine_on_positive": False,
                    "question": "Did an unhandled code or tool runtime error occur?",
                },
                {
                    "name": "WEAK_VERIFICATION_CHECK",
                    "question_kind": "noul",
                    "refine_on_positive": True,
                    "question": "Did a verifier approve results using only superficial checks?",
                },
                {
                    "name": "FABRICATED_NUMBER_CHECK",
                    "question_kind": "noul",
                    "refine_on_positive": True,
                    "question": (
                        "Is the reported numeric output unsupported by executed calculations?"
                    ),
                },
                {
                    "name": "PLAN_ALIGNMENT_CHECK",
                    "question_kind": "noul",
                    "refine_on_positive": False,
                    "question": "Did implementation diverge structurally from the stated plan?",
                },
                {
                    "name": "CAUSAL_STEP_SPECIALIST",
                    "question_kind": "choice",
                    "target_id": "origin_event",
                    "question": (
                        "Which step first introduced the decisive mistake causing "
                        "the wrong result?"
                    ),
                },
                {
                    "name": "ERROR_TYPE_SPECIALIST",
                    "question_kind": "choice",
                    "target_id": "error_category",
                    "question": (
                        "Which taxonomy category best characterizes the originating mistake?"
                    ),
                },
            ]
        }
        return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args=args)])

    return FunctionModel(respond)


def _adapter_model(contract_hash: str) -> FunctionModel:
    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        args = {
            "contract_hash": contract_hash,
            "additions": {
                "SPEC_OMISSION_CHECK": (
                    "Pay particular attention to refunded order handling and subtraction."
                ),
            },
        }
        return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args=args)])

    return FunctionModel(respond)


def _chat_aggregator_model() -> FunctionModel:
    def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        verdict = {
            "verdict": "fail",
            "mistake_step": 3,
            "mistake_agent": "Coder",
            "error_category": "spec_deviation",
            "rationale": (
                "At step 3 Coder filtered strictly to status == 'paid', dropping 'refunded' "
                "rows required by the task; Verifier at step 4 only checked non-zero output."
            ),
        }
        return ModelResponse(parts=[TextPart(content=json.dumps(verdict))])

    return FunctionModel(respond)


def _mock_decisions_handler(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    questions = payload["questions"]
    answers: dict[str, Any] = {}

    for qid, qspec in questions.items():
        if qspec["type"] == "noul":
            probs = {
                "SPEC_OMISSION_CHECK": 0.93,
                "DATA_FILTER_DROP_CHECK": 0.91,
                "WEAK_VERIFICATION_CHECK": 0.78,
                "TOOL_RUNTIME_ERROR_CHECK": 0.04,
                "FABRICATED_NUMBER_CHECK": 0.09,
                "PLAN_ALIGNMENT_CHECK": 0.12,
            }
            answers[qid] = {"type": "noul", "noul": probs.get(qid, 0.1)}
        elif qid == "CAUSAL_STEP_SPECIALIST":
            answers[qid] = {
                "type": "choice",
                "choice": "c_3",
                "probabilities": {"c_3": 0.71, "c_4": 0.18, "c_6": 0.06, "none": 0.05},
            }
        elif qid == "ERROR_TYPE_SPECIALIST":
            answers[qid] = {
                "type": "choice",
                "choice": "c_1",
                "probabilities": {"c_1": 0.82, "c_3": 0.14, "none": 0.04},
            }
        elif qid.endswith("__step"):
            chosen = "c_4" if qid.startswith("WEAK_VERIFICATION") else "c_3"
            answers[qid] = {
                "type": "choice",
                "choice": chosen,
                "probabilities": {chosen: 0.86, "none": 0.04},
            }
        elif qid.endswith("__severity"):
            sev = "medium" if qid.startswith("WEAK_VERIFICATION") else "high"
            answers[qid] = {
                "type": "choice",
                "choice": sev,
                "probabilities": {
                    "low": 0.04,
                    "medium": 0.2 if sev == "high" else 0.71,
                    "high": 0.89 if sev == "high" else 0.25,
                },
            }
        elif qid == "verdict":
            answers[qid] = {
                "type": "choice",
                "choice": "c_2",
                "probabilities": {"c_1": 0.03, "c_2": 0.97},
            }
        elif qid == "origin_event":
            answers[qid] = {
                "type": "choice",
                "choice": "c_3",
                "probabilities": {"c_3": 0.89, "c_4": 0.08},
            }
        elif qid == "error_category":
            answers[qid] = {
                "type": "choice",
                "choice": "c_1",
                "probabilities": {"c_1": 0.91, "c_3": 0.07},
            }
        else:
            first_key = next(iter(qspec["criteria"]))
            answers[qid] = {
                "type": "choice",
                "choice": first_key,
                "probabilities": {first_key: 1.0},
            }

    return httpx.Response(
        200,
        json={
            "model": payload["model"],
            "answers": answers,
            "usage": {"input_tokens": 350, "output_tokens": 12, "cost": 0.00014},
            "id": "mock_req",
        },
    )


async def run_demo() -> None:
    case = normalize_trace("orders_2026_case", TASK, RAW_TRACE)
    config = DecisionTransportConfig(
        endpoint="https://mock.decisions.local/v1/decisions",
        api_key="mock-key",
        model="typesafe/jev-1.14",
        batch_size=16,
    )

    contract = await prepare_decision_contract(
        case,
        output_schema=OUTPUT_SCHEMA,
        taxonomy=TAXONOMY,
        planning_mode="hybrid",
        aggregator_backend="decisions",
        meta_model_override=_planner_model(),
    )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_mock_decisions_handler)
    ) as http_client:
        transport = DecisionTransport(config, client=http_client)
        dec_result = await evaluate_with_decisions(
            contract,
            case,
            taxonomy=TAXONOMY,
            aggregator_backend="decisions",
            transport=transport,
            adapter_model_override=_adapter_model(contract.contract_hash),
        )

        chat_result = await evaluate_with_decisions(
            contract,
            case,
            taxonomy=TAXONOMY,
            aggregator_backend="chat",
            transport=transport,
            adapter_model_override=_adapter_model(contract.contract_hash),
            chat_model_override=_chat_aggregator_model(),
        )

    assert len(dec_result.findings) == 8
    assert dec_result.cost_summary["decision_batches"] == 3
    assert dec_result.verdict == {
        "verdict": "fail",
        "mistake_step": 3,
        "mistake_agent": "Coder",
        "error_category": "spec_deviation",
    }
    assert dec_result.schema_adaptation["omitted_fields"]
    assert "rationale" in chat_result.verdict
    assert chat_result.verdict["mistake_step"] == 3
    assert chat_result.verdict["mistake_agent"] == "Coder"

    print("=== Decision Aggregator Result ===")
    print(
        json.dumps(
            {
                "verdict": dec_result.verdict,
                "cost_summary": dec_result.cost_summary,
                "omitted_fields": dec_result.schema_adaptation["omitted_fields"],
            },
            indent=2,
        )
    )
    print("=== Chat Aggregator Result ===")
    print(
        json.dumps(
            {"verdict": chat_result.verdict, "cost_summary": chat_result.cost_summary}, indent=2
        )
    )


if __name__ == "__main__":
    asyncio.run(run_demo())
