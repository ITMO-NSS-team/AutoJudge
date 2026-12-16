"""Tests for DecisionPoolContract SHA-256 integrity, planner, and hybrid adapter."""

from __future__ import annotations

import json

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autojudge.decisions.contracts import (
    DecisionPoolContract,
    SpecialistSpec,
    TraceInstructionPatch,
    apply_instruction_patch,
)
from autojudge.decisions.normalization import normalize_trace
from autojudge.decisions.planner import (
    DecisionPoolPlanner,
    PlanGenerationError,
    TraceInstructionAdapter,
    _planner_case_view,
    direct_decision_contract,
)
from autojudge.decisions.schema_adapter import adapt_output_schema


def _schema() -> dict:
    return {
        "type": "object",
        "required": ["verdict", "mistake_step", "mistake_agent"],
        "properties": {
            "verdict": {"type": "string", "enum": ["pass", "fail"]},
            "mistake_step": {"type": "integer"},
            "mistake_agent": {"type": "string"},
        },
    }


@pytest.mark.asyncio
async def test_planner_creates_verified_contract_and_detects_tampering():
    case = normalize_trace(
        "c1",
        "Fix bug",
        [{"id": 1, "agent": "Coder", "content": "wrote code"}],
    )
    adapted = adapt_output_schema(_schema(), aggregator_backend="decisions")

    def planner_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool.name,
                    args={
                        "specialists": [
                            {
                                "name": "SPEC_CHECK",
                                "question_kind": "noul",
                                "refine_on_positive": True,
                                "question": "Did the agent ignore a task requirement?",
                            },
                            {
                                "name": "STEP_ATTRIBUTION",
                                "question_kind": "choice",
                                "target_id": "origin_event",
                                "question": "Which step introduced the causal mistake?",
                            },
                        ]
                    },
                )
            ]
        )

    planner = DecisionPoolPlanner(specialist_count=2, model_override=FunctionModel(planner_fn))
    contract = await planner.create_contract(case, adapted, planning_mode="hybrid")
    assert len(contract.specialists) == 2
    assert len(contract.contract_hash) == 64
    contract.verify()

    # Mutating a specialist breaks hash verification
    tampered = DecisionPoolContract.model_construct(
        **{
            **contract.model_dump(),
            "specialists": [
                SpecialistSpec(
                    name="SPEC_CHECK",
                    question="Tampered question",
                    question_kind="noul",
                ),
                contract.specialists[1],
            ],
        }
    )
    with pytest.raises(ValueError, match="modified after hashing"):
        tampered.verify()


@pytest.mark.asyncio
async def test_trace_instruction_adapter_validates_repairs_and_rejects():
    case = normalize_trace(
        "c2",
        "Check refunds",
        [{"id": 1, "agent": "Coder", "content": "filtered paid only"}],
    )
    adapted = adapt_output_schema(_schema(), aggregator_backend="decisions")
    base = DecisionPoolContract(
        planning_mode="hybrid",
        specialists=[
            SpecialistSpec(
                name="SPEC_CHECK", question="Did agent miss a rule?", question_kind="noul"
            ),
            SpecialistSpec(
                name="STEP_CHECK",
                question="Which event failed?",
                question_kind="choice",
                target_id="origin_event",
            ),
        ],
        targets=adapted.targets,
        output_schema=adapted.original_schema,
        adapted_schema=adapted.adapted_schema,
    )

    # Rejects unknown slots or >12000 chars
    with pytest.raises(ValueError, match="Unknown instruction slot"):
        apply_instruction_patch(
            base,
            TraceInstructionPatch(contract_hash=base.contract_hash, additions={"UNKNOWN": "note"}),
        )
    with pytest.raises(ValueError, match="exceeds 12000"):
        TraceInstructionPatch(
            contract_hash=base.contract_hash, additions={"SPEC_CHECK": "x" * 12001}
        )

    # Repair succeeds on 2nd attempt
    attempts = 0

    def repair_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        tool = info.output_tools[0]
        if attempts == 1:
            args = {"contract_hash": "wrong-hash", "additions": {"SPEC_CHECK": "Focus on refunds"}}
        else:
            args = {
                "contract_hash": base.contract_hash,
                "additions": {"SPEC_CHECK": "Focus on refunds"},
            }
        return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args=args)])

    adapter = TraceInstructionAdapter(model_override=FunctionModel(repair_fn))
    patched, patch = await adapter.adapt_for_trace(base, case)
    assert attempts == 2
    assert patch.additions == {"SPEC_CHECK": "Focus on refunds"}
    assert "Focus on refunds" in patched.specialists[0].question
    patched.verify()

    # Second failure raises PlanGenerationError
    def always_bad(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool.name,
                    args={"contract_hash": base.contract_hash, "additions": {"BAD_SLOT": "nope"}},
                )
            ]
        )

    bad_adapter = TraceInstructionAdapter(model_override=FunctionModel(always_bad))
    with pytest.raises(PlanGenerationError, match="after one repair attempt"):
        await bad_adapter.adapt_for_trace(base, case)


def test_direct_decision_contract_has_zero_specialists():
    adapted = adapt_output_schema(_schema(), aggregator_backend="decisions")
    contract = direct_decision_contract(adapted)
    assert contract.planning_mode == "direct"
    assert contract.specialists == []
    contract.verify()


@pytest.mark.asyncio
async def test_planner_bounds_oversized_raw_trace():
    history = [
        {
            "id": i + 1,
            "agent": "Orchestrator" if i % 2 == 0 else "Coder",
            "content": f"step {i} " + ("x" * 1500),
        }
        for i in range(40)
    ]
    case = normalize_trace("big-case", "Resolve repository issue", history)
    view = _planner_case_view(case, max_chars=24_000, max_events=12, max_event_chars=200)
    assert view["truncated_for_planning"] is True
    assert view["event_count"] == 40
    assert view["actors"] == ["Coder", "Orchestrator"]
    assert len(view["events"]) == 12
    assert view["events"][0]["index"] == 1
    assert view["events"][-1]["index"] == 40
    assert len(view["events"][0]["content"]) <= 203

    captured_prompts: list[str] = []

    def planner_fn(msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured_prompts.append(str(msgs[-1].parts[-1].content))
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool.name,
                    args={
                        "specialists": [
                            {
                                "name": "REQUIREMENT_CHECK",
                                "question_kind": "noul",
                                "question": "Did an agent violate requirements?",
                            },
                            {
                                "name": "STEP_CHECK",
                                "question_kind": "choice",
                                "target_id": "origin_event",
                                "question": "Which step caused failure?",
                            },
                        ]
                    },
                )
            ]
        )

    adapted = adapt_output_schema(_schema(), aggregator_backend="decisions")
    planner = DecisionPoolPlanner(specialist_count=2, model_override=FunctionModel(planner_fn))
    contract = await planner.create_contract(case, adapted, planning_mode="shared")
    assert len(contract.specialists) == 2
    prompt_obj = json.loads(captured_prompts[0])
    assert prompt_obj["planning_mode"] == "shared"
    assert '"shared" or "hybrid"' in planner._get_system_prompt()
    assert "domain-agnostic" in planner._get_system_prompt()
    assert prompt_obj["case"]["schema_only_for_shared_planning"] is True
    assert prompt_obj["case"]["event_count"] == 40
    assert "Resolve repository issue" not in captured_prompts[0]
    assert "step 0" not in captured_prompts[0]

    await planner.create_contract(case, adapted, planning_mode="per_trace")
    per_trace_prompt = json.loads(captured_prompts[1])
    assert per_trace_prompt["case"]["truncated_for_planning"] is True
    assert per_trace_prompt["case"]["event_count"] == 40
    assert len(captured_prompts[1]) < 30_000
    adapter = TraceInstructionAdapter(model_override=FunctionModel(planner_fn))
    assert "350" in adapter._get_system_prompt()
    assert planner.max_tokens == 16000
    assert adapter.max_tokens == 8192


@pytest.mark.asyncio
async def test_planner_repairs_specialist_count_mismatch_once():
    case = normalize_trace(
        "c-count",
        "Check bug",
        [{"id": 1, "agent": "Coder", "content": "wrote bug"}],
    )
    adapted = adapt_output_schema(_schema(), aggregator_backend="decisions")
    two_specs = [
        {"name": "CHECK_A", "question_kind": "noul", "question": "Check A?"},
        {
            "name": "STEP_CHECK",
            "question_kind": "choice",
            "target_id": "origin_event",
            "question": "Which step?",
        },
    ]
    three_specs = two_specs + [
        {"name": "CHECK_C", "question_kind": "noul", "question": "Extra C?"},
    ]

    attempts = 0

    def repair_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        tool = info.output_tools[0]
        specs = three_specs if attempts == 1 else two_specs
        return ModelResponse(
            parts=[ToolCallPart(tool_name=tool.name, args={"specialists": specs})]
        )

    planner = DecisionPoolPlanner(specialist_count=2, model_override=FunctionModel(repair_fn))
    contract = await planner.create_contract(case, adapted, planning_mode="per_trace")
    assert attempts == 2
    assert len(contract.specialists) == 2

    def always_three(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[ToolCallPart(tool_name=tool.name, args={"specialists": three_specs})]
        )

    bad_planner = DecisionPoolPlanner(
        specialist_count=2, model_override=FunctionModel(always_three)
    )
    with pytest.raises(PlanGenerationError, match="Expected 2 specialists, got 3"):
        await bad_planner.create_contract(case, adapted, planning_mode="per_trace")


@pytest.mark.asyncio
async def test_planner_repairs_missing_target_choice_specialist():
    case = normalize_trace(
        "c-target-choice",
        "Check bug",
        [{"id": 1, "agent": "Coder", "content": "wrote bug"}],
    )
    adapted = adapt_output_schema(_schema(), aggregator_backend="decisions")
    noul_only = [
        {"name": "CHECK_A", "question_kind": "noul", "question": "Check A?"},
        {"name": "CHECK_B", "question_kind": "noul", "question": "Check B?"},
    ]
    with_choice = [
        {"name": "CHECK_A", "question_kind": "noul", "question": "Check A?"},
        {
            "name": "STEP_CHECK",
            "question_kind": "choice",
            "target_id": "origin_event",
            "question": "Which step?",
        },
    ]

    attempts = 0

    def repair_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        tool = info.output_tools[0]
        specs = noul_only if attempts == 1 else with_choice
        return ModelResponse(
            parts=[ToolCallPart(tool_name=tool.name, args={"specialists": specs})]
        )

    planner = DecisionPoolPlanner(specialist_count=2, model_override=FunctionModel(repair_fn))
    contract = await planner.create_contract(case, adapted, planning_mode="shared")
    assert attempts == 2
    assert any(
        s.question_kind == "choice" and s.target_id == "origin_event"
        for s in contract.specialists
    )
