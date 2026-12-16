"""High-level facade wiring Decision contracts, planners, and Pipeline execution."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from autojudge.agent_pool import AgentPool
from autojudge.model_connection import DecisionTransportConfig
from autojudge.pipeline.pipeline import Pipeline
from autojudge.pipeline.pipeline_builder import PipelineBuilder
from autojudge.pipeline.types import PipelineTrace

from .contracts import (
    DEFAULT_AGGREGATOR_BACKEND,
    DEFAULT_DECISIONS_CHAT_MODEL,
    DEFAULT_PLANNING_MODE,
    DEFAULT_SPECIALIST_COUNT,
    FINAL_AGGREGATOR,
    DecisionPoolContract,
    EvaluationCase,
    EvaluationSpec,
    TraceInstructionPatch,
)
from .nodes import (
    ChatAggregatorNode,
    DecisionAggregatorNode,
    DecisionRuntimeContext,
    DecisionSpecialistNode,
)
from .observability import decision_trace
from .planner import DecisionPoolPlanner, TraceInstructionAdapter, direct_decision_contract
from .schema_adapter import (
    AdaptedSchemaPlan,
    FieldBinding,
    adapt_evaluation_spec,
    adapt_output_schema,
)
from .transport import DecisionTransport


class DecisionRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: dict[str, Any]
    findings: list[dict[str, Any]] = Field(default_factory=list)
    target_answers: dict[str, dict[str, Any]] = Field(default_factory=dict)
    schema_adaptation: dict[str, Any] = Field(default_factory=dict)
    cost_summary: dict[str, Any] = Field(default_factory=dict)
    retrieval_summary: dict[str, Any] | None = None
    contract_hash: str
    instruction_patch: TraceInstructionPatch | None = None
    trace: PipelineTrace | None = None
    langfuse_trace_id: str | None = None


def build_adapted_plan(
    *,
    output_schema: str | dict[str, Any] | None = None,
    spec: EvaluationSpec | None = None,
    aggregator_backend: Literal["decisions", "chat"] = DEFAULT_AGGREGATOR_BACKEND,
    objective: str = "",
    taxonomy: str = "",
) -> AdaptedSchemaPlan:
    if (output_schema is None) == (spec is None):
        raise ValueError("Provide exactly one of output_schema or spec")
    if spec is not None:
        return adapt_evaluation_spec(spec, aggregator_backend=aggregator_backend)
    assert output_schema is not None
    return adapt_output_schema(
        output_schema,
        aggregator_backend=aggregator_backend,
        objective=objective,
        taxonomy=taxonomy,
    )


async def prepare_decision_contract(
    representative_case: EvaluationCase,
    *,
    output_schema: str | dict[str, Any] | None = None,
    spec: EvaluationSpec | None = None,
    taxonomy: str = "",
    objective: str = "",
    planning_mode: Literal["shared", "hybrid", "per_trace", "direct"] = DEFAULT_PLANNING_MODE,
    aggregator_backend: Literal["decisions", "chat"] = DEFAULT_AGGREGATOR_BACKEND,
    specialist_count: int | None = DEFAULT_SPECIALIST_COUNT,
    max_specialists: int = 24,
    meta_model: str = DEFAULT_DECISIONS_CHAT_MODEL,
    meta_model_override: Any = None,
    execution_policy: dict[str, Any] | None = None,
    trace_session_id: str | None = None,
    trace_tags: list[str] | None = None,
) -> DecisionPoolContract:
    """Compile schema/spec and invoke MetaAgent (unless direct) to create a frozen contract."""
    resolved_taxonomy = taxonomy or (spec.taxonomy if spec is not None else "")
    adapted = build_adapted_plan(
        output_schema=output_schema,
        spec=spec,
        aggregator_backend=aggregator_backend,
        objective=objective,
        taxonomy=resolved_taxonomy,
    )
    if planning_mode == "direct":
        return direct_decision_contract(adapted, execution_policy=execution_policy)

    planner = DecisionPoolPlanner(
        model=meta_model,
        max_specialists=max_specialists,
        specialist_count=specialist_count,
        model_override=meta_model_override,
    )
    with decision_trace(
        name="decision-prepare-contract",
        session_id=trace_session_id,
        tags=trace_tags,
        input_data={
            "case_id": representative_case.case_id,
            "task": representative_case.task,
            "event_count": len(representative_case.events),
            "planning_mode": planning_mode,
            "specialist_count": specialist_count,
        },
        metadata={
            "planning_mode": planning_mode,
            "aggregator": aggregator_backend,
            "meta_model": meta_model,
        },
    ) as trace_handle:
        contract = await planner.create_contract(
            representative_case,
            adapted,
            taxonomy=resolved_taxonomy,
            planning_mode=planning_mode,
            specialist_count=specialist_count,
            execution_policy=execution_policy,
        )
        trace_handle.set_output(
            {
                "contract_hash": contract.contract_hash,
                "specialists": [s.name for s in contract.specialists],
            }
        )
        return contract


def build_decision_pipeline(
    contract: DecisionPoolContract,
    case: EvaluationCase,
    *,
    adapted_plan: AdaptedSchemaPlan | None = None,
    taxonomy: str = "",
    aggregator_backend: Literal["decisions", "chat"] = DEFAULT_AGGREGATOR_BACKEND,
    transport_config: DecisionTransportConfig | None = None,
    transport: DecisionTransport | None = None,
    chat_aggregator_model: str = DEFAULT_DECISIONS_CHAT_MODEL,
    chat_model_override: Any = None,
    raw_case: EvaluationCase | None = None,
    retrieval_top_k: int = 0,
    retrieval_policy: Literal["always", "uncertain"] = "always",
    retrieval_max_prob: float = 0.65,
    retrieval_min_margin: float = 0.20,
    noul_threshold: float = 0.5,
    review_mode: Literal["none", "reviewed"] = "none",
) -> Pipeline:
    """Assemble a native AutoJudge DAG Pipeline from a verified DecisionPoolContract."""
    contract.verify()
    if retrieval_top_k < 0:
        raise ValueError(f"retrieval_top_k must be >= 0, got {retrieval_top_k}")
    if not 0.0 <= retrieval_max_prob <= 1.0:
        raise ValueError(f"retrieval_max_prob must be in [0.0, 1.0], got {retrieval_max_prob}")
    if not 0.0 <= retrieval_min_margin <= 1.0:
        raise ValueError(f"retrieval_min_margin must be in [0.0, 1.0], got {retrieval_min_margin}")
    resolved_config = transport_config or (transport.config if transport is not None else None)
    if resolved_config is None:
        resolved_config = DecisionTransportConfig.from_env()

    if adapted_plan is None:
        if contract.output_schema is not None:
            adapted_plan = adapt_output_schema(
                contract.output_schema,
                aggregator_backend=aggregator_backend,
                taxonomy=taxonomy,
            )
        else:
            adapted_plan = AdaptedSchemaPlan(
                original_schema=contract.output_schema,
                adapted_schema=contract.adapted_schema,
                targets=contract.targets,
                bindings=[
                    FieldBinding(
                        field_name=t.id,
                        target_id=t.id,
                        projection="list_id" if t.cardinality == "many" else "id",
                    )
                    for t in contract.targets
                ],
                omitted_fields=contract.omitted_fields,
                aggregator_backend=aggregator_backend,
            )

    targets_by_id = {t.id: t for t in contract.targets}
    nodes = []
    for spec in contract.specialists:
        nodes.append(
            DecisionSpecialistNode(
                name=spec.name,
                instructions=spec.question,
                model=resolved_config.model,
                spec=spec,
                target_spec=targets_by_id.get(spec.target_id) if spec.target_id else None,
                transport_config=resolved_config,
                noul_threshold=noul_threshold,
                retrieval_top_k=retrieval_top_k,
                retrieval_policy=retrieval_policy,
                retrieval_max_prob=retrieval_max_prob,
                retrieval_min_margin=retrieval_min_margin,
            )
        )

    if aggregator_backend == "decisions":
        final_node: Any = DecisionAggregatorNode(
            name=FINAL_AGGREGATOR,
            instructions="Synthesize specialist findings into a typed verdict.",
            model=resolved_config.model,
            adapted_plan=adapted_plan,
            transport_config=resolved_config,
            review_mode=review_mode,
        )
    else:
        final_node = ChatAggregatorNode(
            name=FINAL_AGGREGATOR,
            instructions="Synthesize specialist findings into the requested JSON Schema.",
            model=chat_aggregator_model,
            adapted_plan=adapted_plan,
            model_override=chat_model_override,
        )
    nodes.append(final_node)

    pool = AgentPool(nodes)
    graph = {spec.name: [FINAL_AGGREGATOR] for spec in contract.specialists}
    graph[FINAL_AGGREGATOR] = []
    pipeline = PipelineBuilder().create_from_pool(pool, graph).build()
    pipeline.runtime_context = DecisionRuntimeContext(
        case=case,
        taxonomy=taxonomy,
        transport=transport,
        transport_config=resolved_config,
        raw_case=raw_case,
    )
    return pipeline


async def evaluate_with_decisions(
    contract: DecisionPoolContract,
    case: EvaluationCase,
    *,
    adapted_plan: AdaptedSchemaPlan | None = None,
    taxonomy: str = "",
    aggregator_backend: Literal["decisions", "chat"] = DEFAULT_AGGREGATOR_BACKEND,
    transport_config: DecisionTransportConfig | None = None,
    transport: DecisionTransport | None = None,
    adapter_model: str = DEFAULT_DECISIONS_CHAT_MODEL,
    adapter_model_override: Any = None,
    chat_aggregator_model: str = DEFAULT_DECISIONS_CHAT_MODEL,
    chat_model_override: Any = None,
    raw_case: EvaluationCase | None = None,
    retrieval_top_k: int = 0,
    retrieval_policy: Literal["always", "uncertain"] = "always",
    retrieval_max_prob: float = 0.65,
    retrieval_min_margin: float = 0.20,
    noul_threshold: float = 0.5,
    review_mode: Literal["none", "reviewed"] = "none",
    trace_session_id: str | None = None,
    trace_tags: list[str] | None = None,
) -> DecisionRunResult:
    """Apply optional hybrid patch, build Pipeline, execute it, and package outputs."""
    with decision_trace(
        name=f"decision-eval:{case.case_id}",
        session_id=trace_session_id,
        tags=trace_tags,
        input_data={
            "case_id": case.case_id,
            "task": case.task,
            "event_count": len(case.events),
        },
        metadata={
            "case_id": case.case_id,
            "planning_mode": contract.planning_mode,
            "aggregator": aggregator_backend,
            "contract_hash": contract.contract_hash,
        },
    ) as trace_handle:
        effective_contract = contract
        patch: TraceInstructionPatch | None = None
        if contract.planning_mode == "hybrid":
            adapter = TraceInstructionAdapter(
                model=adapter_model, model_override=adapter_model_override
            )
            effective_contract, patch = await adapter.adapt_for_trace(contract, case)

        pipeline = build_decision_pipeline(
            effective_contract,
            case,
            adapted_plan=adapted_plan,
            taxonomy=taxonomy,
            aggregator_backend=aggregator_backend,
            transport_config=transport_config,
            transport=transport,
            chat_aggregator_model=chat_aggregator_model,
            chat_model_override=chat_model_override,
            raw_case=raw_case,
            retrieval_top_k=retrieval_top_k,
            retrieval_policy=retrieval_policy,
            retrieval_max_prob=retrieval_max_prob,
            retrieval_min_margin=retrieval_min_margin,
            noul_threshold=noul_threshold,
            review_mode=review_mode,
        )
        verdict = await pipeline.ainvoke(case.task)

        findings = [
            pipeline.node_session.node_executions[node.id].output
            for node in pipeline.execution_order[:-1]
            if node.id in pipeline.node_session.node_executions
        ]
        target_answers: dict[str, dict[str, Any]] = {}
        schema_adaptation: dict[str, Any] = {
            "omitted_fields": effective_contract.omitted_fields,
            "adapted_schema": effective_contract.adapted_schema,
        }
        if pipeline.trace and pipeline.trace.node_traces:
            final_meta = pipeline.trace.node_traces[-1].metadata
            target_answers = final_meta.get("target_answers", {})
            if "schema_adaptation" in final_meta:
                schema_adaptation = final_meta["schema_adaptation"]

        cost_summary = pipeline.cost_summary()
        trace_handle.set_output(
            {
                "verdict": verdict,
                "findings_count": len(findings),
                "cost_summary": cost_summary,
            }
        )

        return DecisionRunResult(
            verdict=verdict,
            findings=findings,
            target_answers=target_answers,
            schema_adaptation=schema_adaptation,
            cost_summary=cost_summary,
            retrieval_summary=getattr(pipeline.runtime_context, "retrieval_summary", None),
            contract_hash=effective_contract.contract_hash,
            instruction_patch=patch,
            trace=pipeline.trace,
            langfuse_trace_id=trace_handle.trace_id,
        )
