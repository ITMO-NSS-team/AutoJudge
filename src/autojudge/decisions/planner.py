"""Meta-agent planners and per-trace instruction adapters for Decision pools."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import RunUsage

from autojudge.meta_agents.base import DEFAULT_MODEL, BaseMetaAgent

from .contracts import (
    DecisionPoolContract,
    EvaluationCase,
    SpecialistSpec,
    TraceInstructionPatch,
    apply_instruction_patch,
    instruction_slots,
)
from .prompts import load_prompt
from .schema_adapter import AdaptedSchemaPlan

PLANNER_PROMPT_VERSION = "decision-pool-v1"
ADAPTER_PROMPT_VERSION = "trace-adapter-v1"


def _planner_case_view(
    case: EvaluationCase,
    *,
    max_chars: int = 24_000,
    max_events: int = 30,
    max_event_chars: int = 600,
) -> dict[str, Any]:
    """Build a size-bounded trace view for MetaAgent planning/adaptation."""
    if case.summary:
        return {"task": case.task, "summary": case.summary, "event_count": len(case.events)}

    events = [ev.model_dump(mode="json") for ev in case.events]
    if len(json.dumps(events, ensure_ascii=False)) <= max_chars:
        return {"task": case.task, "events": events}

    total = len(events)
    if total <= max_events or max_events < 2:
        indices = list(range(min(total, max_events)))
    else:
        indices = sorted({round(i * (total - 1) / (max_events - 1)) for i in range(max_events)})

    sampled: list[dict[str, Any]] = []
    for idx in indices:
        ev = dict(events[idx])
        content = ev.get("content")
        if isinstance(content, str):
            if len(content) > max_event_chars:
                ev["content"] = content[:max_event_chars] + "..."
        elif content is not None:
            serialized = json.dumps(content, ensure_ascii=False)
            if len(serialized) > max_event_chars:
                ev["content"] = serialized[:max_event_chars] + "..."
        sampled.append(ev)

    return {
        "task": case.task,
        "event_count": len(case.events),
        "actors": sorted({ev.actor for ev in case.events if ev.actor}),
        "events": sampled,
        "truncated_for_planning": True,
    }


def _shared_case_schema_view(case: EvaluationCase) -> dict[str, Any]:
    """Return structural case metadata only so shared/hybrid planners never leak trace #1."""
    event_fields = sorted(
        {key for ev in case.events[:5] for key in ev.model_dump(mode="json").keys()}
    )
    return {
        "event_count": len(case.events),
        "actor_count": len({ev.actor for ev in case.events if ev.actor}),
        "event_fields": event_fields,
        "has_summary": bool(case.summary),
        "has_metadata": bool(case.metadata),
        "schema_only_for_shared_planning": True,
    }


class PlanGenerationError(RuntimeError):
    """Raised when Meta LLM planning or instruction patching fails validation."""


class _PlannerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    specialists: list[SpecialistSpec] = Field(min_length=2)


class DecisionPoolPlanner(BaseMetaAgent):
    """Design a pool of narrow noul/choice Decision specialists without peeking at gold."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        max_tokens: int = 16000,
        timeout: int = 120,
        retries: int = 2,
        *,
        max_specialists: int = 24,
        specialist_count: int | None = None,
        model_override: Any = None,
    ) -> None:
        if max_specialists < 2:
            raise ValueError("max_specialists must be at least 2")
        if specialist_count is not None and not 2 <= specialist_count <= max_specialists:
            raise ValueError(f"specialist_count must be in [2, {max_specialists}]")
        self.max_specialists = max_specialists
        self.specialist_count = specialist_count
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            retries=retries,
            model_override=model_override,
        )

    def _get_system_prompt(self) -> str:
        return load_prompt("PLANNER.MD", prompt_version=PLANNER_PROMPT_VERSION)

    def _get_output_type(self) -> type[_PlannerOutput]:
        return _PlannerOutput

    @property
    def last_usage(self) -> RunUsage | None:
        return self._usage

    async def create_contract(
        self,
        case: EvaluationCase,
        adapted_plan: AdaptedSchemaPlan,
        *,
        taxonomy: str = "",
        planning_mode: Literal["shared", "hybrid", "per_trace", "direct"] = "shared",
        specialist_count: int | None = None,
        execution_policy: dict[str, Any] | None = None,
    ) -> DecisionPoolContract:
        """Create and validate a tamper-evident DecisionPoolContract."""
        if planning_mode == "direct":
            return direct_decision_contract(adapted_plan, execution_policy=execution_policy)

        count = specialist_count if specialist_count is not None else self.specialist_count
        if count is not None and not 2 <= count <= self.max_specialists:
            raise PlanGenerationError(f"specialist_count must be in [2, {self.max_specialists}]")

        self._usage = None
        case_view = (
            _shared_case_schema_view(case)
            if planning_mode in {"shared", "hybrid"}
            else _planner_case_view(case)
        )

        payload = {
            "prompt_version": PLANNER_PROMPT_VERSION,
            "planning_mode": planning_mode,
            "taxonomy": taxonomy,
            "targets": [t.model_dump(mode="json") for t in adapted_plan.targets],
            "case": case_view,
            "max_specialists": self.max_specialists,
            **({"exact_specialist_count": count} if count is not None else {}),
        }

        base_prompt = json.dumps(payload, ensure_ascii=False)
        count_hint = (
            f"exact_specialist_count={count}"
            if count is not None
            else f"between 2 and {self.max_specialists}"
        )
        first_error: str | None = None
        for attempt in range(2):
            prompt = (
                base_prompt
                if attempt == 0
                else (
                    f"{base_prompt}\n\n"
                    f"Your previous specialist pool was rejected: {first_error}\n"
                    f"Return a valid _PlannerOutput with {count_hint} unique uppercase "
                    "specialists matching all constraints."
                )
            )
            try:
                raw_plan = _PlannerOutput.model_validate(await self._run_agent(prompt))
            except Exception as exc:
                raise PlanGenerationError(f"MetaAgent pool planning failed: {exc}") from exc

            try:
                specialists = raw_plan.specialists
                if count is not None and len(specialists) != count:
                    raise ValueError(f"Expected {count} specialists, got {len(specialists)}")
                if len(specialists) > self.max_specialists:
                    raise ValueError(
                        f"Generated {len(specialists)} specialists, "
                        f"limit is {self.max_specialists}"
                    )
                if adapted_plan.targets and not any(
                    spec.question_kind == "choice" and spec.target_id is not None
                    for spec in specialists
                ):
                    raise ValueError(
                        "At least one specialist must use question_kind='choice' "
                        "with a declared target_id"
                    )
                return DecisionPoolContract(
                    planning_mode=planning_mode,
                    specialists=specialists,
                    targets=adapted_plan.targets,
                    output_schema=adapted_plan.original_schema,
                    adapted_schema=adapted_plan.adapted_schema,
                    omitted_fields=adapted_plan.omitted_fields,
                    execution_policy=execution_policy or {},
                )
            except ValueError as exc:
                if attempt == 0:
                    first_error = str(exc)
                    continue
                raise PlanGenerationError(f"Invalid generated pool contract: {exc}") from exc
        raise AssertionError("Unreachable")


class TraceInstructionAdapter(BaseMetaAgent):
    """Supply trace-specific instruction clarifications for a frozen DecisionPoolContract."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        max_tokens: int = 8192,
        timeout: int = 120,
        retries: int = 1,
        *,
        model_override: Any = None,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            retries=retries,
            model_override=model_override,
        )

    def _get_system_prompt(self) -> str:
        return load_prompt("ADAPTER.MD", prompt_version=ADAPTER_PROMPT_VERSION)

    def _get_output_type(self) -> type[TraceInstructionPatch]:
        return TraceInstructionPatch

    @property
    def last_usage(self) -> RunUsage | None:
        return self._usage

    async def adapt_for_trace(
        self,
        contract: DecisionPoolContract,
        case: EvaluationCase,
    ) -> tuple[DecisionPoolContract, TraceInstructionPatch]:
        """Apply trace clarifications with at most one bounded structural repair."""
        contract.verify()
        self._usage = None
        allowed_slots = sorted(instruction_slots(contract))
        case_view = _planner_case_view(case)

        prompt_payload = {
            "prompt_version": ADAPTER_PROMPT_VERSION,
            "contract_hash": contract.contract_hash,
            "allowed_slots": allowed_slots,
            "specialists": [
                {
                    "name": spec.name,
                    "question_kind": spec.question_kind,
                    "question": spec.question,
                }
                for spec in contract.specialists
            ],
            "case": case_view,
        }
        base_prompt = json.dumps(prompt_payload, ensure_ascii=False)

        first_error: str | None = None
        for attempt in range(2):
            prompt = (
                base_prompt
                if attempt == 0
                else (
                    f"{base_prompt}\n\nYour previous patch was rejected: {first_error}\n"
                    "Return a valid TraceInstructionPatch using exact "
                    f"contract_hash={contract.contract_hash!r} "
                    f"and keys only from {allowed_slots}."
                )
            )
            try:
                patch = TraceInstructionPatch.model_validate(await self._run_agent(prompt))
                patched = apply_instruction_patch(contract, patch)
                return patched, patch
            except Exception as exc:
                if attempt == 0:
                    first_error = str(exc)
                    continue
                raise PlanGenerationError(
                    f"Trace instruction patch invalid after one repair attempt: {exc}"
                ) from exc
        raise AssertionError("Unreachable")


def direct_decision_contract(
    adapted_plan: AdaptedSchemaPlan,
    *,
    execution_policy: dict[str, Any] | None = None,
) -> DecisionPoolContract:
    """Zero-specialist contract for direct Decision aggregation baseline."""
    return DecisionPoolContract(
        planning_mode="direct",
        specialists=[],
        targets=adapted_plan.targets,
        output_schema=adapted_plan.original_schema,
        adapted_schema=adapted_plan.adapted_schema,
        omitted_fields=adapted_plan.omitted_fields,
        execution_policy=execution_policy or {},
    )
