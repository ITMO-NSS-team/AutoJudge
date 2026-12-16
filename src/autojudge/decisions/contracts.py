"""Versioned input, schema, planning, and finding contracts for Decision models."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NONE_OPTION_ID = "none"
REJECT_CHOICE = "__reject__"
FINAL_AGGREGATOR = "FINAL_AGGREGATOR"
MAX_PATCH_ADDITION_CHARS = 12_000
OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
DEFAULT_DECISIONS_MODEL = "typesafe/jev-1.14"
DEFAULT_DECISIONS_CHAT_MODEL = "deepseek/deepseek-v4.1-flash"
DEFAULT_PLANNING_MODE: Literal["shared", "hybrid", "per_trace", "direct"] = "shared"
DEFAULT_AGGREGATOR_BACKEND: Literal["decisions", "chat"] = "chat"
DEFAULT_SPECIALIST_COUNT = 8


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class EvidenceEvent(_StrictModel):
    """One event in normalized order; source_step keeps the original 0-based index."""

    id: str = Field(min_length=1)
    index: int = Field(ge=1)
    actor: str | None = None
    role: str | None = None
    content: Any
    source_step: int | None = Field(default=None, ge=0)
    source_id: str | None = None


class EvaluationCase(_StrictModel):
    """Evidence visible to the judge. Reference labels are stored separately."""

    version: Literal[1] = 1
    case_id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    events: list[EvidenceEvent] = Field(min_length=1)
    summary: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_events(self) -> EvaluationCase:
        seen: set[str] = set()
        for expected_index, event in enumerate(self.events, start=1):
            if event.id in seen:
                raise ValueError(f"Duplicate event id: {event.id}")
            seen.add(event.id)
            if event.index != expected_index:
                raise ValueError(
                    f"Event {event.id} has index {event.index}; expected {expected_index}"
                )
        return self


class ReferenceCase(_StrictModel):
    """Gold labels kept out of judge and planner inputs."""

    case_id: str = Field(min_length=1)
    labels: dict[str, Any] = Field(min_length=1)


class Option(_StrictModel):
    id: str = Field(min_length=1)
    description: str = Field(min_length=1)


class TargetSpec(_StrictModel):
    """A verdict target field and the source of its allowed alternatives."""

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    source: Literal["events", "actors", "options", "actor_options"]
    cardinality: Literal["one", "many"] = "one"
    options: list[Option] = Field(default_factory=list)
    allow_none: bool = False
    none_label: str = Field(default="None of the above", min_length=1)

    @model_validator(mode="after")
    def validate_options(self) -> TargetSpec:
        option_ids = [option.id for option in self.options]
        if len(option_ids) != len(set(option_ids)):
            raise ValueError(f"Target {self.id} has duplicate option ids")
        if self.source in {"options", "actor_options"} and not self.options:
            raise ValueError(f"Target {self.id} requires options")
        if self.source not in {"options", "actor_options"} and self.options:
            raise ValueError(f"Target {self.id} derives options from {self.source}")
        if self.allow_none and NONE_OPTION_ID in option_ids:
            raise ValueError(f"Target {self.id} reserves option id {NONE_OPTION_ID}")
        return self


class MetricSpec(_StrictModel):
    """How a target is projected and compared with a held-out reference label."""

    id: str = Field(min_length=1)
    target: str = Field(min_length=1)
    kind: Literal["exact", "binary_f1", "binary_precision", "set_f1", "mae"] = "exact"
    projection: Literal["id", "actor", "index", "source_step"] = "id"
    label: str = Field(min_length=1)
    positive_id: str | None = None
    failure_penalty: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_kind_fields(self) -> MetricSpec:
        if self.kind in {"binary_f1", "binary_precision"}:
            if not self.positive_id:
                raise ValueError(f"Metric {self.id} requires positive_id for {self.kind}")
        elif self.positive_id is not None:
            raise ValueError(f"Metric {self.id} uses positive_id only with binary metrics")
        if self.kind == "mae":
            if self.failure_penalty is None:
                raise ValueError(f"Metric {self.id} requires failure_penalty for mae")
        elif self.failure_penalty is not None:
            raise ValueError(f"Metric {self.id} uses failure_penalty only with mae")
        return self


class EvaluationSpec(_StrictModel):
    """Benchmark-specific rubric and scoring, independent of raw trace format."""

    version: Literal[1] = 1
    benchmark_id: str = Field(min_length=1)
    taxonomy: str
    targets: list[TargetSpec] = Field(min_length=1)
    metrics: list[MetricSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_references(self) -> EvaluationSpec:
        targets_by_id = {target.id: target for target in self.targets}
        if len(targets_by_id) != len(self.targets):
            raise ValueError("Target ids must be unique")
        metric_ids = {metric.id for metric in self.metrics}
        if len(metric_ids) != len(self.metrics):
            raise ValueError("Metric ids must be unique")
        for metric in self.metrics:
            target = targets_by_id.get(metric.target)
            if target is None:
                raise ValueError(f"Metric {metric.id} references unknown target {metric.target}")
            if metric.projection in {"actor", "index", "source_step"} and target.source != "events":
                raise ValueError(
                    f"Metric {metric.id} projects event fields from non-event target {target.id}"
                )
            if metric.kind in {"binary_f1", "binary_precision"}:
                if target.source != "options" or target.cardinality != "one":
                    raise ValueError(f"Metric {metric.id} needs one static option target")
                valid_ids = {option.id for option in target.options}
                if target.allow_none:
                    valid_ids.add(NONE_OPTION_ID)
                if metric.positive_id not in valid_ids:
                    raise ValueError(f"Metric {metric.id} has unknown positive_id")
                if metric.projection != "id":
                    raise ValueError(f"Metric {metric.id} needs id projection")
            if metric.kind == "set_f1" and target.cardinality != "many":
                raise ValueError(f"Metric {metric.id} needs a many-cardinality target")
            if metric.kind == "mae" and target.cardinality != "one":
                raise ValueError(f"Metric {metric.id} needs a one-cardinality target")
        unscored = set(targets_by_id) - {metric.target for metric in self.metrics}
        if unscored:
            raise ValueError(
                f"Every evaluation target needs a metric; unscored targets: {sorted(unscored)}"
            )
        return self


class SpecialistSpec(_StrictModel):
    """One narrow Decision specialist in a judge pool."""

    name: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")
    question: str = Field(min_length=1, max_length=2000)
    question_kind: Literal["noul", "choice"] = "noul"
    target_id: str | None = None
    criteria: dict[str, str] | None = None
    refine_on_positive: bool = False

    @model_validator(mode="after")
    def validate_specialist(self) -> SpecialistSpec:
        if self.name == FINAL_AGGREGATOR:
            raise ValueError(f"Specialist name cannot be {FINAL_AGGREGATOR}")
        if self.question_kind == "noul":
            if self.criteria is not None:
                raise ValueError(f"noul specialist {self.name} must not define criteria")
        else:
            if self.refine_on_positive:
                raise ValueError(f"choice specialist {self.name} cannot enable refine_on_positive")
            if self.target_id is None and self.criteria is None:
                raise ValueError(f"choice specialist {self.name} requires target_id or criteria")
            if self.target_id is not None and self.criteria is not None:
                raise ValueError(
                    f"choice specialist {self.name} cannot combine target_id with static criteria"
                )
            if self.criteria is not None and not 2 <= len(self.criteria) <= 255:
                raise ValueError(
                    f"choice specialist {self.name} criteria must have between 2 and 255 options"
                )
        return self


class DecisionPoolContract(_StrictModel):
    """Tamper-evident pool definition shared across traces or adapted per trace."""

    version: Literal[1] = 1
    planning_mode: Literal["shared", "hybrid", "per_trace", "direct"]
    specialists: list[SpecialistSpec] = Field(default_factory=list)
    targets: list[TargetSpec] = Field(min_length=1)
    output_schema: dict[str, Any] | None = None
    adapted_schema: dict[str, Any] | None = None
    omitted_fields: dict[str, str] = Field(default_factory=dict)
    execution_policy: dict[str, Any] = Field(default_factory=dict)
    contract_hash: str = ""

    def digest(self) -> str:
        payload = self.model_dump(mode="json", exclude={"contract_hash"})
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @model_validator(mode="after")
    def validate_contract(self) -> DecisionPoolContract:
        target_ids = [t.id for t in self.targets]
        if len(target_ids) != len(set(target_ids)):
            raise ValueError("Contract target IDs must be unique")
        target_set = set(target_ids)

        if self.planning_mode == "direct":
            if self.specialists:
                raise ValueError("Direct planning mode cannot contain specialists")
        elif not self.specialists:
            raise ValueError(
                f"Planning mode {self.planning_mode!r} requires at least one specialist"
            )

        names = [s.name for s in self.specialists]
        if len(names) != len(set(names)):
            raise ValueError("Specialist names in contract must be unique")

        for spec in self.specialists:
            if spec.target_id is not None and spec.target_id not in target_set:
                raise ValueError(
                    f"Specialist {spec.name} references unknown target_id {spec.target_id!r}"
                )

        expected = self.digest()
        if self.contract_hash and self.contract_hash != expected:
            raise ValueError("DecisionPoolContract hash mismatch")
        self.contract_hash = expected
        return self

    def verify(self) -> None:
        if self.digest() != self.contract_hash:
            raise ValueError("DecisionPoolContract was modified after hashing")


class TraceInstructionPatch(_StrictModel):
    """Strictly scoped per-trace question clarifications for hybrid planning."""

    contract_hash: str = Field(min_length=1)
    additions: dict[str, str] = Field(default_factory=dict, max_length=256)

    @model_validator(mode="after")
    def validate_additions(self) -> TraceInstructionPatch:
        for slot, text in self.additions.items():
            if not text.strip():
                raise ValueError(f"Instruction addition for {slot!r} must be non-blank")
            if len(text) > MAX_PATCH_ADDITION_CHARS:
                raise ValueError(
                    f"Instruction addition for {slot!r} exceeds {MAX_PATCH_ADDITION_CHARS} chars"
                )
        return self


def instruction_slots(contract: DecisionPoolContract) -> set[str]:
    return {spec.name for spec in contract.specialists}


def apply_instruction_patch(
    contract: DecisionPoolContract, patch: TraceInstructionPatch
) -> DecisionPoolContract:
    """Append verified trace-specific clarifications without changing pool structure."""
    contract.verify()
    if patch.contract_hash != contract.contract_hash:
        raise ValueError("Instruction patch contract_hash mismatch")
    allowed = instruction_slots(contract)
    unknown = [slot for slot in patch.additions if slot not in allowed]
    if unknown:
        raise ValueError(f"Unknown instruction slot(s): {unknown}")

    updated = []
    for spec in contract.specialists:
        addition = patch.additions.get(spec.name)
        if addition is not None:
            clarified = (
                spec.question
                + "\nTRACE-SPECIFIC CLARIFICATION (base criteria remain mandatory):\n"
                + addition
            )
            updated.append(spec.model_copy(update={"question": clarified}))
        else:
            updated.append(spec)

    data = contract.model_dump(mode="json", exclude={"contract_hash"})
    data["specialists"] = [s.model_dump(mode="json") for s in updated]
    return DecisionPoolContract.model_validate(data)


class SpecialistDecisionFinding(_StrictModel):
    """Structured output produced by a DecisionSpecialistNode."""

    finding_type: Literal["decision_specialist"] = "decision_specialist"
    name: str = Field(min_length=1)
    question_kind: Literal["noul", "choice"]
    target_id: str | None = None
    question: str = Field(min_length=1)
    status: Literal["ok", "none", "error"]
    selected_ids: list[str] = Field(default_factory=list)
    probabilities: dict[str, float] | None = None
    none_probability: float | None = None
    problem_probability: float | None = None
    has_problem: bool | None = None
    severity: str | None = None
    evidence_fragments: list[list[int]] = Field(default_factory=list)
    batch_id: str | None = None
    error: str | None = None
