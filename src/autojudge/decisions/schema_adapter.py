"""Adapt JSON Schemas or EvaluationSpecs into typed targets and assemble verdicts."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field

from .contracts import EvaluationCase, EvaluationSpec, Option, TargetSpec

_ASSESSMENT_RE = re.compile(
    r"(?:^|_)(?:verdict|correct|outcome|status|decision|answer)(?:_|$)", re.I
)
_IDENTITY_RE = re.compile(
    r"(?:^|_)(?:id|identifier|locator|name|location|agent|step|actor)(?:_|$)", re.I
)
_STEP_FIELD_RE = re.compile(
    r"(?:^|_)(?:step|event|event_id|mistake_step|culprit_step|step_index)(?:_|$)", re.I
)
_AGENT_FIELD_RE = re.compile(r"(?:^|_)(?:agent|actor|mistake_agent|culprit_agent)(?:_|$)", re.I)
_EVENT_ARRAY_RE = re.compile(r"(?:^|_)(?:evidence|steps|events|spans|error_spans)(?:_|$)", re.I)


class SchemaAdaptationError(ValueError):
    """Raised when an output schema cannot be satisfied by the Decision aggregator."""


@dataclass(frozen=True)
class Candidate:
    """A stable verdict candidate and its generated Decisions choice key."""

    key: str
    id: str
    description: str
    actor: str | None = None
    index: int | None = None
    source_step: int | None = None
    source_id: str | None = None

    def selected_data(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "actor": self.actor,
            "index": self.index,
            "source_step": self.source_step,
            "source_id": self.source_id,
        }


def candidates_for(case: EvaluationCase, target: TargetSpec) -> list[Candidate]:
    """Derive the deterministic choice set from case evidence and TargetSpec."""
    values: list[Candidate] = []
    if target.source == "events":
        for event in case.events:
            actor = event.actor or event.role or "unknown"
            values.append(
                Candidate(
                    key=f"c_{len(values) + 1}",
                    id=event.id,
                    description=f"Event {event.index} by {actor} (event id: {event.id})",
                    actor=event.actor,
                    index=event.index,
                    source_step=event.source_step,
                    source_id=event.source_id,
                )
            )
    elif target.source == "actors":
        for actor in dict.fromkeys(event.actor for event in case.events if event.actor):
            values.append(
                Candidate(
                    key=f"c_{len(values) + 1}",
                    id=actor,
                    description=f"Actor {actor}",
                    actor=actor,
                )
            )
    elif target.source == "options":
        for option in target.options:
            values.append(
                Candidate(
                    key=f"c_{len(values) + 1}",
                    id=option.id,
                    description=option.description,
                )
            )
    elif target.source == "actor_options":
        for actor in dict.fromkeys(event.actor for event in case.events if event.actor):
            for option in target.options:
                values.append(
                    Candidate(
                        key=f"c_{len(values) + 1}",
                        id=f"{actor}::{option.id}",
                        description=f"Actor {actor} | {option.id}: {option.description}",
                        actor=actor,
                    )
                )
    return values


class FieldBinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_name: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    projection: Literal["id", "actor", "index", "source_step", "bool", "int", "list_id"] = "id"


class AdaptedSchemaPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_schema: dict[str, Any] | None = None
    adapted_schema: dict[str, Any] | None = None
    targets: list[TargetSpec] = Field(min_length=1)
    bindings: list[FieldBinding] = Field(default_factory=list)
    omitted_fields: dict[str, str] = Field(default_factory=dict)
    aggregator_backend: Literal["decisions", "chat"]


def _parse_schema(output_schema: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(output_schema, str):
        try:
            parsed = json.loads(output_schema)
        except json.JSONDecodeError as exc:
            raise SchemaAdaptationError(f"Output schema is not valid JSON: {exc}") from exc
    elif isinstance(output_schema, dict):
        parsed = copy.deepcopy(output_schema)
    else:
        raise SchemaAdaptationError("Output schema must be a JSON string or dict")

    if not isinstance(parsed, dict) or parsed.get("type") != "object":
        raise SchemaAdaptationError("Output schema must be an object JSON Schema")
    properties = parsed.get("properties")
    if not isinstance(properties, dict) or not properties:
        raise SchemaAdaptationError("Output schema must define non-empty properties")
    Draft202012Validator.check_schema(parsed)
    return parsed


def adapt_output_schema(
    output_schema: str | dict[str, Any],
    *,
    aggregator_backend: Literal["decisions", "chat"],
    objective: str = "",
    taxonomy: str = "",
) -> AdaptedSchemaPlan:
    """Compile a JSON Schema into Decision targets, bindings, and omitted free-text fields."""
    original = _parse_schema(output_schema)
    properties: dict[str, dict[str, Any]] = original["properties"]
    adapted = copy.deepcopy(original)

    step_fields = [
        name
        for name, prop in properties.items()
        if _STEP_FIELD_RE.search(name)
        and prop.get("type") in {"integer", "string"}
        and "enum" not in prop
    ]
    agent_fields = [
        name
        for name, prop in properties.items()
        if _AGENT_FIELD_RE.search(name) and prop.get("type") == "string" and "enum" not in prop
    ]

    targets: list[TargetSpec] = []
    bindings: list[FieldBinding] = []
    omitted: dict[str, str] = {}

    origin_target_id: str | None = None
    if step_fields:
        origin_target_id = "origin_event"
        question = objective or "Which event contains the decisive mistake or key finding?"
        if taxonomy:
            question = f"{question} Criteria: {taxonomy}"
        targets.append(
            TargetSpec(
                id=origin_target_id,
                question=question,
                source="events",
                cardinality="one",
                allow_none=False,
            )
        )
        for sf in step_fields:
            proj: Literal["index", "id"] = (
                "index" if properties[sf].get("type") == "integer" else "id"
            )
            bindings.append(
                FieldBinding(field_name=sf, target_id=origin_target_id, projection=proj)
            )
        for af in agent_fields:
            bindings.append(
                FieldBinding(field_name=af, target_id=origin_target_id, projection="actor")
            )

    handled = set(step_fields) | (set(agent_fields) if origin_target_id else set())

    for name, prop in properties.items():
        if name in handled:
            continue
        desc = str(prop.get("description") or "").strip()
        ftype = prop.get("type")

        if ftype == "boolean":
            targets.append(
                TargetSpec(
                    id=name,
                    question=desc or f"Should {name} be true or false?",
                    source="options",
                    cardinality="one",
                    options=[
                        Option(id="true", description=f"{name} = true"),
                        Option(id="false", description=f"{name} = false"),
                    ],
                )
            )
            bindings.append(FieldBinding(field_name=name, target_id=name, projection="bool"))
        elif "enum" in prop and isinstance(prop["enum"], list) and prop["enum"]:
            options = [Option(id=str(val), description=f"{name}: {val}") for val in prop["enum"]]
            targets.append(
                TargetSpec(
                    id=name,
                    question=desc or f"Select the value for {name}.",
                    source="options",
                    cardinality="one",
                    options=options,
                )
            )
            proj_kind: Literal["int", "id"] = "int" if ftype == "integer" else "id"
            bindings.append(FieldBinding(field_name=name, target_id=name, projection=proj_kind))
        elif name in agent_fields:
            targets.append(
                TargetSpec(
                    id=name,
                    question=desc or f"Which actor is responsible for {name}?",
                    source="actors",
                    cardinality="one",
                )
            )
            bindings.append(FieldBinding(field_name=name, target_id=name, projection="actor"))
        elif ftype == "array":
            items = prop.get("items") or {}
            if isinstance(items, dict) and isinstance(items.get("enum"), list) and items["enum"]:
                targets.append(
                    TargetSpec(
                        id=name,
                        question=desc or f"Select all applicable values for {name}.",
                        source="options",
                        cardinality="many",
                        allow_none=True,
                        options=[
                            Option(id=str(v), description=f"{name}: {v}") for v in items["enum"]
                        ],
                    )
                )
                bindings.append(FieldBinding(field_name=name, target_id=name, projection="list_id"))
            elif _EVENT_ARRAY_RE.search(name):
                targets.append(
                    TargetSpec(
                        id=name,
                        question=desc or f"Which events provide evidence for {name}?",
                        source="events",
                        cardinality="many",
                        allow_none=True,
                    )
                )
                bindings.append(FieldBinding(field_name=name, target_id=name, projection="list_id"))
            elif aggregator_backend == "decisions":
                if _ASSESSMENT_RE.search(name) or _IDENTITY_RE.search(name):
                    raise SchemaAdaptationError(
                        f"Protected field {name!r} of type array cannot be adapted; "
                        "use aggregator_backend='chat'"
                    )
                omitted[name] = "Unbounded array generation is unsupported by decision aggregator"
        elif ftype == "string":
            is_protected = bool(
                _ASSESSMENT_RE.search(name)
                or _IDENTITY_RE.search(name)
                or re.search(r"\b(copy|copied|identifier|locator)\b", desc, re.I)
            )
            if aggregator_backend == "decisions":
                if is_protected:
                    raise SchemaAdaptationError(
                        f"Protected field {name!r} is an unbounded string without enum; "
                        "add an enum or use aggregator_backend='chat'"
                    )
                omitted[name] = "Free-text generation is unsupported by decision aggregator"
        elif aggregator_backend == "decisions":
            raise SchemaAdaptationError(
                f"Field {name!r} (type={ftype!r}) is unsupported by decision aggregator; "
                "use aggregator_backend='chat'"
            )

    if aggregator_backend == "decisions":
        if not targets:
            raise SchemaAdaptationError(
                "Output schema has no decision-compatible fields; use aggregator_backend='chat'"
            )
        for field_name in omitted:
            adapted["properties"].pop(field_name, None)
            if isinstance(adapted.get("required"), list):
                adapted["required"] = [r for r in adapted["required"] if r != field_name]
    elif not targets:
        # Chat aggregators still accept narrow diagnostic specialists targeting overall outcome.
        targets.append(
            TargetSpec(
                id="overall_assessment",
                question=objective or "Assess whether the trace satisfies the task criteria.",
                source="options",
                cardinality="one",
                options=[
                    Option(id="pass", description="Criteria satisfied"),
                    Option(id="fail", description="Criteria violated"),
                ],
            )
        )

    return AdaptedSchemaPlan(
        original_schema=original,
        adapted_schema=adapted,
        targets=targets,
        bindings=bindings,
        omitted_fields=omitted,
        aggregator_backend=aggregator_backend,
    )


def adapt_evaluation_spec(
    spec: EvaluationSpec,
    *,
    aggregator_backend: Literal["decisions", "chat"],
) -> AdaptedSchemaPlan:
    """Wrap an explicit benchmark EvaluationSpec into an AdaptedSchemaPlan."""
    bindings = [
        FieldBinding(
            field_name=target.id,
            target_id=target.id,
            projection="list_id" if target.cardinality == "many" else "id",
        )
        for target in spec.targets
    ]
    return AdaptedSchemaPlan(
        original_schema=None,
        adapted_schema=None,
        targets=list(spec.targets),
        bindings=bindings,
        omitted_fields={},
        aggregator_backend=aggregator_backend,
    )


def assemble_verdict(
    target_answers: dict[str, dict[str, Any]], adapted_plan: AdaptedSchemaPlan
) -> dict[str, Any]:
    """Project target answers into a JSON verdict and validate against adapted_schema."""
    targets_by_id = {t.id: t for t in adapted_plan.targets}
    verdict: dict[str, Any] = {}
    for binding in adapted_plan.bindings:
        answer = target_answers.get(binding.target_id)
        if answer is None:
            raise ValueError(f"Missing answer for target {binding.target_id!r}")
        status = answer.get("status")
        selected = answer.get("selected") or []
        if status == "error":
            raise ValueError(
                f"Target {binding.target_id!r} failed: {answer.get('error') or 'unknown error'}"
            )
        if binding.projection == "list_id":
            verdict[binding.field_name] = (
                [] if status == "none" else [item["id"] for item in selected]
            )
            continue
        target_spec = targets_by_id.get(binding.target_id)
        if status == "none" and target_spec is not None and target_spec.allow_none:
            verdict[binding.field_name] = None
            continue
        if status == "none" or not selected:
            raise ValueError(f"Mandatory field {binding.field_name!r} received no selection")
        chosen = selected[0]
        if binding.projection == "bool":
            verdict[binding.field_name] = chosen["id"] == "true"
        elif binding.projection == "int":
            verdict[binding.field_name] = int(chosen["id"])
        elif binding.projection == "actor":
            if not chosen.get("actor"):
                raise ValueError(f"Chosen candidate for {binding.field_name!r} has no actor")
            verdict[binding.field_name] = chosen["actor"]
        elif binding.projection == "index":
            verdict[binding.field_name] = int(chosen["index"])
        elif binding.projection == "source_step":
            verdict[binding.field_name] = int(chosen["source_step"])
        else:
            verdict[binding.field_name] = chosen["id"]

    if adapted_plan.adapted_schema is not None:
        Draft202012Validator(adapted_plan.adapted_schema).validate(verdict)
    return verdict
