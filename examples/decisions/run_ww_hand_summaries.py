"""Evaluate Who&When traces using the Decision-models pipeline (shared 8 Jev + chat/decisions)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import uuid
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from dotenv import load_dotenv

from autojudge.decisions import (
    DEFAULT_AGGREGATOR_BACKEND,
    DEFAULT_DECISIONS_CHAT_MODEL,
    DEFAULT_PLANNING_MODE,
    DEFAULT_SPECIALIST_COUNT,
    DecisionPoolContract,
    DecisionTransport,
    DecisionTransportConfig,
    EvaluationCase,
    EvaluationSpec,
    EvidenceEvent,
    MetricSpec,
    ReferenceCase,
    TargetSpec,
    evaluate_with_decisions,
    normalize_who_and_when_row,
    prepare_decision_contract,
    score_case_answers,
)
from autojudge.decisions.normalization import (
    _WHO_AND_WHEN_REFERENCE_KEYS,
    _embedded_reference_key,
    _extract_actor,
)
from autojudge.decisions.observability import score_langfuse_trace
from autojudge.model_connection import (
    omniroute_base_url,
    opencode_base_url,
    openrouter_base_url,
)
from autojudge.utils.langfuse_utils import (
    check_langfuse_env,
    flush_langfuse,
    langfuse_base_url,
    setup_langfuse_instrumentation,
)

DEFAULT_CLEAN_DIR = Path(
    r"C:\Users\r-ber\OneDrive\Documents\codegen-agent-eval-latest"
    r"\traces\who_and_when\hand_crafted\clean"
)
DEFAULT_RAW_DIR = Path(
    r"C:\Users\r-ber\OneDrive\Documents\codegen-agent-eval-latest"
    r"\traces\who_and_when\hand_crafted\full"
)
DEFAULT_SUMMARIES_DIR = Path(r"C:\Users\r-ber\OneDrive\Documents\summaries\WW\hand")
DEFAULT_OUTPUT_DIR = Path("results/ww-hand-clean-decisions")

WHO_AND_WHEN_SPEC = EvaluationSpec(
    benchmark_id="who_and_when",
    taxonomy=(
        "Identify the first message containing the decisive causal mistake in a failed "
        "multi-agent attempt. Distinguish the originating mistake from later reports, "
        "repetitions, and symptoms."
    ),
    targets=[
        TargetSpec(
            id="origin_event",
            question=(
                "Which message first contains the decisive mistake that caused "
                "the failed attempt?"
            ),
            source="events",
            cardinality="one",
            allow_none=False,
        )
    ],
    metrics=[
        MetricSpec(
            id="agent_accuracy",
            target="origin_event",
            kind="exact",
            projection="actor",
            label="agent",
        ),
        MetricSpec(
            id="step_accuracy",
            target="origin_event",
            kind="exact",
            projection="index",
            label="step",
        ),
    ],
)

CHAT_VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["mistake_step", "mistake_agent", "rationale"],
    "properties": {
        "mistake_step": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "1-based event index matching events[].index (1..N), NOT 0-based source_step."
            ),
        },
        "mistake_agent": {
            "type": "string",
            "description": "Exact actor name from events[mistake_step - 1].actor.",
        },
        "rationale": {
            "type": "string",
            "description": (
                "Concise 1-3 sentence explanation of why this event is the originating mistake."
            ),
        },
    },
}


CohortName = Literal["strict50", "all58", "strict", "all"]


def _split_label(clean_dir: Path | None, raw_dir: Path) -> Literal["algo", "hand"]:
    probe = f"{clean_dir or ''} {raw_dir}".lower()
    return "algo" if "algo" in probe else "hand"


@dataclass(frozen=True)
class LoadedWWCase:
    case_id: str
    summarized_case: EvaluationCase
    raw_case: EvaluationCase
    reference: ReferenceCase
    raw_sha256: str
    summary_sha256: str
    is_strict_aligned: bool = True


@dataclass(frozen=True)
class LoadedDataset:
    cohort: CohortName
    cases: list[LoadedWWCase]
    skipped_in_strict: list[dict[str, str]]
    manifest_sha256: str


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _build_relaxed_case_and_ref(row: dict[str, Any]) -> tuple[EvaluationCase, ReferenceCase]:
    history = row["history"]
    if not isinstance(history, list) or not history:
        raise ValueError("Who&When history must be a non-empty list")
    events: list[EvidenceEvent] = []
    for source_step, message in enumerate(history):
        if not isinstance(message, dict):
            raise ValueError(f"Who&When history item {source_step} must be an object")
        ref_key = _embedded_reference_key(message)
        if ref_key is not None:
            raise ValueError(
                f"Who&When history item {source_step} contains reference field {ref_key!r}"
            )
        actor, role = _extract_actor(message)
        if not actor:
            raise ValueError(f"Who&When history item {source_step} has no actor")
        source_id = message.get("id")
        events.append(
            EvidenceEvent(
                id=f"message_{source_step + 1}",
                index=source_step + 1,
                actor=actor,
                role=role,
                content=message,
                source_step=source_step,
                source_id=str(source_id) if source_id is not None else None,
            )
        )
    case_id = str(row["question_ID"]).strip()
    case = EvaluationCase(case_id=case_id, task=row["question"], events=events)
    reference = ReferenceCase(
        case_id=case_id,
        labels={
            "agent": str(row["mistake_agent"]).strip(),
            "step": int(row["mistake_step"]) + 1,
        },
    )
    return case, reference


def load_ww_hand_summarized(
    raw_dir: Path = DEFAULT_RAW_DIR,
    summaries_dir: Path = DEFAULT_SUMMARIES_DIR,
    *,
    cohort: CohortName = "strict50",
) -> LoadedDataset:
    """Load and verify step-aligned Who&When Hand traces and step-by-step summaries."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw Who&When directory not found: {raw_dir}")
    if not summaries_dir.is_dir():
        raise FileNotFoundError(f"Summaries directory not found: {summaries_dir}")

    raw_by_id: dict[str, tuple[Path, bytes, dict[str, Any]]] = {}
    for path in sorted(raw_dir.glob("*.json")):
        raw_bytes = path.read_bytes()
        row = json.loads(raw_bytes.decode("utf-8"))
        qid = str(row["question_ID"]).strip()
        raw_by_id[qid] = (path, raw_bytes, row)

    sum_by_id: dict[str, tuple[Path, bytes, dict[str, Any]]] = {}
    for path in sorted(summaries_dir.glob("*.json")):
        sum_bytes = path.read_bytes()
        srow = json.loads(sum_bytes.decode("utf-8"))
        sum_by_id[path.stem] = (path, sum_bytes, srow)

    missing_sums = sorted(set(raw_by_id) - set(sum_by_id))
    if missing_sums:
        raise ValueError(
            f"Missing summary files for {len(missing_sums)} trace(s): {missing_sums[:5]}"
        )

    loaded: list[LoadedWWCase] = []
    skipped: list[dict[str, str]] = []
    manifest_items: list[dict[str, str]] = []

    for qid in sorted(raw_by_id):
        _, raw_bytes, raw_row = raw_by_id[qid]
        _, sum_bytes, sum_row = sum_by_id[qid]
        steps_summary = sum_row.get("step_by_step_summary")
        if not isinstance(steps_summary, list) or len(steps_summary) != len(raw_row["history"]):
            raise ValueError(
                f"{qid}: summary step count does not match history length "
                f"({len(steps_summary or [])} vs {len(raw_row['history'])})"
            )

        try:
            raw_case, reference = normalize_who_and_when_row(raw_row)
            is_strict = True
        except ValueError as exc:
            if "reference field" in str(exc):
                raise
            if cohort in {"strict50", "strict"}:
                skipped.append({"case_id": qid, "reason": str(exc)})
                continue
            raw_case, reference = _build_relaxed_case_and_ref(raw_row)
            is_strict = False

        summarized_events: list[EvidenceEvent] = []
        for ev, sum_item in zip(raw_case.events, steps_summary, strict=True):
            content_sum = sum_item.get("content_summary", "")
            if _embedded_reference_key(content_sum) is not None:
                raise ValueError(f"{qid}: embedded reference field inside step summary")
            sum_id = sum_item.get("id")
            summarized_events.append(
                ev.model_copy(
                    update={
                        "content": content_sum,
                        "source_id": str(sum_id) if sum_id is not None else ev.source_id,
                    }
                )
            )
        summarized_case = raw_case.model_copy(update={"events": summarized_events})
        raw_sha = _sha256_bytes(raw_bytes)
        sum_sha = _sha256_bytes(sum_bytes)
        loaded.append(
            LoadedWWCase(
                case_id=qid,
                summarized_case=summarized_case,
                raw_case=raw_case,
                reference=reference,
                raw_sha256=raw_sha,
                summary_sha256=sum_sha,
                is_strict_aligned=is_strict,
            )
        )
        manifest_items.append({"case_id": qid, "raw_sha256": raw_sha, "summary_sha256": sum_sha})

    if not loaded:
        raise ValueError("No Who&When Hand traces matched selection criteria")

    manifest_blob = json.dumps(
        {"cohort": cohort, "items": manifest_items}, sort_keys=True, separators=(",", ":")
    )
    return LoadedDataset(
        cohort=cohort,
        cases=loaded,
        skipped_in_strict=skipped,
        manifest_sha256=_sha256_bytes(manifest_blob.encode("utf-8")),
    )


def load_ww_hand_clean(
    clean_dir: Path,
    raw_dir: Path | None = None,
    *,
    cohort: CohortName = "all58",
) -> LoadedDataset:
    """Load clean Who&When traces strictly from clean_dir, with gold labels isolated in raw_dir."""
    resolved_raw = raw_dir or (clean_dir.parent / "full")
    if not clean_dir.is_dir():
        raise FileNotFoundError(f"Clean Who&When directory not found: {clean_dir}")
    if not resolved_raw.is_dir():
        raise FileNotFoundError(f"Raw Who&When directory not found: {resolved_raw}")

    clean_files = sorted(clean_dir.glob("*.json"))
    if not clean_files:
        raise ValueError(f"No JSON traces found in clean directory: {clean_dir}")

    loaded: list[LoadedWWCase] = []
    skipped: list[dict[str, str]] = []
    manifest_items: list[dict[str, str]] = []

    for clean_path in clean_files:
        raw_path = resolved_raw / clean_path.name
        if not raw_path.is_file():
            raise FileNotFoundError(
                f"Matching full trace not found for {clean_path.name}: {raw_path}"
            )

        clean_bytes = clean_path.read_bytes()
        raw_bytes = raw_path.read_bytes()
        clean_row = json.loads(clean_bytes.decode("utf-8"))
        raw_row = json.loads(raw_bytes.decode("utf-8"))

        bad_top = sorted(set(clean_row) & _WHO_AND_WHEN_REFERENCE_KEYS)
        if bad_top:
            raise ValueError(
                f"{clean_path.name}: clean trace contains reference field {bad_top[0]!r}"
            )
        ref_key = _embedded_reference_key(clean_row)
        if ref_key is not None:
            raise ValueError(
                f"{clean_path.name}: clean trace contains reference field {ref_key!r}"
            )

        qid = str(raw_row["question_ID"]).strip()
        if clean_row.get("trace_id") != raw_row.get("trace_id"):
            raise ValueError(
                f"{qid}: trace_id mismatch between clean ({clean_row.get('trace_id')!r}) "
                f"and full ({raw_row.get('trace_id')!r})"
            )

        clean_history = clean_row.get("history")
        raw_history = raw_row.get("history")
        if not isinstance(clean_history, list) or not clean_history:
            raise ValueError(f"{qid}: clean history must be a non-empty list")
        if not isinstance(raw_history, list) or len(clean_history) != len(raw_history):
            raise ValueError(
                f"{qid}: clean history count does not match full history "
                f"({len(clean_history)} vs {len(raw_history or [])})"
            )

        clean_events: list[EvidenceEvent] = []
        for idx, (c_msg, r_msg) in enumerate(zip(clean_history, raw_history, strict=True)):
            if not isinstance(c_msg, dict) or not isinstance(r_msg, dict):
                raise ValueError(f"{qid}: history item {idx} must be an object")
            c_actor, c_role = _extract_actor(c_msg)
            r_actor, _ = _extract_actor(r_msg)
            if not c_actor:
                raise ValueError(f"{qid}: clean history item {idx} has no actor")
            if c_actor != r_actor or c_msg.get("content") != r_msg.get("content"):
                raise ValueError(
                    f"{qid}: clean history step {idx} does not match full history"
                )
            source_id = c_msg.get("id")
            clean_events.append(
                EvidenceEvent(
                    id=f"message_{idx + 1}",
                    index=idx + 1,
                    actor=c_actor,
                    role=c_role,
                    content=c_msg.get("content", ""),
                    source_step=idx,
                    source_id=str(source_id) if source_id is not None else None,
                )
            )

        try:
            _, reference = normalize_who_and_when_row(raw_row)
            is_strict = True
        except ValueError as exc:
            if "reference field" in str(exc):
                raise
            if cohort in {"strict50", "strict"}:
                skipped.append({"case_id": qid, "reason": str(exc)})
                continue
            _, reference = _build_relaxed_case_and_ref(raw_row)
            is_strict = False

        clean_case = EvaluationCase(
            case_id=qid,
            task=str(clean_row["question"]),
            events=clean_events,
        )
        raw_sha = _sha256_bytes(raw_bytes)
        clean_sha = _sha256_bytes(clean_bytes)
        loaded.append(
            LoadedWWCase(
                case_id=qid,
                summarized_case=clean_case,
                raw_case=clean_case,
                reference=reference,
                raw_sha256=raw_sha,
                summary_sha256=clean_sha,
                is_strict_aligned=is_strict,
            )
        )
        manifest_items.append({"case_id": qid, "raw_sha256": raw_sha, "clean_sha256": clean_sha})

    if not loaded:
        raise ValueError("No clean Who&When Hand traces matched selection criteria")

    loaded.sort(key=lambda item: item.case_id)
    manifest_items.sort(key=lambda item: item["case_id"])
    manifest_blob = json.dumps(
        {"cohort": cohort, "items": manifest_items}, sort_keys=True, separators=(",", ":")
    )
    return LoadedDataset(
        cohort=cohort,
        cases=loaded,
        skipped_in_strict=skipped,
        manifest_sha256=_sha256_bytes(manifest_blob.encode("utf-8")),
    )


def _env_readiness(
    *, planning_mode: str, aggregator: str
) -> tuple[DecisionTransportConfig | None, dict[str, Any]]:
    """Inspect endpoint & key presence without ever returning secret values."""
    needs_chat = planning_mode != "direct" or aggregator == "chat"
    opencode_url = opencode_base_url()
    omni_url = omniroute_base_url()
    openrouter_url = openrouter_base_url()
    if opencode_url:
        chat_gateway = "opencode_go"
        chat_key_set = bool((os.getenv("OPENCODE_API_KEY") or "").strip())
        chat_key_var = "OPENCODE_API_KEY"
    elif omni_url:
        chat_gateway = "omniroute"
        chat_key_set = bool((os.getenv("OMNIROUTE_API_KEY") or "").strip())
        chat_key_var = "OMNIROUTE_API_KEY"
    else:
        chat_gateway = f"custom:{openrouter_url}" if openrouter_url else "openrouter"
        chat_key_set = bool((os.getenv("OPENROUTER_API_KEY") or "").strip())
        chat_key_var = "OPENROUTER_API_KEY"

    chat_model = (
        (os.getenv("OPENCODE_MODEL") or "").strip()
        or (os.getenv("DEFAULT_META_MODEL") or "").strip()
        or DEFAULT_DECISIONS_CHAT_MODEL
    )

    decisions_cfg: DecisionTransportConfig | None = None
    decisions_error: str | None = None
    try:
        decisions_cfg = DecisionTransportConfig.from_env()
    except Exception as exc:
        decisions_error = str(exc)

    decisions_key_set = bool(decisions_cfg and decisions_cfg.api_key)
    missing: list[str] = []
    if decisions_error:
        missing.append(decisions_error)
    if needs_chat and not chat_key_set:
        missing.append(f"{chat_key_var} (needed for MetaAgent/Chat)")

    info = {
        "decisions_endpoint": decisions_cfg.endpoint if decisions_cfg else None,
        "decisions_model": decisions_cfg.model if decisions_cfg else None,
        "decisions_api_key_configured": decisions_key_set,
        "chat_gateway": chat_gateway,
        "chat_model": chat_model,
        "chat_api_key_configured": chat_key_set,
        "langfuse_enabled": check_langfuse_env(),
        "langfuse_base_url": langfuse_base_url() or None,
        "ready_for_live_run": not missing,
        "missing": missing,
    }
    return decisions_cfg, info


def _score_chat_verdict(
    verdict: dict[str, Any], case: EvaluationCase, reference: ReferenceCase
) -> dict[str, dict[str, Any]]:
    raw_step = verdict.get("mistake_step")
    raw_agent = str(verdict.get("mistake_agent") or "").strip()
    truth_agent = str(reference.labels["agent"])
    truth_step = int(reference.labels["step"])
    valid_step = isinstance(raw_step, int) and 1 <= raw_step <= len(case.events)
    step_val = float(valid_step and raw_step == truth_step)
    agent_val = float(bool(raw_agent) and raw_agent == truth_agent)
    return {
        "agent_accuracy": {
            "kind": "exact",
            "valid": bool(raw_agent),
            "prediction": raw_agent or None,
            "truth": truth_agent,
            "value": agent_val,
            "error": None if raw_agent else "missing mistake_agent",
        },
        "step_accuracy": {
            "kind": "exact",
            "valid": valid_step,
            "prediction": raw_step if valid_step else None,
            "truth": truth_step,
            "value": step_val,
            "error": None if valid_step else f"invalid mistake_step {raw_step!r}",
        },
    }


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))
    return ordered[idx]


def _compute_subset_metrics(
    cases: list[LoadedWWCase],
    by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    n_total = len(cases)
    completed = sum(1 for c in cases if by_id.get(c.case_id, {}).get("status") == "ok")
    failed = n_total - completed

    agent_hits = 0
    agent_ci_hits = 0
    step_hits = 0
    joint_hits = 0
    latencies: list[float] = []
    batches = 0
    chat_calls = 0
    recorded_cost = 0.0
    cost_complete = True
    traced = 0
    retrieval_triggered = 0
    retrieval_steps_total = 0

    for item in cases:
        rec = by_id.get(item.case_id)
        if not rec or rec.get("status") != "ok":
            if rec and rec.get("cost_summary"):
                cs = rec["cost_summary"]
                recorded_cost += float(cs.get("recorded_cost_usd") or 0.0)
                cost_complete = cost_complete and bool(cs.get("cost_complete", False))
            else:
                cost_complete = False
            continue

        if rec.get("langfuse_trace_id"):
            traced += 1

        retrieval = rec.get("retrieval")
        if isinstance(retrieval, dict):
            if retrieval.get("triggered"):
                retrieval_triggered += 1
            retrieval_steps_total += len(retrieval.get("steps_read") or [])

        scores = rec["scores"]
        a_ok = scores["agent_accuracy"]["value"] == 1.0
        s_ok = scores["step_accuracy"]["value"] == 1.0
        pred_agent = str(scores["agent_accuracy"].get("prediction") or "")
        truth_agent = str(item.reference.labels["agent"])
        a_ci_ok = bool(pred_agent) and pred_agent.casefold() == truth_agent.casefold()
        agent_hits += int(a_ok)
        agent_ci_hits += int(a_ci_ok)
        step_hits += int(s_ok)
        joint_hits += int(a_ok and s_ok)

        latencies.append(float(rec["elapsed_seconds"]))
        cs = rec["cost_summary"]
        batches += int(cs.get("decision_batches") or 0)
        chat_calls += int(cs.get("chat_calls") or 0)
        recorded_cost += float(cs.get("recorded_cost_usd") or 0.0)
        cost_complete = cost_complete and bool(cs.get("cost_complete", False))

    return {
        "total_cases": n_total,
        "completed_cases": completed,
        "failed_cases": failed,
        "completion_rate": completed / n_total if n_total else 0.0,
        "agent_accuracy": agent_hits / n_total if n_total else 0.0,
        "agent_accuracy_ci": agent_ci_hits / n_total if n_total else 0.0,
        "step_accuracy": step_hits / n_total if n_total else 0.0,
        "joint_exact_accuracy": joint_hits / n_total if n_total else 0.0,
        "agent_hits": agent_hits,
        "agent_ci_hits": agent_ci_hits,
        "step_hits": step_hits,
        "joint_hits": joint_hits,
        "median_elapsed_seconds": statistics.median(latencies) if latencies else None,
        "p95_elapsed_seconds": _percentile(latencies, 0.95),
        "total_decision_batches": batches,
        "total_chat_calls": chat_calls,
        "recorded_cost_usd": recorded_cost,
        "cost_complete": cost_complete,
        "langfuse_traced_cases": traced,
        "retrieval_triggered_cases": retrieval_triggered,
        "avg_steps_read": (
            retrieval_steps_total / retrieval_triggered if retrieval_triggered else 0.0
        ),
    }


def _aggregate_run_metrics(
    *,
    cases: list[LoadedWWCase],
    cohort: CohortName,
    manifest_sha256: str,
    case_records: list[dict[str, Any]],
    planning_mode: str,
    aggregator: str,
    stopped_reason: str | None,
    input_mode: Literal["clean", "summarized"] = "summarized",
    split_label: Literal["algo", "hand"] = "hand",
    langfuse_session_id: str | None = None,
    specialists: list[str] | None = None,
) -> dict[str, Any]:
    by_id = {rec["case_id"]: rec for rec in case_records}
    base = _compute_subset_metrics(cases, by_id)
    mode_suffix = "clean" if input_mode == "clean" else "summarized"
    payload: dict[str, Any] = {
        "benchmark": f"who_and_when_{split_label}_{mode_suffix}",
        "cohort": cohort,
        "planning_mode": planning_mode,
        "aggregator": aggregator,
        "manifest_sha256": manifest_sha256,
        "langfuse_session_id": langfuse_session_id,
        **base,
        "stopped_reason": stopped_reason,
    }
    if specialists is not None:
        payload["specialists"] = specialists
    if cohort in {"all58", "all"} and any(not c.is_strict_aligned for c in cases):
        strict_cases = [c for c in cases if c.is_strict_aligned]
        subset_key = "strict50_subset" if cohort == "all58" else "strict_subset"
        payload[subset_key] = _compute_subset_metrics(strict_cases, by_id)
    return payload


def _render_report(metrics: dict[str, Any]) -> str:
    n = metrics["total_cases"]
    benchmark = str(metrics.get("benchmark") or "")
    split_word = "Algo" if "_algo_" in benchmark else "Hand"
    mode_word = "Clean" if benchmark.endswith("_clean") else "Summarized"
    title = f"# Who&When {split_word} {mode_word} Evaluation Report"
    lines = [
        title,
        "",
        f"- Cohort: `{metrics['cohort']}` ({n} cases, "
        f"manifest `{metrics['manifest_sha256'][:12]}`)",
        f"- Planning mode: `{metrics['planning_mode']}` | Aggregator: `{metrics['aggregator']}`",
        f"- Completed: **{metrics['completed_cases']}/{n}** "
        f"({metrics['completion_rate'] * 100:.1f}%)",
        f"- Agent accuracy (exact / CI): **{metrics['agent_hits']}/{n}** "
        f"({metrics['agent_accuracy'] * 100:.2f}%) / "
        f"**{metrics.get('agent_ci_hits', metrics['agent_hits'])}/{n}** "
        f"({metrics['agent_accuracy_ci'] * 100:.2f}%)",
        f"- Exact step accuracy: **{metrics['step_hits']}/{n}** "
        f"({metrics['step_accuracy'] * 100:.2f}%)",
        f"- Joint accuracy: **{metrics['joint_hits']}/{n}** "
        f"({metrics['joint_exact_accuracy'] * 100:.2f}%)",
        f"- Decision batches: {metrics['total_decision_batches']} | "
        f"Chat calls: {metrics['total_chat_calls']}",
        f"- Recorded cost USD: ${metrics['recorded_cost_usd']:.6f} "
        f"(complete={metrics['cost_complete']})",
    ]
    if metrics.get("langfuse_session_id"):
        lines.append(
            f"- Langfuse session: `{metrics['langfuse_session_id']}` "
            f"(traced cases: {metrics.get('langfuse_traced_cases', 0)}/{n})"
        )
    if metrics.get("retrieval_triggered_cases"):
        lines.append(
            f"- Retrieval triggered: {metrics['retrieval_triggered_cases']}/{n} "
            f"(avg steps read: {metrics['avg_steps_read']:.2f})"
        )
    if metrics.get("specialists"):
        specs_str = ", ".join(metrics["specialists"])
        lines.append(f"- Specialists ({len(metrics['specialists'])}): {specs_str}")
    if metrics["median_elapsed_seconds"] is not None:
        lines.append(
            f"- Latency median / p95: {metrics['median_elapsed_seconds']:.2f}s / "
            f"{metrics['p95_elapsed_seconds']:.2f}s"
        )
    if metrics.get("stopped_reason"):
        lines.append(f"- Stopped early: `{metrics['stopped_reason']}`")

    subset = metrics.get("strict50_subset") or metrics.get("strict_subset")
    if isinstance(subset, dict):
        sn = subset["total_cases"]
        heading = (
            "## Strict50 Aligned Subset"
            if "strict50_subset" in metrics
            else f"## Strict Aligned Subset ({sn} cases)"
        )
        lines.extend(
            [
                "",
                heading,
                "",
                f"- Completed: **{subset['completed_cases']}/{sn}** "
                f"({subset['completion_rate'] * 100:.1f}%)",
                f"- Agent accuracy (exact / CI): **{subset['agent_hits']}/{sn}** "
                f"({subset['agent_accuracy'] * 100:.2f}%) / "
                f"**{subset['agent_ci_hits']}/{sn}** "
                f"({subset['agent_accuracy_ci'] * 100:.2f}%)",
                f"- Exact step accuracy: **{subset['step_hits']}/{sn}** "
                f"({subset['step_accuracy'] * 100:.2f}%)",
                f"- Joint accuracy: **{subset['joint_hits']}/{sn}** "
                f"({subset['joint_exact_accuracy'] * 100:.2f}%)",
                f"- Recorded cost USD: ${subset['recorded_cost_usd']:.6f} "
                f"(complete={subset['cost_complete']})",
            ]
        )
    return "\n".join(lines) + "\n"


async def run_evaluation(
    *,
    summaries_dir: Path = DEFAULT_SUMMARIES_DIR,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    cohort: CohortName = "all58",
    planning_mode: Literal["shared", "hybrid", "per_trace", "direct"] = DEFAULT_PLANNING_MODE,
    aggregator: Literal["decisions", "chat"] = DEFAULT_AGGREGATOR_BACKEND,
    specialist_count: int = DEFAULT_SPECIALIST_COUNT,
    retrieval_top_k: int = 0,
    retrieval_policy: Literal["always", "uncertain"] = "always",
    retrieval_max_prob: float = 0.65,
    retrieval_min_margin: float = 0.20,
    concurrency: int = 2,
    limit: int | None = None,
    max_consecutive_errors: int = 3,
    max_cost_usd: float = 1.0,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    langfuse_session_id: str | None = None,
    resume: bool = False,
    dry_run: bool = False,
    transport: DecisionTransport | None = None,
    meta_model_override: Any = None,
    adapter_model_override: Any = None,
    chat_model_override: Any = None,
) -> dict[str, Any]:
    """Run dry-run check or full Who&When evaluation (clean or summarized)."""
    input_mode: Literal["clean", "summarized"] = "clean" if clean_dir is not None else "summarized"
    resolved_raw = raw_dir or (
        clean_dir.parent / "full" if clean_dir is not None else DEFAULT_RAW_DIR
    )
    split_label = _split_label(clean_dir, resolved_raw)
    if clean_dir is not None:
        loaded = load_ww_hand_clean(clean_dir, resolved_raw, cohort=cohort)
    else:
        loaded = load_ww_hand_summarized(resolved_raw, summaries_dir, cohort=cohort)

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        run_cases = loaded.cases[:limit]
    else:
        run_cases = loaded.cases

    cfg, readiness = _env_readiness(planning_mode=planning_mode, aggregator=aggregator)

    if dry_run:
        step_counts = [len(c.summarized_case.events) for c in run_cases]
        char_counts = [len(c.summarized_case.model_dump_json()) for c in run_cases]
        meta_calls_by_mode = {
            "shared": 1,
            "hybrid": 1 + len(run_cases),
            "per_trace": len(run_cases),
            "direct": 0,
        }
        est_meta = meta_calls_by_mode[planning_mode]
        min_batches_per_case = 1 if planning_mode == "direct" else 2
        return {
            "dry_run": True,
            "input_mode": input_mode,
            "cohort": cohort,
            "selected_cases": len(run_cases),
            "cohort_total_cases": len(loaded.cases),
            "strict_aligned_cases": sum(1 for c in run_cases if c.is_strict_aligned),
            "skipped_in_strict": len(loaded.skipped_in_strict),
            "manifest_sha256": loaded.manifest_sha256,
            "median_steps": statistics.median(step_counts),
            "max_steps": max(step_counts),
            "median_case_chars": statistics.median(char_counts),
            "max_case_chars": max(char_counts),
            "estimated_meta_calls": est_meta,
            "estimated_decision_batches_min": len(run_cases) * min_batches_per_case,
            "retrieval_top_k": retrieval_top_k,
            "retrieval_policy": retrieval_policy,
            "retrieval_max_prob": retrieval_max_prob,
            "retrieval_min_margin": retrieval_min_margin,
            "readiness": readiness,
        }

    setup_langfuse_instrumentation()

    if transport is None:
        if not readiness["ready_for_live_run"]:
            raise RuntimeError(
                "Environment not ready for live run: " + "; ".join(readiness["missing"])
            )
        assert cfg is not None
        transport_ctx: DecisionTransport | None = DecisionTransport(cfg)
        active_transport = transport_ctx
    else:
        transport_ctx = None
        active_transport = transport

    manifest_path = output_dir / "manifest.json"
    contract_path = output_dir / "contract.json"
    cases_dir = output_dir / "cases"
    default_session = f"ww-{split_label}-{input_mode}-{planning_mode}-{uuid.uuid4().hex[:8]}"
    manifest_payload = {
        "split": split_label,
        "input_mode": input_mode,
        "cohort": cohort,
        "planning_mode": planning_mode,
        "aggregator": aggregator,
        "specialist_count": specialist_count,
        "retrieval_top_k": retrieval_top_k,
        "retrieval_policy": retrieval_policy,
        "retrieval_max_prob": retrieval_max_prob,
        "retrieval_min_margin": retrieval_min_margin,
        "manifest_sha256": loaded.manifest_sha256,
        "case_ids": [c.case_id for c in loaded.cases],
        "langfuse_session_id": langfuse_session_id or default_session,
    }
    if resume and manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("cohort", "planning_mode", "aggregator", "manifest_sha256"):
            if existing.get(key) != manifest_payload[key]:
                raise ValueError(
                    f"Resume mismatch for {key}: {existing.get(key)} != {manifest_payload[key]}"
                )
        session_id = str(
            langfuse_session_id or existing.get("langfuse_session_id") or default_session
        )
    else:
        session_id = str(manifest_payload["langfuse_session_id"])
        _atomic_write_json(manifest_path, manifest_payload)

    trace_tags = [
        "autojudge",
        "decisions",
        "who_and_when",
        f"{split_label}_{'clean' if input_mode == 'clean' else 'summaries'}",
        planning_mode,
        aggregator,
    ]
    meta_model = str(readiness["chat_model"])

    async def _get_contract(representative: EvaluationCase) -> DecisionPoolContract:
        if planning_mode in {"shared", "hybrid"} and resume and contract_path.exists():
            saved = DecisionPoolContract.model_validate_json(
                contract_path.read_text(encoding="utf-8")
            )
            saved.verify()
            return saved
        if aggregator == "decisions":
            created = await prepare_decision_contract(
                representative,
                spec=WHO_AND_WHEN_SPEC,
                planning_mode=planning_mode,
                aggregator_backend="decisions",
                specialist_count=specialist_count if planning_mode != "direct" else None,
                meta_model=meta_model,
                meta_model_override=meta_model_override,
                trace_session_id=session_id,
                trace_tags=trace_tags,
            )
        else:
            created = await prepare_decision_contract(
                representative,
                output_schema=CHAT_VERDICT_SCHEMA,
                taxonomy=WHO_AND_WHEN_SPEC.taxonomy,
                planning_mode=planning_mode,
                aggregator_backend="chat",
                specialist_count=specialist_count if planning_mode != "direct" else None,
                meta_model=meta_model,
                meta_model_override=meta_model_override,
                trace_session_id=session_id,
                trace_tags=trace_tags,
            )
        if planning_mode in {"shared", "hybrid"}:
            _atomic_write_json(contract_path, created.model_dump(mode="json"))
        return created

    shared_contract: DecisionPoolContract | None = None
    if planning_mode != "per_trace":
        shared_contract = await _get_contract(run_cases[0].summarized_case)

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    records: list[dict[str, Any]] = []
    consecutive_errors = 0
    cumulative_cost = 0.0
    stopped_reason: str | None = None

    try:
        async def _process_one(item: LoadedWWCase) -> None:
            nonlocal consecutive_errors, cumulative_cost, stopped_reason
            case_file = cases_dir / f"{item.case_id}.json"
            if resume and case_file.exists():
                saved = json.loads(case_file.read_text(encoding="utf-8"))
                if saved.get("status") == "ok":
                    saved.setdefault("is_strict_aligned", item.is_strict_aligned)
                    async with lock:
                        records.append(saved)
                        cumulative_cost += float(
                            (saved.get("cost_summary") or {}).get("recorded_cost_usd") or 0.0
                        )
                    return

            async with sem:
                async with lock:
                    if stopped_reason is not None:
                        return
                    if consecutive_errors >= max_consecutive_errors:
                        stopped_reason = f"consecutive_errors>={max_consecutive_errors}"
                        return
                    if cumulative_cost >= max_cost_usd:
                        stopped_reason = f"cumulative_cost>={max_cost_usd}"
                        return

                started = perf_counter()
                try:
                    case_contract = (
                        shared_contract
                        if shared_contract is not None
                        else await _get_contract(item.summarized_case)
                    )
                    res = await evaluate_with_decisions(
                        case_contract,
                        item.summarized_case,
                        taxonomy=WHO_AND_WHEN_SPEC.taxonomy,
                        aggregator_backend=aggregator,
                        transport=active_transport,
                        adapter_model=meta_model,
                        adapter_model_override=adapter_model_override,
                        chat_aggregator_model=meta_model,
                        chat_model_override=chat_model_override,
                        raw_case=(
                            item.raw_case
                            if retrieval_top_k > 0 and input_mode == "summarized"
                            else None
                        ),
                        retrieval_top_k=retrieval_top_k,
                        retrieval_policy=retrieval_policy,
                        retrieval_max_prob=retrieval_max_prob,
                        retrieval_min_margin=retrieval_min_margin,
                        trace_session_id=session_id,
                        trace_tags=trace_tags,
                    )
                    scores = (
                        score_case_answers(
                            res.target_answers,
                            item.summarized_case,
                            WHO_AND_WHEN_SPEC,
                            item.reference,
                        )
                        if aggregator == "decisions"
                        else _score_chat_verdict(res.verdict, item.summarized_case, item.reference)
                    )
                    pred_agent = scores["agent_accuracy"].get("prediction")
                    pred_step = scores["step_accuracy"].get("prediction")
                    score_langfuse_trace(
                        res.langfuse_trace_id,
                        {
                            "agent_accuracy": float(scores["agent_accuracy"]["value"]),
                            "step_accuracy": float(scores["step_accuracy"]["value"]),
                            "joint_accuracy": float(
                                scores["agent_accuracy"]["value"] == 1.0
                                and scores["step_accuracy"]["value"] == 1.0
                            ),
                        },
                        comment=(
                            f"pred=({pred_agent}, step={pred_step}) "
                            f"truth=({item.reference.labels['agent']}, "
                            f"step={item.reference.labels['step']})"
                        ),
                    )
                    rec = {
                        "case_id": item.case_id,
                        "status": "ok",
                        "is_strict_aligned": item.is_strict_aligned,
                        "langfuse_trace_id": res.langfuse_trace_id,
                        "instruction_patch": (
                            res.instruction_patch.model_dump(mode="json")
                            if res.instruction_patch is not None
                            else None
                        ),
                        "verdict": res.verdict,
                        "scores": scores,
                        "cost_summary": res.cost_summary,
                        "retrieval": res.retrieval_summary,
                        "elapsed_seconds": perf_counter() - started,
                        "error": None,
                    }
                    if planning_mode == "per_trace":
                        rec["specialists"] = [
                            s.model_dump(mode="json") for s in case_contract.specialists
                        ]
                    _atomic_write_json(case_file, rec)
                    async with lock:
                        consecutive_errors = 0
                        cumulative_cost += float(res.cost_summary.get("recorded_cost_usd") or 0.0)
                        records.append(rec)
                except Exception as exc:
                    rec = {
                        "case_id": item.case_id,
                        "status": "error",
                        "is_strict_aligned": item.is_strict_aligned,
                        "langfuse_trace_id": None,
                        "instruction_patch": None,
                        "verdict": None,
                        "scores": None,
                        "cost_summary": None,
                        "retrieval": None,
                        "elapsed_seconds": perf_counter() - started,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    _atomic_write_json(case_file, rec)
                    async with lock:
                        consecutive_errors += 1
                        records.append(rec)

        await asyncio.gather(*(_process_one(item) for item in run_cases))
    finally:
        if transport_ctx is not None:
            await transport_ctx.aclose()
        flush_langfuse()

    specialists = [s.name for s in shared_contract.specialists] if shared_contract else None
    metrics = _aggregate_run_metrics(
        cases=run_cases,
        cohort=cohort,
        manifest_sha256=loaded.manifest_sha256,
        case_records=records,
        planning_mode=planning_mode,
        aggregator=aggregator,
        stopped_reason=stopped_reason,
        input_mode=input_mode,
        split_label=split_label,
        langfuse_session_id=session_id,
        specialists=specialists,
    )
    _atomic_write_json(output_dir / "metrics.json", metrics)
    (output_dir / "REPORT.MD").write_text(_render_report(metrics), encoding="utf-8")
    return metrics


def main() -> None:
    load_dotenv(override=False)
    setup_langfuse_instrumentation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean-dir",
        type=Path,
        default=None,
        help="Full raw trace directory (default primary input when --summaries-dir is omitted).",
    )
    parser.add_argument(
        "--summaries-dir",
        type=Path,
        default=None,
        help="Secondary experimental mode: pre-built step summaries directory.",
    )
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument(
        "--cohort", choices=["strict50", "all58", "strict", "all"], default="all58"
    )
    parser.add_argument(
        "--planning-mode",
        choices=["shared", "hybrid", "per_trace", "direct"],
        default=DEFAULT_PLANNING_MODE,
        help="Primary default: shared; secondary experimental: hybrid, per_trace, direct.",
    )
    parser.add_argument(
        "--aggregator",
        choices=["decisions", "chat"],
        default=DEFAULT_AGGREGATOR_BACKEND,
        help="Primary default: chat aggregator; fast/low-cost profile: decisions.",
    )
    parser.add_argument("--specialist-count", type=int, default=DEFAULT_SPECIALIST_COUNT)
    parser.add_argument("--retrieval-top-k", type=int, default=0)
    parser.add_argument(
        "--retrieval-policy",
        choices=["always", "uncertain"],
        default="always",
    )
    parser.add_argument("--retrieval-max-prob", type=float, default=0.65)
    parser.add_argument("--retrieval-min-margin", type=float, default=0.20)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-consecutive-errors", type=int, default=3)
    parser.add_argument("--max-cost-usd", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--langfuse-session-id", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.clean_dir is None and args.summaries_dir is None:
        clean_dir: Path | None = DEFAULT_CLEAN_DIR
        summaries_dir = DEFAULT_SUMMARIES_DIR
    else:
        clean_dir = args.clean_dir
        summaries_dir = args.summaries_dir or DEFAULT_SUMMARIES_DIR

    result = asyncio.run(
        run_evaluation(
            summaries_dir=summaries_dir,
            raw_dir=args.raw_dir,
            clean_dir=clean_dir,
            cohort=args.cohort,
            planning_mode=args.planning_mode,
            aggregator=args.aggregator,
            specialist_count=args.specialist_count,
            retrieval_top_k=args.retrieval_top_k,
            retrieval_policy=args.retrieval_policy,
            retrieval_max_prob=args.retrieval_max_prob,
            retrieval_min_margin=args.retrieval_min_margin,
            concurrency=args.concurrency,
            limit=args.limit,
            max_consecutive_errors=args.max_consecutive_errors,
            max_cost_usd=args.max_cost_usd,
            output_dir=args.output_dir,
            langfuse_session_id=args.langfuse_session_id,
            resume=args.resume,
            dry_run=args.dry_run,
        )
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
