"""Classic AutoJudge full-trace chat-judge runner for Who&When Hand-Crafted."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import uuid
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
from dotenv import load_dotenv

from autojudge.decisions.observability import decision_trace, score_langfuse_trace
from autojudge.meta_agents.prompts import evaluation as eval_prompts
from autojudge.meta_agents.prompts.output_schema_prompts import ww_bench
from autojudge.meta_agents.prompts.pool_prompts import (
    DEFAULT_POOL_INSTRUCT_EXTENDED_no_db_tool,
    examples_no_tools,
)
from autojudge.utils.langfuse_utils import (
    check_langfuse_env,
    flush_langfuse,
    langfuse_base_url,
    setup_langfuse_instrumentation,
)
from examples.decisions.run_ww_hand_summaries import (
    CohortName,
    LoadedWWCase,
    _atomic_write_json,
    _percentile,
    _split_label,
    load_ww_hand_clean,
)
from experiments.open_models.ww.scoring import agent_matches

DEFAULT_CLEAN_DIR = Path(
    r"C:\Users\r-ber\OneDrive\Documents\codegen-agent-eval-latest"
    r"\traces\who_and_when\hand_crafted\clean"
)
OPENROUTER_CHAT_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_SHARED_POOL_NOTE = (
    "\nSHARED BENCHMARK POOL: Design a domain-agnostic pool reusable across diverse "
    "multi-agent traces under the taxonomy. Never hardcode task-specific entities, "
    "domains, websites, filenames, or dates. Use the schema metadata solely to inspect "
    "event structure."
)
_POOL_WRAPPER_HINT = (
    '\nOUTPUT WRAPPER OVERRIDE: Return a JSON object {"judges": [...]} containing '
    "exactly the requested intermediate judges plus FINAL_AGGREGATOR."
)


def _strip_json_fences(raw: str) -> Any:
    text = raw.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            inner = "\n".join(lines[1:-1]).strip()
            try:
                return json.loads(inner)
            except json.JSONDecodeError:
                text = inner
    start = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
    if start == -1:
        return json.loads(text)
    return json.JSONDecoder().raw_decode(text, start)[0]


def _pool_response_format(total_judges: int) -> dict[str, Any]:
    item_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "instructions": {"type": "string"},
            "mcp_tools": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "instructions", "mcp_tools"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {
            "judges": {
                "type": "array",
                "items": item_schema,
                "minItems": total_judges,
                "maxItems": total_judges,
            }
        },
        "required": ["judges"],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {"name": "judge_pool", "strict": True, "schema": schema},
    }


class _EmptyCompletionError(RuntimeError):
    """Raised when an HTTP 200 completion omits non-empty message content."""

    def __init__(
        self, *, stage: str, finish_reason: Any, usage: dict[str, Any]
    ) -> None:
        self.stage = stage
        self.finish_reason = finish_reason
        self.usage = usage
        super().__init__(
            f"Empty completion content at stage={stage} "
            f"(finish_reason={finish_reason!r}, prompt_tokens={usage['prompt_tokens']}, "
            f"completion_tokens={usage['completion_tokens']}, "
            f"reasoning_tokens={usage['reasoning_tokens']})"
        )


def _extract_content(
    payload: dict[str, Any], *, stage: str, usage: dict[str, Any]
) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"OpenRouter returned no choices: {payload}")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        parts = [str(p.get("text", "")) for p in content if isinstance(p, dict)]
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise _EmptyCompletionError(
            stage=stage, finish_reason=choices[0].get("finish_reason"), usage=usage
        )
    return content


def _extract_usage(
    payload: dict[str, Any], *, stage: str, elapsed_seconds: float
) -> dict[str, Any]:
    usage = payload.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    p_details = usage.get("prompt_tokens_details") or {}
    c_details = usage.get("completion_tokens_details") or {}
    raw_cost = usage.get("cost")
    cost_usd = (
        float(raw_cost)
        if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool)
        else None
    )
    return {
        "stage": stage,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "cached_tokens": int(p_details.get("cached_tokens") or 0),
        "reasoning_tokens": int(c_details.get("reasoning_tokens") or 0),
        "cost_usd": cost_usd,
        "elapsed_seconds": elapsed_seconds,
    }


class OpenRouterChatClient:
    """Async OpenRouter Chat Completions client with usage/cost tracking and retries."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        reasoning_effort: str | None = "low",
        temperature: float = 0.1,
        max_output_tokens: int = 8192,
        request_concurrency: int = 8,
        endpoint: str = OPENROUTER_CHAT_ENDPOINT,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.reasoning_effort = (
            reasoning_effort.strip().lower()
            if reasoning_effort and reasoning_effort.strip().lower() != "none"
            else None
        )
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.endpoint = endpoint
        self._sem = asyncio.Semaphore(max(1, request_concurrency))
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(240.0, connect=30.0))

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def chat(
        self,
        *,
        stage: str,
        messages: list[dict[str, Any]],
        response_format: dict[str, Any] | None = None,
        call_log: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "messages": messages,
            "usage": {"include": True},
        }
        if self.reasoning_effort == "off":
            body["reasoning"] = {"enabled": False}
        elif self.reasoning_effort:
            body["reasoning"] = {"enabled": True, "effort": self.reasoning_effort}
        if response_format is not None:
            body["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_exc: Exception | None = None
        for attempt in range(3):
            started = perf_counter()
            try:
                async with self._sem:
                    resp = await self._client.post(
                        self.endpoint, headers=headers, json=body
                    )
                if resp.status_code in _RETRYABLE_STATUS:
                    retry_after = 0.0
                    raw_ra = resp.headers.get("retry-after", "")
                    if raw_ra:
                        try:
                            retry_after = min(30.0, max(0.0, float(raw_ra)))
                        except ValueError:
                            retry_after = 0.0
                    if attempt == 2:
                        raise httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}: {resp.text[:300]}",
                            request=resp.request,
                            response=resp,
                        )
                    await asyncio.sleep(max(retry_after, 2.0 * (attempt + 1)))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
                payload = resp.json()
                if "error" in payload and "choices" not in payload:
                    raise RuntimeError(f"Provider error: {payload['error']}")
                usage = _extract_usage(
                    payload, stage=stage, elapsed_seconds=perf_counter() - started
                )
                if call_log is not None:
                    call_log.append(usage)
                try:
                    content = _extract_content(payload, stage=stage, usage=usage)
                except _EmptyCompletionError as exc:
                    if attempt == 0:
                        await asyncio.sleep(2.0)
                        continue
                    raise RuntimeError(str(exc)) from exc
                return {"content": content, **usage}
            except (httpx.TransportError, httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if attempt == 2:
                    break
                await asyncio.sleep(2.0 if attempt == 0 else 5.0)
        raise RuntimeError(f"Chat request failed after 3 attempts: {last_exc}") from last_exc


def _validate_pool(raw_obj: Any, *, judge_count: int) -> list[dict[str, Any]]:
    raw_list = raw_obj.get("judges") if isinstance(raw_obj, dict) else raw_obj
    if not isinstance(raw_list, list):
        raise ValueError("Pool response must be a JSON list or {'judges': [...]}")
    normalized: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for entry in raw_list:
        if not isinstance(entry, dict):
            raise ValueError("Each judge entry must be a JSON object")
        name = str(entry.get("name") or "").strip()
        instructions = str(entry.get("instructions") or "").strip()
        if not name or not instructions:
            raise ValueError("Every judge must define non-empty name and instructions")
        if name in seen_names:
            raise ValueError(f"Duplicate judge name: {name}")
        seen_names.add(name)
        normalized.append({"name": name, "instructions": instructions, "mcp_tools": []})
    intermediates = [j for j in normalized if j["name"] != "FINAL_AGGREGATOR"]
    aggs = [j for j in normalized if j["name"] == "FINAL_AGGREGATOR"]
    if len(intermediates) != judge_count or len(aggs) != 1:
        raise ValueError(
            f"Expected {judge_count} intermediate judges + 1 FINAL_AGGREGATOR, "
            f"got {len(intermediates)} + {len(aggs)}"
        )
    return intermediates + aggs


async def generate_shared_pool(
    client: OpenRouterChatClient,
    *,
    judge_count: int,
    sample_case: LoadedWWCase,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate a domain-agnostic shared judge pool without leaking trace #1 contents."""
    base_sys = DEFAULT_POOL_INSTRUCT_EXTENDED_no_db_tool.substitute(
        taxonomy=ww_bench.taxonomy,
        judge_output_format=ww_bench.output_schema,
        examples=examples_no_tools,
    )
    sys_prompt = (
        base_sys
        + eval_prompts.FULL_TRACE_INSTRUCTIONS
        + eval_prompts.FULL_TRACE_POOL_BREVITY
        + _SHARED_POOL_NOTE
        + eval_prompts.ww_pool_requirement(judge_count)
        + _POOL_WRAPPER_HINT
    )
    sample_events = sample_case.raw_case.events
    event_fields = sorted(
        {key for ev in sample_events[:5] for key in ev.model_dump(mode="json").keys()}
    )
    schema_payload = {
        "benchmark": "who_and_when",
        "planning_mode": "shared",
        "trace_structure": {
            "query_type": "string",
            "steps_container": "history_for_evaluating.steps",
            "step_fields": ["state_id", "step", "actor", "content"],
            "raw_event_fields": event_fields,
            "sample_event_count": len(sample_events),
        },
        "required_intermediate_judges": judge_count,
        "required_aggregator": "FINAL_AGGREGATOR",
    }
    user_text = json.dumps(schema_payload, ensure_ascii=False)
    pool_calls: list[dict[str, Any]] = []
    last_err: str | None = None
    for attempt in range(3):
        prompt = (
            user_text
            if attempt == 0
            else (
                f"{user_text}\n\n"
                f"Previous pool rejected ({last_err}). "
                + eval_prompts.ww_pool_correction(judge_count, 0, 0)
            )
        )
        res = await client.chat(
            stage="pool",
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt},
            ],
            response_format=_pool_response_format(judge_count + 1),
            call_log=pool_calls,
        )
        try:
            pool = _validate_pool(_strip_json_fences(res["content"]), judge_count=judge_count)
            return pool, pool_calls
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(f"Pool generation failed after 3 attempts: {last_err}")


def _parse_and_validate_verdict(raw: str, *, num_steps: int) -> dict[str, Any]:
    data = _strip_json_fences(raw)
    if not isinstance(data, dict):
        raise ValueError("Verdict must be a JSON object")
    agent = str(data.get("agent") or "").strip()
    reason = str(data.get("reason") or "").strip()
    raw_step = data.get("step")
    if isinstance(raw_step, bool) or raw_step is None:
        raise ValueError(f"Invalid step: {raw_step!r}")
    step = int(str(raw_step).strip())
    if not agent:
        raise ValueError("Missing agent name")
    if not 1 <= step <= num_steps:
        raise ValueError(f"Step {step} outside valid range 1..{num_steps}")
    return {"agent": agent, "step": step, "reason": reason}


def _score_verdict(
    verdict: dict[str, Any], item: LoadedWWCase
) -> dict[str, dict[str, Any]]:
    truth_agent = str(item.reference.labels["agent"]).strip()
    truth_step = int(item.reference.labels["step"])
    pred_agent = verdict["agent"]
    pred_step = verdict["step"]
    return {
        "agent_exact": {
            "prediction": pred_agent,
            "truth": truth_agent,
            "value": float(pred_agent == truth_agent),
        },
        "agent_ci": {
            "prediction": pred_agent,
            "truth": truth_agent,
            "value": float(pred_agent.casefold() == truth_agent.casefold()),
        },
        "agent_norm": {
            "prediction": pred_agent,
            "truth": truth_agent,
            "value": float(agent_matches(pred_agent, truth_agent)),
        },
        "step_accuracy": {
            "prediction": pred_step,
            "truth": truth_step,
            "value": float(pred_step == truth_step),
        },
    }


def _summarize_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    costs = [c["cost_usd"] for c in calls]
    cost_complete = bool(calls) and all(c is not None for c in costs)
    return {
        "calls": len(calls),
        "recorded_cost_usd": sum(float(c) for c in costs if c is not None),
        "cost_complete": cost_complete,
        "prompt_tokens": sum(int(c.get("prompt_tokens") or 0) for c in calls),
        "completion_tokens": sum(int(c.get("completion_tokens") or 0) for c in calls),
        "cached_tokens": sum(int(c.get("cached_tokens") or 0) for c in calls),
        "reasoning_tokens": sum(int(c.get("reasoning_tokens") or 0) for c in calls),
    }


async def evaluate_single_case(
    client: OpenRouterChatClient,
    item: LoadedWWCase,
    pool: list[dict[str, Any]],
    *,
    session_id: str | None,
    trace_tags: list[str],
    call_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all intermediate judges in parallel plus FINAL_AGGREGATOR on a full raw trace."""
    events = item.raw_case.events
    trace_payload = {
        "query": item.raw_case.task,
        "history_for_evaluating": {
            "steps": [
                {
                    "state_id": f"{item.case_id}_{ev.index}",
                    "step": ev.index,
                    "actor": ev.actor,
                    "content": ev.content,
                }
                for ev in events
            ]
        },
    }
    trace_user_json = json.dumps(trace_payload, ensure_ascii=False)
    intermediates = [j for j in pool if j["name"] != "FINAL_AGGREGATOR"]
    aggregator = next(j for j in pool if j["name"] == "FINAL_AGGREGATOR")

    records = call_records if call_records is not None else []
    with decision_trace(
        name=f"chat-eval:{item.case_id}",
        session_id=session_id,
        tags=trace_tags,
        input_data={"case_id": item.case_id, "event_count": len(events), "model": client.model},
        metadata={"case_id": item.case_id, "judges": len(intermediates), "model": client.model},
        flush=False,
    ) as trace_handle:

        async def _run_judge(idx: int, spec: dict[str, Any]) -> dict[str, Any]:
            sys_prompt = (
                spec["instructions"]
                + eval_prompts.FULL_TRACE_INSTRUCTIONS
                + eval_prompts.FULL_TRACE_JUDGE_BREVITY
            )
            res = await client.chat(
                stage=f"judge-{idx}",
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": trace_user_json},
                ],
                call_log=records,
            )
            return {"node_name": spec["name"], "output": res["content"]}

        findings = await asyncio.gather(
            *(_run_judge(idx, spec) for idx, spec in enumerate(intermediates))
        )

        agg_sys = (
            aggregator["instructions"]
            + "\n"
            + ww_bench.output_schema
            + eval_prompts.FULL_TRACE_INSTRUCTIONS
            + eval_prompts.FULL_TRACE_AGGREGATOR_BREVITY
        )
        agg_payload: dict[str, Any] = {**trace_payload, "parent_nodes": findings}
        verdict: dict[str, Any] | None = None
        last_agg_err: str | None = None
        repairs = 0
        for attempt in range(2):
            agg_res = await client.chat(
                stage="aggregator" if attempt == 0 else "aggregator_repair",
                messages=[
                    {"role": "system", "content": agg_sys},
                    {"role": "user", "content": json.dumps(agg_payload, ensure_ascii=False)},
                ],
                call_log=records,
            )
            try:
                verdict = _parse_and_validate_verdict(
                    agg_res["content"], num_steps=len(events)
                )
                break
            except Exception as exc:
                last_agg_err = str(exc)
                if attempt == 0:
                    repairs = 1
                    agg_payload = {
                        **agg_payload,
                        "previous_invalid_response": agg_res["content"],
                        "validation_error": last_agg_err,
                        "correction": (
                            f"Return valid JSON matching agent/step/reason with "
                            f"1 <= step <= {len(events)}."
                        ),
                    }
        if verdict is None:
            raise ValueError(f"Aggregator verdict invalid after repair: {last_agg_err}")

        scores = _score_verdict(verdict, item)
        trace_handle.set_output({"verdict": verdict, "scores": scores, "repairs": repairs})

    if trace_handle.trace_id:
        score_langfuse_trace(
            trace_handle.trace_id,
            {
                "agent_accuracy": scores["agent_exact"]["value"],
                "agent_accuracy_norm": scores["agent_norm"]["value"],
                "step_accuracy": scores["step_accuracy"]["value"],
            },
            comment=(
                f"pred=({verdict['agent']}, step={verdict['step']}) "
                f"truth=({item.reference.labels['agent']}, step={item.reference.labels['step']})"
            ),
        )

    return {
        "case_id": item.case_id,
        "status": "ok",
        "is_strict_aligned": item.is_strict_aligned,
        "langfuse_trace_id": trace_handle.trace_id,
        "verdict": verdict,
        "scores": scores,
        "repairs": repairs,
        "cost_summary": _summarize_calls(records),
        "calls": records,
    }


def _compute_subset_metrics(
    cases: list[LoadedWWCase], by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    n_total = len(cases)
    completed = sum(1 for c in cases if by_id.get(c.case_id, {}).get("status") == "ok")
    exact_hits = ci_hits = norm_hits = step_hits = joint_exact = joint_norm = 0
    latencies: list[float] = []
    calls = repairs = p_tok = c_tok = cached_tok = reason_tok = traced = 0
    cost_usd = 0.0
    cost_complete = True

    for item in cases:
        rec = by_id.get(item.case_id)
        if not rec or rec.get("status") != "ok":
            if rec and rec.get("cost_summary"):
                cs = rec["cost_summary"]
                cost_usd += float(cs.get("recorded_cost_usd") or 0.0)
                cost_complete = cost_complete and bool(cs.get("cost_complete", False))
            else:
                cost_complete = False
            continue
        if rec.get("langfuse_trace_id"):
            traced += 1
        sc = rec["scores"]
        a_ex = sc["agent_exact"]["value"] == 1.0
        a_ci = sc["agent_ci"]["value"] == 1.0
        a_nm = sc["agent_norm"]["value"] == 1.0
        s_ok = sc["step_accuracy"]["value"] == 1.0
        exact_hits += int(a_ex)
        ci_hits += int(a_ci)
        norm_hits += int(a_nm)
        step_hits += int(s_ok)
        joint_exact += int(a_ex and s_ok)
        joint_norm += int(a_nm and s_ok)
        latencies.append(float(rec["elapsed_seconds"]))
        repairs += int(rec.get("repairs") or 0)
        cs = rec["cost_summary"]
        calls += int(cs.get("calls") or 0)
        p_tok += int(cs.get("prompt_tokens") or 0)
        c_tok += int(cs.get("completion_tokens") or 0)
        cached_tok += int(cs.get("cached_tokens") or 0)
        reason_tok += int(cs.get("reasoning_tokens") or 0)
        cost_usd += float(cs.get("recorded_cost_usd") or 0.0)
        cost_complete = cost_complete and bool(cs.get("cost_complete", False))

    return {
        "total_cases": n_total,
        "completed_cases": completed,
        "failed_cases": n_total - completed,
        "completion_rate": completed / n_total if n_total else 0.0,
        "agent_accuracy": exact_hits / n_total if n_total else 0.0,
        "agent_accuracy_ci": ci_hits / n_total if n_total else 0.0,
        "agent_accuracy_norm": norm_hits / n_total if n_total else 0.0,
        "step_accuracy": step_hits / n_total if n_total else 0.0,
        "joint_exact_accuracy": joint_exact / n_total if n_total else 0.0,
        "joint_norm_accuracy": joint_norm / n_total if n_total else 0.0,
        "agent_hits": exact_hits,
        "agent_ci_hits": ci_hits,
        "agent_norm_hits": norm_hits,
        "step_hits": step_hits,
        "joint_hits": joint_exact,
        "joint_norm_hits": joint_norm,
        "total_calls": calls,
        "repairs": repairs,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "cached_tokens": cached_tok,
        "reasoning_tokens": reason_tok,
        "recorded_cost_usd": cost_usd,
        "cost_complete": cost_complete,
        "median_elapsed_seconds": statistics.median(latencies) if latencies else None,
        "p95_elapsed_seconds": _percentile(latencies, 0.95),
        "langfuse_traced_cases": traced,
    }


def _render_report(metrics: dict[str, Any]) -> str:
    n = metrics["total_cases"]
    lines = [
        f"# Who&When Hand Clean Chat-Judges Report (`{metrics['model']}`)",
        "",
        f"- Cohort: `{metrics['cohort']}` ({n} cases, "
        f"manifest `{metrics['manifest_sha256'][:12]}`)",
        f"- Pool: `shared` | Intermediate judges: **{metrics['judges']}** + `FINAL_AGGREGATOR`",
        f"- Reasoning effort: `{metrics['reasoning_effort']}` | "
        f"Completed: **{metrics['completed_cases']}/{n}** "
        f"({metrics['completion_rate'] * 100:.1f}%)",
        f"- Agent accuracy (exact / CI / norm): "
        f"**{metrics['agent_hits']}/{n}** ({metrics['agent_accuracy'] * 100:.2f}%) / "
        f"**{metrics['agent_ci_hits']}/{n}** ({metrics['agent_accuracy_ci'] * 100:.2f}%) / "
        f"**{metrics['agent_norm_hits']}/{n}** ({metrics['agent_accuracy_norm'] * 100:.2f}%)",
        f"- Exact step accuracy: **{metrics['step_hits']}/{n}** "
        f"({metrics['step_accuracy'] * 100:.2f}%)",
        f"- Joint accuracy (exact / norm): "
        f"**{metrics['joint_hits']}/{n}** ({metrics['joint_exact_accuracy'] * 100:.2f}%) / "
        f"**{metrics['joint_norm_hits']}/{n}** ({metrics['joint_norm_accuracy'] * 100:.2f}%)",
        f"- Calls: {metrics['total_calls']} (repairs={metrics['repairs']}, "
        f"pool_calls={metrics['pool_calls']})",
        f"- Tokens (prompt / completion / cached / reasoning): "
        f"{metrics['prompt_tokens']} / {metrics['completion_tokens']} / "
        f"{metrics['cached_tokens']} / {metrics['reasoning_tokens']}",
        f"- Recorded cost USD: ${metrics['total_recorded_cost_usd']:.6f} "
        f"(cases=${metrics['recorded_cost_usd']:.6f}, pool=${metrics['pool_cost_usd']:.6f}, "
        f"complete={metrics['total_cost_complete']})",
    ]
    if metrics.get("langfuse_session_id"):
        lines.append(
            f"- Langfuse session: `{metrics['langfuse_session_id']}` "
            f"(traced: {metrics['langfuse_traced_cases']}/{n})"
        )
    if metrics["median_elapsed_seconds"] is not None:
        lines.append(
            f"- Latency median / p95: {metrics['median_elapsed_seconds']:.2f}s / "
            f"{metrics['p95_elapsed_seconds']:.2f}s"
        )
    if metrics.get("stopped_reason"):
        lines.append(f"- Stopped early: `{metrics['stopped_reason']}`")

    subset = metrics.get("strict50_subset")
    if isinstance(subset, dict):
        sn = subset["total_cases"]
        lines.extend(
            [
                "",
                f"## Strict50 Aligned Subset ({sn} cases)",
                "",
                f"- Completed: **{subset['completed_cases']}/{sn}** "
                f"({subset['completion_rate'] * 100:.1f}%)",
                f"- Agent accuracy (exact / CI / norm): "
                f"**{subset['agent_hits']}/{sn}** ({subset['agent_accuracy'] * 100:.2f}%) / "
                f"**{subset['agent_ci_hits']}/{sn}** ({subset['agent_accuracy_ci'] * 100:.2f}%) / "
                f"**{subset['agent_norm_hits']}/{sn}** "
                f"({subset['agent_accuracy_norm'] * 100:.2f}%)",
                f"- Exact step accuracy: **{subset['step_hits']}/{sn}** "
                f"({subset['step_accuracy'] * 100:.2f}%)",
                f"- Joint accuracy (exact / norm): "
                f"**{subset['joint_hits']}/{sn}** ({subset['joint_exact_accuracy'] * 100:.2f}%) / "
                f"**{subset['joint_norm_hits']}/{sn}** "
                f"({subset['joint_norm_accuracy'] * 100:.2f}%)",
            ]
        )
    return "\n".join(lines) + "\n"


async def run_chat_evaluation(
    *,
    clean_dir: Path = DEFAULT_CLEAN_DIR,
    raw_dir: Path | None = None,
    cohort: CohortName = "all58",
    model: str,
    judges: int = 2,
    reasoning_effort: str = "low",
    temperature: float = 0.1,
    max_output_tokens: int = 8192,
    concurrency: int = 2,
    request_concurrency: int = 8,
    limit: int | None = None,
    max_consecutive_errors: int = 3,
    max_cost_usd: float = 2.5,
    output_dir: Path,
    langfuse_session_id: str | None = None,
    resume: bool = False,
    dry_run: bool = False,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Run dry-run or full OpenRouter chat-judge evaluation on clean full WW traces."""
    if judges < 1:
        raise ValueError("--judges must be at least 1")
    resolved_raw = raw_dir or (clean_dir.parent / "full")
    split_label = _split_label(clean_dir, resolved_raw)
    loaded = load_ww_hand_clean(clean_dir, resolved_raw, cohort=cohort)
    run_cases = loaded.cases[:limit] if limit is not None else loaded.cases

    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    readiness = {
        "endpoint": OPENROUTER_CHAT_ENDPOINT,
        "model": model,
        "openrouter_api_key_configured": bool(api_key),
        "reasoning_effort": reasoning_effort,
        "max_output_tokens": max_output_tokens,
        "langfuse_enabled": check_langfuse_env(),
        "langfuse_base_url": langfuse_base_url() or None,
        "ready_for_live_run": bool(api_key),
    }
    if dry_run:
        char_counts = [len(c.raw_case.model_dump_json()) for c in run_cases]
        return {
            "dry_run": True,
            "input_mode": "clean",
            "cohort": cohort,
            "model": model,
            "judges": judges,
            "selected_cases": len(run_cases),
            "strict_aligned_cases": sum(1 for c in run_cases if c.is_strict_aligned),
            "manifest_sha256": loaded.manifest_sha256,
            "median_case_chars": statistics.median(char_counts),
            "max_case_chars": max(char_counts),
            "estimated_chat_calls": 1 + len(run_cases) * (judges + 1),
            "readiness": readiness,
        }

    if not api_key and http_client is None:
        raise RuntimeError("Set OPENROUTER_API_KEY before running evaluation")

    setup_langfuse_instrumentation()
    manifest_path = output_dir / "manifest.json"
    pool_path = output_dir / "pool.json"
    cases_dir = output_dir / "cases"
    slug = model.split("/")[-1].replace(":", "-")
    default_session = f"ww-{split_label}-clean-chat-j{judges}-{slug}-{uuid.uuid4().hex[:8]}"
    manifest_payload = {
        "split": split_label,
        "input_mode": "clean",
        "cohort": cohort,
        "model": model,
        "judges": judges,
        "reasoning_effort": reasoning_effort,
        "max_output_tokens": max_output_tokens,
        "manifest_sha256": loaded.manifest_sha256,
        "case_ids": [c.case_id for c in loaded.cases],
        "langfuse_session_id": langfuse_session_id or default_session,
    }
    if resume and manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("cohort", "model", "judges", "reasoning_effort", "manifest_sha256"):
            if existing.get(key) != manifest_payload[key]:
                raise ValueError(
                    f"Resume mismatch for {key}: {existing.get(key)} != {manifest_payload[key]}"
                )
        session_id = str(langfuse_session_id or existing["langfuse_session_id"])
    else:
        session_id = str(manifest_payload["langfuse_session_id"])
        _atomic_write_json(manifest_path, manifest_payload)

    trace_tags = ["autojudge", "chat_judges", f"ww_{split_label}_clean", f"judges_{judges}", slug]
    client = OpenRouterChatClient(
        api_key=api_key or "test-key",
        model=model,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        request_concurrency=request_concurrency,
        client=http_client,
    )
    records: list[dict[str, Any]] = []
    pool_calls: list[dict[str, Any]] = []
    stopped_reason: str | None = None
    consecutive_errors = 0
    cumulative_cost = 0.0
    try:
        if resume and pool_path.exists():
            pool_data = json.loads(pool_path.read_text(encoding="utf-8"))
            pool = pool_data["pool"]
            pool_calls = list(pool_data.get("pool_calls") or [])
        else:
            pool, pool_calls = await generate_shared_pool(
                client, judge_count=judges, sample_case=run_cases[0]
            )
            _atomic_write_json(pool_path, {"pool": pool, "pool_calls": pool_calls})

        pool_summary = _summarize_calls(pool_calls)
        cumulative_cost += float(pool_summary["recorded_cost_usd"])
        sem = asyncio.Semaphore(max(1, concurrency))
        lock = asyncio.Lock()

        async def _process_one(item: LoadedWWCase) -> None:
            nonlocal stopped_reason, consecutive_errors, cumulative_cost
            case_file = cases_dir / f"{item.case_id}.json"
            if resume and case_file.exists():
                existing = json.loads(case_file.read_text(encoding="utf-8"))
                if existing.get("status") == "ok":
                    async with lock:
                        cumulative_cost += float(
                            (existing.get("cost_summary") or {}).get("recorded_cost_usd") or 0.0
                        )
                        records.append(existing)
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
                case_calls: list[dict[str, Any]] = []
                try:
                    rec = await evaluate_single_case(
                        client,
                        item,
                        pool,
                        session_id=session_id,
                        trace_tags=trace_tags,
                        call_records=case_calls,
                    )
                    rec["elapsed_seconds"] = perf_counter() - started
                    _atomic_write_json(case_file, rec)
                    async with lock:
                        consecutive_errors = 0
                        cumulative_cost += float(rec["cost_summary"]["recorded_cost_usd"])
                        records.append(rec)
                except Exception as exc:
                    err_cost = _summarize_calls(case_calls) if case_calls else None
                    rec = {
                        "case_id": item.case_id,
                        "status": "error",
                        "is_strict_aligned": item.is_strict_aligned,
                        "langfuse_trace_id": None,
                        "verdict": None,
                        "scores": None,
                        "repairs": 0,
                        "cost_summary": err_cost,
                        "calls": case_calls,
                        "elapsed_seconds": perf_counter() - started,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    _atomic_write_json(case_file, rec)
                    async with lock:
                        consecutive_errors += 1
                        if err_cost:
                            cumulative_cost += float(err_cost["recorded_cost_usd"])
                        records.append(rec)

        await asyncio.gather(*(_process_one(item) for item in run_cases))
    finally:
        await client.aclose()
        flush_langfuse()

    by_id = {r["case_id"]: r for r in records}
    base = _compute_subset_metrics(run_cases, by_id)
    pool_summary = _summarize_calls(pool_calls)
    metrics: dict[str, Any] = {
        "benchmark": "who_and_when_hand_clean_chat_judges",
        "cohort": cohort,
        "model": model,
        "judges": judges,
        "reasoning_effort": reasoning_effort,
        "manifest_sha256": loaded.manifest_sha256,
        "langfuse_session_id": session_id,
        "pool_calls": pool_summary["calls"],
        "pool_cost_usd": pool_summary["recorded_cost_usd"],
        **base,
        "total_recorded_cost_usd": base["recorded_cost_usd"] + pool_summary["recorded_cost_usd"],
        "total_cost_complete": bool(base["cost_complete"] and pool_summary["cost_complete"]),
        "stopped_reason": stopped_reason,
        "judge_names": [j["name"] for j in pool],
    }
    strict_cases = [c for c in run_cases if c.is_strict_aligned]
    if strict_cases and len(strict_cases) < len(run_cases):
        metrics["strict50_subset"] = _compute_subset_metrics(strict_cases, by_id)

    _atomic_write_json(output_dir / "metrics.json", metrics)
    (output_dir / "REPORT.MD").write_text(_render_report(metrics), encoding="utf-8")
    return metrics


def main() -> None:
    load_dotenv(override=False)
    setup_langfuse_instrumentation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN_DIR)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument(
        "--cohort", choices=["strict50", "all58", "strict", "all"], default="all58"
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--judges", type=int, default=2)
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-output-tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--request-concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-consecutive-errors", type=int, default=3)
    parser.add_argument("--max-cost-usd", type=float, default=2.5)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--langfuse-session-id", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res = asyncio.run(
        run_chat_evaluation(
            clean_dir=args.clean_dir,
            raw_dir=args.raw_dir,
            cohort=args.cohort,
            model=args.model,
            judges=args.judges,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            concurrency=args.concurrency,
            request_concurrency=args.request_concurrency,
            limit=args.limit,
            max_consecutive_errors=args.max_consecutive_errors,
            max_cost_usd=args.max_cost_usd,
            output_dir=args.output_dir,
            langfuse_session_id=args.langfuse_session_id,
            resume=args.resume,
            dry_run=args.dry_run,
        )
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
