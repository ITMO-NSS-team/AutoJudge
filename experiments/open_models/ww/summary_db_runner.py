"""Auditable OpenRouter runner using main's prompts and fixed parallel graph.
A standalone transport avoids legacy launcher dependencies; this is not a claim
of byte-identical execution to the PydanticAI runtime. See protocol.json.
"""

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import httpx
import pandas as pd
from autojudge.judge_eval.config import TransportSettings
from autojudge.meta_agents.prompts import evaluation as evaluation_prompts
from autojudge.meta_agents.prompts import pool_prompts
from autojudge.meta_agents.prompts.evaluation import ww_brevity
from autojudge.meta_agents.prompts.output_schema_prompts import ww_bench
from dotenv import dotenv_values
from experiments.open_models.common.paths import PROJECT_ROOT
from experiments.open_models.ww.scoring import agent_matches

ROOT = PROJECT_ROOT
BASE = ROOT / "experiments/open_models"
DATA = BASE / "data"
ART = BASE / "artifacts"
MODEL = "deepseek/deepseek-v4.1-flash"
NO_REASONING = False
REASONING_ENABLED = False
REASONING_EFFORT = None
STRUCTURED_OUTPUTS = False
MAX_OUTPUT_TOKENS = 1000000
RETRY_FAILED = False
PG = [
    "psql",
    "-X",
    "-q",
    "-h",
    os.getenv("WW_PG_HOST", "127.0.0.1"),
    "-p",
    os.getenv("WW_PG_PORT", "55439"),
    "-U",
    os.getenv("WW_PG_USER", os.getenv("USER", "alina")),
    "-d",
    os.getenv("WW_PG_DATABASE", "postgres"),
    "-v",
    "ON_ERROR_STOP=1",
]


def dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=str))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sql(q):
    return subprocess.run(
        PG + ["-Atc", q], check=True, capture_output=True, text=True
    ).stdout.strip()


# These are library modules; schemas/templates are not executed from source
# files.
P = vars(pool_prompts)
W = vars(ww_bench)
TOOL = {
    "type": "function",
    "function": {
        "name": "get_content_tool",
        "description": (
            "Fetch original complete trace step from "
            "PostgreSQL by state_id. Only steps "
            "belonging to the current trace are "
            "allowed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "state_id": {"type": "string"},
                "table_name": {"type": "string", "enum": ["who_when"]},
            },
            "required": ["state_id", "table_name"],
            "additionalProperties": False,
        },
    },
}


def parse(s):
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(s)


def fetch(subset, tid, args):
    sid = args.get("state_id", "")
    if args.get("table_name") != "who_when" or not sid.startswith(tid + "_"):
        return {"error": "invalid table or foreign trace state"}

    # Values are escaped as SQL literals; table name is a fixed literal.
    def lit(value):
        return "'" + str(value).replace("'", "''") + "'"

    v = sql(
        "SELECT content::text FROM who_when WHERE subset="
        + lit(subset)
        + " AND trace_id="
        + lit(tid)
        + " AND state_id="
        + lit(sid)
    )
    return (
        {"content": json.loads(v), "message": "Success"}
        if v
        else {"content": None, "message": "State not found"}
    )


class Runner:
    def __init__(
        self,
        key,
        model,
        *,
        tracing=None,
        settings=None,
        artifact_root=None,
        tool=None,
        retry_failed=None,
    ):
        self.settings = settings or TransportSettings(
            endpoint=os.getenv(
                "WW_API_ENDPOINT",
                "https://openrouter.ai/api/v1/chat/completions",
            ),
            api_model=os.getenv("WW_API_MODEL", model),
            provider=os.getenv("WW_PROVIDER", ""),
            max_output_tokens=MAX_OUTPUT_TOKENS,
            request_concurrency=int(os.getenv("WW_REQUEST_CONCURRENCY", "4")),
            reasoning_enabled=REASONING_ENABLED,
            reasoning_effort=REASONING_EFFORT,
            no_reasoning=NO_REASONING,
            structured_outputs=STRUCTURED_OUTPUTS,
        )
        self.retry_failed = (
            RETRY_FAILED if retry_failed is None else retry_failed
        )
        self.artifact_root = artifact_root
        self.tool = tool if tool is not None else TOOL
        self.key = key
        self.model = model
        self.endpoint = self.settings.endpoint
        self.api_model = self.settings.api_model or model
        self.cooldown_until = 0
        self.sem = asyncio.Semaphore(self.settings.request_concurrency)
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=30))
        from experiments.open_models.common.langfuse_tracing import (
            VerifiedTracing,
        )

        self.tracing = tracing or VerifiedTracing()

    async def call(self, path, stage, messages, tools=False):
        for attempt in range(3):
            request = {
                "model": self.api_model,
                "temperature": 0.0,
                "max_tokens": self.settings.max_output_tokens,
                "messages": messages,
                "provider": {"require_parameters": True, "ignore": ["Relace"]},
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if "openrouter.ai" not in self.endpoint:
                request.pop("provider", None)
            if self.settings.provider == "zai":
                request["thinking"] = {
                    "type": "disabled"
                    if self.settings.no_reasoning
                    else "enabled"
                }
                request.pop("stream_options", None)
            if self.settings.no_reasoning:
                request["reasoning"] = {"enabled": False}
            elif self.settings.reasoning_enabled:
                request["reasoning"] = {"enabled": True}
            if self.settings.reasoning_effort:
                request["reasoning"] = {
                    "enabled": True,
                    "effort": self.settings.reasoning_effort,
                }
            if self.settings.structured_outputs and stage == "pool":
                item = {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "instructions": {"type": "string"},
                        "mcp_tools": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["name", "instructions", "mcp_tools"],
                    "additionalProperties": False,
                }
                schema = {
                    "type": "object",
                    "properties": {"judges": {"type": "array", "items": item}},
                    "required": ["judges"],
                    "additionalProperties": False,
                }
                request["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "judge_pool",
                        "strict": True,
                        "schema": schema,
                    },
                }
            if self.settings.structured_outputs and stage == "pool":
                import re

                matches = re.findall(
                    r"Generate exactly (\d+) intermediate",
                    messages[0]["content"],
                )
                if matches:
                    count = int(matches[-1]) + 1
                    request["response_format"]["json_schema"]["schema"][
                        "properties"
                    ]["judges"].update(minItems=count, maxItems=count)
            if tools:
                request["tools"] = [self.tool]
            t = time.time()
            rec = {
                "stage": stage,
                "attempt": attempt,
                "request": request,
                "started": t,
                "transport_version": "stream-v2",
                "endpoint": self.endpoint,
            }
            stamp = f"{time.time_ns()}-{stage}-{attempt}"
            log = path / "calls" / (stamp + ".json")
            pending = path / "pending" / (stamp + ".json")
            dump(
                pending,
                {"stage": stage, "started": t, "state": "waiting_for_slot"},
            )
            try:
                async with self.sem:
                    if self.cooldown_until > time.monotonic():
                        await asyncio.sleep(
                            self.cooldown_until - time.monotonic()
                        )
                    rec["queued_at"] = t
                    t = time.time()
                    rec["started"] = t
                    dump(
                        pending,
                        {
                            "stage": stage,
                            "started": t,
                            "state": "request_sent",
                        },
                    )
                    async with asyncio.timeout(1800):
                        async with self.client.stream(
                            "POST",
                            self.endpoint,
                            headers={
                                "Authorization": "Bearer " + self.key,
                                **(
                                    {
                                        "x-opencode-session": "ses_"
                                        + hashlib.sha256(
                                            str(path).encode()
                                        ).hexdigest()[:24]
                                    }
                                    if "opencode.ai" in self.endpoint
                                    else {}
                                ),
                            },
                            json=request,
                        ) as response:
                            rec["status"] = response.status_code
                            if response.status_code != 200:
                                body = await response.aread()
                                rec["response"] = {
                                    "error": body.decode(errors="replace")
                                }
                                if response.status_code == 429:
                                    try:
                                        retry_after = float(
                                            response.headers.get(
                                                "retry-after", "0"
                                            )
                                        )
                                    except ValueError:
                                        retry_after = 0
                                    pause = max(
                                        retry_after, 45 * (attempt + 1)
                                    )
                                    self.cooldown_until = max(
                                        self.cooldown_until,
                                        time.monotonic() + pause,
                                    )
                                    rec["rate_limit_pause_seconds"] = pause
                                response.raise_for_status()
                            message = {"role": "assistant", "content": ""}
                            toolcalls = {}
                            data = {}
                            finish = None
                            events = 0
                            streamfile = (
                                path / "streams" / (stamp + ".jsonl.gz")
                            )
                            streamfile.parent.mkdir(
                                parents=True, exist_ok=True
                            )
                            with gzip.open(
                                streamfile, "wt", compresslevel=3
                            ) as streamlog:
                                async for line in response.aiter_lines():
                                    dump(
                                        pending,
                                        {
                                            "stage": stage,
                                            "started": t,
                                            "last_activity": time.time(),
                                            "state": "receiving",
                                            "events": events,
                                        },
                                    )
                                    if not line.startswith("data:"):
                                        continue
                                    raw = line[5:].strip()
                                    if raw == "[DONE]":
                                        break
                                    if not raw:
                                        continue
                                    event = json.loads(raw)
                                    events += 1
                                    streamlog.write(
                                        json.dumps(event, ensure_ascii=False)
                                        + "\n"
                                    )
                                    streamlog.flush()
                                    for key in [
                                        "id",
                                        "model",
                                        "provider",
                                        "usage",
                                    ]:
                                        if event.get(key) is not None:
                                            data[key] = event[key]
                                    if event.get("error"):
                                        raise RuntimeError(str(event["error"]))
                                    for choice in event.get("choices", []):
                                        if choice.get("finish_reason"):
                                            finish = choice["finish_reason"]
                                        delta = choice.get("delta", {})
                                        for key in [
                                            "content",
                                            "reasoning",
                                            "reasoning_content",
                                        ]:
                                            if delta.get(key):
                                                message[key] = (
                                                    message.get(key, "")
                                                    + delta[key]
                                                )
                                        if delta.get("reasoning_details"):
                                            message.setdefault(
                                                "reasoning_details", []
                                            ).extend(
                                                delta["reasoning_details"]
                                            )
                                        for tc in delta.get("tool_calls", []):
                                            index = tc["index"]
                                            current = toolcalls.setdefault(
                                                index,
                                                {
                                                    "id": "",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "",
                                                        "arguments": "",
                                                    },
                                                },
                                            )
                                            if tc.get("id"):
                                                current["id"] = tc["id"]
                                            for key in ["name", "arguments"]:
                                                if tc.get("function", {}).get(
                                                    key
                                                ):
                                                    current["function"][
                                                        key
                                                    ] += tc["function"][key]
                            if self.settings.no_reasoning and (
                                data.get("usage", {})
                                .get("completion_tokens_details", {})
                                .get("reasoning_tokens", 0)
                                or message.get("reasoning")
                                or message.get("reasoning_content")
                            ):
                                raise ValueError(
                                    (
                                        "Reasoning-disable request not "
                                        "honored "
                                        "by provider"
                                    )
                                )
                            if toolcalls:
                                message["tool_calls"] = [
                                    toolcalls[i] for i in sorted(toolcalls)
                                ]
                            data["choices"] = [
                                {"message": message, "finish_reason": finish}
                            ]
                            rec.update(response=data, seconds=time.time() - t)
                            dump(log, rec)
                            if not message.get("content") and not message.get(
                                "tool_calls"
                            ):
                                raise ValueError(
                                    "Provider returned empty final content: "
                                    + str(finish)
                                )
                            if finish == "length":
                                raise ValueError("Output token limit reached")
                            return message
            except Exception as e:
                rec.update(
                    error=type(e).__name__ + ": " + str(e),
                    seconds=time.time() - t,
                )
                dump(log, rec)
                if attempt == 2:
                    raise
                await asyncio.sleep(2**attempt)
            finally:
                pending.unlink(missing_ok=True)

    async def agent(
        self, path, stage, instructions, payload, subset, tid, tools=True
    ):
        return await self.run_agent(
            path,
            stage,
            instructions + ww_brevity(stage),
            payload,
            subset,
            tid,
            tools,
            retriever=fetch,
        )

    async def run_agent(
        self,
        path,
        stage,
        instructions,
        payload,
        subset,
        tid,
        tools=True,
        *,
        retriever,
        empty_error=(
            "Empty final content (possibly reasoning/output truncation)"
        ),
        round_error="tool round limit reached",
    ):
        """Execute a tool conversation with the benchmark's scoped retrieval
        function.
        """
        messages = [
            {"role": "system", "content": instructions},
            {
                "role": "user",
                "content": json.dumps(payload, ensure_ascii=False),
            },
        ]
        for turn in range(10):
            m = await self.call(path, stage, messages, tools)
            messages.append(
                {
                    k: v
                    for k, v in m.items()
                    if k
                    in [
                        "role",
                        "content",
                        "tool_calls",
                        "reasoning_content",
                        "reasoning_details",
                    ]
                    and v is not None
                }
            )
            if not m.get("tool_calls"):
                if not m.get("content"):
                    raise ValueError(empty_error)
                return m["content"]
            for tool in m["tool_calls"]:
                try:
                    args = json.loads(tool["function"]["arguments"])
                    result = retriever(subset, tid, args)
                except Exception as e:
                    args = {}
                    result = {"error": type(e).__name__ + ": " + str(e)}
                dump(
                    path / "retrieval" / f"{time.time_ns()}.json",
                    {"judge": stage, "arguments": args, "result": result},
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool["id"],
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
        raise RuntimeError(round_error)

    async def trace(self, subset, row, n):
        prior = (
            (getattr(self, "artifact_root", None) or ART)
            / self.model.replace("/", "__")
            / f"judges-{n}"
            / subset
            / str(row["question_ID"])
            / "result.json"
        )
        existed = (
            prior.exists()
            and json.loads(prior.read_text()).get("status") == "ok"
        )
        await self._trace_impl(subset, row, n)
        path = (
            (getattr(self, "artifact_root", None) or ART)
            / self.model.replace("/", "__")
            / f"judges-{n}"
            / subset
            / str(row["question_ID"])
        )
        if (path / "result.json").exists():
            result = json.loads((path / "result.json").read_text())
            try:
                await self.tracing.publish(
                    path, result, self.model, retrospective=existed
                )
            except Exception as e:
                dump(
                    path / "telemetry-failure.json",
                    {"error": str(e), "time": time.time()},
                )
                raise

    async def _trace_impl(self, subset, row, n):
        tid = str(row["question_ID"])
        path = (
            (getattr(self, "artifact_root", None) or ART)
            / self.model.replace("/", "__")
            / f"judges-{n}"
            / subset
            / tid
        )
        if (path / "result.json").exists():
            previous = json.loads((path / "result.json").read_text())
            if previous["status"] == "ok" or not getattr(
                self, "retry_failed", RETRY_FAILED
            ):
                return
            (path / "result.json").rename(
                path / f"result-previous-{time.time_ns()}.json"
            )
        path.mkdir(parents=True, exist_ok=True)
        started = time.time()
        try:
            sp = BASE / "summaries" / subset / f"{tid}.json"
            if sp.exists():
                summary = json.loads(sp.read_text())
            else:
                # Generate once and reuse for every judge count. No labels
                # enter model input.
                hist = [
                    {"state_id": f"{tid}_{i}", "step": i, "content": x}
                    for i, x in enumerate(row["history"], 1)
                ]
                payload = {"query": row["question"], "steps": hist}
                dump(path / "summary_input.json", payload)
                steps = []
                for offset in range(0, len(hist), 8):
                    batch = {
                        "query": row["question"],
                        "steps": hist[offset : offset + 8],
                    }
                    cache = (
                        BASE
                        / "summary_batches"
                        / subset
                        / tid
                        / f"{offset:04d}.json"
                    )
                    if cache.exists():
                        part = json.loads(cache.read_text())
                    else:
                        text = await self.agent(
                            path,
                            f"summary-{offset:04d}",
                            (evaluation_prompts.WW_STEP_SUMMARY),
                            batch,
                            subset,
                            tid,
                            False,
                        )
                        part = parse(text)
                        if [x["state_id"] for x in part["steps"]] != [
                            x["state_id"] for x in batch["steps"]
                        ]:
                            raise ValueError(
                                "Summary batch coverage/order mismatch"
                            )
                        dump(cache, part)
                    steps.extend(part["steps"])
                summary = {"steps": steps}
                ids = [x["state_id"] for x in summary["steps"]]
                if ids != [x["state_id"] for x in hist]:
                    raise ValueError("Summary step coverage/order mismatch")
                dump(sp, summary)
                dump(
                    sp.with_suffix(".meta.json"),
                    {
                        "model": self.model,
                        "temperature": 0.0,
                        "source_calls": str(path / "calls"),
                        "raw_input_sha256": hashlib.sha256(
                            json.dumps(payload, ensure_ascii=False).encode()
                        ).hexdigest(),
                    },
                )
            payload = {
                "query": row["question"],
                "history_for_evaluating": summary,
                "table_name": "who_when",
            }
            dump(path / "input.json", payload)
            prompt = P["DEFAULT_POOL_INSTRUCT_EXTENDED"].substitute(
                taxonomy=W["taxonomy"],
                judge_output_format=W["output_schema"],
                examples=P["examples_tools"],
            )
            prompt += evaluation_prompts.ww_pool_requirement(n)
            if (
                getattr(self, "settings", None)
                and self.settings.structured_outputs
            ):
                prompt += evaluation_prompts.WW_STRUCTURED_POOL_OUTPUT
            for pool_attempt in range(3):
                pool = parse(
                    await self.agent(
                        path, "pool", prompt, payload, subset, tid, False
                    )
                )
                if isinstance(pool, dict):
                    pool = pool["judges"]
                mids = [x for x in pool if x["name"] != "FINAL_AGGREGATOR"]
                aggs = [x for x in pool if x["name"] == "FINAL_AGGREGATOR"]
                if (
                    len(mids) == n
                    and len(aggs) == 1
                    and len({x["name"] for x in pool}) == n + 1
                ):
                    break
                dump(path / f"invalid-pool-{time.time_ns()}.json", pool)
                prompt += evaluation_prompts.ww_pool_correction(
                    n, len(mids), len(aggs)
                )
            else:
                raise ValueError(
                    (
                        "Generated judge count/names do not match "
                        "protocol after 3 pool attempts"
                    )
                )
            dump(path / "pool.json", pool)
            out = await asyncio.gather(
                *[
                    self.agent(
                        path,
                        f"judge-{i}",
                        j["instructions"],
                        payload,
                        subset,
                        tid,
                    )
                    for i, j in enumerate(mids)
                ]
            )
            findings = [
                {
                    "node_name": j["name"],
                    "node_role": j["instructions"],
                    "output": o,
                }
                for j, o in zip(mids, out)
            ]
            dump(path / "findings.json", findings)
            final = parse(
                await self.agent(
                    path,
                    "aggregator",
                    aggs[0]["instructions"] + "\n" + W["output_schema"],
                    {**payload, "parent_nodes": findings},
                    subset,
                    tid,
                )
            )
            if not isinstance(final.get("agent"), str) or not isinstance(
                final.get("reason"), str
            ):
                raise ValueError("Invalid verdict fields")
            final["step"] = int(final["step"])
            if not 1 <= final["step"] <= len(row["history"]):
                raise ValueError("Verdict step outside trace")
            result = {"status": "ok", "prediction": final}
        except Exception as e:
            result = {
                "status": "failed",
                "error": type(e).__name__ + ": " + str(e),
            }
        result.update(
            transport_version="stream-v2",
            subset=subset,
            trace_id=tid,
            judges=n,
            seconds=time.time() - started,
            reference={
                "agent": str(row["mistake_agent"]),
                "step": int(row["mistake_step"]) + 1,
            },
        )
        dump(path / "result.json", result)
        print(subset, n, tid, result["status"], flush=True)


def prepare():
    source = Path(
        os.getenv(
            "WW_DATA_SOURCE",
            str(
                ROOT.parent
                / (
                    "AutoJudge/artifacts/iclr-table3-worktree/rebu"
                    "ttal/fixed_pool_comparison/data"
                )
            ),
        )
    )
    import shutil

    DATA.mkdir(parents=True, exist_ok=True)
    for f in ["Hand-Crafted.parquet", "Algorithm-Generated.parquet"]:
        if not (DATA / f).exists():
            shutil.copy2(source / f, DATA / f)
    sql(
        (
            "CREATE TABLE IF NOT EXISTS who_when "
            "(subset TEXT NOT NULL,trace_id TEXT NOT "
            "NULL,state_id TEXT NOT NULL,content "
            "JSONB NOT NULL,PRIMARY "
            "KEY(subset,state_id))"
        )
    )
    # COPY writes only this experiment's isolated PostgreSQL cluster.
    import csv
    import io

    buf = io.StringIO()
    w = csv.writer(buf)
    for subset, f in [
        ("hand", "Hand-Crafted.parquet"),
        ("algo", "Algorithm-Generated.parquet"),
    ]:
        for _, r in pd.read_parquet(DATA / f).iterrows():
            for i, x in enumerate(r["history"], 1):
                w.writerow(
                    [
                        subset,
                        r["question_ID"],
                        f"{r['question_ID']}_{i}",
                        json.dumps(x, ensure_ascii=False),
                    ]
                )
    # Fresh preparation only; no truncate of an existing dataset.
    if sql("SELECT count(*) FROM who_when") == "0":
        subprocess.run(
            PG + ["-c", "COPY who_when FROM STDIN WITH (FORMAT csv)"],
            input=buf.getvalue(),
            text=True,
            check=True,
            capture_output=True,
        )
    catalog = httpx.get(
        "https://openrouter.ai/api/v1/models", timeout=60
    ).json()
    dump(
        BASE / "models.json",
        {
            "retrieved_at": time.time(),
            "data": [
                m
                for m in catalog["data"]
                if m["id"] in [MODEL, "z-ai/glm-5.3", "qwen/qwen3.5-35b-a3b"]
            ],
        },
    )
    dump(
        BASE / "protocol.json",
        {
            "base_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "temperature_all_stages": 0.0,
            "intermediate_judges": [2, 3, 4, 5],
            "aggregators": 1,
            "mode": "summary+PostgreSQL retrieval",
            "summary": (
                "generated once with DeepSeek in batches of 8 "
                "steps, reused across counts/models; coverage "
                "validated"
            ),
            "aggregator_tools": True,
            "request_attempts": 3,
            "tool_round_limit": 10,
            "max_output_tokens": 1000000,
            "max_concurrent_requests": 4,
            "transport": (
                "standalone OpenRouter Chat Completions; "
                "main pool prompts and fixed parallel "
                "graph; not byte-identical to PydanticAI"
            ),
            "scoring": (
                "exact agent; one-based predictions vs "
                "reference mistake_step+1; failed traces "
                "incorrect"
            ),
            "data": {p.name: sha(p) for p in DATA.glob("*.parquet")},
            "prompt_sources": {
                str(p.relative_to(ROOT)): sha(p)
                for p in (ROOT / "src/autojudge/meta_agents/prompts").rglob(
                    "*.py"
                )
            },
        },
    )
    print("prepared PostgreSQL records:", sql("SELECT count(*) FROM who_when"))


def report(model, planned_counts=None):
    planned_counts = planned_counts or {"hand": 58, "algo": 126}
    rows = []
    for n in [2, 3, 4, 5]:
        for sub in ["hand", "algo"]:
            folder = ART / model.replace("/", "__") / f"judges-{n}" / sub
            results = [
                json.loads(p.read_text()) for p in folder.glob("*/result.json")
            ]
            if not results:
                continue
            calls = [
                json.loads(p.read_text())
                for p in folder.glob("*/calls/*.json")
            ]
            us = [x.get("response", {}).get("usage", {}) for x in calls]
            ok = [r for r in results if r["status"] == "ok"]
            total = len(results)
            denominator = planned_counts[sub]
            rows.append(
                {
                    "model": model,
                    "judges": n,
                    "subset": sub,
                    "completed": total,
                    "valid": len(ok),
                    "planned": denominator,
                    "agent_accuracy": sum(
                        agent_matches(
                            r["prediction"]["agent"], r["reference"]["agent"]
                        )
                        for r in ok
                    )
                    / denominator,
                    "step_accuracy": sum(
                        r["prediction"]["step"] == r["reference"]["step"]
                        for r in ok
                    )
                    / denominator,
                    "recorded_usd": sum(u.get("cost", 0) or 0 for u in us),
                    "input_tokens": sum(u.get("prompt_tokens", 0) for u in us),
                    "output_tokens": sum(
                        u.get("completion_tokens", 0) for u in us
                    ),
                    "retrieval_calls": len(
                        list(folder.glob("*/retrieval/*.json"))
                    ),
                    "unknown_usage_attempts": sum(not bool(u) for u in us),
                    "unknown_cost_attempts": sum(
                        u.get("cost") is None for u in us
                    ),
                }
            )
    # Reconcile shared summary preparation so judge counts have comparable
    # totals.
    for r in rows:
        folder = (
            ART
            / model.replace("/", "__")
            / f"judges-{r['judges']}"
            / r["subset"]
        )
        tids = [p.parent.name for p in folder.glob("*/result.json")]
        own_summary = 0.0
        shared_summary = 0.0
        for tid in tids:
            for p in (folder / tid / "calls").glob("*.json"):
                x = json.loads(p.read_text())
                if x["stage"].startswith("summary"):
                    own_summary += (
                        x.get("response", {}).get("usage", {}).get("cost", 0)
                        or 0
                    )
            meta = BASE / "summaries" / r["subset"] / f"{tid}.meta.json"
            if meta.exists():
                source = Path(json.loads(meta.read_text())["source_calls"])
                for p in source.glob("*.json"):
                    x = json.loads(p.read_text())
                    if x["stage"].startswith("summary"):
                        shared_summary += (
                            x.get("response", {})
                            .get("usage", {})
                            .get("cost", 0)
                            or 0
                        )
        r["evaluation_usd"] = r["recorded_usd"] - own_summary
        r["shared_summary_usd"] = shared_summary
        r["cold_total_usd"] = r["evaluation_usd"] + shared_summary
    dump(
        BASE / ("report-no-reasoning.json" if NO_REASONING else "report.json"),
        rows,
    )
    dump(
        BASE
        / (
            "report-"
            + ("no-reasoning-" if NO_REASONING else "")
            + model.replace("/", "__")
            + ".json"
        ),
        rows,
    )
    lines = [
        (
            "| Model | Judges | Subset | Completed | "
            "Valid | Agent % | Step % | Eval USD | "
            "Summary USD | Cold USD | Retrieval "
            "calls |"
        ),
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            (
                "| "
                f"{model}"
                " | "
                f"{r['judges']}"
                " | "
                f"{r['subset']}"
                " | "
                f"{r['completed']}"
                " | "
                f"{r['valid']}"
                " | "
                f"{100 * r['agent_accuracy']:.2f}"
                " | "
                f"{100 * r['step_accuracy']:.2f}"
                " | "
                f"{r['evaluation_usd']:.6f}"
                " | "
                f"{r['shared_summary_usd']:.6f}"
                " | "
                f"{r['cold_total_usd']:.6f}"
                " | "
                f"{r['retrieval_calls']}"
                " |"
            )
        )
    (
        BASE / ("report-no-reasoning.md" if NO_REASONING else "report.md")
    ).write_text("\n".join(lines) + "\n")
    for r in rows:
        print(json.dumps(r))


async def main(args):
    key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(
        os.getenv("WW_ENV_FILE", str(ROOT.parent / "AutoJudge/.env"))
    ).get("OPENROUTER_API_KEY")
    if os.getenv("WW_KEY_NAME"):
        key = dotenv_values(
            "/home/alina/.config/autojudge/provider-keys.env"
        ).get(os.environ["WW_KEY_NAME"])
    runner = Runner(key, args.model)
    try:
        for n in args.judges:
            for sub, f in [
                ("hand", "Hand-Crafted.parquet"),
                ("algo", "Algorithm-Generated.parquet"),
            ]:
                d = pd.read_parquet(DATA / f)
                if args.pilot_three:
                    d = d.head(2 if sub == "hand" else 1)
                elif args.limit:
                    d = d.head(args.limit)
                rows = [row for _, row in d.iterrows()]
                for start in range(0, len(rows), args.trace_concurrency):
                    await asyncio.gather(
                        *[
                            runner.trace(sub, row, n)
                            for row in rows[
                                start : start + args.trace_concurrency
                            ]
                        ]
                    )
            report(
                args.model,
                {"hand": 2, "algo": 1}
                if args.pilot_three
                else {
                    "hand": min(58, args.limit),
                    "algo": min(126, args.limit),
                }
                if args.limit
                else None,
            )
    finally:
        await runner.client.aclose()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "run", "report"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument(
        "--judges",
        nargs="+",
        type=int,
        choices=[2, 3, 4, 5],
        default=[2, 3, 4, 5],
    )
    ap.add_argument("--structured-outputs", action="store_true")
    ap.add_argument("--pilot-three", action="store_true")
    ap.add_argument("--artifact-tag")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"])
    ap.add_argument("--no-reasoning", action="store_true")
    ap.add_argument("--reasoning-enabled", action="store_true")
    ap.add_argument("--max-output-tokens", type=int, default=1000000)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument(
        "--trace-concurrency", type=int, choices=[1, 2, 3, 4], default=2
    )
    a = ap.parse_args()
    RETRY_FAILED = a.retry_failed
    NO_REASONING = a.no_reasoning
    REASONING_ENABLED = a.reasoning_enabled
    REASONING_EFFORT = a.reasoning_effort
    STRUCTURED_OUTPUTS = a.structured_outputs
    MAX_OUTPUT_TOKENS = a.max_output_tokens
    if NO_REASONING:
        ART = BASE / "artifacts-no-reasoning"
    if a.artifact_tag:
        ART = BASE / ("artifacts-" + a.artifact_tag)
    if a.command == "prepare":
        prepare()
    elif a.command == "report":
        report(a.model)
    else:
        asyncio.run(main(a))
