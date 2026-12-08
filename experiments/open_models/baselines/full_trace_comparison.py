"Matched full-trace, no-tools comparison: authors vs AutoJudge2+aggregator."

import argparse
import asyncio
import collections
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import httpx
import pandas as pd
import tiktoken
from autojudge.meta_agents.prompts import evaluation as evaluation_prompts
from experiments.open_models.baselines import summary_author_judges as authors
from experiments.open_models.tracking.run_identity_and_costs import identity
from experiments.open_models.trail import glm_summary_db as trail
from experiments.open_models.ww import summary_db_runner as engine

BASE = engine.BASE
MODEL = authors.MODEL
PREP = BASE / "full-trace-prepared"


def setup(kind, method):
    tag = f"full-{kind}-{method}-glm53-flash-zai-low"
    root = (
        BASE
        / ("artifacts-" + tag)
        / MODEL.replace("/", "__")
        / ("judges-1" if method == "authors" else "judges-2")
    )
    return tag, root, identity(root)["run_id"]


def pack(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def prepare():
    audit = []
    enc = tiktoken.get_encoding("cl100k_base")
    for sub, f in [
        ("hand", "Hand-Crafted.parquet"),
        ("algo", "Algorithm-Generated.parquet"),
    ]:
        for _, r in pd.read_parquet(BASE / "data" / f).iterrows():
            tid = str(r["question_ID"])
            hits = collections.Counter()
            history = trail.clean(r["history"].tolist(), hits)
            data = {"question": r["question"], "history": history}
            text = pack(data)
            p = PREP / "ww" / sub / (tid + ".json")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            audit.append(
                {
                    "kind": "ww",
                    "subset": sub,
                    "trace_id": tid,
                    "canonical_path": str(p),
                    "input_sha256": engine.sha(p),
                    "chars": len(text),
                    "estimated_cl100k_tokens": len(
                        enc.encode(text, disallowed_special=())
                    ),
                    "removed": dict(hits),
                    "reference": {
                        "agent": str(r["mistake_agent"]),
                        "step": int(r["mistake_step"]) + 1,
                    },
                    "steps": len(history),
                }
            )
    for sub, _, folder, _, _ in trail.GROUPS:
        for p in sorted((trail.SOURCE / "data" / folder).glob("*.json")):
            hits = collections.Counter()
            data = trail.clean(json.loads(p.read_text()), hits)
            text = pack(data)
            dest = PREP / "trail" / sub / p.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text)
            spans = {s["span_id"] for s in trail.flatten(data["spans"])}
            audit.append(
                {
                    "kind": "trail",
                    "subset": sub,
                    "trace_id": p.stem,
                    "canonical_path": str(dest),
                    "input_sha256": engine.sha(dest),
                    "source_sha256": engine.sha(p),
                    "chars": len(text),
                    "estimated_cl100k_tokens": len(
                        enc.encode(text, disallowed_special=())
                    ),
                    "removed": dict(hits),
                    "spans": sorted(spans),
                }
            )
    engine.dump(PREP / "audit.json", audit)
    models = httpx.get(
        "https://openrouter.ai/api/v1/models", timeout=30
    ).json()["data"]
    model = next(m for m in models if m["id"] == MODEL)
    engine.dump(
        PREP / "model-metadata.json",
        {"checked_at": time.time(), "model": model},
    )
    for kind in ["ww", "trail"]:
        cs = [x for x in audit if x["kind"] == kind]
        print(
            kind,
            "cases",
            len(cs),
            "max estimated tokens",
            max(x["estimated_cl100k_tokens"] for x in cs),
            "max chars",
            max(x["chars"] for x in cs),
            flush=True,
        )
        for method in ["authors", "autojudge"]:
            tag, root, rid = setup(kind, method)
            source = (
                authors.WW_SOURCE if kind == "ww" else authors.TRAIL_SOURCE
            )
            engine.dump(
                BASE / (tag + "-protocol.json"),
                {
                    "run_id": rid,
                    "conference": "ICDE",
                    "kind": kind,
                    "method": method,
                    "model": MODEL,
                    "temperature": 0,
                    "reasoning": {"enabled": True, "effort": "low"},
                    "max_output_tokens": 65536,
                    "context_length": model["context_length"],
                    "full_trace": True,
                    "summarization": False,
                    "tools": False,
                    "judge_count": 1 if method == "authors" else 2,
                    "aggregator_count": 0 if method == "authors" else 1,
                    "pool": "none"
                    if method == "authors"
                    else "per-trace fixed parallel graph",
                    "canonical_input_audit_sha256": engine.sha(
                        PREP / "audit.json"
                    ),
                    "canonical_inputs_shared_across_methods": True,
                    "serialization": (
                        "lossless minified JSON; no "
                        "truncation/chunking; annotation and "
                        "reference-answer fields redacted "
                        "recursively"
                    ),
                    "original_author_source": str(source),
                    "original_author_source_sha256": engine.sha(source),
                    "author_prompts_modified": False,
                    "ww_indexing": (
                        "authors0-based normalized+1; "
                        "AutoJudge1-based; reference0-based+1"
                    ),
                    "retries": (
                        "3 HTTP attempts; 4 failed-only passes; "
                        "AutoJudge pool/schema correction<=3 as "
                        "existing implementation; authors no "
                        "corrective prompts"
                    ),
                    "token_estimates": (
                        "cl100k diagnostic only, not GLM tokenizer; "
                        "actual provider usage retained"
                    ),
                    "source_commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], text=True
                    ).strip(),
                    "counts": {
                        s: sum(c["subset"] == s for c in cs)
                        for s in sorted({c["subset"] for c in cs})
                    },
                },
            )
            state(kind, method, "prepared")


def cases(kind):
    return [
        c
        for c in json.loads((PREP / "audit.json").read_text())
        if c["kind"] == kind
    ]


def state(kind, method, phase, **kw):
    tag, _, rid = setup(kind, method)
    engine.dump(
        BASE / (tag + "-status.json"),
        {
            "phase": phase,
            "run_id": rid,
            "kind": kind,
            "method": method,
            "time": time.time(),
            **kw,
        },
    )


def counts(kind, method):
    _, root, rid = setup(kind, method)
    out = []
    for sub, total in (
        [("hand", 58), ("algo", 126)]
        if kind == "ww"
        else [("gaia", 117), ("swebench", 31)]
    ):
        ok = failed = verified = context_errors = 0
        for p in (root / sub).glob("*/result.json"):
            r = json.loads(p.read_text())
            ok += r["status"] == "ok"
            failed += r["status"] != "ok"
            context_errors += bool(r.get("permanent_context_limit"))
            rp = p.parent / "langfuse-receipt.json"
            if rp.exists():
                info = json.loads(rp.read_text())
                verified += (
                    info.get("verified") is True
                    and info.get("run_id") == rid
                    and info.get("fingerprint")
                    == hashlib.sha256(
                        json.dumps(r, sort_keys=True).encode()
                    ).hexdigest()
                )
        out.append(
            {
                "subset": sub,
                "expected": total,
                "valid": ok,
                "failed": failed,
                "verified": verified,
                "context_errors": context_errors,
            }
        )
    return out


class FullRunner(engine.Runner):
    async def call(self, path, stage, messages, tools=False):
        if tools:
            raise AssertionError("Tools forbidden in full-trace condition")
        # Shared subscription concurrency1 across all four tmux processes.
        with (BASE / "zai-full-trace-request.lock").open("a") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.5)
            try:
                m = await super().call(path, stage, messages, False)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        if m.get("tool_calls"):
            raise ValueError("Provider returned an unrequested tool call")
        return m

    async def agent(self, path, stage, instructions, payload, kind):
        instructions += evaluation_prompts.FULL_TRACE_INSTRUCTIONS
        if stage == "pool":
            instructions += evaluation_prompts.FULL_TRACE_POOL_BREVITY
        elif kind == "ww" and stage.startswith("judge-"):
            instructions += evaluation_prompts.FULL_TRACE_JUDGE_BREVITY
        elif kind == "ww" and stage == "aggregator":
            instructions += evaluation_prompts.FULL_TRACE_AGGREGATOR_BREVITY
        m = await self.call(
            path,
            stage,
            [
                {"role": "system", "content": instructions},
                {"role": "user", "content": pack(payload)},
            ],
            False,
        )
        return m["content"]


async def evaluate(runner, kind, method, c):
    _, root, rid = setup(kind, method)
    path = root / c["subset"] / c["trace_id"]
    rp = path / "result.json"
    if rp.exists():
        old = json.loads(rp.read_text())
        if old["status"] == "ok" or old.get("permanent_context_limit"):
            await runner.tracing.publish(path, old, MODEL, retrospective=False)
            return
        rp.rename(path / f"result-previous-{time.time_ns()}.json")
    raw = Path(c["canonical_path"]).read_text()
    assert hashlib.sha256(raw.encode()).hexdigest() == c["input_sha256"]
    data = json.loads(raw)
    started = time.time()
    engine.dump(
        path / "input-manifest.json",
        {
            "canonical_path": c["canonical_path"],
            "input_sha256": c["input_sha256"],
            "full_trace": True,
            "tools": False,
        },
    )
    try:
        if method == "authors":
            if kind == "ww":
                speaker = "role" if c["subset"] == "hand" else "name"
                history = {
                    "steps": [
                        {
                            "agent": e.get(speaker, "Unknown Agent"),
                            "summary": e.get("content", ""),
                        }
                        for e in data["history"]
                    ]
                }
                messages = authors.ww_messages(data["question"], history)
            else:
                messages = authors.trail_messages(data, serialized=raw)
            engine.dump(
                path / "input.json",
                {
                    "messages": messages,
                    "canonical_input_sha256": c["input_sha256"],
                },
            )
            m = await runner.call(path, "judge-0", messages, False)
            engine.dump(path / "raw-output.json", m)
            final = authors.parse_output(kind, m["content"])
        else:
            schema = engine.W if kind == "ww" else trail.T
            if kind == "ww":
                payload = {
                    "query": data["question"],
                    "history_for_evaluating": {
                        "steps": [
                            {
                                "state_id": (f"{c['trace_id']}_{i}"),
                                "step": i,
                                "content": e,
                            }
                            for i, e in enumerate(data["history"], 1)
                        ]
                    },
                }
            else:
                payload = {
                    "query": (evaluation_prompts.TRAIL_FULL_QUERY),
                    "history_for_evaluating": data,
                    "valid_span_ids": c["spans"],
                }
            engine.dump(path / "input.json", payload)
            prompt = engine.P[
                "DEFAULT_POOL_INSTRUCT_EXTENDED_no_db_tool"
            ].substitute(
                taxonomy=schema["taxonomy"],
                judge_output_format=schema["output_schema"],
                examples=engine.P["examples_no_tools"],
            )
            prompt += evaluation_prompts.FULL_TRACE_POOL_REQUIREMENT
            for _ in range(3):
                pool = engine.parse(
                    await runner.agent(path, "pool", prompt, payload, kind)
                )
                pool = pool["judges"] if isinstance(pool, dict) else pool
                mids = [j for j in pool if j["name"] != "FINAL_AGGREGATOR"]
                aggs = [j for j in pool if j["name"] == "FINAL_AGGREGATOR"]
                if (
                    len(mids) == 2
                    and len(aggs) == 1
                    and len({j["name"] for j in pool}) == 3
                    and all(not j.get("mcp_tools") for j in pool)
                ):
                    break
                engine.dump(path / f"invalid-pool-{time.time_ns()}.json", pool)
                prompt += evaluation_prompts.FULL_TRACE_POOL_CORRECTION
            else:
                raise ValueError("Invalid pool after3 attempts")
            engine.dump(path / "pool.json", pool)
            outputs = await asyncio.gather(
                *(
                    runner.agent(
                        path, (f"judge-{i}"), j["instructions"], payload, kind
                    )
                    for i, j in enumerate(mids)
                )
            )
            findings = [
                {
                    "node_name": j["name"],
                    "node_role": j["instructions"],
                    "output": o,
                }
                for j, o in zip(mids, outputs)
            ]
            engine.dump(path / "findings.json", findings)
            instructions = (
                aggs[0]["instructions"] + "\n" + schema["output_schema"]
            )
            fp = {**payload, "parent_nodes": findings}
            if kind == "trail":
                instructions += (
                    evaluation_prompts.TRAIL_FULL_TAXONOMY_PREFIX
                    + pack(trail.CATEGORIES)
                    + (evaluation_prompts.TRAIL_FULL_LOCATION_RULES)
                )
            for _ in range(3 if kind == "trail" else 1):
                final = engine.parse(
                    await runner.agent(
                        path, "aggregator", instructions, fp, kind
                    )
                )
                try:
                    if kind == "trail":
                        trail.validate(final, set(c["spans"]))
                    else:
                        if not isinstance(
                            final.get("agent"), str
                        ) or not isinstance(final.get("reason"), str):
                            raise ValueError("Invalid WW verdict")
                        final["step"] = int(final["step"])
                        if not 1 <= final["step"] <= c["steps"]:
                            raise ValueError("WW step outside trace")
                    break
                except ValueError as e:
                    engine.dump(
                        path / f"invalid-verdict-{time.time_ns()}.json",
                        {"prediction": final, "error": str(e)},
                    )
                    fp = {
                        **fp,
                        "previous_invalid_verdict": final,
                        "validation_error": str(e),
                        "correction": (
                            evaluation_prompts.TRAIL_FULL_VERDICT_CORRECTION
                        ),
                    }
            else:
                raise ValueError(
                    ("Invalid verdict after schema correction attempts")
                )
        result = {"status": "ok", "prediction": final}
    except Exception as e:
        result = {
            "status": "failed",
            "error": type(e).__name__ + ": " + str(e),
        }
        import re

        failures = []
        for file in path.glob("calls/*.json"):
            record = json.loads(file.read_text())
            body = pack(record.get("response", {}))
            if record.get("status") in [400, 413] and re.search(
                (
                    "context.{0,30}(length|limit|window)|maxi"
                    "mum.{0,20}token|too many "
                    "tokens|reduce.{0,20}(length|tokens)|inpu"
                    "t size exceeds|payload too "
                    "large|request.{0,20}too large|prompt "
                    "exceeds max length"
                ),
                body,
                re.I,
            ):
                failures.append(file.name)
        if failures:
            result.update(
                permanent_context_limit=True,
                context_error_artifacts=failures,
                input_limit_note=(
                    "Provider context or request-size rejection; no truncation"
                ),
            )
    result.update(
        benchmark=kind.upper(),
        method=method + "-full-trace-no-tools",
        run_id=rid,
        subset=c["subset"],
        trace_id=c["trace_id"],
        judges=1 if method == "authors" else 2,
        seconds=time.time() - started,
        canonical_input_sha256=c["input_sha256"],
    )
    if kind == "ww":
        result["reference"] = c["reference"]
    engine.dump(rp, result)
    await runner.tracing.publish(path, result, MODEL, retrospective=False)
    print(
        kind,
        method,
        c["subset"],
        c["trace_id"],
        result["status"],
        result.get("error", ""),
        flush=True,
    )


async def launch(kind, method):
    tag, root, rid = setup(kind, method)
    engine.REASONING_EFFORT = "low"
    engine.MAX_OUTPUT_TOKENS = 65536
    engine.STRUCTURED_OUTPUTS = method == "autojudge"
    cs = cases(kind)
    os.environ["WW_API_ENDPOINT"] = (
        "https://api.z.ai/api/coding/paas/v4/chat/completions"
    )
    os.environ["WW_API_MODEL"] = "glm-5.3-flash"
    os.environ["WW_PROVIDER"] = "zai"
    os.environ["WW_REQUEST_CONCURRENCY"] = "1"
    key = engine.dotenv_values(
        ("/home/alina/.config/autojudge/provider-keys.env")
    )["ZAI_API_KEY"]
    runner = FullRunner(key, MODEL)
    assert (
        runner.endpoint
        == ("https://api.z.ai/api/coding/paas/v4/chat/completions")
        and runner.api_model == "glm-5.3-flash"
    )
    protocol = BASE / (tag + "-protocol.json")
    if not protocol.exists():
        old_protocol = json.loads(
            (
                BASE / (f"full-{kind}-{method}-glm53-flash-low-protocol.json")
            ).read_text()
        )
        old_protocol.update(
            run_id=rid,
            provider="Z.ai Coding Plan subscription",
            endpoint=runner.endpoint,
            api_model=runner.api_model,
            provider_switch="Fresh run; no OpenRouter outputs reused",
            global_request_concurrency=1,
            subscription_cost="Unknown allocation, not zero",
            provider_limits=(
                "Discover on Z.ai; OpenRouter 8MB limit does "
                "not apply by assumption"
            ),
        )
        engine.dump(protocol, old_protocol)
    pilot = cs[:2] + [next(c for c in cs if c["subset"] != cs[0]["subset"])]
    try:
        state(kind, method, "pilot_three")
        for attempt in range(2):
            for c in pilot:
                await evaluate(runner, kind, method, c)
            # Export verifies fingerprint/tags; additionally assert no model
            # request ever carried tools.
            if all(
                json.loads(
                    (
                        root / c["subset"] / c["trace_id"] / "result.json"
                    ).read_text()
                )["status"]
                == "ok"
                for c in pilot
            ):
                break
        else:
            state(kind, method, "pilot_failed", counts=counts(kind, method))
            return
        if kind == "trail":
            largest = max(cs, key=lambda c: c["estimated_cl100k_tokens"])
            await evaluate(runner, kind, method, largest)
        for p in root.glob("**/calls/*.json"):
            assert (
                not json.loads(p.read_text()).get("request", {}).get("tools")
            )
        for attempt in range(1, 5):
            state(
                kind,
                method,
                "full_grid",
                attempt=attempt,
                pilot_valid=3,
                counts=counts(kind, method),
            )
            for start in range(0, len(cs), 2):
                await asyncio.gather(
                    *(
                        evaluate(runner, kind, method, c)
                        for c in cs[start : start + 2]
                    )
                )
            n = counts(kind, method)
            if any(x["context_errors"] for x in n) and all(
                x["valid"] + x["context_errors"]
                == x["expected"]
                == x["verified"]
                for x in n
            ):
                state(
                    kind,
                    method,
                    "finished_with_context_limits",
                    counts=n,
                    sheet_sync="pending",
                )
                return
            if all(x["valid"] == x["expected"] == x["verified"] for x in n):
                state(kind, method, "complete", counts=n, sheet_sync="pending")
                return
        state(kind, method, "needs_inspection", counts=counts(kind, method))
    except Exception as e:
        state(
            kind,
            method,
            "runtime_or_tracing_failure",
            error=type(e).__name__ + ": " + str(e),
            counts=counts(kind, method),
        )
        raise
    finally:
        await runner.client.aclose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "run", "status"])
    p.add_argument("--kind", choices=["ww", "trail"])
    p.add_argument("--method", choices=["authors", "autojudge"])
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "status":
        print(json.dumps(counts(a.kind, a.method)))
    else:
        asyncio.run(launch(a.kind, a.method))
