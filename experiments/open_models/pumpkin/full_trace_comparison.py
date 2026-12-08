"""Pumpkin full-trace comparison on Z.ai: configured6-rubric ensemble
vs AutoJudge2+1.
"""

import argparse
import ast
import asyncio
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path

from autojudge.meta_agents.prompts import evaluation as evaluation_prompts
from autojudge.meta_agents.prompts.output_schema_prompts import pumpkin_bench
from experiments.open_models.baselines import full_trace_comparison as full
from experiments.open_models.tracking.run_identity_and_costs import identity

BASE = full.BASE
MODEL = full.MODEL
DATA = Path("/home/alina/Desktop/codegen-agent-eval/traces/pumpkin")
SOURCE = Path("/home/alina/Desktop/pumpkin")
PREP = BASE / "pumpkin-full-prepared"
METRICS = {
    "TOOL_SELECTION": "TOOL_SELECTION_PROMPT",
    "MAS_COMPLEXITY": "MAS_COMPLEXITY_PROMPT_BASE_TEMPLATE",
    "MAS_TASK_COMPLETION": "MAS_TASK_COMPLETION_PROMPT",
    "MAS_API_ISSUES": "MAS_API_ISSUES_PROMPT_BASE_TEMPLATE",
    "MAS_ENVIRONMENT_SETUP_ERRORS": (
        "MAS_ENVIRONMENT_SETUP_ERRORS_PROMPT_BASE_TEMPLATE"
    ),
    "TOOL_PERFORMANCE": "TOOL_PERFORMANCE_PROMPT_BASE_TEMPLATE",
}


def load_prompts():
    expected = {m.lower() for m in METRICS}
    for name in [
        "ghost_local_annotation_6metrics_small.yaml",
        "ghost_local_annotation_6metrics_large.yaml",
    ]:
        selected = set(
            re.findall(
                r"^\s+-\s+(\w+)\s*$",
                (SOURCE / "configs" / name).read_text(),
                re.M,
            )
        ) - {"mas_summarizer"}
        assert selected == expected, "Source6-metric config changed: " + name
    ns = {}
    for name in ["all_prompts_v2.py", "individual.py", "mas.py", "special.py"]:
        p = SOURCE / "src/maseval/prompts" / name
        for node in ast.parse(p.read_text()).body:
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        ns[t.id] = node.value.value
    return ns


P = load_prompts()
BASELINE_AGGREGATOR = "MAS_SUMMARIZER_PROMPT_BASE_TEMPLATE_BIN"
RUBRIC = vars(pumpkin_bench)


def setup(method):
    variant = "authors6" if method == "authors" else method
    tag = f"full-pumpkin-{variant}-glm53-flash-zai-low"
    root = (
        BASE
        / ("artifacts-" + tag)
        / MODEL.replace("/", "__")
        / ("judges-6" if method == "authors" else "judges-2")
    )
    return tag, root, identity(root)["run_id"]


def pack(x):
    return json.dumps(
        x, ensure_ascii=False, separators=(",", ":"), default=str
    )


def prepare():
    sys.path.insert(0, str(SOURCE / "src"))
    from maseval.traces import parse_trace

    index = json.loads((DATA / "trace_index.json").read_text())
    groups = {}
    for sub, folder in [("small", "small_mas"), ("large", "big_mas")]:
        for p in (DATA.parent / "summaries/Pumpkin" / folder).glob("*.json"):
            assert p.stem not in groups
            groups[p.stem] = sub
    audit = []
    parse_empty = []
    extra = {
        "gt",
        "label_answer",
        "answer_exact_match",
        "label_source",
        "reference_answer",
        "expected_answer",
        "is_correct",
    }

    def scrub(x):
        if isinstance(x, dict):
            return {k: scrub(v) for k, v in x.items() if k not in extra}
        if isinstance(x, list):
            return [scrub(y) for y in x]
        return x

    def obj(d):
        return types.SimpleNamespace(
            **{
                re.sub(r"(?<!^)(?=[A-Z])", "_", k).lower(): v
                for k, v in d.items()
            }
        )

    for task in index["tasks"]:
        for tr in task["traces"]:
            tid = tr["trace_id"]
            sub = groups[tid]
            src = DATA / "clean" / (tid + ".json")
            raw = json.loads(src.read_text())
            hits = collections.Counter()
            raw = scrub(full.trail.clean(raw, hits))
            trace = obj(raw["trace"])
            trace.observations = [obj(o) for o in raw["trace"]["observations"]]
            normalized = parse_trace(trace, source="langfuse").model_dump(
                mode="json", exclude_none=True
            )
            normalized = scrub(full.trail.clean(normalized, hits))
            question = (DATA / task["instruction_path"]).read_text()
            normalized["user_query"] = question
            payload = {
                "task_instruction": question,
                "raw_trace": raw,
                "evaluation_input": normalized,
            }
            text = pack(payload)
            dest = PREP / sub / (tid + ".json")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text)
            if not normalized.get("agent_states"):
                parse_empty.append(tid)
            assert tr["answer_exact_match"] in [True, False] and isinstance(
                tr["answer_exact_match"], bool
            )
            audit.append(
                {
                    "subset": sub,
                    "trace_id": tid,
                    "task_id": task["task_id"],
                    "input_path": str(dest),
                    "input_sha256": full.engine.sha(dest),
                    "source_sha256": full.engine.sha(src),
                    "reference": int(tr["answer_exact_match"]),
                    "label_source": index["label_source"],
                    "chars": len(text),
                    "agent_states": len(normalized.get("agent_states") or []),
                    "redacted": dict(hits),
                }
            )
    assert len(audit) == 328 and len(groups) == 328
    full.engine.dump(PREP / "audit.json", audit)
    commit = subprocess.check_output(
        ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True
    ).strip()
    for method in ["authors", "autojudge"]:
        tag, root, rid = setup(method)
        full.engine.dump(
            BASE / (tag + "-protocol.json"),
            {
                "run_id": rid,
                "benchmark": "PUMPKIN",
                "provider": "Z.ai Coding Plan subscription",
                "endpoint": (
                    "https://api.z.ai/api/coding/paas/v4/chat/completions"
                ),
                "api_model": "glm-5.3-flash",
                "temperature": 0,
                "reasoning": "low; thinking enabled",
                "max_output_tokens": 65536,
                "global_request_concurrency": 1,
                "method": method,
                "judges": 6 if method == "authors" else 2,
                "aggregators": 1,
                "pool": "fixed6 configured rubric ensemble"
                if method == "authors"
                else "per-trace generated",
                "input": (
                    "full sanitized raw trace + lossless "
                    "source-derived EvaluationInput; no "
                    "summaries, no tools"
                ),
                "same_inputs": True,
                "label_source": index["label_source"],
                "label_rule": index["label_rule"],
                "split_counts": dict(
                    collections.Counter(c["subset"] for c in audit)
                ),
                "input_audit_sha256": full.engine.sha(PREP / "audit.json"),
                "source_repo": "https://github.com/conspol/pumpkin",
                "source_commit": commit,
                "source_prompt_hashes": {
                    n: full.engine.sha(SOURCE / "src/maseval/prompts" / n)
                    for n in [
                        "all_prompts_v2.py",
                        "individual.py",
                        "mas.py",
                        "special.py",
                    ]
                },
                "source_configs": {
                    n: full.engine.sha(SOURCE / "configs" / n)
                    for n in [
                        "ghost_local_annotation_6metrics_small.yaml",
                        "ghost_local_annotation_6metrics_large.yaml",
                    ]
                },
                "baseline_metrics": METRICS,
                "baseline_aggregator": BASELINE_AGGREGATOR,
                "baseline_adaptation": (
                    "Pinned current authors6-config prompts; "
                    "standalone transport, full common input "
                    "includes raw trace and original "
                    "normalizer EvaluationInput. Composition "
                    "pinned from "
                    "ghost_local_annotation_6metrics_small/la"
                    "rge.yaml. Not a byte-identical Maseval "
                    "runtime replay."
                ),
                "empty_state_traces": parse_empty,
                "cost": (
                    "subscription allocation unknown; no "
                    "summarization; retained retries included"
                ),
            },
        )
        state(method, "prepared")
    print(
        "prepared",
        len(audit),
        "counts",
        dict(collections.Counter(c["subset"] for c in audit)),
        "empty states",
        len(parse_empty),
        "max chars",
        max(c["chars"] for c in audit),
        flush=True,
    )


def cases():
    return json.loads((PREP / "audit.json").read_text())


def counts(method):
    _, root, rid = setup(method)
    out = []
    for sub, total in [("small", 165), ("large", 163)]:
        ok = failed = verified = 0
        for p in (root / sub).glob("*/result.json"):
            r = json.loads(p.read_text())
            ok += r["status"] == "ok"
            failed += r["status"] != "ok"
            rp = p.parent / "langfuse-receipt.json"
            if rp.exists():
                d = json.loads(rp.read_text())
                verified += (
                    d.get("verified") is True
                    and d.get("run_id") == rid
                    and d.get("fingerprint")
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
            }
        )
    return out


def state(method, phase, **kw):
    tag, _, rid = setup(method)
    full.engine.dump(
        BASE / (tag + "-status.json"),
        {
            "phase": phase,
            "run_id": rid,
            "method": method,
            "time": time.time(),
            **kw,
        },
    )


def binary(d):
    if (
        not isinstance(d, dict)
        or d.get("score") not in ["ideal", "poor"]
        or not isinstance(d.get("justification"), str)
    ):
        raise ValueError("Expected binary score ideal/poor and justification")
    return d


async def evaluate(runner, method, c, *, config=None):
    if config is None:
        _, root, rid = setup(method)
    else:
        root, rid = config.root, config.run_id
    path = root / c["subset"] / c["trace_id"]
    rp = path / "result.json"
    if rp.exists():
        r = json.loads(rp.read_text())
        if r["status"] == "ok":
            await runner.tracing.publish(path, r, MODEL, retrospective=False)
            return
        rp.rename(path / f"result-previous-{time.time_ns()}.json")
    text = Path(c["input_path"]).read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == c["input_sha256"]
    payload = json.loads(text)
    started = time.time()
    full.engine.dump(
        path / "input-manifest.json",
        {
            "canonical_input_path": c["input_path"],
            "input_sha256": c["input_sha256"],
            "tools": False,
        },
    )
    try:
        if method == "authors":
            findings = {}
            for i, (name, promptname) in enumerate(METRICS.items()):
                cache = path / "fixed-judge-outputs" / (name + ".json")
                if cache.exists():
                    d = json.loads(cache.read_text())
                else:
                    m = await runner.call(
                        path,
                        f"judge-{i}",
                        [
                            {"role": "system", "content": P[promptname]},
                            {"role": "user", "content": text},
                        ],
                        False,
                    )
                    d = full.engine.parse(m["content"])
                scores = d.get("scores", d) if isinstance(d, dict) else d
                if isinstance(scores, dict):
                    scores = [scores]
                if not isinstance(scores, list):
                    raise ValueError(
                        "Metric scores must be a list/object: " + name
                    )
                converted = []
                for score in scores:
                    if (
                        not isinstance(score, dict)
                        or score.get("score") not in ["ideal", "fair", "poor"]
                        or not isinstance(score.get("justification"), str)
                    ):
                        raise ValueError("Invalid metric score: " + name)
                    converted.append(
                        {
                            "item_id": score.get(
                                "item_id",
                                score.get(
                                    "state_id",
                                    score.get("policy_id", "overall_score"),
                                ),
                            ),
                            "score": score["score"],
                            "justification": score["justification"],
                        }
                    )
                findings[name] = {"metric_name": name, "scores": converted}
                full.engine.dump(cache, findings[name])
            full.engine.dump(path / "findings.json", findings)
            m = await runner.call(
                path,
                "aggregator",
                [
                    {
                        "role": "system",
                        "content": P[
                            "MAS_SUMMARIZER_PROMPT_BASE_TEMPLATE_BIN"
                        ],
                    },
                    {
                        "role": "user",
                        "content": pack(
                            {
                                **findings,
                                "mas_answer": payload["raw_trace"].get(
                                    "mas_response", ""
                                ),
                            }
                        ),
                    },
                ],
                False,
            )
            final = binary(full.engine.parse(m["content"]))
        else:
            prompt = full.engine.P[
                "DEFAULT_POOL_INSTRUCT_EXTENDED_no_db_tool"
            ].substitute(
                taxonomy=RUBRIC["taxonomy"],
                judge_output_format=RUBRIC["output_schema"],
                examples=full.engine.P["examples_no_tools"],
            ) + (evaluation_prompts.PUMPKIN_POOL_REQUIREMENT)
            for _ in range(3):
                pool = full.engine.parse(
                    await runner.agent(
                        path, "pool", prompt, payload, "pumpkin"
                    )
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
                full.engine.dump(
                    path / (f"invalid-pool-{time.time_ns()}.json"), pool
                )
                prompt += evaluation_prompts.PUMPKIN_POOL_CORRECTION
            else:
                raise ValueError("Invalid generated pool")
            full.engine.dump(path / "pool.json", pool)
            out = await asyncio.gather(
                *(
                    runner.agent(
                        path,
                        (f"judge-{i}"),
                        j["instructions"],
                        payload,
                        "pumpkin",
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
                for j, o in zip(mids, out)
            ]
            full.engine.dump(path / "findings.json", findings)
            final = binary(
                full.engine.parse(
                    await runner.agent(
                        path,
                        "aggregator",
                        aggs[0]["instructions"]
                        + "\n"
                        + RUBRIC["output_schema"],
                        {**payload, "parent_nodes": findings},
                        "pumpkin",
                    )
                )
            )
        r = {"status": "ok", "prediction": final}
    except Exception as e:
        r = {"status": "failed", "error": type(e).__name__ + ": " + str(e)}
    r.update(
        benchmark="PUMPKIN",
        run_id=rid,
        method=method,
        subset=c["subset"],
        trace_id=c["trace_id"],
        seconds=time.time() - started,
        reference=c["reference"],
        input_sha256=c["input_sha256"],
    )
    full.engine.dump(rp, r)
    await runner.tracing.publish(path, r, MODEL, retrospective=False)
    print(
        method,
        c["subset"],
        c["trace_id"],
        r["status"],
        r.get("error", ""),
        flush=True,
    )


async def launch(method):
    full.engine.REASONING_EFFORT = "low"
    full.engine.MAX_OUTPUT_TOKENS = 65536
    full.engine.STRUCTURED_OUTPUTS = method == "autojudge"
    os.environ.update(
        WW_API_ENDPOINT="https://api.z.ai/api/coding/paas/v4/chat/completions",
        WW_API_MODEL="glm-5.3-flash",
        WW_PROVIDER="zai",
        WW_REQUEST_CONCURRENCY="1",
    )
    runner = full.FullRunner(
        full.engine.dotenv_values(
            ("/home/alina/.config/autojudge/provider-keys.env")
        )["ZAI_API_KEY"],
        MODEL,
    )
    cs = cases()
    pilot = [c for c in cs if c["subset"] == "small"][:2] + [
        next(c for c in cs if c["subset"] == "large")
    ]
    try:
        state(method, "pilot_three")
        for attempt in range(2):
            for c in pilot:
                await evaluate(runner, method, c)
            _, root, _ = setup(method)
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
            state(method, "pilot_failed", counts=counts(method))
            return
        for attempt in range(1, 5):
            state(
                method,
                "full_grid",
                attempt=attempt,
                pilot_valid=3,
                counts=counts(method),
            )
            for c in cs:
                await evaluate(runner, method, c)
            n = counts(method)
            if all(x["valid"] == x["expected"] == x["verified"] for x in n):
                state(method, "complete", counts=n)
                return
        state(method, "needs_inspection", counts=counts(method))
    except Exception as e:
        state(
            method,
            "runtime_or_tracing_failure",
            error=str(e),
            counts=counts(method),
        )
        raise
    finally:
        await runner.client.aclose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "run", "status"])
    p.add_argument("--method", choices=["authors", "autojudge"])
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "status":
        print(json.dumps(counts(a.method)))
    else:
        asyncio.run(launch(a.method))
