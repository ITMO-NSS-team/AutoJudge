"Pinned WW authors All-at-Once, Qwen/OpenRouter, paired raw/summary inputs."

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import time

import httpx
import pandas as pd
from experiments.open_models.baselines import summary_author_judges as authors
from experiments.open_models.tracking.run_identity_and_costs import identity
from experiments.open_models.ww import summary_db_runner as engine
from experiments.open_models.ww.scoring import agent_matches, field_matches

BASE = engine.BASE
MODEL = "qwen/qwen3.8-27b"


def setup(mode):
    tag = f"authors-ww-qwen38-27b-{mode}-20261207"
    root = BASE / ("artifacts-" + tag) / MODEL.replace("/", "__") / "judges-1"
    return tag, root, identity(root)["run_id"]


def cases(mode):
    if mode == "summary":
        return authors.cases("ww")
    out = []
    for subset, f in [
        ("hand", "Hand-Crafted.parquet"),
        ("algo", "Algorithm-Generated.parquet"),
    ]:
        for _, row in pd.read_parquet(BASE / "data" / f).iterrows():
            tid = str(row["question_ID"])
            speaker = "role" if subset == "hand" else "name"
            history = row["history"].tolist()
            # Exact original author rendering of every raw content field,
            # without cleaning,
            # truncation, summarization or step selection. Reference/answer
            # never supplied.
            rendered = {
                "steps": [
                    {
                        "agent": e.get(speaker, "Unknown Agent"),
                        "summary": e.get("content", ""),
                    }
                    for e in history
                ]
            }
            out.append(
                {
                    "subset": subset,
                    "trace_id": tid,
                    "messages": authors.ww_messages(row["question"], rendered),
                    "steps": len(history),
                    "reference": {
                        "agent": str(row["mistake_agent"]),
                        "step": int(row["mistake_step"]) + 1,
                    },
                    "raw_history_sha256": hashlib.sha256(
                        json.dumps(
                            history, ensure_ascii=False, default=str
                        ).encode()
                    ).hexdigest(),
                }
            )
    return out


def parse_verdict(text):
    try:
        return authors.parse_output("ww", text)
    except ValueError:
        # Presentation-only amendment: strip Markdown bold delimiters, retain
        # values.
        return authors.parse_output("ww", text.replace("**", ""))


def status(mode, phase, started, **extra):
    tag, root, rid = setup(mode)
    groups = []
    calls = []
    for subset, n in [("hand", 58), ("algo", 126)]:
        rs = [
            json.loads(p.read_text())
            for p in (root / subset).glob("*/result.json")
        ]
        receipts = [
            json.loads(p.read_text())
            for p in (root / subset).glob("*/langfuse-receipt.json")
        ]
        good = [r for r in rs if r["status"] == "ok"]
        groups.append(
            {
                "subset": subset,
                "planned": n,
                "observed": len(rs),
                "valid": len(good),
                "verified": sum(
                    r.get("verified", False) and r.get("run_id") == rid
                    for r in receipts
                ),
                "agent_correct": sum(
                    agent_matches(
                        r["prediction"]["agent"], r["reference"]["agent"]
                    )
                    for r in good
                ),
                "step_correct": sum(
                    r["prediction"]["step"] == r["reference"]["step"]
                    for r in good
                ),
                "joint_correct": sum(
                    all(field_matches(r, k) for k in ["agent", "step"])
                    for r in good
                ),
            }
        )
    for p in root.glob("**/calls/*.json"):
        calls.append(json.loads(p.read_text()))
    s = {
        "phase": phase,
        "run_id": rid,
        "started": started,
        "updated": time.time(),
        "wall_seconds": time.time() - started,
        "counts": groups,
        "http_seconds_sum": sum(c.get("seconds", 0) for c in calls),
        **extra,
    }
    engine.dump(BASE / (tag + "-status.json"), s)
    return s


async def launch(mode):
    tag, root, rid = setup(mode)
    cs = cases(mode)
    started = time.time()
    prior = BASE / (tag + "-status.json")
    if prior.exists():
        started = json.loads(prior.read_text()).get("started", started)
    os.environ.update(
        WW_API_ENDPOINT="https://openrouter.ai/api/v1/chat/completions",
        WW_API_MODEL=MODEL,
        WW_PROVIDER="openrouter",
        WW_REQUEST_CONCURRENCY="4",
    )
    engine.REASONING_ENABLED = True
    engine.REASONING_EFFORT = "low"
    engine.NO_REASONING = False
    engine.MAX_OUTPUT_TOKENS = 65536
    engine.STRUCTURED_OUTPUTS = False
    metadata = httpx.get(
        "https://openrouter.ai/api/v1/models", timeout=40
    ).json()["data"]
    model = next(m for m in metadata if m["id"] == MODEL)
    engine.dump(
        BASE / (tag + "-protocol.json"),
        {
            "run_id": rid,
            "conference": "ICDE",
            "model": MODEL,
            "provider": "OpenRouter",
            "endpoint": os.environ["WW_API_ENDPOINT"],
            "temperature": 0,
            "reasoning": {"enabled": True, "effort": "low"},
            "max_tokens": 65536,
            "judge_count": 1,
            "aggregator_count": 0,
            "pool": "none",
            "access": mode + " only; no DB/tools",
            "raw_input": (
                "all raw history content in original authors "
                "dialogue rendering, no truncation/cleaning"
            )
            if mode == "raw"
            else "frozen shared summaries, no regeneration",
            "method": (
                "WW authors All-at-Once; original prompt and "
                "parser; answer slot empty"
            ),
            "source_commit": subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(authors.WW_SOURCE.parents[2]),
                    "rev-parse",
                    "HEAD",
                ],
                text=True,
            ).strip(),
            "source_sha256": engine.sha(authors.WW_SOURCE),
            "parser_amendment": (
                "Original parser first; if formatting "
                "fails, remove Markdown ** delimiters "
                "only and retry same parser. Preserve "
                "raw output and prior strict failure. No "
                "model correction prompts."
            ),
            "model_metadata": model,
            "planned": {"hand": 58, "algo": 126},
            "retries": (
                "3 HTTP attempts, pilot at most2 passes, full "
                "at most4 failed-only passes; keep all "
                "attempts"
            ),
            "indexing": (
                "authors step0 converted+1 once; reference mistake_step+1"
            ),
            "timing": (
                "per-trace seconds and series wall include "
                "retries; HTTP sum excludes queue/LF, "
                "parallel calls overlap"
            ),
        },
    )
    engine.dump(
        BASE / (tag + "-input-audit.json"),
        [
            {k: v for k, v in c.items() if k not in ["messages", "reference"]}
            | {
                "messages_sha256": hashlib.sha256(
                    json.dumps(c["messages"], ensure_ascii=False).encode()
                ).hexdigest()
            }
            for c in cs
        ],
    )
    key = engine.dotenv_values("/home/alina/Desktop/AutoJudge/.env")[
        "OPENROUTER_API_KEY"
    ]
    runner = engine.Runner(key, MODEL)
    phase = "pilot_three"

    async def evaluate(c):
        path = root / c["subset"] / c["trace_id"]
        rp = path / "result.json"
        if rp.exists():
            old = json.loads(rp.read_text())
            if old["status"] == "ok":
                return
            rp.rename(path / f"result-previous-{time.time_ns()}.json")
        engine.dump(
            path / "input.json",
            {"messages": c["messages"], "access": mode, "tools": False},
        )
        t = time.time()
        try:
            cached = path / "raw-output.json"
            reuse = False
            if cached.exists():
                m = json.loads(cached.read_text())
                try:
                    cached_prediction = parse_verdict(m["content"])
                    reuse = 1 <= cached_prediction["step"] <= c["steps"]
                except (ValueError, TypeError, KeyError):
                    pass
            if not reuse:
                m = await runner.call(path, "judge-0", c["messages"], False)
                engine.dump(cached, m)
            prediction = parse_verdict(m["content"])
            if not 1 <= prediction["step"] <= c["steps"]:
                raise ValueError("WW prediction step outside raw trace")
            result = {"status": "ok", "prediction": prediction}
        except Exception as e:
            result = {
                "status": "failed",
                "error": type(e).__name__ + ": " + str(e),
            }
        result.update(
            benchmark="WW",
            method="authors-" + mode,
            run_id=rid,
            subset=c["subset"],
            trace_id=c["trace_id"],
            judges=1,
            seconds=time.time() - t,
            reference=c["reference"],
        )
        engine.dump(rp, result)
        await runner.tracing.publish(path, result, MODEL, retrospective=False)
        print(
            json.dumps(
                {
                    "subset": c["subset"],
                    "trace_id": c["trace_id"],
                    "status": result["status"],
                    "seconds": result["seconds"],
                    "error": result.get("error"),
                }
            ),
            flush=True,
        )
        status(mode, phase, started)

    try:
        status(mode, phase, started)
        pilot = cs[:2] + [next(c for c in cs if c["subset"] == "algo")]
        for attempt in range(2):
            for c in pilot:
                await evaluate(c)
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
            status(mode, "pilot_failed", started)
            return
        phase = "running"
        for attempt in range(1, 5):
            for i in range(0, len(cs), 4):
                await asyncio.gather(*(evaluate(c) for c in cs[i : i + 4]))
            s = status(mode, phase, started, attempt=attempt)
            if all(
                g["valid"] == g["planned"] == g["verified"]
                for g in s["counts"]
            ):
                status(mode, "complete", started, sheet_sync="pending")
                return
        status(mode, "finished_with_errors", started, sheet_sync="pending")
    except Exception as e:
        status(
            mode, "blocked", started, error=type(e).__name__ + ": " + str(e)
        )
        raise
    finally:
        await runner.client.aclose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["raw", "summary"])
    a = p.parse_args()
    asyncio.run(launch(a.mode))
