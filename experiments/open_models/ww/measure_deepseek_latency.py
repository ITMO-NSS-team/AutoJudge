"Ten fresh sequential evaluations; exclude summaries and separate LF export."

import asyncio
import hashlib
import json
import os
import time
from statistics import mean, median

import pandas as pd
from dotenv import dotenv_values
from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.ww import summary_db_runner as run

BASE = EXPERIMENTS_DIR
TAG = "deepseek-go-latency-20261204"


def save(name, obj):
    (BASE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2))


async def main():
    os.environ.update(
        WW_API_ENDPOINT=(
            "https://opencode.ai/inference/go/openai/v1/chat/completions"
        ),
        WW_API_MODEL="deepseek-v4.1-flash",
        WW_PROVIDER="go",
    )
    run.REASONING_ENABLED = True
    run.MAX_OUTPUT_TOKENS = 1000000
    run.RETRY_FAILED = True
    run.ART = BASE / ("artifacts-" + TAG)
    key = dotenv_values(("/home/alina/.config/autojudge/provider-keys.env"))[
        "OPENCODE_API_KEY"
    ]
    selected = []
    for subset, fname in [
        ("hand", "Hand-Crafted.parquet"),
        ("algo", "Algorithm-Generated.parquet"),
    ]:
        df = pd.read_parquet(BASE / "data" / fname)
        df = (
            df.assign(step_count=df["history"].map(len))
            .sort_values(["step_count", "question_ID"])
            .reset_index(drop=True)
        )
        for quantile in [0.1, 0.3, 0.5, 0.7, 0.9]:
            row = df.iloc[round((len(df) - 1) * quantile)]
            tid = str(row["question_ID"])
            summary = BASE / "summaries" / subset / f"{tid}.json"
            if not summary.exists():
                raise RuntimeError("Missing prepared summary: " + tid)
            selected.append(
                (
                    subset,
                    row,
                    {
                        "subset": subset,
                        "trace_id": tid,
                        "steps": int(row["step_count"]),
                        "length_quantile": quantile,
                        "summary_sha256": hashlib.sha256(
                            summary.read_bytes()
                        ).hexdigest(),
                    },
                )
            )
    save(
        TAG + "-protocol.json",
        {
            "model": run.MODEL,
            "endpoint": os.environ["WW_API_ENDPOINT"],
            "temperature": 0,
            "reasoning": True,
            "max_tokens": 1000000,
            "intermediate_judges": 2,
            "aggregators": 1,
            "trace_concurrency": 1,
            "judge_concurrency": "parallel",
            "summarization": "excluded; frozen summaries required",
            "latency": (
                "result.seconds: start evaluation to "
                "final verdict, includes retries/DB/pool "
                "generation; LF read-back separate"
            ),
            "selection": (
                "five length quantiles per split, independent "
                "of labels/predictions"
            ),
            "cases": [x[2] for x in selected],
        },
    )
    old_file = BASE / (TAG + "-report.json")
    old_cases = (
        json.loads(old_file.read_text()).get("cases", [])
        if old_file.exists()
        else []
    )
    runner = run.Runner(key, run.MODEL)
    results = []
    try:
        for subset, row, meta in selected:
            save(
                TAG + "-status.json",
                {
                    "phase": "running",
                    "done": len(results),
                    "total": 10,
                    "current": meta,
                    "started": time.time(),
                },
            )
            prior_cases = old_cases
            prior = next(
                (
                    x
                    for x in prior_cases
                    if x["trace_id"] == meta["trace_id"]
                    and x["subset"] == subset
                    and x["status"] == "ok"
                ),
                None,
            )
            t = time.perf_counter()
            await runner.trace(subset, row, 2)
            wall = time.perf_counter() - t
            path = (
                run.ART
                / run.MODEL.replace("/", "__")
                / "judges-2"
                / subset
                / meta["trace_id"]
            )
            result = json.loads((path / "result.json").read_text())
            receipt = json.loads((path / "langfuse-receipt.json").read_text())
            if prior:
                wall = prior["evaluation_plus_telemetry_seconds"]
            previous_failed_seconds = sum(
                json.loads(p.read_text()).get("seconds", 0)
                for p in path.glob("result-previous-*.json")
            )
            item = {
                **meta,
                "previous_failed_attempt_seconds": previous_failed_seconds,
                "status": result["status"],
                "evaluation_seconds": result["seconds"],
                "evaluation_plus_telemetry_seconds": wall,
                "telemetry_overhead_seconds": max(0, wall - result["seconds"]),
                "langfuse_verified": receipt["verified"],
                "langfuse_url": receipt["url"],
                "error": result.get("error"),
            }
            results.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
            summary = {}
            for sub in ["hand", "algo"]:
                vals = [
                    r["evaluation_seconds"]
                    for r in results
                    if r["subset"] == sub
                ]
                if vals:
                    summary[sub] = {
                        "n": len(vals),
                        "valid": sum(
                            r["status"] == "ok"
                            for r in results
                            if r["subset"] == sub
                        ),
                        "mean_seconds": mean(vals),
                        "median_seconds": median(vals),
                        "min_seconds": min(vals),
                        "max_seconds": max(vals),
                        "mean_seconds_including_failed_attempts": mean(
                            r["evaluation_seconds"]
                            + r.get("previous_failed_attempt_seconds", 0)
                            for r in results
                            if r["subset"] == sub
                        ),
                    }
            save(TAG + "-report.json", {"cases": results, "summary": summary})
        save(
            TAG + "-status.json",
            {
                "phase": "complete",
                "done": len(results),
                "total": 10,
                "summary": summary,
            },
        )
    finally:
        await runner.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
