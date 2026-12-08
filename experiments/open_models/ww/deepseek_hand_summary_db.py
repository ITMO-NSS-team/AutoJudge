"Fresh sequential Hand run, OpenCode subscription, frozen summaries and DB."

import asyncio
import hashlib
import json
import os
import statistics
import time

import pandas as pd
from dotenv import dotenv_values
from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.tracking.run_identity_and_costs import identity
from experiments.open_models.ww import summary_db_runner as run
from experiments.open_models.ww.scoring import agent_matches, field_matches

BASE = EXPERIMENTS_DIR
TAG = "deepseek-go-hand-summary-db-20261207"


def save(s, x):
    run.dump(BASE / (TAG + "-" + s + ".json"), x)


def snapshot(root, start, phase):
    results = [
        json.loads(p.read_text()) for p in root.glob("hand/*/result.json")
    ]
    receipts = [
        json.loads(p.read_text())
        for p in root.glob("hand/*/langfuse-receipt.json")
    ]
    calls = [
        json.loads(p.read_text()) for p in root.glob("hand/*/calls/*.json")
    ]
    good = [r for r in results if r["status"] == "ok"]
    times = [r["seconds"] for r in good]
    out = {
        "phase": phase,
        "run_id": identity(root)["run_id"],
        "started": start,
        "updated": time.time(),
        "wall_seconds": time.time() - start,
        "planned": 58,
        "observed": len(results),
        "valid": len(good),
        "verified": sum(r.get("verified", False) for r in receipts),
        "agent_correct": sum(
            agent_matches(r["prediction"]["agent"], r["reference"]["agent"])
            for r in good
        ),
        "step_correct": sum(
            r["prediction"]["step"] == r["reference"]["step"] for r in good
        ),
        "joint_correct": sum(
            all(field_matches(r, k) for k in ["agent", "step"]) for r in good
        ),
        "http_seconds_sum": sum(c.get("seconds", 0) for c in calls),
        "evaluation_seconds_sum": sum(r["seconds"] for r in results),
        "per_trace_mean_seconds": statistics.mean(times) if times else None,
        "per_trace_median_seconds": statistics.median(times)
        if times
        else None,
        "subscription_cost_usd": None,
    }
    save("status", out)
    return out


async def main():
    os.environ.update(
        WW_API_ENDPOINT=(
            "https://opencode.ai/inference/go/openai/v1/chat/completions"
        ),
        WW_API_MODEL="deepseek-v4.1-flash",
        WW_PROVIDER="go",
        WW_REQUEST_CONCURRENCY="4",
    )
    run.REASONING_ENABLED = True
    run.NO_REASONING = False
    run.RETRY_FAILED = True
    run.MAX_OUTPUT_TOKENS = 1000000
    run.ART = BASE / ("artifacts-" + TAG)
    root = run.ART / run.MODEL.replace("/", "__") / "judges-2"
    df = pd.read_parquet(BASE / "data/Hand-Crafted.parquet")
    assert len(df) == 58
    cases = []
    for _, row in df.iterrows():
        tid = str(row["question_ID"])
        sp = BASE / "summaries/hand" / (tid + ".json")
        summary = json.loads(sp.read_text())
        expected = [f"{tid}_{i}" for i in range(1, len(row["history"]) + 1)]
        assert [s["state_id"] for s in summary["steps"]] == expected, tid
        assert (
            run.fetch(
                "hand",
                tid,
                {"state_id": expected[0], "table_name": "who_when"},
            ).get("message")
            == "Success"
        )
        cases.append(
            {
                "trace_id": tid,
                "summary_sha256": hashlib.sha256(sp.read_bytes()).hexdigest(),
            }
        )
    started = time.time()
    save(
        "protocol",
        {
            "run_id": identity(root)["run_id"],
            "started": started,
            "model": run.MODEL,
            "api_model": os.environ["WW_API_MODEL"],
            "endpoint": os.environ["WW_API_ENDPOINT"],
            "temperature": 0,
            "reasoning_enabled": True,
            "max_tokens": 1000000,
            "intermediate_judges": 2,
            "aggregators": 1,
            "pool": "per-trace",
            "access": (
                "frozen summary + PostgreSQL tool; no summarization calls"
            ),
            "trace_concurrency": 1,
            "judge_concurrency": "parallel",
            "pilot": 3,
            "cases": cases,
            "timing": (
                "per-trace result.seconds includes pool, "
                "judges, aggregator, DB and retries; "
                "HTTP sum excludes queue and telemetry, "
                "parallel calls overlap; series wall "
                "includes LF read-back"
            ),
            "cost": "subscription USD unknown; exclude shared summarization",
        },
    )
    key = dotenv_values(("/home/alina/.config/autojudge/provider-keys.env"))[
        "OPENCODE_API_KEY"
    ]
    runner = run.Runner(key, run.MODEL)
    try:
        for i, (_, row) in enumerate(df.iterrows()):
            snapshot(root, started, "pilot" if i < 3 else "running")
            await runner.trace("hand", row, 2)
            current = json.loads(
                (
                    root / "hand" / str(row["question_ID"]) / "result.json"
                ).read_text()
            )
            state = snapshot(root, started, "pilot" if i < 2 else "running")
            print(json.dumps(state), flush=True)
            if i < 3 and current["status"] != "ok":
                snapshot(root, started, "pilot_failed")
                return
        snapshot(
            root,
            started,
            "complete" if state["valid"] == 58 else "finished_with_errors",
        )
    except Exception as e:
        state = snapshot(root, started, "blocked")
        state["error"] = type(e).__name__ + ": " + str(e)
        save("status", state)
        raise
    finally:
        await runner.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
