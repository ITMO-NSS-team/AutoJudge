"""Audited WW judge-count sweeps on OpenCode Go."""

import argparse
import asyncio
import hashlib
import json
import statistics
import time

import pandas as pd
from autojudge.judge_eval.config import TransportSettings
from dotenv import dotenv_values
from experiments.open_models.common.config import ExperimentConfig
from experiments.open_models.tracking.ww_judge_count_results import HEADERS
from experiments.open_models.ww import summary_db_runner as engine
from experiments.open_models.ww.scoring import SCORING_VERSION, agent_matches

BASE = engine.BASE
MODEL = "deepseek/deepseek-v4.1-flash"
DATASETS = [
    ("hand", "Hand-Crafted.parquet", 58),
    ("algo", "Algorithm-Generated.parquet", 126),
]


def default_config(n: int) -> ExperimentConfig:
    return ExperimentConfig(
        BASE, f"ww-deepseek-go-summary-db-judges-{n}-20261208", n
    )


def paths(n, config=None):
    config = config or default_config(n)
    if not set(config.subsets) <= {entry[0] for entry in DATASETS}:
        raise ValueError("Unknown Who&When subset")
    if n != config.judges:
        raise ValueError("Judge count does not match experiment configuration")
    return config.tag, config.root, config.run_id


def stats(n, phase=None, started=None, *, config=None, **extra):
    config = config or default_config(n)
    tag, root, rid = paths(n, config)
    p = BASE / (tag + "-status.json")
    old = json.loads(p.read_text()) if p.exists() else {}
    start = started or old.get("started", time.time())
    groups = {}
    project = None
    for sub, _, total in DATASETS:
        if sub not in config.subsets:
            continue
        results = []
        verified = 0
        lat = []
        strict_agent = strict_joint = aa = sa = ja = 0
        for f in (root / sub).glob("*/result.json"):
            r = json.loads(f.read_text())
            results.append(r)
            rp = f.parent / "langfuse-receipt.json"
            if rp.exists():
                receipt = json.loads(rp.read_text())
                project = receipt.get("project_name")
                verified += (
                    receipt.get("verified") is True
                    and receipt.get("run_id") == rid
                    and receipt.get("fingerprint")
                    == hashlib.sha256(
                        json.dumps(r, sort_keys=True).encode()
                    ).hexdigest()
                )
            if r["status"] == "ok":
                a = agent_matches(
                    r["prediction"]["agent"], r["reference"]["agent"]
                )
                s = r["prediction"]["step"] == r["reference"]["step"]
                exact = r["prediction"]["agent"] == r["reference"]["agent"]
                aa += a
                sa += s
                ja += a and s
                strict_agent += exact
                strict_joint += exact and s
                lat.append(r["seconds"])
        cost = http = 0
        inp = out = calls = missing = 0
        stages = {}
        missing_stages = {}
        for f in (root / sub).glob("*/calls/*.json"):
            r = json.loads(f.read_text())
            u = r.get("response", {}).get("usage", {})
            v = u.get("opencode", {}).get("list_cost")
            stage = r.get("stage", "other")
            g = "judges" if stage.startswith("judge-") else stage
            if stage.startswith("summary"):
                raise RuntimeError(
                    "Unexpected summarization call in frozen-input condition"
                )
            calls += 1
            missing += v is None
            missing_stages[g] = missing_stages.get(g, 0) + (v is None)
            cost += v or 0
            stages[g] = stages.get(g, 0) + (v or 0)
            http += r.get("seconds", 0)
            inp += u.get("prompt_tokens", 0)
            out += u.get("completion_tokens", 0)
        groups[sub] = {
            "planned": total,
            "observed": len(results),
            "valid": sum(r["status"] == "ok" for r in results),
            "failed": sum(r["status"] != "ok" for r in results),
            "verified": verified,
            "agent_correct": aa,
            "step_correct": sa,
            "joint_correct": ja,
            "strict_agent_correct": strict_agent,
            "strict_joint_correct": strict_joint,
            "mean_successful_trace_seconds": statistics.mean(lat)
            if lat
            else None,
            "median_successful_trace_seconds": statistics.median(lat)
            if lat
            else None,
            "api_equivalent_usd": cost if calls > missing else None,
            "stage_cost_api_equivalent_usd": stages,
            "stage_missing_cost_calls": missing_stages,
            "calls": calls,
            "missing_cost_calls": missing,
            "http_seconds_sum": http,
            "input_tokens": inp,
            "output_tokens": out,
        }
    wall = time.time() - start
    if phase is None and old.get("phase") in [
        "complete",
        "pilot_failed",
        "blocked",
        "finished_with_errors",
    ]:
        wall = old.get("wall_seconds", wall)
    state = {
        **old,
        "phase": phase or old.get("phase", "prepared"),
        "run_id": rid,
        "model": MODEL,
        "judges": n,
        "aggregators": 1,
        "started": start,
        "updated": time.time(),
        "wall_seconds": wall,
        "scoring_version": SCORING_VERSION,
        "project_name": project,
        "counts": groups,
        **extra,
    }
    if phase is not None:
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(p)
    return state


async def launch(n, *, config=None):
    config = config or default_config(n)
    tag, root, rid = paths(n, config)
    datasets = [entry for entry in DATASETS if entry[0] in config.subsets]
    cases = []
    audit = []
    for sub, fn, total in datasets:
        df = pd.read_parquet(BASE / "data" / fn)
        assert len(df) == total
        for _, row in df.iterrows():
            tid = str(row["question_ID"])
            sp = BASE / "summaries" / sub / (tid + ".json")
            s = json.loads(sp.read_text())
            ids = [f"{tid}_{i}" for i in range(1, len(row["history"]) + 1)]
            assert [step["state_id"] for step in s["steps"]] == ids
            assert (
                engine.fetch(
                    sub, tid, {"table_name": "who_when", "state_id": ids[0]}
                ).get("message")
                == "Success"
            )
            assert (
                engine.fetch(
                    sub,
                    "not-this-trace",
                    {"table_name": "who_when", "state_id": ids[0]},
                ).get("content")
                is None
            )
            cases.append((sub, row))
            audit.append(
                {
                    "subset": sub,
                    "trace_id": tid,
                    "summary_sha256": engine.sha(sp),
                    "steps": len(ids),
                }
            )
    engine.dump(BASE / (tag + "-input-audit.json"), audit)
    status_path = BASE / (tag + "-status.json")
    started = (
        json.loads(status_path.read_text())["started"]
        if status_path.exists()
        else time.time()
    )
    engine.dump(
        BASE / (tag + "-protocol.json"),
        {
            "run_id": rid,
            "model": MODEL,
            "api_model": "deepseek-v4.1-flash",
            "provider": "OpenCode Go Plus",
            "endpoint": (
                "https://opencode.ai/inference/go/openai/v1/chat/completions"
            ),
            "temperature": 0,
            "reasoning": {"enabled": True},
            "max_output_tokens": 1000000,
            "intermediate_judges": n,
            "aggregators": 1,
            "pool": "per-trace",
            "access": "frozen summary+PostgreSQL DB tool",
            "counts": {sub: total for sub, _, total in datasets},
            "trace_concurrency": 1,
            "max_requests_per_process": 4,
            "judge_concurrency": (
                "parallel up to request slots; 6-judge "
                "condition queues beyond 4 slots"
            ),
            "parallel_conditions": ([3, 6] if n in [3, 6] else [n]),
            "comparison_judge_counts": [1, 2, 3, 6],
            "pilot": (
                "2 Hand+1 Algo"
                if len(datasets) == 2
                else "3 " + datasets[0][0]
            )
            + ", up to 2 passes; LF output/fingerprint/tags gate full run",
            "full_trace_passes": 3,
            "http_attempts": 3,
            "tool_rounds": 10,
            "pool_validation_attempts": 3,
            "scoring": SCORING_VERSION
            + (
                " agent+joint, exact step; fixed "
                "denominators, invalid outputs wrong; strict "
                "counts retained"
            ),
            "input_audit_sha256": engine.sha(
                BASE / (tag + "-input-audit.json")
            ),
            "runner_sha256": engine.sha(BASE / "ww/summary_db_runner.py"),
            "prompt_version": engine.evaluation_prompts.PROMPT_VERSION,
            "prompt_appendices_sha256": engine.sha(
                engine.ROOT / "src/autojudge/meta_agents/prompts/evaluation.py"
            ),
            "taxonomy_schema_sha256": engine.sha(
                engine.ROOT
                / (
                    "src/autojudge/meta_agents/prompts/output_sche"
                    "ma_prompts/ww_bench.py"
                )
            ),
            "summarization": (
                "frozen existing inputs, generation excluded from cost/time"
            ),
            "timing": (
                "per-trace successful attempt includes "
                "pool+judges+aggregator+DB/retries; "
                "series wall includes pilot and retries, "
                "queue/LF; HTTP sum overlaps parallel "
                "judges, excludes slot waiting"
            ),
            "cost": (
                "API-equivalent "
                "usage.opencode.list_cost, not "
                "subscription payment; all retained "
                "calls incl failed/retried, stage "
                "breakdown; missing usage explicit"
            ),
            "resume": (
                "successful answers preserved; each "
                "failed-only retry can generate a new "
                "per-trace pool, as in prior WW condition"
            ),
        },
    )
    runner = engine.Runner(
        dotenv_values("/home/alina/.config/autojudge/provider-keys.env")[
            "OPENCODE_API_KEY"
        ],
        MODEL,
        settings=TransportSettings.deepseek_go(),
        artifact_root=root.parents[1],
        retry_failed=True,
    )
    assert (
        runner.endpoint
        == "https://opencode.ai/inference/go/openai/v1/chat/completions"
        and runner.api_model == "deepseek-v4.1-flash"
    )

    async def evaluate(sub, row, phase):
        p = root / sub / str(row["question_ID"]) / "result.json"
        if p.exists() and json.loads(p.read_text())["status"] == "ok":
            return
        stats(
            n,
            phase,
            started,
            current={"subset": sub, "trace_id": str(row["question_ID"])},
            config=config,
        )
        await runner.trace(sub, row, n)
        print(json.dumps(stats(n, phase, started, config=config)), flush=True)

    pilot = (
        (
            [c for c in cases if c[0] == "hand"][:2]
            + [c for c in cases if c[0] == "algo"][:1]
        )
        if len(datasets) == 2
        else cases[:3]
    )
    try:
        for _ in range(2):
            for sub, row in pilot:
                await evaluate(sub, row, "pilot_three")
            results = []
            for sub, row in pilot:
                p = root / sub / str(row["question_ID"])
                r = json.loads((p / "result.json").read_text())
                receipt = json.loads((p / "langfuse-receipt.json").read_text())
                results.append(
                    r["status"] == "ok"
                    and receipt.get("verified") is True
                    and receipt.get("run_id") == rid
                    and receipt.get("fingerprint")
                    == hashlib.sha256(
                        json.dumps(r, sort_keys=True).encode()
                    ).hexdigest()
                )
            if all(results):
                break
        else:
            stats(n, "pilot_failed", started, config=config)
            return
        for attempt in range(1, 4):
            for sub, row in cases:
                await evaluate(sub, row, "running")
            s = stats(n, "running", started, attempt=attempt, config=config)
            if all(
                g["valid"] == g["verified"] == g["planned"]
                for g in s["counts"].values()
            ):
                stats(
                    n, "complete", started, sheet_sync="pending", config=config
                )
                return
        stats(
            n,
            "finished_with_errors",
            started,
            sheet_sync="pending",
            config=config,
        )
    except Exception as e:
        stats(
            n,
            "blocked",
            started,
            error=type(e).__name__ + ": " + str(e),
            config=config,
        )
        raise
    finally:
        await runner.client.aclose()


def tracker(n, *, config=None):
    config = config or default_config(n)
    s = stats(n, config=config)
    groups = list(s["counts"].values())
    planned = sum(g["planned"] for g in groups)
    known = any(g["api_equivalent_usd"] is not None for g in groups)
    cost = sum(g["api_equivalent_usd"] or 0 for g in groups)
    stages = {
        stage: sum(
            g["stage_cost_api_equivalent_usd"].get(stage, 0) for g in groups
        )
        for stage in ["pool", "judges", "aggregator"]
    }
    complete = all(g["valid"] == g["verified"] == g["planned"] for g in groups)

    def metric(sub, key):
        g = s["counts"].get(sub)
        return g[key] / g["planned"] if g else "—"

    coverage = "; ".join(
        f"{sub} valid {g['valid']}/{g['planned']} observed {g['observed']}"
        for sub, g in s["counts"].items()
    )
    strict = "; ".join(
        (
            f"{sub}"
            " strict AA "
            f"{g['strict_agent_correct']}"
            "/"
            f"{g['planned']}"
            ", strict Joint "
            f"{g['strict_joint_correct']}"
            "/"
            f"{g['planned']}"
        )
        for sub, g in s["counts"].items()
    )
    notes = (
        f"{s['phase']}"
        "; "
        f"{coverage}"
        "; LF verified "
        f"{sum((g['verified'] for g in groups))}"
        "/"
        f"{planned}"
        ". OpenCode Go DeepSeek t0 reasoning enabled; "
        f"{n}"
        "+1 per-trace; max 1M, frozen summary+DB. "
        f"{SCORING_VERSION}"
        "; fixed planned denominators, errors wrong. "
        f"{strict}"
        ". HTTP sum overlaps parallel requests; wall "
        "includes LF/pilot/retries. Cost≈USD "
        "list_cost, not subscription payment; "
        "excludes summarization. Missing cost calls"
        f"{sum((g['missing_cost_calls'] for g in groups))}"
        ". Fresh independent run; prior answers not "
        "reused."
    )
    label = "Who&When " + "+".join(
        f"{sub}{g['planned']}" for sub, g in s["counts"].items()
    )
    row = [
        label,
        s["project_name"] or "Langfuse: trace pending",
        s["run_id"],
        "08.12.2026",
        "Codex",
        f"OpenCode Go; summary+DB; per-trace;{n} judges+aggregator",
        n,
        MODEL,
        MODEL,
        MODEL,
        "agent, step, reason",
        metric("hand", "agent_correct"),
        metric("hand", "step_correct"),
        metric("algo", "agent_correct"),
        metric("algo", "step_correct"),
        cost if known else "TBD",
        cost / planned if known else "TBD",
        s["wall_seconds"] / 86400,
        notes,
        sum(g["input_tokens"] for g in groups),
        sum(g["output_tokens"] for g in groups),
        metric("hand", "joint_correct"),
        metric("algo", "joint_correct"),
        sum(g["http_seconds_sum"] for g in groups) / 86400,
        *(
            stages[k] if known else "TBD"
            for k in ["pool", "judges", "aggregator"]
        ),
        "Готовые summary; подготовка не включена",
        json.dumps(
            {
                sub: g["stage_missing_cost_calls"]
                for sub, g in s["counts"].items()
            }
        ),
    ]
    assert len(row) == 29
    return {
        "headers": HEADERS,
        "row": row,
        "run_id": s["run_id"],
        "phase": s["phase"],
        "complete": complete,
        "counts": s["counts"],
        "split_cost_per_trace": {
            sub: (
                g["api_equivalent_usd"] / g["planned"]
                if g["api_equivalent_usd"] is not None
                else "TBD"
            )
            for sub, g in s["counts"].items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["run", "status", "tracker"])
    p.add_argument("--judges", type=int, choices=[1, 3, 6], required=True)
    a = p.parse_args()
    if a.action == "run":
        asyncio.run(launch(a.judges))
    elif a.action == "status":
        print(json.dumps(stats(a.judges)))
    else:
        print(json.dumps(tracker(a.judges), ensure_ascii=False))
