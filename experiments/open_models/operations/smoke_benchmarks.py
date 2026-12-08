"""Run isolated live smoke checks after a merge, without touching full runs."""

import argparse
import asyncio
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from autojudge.judge_eval.config import TransportSettings
from autojudge.meta_agents.prompts import evaluation
from dotenv import dotenv_values
from experiments.open_models.baselines.full_trace_comparison import FullRunner
from experiments.open_models.common.config import ExperimentConfig
from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.pumpkin import full_trace_comparison as pumpkin
from experiments.open_models.trail import glm_summary_db as trail
from experiments.open_models.ww import summary_db_runner as ww

BASE = EXPERIMENTS_DIR
DEEPSEEK = "deepseek/deepseek-v4.1-flash"
GLM = "z-ai/glm-5.3-flash"


def read(path):
    return json.loads(path.read_text())


def verified(path, run_id):
    result = read(path / "result.json")
    receipt = read(path / "langfuse-receipt.json")
    fingerprint = hashlib.sha256(
        json.dumps(result, sort_keys=True).encode()
    ).hexdigest()
    if not (
        receipt.get("verified") is True
        and receipt.get("run_id") == run_id
        and receipt.get("fingerprint") == fingerprint
    ):
        raise RuntimeError("Langfuse read-back or output fingerprint mismatch")
    return result, receipt


def usage(roots):
    calls = [read(p) for root in roots for p in root.glob("**/calls/*.json")]
    result = {
        "input_tokens": 0,
        "output_tokens": 0,
        "http_seconds": 0.0,
        "recorded_list_cost": 0.0,
        "missing_cost_calls": 0,
    }
    for call in calls:
        tokens = call.get("response", {}).get("usage", {})
        result["input_tokens"] += tokens.get("prompt_tokens", 0)
        result["output_tokens"] += tokens.get("completion_tokens", 0)
        result["http_seconds"] += call.get("seconds", 0)
        cost = tokens.get("opencode", {}).get("list_cost")
        result["recorded_list_cost"] += cost or 0
        result["missing_cost_calls"] += cost is None
    result["calls"] = len(calls)
    return result


async def retrieval_check(runner, config, subset, trace_id, state_id, table):
    fetch = ww.fetch if table == "who_when" else trail.fetch
    args = {"state_id": state_id, "table_name": table}
    assert fetch(subset, trace_id, args).get("message") == "Success"
    assert fetch(subset, "not-this-trace", args).get("content") is None
    path = config.root / "_preflight" / (subset + "-db")
    if (path / "result.json").exists():
        result, _ = verified(path, config.run_id)
        if result["status"] == "ok":
            return
    await runner.agent(
        path,
        "db-smoke",
        evaluation.db_retrieval_smoke(table),
        args,
        subset,
        trace_id,
    )
    records = [read(p) for p in (path / "retrieval").glob("*.json")]
    assert any(r["result"].get("message") == "Success" for r in records)
    result = {
        "status": "ok",
        "kind": "db_tool_smoke",
        "subset": subset,
        "benchmark": "WW" if table == "who_when" else "TRAIL",
        "run_id": config.run_id,
    }
    ww.dump(path / "result.json", result)
    await runner.tracing.publish(
        path, result, runner.model, retrospective=False
    )
    verified(path, config.run_id)


async def check_ww(subset, name, key):
    config = ExperimentConfig(BASE, name + "-ww", 2)
    filename = (
        "Hand-Crafted.parquet"
        if subset == "hand"
        else "Algorithm-Generated.parquet"
    )
    data = pd.read_parquet(BASE / "data" / filename)
    candidates = [r for _, r in data.iterrows() if len(r["history"]) > 0]
    row = min(candidates, key=lambda r: len(r["history"]))
    trace_id = str(row["question_ID"])
    settings = TransportSettings.deepseek_go()
    runner = ww.Runner(
        key,
        DEEPSEEK,
        settings=settings,
        artifact_root=config.root.parents[1],
        retry_failed=True,
    )
    try:
        await retrieval_check(
            runner, config, subset, trace_id, trace_id + "_1", "who_when"
        )
        await runner.trace(subset, row, 2)
        path = config.root / subset / trace_id
        result, receipt = verified(path, config.run_id)
        if result["status"] != "ok":
            raise RuntimeError(result.get("error", "Invalid WW result"))
        return config, path, result, receipt, asdict(settings)
    finally:
        await runner.client.aclose()


async def check_trail(name, key):
    config = ExperimentConfig(BASE, name + "-trail", 2, subsets=("gaia",))
    cases = [
        c
        for c in read(trail.PREP / "audit.json")
        if c["subset"] == "gaia" and c["summary_steps"] > 0
    ]
    case = min(cases, key=lambda c: c["summary_steps"])
    summary = read(trail.PREP / "gaia" / (case["trace_id"] + ".json"))
    settings = TransportSettings.deepseek_go(
        max_output_tokens=65536, structured_outputs=True
    )
    runner = trail.TrailRunner(key, DEEPSEEK, config=config, settings=settings)
    try:
        await retrieval_check(
            runner,
            config,
            "gaia",
            case["trace_id"],
            summary["step_by_step_summary"][0]["id"],
            "trail",
        )
        await runner.evaluate(case)
        path = config.root / "gaia" / case["trace_id"]
        result, receipt = verified(path, config.run_id)
        if result["status"] != "ok":
            raise RuntimeError(result.get("error", "Invalid TRAIL result"))
        trail.validate(result["prediction"], set(case["spans"]))
        return config, path, result, receipt, asdict(settings)
    finally:
        await runner.client.aclose()


async def check_pumpkin(name, key):
    cases = [c for c in pumpkin.cases() if c["agent_states"] > 0]
    case = min(cases, key=lambda c: c["chars"])
    config = ExperimentConfig(
        BASE, name + "-pumpkin", 2, model=GLM, subsets=("small",)
    )
    settings = TransportSettings(
        endpoint="https://api.z.ai/api/coding/paas/v4/chat/completions",
        api_model="glm-5.3-flash",
        provider="zai",
        max_output_tokens=65536,
        request_concurrency=1,
        reasoning_effort="low",
        structured_outputs=True,
    )
    runner = FullRunner(key, GLM, settings=settings)
    try:
        await pumpkin.evaluate(runner, "autojudge", case, config=config)
        path = config.root / case["subset"] / case["trace_id"]
        result, receipt = verified(path, config.run_id)
        if result["status"] != "ok":
            raise RuntimeError(result.get("error", "Invalid Pumpkin result"))
        pumpkin.binary(result["prediction"])
        return config, path, result, receipt, asdict(settings)
    finally:
        await runner.client.aclose()


async def run(name):
    keys = dotenv_values(Path.home() / ".config/autojudge/provider-keys.env")
    state = {
        "purpose": "live smoke test; not a benchmark quality estimate",
        "selection": "shortest nonempty input, independent of labels",
        "base_commit": "d4447ceefaba4dbd8af84a65ded1c19e17499566",
        "prompt_version": evaluation.PROMPT_VERSION,
        "phase": "running",
        "started": time.time(),
        "cases": {},
    }
    destination = BASE / (name + "-status.json")
    jobs = {
        "ww_hand": lambda: check_ww("hand", name, keys["OPENCODE_API_KEY"]),
        "ww_algo": lambda: check_ww("algo", name, keys["OPENCODE_API_KEY"]),
        "trail_gaia": lambda: check_trail(name, keys["OPENCODE_API_KEY"]),
        "pumpkin": lambda: check_pumpkin(name, keys["ZAI_API_KEY"]),
    }
    configs = {
        "ww_hand": ExperimentConfig(BASE, name + "-ww", 2),
        "ww_algo": ExperimentConfig(BASE, name + "-ww", 2),
        "trail_gaia": ExperimentConfig(
            BASE, name + "-trail", 2, subsets=("gaia",)
        ),
        "pumpkin": ExperimentConfig(
            BASE, name + "-pumpkin", 2, model=GLM, subsets=("small",)
        ),
    }
    for label, job in jobs.items():
        started = time.time()
        state["current"] = label
        state["cases"][label] = {
            "status": "running",
            "root": str(configs[label].root),
            "run_id": configs[label].run_id,
        }
        ww.dump(destination, state)
        try:
            async with asyncio.timeout(900):
                config, path, result, receipt, settings = await job()
            state["cases"][label] = {
                "status": "ok",
                "root": str(config.root),
                "run_id": config.run_id,
                "trace_id": path.name,
                "subset": result.get("subset", path.parent.name),
                "seconds": time.time() - started,
                "verdict": result["prediction"],
                "settings": settings,
                "langfuse": receipt,
                "usage": usage(
                    [
                        path,
                        config.root
                        / "_preflight"
                        / (path.parent.name + "-db"),
                    ]
                ),
            }
        except Exception as error:
            state["cases"][label] = {
                **state["cases"][label],
                "status": "failed",
                "error": type(error).__name__ + ": " + str(error),
                "seconds": time.time() - started,
            }
        ww.dump(destination, state)
        print(
            json.dumps({label: state["cases"][label]}, ensure_ascii=False),
            flush=True,
        )
    state["phase"] = (
        "complete"
        if all(c["status"] == "ok" for c in state["cases"].values())
        else "finished_with_errors"
    )
    state["wall_seconds"] = time.time() - state["started"]
    ww.dump(destination, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "status"))
    parser.add_argument("--name", default="postmerge-smoke-20261208")
    args = parser.parse_args()
    if args.action == "run":
        asyncio.run(run(args.name))
    else:
        print(
            json.dumps(
                read(BASE / (args.name + "-status.json")), ensure_ascii=False
            )
        )
