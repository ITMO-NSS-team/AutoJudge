"""AutoJudge TRAIL frozen-summary+DB repeat on the OpenCode Go subscription."""

import argparse
import asyncio
import hashlib
import json
import statistics
import time
from pathlib import Path

from autojudge.judge_eval.config import TransportSettings
from autojudge.meta_agents.prompts import evaluation as evaluation_prompts
from dotenv import dotenv_values
from experiments.open_models.common.config import ExperimentConfig
from experiments.open_models.tracking.run_identity_and_costs import identity
from experiments.open_models.trail import glm_summary_db as trail
from experiments.open_models.ww import summary_db_runner as engine

BASE = engine.BASE
TAG = "trail-deepseek-go-summary-db-judges-2-20261207"
MODEL = "deepseek/deepseek-v4.1-flash"
POOL_MODE = "per-trace"
JUDGE_COUNT = 2
RUN_DATE = "07.12.2026"
ROOT = BASE / ("artifacts-" + TAG) / MODEL.replace("/", "__") / "judges-2"
RUN_ID = identity(ROOT)["run_id"]
STATUS = BASE / (TAG + "-status.json")
PROTOCOL = BASE / (TAG + "-protocol.json")


DEFAULT_CONFIG = ExperimentConfig(
    BASE, TAG, 2, subsets=("gaia",), date=RUN_DATE
)


class TrailExperiment:
    """One immutable run configuration and its runner; no imported module
    mutation.
    """

    def __init__(
        self, config=DEFAULT_CONFIG, *, runner_class=trail.TrailRunner
    ):
        if config.subsets != ("gaia",):
            raise ValueError(
                "This TRAIL experiment is GAIA-only; SWE-bench is excluded"
            )
        self.config = config
        self.runner_class = runner_class
        self.groups = tuple(g for g in trail.GROUPS if g[0] in config.subsets)
        self.settings = TransportSettings.deepseek_go(
            max_output_tokens=65536, structured_outputs=True
        )

    def snapshot(self, phase=None, started=None, persist=True, **extra):
        old = (
            json.loads(self.config.status_path.read_text())
            if self.config.status_path.exists()
            else {}
        )
        start = started or old.get("started", time.time())
        groups = {}
        for sub, *_, n in self.groups:
            rs = []
            verified = 0
            latencies = []
            http = cost = 0
            inp = out = unknown = 0
            stage_cost = {}
            calls = 0
            for p in (self.config.root / sub).glob("*/result.json"):
                r = json.loads(p.read_text())
                rs.append(r)
                rp = p.parent / "langfuse-receipt.json"
                if r["status"] == "ok":
                    latencies.append(r["seconds"])
                if rp.exists():
                    d = json.loads(rp.read_text())
                    verified += (
                        d.get("verified") is True
                        and d.get("run_id") == self.config.run_id
                        and d.get("fingerprint")
                        == hashlib.sha256(
                            json.dumps(r, sort_keys=True).encode()
                        ).hexdigest()
                    )
            for p in (self.config.root / sub).glob("*/calls/*.json"):
                r = json.loads(p.read_text())
                u = r.get("response", {}).get("usage", {})
                v = u.get("opencode", {}).get("list_cost")
                unknown += v is None
                calls += 1
                cost += v or 0
                http += r.get("seconds", 0)
                inp += u.get("prompt_tokens", 0)
                out += u.get("completion_tokens", 0)
                s = r.get("stage", "other")
                g = "judges" if s.startswith("judge-") else s
                stage_cost[g] = stage_cost.get(g, 0) + (v or 0)
            groups[sub] = {
                "planned": n,
                "observed": len(rs),
                "valid": sum(r["status"] == "ok" for r in rs),
                "verified": verified,
                "failed": sum(r["status"] != "ok" for r in rs),
                "mean_successful_trace_seconds": statistics.mean(latencies)
                if latencies
                else None,
                "median_successful_trace_seconds": statistics.median(latencies)
                if latencies
                else None,
                "http_seconds_sum": http,
                "cost_api_equivalent_usd": cost if calls > unknown else None,
                "cost_stage_api_equivalent_usd": stage_cost,
                "calls": calls,
                "missing_cost_calls": unknown,
                "input_tokens": inp,
                "output_tokens": out,
            }
        shared = {
            "calls": 0,
            "cost_api_equivalent_usd": 0.0,
            "missing_cost_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "http_seconds_sum": 0.0,
        }
        if self.config.pool_mode == "reused":
            for p in (self.config.root / "_shared").glob("**/calls/*.json"):
                r = json.loads(p.read_text())
                u = r.get("response", {}).get("usage", {})
                v = u.get("opencode", {}).get("list_cost")
                shared["calls"] += 1
                shared["cost_api_equivalent_usd"] += v or 0
                shared["missing_cost_calls"] += v is None
                shared["input_tokens"] += u.get("prompt_tokens", 0)
                shared["output_tokens"] += u.get("completion_tokens", 0)
                shared["http_seconds_sum"] += r.get("seconds", 0)
        wall = time.time() - start
        if phase is None and old.get("phase") in [
            "complete",
            "finished_with_errors",
            "pilot_failed",
            "blocked",
        ]:
            wall = old.get("wall_seconds", wall)
        s = {
            **old,
            "pool_mode": self.config.pool_mode,
            "shared_pool": shared,
            "evaluation_total_api_equivalent_usd": sum(
                (g["cost_api_equivalent_usd"] or 0) for g in groups.values()
            )
            + shared["cost_api_equivalent_usd"],
            "evaluation_total_missing_cost_calls": sum(
                g["missing_cost_calls"] for g in groups.values()
            )
            + shared["missing_cost_calls"],
            "phase": phase or old.get("phase", "prepared"),
            "run_id": self.config.run_id,
            "started": start,
            "updated": time.time(),
            "wall_seconds": wall,
            "counts": groups,
            **extra,
        }
        if persist:
            engine.dump(self.config.status_path, s)
        return s

    async def launch(self):
        started = (
            json.loads(self.config.status_path.read_text()).get(
                "started", time.time()
            )
            if self.config.status_path.exists()
            else time.time()
        )
        cases = [
            c
            for c in json.loads((trail.PREP / "audit.json").read_text())
            if c["subset"] == "gaia"
        ]
        assert len(cases) == 117
        inputs = []
        for c in cases:
            p = trail.PREP / c["subset"] / (c["trace_id"] + ".json")
            s = json.loads(p.read_text())
            source = Path(c["summary_source"])
            assert s == json.loads(source.read_text())
            assert engine.sha(source) == c["summary_sha256"]
            text = json.dumps(s, ensure_ascii=False)
            assert all('"' + k + '":' not in text for k in trail.REMOVED)
            sid = s["step_by_step_summary"][0]["id"]
            original = trail.fetch(
                c["subset"],
                c["trace_id"],
                {"table_name": "trail", "state_id": sid},
            )
            assert original.get("message") == "Success", (
                c["subset"],
                c["trace_id"],
            )
            assert (
                trail.fetch(
                    c["subset"],
                    "not-this-trace",
                    {"table_name": "trail", "state_id": sid},
                ).get("content")
                is None
            )
            inputs.append(
                {
                    k: c[k]
                    for k in [
                        "subset",
                        "trace_id",
                        "summary_sha256",
                        "raw_sha256",
                        "summary_steps",
                    ]
                }
            )
        engine.dump(BASE / (self.config.tag + "-input-audit.json"), inputs)
        engine.dump(
            self.config.protocol_path,
            {
                "run_id": self.config.run_id,
                "conference": "ICDE",
                "provider": "OpenCode Go Plus subscription",
                "endpoint": self.settings.endpoint,
                "model": self.config.model,
                "api_model": self.settings.api_model,
                "temperature": 0,
                "reasoning": {"enabled": True},
                "max_output_tokens": 65536,
                "judges": self.config.judges,
                "aggregators": 1,
                "pool": self.config.pool_mode,
                "access": "frozen summary+PostgreSQL span retrieval",
                "counts": {"gaia": 117},
                "scope_amendment": (
                    "GAIA only; SWE-bench excluded by user. "
                    "Earlier per-trace condition retains a "
                    "separate cancelled SWE pilot; no SWE "
                    "scheduling here."
                ),
                "trace_concurrency": 1,
                "judge_concurrency": "parallel",
                "request_concurrency": 4,
                "pilot": (
                    "3 GAIA, then forced DB smoke with LF "
                    "server read-back; verified smoke reused "
                    "on resume; full run only on success"
                ),
                "trace_passes": 3,
                "http_attempts": 3,
                "tool_rounds": 10,
                "pool_validation_attempts": 3,
                "aggregator_schema_attempts": 3,
                "structured_pool_output": True,
                "prompts": (
                    "unchanged TRAIL TrailRunner from "
                    "trail/glm_summary_db.py; exhaustive supported "
                    "errors, concise per error; no WW word "
                    "cap"
                ),
                "prompt_source_sha256": engine.sha(
                    BASE / "trail/glm_summary_db.py"
                ),
                "prompt_appendices_sha256": engine.sha(
                    engine.ROOT
                    / "src/autojudge/meta_agents/prompts/evaluation.py"
                ),
                "taxonomy_schema_sha256": engine.sha(
                    engine.self.config.root
                    / (
                        "src/autojudge/meta_agents/prompts/output_sche"
                        "ma_prompts/trail_bench.py"
                    )
                ),
                "input_audit_sha256": engine.sha(
                    BASE / (self.config.tag + "-input-audit.json")
                ),
                "summaries": (
                    "existing frozen summaries, same inputs as "
                    "prior GLM summary+DB run; generation "
                    "excluded from cost/time"
                ),
                "timing": (
                    "per-trace seconds "
                    "pool+judges+aggregator+DB/schema "
                    "retries; series wall includes "
                    "LF/pauses; HTTP sum excludes queue/LF "
                    "and overlaps parallel calls"
                ),
                "cost": (
                    "API-equivalent "
                    "usage.opencode.list_cost, not "
                    "subscription payment; all retained "
                    "attempts; preflight separate"
                ),
                "scoring": (
                    "TRAIL upstream scorer; "
                    "taxonomy/locations strict; failed "
                    "outputs empty; planned denominator "
                    "location/joint; category F1 over "
                    "observed with coverage; Pearson valid "
                    "score pairs"
                ),
            },
        )
        runner = self.runner_class(
            dotenv_values("/home/alina/.config/autojudge/provider-keys.env")[
                "OPENCODE_API_KEY"
            ],
            self.config.model,
            config=self.config,
            settings=self.settings,
        )
        assert (
            runner.endpoint == self.settings.endpoint
            and runner.api_model == "deepseek-v4.1-flash"
        )
        assert runner.intermediate_judges == self.config.judges

        async def evaluate(c, phase):
            self.snapshot(
                phase,
                started=started,
                current={"subset": c["subset"], "trace_id": c["trace_id"]},
            )
            await runner.evaluate(c)
            print(
                json.dumps(self.snapshot(phase, started=started)), flush=True
            )

        pilot = cases[:3]
        try:
            if hasattr(runner, "prepare_shared_pool"):
                self.snapshot("shared_pool", started=started)
                await runner.prepare_shared_pool(cases)
            for attempt in range(2):
                for c in pilot:
                    await evaluate(c, "pilot_three")
                if all(
                    json.loads(
                        (
                            self.config.root
                            / c["subset"]
                            / c["trace_id"]
                            / "result.json"
                        ).read_text()
                    )["status"]
                    == "ok"
                    for c in pilot
                ):
                    break
            else:
                self.snapshot("pilot_failed", started=started)
                return
            c = pilot[0]
            p = self.config.root / "_preflight" / "db-smoke"
            summary = json.loads(
                (
                    trail.PREP / c["subset"] / (c["trace_id"] + ".json")
                ).read_text()
            )
            sid = summary["step_by_step_summary"][0]["id"]
            receipt = p / "langfuse-receipt.json"
            smoke_verified = (
                receipt.exists()
                and json.loads(receipt.read_text()).get("verified") is True
                and json.loads(receipt.read_text()).get("run_id")
                == self.config.run_id
            )
            if not smoke_verified:
                await runner.agent(
                    p,
                    "db-smoke",
                    (evaluation_prompts.TRAIL_DB_SMOKE),
                    {"state_id": sid, "table_name": "trail"},
                    c["subset"],
                    c["trace_id"],
                )
                retrieved = [
                    json.loads(f.read_text())
                    for f in (p / "retrieval").glob("*.json")
                ]
                if not retrieved or not any(
                    x["result"].get("message") == "Success" for x in retrieved
                ):
                    raise RuntimeError("DB smoke did not retrieve actual span")
                smoke = {
                    "status": "ok",
                    "run_id": self.config.run_id,
                    "benchmark": "TRAIL",
                    "kind": "db_tool_preflight",
                    "excluded_from_evaluation": True,
                }
                engine.dump(p / "result.json", smoke)
                await runner.tracing.publish(
                    p, smoke, self.config.model, retrospective=False
                )
            for attempt in range(1, 4):
                for c in cases:
                    await evaluate(c, "running")
                s = self.snapshot(
                    "running",
                    started=started,
                    attempt=attempt,
                    db_smoke_verified=True,
                )
                if all(
                    g["valid"] == g["verified"] == g["planned"]
                    for g in s["counts"].values()
                ):
                    self.snapshot(
                        "complete", started=started, sheet_sync="pending"
                    )
                    return
            self.snapshot(
                "finished_with_errors", started=started, sheet_sync="pending"
            )
        except Exception as e:
            self.snapshot(
                "blocked",
                started=started,
                error=type(e).__name__ + ": " + str(e),
            )
            raise
        finally:
            await runner.client.aclose()

    def tracker(self):
        from experiments.open_models.tracking import trail_results as tt

        d = tt.snapshot(
            root=self.config.root,
            run_id=self.config.run_id,
            status_path=self.config.status_path,
            model=self.config.model,
            groups=self.groups,
        )
        s = self.snapshot(persist=False)
        for row in d["rows"]:
            sub = row[0].split()[-1]
            g = s["counts"][sub]
            row[3] = self.config.date
            row[4] = self.config.model
            row[6] = "enabled"
            row[7] = self.config.judges
            row[11] = (
                "Завершён"
                if g["valid"] == g["verified"] == g["planned"]
                else s["phase"]
            )
            row[18] = (
                g["cost_api_equivalent_usd"]
                if g["cost_api_equivalent_usd"] is not None
                else "Нет usage для оценки"
            )
            row[19] = (
                row[18] / g["planned"]
                if isinstance(row[18], (int, float))
                else row[18]
            )
            for ci, stage in [
                (22, "pool"),
                (23, "judges"),
                (24, "aggregator"),
            ]:
                row[ci] = g["cost_stage_api_equivalent_usd"].get(
                    stage, "Нет usage для оценки" if g["calls"] else "TBD"
                )
            if self.config.pool_mode == "reused":
                shared = s["shared_pool"]
                gcost = g["cost_api_equivalent_usd"] or 0
                known = (
                    g["calls"] > g["missing_cost_calls"]
                    or shared["calls"] > shared["missing_cost_calls"]
                )
                row[18] = (
                    gcost + shared["cost_api_equivalent_usd"]
                    if known
                    else "TBD"
                )
                row[19] = row[18] / g["planned"] if known else "TBD"
                row[22] = (
                    shared["cost_api_equivalent_usd"]
                    if shared["calls"] > shared["missing_cost_calls"]
                    else "TBD"
                )
                row[25] += shared["input_tokens"]
                row[26] += shared["output_tokens"]
                row[21] += shared["http_seconds_sum"] / 86400
                row[10] = "reused:1 pool for117 GAIA"
                row[20] = s["wall_seconds"] / 86400
                row[28] += (
                    (
                        " Shared pool cost/tokens/HTTP included "
                        "ONCE; no pool generation per trace; "
                        "successful trace latency excludes "
                        "one-time construction. Shared missing "
                        "cost="
                    )
                    + str(shared["missing_cost_calls"])
                    + "."
                )
            row[28] += (
                " OpenCode Go Plus; DeepSeek; t0 reasoning enabled;"
                + str(self.config.judges)
                + (
                    "+1 graph per trace; max65536. Cost≈USD "
                    "from usage.opencode.list_cost, not "
                    "subscription payment; "
                    "summaries/preflight excluded. Pool mode="
                )
                + self.config.pool_mode
                + (
                    ". Series wall and successful-trace "
                    "mean/median in status; HTTP sum overlaps "
                    "judges."
                )
            )
        return d


DEFAULT_EXPERIMENT = TrailExperiment()
launch = DEFAULT_EXPERIMENT.launch
snapshot = DEFAULT_EXPERIMENT.snapshot
tracker = DEFAULT_EXPERIMENT.tracker


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["run", "status", "tracker"],
        default="run",
        nargs="?",
    )
    a = p.parse_args()
    if a.action == "run":
        asyncio.run(launch())
    elif a.action == "status":
        print(json.dumps(snapshot(persist=False)))
    else:
        print(json.dumps(tracker(), ensure_ascii=False))
