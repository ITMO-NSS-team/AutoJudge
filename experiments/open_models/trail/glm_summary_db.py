"""Frozen TRAIL summaries + isolated PostgreSQL spans; GLM Flash, gated
and resumable.
"""

import argparse
import asyncio
import collections
import csv
import io
import json
import math
import subprocess
import time
from pathlib import Path

from autojudge.meta_agents.prompts import evaluation as evaluation_prompts
from autojudge.meta_agents.prompts.evaluation import trail_brevity
from autojudge.meta_agents.prompts.output_schema_prompts import trail_bench
from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.tracking.run_identity_and_costs import identity
from experiments.open_models.ww import summary_db_runner as engine

BASE = EXPERIMENTS_DIR
MODEL = "z-ai/glm-5.3-flash"
TAG = "trail-glm53-flash-low-judges-2"
ART = BASE / ("artifacts-" + TAG)
ROOT = ART / MODEL.replace("/", "__") / "judges-2"
SUM = Path("/home/alina/Desktop/codegen-agent-eval/traces/summaries/TRAIL")
SOURCE = Path("/home/alina/Desktop/trail-benchmark/benchmarking")
PREP = BASE / "trail-prepared"
STATUS = BASE / (TAG + "-status.json")
PROTOCOL = BASE / (TAG + "-protocol.json")
GROUPS = [
    (
        "gaia",
        "step_summaries_gemini_2.5_flash_added_span_id",
        "GAIA",
        "processed_annotations_gaia",
        117,
    ),
    (
        "swebench",
        "step_summaries_gemini_2.5_flash_swe_bench_fixed",
        "SWE Bench",
        "processed_annotations_swe_bench",
        31,
    ),
]
REMOVED = {
    "mistake_agent",
    "mistake_step",
    "ground_truth",
    "true_answer",
    "Annotator Metadata",
    "annotations",
    "evaluations",
    "patch",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
}
T = vars(trail_bench)
RUN_ID = identity(ROOT)["run_id"]
CATEGORIES = json.loads(
    Path(
        "/home/alina/Desktop/codegen-agent-eval/output_formats/trail.json"
    ).read_text()
)["fields"][0]["item_fields"][0]["enum"]


def clean(x, hits):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if k in REMOVED:
                hits[k] += 1
            else:
                out[k] = clean(v, hits)
        return out
    if isinstance(x, list):
        return [clean(v, hits) for v in x]
    if isinstance(x, str) and x.lstrip().startswith(("{", "[")):
        try:
            d = json.loads(x)
        except ValueError:
            return x
        inner = collections.Counter()
        d = clean(d, inner)
        if inner:
            hits.update(inner)
            return json.dumps(d, ensure_ascii=False)
    return x


def flatten(xs):
    for x in xs:
        yield x
        yield from flatten(x.get("child_spans", []))


def state(phase, **kw):
    engine.dump(
        STATUS, {"phase": phase, "run_id": RUN_ID, "time": time.time(), **kw}
    )


def prepare():
    rows = []
    audit = []
    engine.sql(
        (
            "CREATE TABLE IF NOT EXISTS trail "
            "(subset TEXT NOT NULL,trace_id TEXT NOT "
            "NULL,state_id TEXT NOT NULL,content "
            "JSONB NOT NULL,PRIMARY "
            "KEY(subset,trace_id,state_id))"
        )
    )
    for sub, folder, rawfolder, ann, total in GROUPS:
        files = sorted((SUM / folder).glob("*.json"))
        assert len(files) == total
        for p in files:
            summary = json.loads(p.read_text())
            rawpath = SOURCE / "data" / rawfolder / p.name
            raw = json.loads(rawpath.read_text())
            hits = collections.Counter()
            raw = clean(raw, hits)
            spans = list(flatten(raw["spans"]))
            byid = {s["span_id"]: s for s in spans}
            for s in spans:
                rows.append(
                    [
                        sub,
                        p.stem,
                        s["span_id"],
                        json.dumps(
                            {k: v for k, v in s.items() if k != "child_spans"},
                            ensure_ascii=False,
                        ),
                    ]
                )
            steps = summary["step_by_step_summary"]
            assert steps
            for i, s in enumerate(steps, 1):
                assert s["span_id"] in byid, (p.name, s["span_id"])
                assert s["id"] == f"{p.stem}_{i}", (p.name, i)
                rows.append(
                    [
                        sub,
                        p.stem,
                        s["id"],
                        json.dumps(
                            {
                                k: v
                                for k, v in byid[s["span_id"]].items()
                                if k != "child_spans"
                            },
                            ensure_ascii=False,
                        ),
                    ]
                )
            for key in REMOVED:
                assert f'"{key}":' not in json.dumps(summary), (
                    f"label key in summary {p.name}"
                )
            engine.dump(PREP / sub / p.name, summary)
            audit.append(
                {
                    "subset": sub,
                    "trace_id": p.stem,
                    "summary_source": str(p),
                    "summary_sha256": engine.sha(p),
                    "raw_sha256": engine.sha(rawpath),
                    "spans": list(byid),
                    "summary_steps": len(steps),
                    "removed": dict(hits),
                }
            )
    engine.dump(PREP / "audit.json", audit)
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    # Isolated DB, idempotent upsert, no changes to Who&When.
    q = (
        (
            "CREATE TEMP TABLE trail_import (LIKE "
            "trail);\nCOPY trail_import FROM STDIN WITH "
            "(FORMAT csv);\n"
        )
        + buf.getvalue()
        + chr(92)
        + (
            ".\nINSERT INTO trail SELECT DISTINCT ON "
            "(subset,trace_id,state_id) * FROM "
            "trail_import ON CONFLICT "
            "(subset,trace_id,state_id) DO UPDATE "
            "SET content=EXCLUDED.content;\n"
        )
    )
    result = subprocess.run(
        engine.PG + ["-f", "-"], input=q, text=True, capture_output=True
    )
    if result.returncode:
        raise RuntimeError("TRAIL import failed: " + result.stderr[:500])

    engine.dump(
        PROTOCOL,
        {
            "run_id": RUN_ID,
            "conference": "ICDE",
            "model": MODEL,
            "temperature": 0,
            "reasoning": {"enabled": True, "effort": "low"},
            "judges": 2,
            "aggregators": 1,
            "pool": "per-trace",
            "access": "frozen summary+PostgreSQL span retrieval",
            "max_output_tokens": 65536,
            "summary_model": (
                "Gemini 2.5 Flash (existing files; generation "
                "provenance inferred from directory names)"
            ),
            "summarization_cost": (
                "unknown; cached shared input, excluded from evaluation"
            ),
            "counts": {"gaia": 117, "swebench": 31},
            "audit_sha256": engine.sha(PREP / "audit.json"),
            "output_schema_source": str(
                engine.ROOT
                / (
                    "src/autojudge/meta_agents/prompts/output_sche"
                    "ma_prompts/trail_bench.py"
                )
            ),
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "request_concurrency": 4,
            "trace_concurrency": 2,
            "tool_rounds": 10,
            "http_attempts": 3,
            "trace_passes": 4,
            "scoring": (
                "TRAIL original calculate_metrics; "
                "failures count as zero for "
                "location/joint, category F1 reported "
                "over valid outputs with coverage; "
                "scores Pearson when defined"
            ),
        },
    )
    print(
        "prepared",
        len(audit),
        "traces",
        len(rows),
        "retrieval records",
        flush=True,
    )


def fetch(sub, tid, args):
    if args.get("table_name") != "trail":
        return {"error": "table must be trail"}
    sid = args.get("state_id", "")

    def lit(value):
        return "'" + str(value).replace("'", "''") + "'"

    v = engine.sql(
        "SELECT content::text FROM trail WHERE subset="
        + lit(sub)
        + " AND trace_id="
        + lit(tid)
        + " AND state_id="
        + lit(sid)
    )
    return (
        {"content": json.loads(v), "message": "Success"}
        if v
        else {"content": None, "message": "No such span or step in this trace"}
    )


TRAIL_TOOL = {
    "type": "function",
    "function": {
        "name": "get_content_tool",
        "description": (
            "Get original span from PostgreSQL, "
            "without labels. state_id is a summary "
            "id or span_id from the current trace."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "state_id": {"type": "string"},
                "table_name": {"type": "string", "enum": ["trail"]},
            },
            "required": ["state_id", "table_name"],
            "additionalProperties": False,
        },
    },
}


def configure():
    engine.ART = ART
    engine.STRUCTURED_OUTPUTS = True
    engine.REASONING_EFFORT = "low"
    engine.MAX_OUTPUT_TOKENS = 65536
    engine.TOOL = TRAIL_TOOL
    engine.fetch = fetch


class TrailRunner(engine.Runner):
    intermediate_judges = 2

    def __init__(self, key, model, *, config=None, **kwargs):
        super().__init__(key, model, tool=TRAIL_TOOL, **kwargs)
        self.config = config
        if config is not None:
            self.intermediate_judges = config.judges

    @property
    def root(self):
        config = getattr(self, "config", None)
        return config.root if config else ROOT

    @property
    def run_id(self):
        config = getattr(self, "config", None)
        return config.run_id if config else RUN_ID

    async def agent(
        self, path, stage, instructions, payload, subset, tid, tools=True
    ):
        # TRAIL inventories all supported errors; it must not inherit WW's word
        # caps.
        return await self.run_agent(
            path,
            stage,
            instructions + trail_brevity(stage),
            payload,
            subset,
            tid,
            tools,
            retriever=fetch,
            empty_error="Empty response",
            round_error="Tool round limit reached",
        )

    async def build_pool(self, path, payload, sub, tid):
        prompt = engine.P["DEFAULT_POOL_INSTRUCT_EXTENDED"].substitute(
            taxonomy=T["taxonomy"],
            judge_output_format=T["output_schema"],
            examples=engine.P["examples_tools"],
        )
        prompt += evaluation_prompts.trail_pool_requirement(
            self.intermediate_judges
        )
        for attempt in range(3):
            pool = engine.parse(
                await self.agent(
                    path, "pool", prompt, payload, sub, tid, False
                )
            )
            pool = pool["judges"] if isinstance(pool, dict) else pool
            mids = [x for x in pool if x["name"] != "FINAL_AGGREGATOR"]
            aggs = [x for x in pool if x["name"] == "FINAL_AGGREGATOR"]
            if (
                len(mids) == self.intermediate_judges
                and len(aggs) == 1
                and len({x["name"] for x in pool})
                == self.intermediate_judges + 1
            ):
                break
            engine.dump(path / f"invalid-pool-{time.time_ns()}.json", pool)
            prompt += evaluation_prompts.trail_pool_correction(
                self.intermediate_judges
            )
        else:
            raise ValueError("Invalid pool after 3 attempts")
        return pool

    async def evaluate(self, case):
        sub = case["subset"]
        tid = case["trace_id"]
        path = self.root / sub / tid
        rp = path / "result.json"
        if rp.exists():
            prior = json.loads(rp.read_text())
            if prior["status"] == "ok":
                await self.tracing.publish(
                    path, prior, self.model, retrospective=False
                )
                return
            rp.rename(path / f"result-previous-{time.time_ns()}.json")
        started = time.time()
        summary = json.loads((PREP / sub / (tid + ".json")).read_text())
        payload = {
            "query": (evaluation_prompts.TRAIL_QUERY),
            "history_for_evaluating": summary,
            "table_name": "trail",
            "valid_span_ids": case["spans"],
        }
        engine.dump(path / "input.json", payload)
        try:
            pool = await self.build_pool(path, payload, sub, tid)
            mids = [x for x in pool if x["name"] != "FINAL_AGGREGATOR"]
            aggs = [x for x in pool if x["name"] == "FINAL_AGGREGATOR"]
            engine.dump(path / "pool.json", pool)
            outputs = await asyncio.gather(
                *[
                    self.agent(
                        path,
                        f"judge-{i}",
                        j["instructions"],
                        payload,
                        sub,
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
                for j, o in zip(mids, outputs)
            ]
            engine.dump(path / "findings.json", findings)
            final_instructions = (
                aggs[0]["instructions"]
                + "\n"
                + T["output_schema"]
                + evaluation_prompts.TRAIL_CATEGORY_PREFIX
                + json.dumps(CATEGORIES)
                + (evaluation_prompts.TRAIL_LOCATION_RULES)
            )
            final_payload = {**payload, "parent_nodes": findings}
            for validation_attempt in range(3):
                final = engine.parse(
                    await self.agent(
                        path,
                        "aggregator",
                        final_instructions,
                        final_payload,
                        sub,
                        tid,
                    )
                )
                try:
                    validate(final, set(case["spans"]))
                    break
                except ValueError as e:
                    engine.dump(
                        path / f"invalid-verdict-{time.time_ns()}.json",
                        {"prediction": final, "error": str(e)},
                    )
                    final_payload = {
                        **final_payload,
                        "previous_invalid_verdict": final,
                        "validation_error": str(e),
                        "correction": (
                            evaluation_prompts.TRAIL_VERDICT_CORRECTION
                        ),
                    }
            else:
                raise ValueError("Verdict invalid after 3 validation attempts")
            result = {"status": "ok", "prediction": final}
        except Exception as e:
            result = {
                "status": "failed",
                "error": type(e).__name__ + ": " + str(e),
            }
        result.update(
            run_id=self.run_id,
            subset=sub,
            trace_id=tid,
            judges=self.intermediate_judges,
            seconds=time.time() - started,
        )
        engine.dump(rp, result)
        await self.tracing.publish(
            path, result, self.model, retrospective=False
        )
        print(sub, tid, result["status"], result.get("error", ""), flush=True)


def validate(d, spans):
    if (
        not isinstance(d.get("errors"), list)
        or not isinstance(d.get("scores"), list)
        or len(d["scores"]) != 1
    ):
        raise ValueError("Expected TRAIL errors and one scores record")
    for e in d["errors"]:
        if not all(
            isinstance(e.get(k), str)
            for k in [
                "category",
                "location",
                "impact",
                "evidence",
                "description",
            ]
        ):
            raise ValueError("Invalid error fields")
        if e["category"] not in CATEGORIES:
            raise ValueError(
                "Category must be an exact taxonomy leaf: " + e["category"]
            )
        if e["location"] not in spans:
            raise ValueError("Error location is not a span in the trace")
        if e["impact"] not in ["LOW", "MEDIUM", "HIGH"]:
            raise ValueError("Invalid impact")
    for k in [
        "reliability_score",
        "security_score",
        "instruction_adherence_score",
        "plan_opt_score",
        "overall",
    ]:
        v = d["scores"][0].get(k)
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not 0 <= v <= 5
        ):
            raise ValueError("Invalid score " + k)


def counts():
    out = {}
    for sub, *_, total in GROUPS:
        rs = [
            json.loads(p.read_text())
            for p in (ROOT / sub).glob("*/result.json")
        ]
        ok = [r for r in rs if r["status"] == "ok"]
        out[sub] = {
            "expected": total,
            "valid": len(ok),
            "failed": len(rs) - len(ok),
            "receipts": len(
                list((ROOT / sub).glob("*/langfuse-receipt.json"))
            ),
        }
    return out


async def launch():
    configure()
    key = engine.dotenv_values("/home/alina/Desktop/AutoJudge/.env")[
        "OPENROUTER_API_KEY"
    ]
    runner = TrailRunner(key, MODEL)
    cases = json.loads((PREP / "audit.json").read_text())
    pilot = [x for x in cases if x["subset"] == "gaia"][:2] + [
        x for x in cases if x["subset"] == "swebench"
    ][:1]
    try:
        state("pilot_three")
        for case in pilot:
            await runner.evaluate(case)
        for case in pilot:
            p = ROOT / case["subset"] / case["trace_id"]
            r = json.loads((p / "result.json").read_text())
            receipt = json.loads((p / "langfuse-receipt.json").read_text())
            if (
                r["status"] != "ok"
                or receipt.get("run_id") != RUN_ID
                or not receipt.get("verified")
            ):
                state("pilot_failed", counts=counts())
                return
        # Force one DB tool call to test actual model->DB->Langfuse tool
        # plumbing before full run.
        case = pilot[0]
        p = ROOT / "_preflight" / "db-smoke"
        summary = json.loads(
            (PREP / case["subset"] / (case["trace_id"] + ".json")).read_text()
        )
        sid = summary["step_by_step_summary"][0]["id"]
        await runner.agent(
            p,
            "db-smoke",
            (evaluation_prompts.TRAIL_DB_SMOKE),
            {"state_id": sid, "table_name": "trail"},
            case["subset"],
            case["trace_id"],
        )
        if not list((p / "retrieval").glob("*.json")):
            raise RuntimeError("DB smoke did not use retrieval")
        smoke = {
            "status": "ok",
            "run_id": RUN_ID,
            "kind": "db_tool_preflight",
            "excluded_from_evaluation": True,
        }
        engine.dump(p / "result.json", smoke)
        await runner.tracing.publish(p, smoke, MODEL, retrospective=False)
        for attempt in range(1, 5):
            state(
                "full_grid",
                attempt=attempt,
                pilot_valid=3,
                db_smoke_verified=True,
                counts=counts(),
            )
            for start in range(0, len(cases), 2):
                await asyncio.gather(
                    *(runner.evaluate(c) for c in cases[start : start + 2])
                )
            c = counts()
            if all(x["valid"] == x["expected"] for x in c.values()):
                state("complete", counts=c, sheet_sync="pending")
                return
        state("needs_inspection", counts=counts())
    except Exception as e:
        state(
            "runtime_or_tracing_failure",
            error=type(e).__name__ + ": " + str(e),
            counts=counts(),
        )
        raise
    finally:
        await runner.client.aclose()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "run", "status"])
    a = ap.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "status":
        print(json.dumps(counts()))
    else:
        asyncio.run(launch())
