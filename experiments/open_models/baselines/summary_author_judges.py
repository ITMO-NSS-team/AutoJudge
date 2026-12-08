"""Pinned authors' WW All-at-Once / TRAIL judge prompts on frozen
summaries only.
"""

import argparse
import ast
import asyncio
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import pandas as pd
from experiments.open_models.tracking.run_identity_and_costs import identity
from experiments.open_models.ww import summary_db_runner as engine

BASE = engine.BASE
MODEL = "z-ai/glm-5.3-flash"
WW_SOURCE = BASE / "author_sources/ww/Automated_FA/Lib/utils.py"
TRAIL_SOURCE = Path(
    ("/home/alina/Desktop/trail-benchmark/benchmarking/run_eval.py")
)
TRAIL_SCORER = TRAIL_SOURCE.parent / "calculate_scores.py"


def setup(kind):
    tag = f"authors-{kind}-glm53-flash-summary-low"
    root = BASE / ("artifacts-" + tag) / MODEL.replace("/", "__") / "judges-1"
    return tag, root, identity(root)["run_id"]


def ww_messages(question, summary):
    # Evaluate the original prompt AST verbatim, substituting summary text for
    # history and leaving GT empty.
    tree = ast.parse(WW_SOURCE.read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "all_at_once"
    )
    loop = next(n for n in fn.body if isinstance(n, ast.For))
    assignments = {
        n.targets[0].id: n.value
        for n in loop.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
    }
    chat = "\n".join(f"{s['agent']}: {s['summary']}" for s in summary["steps"])
    ns = {"problem": question, "ground_truth": "", "chat_content": chat}
    ns["prompt"] = eval(
        compile(ast.Expression(assignments["prompt"]), str(WW_SOURCE), "eval"),
        ns,
    )
    return eval(
        compile(
            ast.Expression(assignments["messages"]), str(WW_SOURCE), "eval"
        ),
        ns,
    )


def trail_messages(summary, serialized=None):
    tree = ast.parse(TRAIL_SOURCE.read_text())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "get_prompt"
    ]
    ns = {}
    exec(compile(tree, str(TRAIL_SOURCE), "exec"), ns)
    return [
        {
            "role": "user",
            "content": ns["get_prompt"](
                serialized
                if serialized is not None
                else json.dumps(summary, ensure_ascii=False, indent=2)
            ),
        }
    ]


def cases(kind):
    out = []
    if kind == "ww":
        for sub, f in [
            ("hand", "Hand-Crafted.parquet"),
            ("algo", "Algorithm-Generated.parquet"),
        ]:
            for _, r in pd.read_parquet(BASE / "data" / f).iterrows():
                tid = str(r["question_ID"])
                p = BASE / "summaries" / sub / (tid + ".json")
                summary = json.loads(p.read_text())
                assert len(summary["steps"]) == len(r["history"])
                assert [s["state_id"] for s in summary["steps"]] == [
                    f"{tid}_{i}" for i in range(1, len(r["history"]) + 1)
                ]
                out.append(
                    {
                        "subset": sub,
                        "trace_id": tid,
                        "messages": ww_messages(r["question"], summary),
                        "summary_source": str(p),
                        "summary_sha256": engine.sha(p),
                        "reference": {
                            "agent": str(r["mistake_agent"]),
                            "step": int(r["mistake_step"]) + 1,
                        },
                        "steps": len(r["history"]),
                    }
                )
    else:
        for c in json.loads((BASE / "trail-prepared/audit.json").read_text()):
            p = (
                BASE
                / "trail-prepared"
                / c["subset"]
                / (c["trace_id"] + ".json")
            )
            summary = json.loads(p.read_text())
            out.append(
                {
                    "subset": c["subset"],
                    "trace_id": c["trace_id"],
                    "messages": trail_messages(summary),
                    "summary_source": str(p),
                    "summary_sha256": engine.sha(p),
                }
            )
    return out


def parse_output(kind, text):
    if kind == "ww":
        a = re.search(r"Agent Name:\s*([\w_]+)", text, re.I)
        s = re.search(r"Step Number:\s*(\d+)", text, re.I)
        if not a or not s:
            raise ValueError(
                ("WW authors output parser: Agent Name/Step Number absent")
            )
        reason = re.search(r"Reason for Mistake:\s*(.*)", text, re.I | re.S)
        return {
            "agent": a.group(1),
            "step": int(s.group(1)) + 1,
            "raw_step_zero_based": int(s.group(1)),
            "reason": reason.group(1).strip() if reason else text,
        }
    # Authors' parser, including its JSON extraction, unchanged.
    tree = ast.parse(TRAIL_SCORER.read_text())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "extract_json_from_text"
    ]
    ns = {"json": json, "re": re, "Dict": dict}
    exec(compile(tree, str(TRAIL_SCORER), "exec"), ns)
    d = ns["extract_json_from_text"](text)
    if not isinstance(d.get("errors"), list) or not isinstance(
        d.get("scores"), list
    ):
        raise ValueError("TRAIL errors/scores lists absent")
    if any(not isinstance(e, dict) for e in d["errors"]):
        raise ValueError("TRAIL malformed error records")
    # Wrong categories/locations are scored as wrong, not repaired or rejected.
    return d


def state(kind, phase, **kw):
    tag, root, rid = setup(kind)
    engine.dump(
        BASE / (tag + "-status.json"),
        {
            "benchmark": kind,
            "phase": phase,
            "run_id": rid,
            "time": time.time(),
            **kw,
        },
    )


def counts(kind):
    _, root, rid = setup(kind)
    groups = (
        [("hand", 58), ("algo", 126)]
        if kind == "ww"
        else [("gaia", 117), ("swebench", 31)]
    )
    out = []
    for sub, total in groups:
        valid = verified = failed = 0
        for p in (root / sub).glob("*/result.json"):
            r = json.loads(p.read_text())
            valid += r["status"] == "ok"
            failed += r["status"] != "ok"
            receipt = p.parent / "langfuse-receipt.json"
            if receipt.exists():
                d = json.loads(receipt.read_text())
                verified += (
                    bool(d.get("verified"))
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
                "valid": valid,
                "failed": failed,
                "verified": verified,
            }
        )
    return out


def prepare(kind):
    tag, root, rid = setup(kind)
    cs = cases(kind)
    source = WW_SOURCE if kind == "ww" else TRAIL_SOURCE
    audit = [
        {k: v for k, v in c.items() if k not in ["messages", "reference"]}
        | {
            "messages_sha256": hashlib.sha256(
                json.dumps(c["messages"], ensure_ascii=False).encode()
            ).hexdigest()
        }
        for c in cs
    ]
    engine.dump(BASE / (tag + "-input-audit.json"), audit)
    repo = (
        BASE / "author_sources/ww" if kind == "ww" else TRAIL_SOURCE.parents[1]
    )
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    engine.dump(
        BASE / (tag + "-protocol.json"),
        {
            "run_id": rid,
            "benchmark": kind,
            "model": MODEL,
            "temperature": 0,
            "reasoning": {"enabled": True, "effort": "low"},
            "max_output_tokens": 65536,
            "judge_count": 1,
            "aggregator_count": 0,
            "access": "summary-only; no tools; no labels/answers",
            "method": "authors All-at-Once (GT slot empty)"
            if kind == "ww"
            else "authors get_prompt",
            "source": str(source),
            "source_commit": commit,
            "source_sha256": engine.sha(source),
            "author_prompt_modified": False,
            "adaptations": [
                "raw conversation replaced with same cached summaries",
                "transport OpenRouter streaming",
                "temperature 0, reasoning low, max_tokens 65536",
                "no GT supplied",
                "4 bounded passes; all attempts retained",
            ],
            "indexing": (
                "WW authors predict zero-based; "
                "converted +1 to existing one-based "
                "scoring exactly once; ordered state_id "
                "sequence validated. Cached step fields "
                "sometimes batch-local or absent; not "
                "used in authors plain dialogue "
                "rendering; original summary text "
                "unchanged."
            ),
            "source_url": "https://github.com/ag2ai/Agents_Failure_Attribution"
            if kind == "ww"
            else "https://github.com/patronus-ai/trail-benchmark",
            "cases": len(cs),
            "input_audit_sha256": engine.sha(
                BASE / (tag + "-input-audit.json")
            ),
        },
    )
    state(kind, "prepared", counts=counts(kind))
    print(kind, len(cs), rid, flush=True)


async def launch(kind):
    tag, root, rid = setup(kind)
    engine.REASONING_EFFORT = "low"
    engine.MAX_OUTPUT_TOKENS = 65536
    engine.STRUCTURED_OUTPUTS = False
    key = engine.dotenv_values("/home/alina/Desktop/AutoJudge/.env")[
        "OPENROUTER_API_KEY"
    ]
    runner = engine.Runner(key, MODEL)
    cs = cases(kind)

    async def evaluate(c):
        path = root / c["subset"] / c["trace_id"]
        p = path / "result.json"
        if p.exists():
            previous = json.loads(p.read_text())
            if previous["status"] == "ok":
                await runner.tracing.publish(
                    path, previous, MODEL, retrospective=False
                )
                return
            p.rename(path / f"result-previous-{time.time_ns()}.json")
        engine.dump(
            path / "input.json",
            {
                "messages": c["messages"],
                "summary_sha256": c["summary_sha256"],
                "access": "summary-only",
            },
        )
        started = time.time()
        try:
            m = await runner.call(path, "judge-0", c["messages"], False)
            engine.dump(path / "raw-output.json", m)
            prediction = parse_output(kind, m["content"])
            r = {"status": "ok", "prediction": prediction}
        except Exception as e:
            r = {"status": "failed", "error": type(e).__name__ + ": " + str(e)}
        r.update(
            benchmark=kind.upper(),
            method="authors-summary-only",
            run_id=rid,
            subset=c["subset"],
            trace_id=c["trace_id"],
            judges=1,
            seconds=time.time() - started,
        )
        if kind == "ww":
            r["reference"] = c["reference"]
        engine.dump(p, r)
        await runner.tracing.publish(path, r, MODEL, retrospective=False)
        print(
            kind,
            c["subset"],
            c["trace_id"],
            r["status"],
            r.get("error", ""),
            flush=True,
        )

    pilot = cs[:2] + [next(c for c in cs if c["subset"] != cs[0]["subset"])]
    try:
        state(kind, "pilot_three")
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
            state(kind, "pilot_failed", counts=counts(kind))
            return
        for attempt in range(1, 5):
            state(
                kind,
                "full_grid",
                attempt=attempt,
                pilot_valid=3,
                counts=counts(kind),
            )
            for start in range(0, len(cs), 4):
                await asyncio.gather(
                    *(evaluate(c) for c in cs[start : start + 4])
                )
            n = counts(kind)
            if all(x["valid"] == x["expected"] == x["verified"] for x in n):
                state(kind, "complete", counts=n, sheet_sync="pending")
                return
        state(kind, "needs_inspection", counts=counts(kind))
    except Exception as e:
        state(
            kind,
            "runtime_or_tracing_failure",
            error=type(e).__name__ + ": " + str(e),
            counts=counts(kind),
        )
        raise
    finally:
        await runner.client.aclose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "run", "status"])
    p.add_argument("kind", choices=["ww", "trail"])
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.kind)
    elif a.action == "status":
        print(json.dumps(counts(a.kind)))
    else:
        asyncio.run(launch(a.kind))
