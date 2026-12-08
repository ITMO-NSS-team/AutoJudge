"""Prepare verified pool-size rows and persist connector-writer receipts."""

import argparse
import hashlib
import json
import time

from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.tracking.run_identity_and_costs import (
    HEADERS as COST_HEADERS,
)
from experiments.open_models.tracking.run_identity_and_costs import (
    breakdown,
    identity,
)
from experiments.open_models.ww.scoring import agent_matches

BASE = EXPERIMENTS_DIR
SYNC = BASE / "pool-size-sheet-sync-status.json"
HEADERS = [
    "датасет",
    "Langfuse проект",
    "Langfuse теги",
    "Дата",
    "Автор",
    "пайплайн",
    "llm: Meta",
    "llm: judges",
    "llm: aggregator",
    "schema",
    "Agent Accuracy",
    "Step Accuracy",
    "Agent Accuracy",
    "Step Accuracy",
    "Total cost $",
    "Cost per trace $",
    "Time (весь прогон)",
    "Комментарии",
    "Токены input",
    "Токены output",
    "Hand Joint Accuracy",
    "Algo Joint Accuracy",
    "HTTP time (Σ, по логам)",
]
HEADERS.insert(6, "Num judges")
HEADERS += COST_HEADERS


def snapshot(n):
    tag = f"glm53-flash-low-judges-{n}"
    model = "z-ai/glm-5.3-flash"
    root = (
        BASE
        / ("artifacts-" + tag)
        / model.replace("/", "__")
        / (f"judges-{n}")
    )
    status = json.loads((BASE / (tag + "-status.json")).read_text())
    metrics = []
    joint = []
    coverage = []
    verified = 0
    seconds = cost = 0
    inp = out = unknown = 0
    starts = []
    ends = []
    for sub, total in [("hand", 58), ("algo", 126)]:
        rs = []
        for p in (root / sub).glob("*/result.json"):
            try:
                r = json.loads(p.read_text())
            except (ValueError, OSError):
                continue
            if r["status"] == "ok":
                rs.append(r)
            rec = p.parent / "langfuse-receipt.json"
            if rec.exists():
                info = json.loads(rec.read_text())
                verified += (
                    info.get("verified") is True
                    and info.get("fingerprint")
                    == hashlib.sha256(
                        json.dumps(r, sort_keys=True).encode()
                    ).hexdigest()
                )
        size = len(rs)
        coverage.append(size)
        metrics.extend(
            [
                sum(
                    agent_matches(
                        r["prediction"]["agent"], r["reference"]["agent"]
                    )
                    for r in rs
                )
                / total
                if size
                else "TBD",
                sum(
                    r["prediction"]["step"] == r["reference"]["step"]
                    for r in rs
                )
                / total
                if size
                else "TBD",
            ]
        )
        joint.append(
            sum(
                agent_matches(
                    r["prediction"]["agent"], r["reference"]["agent"]
                )
                and r["prediction"]["step"] == r["reference"]["step"]
                for r in rs
            )
            / total
            if size
            else "TBD"
        )
    for p in root.glob("**/calls/*.json"):
        try:
            r = json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        if r["stage"].startswith("summary"):
            continue
        u = r.get("response", {}).get("usage", {})
        cost += u.get("cost", 0) or 0
        inp += u.get("prompt_tokens", 0)
        out += u.get("completion_tokens", 0)
        unknown += u.get("cost") is None
        seconds += r.get("seconds", 0)
        if "started" in r:
            starts.append(r["started"])
            ends.append(r["started"] + r.get("seconds", 0))
    run_id = identity(root)["run_id"]
    tagged = sum(
        json.loads(p.read_text()).get("run_id") == run_id
        and json.loads(p.read_text()).get("verified") is True
        for p in root.glob("**/run-tags-receipt.json")
    )
    complete = (
        status["phase"] == "complete"
        and coverage == [58, 126]
        and verified == 184
        and tagged == 184
    )
    note = (
        f"{('Завершён' if complete else status['phase'])}"
        "; Hand"
        f"{coverage[0]}"
        "/58 Algo"
        f"{coverage[1]}"
        "/126; verified LF="
        f"{verified}"
        "; verified run tags="
        f"{tagged}"
        "; reasoning low; t=0; max_tokens65536; "
        "retries учтены; без summaries; missing cost="
        f"{unknown}"
        ". Time=wall; HTTP time=Σ HTTP seconds, не "
        "latency."
    )
    run_id = identity(root)["run_id"]
    row = [
        "Who&When Hand + Algo",
        "ws icml (legacy storage; AutoJudge run)",
        run_id,
        "04.12.2026",
        "Codex",
        f"summary+DB;per-trace;{n} judges+aggregator",
        model,
        model,
        model,
        "agent, step, reason",
        *metrics,
        cost,
        cost / 184,
        (max(ends) - min(starts)) / 86400
        if complete and starts
        else "В работе",
        note,
        inp,
        out,
        *joint,
        seconds / 86400,
    ]
    row.insert(6, n)
    row += breakdown(root)["values"]
    return {
        "n": n,
        "run_id": run_id,
        "tag": tag,
        "complete": complete,
        "phase": status["phase"],
        "coverage": coverage,
        "verified": verified,
        "tagged": tagged,
        "row": row,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action",
        choices=[
            "snapshot",
            "heartbeat",
            "synced",
            "failed",
            "blocked",
            "timeout",
        ],
    )
    ap.add_argument("--n", type=int, choices=[3, 4, 5])
    a = ap.parse_args()
    if a.action == "snapshot":
        print(
            json.dumps(
                {"headers": HEADERS, "runs": [snapshot(n) for n in [3, 4, 5]]},
                ensure_ascii=False,
            )
        )
    else:
        d = (
            json.loads(SYNC.read_text())
            if SYNC.exists()
            else {"synced": [], "reported_failures": []}
        )
        d["heartbeat"] = time.time()
        if a.action == "synced":
            d["synced"] = sorted(set(d["synced"] + [a.n]))
        if a.action == "failed":
            d["reported_failures"] = sorted(
                set(d["reported_failures"] + [a.n])
            )
        d["phase"] = (
            "complete" if len(d["synced"]) == 3 else "watching_completion"
        )
        if a.action in ["blocked", "timeout"]:
            d["phase"] = a.action
        SYNC.write_text(json.dumps(d, indent=2))
        print(json.dumps(d))
