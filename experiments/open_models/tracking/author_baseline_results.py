"""Baseline rows using the same metrics/headers as AutoJudge; no fixed
row indexes.
"""

import hashlib
import json
import time

from experiments.open_models.baselines.summary_author_judges import (
    BASE,
    MODEL,
    setup,
)
from experiments.open_models.tracking import trail_results as trail_tracker
from experiments.open_models.tracking.ww_judge_count_results import (
    HEADERS as WW_HEADERS,
)
from experiments.open_models.ww.scoring import agent_matches


def ww_snapshot():
    tag, root, rid = setup("ww")
    status = json.loads((BASE / (tag + "-status.json")).read_text())
    metrics = []
    joint = []
    coverage = []
    verified = 0
    project = None
    for sub, total in [("hand", 58), ("algo", 126)]:
        rs = []
        for p in (root / sub).glob("*/result.json"):
            r = json.loads(p.read_text())
            if r["status"] == "ok":
                rs.append(r)
            rec = p.parent / "langfuse-receipt.json"
            if rec.exists():
                d = json.loads(rec.read_text())
                project = d.get("project_name")
                verified += (
                    d.get("verified") is True
                    and d.get("run_id") == rid
                    and d.get("fingerprint")
                    == hashlib.sha256(
                        json.dumps(r, sort_keys=True).encode()
                    ).hexdigest()
                )
        coverage.append(len(rs))
        metrics.extend(
            [
                sum(
                    agent_matches(
                        r["prediction"]["agent"], r["reference"]["agent"]
                    )
                    for r in rs
                )
                / total,
                sum(
                    r["prediction"]["step"] == r["reference"]["step"]
                    for r in rs
                )
                / total,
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
        )
    cost = seconds = 0
    inp = out = missing = 0
    starts = []
    ends = []
    for p in root.glob("**/calls/*.json"):
        r = json.loads(p.read_text())
        u = r.get("response", {}).get("usage", {})
        cost += u.get("cost") or 0
        seconds += r.get("seconds", 0)
        inp += u.get("prompt_tokens", 0)
        out += u.get("completion_tokens", 0)
        missing += u.get("cost") is None
        if "started" in r:
            starts.append(r["started"])
            ends.append(r["started"] + r.get("seconds", 0))
    complete = coverage == [58, 126] and verified == 184
    note = (
        "Authors WW All-at-Once; summary-only, no DB, "
        "no GT. Hand"
        f"{coverage[0]}"
        "/58 Algo"
        f"{coverage[1]}"
        "/126. LF verified="
        f"{verified}"
        "/184. temperature 0, reasoning low, max_tokens 65536. Authors "
        "zero-based step normalized +1 once. "
        "Fixed-denominator "
        "normalized-agent/exact-step metrics, "
        "failures incorrect; interim until complete. "
        "HTTP time=sum, not latency; wall includes "
        "pilot/retries. Missing cost calls="
        f"{missing}"
        ". Same summary text/order; cached step "
        "metadata not used. Original prompt and "
        "authors output regex, no corrective judge "
        "prompts."
    )
    summary = "Неизвестно"
    report = BASE / "stage-cost-breakdown.json"
    if report.exists():
        d = json.loads(report.read_text())
        summary = d["runs"][0]["values"][3]
    row = [
        "Who&When Hand + Algo",
        project or "Pending server verification",
        rid,
        "04.12.2026",
        "Codex",
        "WW authors All-at-Once; summary-only; no GT; no DB",
        1,
        "—",
        MODEL,
        "—",
        "authors Agent Name / Step Number (0-based)",
        *metrics,
        cost if starts else "TBD",
        cost / 184 if starts else "TBD",
        (max(ends) - min(starts)) / 86400 if starts else "TBD",
        note,
        inp,
        out,
        *joint,
        seconds / 86400,
        0,
        cost if starts else "TBD",
        0,
        summary,
        (
            "judge-0 missing cost "
            f"{missing}"
            "; pool/aggregator absent, cost0; cached "
            "shared summaries excluded from evaluation"
        ),
    ]
    assert len(row) == len(WW_HEADERS) == 29
    return {
        "kind": "ww",
        "headers": WW_HEADERS,
        "rows": [row],
        "details": [
            {
                "complete": complete,
                "valid": sum(coverage),
                "expected": 184,
                "verified": verified,
                "destination_tab": "WW" if complete else "Тестовые и неполные",
            }
        ],
        "phase": status["phase"],
        "run_id": rid,
    }


def trail_snapshot():
    tag, root, rid = setup("trail")
    trail_tracker.ROOT = root
    trail_tracker.RUN_ID = rid
    trail_tracker.STATUS = BASE / (tag + "-status.json")
    d = trail_tracker.snapshot()
    d["kind"] = "trail"
    for row in d["rows"]:
        row[7] = 1
        row[8] = 0
        row[9] = "summary-only; no DB"
        row[10] = "authors get_prompt; no pool"
        row[22] = 0
        row[24] = 0
        row[28] = (
            "Authors TRAIL get_prompt, verbatim; "
            "summary-only with same frozen inputs; "
            "one judge, no pool/aggregator/DB. No "
            "category/location repairs: wrong IDs or "
            "categories remain incorrect for "
            "scoring. "
        ) + row[28]
    return d


if __name__ == "__main__":
    import sys

    if "--synced" in sys.argv:
        (BASE / "authors-sheet-sync-status.json").write_text(
            json.dumps({"verified_google_write": True, "time": time.time()})
        )
    else:
        out = {"runs": [ww_snapshot(), trail_snapshot()]}
        (BASE / "authors-sheet-pending.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2)
        )
        print(json.dumps(out, ensure_ascii=False))
