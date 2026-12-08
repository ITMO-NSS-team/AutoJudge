"""Full-trace comparison snapshots, shared benchmark scorers and
verified coverage.
"""

import collections
import json
import time

from experiments.open_models.baselines.full_trace_comparison import (
    BASE,
    MODEL,
    counts,
    setup,
)
from experiments.open_models.tracking import (
    author_baseline_results as baseline,
)
from experiments.open_models.tracking import trail_results as trail_tracker


def stage_costs(root):
    sums = collections.defaultdict(float)
    missing = collections.Counter()
    cost = 0
    for p in root.glob("**/calls/*.json"):
        r = json.loads(p.read_text())
        s = r["stage"]
        u = r.get("response", {}).get("usage", {})
        g = "judges" if s.startswith("judge-") else s
        sums[g] += u.get("cost") or 0
        cost += u.get("cost") or 0
        missing[g] += u.get("cost") is None
    return sums, missing, cost


def snapshot(kind, method):
    tag, root, rid = setup(kind, method)
    status = json.loads((BASE / (tag + "-status.json")).read_text())
    n = counts(kind, method)
    judges = 1 if method == "authors" else 2
    context = sum(c["context_errors"] for c in n)
    if kind == "ww":
        original = baseline.setup
        baseline.setup = lambda _: setup(kind, method)
        try:
            d = baseline.ww_snapshot()
        finally:
            baseline.setup = original
        row = d["rows"][0]
        sums, missing, cost = stage_costs(root)
        row[3] = "05.12.2026"
        method_label = (
            "authors All-at-Once; no GT"
            if method == "authors"
            else "AutoJudge2+aggregator per-trace"
        )
        row[5] = "full trace; no tools; " + method_label
        row[6] = judges
        row[7] = "—" if method == "authors" else MODEL
        row[9] = "—" if method == "authors" else MODEL
        row[10] = (
            "authors Agent Name/Step Number (0-based)"
            if method == "authors"
            else "agent, step, reason (1-based)"
        )
        row[24] = sums["pool"]
        row[25] = sums["judges"]
        row[26] = sums["aggregator"]
        row[27] = 0
        row[28] = (
            "Missing cost per stage: "
            + json.dumps(missing)
            + "; no summarization or DB calls"
        )
        row[18] = (
            f"{method}"
            "; FULL original trace, no tools, no "
            "summaries, no GT. Same canonical input "
            "hashes across methods. "
        ) + (
            "Hand"
            f"{n[0]['valid']}"
            "/58 Algo"
            f"{n[1]['valid']}"
            "/126; LF verified="
            f"{sum((x['verified'] for x in n))}"
            "; phase="
            f"{status['phase']}"
            "; temperature 0, reasoning low, max_tokens 65536. WW "
            "normalized-agent/exact-step metrics over "
            "fixed planned denominators. Authors "
            "step0-based normalized+1; AutoJudge1-based. "
            "All retained retries included; wall includes "
            "waits, HTTP sum is not latency. Context "
            "errors="
            f"{context}"
            "."
        )
    else:
        trail_tracker.ROOT = root
        trail_tracker.RUN_ID = rid
        trail_tracker.STATUS = BASE / (tag + "-status.json")
        d = trail_tracker.snapshot()
        for i, row in enumerate(d["rows"]):
            sums, missing, cost = stage_costs(root / n[i]["subset"])
            row[3] = "05.12.2026"
            row[7] = judges
            row[8] = int(method == "autojudge")
            row[9] = "FULL trace; no tools"
            row[10] = (
                "authors get_prompt; no pool"
                if method == "authors"
                else "AutoJudge2+aggregator per-trace"
            )
            row[22] = sums["pool"]
            row[23] = sums["judges"]
            row[24] = sums["aggregator"]
            row[27] = 0
            row[28] = (
                f"{method}"
                "; FULL original sanitized trace; no "
                "tools/summaries/GT. Canonical inputs shared "
                "across methods. No truncation. Context "
                "errors="
                f"{n[i]['context_errors']}"
                ". Missing cost by stage="
                f"{dict(missing)}"
                ". "
            ) + row[28].replace(
                (
                    "Frozen existing Gemini-named summaries; "
                    "preparation price unknown, reused inputs."
                ),
                "No summarization cost.",
            )
    for row in d["rows"]:
        if kind == "ww":
            row[15] = row[16] = "Подписка: USD неизвестно"
            row[24] = "Неизвестно" if method == "autojudge" else 0
            row[25] = "Неизвестно"
            row[26] = "Неизвестно" if method == "autojudge" else 0
            row[28] += (
                "; Z.ai subscription allocation unknown; no "
                "USD tariff inferred"
            )
            row[18] = "Z.ai Coding Plan; API glm-5.3-flash. " + row[18]
        else:
            row[18] = row[19] = "Подписка: USD неизвестно"
            row[22] = "Неизвестно" if method == "autojudge" else 0
            row[23] = "Неизвестно"
            row[24] = "Неизвестно" if method == "autojudge" else 0
            row[28] = (
                "Z.ai Coding Plan; API glm-5.3-flash; "
                "subscription allocation unknown. "
            ) + row[28]
    d.update(kind=kind, method=method, phase=status["phase"], run_id=rid)
    for i, detail in enumerate(d["details"]):
        if kind == "ww":
            detail.update(context_errors=context)
        else:
            detail.update(context_errors=n[i]["context_errors"])
        detail["destination_tab"] = (
            kind.upper() if detail["complete"] else "Тестовые и неполные"
        )
    assert all(len(row) == 29 for row in d["rows"])
    return d


if __name__ == "__main__":
    import sys

    if "--synced" in sys.argv:
        (BASE / "full-trace-sheet-sync-status.json").write_text(
            json.dumps({"verified_google_write": True, "time": time.time()})
        )
    else:
        out = {
            "runs": [
                snapshot(k, m)
                for k in ["ww", "trail"]
                for m in ["authors", "autojudge"]
            ]
        }
        (BASE / "full-trace-sheet-pending.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2)
        )
        print(json.dumps(out, ensure_ascii=False))
