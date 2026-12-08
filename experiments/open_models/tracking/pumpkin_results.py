"""Pumpkin binary metrics, verified run coverage and subscription cost
disclosure.
"""

import collections
import hashlib
import json
import time

from experiments.open_models.pumpkin.full_trace_comparison import (
    BASE,
    MODEL,
    cases,
    setup,
)

HEADERS = [
    "Split",
    "Langfuse проект",
    "Langfuse run tag",
    "Дата",
    "Model",
    "Temperature",
    "Reasoning",
    "Judges",
    "Aggregator",
    "Access",
    "Pool",
    "Status",
    "Valid",
    "Planned",
    "Accuracy",
    "F1 (pass)",
    "F1 (fail)",
    "Macro F1",
    "Balanced Accuracy",
    "Evaluation cost $",
    "Cost per trace $",
    "Time (весь split)",
    "HTTP time (Σ)",
    "Pool cost $",
    "Judges cost $",
    "Aggregator cost $",
    "Input tokens",
    "Output tokens",
    "Notes",
]


def snapshot(method):
    tag, root, rid = setup(method)
    status = json.loads((BASE / (tag + "-status.json")).read_text())
    cs = cases()
    rows = []
    details = []
    for sub, total in [("small", 165), ("large", 163)]:
        valid = failed = verified = correct = tp = tn = fp = fn = 0
        inp = out = 0
        seconds = 0
        starts = []
        ends = []
        project = None
        labels = {
            c["trace_id"]: c["reference"] for c in cs if c["subset"] == sub
        }
        for p in (root / sub).glob("*/result.json"):
            r = json.loads(p.read_text())
            y = labels[p.parent.name]
            if r["status"] == "ok":
                valid += 1
                pred = int(r["prediction"]["score"] == "ideal")
                correct += pred == y
            else:
                failed += 1
                pred = 1 - y
            if y and pred:
                tp += 1
            elif y and not pred:
                fn += 1
            elif not y and pred:
                fp += 1
            else:
                tn += 1
            rp = p.parent / "langfuse-receipt.json"
            if rp.exists():
                d = json.loads(rp.read_text())
                project = d.get("project_name")
                verified += (
                    d.get("verified") is True
                    and d.get("run_id") == rid
                    and d.get("fingerprint")
                    == hashlib.sha256(
                        json.dumps(r, sort_keys=True).encode()
                    ).hexdigest()
                )
        calls = collections.Counter()
        for p in (root / sub).glob("*/calls/*.json"):
            r = json.loads(p.read_text())
            u = r.get("response", {}).get("usage", {})
            inp += u.get("prompt_tokens", 0)
            out += u.get("completion_tokens", 0)
            seconds += r.get("seconds", 0)
            calls[
                "judges" if r["stage"].startswith("judge-") else r["stage"]
            ] += 1
            if "started" in r:
                starts.append(r["started"])
                ends.append(r["started"] + r.get("seconds", 0))
        complete = valid == verified == total
        positive = sum(labels.values())
        negative = total - positive
        observed = valid + failed
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
        f1fail = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0
        metrics = (
            [
                correct / total,
                f1,
                f1fail,
                (f1 + f1fail) / 2,
                (
                    (tp / positive if positive else 0)
                    + (tn / negative if negative else 0)
                )
                / 2,
            ]
            if observed
            else ["TBD"] * 5
        )
        note = (
            f"{method}"
            "; full raw trace+original normalizer "
            "EvaluationInput; no summaries/tools. Same "
            "input SHA across methods. Label=derived GAIA "
            "answer_exact_match, not human metric "
            "agreement. Positive/negative="
            f"{positive}"
            "/"
            f"{negative}"
            "; TP/TN/FP/FN="
            f"{tp}"
            "/"
            f"{tn}"
            "/"
            f"{fp}"
            "/"
            f"{fn}"
            ". Coverage valid"
            f"{valid}"
            ", failed"
            f"{failed}"
            ", planned"
            f"{total}"
            "; LF verified"
            f"{verified}"
            ". Invalid outputs counted wrong (FN on "
            "positive, FP on negative). Interim until "
            "complete. Stage calls="
            f"{dict(calls)}"
            "; subscription cost allocation unknown, not "
            "zero; HTTP sum excludes queue, wall includes "
            "pauses. Source-prompts/runtime adaptation in "
            "protocol."
        )
        row = [
            f"Pumpkin {sub}",
            project or "Pending server verification",
            rid,
            "05.12.2026",
            MODEL,
            0,
            "low",
            6 if method == "authors" else 2,
            1,
            "FULL trace; no tools",
            "fixed6-rubric ensemble"
            if method == "authors"
            else "per-trace generated2",
            "Завершён" if complete else status["phase"],
            valid,
            total,
            *metrics,
            "Подписка: USD неизвестно",
            "Подписка: USD неизвестно",
            (max(ends) - min(starts)) / 86400 if starts else "TBD",
            seconds / 86400,
            0 if method == "authors" else "Неизвестно",
            "Неизвестно",
            "Неизвестно",
            inp,
            out,
            note,
        ]
        assert len(row) == 29
        rows.append(row)
        details.append(
            {
                "subset": sub,
                "valid": valid,
                "failed": failed,
                "expected": total,
                "verified": verified,
                "complete": complete,
                "destination_tab": "Pumpkin"
                if complete
                else "Тестовые и неполные",
            }
        )
    return {
        "headers": HEADERS,
        "method": method,
        "run_id": rid,
        "phase": status["phase"],
        "rows": rows,
        "details": details,
    }


if __name__ == "__main__":
    import sys

    if "--synced" in sys.argv:
        (BASE / "pumpkin-sheet-sync-status.json").write_text(
            json.dumps({"verified_google_write": True, "time": time.time()})
        )
    else:
        d = {"runs": [snapshot(m) for m in ["authors", "autojudge"]]}
        (BASE / "pumpkin-sheet-pending.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2)
        )
        print(json.dumps(d, ensure_ascii=False))
