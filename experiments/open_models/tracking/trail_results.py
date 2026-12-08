"""TRAIL metrics grounded in upstream calculate_metrics; rows for
native tracker.
"""

import ast
import hashlib
import json
import time
import typing

import numpy as np
from experiments.open_models.tracking.run_identity_and_costs import breakdown
from experiments.open_models.trail.glm_summary_db import (
    BASE,
    GROUPS,
    MODEL,
    PREP,
    ROOT,
    RUN_ID,
    SOURCE,
    STATUS,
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
    "Category weighted F1",
    "Location Accuracy",
    "Joint Accuracy",
    "Pearson overall",
    "Evaluation cost $ (recorded)",
    "Cost per trace $",
    "Time (весь split)",
    "HTTP time (Σ)",
    "Pool cost $",
    "Judges cost $",
    "Aggregator cost $",
    "Input tokens",
    "Output tokens",
    "Shared summary cost $",
    "Notes",
]
scorer = SOURCE / "calculate_scores.py"
tree = ast.parse(scorer.read_text())
tree.body = [
    x
    for x in tree.body
    if isinstance(x, ast.FunctionDef)
    and x.name in ["normalize_category", "calculate_metrics"]
]
ns = {"np": np, "Dict": typing.Dict, "List": typing.List}
exec(compile(tree, str(scorer), "exec"), ns)
ct = ast.parse(
    open(
        (
            "/home/alina/Desktop/codegen-agent-eval/src/ju"
            "dge_mesh/scoring/trail_taxonomy.py"
        )
    ).read()
)
CATS = next(
    ast.literal_eval(x.value)
    for x in ct.body
    if isinstance(x, ast.Assign)
    and any(
        isinstance(t, ast.Name) and t.id == "ALL_CATEGORIES" for t in x.targets
    )
)


def snapshot(
    *, root=ROOT, run_id=RUN_ID, status_path=STATUS, model=MODEL, groups=GROUPS
):
    status = (
        json.loads(status_path.read_text())
        if status_path.exists()
        else {"phase": "prepared"}
    )
    cases = json.loads((PREP / "audit.json").read_text())
    rows = []
    details = []
    for sub, folder, rawfolder, ann, total in groups:
        ys = []
        ps = []
        loc = joint = valid = verified = 0
        scorepairs = []
        cost = seconds = 0
        inp = out = missing = 0
        starts = []
        ends = []
        project = None
        for case in [c for c in cases if c["subset"] == sub]:
            tid = case["trace_id"]
            p = root / sub / tid / "result.json"
            text = (SOURCE / ann / (tid + ".json")).read_text()
            try:
                gt = json.loads(text)
            except ValueError:
                gt = json.loads(
                    __import__("re").sub(r",(\s*[\]}])", r"\1", text)
                )
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            receipt = p.parent / "langfuse-receipt.json"
            if receipt.exists():
                info = json.loads(receipt.read_text())
                project = info.get("project_name")
                verified += (
                    info.get("verified") is True
                    and info.get("run_id") == run_id
                    and info.get("fingerprint")
                    == hashlib.sha256(
                        json.dumps(r, sort_keys=True).encode()
                    ).hexdigest()
                )
            pred = r.get("prediction", {"errors": [], "scores": []})
            m = ns["calculate_metrics"](gt, pred, CATS)
            ys.append(m["y_true"])
            ps.append(m["y_pred"])
            if r["status"] == "ok":
                valid += 1
                loc += m["location_accuracy"]
                joint += m["joint_accuracy"]
                a = m["gt_scores"].get("overall")
                b = m["gen_scores"].get("overall")
                if a is not None and b is not None:
                    scorepairs.append((a, b))
        for p in (root / sub).glob("*/calls/*.json"):
            r = json.loads(p.read_text())
            u = r.get("response", {}).get("usage", {})
            cost += u.get("cost") or 0
            missing += u.get("cost") is None
            inp += u.get("prompt_tokens", 0)
            out += u.get("completion_tokens", 0)
            seconds += r.get("seconds", 0)
            if "started" in r:
                starts.append(r["started"])
                ends.append(r["started"] + r.get("seconds", 0))
        f1 = "TBD"
        if ys:
            y = np.vstack(ys)
            p = np.vstack(ps)
            support = y.sum(0)
            tp = ((y == 1) & (p == 1)).sum(0)
            fp = ((y == 0) & (p == 1)).sum(0)
            fn = ((y == 1) & (p == 0)).sum(0)
            den = 2 * tp + fp + fn
            per = np.divide(
                2 * tp, den, out=np.zeros(len(CATS)), where=den != 0
            )
            f1 = (
                float((per * support).sum() / support.sum())
                if support.sum()
                else 0
            )
        rho = "TBD"
        if len(scorepairs) > 1:
            a, b = np.array(scorepairs).T
            if a.std() > 0 and b.std() > 0:
                rho = float(np.corrcoef(a, b)[0, 1])
            else:
                rho = "Undefined (constant scores)"
        complete = valid == total and verified == total
        st = "Завершён" if complete else status["phase"]
        bc = breakdown(root / sub)
        note = (
            "Coverage "
            f"{valid}"
            "/"
            f"{total}"
            "; LF verified tags+fingerprint "
            f"{verified}"
            "/"
            f"{total}"
            ". Missing cost calls="
            f"{missing}"
            ". Frozen existing Gemini-named summaries; "
            "preparation price unknown, reused inputs. "
            "Category F1 over observed results; failed "
            "outputs empty; location/joint failures zero; "
            "Pearson valid score pairs n="
            f"{len(scorepairs)}"
            ". Interim metrics until complete. Scorer "
            "sha256="
            f"{hashlib.sha256(scorer.read_bytes()).hexdigest()[:12]}"
        )
        row = [
            f"TRAIL {sub}",
            (project or "Pending server verification"),
            run_id,
            "04.12.2026",
            model,
            0,
            "low",
            2,
            1,
            "summary+DB",
            "per-trace",
            st,
            valid,
            total,
            f1,
            loc / total if ys else "TBD",
            joint / total if ys else "TBD",
            rho,
            cost if starts else "TBD",
            cost / total if starts else "TBD",
            (max(ends) - min(starts)) / 86400 if starts else "TBD",
            seconds / 86400,
            *bc["values"][:3],
            inp,
            out,
            "Неизвестно (готовые summaries)",
            note,
        ]
        rows.append(row)
        details.append(
            {
                "subset": sub,
                "valid": valid,
                "expected": total,
                "verified": verified,
                "complete": complete,
                "destination_tab": "TRAIL"
                if complete
                else "Тестовые и неполные",
            }
        )
    return {
        "headers": HEADERS,
        "rows": rows,
        "details": details,
        "phase": status["phase"],
        "run_id": run_id,
    }


if __name__ == "__main__":
    import sys

    if "--synced" in sys.argv:
        (BASE / "trail-sheet-sync-status.json").write_text(
            json.dumps({"verified_google_write": True, "time": time.time()})
        )
        raise SystemExit(0)
    d = snapshot()
    (BASE / "trail-sheet-pending.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2)
    )
    print(json.dumps(d, ensure_ascii=False))
