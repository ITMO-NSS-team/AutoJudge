"Prepare metrics for a verified native Sheets update; does not claim to sync."

import hashlib
import json
import time

from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.ww.scoring import agent_matches

BASE = EXPERIMENTS_DIR
CONFIG = [
    ("deepseek/deepseek-v4.1-flash", "artifacts", "reasoning enabled"),
    (
        "deepseek/deepseek-v4.1-flash",
        "artifacts-no-reasoning",
        "reasoning disabled",
    ),
    ("qwen/qwen3.8-27b", "artifacts", "reasoning enabled"),
    ("openai/gpt-oss-120b", "artifacts-gptoss-low", "reasoning low"),
    ("z-ai/glm-5.3-flash", "artifacts-glm53-flash-low", "reasoning low"),
    ("z-ai/glm-5.4", "artifacts-glm54-low", "reasoning low"),
    ("z-ai/glm-5.3", "artifacts", "reasoning; Z.ai resume"),
    ("qwen/qwen3.6-35b-a3b", "artifacts-qwen36-fast", "reasoning disabled"),
]
rows = []
for model, artifact, mode in CONFIG:
    root = BASE / artifact / model.replace("/", "__") / "judges-2"
    metrics = []
    coverage = []
    cost = 0
    inp = out = unknown = 0
    starts = []
    ends = []
    lf = 0
    for sub, n in [("hand", 58), ("algo", 126)]:
        results = []
        for p in (root / sub).glob("*/result.json"):
            try:
                r = json.loads(p.read_text())
            except (ValueError, OSError):
                continue
            if r["status"] == "ok":
                results.append(r)
        valid = len(results)
        coverage.append(f"{sub}:{valid}/{n}")
        metrics.extend(
            [
                sum(
                    agent_matches(
                        r["prediction"]["agent"], r["reference"]["agent"]
                    )
                    for r in results
                )
                / n
                if valid
                else "TBD",
                sum(
                    r["prediction"]["step"] == r["reference"]["step"]
                    for r in results
                )
                / n
                if valid
                else "TBD",
            ]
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
        unknown += not bool(u) or u.get("cost") is None
        if "started" in r:
            starts.append(r["started"])
            ends.append(r["started"] + r.get("seconds", 0))
    for p in root.glob("**/langfuse-receipt.json"):
        try:
            receipt = json.loads(p.read_text())
            result = json.loads((p.parent / "result.json").read_text())
            lf += (
                bool(receipt.get("verified"))
                and receipt.get("fingerprint")
                == hashlib.sha256(
                    json.dumps(result, sort_keys=True).encode()
                ).hexdigest()
            )
        except (ValueError, OSError):
            pass
    complete = coverage == ["hand:58/58", "algo:126/126"]
    notes = (
        ("Завершён" if complete else "Незавершён; метрики по валидным")
        + "; "
        + ", ".join(coverage)
        + (
            "; "
            f"{mode}"
            "; t=0; без summaries, retries учтены; "
            "missing usage="
            f"{unknown}"
            "; recorded cost неполный; verified LF="
            f"{lf}"
            ". LF retrospective для старых попыток."
        )
    )
    row = [
        "Who&When Hand + Algo",
        "ws icml; retrospective export" if lf else "Локальные артефакты",
        "trace name: autojudge-ww-evaluation" if lf else "—",
        "02–04.12.2026"
        if model.startswith("deepseek") and artifact == "artifacts"
        else "04.12.2026",
        "Codex",
        "summary + DB; per-trace; 2 judges + aggregator",
        model,
        model,
        model,
        "agent, step, reason",
        *metrics,
        cost,
        cost / 184,
        (max(ends) - min(starts)) / 86400
        if complete and starts
        else ("В работе" if model == "z-ai/glm-5.3" else "Не завершён"),
        notes,
        inp,
        out,
    ]
    rows.append(row)
# Explicitly label the three historical size pilots; never mix with full
# benchmarks.
for n in [3, 4, 5]:
    root = BASE / "artifacts/deepseek__deepseek-v4.1-flash" / f"judges-{n}"
    metrics = []
    cover = []
    for sub in ["hand", "algo"]:
        rs = [
            json.loads(p.read_text())
            for p in (root / sub).glob("*/result.json")
        ]
        ok = [r for r in rs if r["status"] == "ok"]
        cover.append(len(ok))
        metrics.extend(
            [
                sum(
                    agent_matches(
                        r["prediction"]["agent"], r["reference"]["agent"]
                    )
                    for r in ok
                )
                / len(rs)
                if rs
                else "TBD",
                sum(
                    r["prediction"]["step"] == r["reference"]["step"]
                    for r in ok
                )
                / len(rs)
                if rs
                else "TBD",
            ]
        )
    rows.append(
        [
            "WW: technical pilot",
            "Локальные артефакты",
            "pilot only",
            "02.12.2026",
            "Codex",
            f"summary + DB; {n} judges + aggregator",
            *(["deepseek/deepseek-v4.1-flash"] * 3),
            "agent, step, reason",
            *metrics,
            "TBD",
            "TBD",
            "Пилот",
            (
                "Только технический пилот: Hand n="
                f"{cover[0]}"
                ", Algo n="
                f"{cover[1]}"
                ". Не benchmark estimate."
            ),
            "TBD",
            "TBD",
        ]
    )
(BASE / "pending-sheet-update.json").write_text(
    json.dumps(
        {
            "created": time.time(),
            "spreadsheet_id": "1jWXFDv6ibrJKOtpyKkrcg-KFDa9iKHLO6m7GqnQPUZs",
            "tab": "WW",
            "headers_must_be_read_before_write": True,
            "status": "pending_connector_access",
            "rows": rows,
        },
        ensure_ascii=False,
        indent=2,
    )
)
print("prepared", len(rows), "rows")
