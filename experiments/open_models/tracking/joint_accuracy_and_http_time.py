"""Joint correctness and retained HTTP-attempt time, excluding summaries."""

import json

from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.ww.scoring import agent_matches

BASE = EXPERIMENTS_DIR
CONFIG = [
    ("artifacts", "deepseek__deepseek-v4.1-flash", 2),
    ("artifacts-no-reasoning", "deepseek__deepseek-v4.1-flash", 2),
    ("artifacts", "qwen__qwen3.8-27b", 2),
    ("artifacts-gptoss-low", "openai__gpt-oss-120b", 2),
    ("artifacts-glm53-flash-low", "z-ai__glm-5.3-flash", 2),
    ("artifacts-glm54-low", "z-ai__glm-5.4", 2),
    ("artifacts", "z-ai__glm-5.3", 2),
    ("artifacts-qwen36-fast", "qwen__qwen3.6-35b-a3b", 2),
    ("artifacts", "deepseek__deepseek-v4.1-flash", 3),
    ("artifacts", "deepseek__deepseek-v4.1-flash", 4),
    ("artifacts", "deepseek__deepseek-v4.1-flash", 5),
    (
        "artifacts-deepseek-go-latency-20261204",
        "deepseek__deepseek-v4.1-flash",
        2,
    ),
]
rows = []
for artifact, model, n in CONFIG:
    root = BASE / artifact / model / f"judges-{n}"
    joints = []
    counts = []
    seconds = 0
    bad = 0
    calls = 0
    for sub in ["hand", "algo"]:
        rs = []
        for p in (root / sub).glob("*/result.json"):
            try:
                r = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if r["status"] == "ok":
                rs.append(r)
        correct = sum(
            agent_matches(r["prediction"]["agent"], r["reference"]["agent"])
            and r["prediction"]["step"] == r["reference"]["step"]
            for r in rs
        )
        planned = (
            5
            if "latency-" in artifact
            else len(list((root / sub).glob("*/result.json")))
            if n > 2
            else (58 if sub == "hand" else 126)
        )
        joints.append(correct / planned if planned else "TBD")
        counts.append(f"{correct}/{planned}")
    for p in root.glob("**/calls/*.json"):
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            bad += 1
            continue
        if r["stage"].startswith("summary"):
            continue
        if isinstance(r.get("seconds"), (int, float)):
            seconds += r["seconds"]
            calls += 1
        else:
            bad += 1
    rows.append(
        {
            "values": [joints[0], joints[1], seconds / 86400],
            "counts": counts,
            "seconds": seconds,
            "calls": calls,
            "incomplete_logs": bad,
            "source": str(root),
        }
    )
(BASE / "joint-api-time.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=2)
)
print(json.dumps(rows, ensure_ascii=False))
