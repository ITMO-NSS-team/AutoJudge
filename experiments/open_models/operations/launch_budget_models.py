"""Three-trace gate followed by full WW series, independent per model."""

import json
import subprocess
import sys
import time

import pandas as pd
from experiments.open_models.common.paths import EXPERIMENTS_DIR

BASE = EXPERIMENTS_DIR
ROOT = BASE.parents[1]
CONFIG = {
    "glm54-low": (
        "z-ai/glm-5.4",
        ["--reasoning-effort", "low", "--structured-outputs"],
    ),
    "gptoss-low": ("openai/gpt-oss-120b", ["--reasoning-effort", "low"]),
    "qwen36-fast": (
        "qwen/qwen3.6-35b-a3b",
        ["--no-reasoning", "--structured-outputs"],
    ),
    "glm53-flash-low": (
        "z-ai/glm-5.3-flash",
        ["--reasoning-effort", "low", "--structured-outputs"],
    ),
}
tag = sys.argv[1]
model, extra = CONFIG[tag]


def state(**kw):
    (BASE / (tag + "-status.json")).write_text(
        json.dumps({"time": time.time(), "model": model, **kw}, indent=2)
    )


cmd = [
    sys.executable,
    "-m",
    "experiments.open_models.ww.summary_db_runner",
    "run",
    "--model",
    model,
    "--judges",
    "2",
    "--max-output-tokens",
    "65536",
    "--trace-concurrency",
    "2",
    "--artifact-tag",
    tag,
    *extra,
]
root = BASE / ("artifacts-" + tag) / model.replace("/", "__") / "judges-2"
state(phase="pilot_three")
rc = subprocess.call(cmd + ["--pilot-three", "--retry-failed"], cwd=ROOT)
pilot = []
for sub, fname, n in [
    ("hand", "Hand-Crafted.parquet", 2),
    ("algo", "Algorithm-Generated.parquet", 1),
]:
    for tid in pd.read_parquet(BASE / "data" / fname).head(n)["question_ID"]:
        p = root / sub / str(tid) / "result.json"
        if p.exists():
            pilot.append(json.loads(p.read_text()))
if rc or len(pilot) != 3 or any(r["status"] != "ok" for r in pilot):
    state(phase="pilot_failed", returncode=rc, results=pilot)
    raise SystemExit(1)
state(phase="pilot_passed", results=pilot)
for attempt in range(1, 5):
    state(phase="full_grid", attempt=attempt, pilot_valid=3)
    rc = subprocess.call(cmd + ["--retry-failed"], cwd=ROOT)
    counts = []
    for sub, n in [("hand", 58), ("algo", 126)]:
        rs = [
            json.loads(p.read_text())
            for p in (root / sub).glob("*/result.json")
        ]
        counts.append(
            {
                "subset": sub,
                "expected": n,
                "completed": len(rs),
                "valid": sum(r["status"] == "ok" for r in rs),
            }
        )
    if all(r["valid"] == r["expected"] for r in counts):
        state(phase="complete", results=counts)
        break
else:
    state(phase="needs_inspection", results=counts)
