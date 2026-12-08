"""One fixed judge-count series: three-case smoke gate, full WW,
bounded retries.
"""

import hashlib
import json
import subprocess
import sys
import time

import pandas as pd
from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.tracking.run_identity_and_costs import identity
from experiments.open_models.ww.scoring import agent_matches

BASE = EXPERIMENTS_DIR
ROOT = BASE.parents[1]
judges = int(sys.argv[1])
assert judges in [3, 4, 5]
TAG = f"glm53-flash-low-judges-{judges}"
MODEL = "z-ai/glm-5.3-flash"
FOLDER = (
    BASE
    / ("artifacts-" + TAG)
    / MODEL.replace("/", "__")
    / (f"judges-{judges}")
)
CMD = [
    sys.executable,
    "-m",
    "experiments.open_models.ww.summary_db_runner",
    "run",
    "--model",
    MODEL,
    "--judges",
    str(judges),
    "--reasoning-effort",
    "low",
    "--structured-outputs",
    "--max-output-tokens",
    "65536",
    "--trace-concurrency",
    "2",
    "--artifact-tag",
    TAG,
    "--retry-failed",
]


def state(**kw):
    (BASE / (TAG + "-status.json")).write_text(
        json.dumps(
            {
                "run_id": identity(FOLDER)["run_id"],
                "conference": "ICDE",
                "model": MODEL,
                "intermediate_judges": judges,
                "aggregators": 1,
                "time": time.time(),
                **kw,
            },
            indent=2,
        )
    )


def stats():
    output = []
    for subset, total in [("hand", 58), ("algo", 126)]:
        records = []
        verified = 0
        for path in (FOLDER / subset).glob("*/result.json"):
            data = json.loads(path.read_text())
            records.append(data)
            receipt = path.parent / "langfuse-receipt.json"
            if receipt.exists():
                info = json.loads(receipt.read_text())
                verified += (
                    info.get("verified") is True
                    and info.get("fingerprint")
                    == hashlib.sha256(
                        json.dumps(data, sort_keys=True).encode()
                    ).hexdigest()
                )
        ok = [r for r in records if r["status"] == "ok"]
        output.append(
            {
                "subset": subset,
                "expected": total,
                "completed": len(records),
                "valid": len(ok),
                "verified": verified,
                "agent_correct": sum(
                    agent_matches(
                        r["prediction"]["agent"], r["reference"]["agent"]
                    )
                    for r in ok
                ),
                "step_correct": sum(
                    r["prediction"]["step"] == r["reference"]["step"]
                    for r in ok
                ),
                "joint_correct": sum(
                    agent_matches(
                        r["prediction"]["agent"], r["reference"]["agent"]
                    )
                    and r["prediction"]["step"] == r["reference"]["step"]
                    for r in ok
                ),
            }
        )
    return output


state(phase="pilot_three")
rc = subprocess.call(CMD + ["--pilot-three"], cwd=ROOT)
pilot = []
for subset, fname, n in [
    ("hand", "Hand-Crafted.parquet", 2),
    ("algo", "Algorithm-Generated.parquet", 1),
]:
    for tid in pd.read_parquet(BASE / "data" / fname).head(n)["question_ID"]:
        path = FOLDER / subset / str(tid) / "result.json"
        receipt = path.parent / "langfuse-receipt.json"
        if path.exists() and receipt.exists():
            d = json.loads(path.read_text())
            r = json.loads(receipt.read_text())
            pilot.append(
                d["status"] == "ok"
                and r.get("verified") is True
                and r.get("fingerprint")
                == hashlib.sha256(
                    json.dumps(d, sort_keys=True).encode()
                ).hexdigest()
            )
if rc or len(pilot) != 3 or not all(pilot):
    state(phase="pilot_failed", returncode=rc, counts=stats())
    raise SystemExit(1)
for attempt in range(1, 5):
    state(phase="full_grid", attempt=attempt, pilot_valid=3)
    rc = subprocess.call(CMD, cwd=ROOT)
    counts = stats()
    if all(
        x["valid"] == x["expected"] and x["verified"] == x["expected"]
        for x in counts
    ):
        state(
            phase="complete",
            counts=counts,
            sheet_sync="pending_active_connector_turn",
        )
        (BASE / (TAG + "-sheet-ready.json")).write_text(
            json.dumps(
                {
                    "status": "ready_for_google_sheets",
                    "counts": counts,
                    "artifact_root": str(FOLDER),
                    "model": MODEL,
                    "judges": judges,
                    "aggregators": 1,
                    "temperature": 0,
                    "reasoning_effort": "low",
                },
                indent=2,
            )
        )
        break
    if rc:
        state(phase="runtime_or_tracing_failure", returncode=rc, counts=counts)
        raise SystemExit(rc)
else:
    state(phase="needs_inspection", counts=counts)
