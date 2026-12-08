"Resume failed cases with verified tracing and explicit provider amendment."

import json
import os
import subprocess
import sys
import time

from experiments.open_models.common.paths import EXPERIMENTS_DIR

BASE = EXPERIMENTS_DIR
ROOT = BASE.parents[1]
name = sys.argv[1]
settings = {
    "zai": (
        "z-ai/glm-5.3",
        "artifacts",
        [
            "--reasoning-enabled",
            "--max-output-tokens",
            "131072",
            "--structured-outputs",
        ],
        {
            "WW_API_ENDPOINT": (
                "https://api.z.ai/api/coding/paas/v4/chat/completions"
            ),
            "WW_API_MODEL": "glm-5.3",
            "WW_REQUEST_CONCURRENCY": "1",
            "WW_PROVIDER": "zai",
            "WW_KEY_NAME": "ZAI_API_KEY",
        },
    ),
    "qwen36": (
        "qwen/qwen3.6-35b-a3b",
        "artifacts-qwen36-fast",
        [
            "--no-reasoning",
            "--max-output-tokens",
            "65536",
            "--structured-outputs",
            "--artifact-tag",
            "qwen36-fast",
        ],
        {},
    ),
    "go": (
        "deepseek/deepseek-v4.1-flash",
        "artifacts",
        ["--reasoning-enabled", "--max-output-tokens", "1000000"],
        {
            "WW_API_ENDPOINT": (
                "https://opencode.ai/inference/go/openai/v1/chat/completions"
            ),
            "WW_API_MODEL": "deepseek-v4.1-flash",
            "WW_PROVIDER": "go",
            "WW_KEY_NAME": "OPENCODE_API_KEY",
        },
    ),
}
model, artifact, extra, env = settings[name]
os.environ.update(env)
for attempt in range(1, 5):
    state = {
        "phase": "running",
        "provider": name,
        "attempt": attempt,
        "model": model,
        "time": time.time(),
    }
    (BASE / (name + "-resume-status.json")).write_text(
        json.dumps(state, indent=2)
    )
    rc = subprocess.call(
        [
            sys.executable,
            "-m",
            "experiments.open_models.ww.summary_db_runner",
            "run",
            "--model",
            model,
            "--judges",
            "2",
            "--retry-failed",
            "--trace-concurrency",
            "1" if name == "zai" else "2",
            *extra,
        ],
        cwd=ROOT,
        env=os.environ,
    )
    root = BASE / artifact / model.replace("/", "__") / "judges-2"
    counts = []
    for sub, n in [("hand", 58), ("algo", 126)]:
        rs = []
        for p in (root / sub).glob("*/result.json"):
            try:
                rs.append(json.loads(p.read_text()))
            except ValueError:
                pass
        receipts = list((root / sub).glob("*/langfuse-receipt.json"))
        verified = sum(
            json.loads(p.read_text()).get("verified") is True for p in receipts
        )
        counts.append(
            {
                "subset": sub,
                "valid": sum(r["status"] == "ok" for r in rs),
                "verified_traces": verified,
                "expected": n,
            }
        )
    if all(
        x["valid"] == x["expected"] and x["verified_traces"] == x["expected"]
        for x in counts
    ):
        state.update(phase="complete", counts=counts)
        break
    if rc:
        state.update(
            phase="telemetry_or_runtime_failure", returncode=rc, counts=counts
        )
        break
else:
    state.update(phase="needs_inspection", counts=counts)
(BASE / (name + "-resume-status.json")).write_text(json.dumps(state, indent=2))
