"""Resume the technical pilot, gate the full DeepSeek grid, persist status."""

import json
import os
import subprocess
import sys
import time

from experiments.open_models.common.paths import EXPERIMENTS_DIR

BASE = EXPERIMENTS_DIR
ROOT = BASE.parents[1]
MODEL = "deepseek/deepseek-v4.1-flash"


def status(**kw):
    (BASE / "supervisor-status.json").write_text(
        json.dumps({"time": time.time(), **kw}, indent=2)
    )


def main():
    # Optional existing pilot PID prevents overlapping paid requests.
    if len(sys.argv) > 1:
        pid = int(sys.argv[1])
        status(phase="waiting_for_existing_pilot", pid=pid)
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(5)
    models = [MODEL, "z-ai/glm-5.3", "qwen/qwen3.5-35b-a3b"]
    import pandas as pd

    first = {
        sub: str(pd.read_parquet(BASE / "data" / fname).iloc[0]["question_ID"])
        for sub, fname in [
            ("hand", "Hand-Crafted.parquet"),
            ("algo", "Algorithm-Generated.parquet"),
        ]
    }
    for model in models:
        command = [
            sys.executable,
            "-m",
            "experiments.open_models.ww.summary_db_runner",
            "run",
            "--model",
            model,
        ]
        status(phase="pilot", model=model)
        rc = subprocess.call(command + ["--limit", "1"], cwd=ROOT)
        results = []
        for n in [2, 3, 4, 5]:
            for sub, tid in first.items():
                p = (
                    BASE
                    / "artifacts"
                    / model.replace("/", "__")
                    / f"judges-{n}"
                    / sub
                    / tid
                    / "result.json"
                )
                if p.exists():
                    results.append(json.loads(p.read_text()))
        if (
            rc
            or len(results) != 8
            or any(r["status"] != "ok" for r in results)
        ):
            status(
                phase="pilot_failed",
                model=model,
                returncode=rc,
                results=len(results),
                failures=[r for r in results if r["status"] != "ok"],
            )
            return 1
        status(
            phase="full_grid",
            model=model,
            judges=[2, 3, 4, 5],
            hand=58,
            algo=126,
        )
        rc = subprocess.call(command, cwd=ROOT)
        subprocess.call(
            [
                sys.executable,
                "-m",
                "experiments.open_models.ww.summary_db_runner",
                "report",
                "--model",
                model,
            ],
            cwd=ROOT,
        )
        if rc:
            status(phase="failed", model=model, returncode=rc)
            return rc
    status(phase="complete", models=models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
