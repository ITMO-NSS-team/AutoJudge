"""Read-only monitor for six Z.ai jobs; no API retries or process restarts."""

import collections
import json
import time

from experiments.open_models.baselines import full_trace_comparison as f
from experiments.open_models.pumpkin import full_trace_comparison as p

BASE = f.BASE
while True:
    try:
        jobs = []
        for kind in ["ww", "trail", "pumpkin"]:
            for method in ["authors", "autojudge"]:
                tag, root, rid = (
                    p.setup(method)
                    if kind == "pumpkin"
                    else f.setup(kind, method)
                )
                counts = (
                    p.counts(method)
                    if kind == "pumpkin"
                    else f.counts(kind, method)
                )
                state = json.loads((BASE / (tag + "-status.json")).read_text())
                pending = []
                errors = collections.Counter()
                tools = 0
                for file in root.glob("**/pending/*.json"):
                    d = json.loads(file.read_text())
                    idle = time.time() - d.get(
                        "last_activity", d.get("started", time.time())
                    )
                    pending.append(
                        {
                            "stage": d.get("stage"),
                            "state": d.get("state"),
                            "age": time.time() - d.get("started", time.time()),
                            "idle": idle,
                            "stalled": idle > 180,
                        }
                    )
                for file in root.glob("**/result.json"):
                    r = json.loads(file.read_text())
                    if r["status"] != "ok":
                        errors[r.get("error", r["status"]).split("\n")[0]] += 1
                jobs.append(
                    {
                        "tag": tag,
                        "run_id": rid,
                        "phase": state["phase"],
                        "counts": counts,
                        "active": pending,
                        "errors": dict(errors),
                    }
                )
        snap = {"time": time.time(), "jobs": jobs}
        (BASE / "zai-monitor-status.json").write_text(
            json.dumps(snap, ensure_ascii=False, indent=2)
        )
        with (BASE / "zai-monitor-history.jsonl").open("a") as out:
            out.write(json.dumps(snap, ensure_ascii=False) + "\n")
        if all(
            j["phase"]
            in [
                "complete",
                "finished_with_context_limits",
                "needs_inspection",
                "pilot_failed",
                "runtime_or_tracing_failure",
            ]
            for j in jobs
        ):
            break
    except (OSError, ValueError) as e:
        (BASE / "zai-monitor-warning.json").write_text(
            json.dumps(
                {
                    "time": time.time(),
                    "error": type(e).__name__ + ": " + str(e),
                }
            )
        )
    time.sleep(30)
