"""TRAIL GAIA117, per-trace1 microjudge+1aggregator, DeepSeek/OpenCode Go."""

import argparse
import asyncio
import json

from experiments.open_models.tracking.run_identity_and_costs import identity
from experiments.open_models.trail import deepseek_per_trace_pool as task
from experiments.open_models.trail import glm_summary_db as trail

TAG = "trail-deepseek-go-summary-db-judges-1-20261208"
ROOT = (
    task.BASE
    / ("artifacts-" + TAG)
    / task.MODEL.replace("/", "__")
    / "judges-1"
)
RUN_ID = identity(ROOT)["run_id"]


class SingleTrailRunner(trail.TrailRunner):
    """Keep the existing single-judge runner API for offline callers."""

    intermediate_judges = 1


CONFIG = task.ExperimentConfig(task.BASE, TAG, 1, subsets=("gaia",))
EXPERIMENT = task.TrailExperiment(CONFIG, runner_class=SingleTrailRunner)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["run", "status", "tracker"],
        default="run",
        nargs="?",
    )
    a = p.parse_args()
    if a.action == "run":
        asyncio.run(EXPERIMENT.launch())
    elif a.action == "status":
        print(json.dumps(EXPERIMENT.snapshot(persist=False)))
    else:
        print(json.dumps(EXPERIMENT.tracker(), ensure_ascii=False))
