"""One cached AutoJudge pool for 117 TRAIL GAIA summaries on OpenCode Go."""

import argparse
import asyncio
import fcntl
import json
import re

from autojudge.meta_agents.prompts import evaluation as evaluation_prompts
from experiments.open_models.tracking.run_identity_and_costs import identity
from experiments.open_models.trail import deepseek_per_trace_pool as task
from experiments.open_models.trail import glm_summary_db as trail
from experiments.open_models.ww import summary_db_runner as engine

TAG = "trail-deepseek-go-summary-db-reused-judges-2-20261208"
ROOT = (
    task.BASE
    / ("artifacts-" + TAG)
    / task.MODEL.replace("/", "__")
    / "judges-2"
)
RUN_ID = identity(ROOT)["run_id"]
SHARED = ROOT / "_shared" / "pool"
ORIGINAL_RUNNER = trail.TrailRunner
REUSE_INSTRUCTION = evaluation_prompts.TRAIL_REUSED_POOL


def validate_pool(pool):
    if not isinstance(pool, list) or len(pool) != 3:
        raise ValueError("Expected exactly 2 judges + aggregator")
    names = [p.get("name") for p in pool]
    if len(set(names)) != 3 or names.count("FINAL_AGGREGATOR") != 1:
        raise ValueError("Invalid shared pool names")
    for p in pool:
        if (
            not isinstance(p.get("instructions"), str)
            or not p["instructions"].strip()
        ):
            raise ValueError("Empty shared judge instruction")
        if not isinstance(p.get("mcp_tools"), list):
            raise ValueError("Invalid tools list")
        if re.search(
            r"(?<![a-fA-F0-9])[a-fA-F0-9]{16,64}(?![a-fA-F0-9])", json.dumps(p)
        ):
            raise ValueError("Shared pool hardcodes a trace/span/hash ID")
    return pool


def load_pool(shared=None):
    shared = SHARED if shared is None else shared
    pool = json.loads((shared / "pool.json").read_text())
    validate_pool(pool)
    manifest = json.loads((shared / "manifest.json").read_text())
    actual = engine.sha(shared / "pool.json")
    if manifest["pool_sha256"] != actual:
        raise RuntimeError(
            "Cached pool changed: refusing to regenerate or continue"
        )
    return pool, actual


class ReusedTrailRunner(ORIGINAL_RUNNER):
    @property
    def shared_path(self):
        return (
            self.root / "_shared" / "pool"
            if getattr(self, "config", None)
            else SHARED
        )

    async def agent(
        self, path, stage, instructions, payload, subset, tid, tools=True
    ):
        if stage == "pool":
            instructions += REUSE_INSTRUCTION
        return await super().agent(
            path, stage, instructions, payload, subset, tid, tools
        )

    async def prepare_shared_pool(self, cases):
        assert len(cases) == 117 and all(c["subset"] == "gaia" for c in cases)
        self.shared_path.mkdir(parents=True, exist_ok=True)
        with (self.shared_path / "creation.lock").open("a") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.2)
            try:
                c = cases[0]
                summary = json.loads(
                    (
                        trail.PREP / "gaia" / (c["trace_id"] + ".json")
                    ).read_text()
                )
                payload = {
                    "query": (evaluation_prompts.TRAIL_QUERY),
                    "history_for_evaluating": summary,
                    "table_name": "trail",
                    "valid_span_ids": c["spans"],
                }
                if not (self.shared_path / "pool.json").exists():
                    engine.dump(self.shared_path / "input.json", payload)
                    pool = validate_pool(
                        await super().build_pool(
                            self.shared_path, payload, "gaia", c["trace_id"]
                        )
                    )
                    engine.dump(self.shared_path / "pool.json", pool)
                else:
                    validate_pool(
                        json.loads(
                            (self.shared_path / "pool.json").read_text()
                        )
                    )
                sha = engine.sha(self.shared_path / "pool.json")
                if not (self.shared_path / "manifest.json").exists():
                    engine.dump(
                        self.shared_path / "manifest.json",
                        {
                            "run_id": self.run_id,
                            "pool_sha256": sha,
                            "seed_trace": c["trace_id"],
                            "seed_summary_sha256": c["summary_sha256"],
                            "seed_selection": (
                                "first GAIA in fixed audited ordering, "
                                "independent of labels/predictions"
                            ),
                            "cases": 117,
                            "policy": (
                                "One successful construction, cache "
                                "immutable across all "
                                "traces/retries/resumes; "
                                "HTTP/pool-structure retries retained."
                            ),
                        },
                    )
                pool, sha = load_pool(self.shared_path)
                result = {
                    "status": "ok",
                    "benchmark": "TRAIL",
                    "kind": "shared_pool_construction",
                    "run_id": self.run_id,
                    "pool_sha256": sha,
                    "judges": 2,
                    "aggregators": 1,
                    "charged_once": True,
                }
                engine.dump(self.shared_path / "result.json", result)
                await self.tracing.publish(
                    self.shared_path, result, self.model, retrospective=False
                )
                protocol = json.loads(self.config.protocol_path.read_text())
                protocol.update(
                    pool="reused",
                    shared_pool_sha256=sha,
                    shared_pool_manifest=str(
                        self.shared_path / "manifest.json"
                    ),
                    pool_seed=c["trace_id"],
                    reuse_instruction=REUSE_INSTRUCTION,
                    pool_cost_accounting=(
                        "shared cost/tokens/HTTP included once in "
                        "GAIA evaluation; never duplicated into "
                        "per-trace calls"
                    ),
                )
                engine.dump(self.config.protocol_path, protocol)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    async def build_pool(self, path, payload, sub, tid):
        if sub != "gaia":
            raise ValueError("Only GAIA allowed")
        pool, sha = load_pool(self.shared_path)
        engine.dump(
            path / "pool-reference.json",
            {
                "run_id": self.run_id,
                "pool_sha256": sha,
                "shared_pool_path": str(self.shared_path / "pool.json"),
                "new_model_calls": 0,
            },
        )
        return pool


CONFIG = task.ExperimentConfig(
    task.BASE, TAG, 2, subsets=("gaia",), pool_mode="reused"
)
EXPERIMENT = task.TrailExperiment(CONFIG, runner_class=ReusedTrailRunner)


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
