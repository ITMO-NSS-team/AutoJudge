import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "ww_count_runner", Path(__file__).resolve().parents[1] / "experiments/open_models/run.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.mark.parametrize("count", [1, 2, 3, 6])
def test_exact_intermediate_count_and_one_aggregator(tmp_path, monkeypatch, count):
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m, "ART", tmp_path / "artifacts")
    monkeypatch.setattr(m, "RETRY_FAILED", True, raising=False)
    summary = tmp_path / "summaries/hand/trace.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"steps": [{"state_id": "trace_1", "summary": "Evidence"}]}))
    runner = object.__new__(m.Runner)
    runner.model = "test/model"
    stages = []

    async def agent(path, stage, *a, **k):
        stages.append(stage)
        if stage == "pool":
            return json.dumps(
                [
                    {"name": f"JUDGE_{i}", "instructions": "Check evidence", "mcp_tools": []}
                    for i in range(count)
                ]
                + [{"name": "FINAL_AGGREGATOR", "instructions": "Aggregate", "mcp_tools": []}]
            )
        if stage == "aggregator":
            return json.dumps({"agent": "WebSurfer", "step": 1, "reason": "Evidence"})
        return "Finding"

    monkeypatch.setattr(runner, "agent", agent)
    asyncio.run(
        runner._trace_impl(
            "hand",
            {
                "question_ID": "trace",
                "question": "Task",
                "history": [{}],
                "mistake_agent": "WebSurfer",
                "mistake_step": 0,
            },
            count,
        )
    )
    assert stages.count("pool") == stages.count("aggregator") == 1
    assert len([s for s in stages if s.startswith("judge-")]) == count
    root = tmp_path / "artifacts/test__model" / f"judges-{count}/hand/trace"
    result = json.loads((root / "result.json").read_text())
    pool = json.loads((root / "pool.json").read_text())
    assert result["status"] == "ok" and result["judges"] == count
    assert len(pool) == count + 1


def test_split_trackers_do_not_modify_the_full_condition(tmp_path, monkeypatch):
    import ww_deepseek_pool_sizes as series
    from experiment_config import ExperimentConfig

    import experiment_config

    monkeypatch.setattr(experiment_config, "identity", lambda root: {"run_id": str(root)})
    monkeypatch.setattr(series, "BASE", tmp_path)
    all_splits = ExperimentConfig(tmp_path, "full", 2)
    algo = ExperimentConfig(tmp_path, "algo-only", 2, subsets=("algo",))
    original_paths = series.paths
    assert set(series.stats(2, config=algo)["counts"]) == {"algo"}
    assert set(series.stats(2, config=all_splits)["counts"]) == {"hand", "algo"}
    assert series.paths is original_paths
    assert series.DATASETS == [
        ("hand", "Hand-Crafted.parquet", 58),
        ("algo", "Algorithm-Generated.parquet", 126),
    ]
    row = series.tracker(2, config=algo)["row"]
    assert row[11:13] == ["—", "—"]
    assert row[21] == "—"
