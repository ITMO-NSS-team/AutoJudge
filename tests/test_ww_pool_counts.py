import asyncio
import json

import pytest

from experiments.open_models.ww import summary_db_runner as m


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
    from experiments.open_models.common import config as experiment_config
    from experiments.open_models.common.config import ExperimentConfig
    from experiments.open_models.ww import deepseek_judge_count_sweep as series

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
