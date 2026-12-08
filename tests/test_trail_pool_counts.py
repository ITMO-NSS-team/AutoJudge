import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/open_models"))
import trail_flash as trail
from trail_deepseek_single import SingleTrailRunner


@pytest.mark.parametrize("cls,n", [(SingleTrailRunner, 1), (trail.TrailRunner, 2)])
def test_trail_pool_executes_exact_microjudge_count(tmp_path, monkeypatch, cls, n):
    monkeypatch.setattr(trail, "ROOT", tmp_path / "results")
    monkeypatch.setattr(trail, "PREP", tmp_path / "prepared")
    p = trail.PREP / "gaia/trace.json"
    p.parent.mkdir(parents=True)
    p.write_text(
        json.dumps(
            {
                "step_by_step_summary": [
                    {"id": "trace_1", "span_id": "0123456789abcdef", "summary": "Evidence"}
                ]
            }
        )
    )
    runner = object.__new__(cls)
    runner.model = "offline"
    stages = []

    async def agent(path, stage, instructions, *args, **kwargs):
        stages.append(stage)
        if stage == "pool":
            assert f"exactly {n} intermediate judges" in instructions
            return json.dumps(
                {
                    "judges": [
                        {
                            "name": f"JUDGE_{i}",
                            "instructions": "Inspect all supported errors",
                            "mcp_tools": ["get_content_tool"],
                        }
                        for i in range(n)
                    ]
                    + [
                        {
                            "name": "FINAL_AGGREGATOR",
                            "instructions": "Aggregate",
                            "mcp_tools": ["get_content_tool"],
                        }
                    ]
                }
            )
        if stage == "aggregator":
            return json.dumps(
                {
                    "errors": [],
                    "scores": [
                        {
                            k: 3
                            for k in [
                                "reliability_score",
                                "security_score",
                                "instruction_adherence_score",
                                "plan_opt_score",
                                "overall",
                            ]
                        }
                    ],
                }
            )
        return "Finding"

    class Tracing:
        async def publish(self, path, result, model, **kwargs):
            assert result["judges"] == n

    runner.tracing = Tracing()
    monkeypatch.setattr(runner, "agent", agent)
    asyncio.run(
        runner.evaluate({"subset": "gaia", "trace_id": "trace", "spans": ["0123456789abcdef"]})
    )
    result = json.loads((trail.ROOT / "gaia/trace/result.json").read_text())
    assert result["status"] == "ok" and result["judges"] == n
    assert stages.count("pool") == stages.count("aggregator") == 1
    assert sum(s.startswith("judge-") for s in stages) == n


def test_trail_conditions_do_not_replace_shared_runner_or_settings():
    import trail_deepseek_go as task
    import trail_deepseek_reused as reused
    import trail_deepseek_single as single
    import trail_flash as trail

    assert task.DEFAULT_EXPERIMENT.config.judges == 2
    assert single.EXPERIMENT.config.judges == 1
    assert reused.EXPERIMENT.config.pool_mode == "reused"
    assert task.DEFAULT_EXPERIMENT.runner_class is trail.TrailRunner
    assert single.EXPERIMENT.runner_class is single.SingleTrailRunner
    assert reused.EXPERIMENT.runner_class is reused.ReusedTrailRunner
    assert len(trail.GROUPS) == 2  # Importing GAIA conditions must not drop SWE globally.
    assert all(g[0] == "gaia" for g in task.DEFAULT_EXPERIMENT.groups)
