"""Prompt imports must not initialize models or require API keys."""

import os
import subprocess
import sys
from pathlib import Path


def test_library_prompts_import_without_agents_or_credentials(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.endswith(("API_KEY", "SECRET_KEY", "PUBLIC_KEY"))
    }
    env["PYTHONPATH"] = str(root / "src")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import autojudge
from autojudge.meta_agents import prompts
from autojudge.meta_agents import prompt_registry
from autojudge.judge_eval.config import TransportSettings

assert "autojudge.agent_pool" not in sys.modules
assert "autojudge.meta_agents.pool_gen" not in sys.modules
assert "autojudge.main" not in sys.modules
for name in prompts.__all__:
    assert hasattr(prompts, name), name
assert prompt_registry.ww_brevity is prompts.ww_brevity
assert TransportSettings.deepseek_go().reasoning_enabled
""",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def test_library_prompt_corpus_has_no_glued_numeric_instructions():
    import importlib
    import pkgutil
    import re
    from string import Template

    from autojudge.meta_agents import prompts
    from autojudge.meta_agents.prompts import evaluation

    # Inspect rendered strings, not source lines: concatenation can hide typos.
    pattern = re.compile(
        r"\b(?:across|exactly|plus|for|after|before|under|below|over|only)\d"
        r"|\b\d+(?:judges?|aggregators?|traces?)\b",
        re.IGNORECASE,
    )
    corpus = []
    modules = [prompts.__name__] + [
        info.name
        for info in pkgutil.walk_packages(
            prompts.__path__, prompts.__name__ + "."
        )
    ]
    for module_name in modules:
        module = importlib.import_module(module_name)
        for name, value in vars(module).items():
            if name.startswith("_"):
                continue
            if isinstance(value, Template):
                value = value.template
            if isinstance(value, str):
                corpus.append((f"{module_name}.{name}", value))
    for count in (1, 2, 3, 6):
        corpus.extend(
            [
                (f"ww pool {count}", evaluation.ww_pool_requirement(count)),
                (
                    f"TRAIL pool {count}",
                    evaluation.trail_pool_requirement(count),
                ),
                (
                    f"ww correction {count}",
                    evaluation.ww_pool_correction(count, 0, 2),
                ),
                (
                    f"TRAIL correction {count}",
                    evaluation.trail_pool_correction(count),
                ),
            ]
        )
    for name, text in corpus:
        assert not pattern.search(text), (name, text)


def test_correction_prompts_keep_counts_and_aggregator_separate():
    from autojudge.meta_agents.prompts import evaluation

    assert "exactly 2 judges plus 1 FINAL_AGGREGATOR" in (
        evaluation.PUMPKIN_POOL_CORRECTION
    )
    assert "exactly 2 intermediates plus 1 FINAL_AGGREGATOR" in (
        evaluation.FULL_TRACE_POOL_CORRECTION
    )
    assert "across 117 different TRAIL GAIA executions" in (
        evaluation.TRAIL_REUSED_POOL
    )
    assert "exactly 2 judges + 1 FINAL_AGGREGATOR" in (
        evaluation.TRAIL_REUSED_POOL
    )


def test_summary_prompt_json_example_stays_valid():
    import json

    from autojudge.meta_agents.prompts.evaluation import WW_STEP_SUMMARY

    example = WW_STEP_SUMMARY.split("Return JSON ", 1)[1]
    parsed, _ = json.JSONDecoder().raw_decode(example)
    assert set(parsed["steps"][0]) == {"state_id", "step", "agent", "summary"}
