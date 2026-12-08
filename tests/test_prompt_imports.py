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
