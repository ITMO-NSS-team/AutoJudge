import asyncio
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/open_models"))
import trail_deepseek_reused as reused


def pool():
    return [
        {
            "name": name,
            "instructions": "Inspect the current summary; retrieve current span IDs as needed.",
            "mcp_tools": ["get_content_tool"],
        }
        for name in ["judge_a", "judge_b", "FINAL_AGGREGATOR"]
    ]


def test_reuse_never_calls_model_and_keeps_same_pool(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    p = shared / "pool.json"
    p.write_text(json.dumps(pool()))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    (shared / "manifest.json").write_text(json.dumps({"pool_sha256": sha}))
    monkeypatch.setattr(reused, "SHARED", shared)
    runner = object.__new__(reused.ReusedTrailRunner)

    async def forbidden(*a, **k):
        raise AssertionError("Model call during pool reuse")

    monkeypatch.setattr(runner, "agent", forbidden)
    monkeypatch.setattr(runner, "call", forbidden)
    for tid in ["trace-a", "trace-b", "retry-trace-a"]:
        target = tmp_path / tid
        actual = asyncio.run(runner.build_pool(target, {}, "gaia", tid))
        assert actual == pool()
        assert json.loads((target / "pool-reference.json").read_text())["pool_sha256"] == sha
    p.write_text(json.dumps(pool() + [pool()[0]]))
    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(runner.build_pool(tmp_path / "changed", {}, "gaia", "trace-c"))


def test_shared_pool_rejects_seed_specific_ids():
    bad = pool()
    bad[0]["instructions"] = "Retrieve span abcdef0123456789."
    with pytest.raises(ValueError, match="hardcodes"):
        reused.validate_pool(bad)
