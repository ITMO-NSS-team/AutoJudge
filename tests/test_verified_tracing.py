import asyncio
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock

import pytest

spec = importlib.util.spec_from_file_location(
    "verified_tracing", Path(__file__).resolve().parents[1] / "experiments/open_models/tracing.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_readback_requires_actual_observations_and_matching_output(tmp_path, monkeypatch):
    monkeypatch.setattr(
        m,
        "dotenv_values",
        lambda _: {
            "LANGFUSE_HOST": "https://lf.example",
            "LANGFUSE_PUBLIC_KEY": "public",
            "LANGFUSE_SECRET_KEY": "secret",
        },
    )
    monkeypatch.setattr(
        m.httpx,
        "get",
        lambda *a, **k: m.httpx.Response(
            200,
            json={"data": [{"id": "p", "name": "test"}]},
            request=m.httpx.Request("GET", "https://lf.example"),
        ),
    )
    sdk = MagicMock()
    sdk.start_as_current_observation.side_effect = lambda **kw: nullcontext(MagicMock())
    monkeypatch.setattr(m, "Langfuse", lambda **kw: sdk)
    monkeypatch.setattr(m, "identity", lambda _: {"run_id": "icde-ww-test-run"})
    path = tmp_path
    (path / "calls").mkdir()
    (path / "calls/one.json").write_text(
        json.dumps(
            {
                "stage": "pool",
                "request": {"model": "model"},
                "response": {"usage": {"prompt_tokens": 1, "completion_tokens": 2}},
            }
        )
    )
    result = {"status": "ok", "subset": "hand"}
    ready = False
    tagged = False

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, *args):
            return m.httpx.Response(
                200,
                json={
                    "output": result,
                    "tags": ["icde-ww-test-run"] if tagged else [],
                    "observations": [{"type": "GENERATION"}] if ready else [],
                },
            )

    monkeypatch.setattr(m.httpx, "AsyncClient", lambda **kwargs: Client())

    async def no_wait(_):
        pass

    monkeypatch.setattr(m.asyncio, "sleep", no_wait)
    tracing = m.VerifiedTracing()
    with pytest.raises(RuntimeError, match="read-back"):
        asyncio.run(tracing.publish(path, result, "model"))
    assert not (path / "langfuse-receipt.json").exists()
    ready = True
    with pytest.raises(RuntimeError, match="read-back"):
        asyncio.run(tracing.publish(path, result, "model"))
    assert not (path / "langfuse-receipt.json").exists()
    tagged = True
    receipt = asyncio.run(tracing.publish(path, result, "model"))
    assert receipt["verified"] and receipt["generations"] == 1
    assert json.loads((path / "langfuse-receipt.json").read_text())["project_name"] == "test"
