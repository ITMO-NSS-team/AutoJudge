import asyncio
import json

import httpx

from experiments.open_models.ww import summary_db_runner as module


def test_stream_retries_empty_content_and_preserves_usage(tmp_path):
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        content = None if len(requests) == 1 else "OK"
        events = [
            {
                "provider": "mock",
                "choices": [{"delta": {"content": content}, "finish_reason": "stop"}],
            },
            {"choices": [], "usage": {"cost": 0.01, "prompt_tokens": 1, "completion_tokens": 1}},
        ]
        return httpx.Response(
            200,
            text="".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n",
        )

    async def run():
        runner = module.Runner("offline-test", module.MODEL, tracing=object())
        await runner.client.aclose()
        runner.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await runner.call(tmp_path, "judge", [])
        finally:
            await runner.client.aclose()

    result = asyncio.run(run())
    assert result["content"] == "OK"
    assert len(requests) == 2
    assert all(r["temperature"] == 0 and r["max_tokens"] == 1000000 for r in requests)
    assert all("Relace" in r["provider"]["ignore"] for r in requests)
    calls = [json.loads(p.read_text()) for p in (tmp_path / "calls").glob("*.json")]
    assert len(calls) == 2
    assert sum(r["response"]["usage"]["cost"] for r in calls) == 0.02
    assert any("error" in r for r in calls)
    assert not list((tmp_path / "pending").glob("*.json"))


def test_runner_settings_do_not_leak_between_conditions(tmp_path, monkeypatch):
    """Two live runners keep separate provider/limits despite legacy global changes."""
    from autojudge.judge_eval.config import TransportSettings

    bodies = []

    def handler(request):
        bodies.append((str(request.url), json.loads(request.content)))
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
        )

    async def evaluate():
        first = module.Runner(
            "test",
            module.MODEL,
            tracing=object(),
            settings=TransportSettings.deepseek_go(max_output_tokens=65536),
        )
        second = module.Runner(
            "test",
            "other-model",
            tracing=object(),
            settings=TransportSettings(api_model="other-model", max_output_tokens=128),
        )
        monkeypatch.setattr(module, "MAX_OUTPUT_TOKENS", 7)
        monkeypatch.setattr(module, "NO_REASONING", True)
        for index, runner in enumerate([first, second]):
            await runner.client.aclose()
            runner.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                await runner.call(tmp_path / str(index), "judge", [])
            finally:
                await runner.client.aclose()

    asyncio.run(evaluate())
    assert bodies[0][0].startswith("https://opencode.ai/")
    assert bodies[0][1]["reasoning"] == {"enabled": True}
    assert bodies[0][1]["max_tokens"] == 65536
    assert "provider" not in bodies[0][1]
    assert bodies[1][0].startswith("https://openrouter.ai/")
    assert bodies[1][1]["max_tokens"] == 128
    assert "reasoning" not in bodies[1][1]


def test_ww_prompt_appendices_preserve_the_recorded_experiment():
    """The refactor must not silently change the brevity amendment of existing runs."""
    import hashlib

    from autojudge.meta_agents.prompts.evaluation import ww_brevity

    recorded = {
        "pool": "a590decab0b0950493796cf7e2df4104a814b15725634f02b17f1eb9792edf21",
        "judge-0": "76852506a4ae3296a99905a8c66528a4450f7fa11b4d08354e11633e525d2c5e",
        "aggregator": "08eacfaf2a982ac69e127edd69f553c143d6d53c135523b80e5270c84ae5c0cc",
    }
    for stage, digest in recorded.items():
        assert hashlib.sha256(ww_brevity(stage).encode()).hexdigest() == digest


def test_shared_conversation_uses_benchmark_retrieval_and_prompt(tmp_path, monkeypatch):
    from autojudge.meta_agents.prompts.evaluation import trail_brevity, ww_brevity
    from experiments.open_models.trail import glm_summary_db as trail

    for runner_class, target, suffix in [
        (module.Runner, module, ww_brevity),
        (trail.TrailRunner, trail, trail_brevity),
    ]:
        runner = object.__new__(runner_class)
        seen = []
        retrievals = []

        async def call(path, stage, messages, tools):
            seen.append([dict(message) for message in messages])
            if len(seen) == 1:
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "tool-1",
                            "function": {
                                "name": "get_content_tool",
                                "arguments": '{"state_id":"trace_1","table_name":"test"}',
                            },
                        }
                    ],
                }
            return {"role": "assistant", "content": "verdict"}

        def retrieve(subset, trace_id, arguments):
            retrievals.append((subset, trace_id, arguments))
            return {"message": "Success", "content": "original evidence"}

        monkeypatch.setattr(runner, "call", call)
        monkeypatch.setattr(target, "fetch", retrieve)
        result = asyncio.run(
            runner.agent(
                tmp_path / runner_class.__name__, "judge-0", "Instructions", {}, "subset", "trace"
            )
        )
        assert result == "verdict"
        assert seen[0][0]["content"] == "Instructions" + suffix("judge-0")
        assert retrievals == [("subset", "trace", {"state_id": "trace_1", "table_name": "test"})]
        assert seen[1][-1]["role"] == "tool"
        assert json.loads(seen[1][-1]["content"])["content"] == "original evidence"
        artifacts = list((tmp_path / runner_class.__name__ / "retrieval").glob("*.json"))
        assert len(artifacts) == 1


def test_pumpkin_smoke_uses_isolated_root(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from experiments.open_models.pumpkin import full_trace_comparison

    input_path = tmp_path / "input.json"
    input_path.write_text('{"query":"Test","history_for_evaluating":{}}')
    case = {
        "subset": "small",
        "trace_id": "smoke-trace",
        "input_path": str(input_path),
        "input_sha256": full_trace_comparison.full.engine.sha(input_path),
        "reference": 1,
    }
    config = SimpleNamespace(root=tmp_path / "isolated", run_id="smoke-run")

    def forbidden(*args):
        raise AssertionError("The normal experiment setup must stay untouched")

    async def agent(path, stage, *args):
        if stage == "pool":
            return json.dumps(
                [
                    {"name": name, "instructions": "Check evidence", "mcp_tools": []}
                    for name in ["judge_a", "judge_b", "FINAL_AGGREGATOR"]
                ]
            )
        if stage == "aggregator":
            return '{"score":"ideal","justification":"Supported"}'
        return "Evidence"

    published = []

    async def publish(path, result, *args, **kwargs):
        published.append((path, result))

    runner = SimpleNamespace(agent=agent, tracing=SimpleNamespace(publish=publish))
    monkeypatch.setattr(full_trace_comparison, "setup", forbidden)
    asyncio.run(full_trace_comparison.evaluate(runner, "autojudge", case, config=config))
    path, result = published[0]
    assert path == config.root / "small" / "smoke-trace"
    assert result["status"] == "ok"
    assert result["run_id"] == "smoke-run"
    assert json.loads((path / "result.json").read_text()) == result
