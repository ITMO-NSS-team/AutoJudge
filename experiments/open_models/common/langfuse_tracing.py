"""Mandatory Langfuse export with server-side read-back receipts."""

import asyncio
import fcntl
import hashlib
import json
import os
import time

import httpx
from dotenv import dotenv_values
from experiments.open_models.tracking.run_identity_and_costs import identity
from langfuse import Langfuse


def bounded(value, artifact):
    raw = json.dumps(value, ensure_ascii=False, default=str)
    if len(raw.encode("utf-8")) <= 65536:
        return value
    return {
        "truncated_inline": True,
        "preview": raw[:16000],
        "sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "original_bytes": len(raw.encode()),
        "full_local_artifact": str(artifact),
    }


def evaluation_trace_name(result, run_id):
    """Choose the benchmark from metadata or the stable run identity."""
    benchmark = result.get("benchmark")
    if not benchmark:
        benchmark = (
            "PUMPKIN"
            if "-pumpkin-" in run_id
            else "TRAIL"
            if "-trail-" in run_id
            else "WW"
        )
    return f"autojudge-{benchmark.lower()}-evaluation"


class VerifiedTracing:
    def __init__(self):
        env = dotenv_values(
            os.getenv("WW_ENV_FILE", "/home/alina/Desktop/AutoJudge/.env")
        )
        self.host = (
            os.getenv("LANGFUSE_HOST") or env.get("LANGFUSE_HOST", "")
        ).rstrip("/")
        self.public = os.getenv("LANGFUSE_PUBLIC_KEY") or env.get(
            "LANGFUSE_PUBLIC_KEY"
        )
        self.secret = os.getenv("LANGFUSE_SECRET_KEY") or env.get(
            "LANGFUSE_SECRET_KEY"
        )
        if not all([self.host, self.public, self.secret]):
            raise RuntimeError("Langfuse credentials required")
        self.client = Langfuse(
            public_key=self.public,
            secret_key=self.secret,
            base_url=self.host,
            timeout=30,
        )
        r = httpx.get(
            self.host + "/api/public/projects",
            auth=(self.public, self.secret),
            timeout=30,
        )
        r.raise_for_status()
        self.project = r.json()["data"][0]

    async def publish(self, path, result, model, retrospective=True):
        path.mkdir(parents=True, exist_ok=True)
        with (path / "langfuse-export.lock").open("a") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.1)
            try:
                return await self._publish_locked(
                    path, result, model, retrospective
                )
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    async def _publish_locked(self, path, result, model, retrospective=True):
        receipt = path / "langfuse-receipt.json"
        fingerprint = hashlib.sha256(
            json.dumps(result, sort_keys=True).encode()
        ).hexdigest()
        run_id = identity(path.parent.parent)["run_id"]
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old.get("fingerprint") == fingerprint and old.get("verified"):
                if old.get("run_id") == run_id:
                    return old
                # Add a tag without re-exporting existing generations and
                # duplicating cost.
                self.client._create_trace_tags_via_ingestion(
                    trace_id=old["trace_id"], tags=["autojudge", run_id]
                )
                await asyncio.to_thread(self.client.flush)
                async with httpx.AsyncClient(
                    auth=(self.public, self.secret), timeout=30
                ) as c:
                    for _ in range(20):
                        response = await c.get(
                            self.host + "/api/public/traces/" + old["trace_id"]
                        )
                        if (
                            response.status_code == 200
                            and run_id in response.json().get("tags", [])
                        ):
                            old.update(
                                run_id=run_id,
                                tags=response.json()["tags"],
                                tags_verified_at=time.time(),
                            )
                            receipt.write_text(json.dumps(old, indent=2))
                            return old
                        await asyncio.sleep(2)
                raise RuntimeError(
                    "Langfuse tag read-back failed: " + old["trace_id"]
                )
        tid = hashlib.sha256(
            (str(path.resolve()) + fingerprint).encode()
        ).hexdigest()[:32]
        count = 0
        expected_tools = len(list((path / "retrieval").glob("*.json")))
        with self.client.start_as_current_observation(
            name=evaluation_trace_name(result, run_id),
            trace_context={"trace_id": tid},
            input={"artifact_path": str(path)},
            output=result,
            metadata={
                "retrospective_export": retrospective,
                "fingerprint": fingerprint,
                "model": model,
            },
        ):
            self.client.set_current_trace_io(
                input={"artifact_path": str(path)}, output=result
            )
            for file in sorted((path / "calls").glob("*.json")):
                try:
                    record = json.loads(file.read_text())
                except ValueError:
                    continue
                usage = record.get("response", {}).get("usage", {})
                kwargs = {
                    "input": bounded(record.get("request"), file),
                    "output": bounded(
                        record.get("response", record.get("error")), file
                    ),
                    "model": record.get("request", {}).get("model", model),
                    "model_parameters": {
                        "temperature": record.get("request", {}).get(
                            "temperature", 0
                        )
                    },
                    "metadata": {
                        "artifact": str(file),
                        "started": record.get("started"),
                        "seconds": record.get("seconds"),
                        "attempt": record.get("attempt"),
                        "error": record.get("error"),
                        "endpoint": record.get("endpoint"),
                        "usage_available": bool(usage),
                    },
                }
                if usage:
                    kwargs["usage_details"] = {
                        "input": usage.get("prompt_tokens", 0),
                        "output": usage.get("completion_tokens", 0),
                    }
                if usage.get("cost") is not None:
                    kwargs["cost_details"] = {"total": usage["cost"]}
                with self.client.start_as_current_observation(
                    name=record.get("stage", "request"),
                    as_type="generation",
                    **kwargs,
                ):
                    pass
                count += 1
            for file in sorted((path / "retrieval").glob("*.json")):
                data = json.loads(file.read_text())
                with self.client.start_as_current_observation(
                    name="get_content_tool",
                    as_type="tool",
                    input=data.get("arguments"),
                    output=bounded(data.get("result"), file),
                ):
                    pass
        self.client._create_trace_tags_via_ingestion(
            trace_id=tid, tags=["autojudge", run_id]
        )
        await asyncio.to_thread(self.client.flush)
        async with httpx.AsyncClient(
            auth=(self.public, self.secret), timeout=30
        ) as c:
            for attempt in range(20):
                r = await c.get(self.host + "/api/public/traces/" + tid)
                if r.status_code == 200:
                    data = r.json()
                    generations = [
                        x
                        for x in data.get("observations", [])
                        if x.get("type") == "GENERATION"
                    ]
                    if (
                        len(generations) >= count
                        and sum(
                            x.get("type") == "TOOL"
                            for x in data.get("observations", [])
                        )
                        >= expected_tools
                        and data.get("output") == result
                        and run_id in data.get("tags", [])
                    ):
                        obj = {
                            "run_id": run_id,
                            "tags": data.get("tags", []),
                            "verified": True,
                            "trace_id": tid,
                            "url": self.host
                            + "/project/"
                            + self.project["id"]
                            + "/traces/"
                            + tid,
                            "project_id": self.project["id"],
                            "project_name": self.project["name"],
                            "fingerprint": fingerprint,
                            "generations": len(generations),
                            "expected_generations": count,
                            "expected_tools": expected_tools,
                            "retrospective": retrospective,
                            "verified_at": time.time(),
                        }
                        receipt.write_text(json.dumps(obj, indent=2))
                        return obj
                await asyncio.sleep(2)
        raise RuntimeError("Langfuse read-back failed: " + tid)
