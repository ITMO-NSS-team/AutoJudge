"""Retroactively tag retained traces and follow live runners without
restarting calls.
"""

import asyncio
import datetime
import json
import time
import uuid

import httpx
from experiments.open_models.common.langfuse_tracing import VerifiedTracing
from experiments.open_models.tracking.run_identity_and_costs import (
    BASE,
    CONFIG,
    identity,
)


async def main():
    v = VerifiedTracing()
    sem = asyncio.Semaphore(8)
    async with httpx.AsyncClient(
        base_url=v.host, auth=(v.public, v.secret), timeout=45
    ) as c:

        async def update(p, run_id):
            async with sem:
                rec = json.loads(p.read_text())
                out = p.parent / "run-tags-receipt.json"
                if out.exists():
                    old = json.loads(out.read_text())
                    if (
                        old.get("trace_id") == rec["trace_id"]
                        and old.get("run_id") == run_id
                        and old.get("verified")
                    ):
                        return True
                tid = rec["trace_id"]
                try:
                    r = await c.get("/api/public/traces/" + tid)
                    r.raise_for_status()
                    tags = set(r.json().get("tags", [])) | {
                        "autojudge",
                        run_id,
                    }
                    r = await c.post(
                        "/api/public/ingestion",
                        json={
                            "batch": [
                                {
                                    "id": str(uuid.uuid4()),
                                    "type": "trace-create",
                                    "timestamp": datetime.datetime.now(
                                        datetime.timezone.utc
                                    ).isoformat(),
                                    "body": {"id": tid, "tags": sorted(tags)},
                                }
                            ]
                        },
                    )
                    r.raise_for_status()
                    if r.json().get("errors"):
                        raise RuntimeError("ingestion errors")
                    for _ in range(10):
                        await asyncio.sleep(1)
                        r = await c.get("/api/public/traces/" + tid)
                        r.raise_for_status()
                        d = r.json()
                        if run_id in d.get("tags", []):
                            out.write_text(
                                json.dumps(
                                    {
                                        "verified": True,
                                        "trace_id": tid,
                                        "run_id": run_id,
                                        "tags": d["tags"],
                                        "project_name": v.project["name"],
                                        "retrospectively_tagged": True,
                                        "verified_at": time.time(),
                                    },
                                    indent=2,
                                )
                            )
                            return True
                    return False
                except Exception as e:
                    print(type(e).__name__, tid, flush=True)
                    return False

        for sweep in range(720):
            stats = []
            for a, m, n in list(reversed(CONFIG)):
                root = BASE / a / m / f"judges-{n}"
                rid = identity(root)["run_id"]
                paths = list(root.glob("**/langfuse-receipt.json"))
                ok = await asyncio.gather(*(update(p, rid) for p in paths))
                stats.append(
                    {
                        "root": str(root),
                        "run_id": rid,
                        "verified": sum(ok),
                        "receipts": len(paths),
                        "project_name": v.project["name"],
                    }
                )
            (BASE / "run-tag-sync-status.json").write_text(
                json.dumps({"time": time.time(), "runs": stats}, indent=2)
            )
            print(
                "sweep",
                sweep,
                [(r["verified"], r["receipts"]) for r in stats],
                flush=True,
            )
            await asyncio.sleep(30)


if __name__ == "__main__":
    asyncio.run(main())
