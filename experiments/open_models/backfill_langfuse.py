"Export existing artifacts honestly as retrospective traces, with read-back."

import asyncio
import json
from pathlib import Path

from tracing import VerifiedTracing

BASE = Path(__file__).resolve().parent


async def main():
    t = VerifiedTracing()
    verified = 0
    failed = []
    paths = sorted(BASE.glob("artifacts*/**/result.json"))
    for p in paths:
        try:
            data = json.loads(p.read_text())
            model = p.parents[3].name.replace("__", "/", 1)
            await t.publish(p.parent, data, model, retrospective=True)
            verified += 1
            print("verified", verified, str(p), flush=True)
        except Exception as e:
            failed.append({"path": str(p), "error": str(e)})
            print("export failure", str(p), type(e).__name__, flush=True)
        (BASE / "langfuse-backfill-status.json").write_text(
            json.dumps(
                {
                    "verified": verified,
                    "total": len(paths),
                    "failed": failed,
                    "phase": "running",
                },
                indent=2,
            )
        )
    (BASE / "langfuse-backfill-status.json").write_text(
        json.dumps(
            {
                "verified": verified,
                "total": len(paths),
                "failed": failed,
                "phase": "complete",
            },
            indent=2,
        )
    )


asyncio.run(main())
