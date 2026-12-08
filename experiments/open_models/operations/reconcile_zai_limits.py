"""Classify confirmed native input-limit errors, verify tracing, never
call an LLM.
"""

import asyncio
import json
import re

from experiments.open_models.baselines import full_trace_comparison as f
from experiments.open_models.common.langfuse_tracing import VerifiedTracing
from experiments.open_models.pumpkin import full_trace_comparison as p


async def sweep(tracing):
    for kind in ["ww", "trail", "pumpkin"]:
        for method in ["authors", "autojudge"]:
            tag, root, rid = (
                p.setup(method) if kind == "pumpkin" else f.setup(kind, method)
            )
            for file in root.glob("**/result.json"):
                try:
                    r = json.loads(file.read_text())
                except (ValueError, OSError):
                    continue
                if r["status"] == "ok" or r.get("permanent_context_limit"):
                    continue
                rejected = []
                for c in (file.parent / "calls").glob("*.json"):
                    try:
                        d = json.loads(c.read_text())
                    except (ValueError, OSError):
                        continue
                    if (
                        d.get("endpoint", "").startswith("https://api.z.ai/")
                        and d.get("status") in [400, 413]
                        and re.search(
                            (
                                "prompt exceeds max "
                                "length|context.{0,30}(length|limit|window)|in"
                                "put size exceeds"
                            ),
                            json.dumps(d.get("response", {})),
                            re.I,
                        )
                    ):
                        rejected.append(c.name)
                if rejected:
                    r.update(
                        permanent_context_limit=True,
                        context_error_artifacts=rejected,
                        input_limit_note=(
                            "Confirmed native Z.ai input-limit "
                            "rejection; exact numeric limit unknown; "
                            "no truncation; denominator retained"
                        ),
                    )
                    f.engine.dump(file, r)
                    receipt = await tracing.publish(
                        file.parent, r, f.MODEL, retrospective=False
                    )
                    print(
                        tag,
                        file.parent.name,
                        "native limit classified; Langfuse verified",
                        receipt["verified"],
                        flush=True,
                    )


async def main():
    tracing = VerifiedTracing()
    while True:
        try:
            await sweep(tracing)
        except Exception as e:
            print(
                "reconciliation warning",
                type(e).__name__,
                str(e)[:200],
                flush=True,
            )
        status_file = f.BASE / "zai-monitor-status.json"
        if status_file.exists():
            try:
                jobs = json.loads(status_file.read_text())["jobs"]
                if jobs and all(
                    j["phase"]
                    in [
                        "complete",
                        "finished_with_context_limits",
                        "needs_inspection",
                        "pilot_failed",
                        "runtime_or_tracing_failure",
                    ]
                    for j in jobs
                ):
                    break
            except (ValueError, KeyError):
                pass
        await asyncio.sleep(30)


if __name__ == "__main__":
    asyncio.run(main())
