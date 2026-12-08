"""Read-only verified snapshots for current three runs; connector
handles Sheets.
"""

import collections
import hashlib
import json

from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.ww.scoring import field_matches

BASE = EXPERIMENTS_DIR
TAGS = [
    "deepseek-go-hand-summary-db-20261207",
    "authors-ww-qwen38-27b-raw-20261207",
    "authors-ww-qwen38-27b-summary-20261207",
]


def snapshot():
    out = []
    for tag in TAGS:
        status = json.loads((BASE / (tag + "-status.json")).read_text())
        root = BASE / ("artifacts-" + tag)
        rs = []
        receipts = []
        cost = collections.defaultdict(float)
        by_split = collections.defaultdict(float)
        tok = [0, 0]
        http = 0
        missing = 0
        for p in root.glob("**/result.json"):
            r = json.loads(p.read_text())
            rs.append(r)
            rp = p.parent / "langfuse-receipt.json"
            if rp.exists():
                info = json.loads(rp.read_text())
                receipts.append(
                    info.get("verified") is True
                    and info.get("run_id") == status["run_id"]
                    and info.get("fingerprint")
                    == hashlib.sha256(
                        json.dumps(r, sort_keys=True).encode()
                    ).hexdigest()
                )
        for p in root.glob("**/calls/*.json"):
            r = json.loads(p.read_text())
            u = r.get("response", {}).get("usage", {})
            stage = r.get("stage", "unknown")
            group = "judges" if stage.startswith("judge-") else stage
            if group.startswith("summary"):
                continue
            v = u.get("cost")
            missing += v is None
            cost[group] += v or 0
            by_split[p.parents[2].name] += v or 0
            tok[0] += u.get("prompt_tokens", 0)
            tok[1] += u.get("completion_tokens", 0)
            http += r.get("seconds", 0)
        planned = (
            {"hand": 58}
            if tag.startswith("deepseek")
            else {"hand": 58, "algo": 126}
        )
        groups = {}
        for sub, n in planned.items():
            good = [
                r for r in rs if r["subset"] == sub and r["status"] == "ok"
            ]
            groups[sub] = {
                "planned": n,
                "observed": sum(r["subset"] == sub for r in rs),
                "valid": len(good),
                **{
                    k: sum(
                        all(field_matches(r, x) for x in keys) for r in good
                    )
                    / n
                    for k, keys in [
                        ("agent", ["agent"]),
                        ("step", ["step"]),
                        ("joint", ["agent", "step"]),
                    ]
                },
            }
        ready = (
            len(rs) == sum(planned.values())
            and all(r["status"] == "ok" for r in rs)
            and len(receipts) == len(rs)
            and all(receipts)
        )
        out.append(
            {
                "tag": tag,
                "run_id": status["run_id"],
                "phase": status["phase"],
                "ready": ready,
                "groups": groups,
                "verified": sum(receipts),
                "cost": dict(cost),
                "split_cost": dict(by_split),
                "tokens": tok,
                "http_seconds": http,
                "wall_seconds": status["wall_seconds"],
                "missing_cost_calls": missing,
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(snapshot()))
