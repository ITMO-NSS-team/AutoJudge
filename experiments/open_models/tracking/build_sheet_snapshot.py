"Read small run/tag receipts plus current ablation rows for connector sync."

import json

from experiments.open_models.tracking.run_identity_and_costs import (
    BASE,
    CONFIG,
    identity,
)
from experiments.open_models.tracking.ww_judge_count_results import (
    HEADERS,
    snapshot,
)

out = {
    "headers": HEADERS,
    "runs": [snapshot(n) for n in [3, 4, 5]],
    "tags": [],
}
for a, m, n in CONFIG:
    root = BASE / a / m / f"judges-{n}"
    rid = identity(root)["run_id"]
    total = verified = 0
    for p in root.glob("**/langfuse-receipt.json"):
        r = json.loads(p.read_text())
        total += 1
        t = p.parent / "icde-tags-receipt.json"
        if t.exists():
            d = json.loads(t.read_text())
            verified += (
                d.get("verified") is True
                and d.get("run_id") == rid
                and d.get("trace_id") == r.get("trace_id")
            )
    out["tags"].append({"run_id": rid, "total": total, "verified": verified})
print(json.dumps(out, ensure_ascii=False))
