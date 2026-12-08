"""Subscription usage estimates, separate from actual subscription payments."""

import collections
import json
import time

import httpx
from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.tracking.run_identity_and_costs import (
    read_registry,
)

BASE = EXPERIMENTS_DIR
registry = read_registry()
models = httpx.get("https://openrouter.ai/api/v1/models", timeout=40).json()[
    "data"
]
prices = {
    m["id"]: m["pricing"]
    for m in models
    if m["id"] in ["z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"]
}
out = []
for key, entry in registry.items():
    root = BASE / key
    if not root.exists():
        continue
    groups = collections.defaultdict(
        lambda: {
            "total": 0.0,
            "stages": collections.defaultdict(float),
            "calls": 0,
            "missing_usage": 0,
            "list_cost_calls": 0,
            "token_estimate_calls": 0,
        }
    )
    for p in root.glob("**/calls/*.json"):
        try:
            r = json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        endpoint = r.get("endpoint", "")
        if not any(x in endpoint for x in ["opencode.ai", "api.z.ai"]):
            continue
        stage = r.get("stage", "unknown")
        if stage.startswith("summary"):
            continue
        g = groups[p.parents[2].name]
        g["calls"] += 1
        u = r.get("response", {}).get("usage", {})
        listed = u.get("opencode", {}).get("list_cost")
        if listed is not None:
            v = listed
            g["list_cost_calls"] += 1
        elif u.get("prompt_tokens") is not None:
            api_model = r.get("request", {}).get("model")
            model = {
                "glm-5.3-flash": "z-ai/glm-5.3-flash",
                "deepseek-v4.1-flash": "deepseek/deepseek-v4.1-flash",
            }.get(api_model)
            if model is None:
                g["missing_usage"] += 1
                continue
            price = prices[model]
            cached = min(
                u.get("prompt_tokens_details", {}).get("cached_tokens", 0),
                u["prompt_tokens"],
            )
            v = (
                (u["prompt_tokens"] - cached) * float(price["prompt"])
                + cached
                * float(price.get("input_cache_read", price["prompt"]))
                + u.get("completion_tokens", 0) * float(price["completion"])
            )
            g["token_estimate_calls"] += 1
        else:
            g["missing_usage"] += 1
            continue
        group = (
            "judges"
            if stage.startswith("judge-") or stage.startswith("metric-")
            else stage
        )
        if group not in ["pool", "judges", "aggregator"]:
            group = "judges" if "authors" in key else "other"
        g["total"] += v
        g["stages"][group] += v
    if groups:
        out.append(
            {
                "run_id": entry["run_id"],
                "root": str(root),
                "splits": dict(groups),
            }
        )
report = {
    "checked_at": time.time(),
    "pricing_source": "https://openrouter.ai/api/v1/models",
    "pricing": prices,
    "method": (
        "OpenCode usage.opencode.list_cost when "
        "present; otherwise tokens incl "
        "reasoning × current public OpenRouter "
        "rate for exact model. Not actual "
        "subscription payment. Excludes "
        "summaries; retains retries with usage. "
        "Missing usage not zero."
    ),
    "runs": out,
}
(BASE / "subscription-cost-estimates.json").write_text(
    json.dumps(report, indent=2)
)
print(json.dumps(report))
