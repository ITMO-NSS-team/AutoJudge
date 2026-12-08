"""Stable AutoJudge run identities and retained stage accounting; no Sheet
credentials.
"""

import collections
import datetime
import fcntl
import json
import uuid
from pathlib import Path

from experiments.open_models.common.paths import EXPERIMENTS_DIR

BASE = EXPERIMENTS_DIR
REGISTRY = BASE / "run-registry.json"
CONFIG = [
    ("artifacts", "deepseek__deepseek-v4.1-flash", 2),
    ("artifacts-no-reasoning", "deepseek__deepseek-v4.1-flash", 2),
    ("artifacts", "qwen__qwen3.8-27b", 2),
    ("artifacts-gptoss-low", "openai__gpt-oss-120b", 2),
    ("artifacts-glm53-flash-low", "z-ai__glm-5.3-flash", 2),
    ("artifacts-glm54-low", "z-ai__glm-5.4", 2),
    ("artifacts", "z-ai__glm-5.3", 2),
    ("artifacts-qwen36-fast", "qwen__qwen3.6-35b-a3b", 2),
    *[("artifacts", "deepseek__deepseek-v4.1-flash", n) for n in [3, 4, 5]],
    (
        "artifacts-deepseek-go-latency-20261204",
        "deepseek__deepseek-v4.1-flash",
        2,
    ),
    *[
        (f"artifacts-glm53-flash-low-judges-{n}", "z-ai__glm-5.3-flash", n)
        for n in [3, 4, 5]
    ],
]
HEADERS = [
    "Pool cost $ (recorded)",
    "Judges cost $ (recorded)",
    "Aggregator cost $ (recorded)",
    "Shared summary cost $ (once)",
    "Cost accounting coverage",
]


def read_registry():
    """Read current or historical metadata without changing run identities."""
    path = REGISTRY
    if not path.exists():
        candidates = sorted(BASE.glob("*-run-registry.json"))
        if len(candidates) > 1:
            raise RuntimeError("Multiple historical run registries found")
        if candidates:
            path = candidates[0]
    return json.loads(path.read_text()) if path.exists() else {}


def identity(root):
    key = str(Path(root).resolve().relative_to(BASE))
    with (BASE / "run-registry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d = read_registry()
        if key not in d:
            short = (
                key.replace("artifacts-", "")
                .replace("artifacts/", "")
                .replace("/", "-")
                .replace("__", "-")
            )
            context = (
                "pumpkin"
                if "pumpkin" in key
                else "trail"
                if "trail" in key
                else "ww"
            )
            d[key] = {
                "run_id": (
                    f"autojudge-{context}-{short}-{uuid.uuid4().hex[:8]}"
                ),
                "assigned_at": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(),
                "root": key,
            }
            REGISTRY.write_text(json.dumps(d, indent=2))
        if not REGISTRY.exists():
            REGISTRY.write_text(json.dumps(d, indent=2))
        return d[key]


def breakdown(root):
    root = Path(root)
    st = collections.defaultdict(
        lambda: {"calls": 0, "missing_cost": 0, "recorded_usd": 0.0}
    )
    summary_sources = set()
    traces = set()

    def add(p, stage_override=None):
        try:
            r = json.loads(p.read_text())
        except (ValueError, OSError):
            return
        s = stage_override or r.get("stage", "unknown")
        u = r.get("response", {}).get("usage", {})
        v = st[s]
        subscription = any(
            x in r.get("endpoint", "") for x in ["opencode.ai", "api.z.ai"]
        )
        amount = None if subscription else u.get("cost")
        v["calls"] += 1
        v["missing_cost"] += amount is None
        v["recorded_usd"] += amount or 0

    for p in root.glob("**/calls/*.json"):
        add(p)
    for sub in ["hand", "algo"]:
        for p in (root / sub).glob("*/result.json"):
            meta = BASE / "summaries" / sub / (p.parent.name + ".meta.json")
            if meta.exists():
                m = json.loads(meta.read_text())
                summary_sources.add(m["source_calls"])
                traces.add((sub, p.parent.name))
    for folder in summary_sources:
        for p in Path(folder).glob("*.json"):
            try:
                r = json.loads(p.read_text())
            except (ValueError, OSError):
                continue
            if r.get("stage", "").startswith("summary"):
                add(p, "shared_summary")
    groups = {
        g: {"calls": 0, "missing_cost": 0, "recorded_usd": 0.0}
        for g in ["pool", "judges", "aggregator", "shared_summary", "other"]
    }
    for stage, v in st.items():
        g = (
            "judges"
            if stage.startswith("judge-")
            else stage
            if stage in ["pool", "aggregator", "shared_summary"]
            else "own_summary"
            if stage.startswith("summary")
            else "other"
        )
        if g == "own_summary":
            continue
        for k, x in v.items():
            groups[g][k] += x
    vals = [
        (
            groups[g]["recorded_usd"]
            if groups[g]["missing_cost"] < groups[g]["calls"]
            else "Неизвестно"
        )
        if groups[g]["calls"]
        else "TBD"
        for g in ["pool", "judges", "aggregator", "shared_summary"]
    ]
    note = "; ".join(
        f"{g}: missing cost {v['missing_cost']}/{v['calls']}"
        for g, v in groups.items()
        if v["calls"]
    ) + (
        "; shared summary covers "
        f"{len(traces)}"
        " traces, reused input preparation, not "
        "charged again"
    )
    if groups["other"]["calls"]:
        note += "; other evaluation USD=" + str(
            groups["other"]["recorded_usd"]
        )
    return {"stages": dict(st), "groups": groups, "values": vals + [note]}


def snapshot():
    return [
        {
            "suggested_tab": ("Тестовые и неполные" if 8 <= i <= 11 else "WW"),
            "source": str(BASE / a / m / f"judges-{n}"),
            **identity(BASE / a / m / f"judges-{n}"),
            **breakdown(BASE / a / m / f"judges-{n}"),
        }
        for i, (a, m, n) in enumerate(CONFIG)
    ]


if __name__ == "__main__":
    out = {"headers": HEADERS, "runs": snapshot()}
    (BASE / "stage-cost-breakdown.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))
