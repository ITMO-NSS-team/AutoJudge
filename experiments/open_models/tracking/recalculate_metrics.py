"""Read-only full Sheet audit. No LLM calls and no changes to original
predictions.
"""

import collections
import hashlib
import json
import time
from pathlib import Path

import httpx
import pandas as pd
from experiments.open_models.common.paths import EXPERIMENTS_DIR
from experiments.open_models.tracking.run_identity_and_costs import (
    read_registry,
)
from experiments.open_models.ww.scoring import SCORING_VERSION, agent_matches

BASE = EXPERIMENTS_DIR


def ww_metrics(root, selected):
    groups = {}
    changes = []
    for sub, n in selected.items():
        data = pd.read_parquet(
            BASE
            / "data"
            / (
                "Hand-Crafted.parquet"
                if sub == "hand"
                else "Algorithm-Generated.parquet"
            )
        )
        source = {str(r.question_ID): r for _, r in data.iterrows()}
        strict = collections.Counter()
        norm = collections.Counter()
        valid = observed = verified = 0
        for p in (root / sub).glob("*/result.json"):
            r = json.loads(p.read_text())
            observed += 1
            row = source[p.parent.name]
            assert r["reference"] == {
                "agent": str(row.mistake_agent),
                "step": int(row.mistake_step) + 1,
            }, p
            receipt = p.parent / "langfuse-receipt.json"
            if receipt.exists():
                d = json.loads(receipt.read_text())
                verified += (
                    d.get("verified") is True
                    and d.get("fingerprint")
                    == hashlib.sha256(
                        json.dumps(r, sort_keys=True).encode()
                    ).hexdigest()
                )
            if r["status"] != "ok":
                continue
            valid += 1
            a = r["prediction"]["agent"]
            ref = r["reference"]["agent"]
            step = r["prediction"]["step"] == r["reference"]["step"]
            exact = a == ref
            canonical = agent_matches(a, ref)
            strict.update(
                agent=int(exact), step=int(step), joint=int(exact and step)
            )
            norm.update(
                agent=int(canonical),
                step=int(step),
                joint=int(canonical and step),
            )
            if canonical != exact:
                changes.append(
                    {
                        "subset": sub,
                        "trace_id": p.parent.name,
                        "prediction": a,
                        "reference": ref,
                        "step_correct": step,
                    }
                )
        groups[sub] = {
            "planned": n,
            "observed": observed,
            "valid": valid,
            "verified": verified,
            "strict_counts": dict(strict),
            "normalized_counts": dict(norm),
            "strict": {k: strict[k] / n for k in ["agent", "step", "joint"]},
            "normalized": {k: norm[k] / n for k in ["agent", "step", "joint"]},
        }
    return groups, changes


def call_accounting(root, pricing):
    groups = collections.defaultdict(
        lambda: {
            "cost": 0.0,
            "calls": 0,
            "missing_usage": 0,
            "missing_cost": 0,
            "estimated_calls": 0,
            "stages": collections.defaultdict(float),
            "input": 0,
            "output": 0,
            "http_seconds": 0.0,
            "starts": [],
            "ends": [],
        }
    )
    for p in root.glob("**/calls/*.json"):
        r = json.loads(p.read_text())
        stage = r.get("stage", "unknown")
        if stage.startswith("summary"):
            continue
        g = groups[p.parents[2].name]
        g["calls"] += 1
        u = r.get("response", {}).get("usage", {})
        g["input"] += u.get("prompt_tokens", 0)
        g["output"] += u.get("completion_tokens", 0)
        g["http_seconds"] += r.get("seconds", 0)
        if r.get("started") is not None:
            g["starts"].append(r["started"])
            g["ends"].append(r["started"] + r.get("seconds", 0))
        if not u:
            g["missing_usage"] += 1
        subscription = any(
            x in r.get("endpoint", "") for x in ["opencode.ai", "api.z.ai"]
        )
        cost = u.get("cost")
        if subscription:
            cost = u.get("opencode", {}).get("list_cost")
            if cost is not None:
                g["estimated_calls"] += 1
            elif u.get("prompt_tokens") is not None:
                model = r.get("request", {}).get("model", "")
                model = (
                    "z-ai/" + model
                    if model.startswith("glm-")
                    else "deepseek/" + model
                    if model.startswith("deepseek-")
                    else model
                )
                price = pricing.get(model)
                if price:
                    cached = min(
                        u.get("prompt_tokens_details", {}).get(
                            "cached_tokens", 0
                        ),
                        u["prompt_tokens"],
                    )
                    cost = (
                        (u["prompt_tokens"] - cached) * float(price["prompt"])
                        + cached
                        * float(price.get("input_cache_read", price["prompt"]))
                        + u.get("completion_tokens", 0)
                        * float(price["completion"])
                    )
                    g["estimated_calls"] += 1
        if cost is None:
            g["missing_cost"] += 1
            continue
        stage = "judges" if stage.startswith(("judge-", "metric-")) else stage
        if stage not in ["pool", "judges", "aggregator"]:
            stage = "judges" if "authors" in str(root) else "other"
        g["cost"] += cost
        g["stages"][stage] += cost
    return dict(groups)


def trail_metrics(root, subset):
    from experiments.open_models.tracking import trail_results as tt

    ys = []
    ps = []
    loc = joint = valid = observed = 0
    pairs = []
    conf = next(x for x in tt.GROUPS if x[0] == subset)
    ann = conf[3]
    total = conf[4]
    for c in json.loads((tt.PREP / "audit.json").read_text()):
        if c["subset"] != subset:
            continue
        p = root / subset / c["trace_id"] / "result.json"
        if not p.exists():
            continue
        text = (tt.SOURCE / ann / (c["trace_id"] + ".json")).read_text()
        try:
            gt = json.loads(text)
        except ValueError:
            gt = json.loads(__import__("re").sub(r",(\s*[\]}])", r"\1", text))
        r = json.loads(p.read_text())
        observed += 1
        pred = (
            r.get("prediction", {})
            if r["status"] == "ok"
            else {"errors": [], "scores": []}
        )
        m = tt.ns["calculate_metrics"](gt, pred, tt.CATS)
        ys.append(m["y_true"])
        ps.append(m["y_pred"])
        if r["status"] == "ok":
            valid += 1
            loc += m["location_accuracy"]
            joint += m["joint_accuracy"]
            a = m["gt_scores"].get("overall")
            b = m["gen_scores"].get("overall")
            if a is not None and b is not None:
                pairs.append((a, b))
    f1 = "Нет результатов"
    rho = "Недостаточно данных"
    if ys:
        np = tt.np
        y = np.vstack(ys)
        p = np.vstack(ps)
        support = y.sum(0)
        tp = ((y == 1) & (p == 1)).sum(0)
        fp = ((y == 0) & (p == 1)).sum(0)
        fn = ((y == 1) & (p == 0)).sum(0)
        den = 2 * tp + fp + fn
        per = np.divide(
            2 * tp, den, out=np.zeros(len(tt.CATS)), where=den != 0
        )
        f1 = (
            float((per * support).sum() / support.sum())
            if support.sum()
            else 0
        )
    if len(pairs) > 1:
        a, b = tt.np.array(pairs).T
        rho = (
            float(tt.np.corrcoef(a, b)[0, 1])
            if a.std() > 0 and b.std() > 0
            else "Undefined (constant scores)"
        )
    return {
        "metrics": {
            "Category weighted F1": f1,
            "Location Accuracy": loc / total,
            "Joint Accuracy": joint / total,
            "Pearson overall": rho,
        },
        "planned": total,
        "valid": valid,
        "observed": observed,
        "note": (
            "TRAIL upstream scorer unchanged; "
            "category F1 over observed results, "
            "location/joint fixed planned "
            "denominator, failed outputs empty; "
            "Pearson valid score pairs only."
        ),
    }


def pumpkin_metrics(root, subset):
    from experiments.open_models.pumpkin import full_trace_comparison as pc

    labels = {
        c["trace_id"]: c["reference"]
        for c in pc.cases()
        if c["subset"] == subset
    }
    n = len(labels)
    tp = tn = fp = fn = valid = observed = correct = 0
    for p in (root / subset).glob("*/result.json"):
        r = json.loads(p.read_text())
        y = labels[p.parent.name]
        observed += 1
        if r["status"] == "ok":
            valid += 1
            pred = int(r["prediction"]["score"] == "ideal")
            correct += pred == y
        else:
            pred = 1 - y
        if y and pred:
            tp += 1
        elif y:
            fn += 1
        elif pred:
            fp += 1
        else:
            tn += 1
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
    f0 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0
    pos = sum(labels.values())
    neg = n - pos
    metrics = (
        dict(
            zip(
                [
                    "Accuracy",
                    "F1 (pass)",
                    "F1 (fail)",
                    "Macro F1",
                    "Balanced Accuracy",
                ],
                [
                    correct / n,
                    f1,
                    f0,
                    (f1 + f0) / 2,
                    ((tp / pos if pos else 0) + (tn / neg if neg else 0)) / 2,
                ],
            )
        )
        if observed
        else {}
    )
    return {
        "metrics": metrics,
        "planned": n,
        "valid": valid,
        "observed": observed,
        "note": (
            "Pumpkin binary scorer unchanged; "
            "invalid outputs wrong; "
            "accuracy/balanced accuracy planned "
            "denominators, F1 over observed "
            "confusions; incomplete rows stay "
            "partial."
        ),
    }


def shared_summary_cost(root, subsets, cache):
    sources = set()
    for subset in subsets:
        for p in (root / subset).glob("*/result.json"):
            meta = BASE / "summaries" / subset / (p.parent.name + ".meta.json")
            if meta.exists():
                source = json.loads(meta.read_text()).get("source_calls")
                if source:
                    sources.add(source)
    cost = missing = calls = 0
    for source in sources:
        if source not in cache:
            amount = unknown = count = 0
            for p in Path(source).glob("*.json"):
                r = json.loads(p.read_text())
                if not r.get("stage", "").startswith("summary"):
                    continue
                count += 1
                v = r.get("response", {}).get("usage", {}).get("cost")
                unknown += v is None
                amount += v or 0
            cache[source] = (amount, unknown, count)
        amount, unknown, count = cache[source]
        cost += amount
        missing += unknown
        calls += count
    return {
        "cost": cost,
        "calls": calls,
        "missing_cost": missing,
        "used": True,
        "distinct_sources": len(sources),
        "note": (
            "Recorded preparation once, not recharged on "
            "reuse; excluded from evaluation total."
        ),
    }


def main():
    manifest = json.loads(
        (BASE / "recalculation-sheet-manifest.json").read_text()
    )
    registry = read_registry()
    roots = {v["run_id"]: BASE / k for k, v in registry.items()}
    prices = {
        m["id"]: m["pricing"]
        for m in httpx.get(
            "https://openrouter.ai/api/v1/models", timeout=40
        ).json()["data"]
    }
    accounting = {}
    summary_cache = {}
    out = []
    sources_path = BASE / "ww-split-sources.json"
    split_manifest = (
        json.loads(sources_path.read_text()) if sources_path.exists() else {}
    )
    for entry in manifest:
        rid = entry["values"][2]
        root = roots[rid]
        ww = "датасет" in entry["headers"]
        kind = (
            "ww"
            if ww
            else "trail"
            if entry["values"][0].startswith("TRAIL")
            else "pumpkin"
        )
        if root not in accounting:
            accounting[root] = call_accounting(root, prices)
        account = accounting[root]
        split_sources = (
            split_manifest.get(rid, {}).get("split_sources", {})
            if split_manifest.get(rid, {}).get("active")
            else {}
        )
        if split_sources:
            account = {}
            for sub, source in split_sources.items():
                source_root = BASE / source["root"]
                if source_root not in accounting:
                    accounting[source_root] = call_accounting(
                        source_root, prices
                    )
                account[sub] = accounting[source_root][sub]
        if ww:
            label = entry["values"][0]
            if "technical pilot" in label:
                selected = {
                    s: len(list((root / s).glob("*/result.json")))
                    for s in ["hand", "algo"]
                }
            elif "timing sample" in label:
                selected = {"hand": 5, "algo": 5}
            elif "hand-summary-db" in rid:
                selected = {"hand": 58}
            else:
                selected = {"hand": 58, "algo": 126}
            if split_sources:
                groups = {}
                changes = []
                for sub, source in split_sources.items():
                    sg, sc = ww_metrics(
                        BASE / source["root"], {sub: source["planned"]}
                    )
                    groups.update(sg)
                    changes.extend(sc)
            else:
                groups, changes = ww_metrics(root, selected)
            metrics = {}
            split = None
        else:
            split = entry["values"][0].split()[-1]
            calculated = (
                trail_metrics(root, split)
                if kind == "trail"
                else pumpkin_metrics(root, split)
            )
            metrics = calculated["metrics"]
            groups = {
                split: {
                    k: calculated[k] for k in ["planned", "valid", "observed"]
                }
            }
            changes = []
        aggs = [account[s] for s in groups if s in account]
        shared = account.get("_shared") if "reused" in rid else None
        if shared:
            aggs.append(shared)
        starts = [x for g in aggs for x in g["starts"]]
        ends = [x for g in aggs for x in g["ends"]]
        totals = {
            k: sum(g[k] for g in aggs)
            for k in [
                "cost",
                "calls",
                "missing_usage",
                "missing_cost",
                "estimated_calls",
                "input",
                "output",
                "http_seconds",
            ]
        }
        totals["stages"] = {
            k: sum(g["stages"].get(k, 0) for g in aggs)
            for k in ["pool", "judges", "aggregator", "other"]
        }
        totals["wall_seconds"] = max(ends) - min(starts) if starts else None
        if (
            ww and ("hand-summary-db" in rid or "qwen38-27b-" in rid)
        ) or "reused" in rid:
            tag = root.parents[1].name.removeprefix("artifacts-")
            status = BASE / (tag + "-status.json")
            if status.exists():
                totals["wall_seconds"] = json.loads(status.read_text()).get(
                    "wall_seconds", totals["wall_seconds"]
                )
        if split_sources:
            totals["wall_seconds"] = sum(
                json.loads(
                    (BASE / (source["tag"] + "-status.json")).read_text()
                )["wall_seconds"]
                for source in split_sources.values()
            )
        subset_cost = {
            s: (
                account[s]["cost"]
                + (shared["cost"] if shared and len(groups) == 1 else 0)
            )
            / g["planned"]
            if s in account
            else None
            for s, g in groups.items()
        }
        out.append(
            {
                **entry,
                "kind": kind,
                "root": str(root),
                "split_sources": split_sources,
                "groups": groups,
                "changed_matches": changes,
                "metrics": metrics,
                "accounting": totals,
                "split_cost_per_trace": subset_cost,
                "shared_summary": shared_summary_cost(
                    root, groups, summary_cache
                )
                if ww and "full" not in entry["values"][5].lower()
                else {"cost": 0, "calls": 0, "missing_cost": 0, "used": False},
            }
        )
        print(kind, entry["tab"], entry["row"], len(changes), flush=True)
    report = {
        "scoring_version": SCORING_VERSION,
        "created": time.time(),
        "pricing_source": "https://openrouter.ai/api/v1/models",
        "price_checked_at": time.time(),
        "prices_used": {
            m: p
            for m, p in prices.items()
            if m
            in {Path(r["root"]).parent.name.replace("__", "/") for r in out}
        },
        "rows": out,
    }
    (BASE / "sheet-metrics-recalculation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    print("DONE", len(out), flush=True)


if __name__ == "__main__":
    main()
