"""Algo-only 2+1 completion; retain separate Hand/Algo run provenance."""

import argparse
import asyncio
import json

from experiments.open_models.tracking.run_identity_and_costs import identity
from experiments.open_models.ww import deepseek_judge_count_sweep as series

TAG = "ww-deepseek-go-algo-summary-db-judges-2-20261208"
ROOT = (
    series.BASE
    / ("artifacts-" + TAG)
    / series.MODEL.replace("/", "__")
    / "judges-2"
)
RUN_ID = identity(ROOT)["run_id"]
HAND_TAG = "deepseek-go-hand-summary-db-20261207"
HAND_ROOT = (
    series.BASE
    / ("artifacts-" + HAND_TAG)
    / series.MODEL.replace("/", "__")
    / "judges-2"
)
HAND_RUN_ID = identity(HAND_ROOT)["run_id"]


ALGO_CONFIG = series.ExperimentConfig(series.BASE, TAG, 2, subsets=("algo",))
HAND_CONFIG = series.ExperimentConfig(
    series.BASE, HAND_TAG, 2, subsets=("hand",)
)


def tracker():
    d = series.tracker(2, config=ALGO_CONFIG)
    d.update(
        merge_target_hand_run_id=HAND_RUN_ID,
        merge_policy=(
            "Fill existing Hand 2+1 row after 126 "
            "valid Algo outputs; preserve Hand "
            "outputs and both real run IDs; sum "
            "split costs/tokens/HTTP, sum separate "
            "active wall durations, exclude calendar "
            "gap."
        ),
    )
    d["row"][18] += (
        " Algo-only: no Hand model calls. Merge target Hand run="
        + HAND_RUN_ID
        + "."
    )
    return d


def merged_tracker():
    d = tracker()
    if not d["complete"]:
        return None
    hand = series.stats(2, config=HAND_CONFIG)
    h = hand["counts"]["hand"]
    a = d["counts"]["algo"]
    if h["valid"] != 58 or h["verified"] != 58:
        raise RuntimeError("Hand source not fully verified")
    row = d["row"][:]
    row[0] = "Who&When Hand 58+Algo 126"
    row[2] = HAND_RUN_ID
    row[3] = "Hand 07.12; Algo 08.12.2026"
    row[11] = h["agent_correct"] / 58
    row[12] = h["step_correct"] / 58
    row[21] = h["joint_correct"] / 58
    row[15] = (h["api_equivalent_usd"] or 0) + (a["api_equivalent_usd"] or 0)
    row[16] = row[15] / 184
    row[17] = (
        hand["wall_seconds"]
        + series.stats(2, config=ALGO_CONFIG)["wall_seconds"]
    ) / 86400
    row[18] = (
        "Завершены два независимых split-прогона: "
        "Hand 58/58 LF 58, Algo 126/126 LF 126. Hand run="
        f"{HAND_RUN_ID}"
        "; Algo run="
        f"{RUN_ID}"
        ". Одинаковые DeepSeek/OpenCode Go, t0 "
        "reasoning enabled, frozen summary+DB, "
        "per-trace 2+1, max 1M. ww-agent-normalized-v1; "
        "step exact. Time=сумма активных wall "
        "периодов, без ночного промежутка; "
        "tokens/HTTP/cost=sum обоих split, summaries "
        "excluded. Missing cost calls="
        f"{h['missing_cost_calls'] + a['missing_cost_calls']}"
        ". Hand не пересчитывался. Primary tag "
        "belongs to Hand; Algo tag retained here and "
        "in split-source manifest."
    )
    row[19] = h["input_tokens"] + a["input_tokens"]
    row[20] = h["output_tokens"] + a["output_tokens"]
    row[23] = (h["http_seconds_sum"] + a["http_seconds_sum"]) / 86400
    for ci, stage in [(24, "pool"), (25, "judges"), (26, "aggregator")]:
        row[ci] = h["stage_cost_api_equivalent_usd"].get(stage, 0) + a[
            "stage_cost_api_equivalent_usd"
        ].get(stage, 0)
    row[28] = json.dumps(
        {
            "hand": h["stage_missing_cost_calls"],
            "algo": a["stage_missing_cost_calls"],
        }
    )
    return {
        **d,
        "row": row,
        "primary_run_id": HAND_RUN_ID,
        "split_sources": {
            "hand": {
                "run_id": HAND_RUN_ID,
                "root": str(HAND_ROOT.relative_to(series.BASE)),
                "tag": HAND_TAG,
                "planned": 58,
            },
            "algo": {
                "run_id": RUN_ID,
                "root": str(ROOT.relative_to(series.BASE)),
                "tag": TAG,
                "planned": 126,
            },
        },
        "split_cost_per_trace": {
            "hand": h["api_equivalent_usd"] / 58,
            "algo": a["api_equivalent_usd"] / 126,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["run", "status", "tracker", "merged"],
        default="run",
        nargs="?",
    )
    a = p.parse_args()
    if a.action == "run":
        asyncio.run(series.launch(2, config=ALGO_CONFIG))
    elif a.action == "status":
        print(json.dumps(series.stats(2, config=ALGO_CONFIG)))
    elif a.action == "merged":
        print(json.dumps(merged_tracker(), ensure_ascii=False))
    else:
        print(json.dumps(tracker(), ensure_ascii=False))
