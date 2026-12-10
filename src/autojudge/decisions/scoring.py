"""Benchmark-neutral scoring of typed Decision answers against ReferenceCase labels."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .contracts import EvaluationCase, EvaluationSpec, MetricSpec, ReferenceCase, TargetSpec
from .schema_adapter import candidates_for


def _target_for(spec: EvaluationSpec, target_id: str) -> TargetSpec:
    return next(target for target in spec.targets if target.id == target_id)


def _reference_value(reference: ReferenceCase, metric: MetricSpec) -> Any:
    if metric.label not in reference.labels:
        raise ValueError(
            f"Reference {reference.case_id!r} has no label {metric.label!r} "
            f"for metric {metric.id!r}"
        )
    return reference.labels[metric.label]


def _finite_number(value: Any, *, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{description} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{description} must be a finite number")
    return number


def _hashable_set(value: Any, *, description: str) -> set[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{description} must be a JSON array")
    result = set(value)
    if len(result) != len(value):
        raise ValueError(f"{description} must not contain duplicates")
    return result


def _binary_reference(value: Any, metric: MetricSpec, reference: ReferenceCase) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        return value == metric.positive_id
    if value is None:
        return metric.positive_id == "none"
    raise ValueError(
        f"Reference {reference.case_id!r} label {metric.label!r} "
        "must be bool, 0/1, option ID, or null"
    )


def validate_reference(spec: EvaluationSpec, reference: ReferenceCase) -> None:
    """Validate gold labels before inference."""
    for metric in spec.metrics:
        value = _reference_value(reference, metric)
        target = _target_for(spec, metric.target)
        if metric.kind in {"binary_f1", "binary_precision"}:
            if value is None and not target.allow_none:
                raise ValueError(
                    f"Reference {reference.case_id!r} label {metric.label!r} "
                    "uses null but target forbids none"
                )
            _binary_reference(value, metric, reference)
        elif metric.kind == "set_f1" or (metric.kind == "exact" and target.cardinality == "many"):
            _hashable_set(value, description=f"{reference.case_id}.{metric.label}")
        elif metric.kind == "mae":
            _finite_number(value, description=f"{reference.case_id}.{metric.label}")


def _project(
    answer: Any, metric: MetricSpec, target: TargetSpec, case: EvaluationCase
) -> tuple[bool, Any, str | None]:
    if not isinstance(answer, Mapping):
        return False, None, "missing target answer"
    status = answer.get("status")
    if status == "none":
        if not target.allow_none:
            return False, None, "target forbids none"
        return True, [] if target.cardinality == "many" else None, None
    if status != "ok":
        return False, None, str(answer.get("error") or status or "target failed")
    selected = answer.get("selected")
    if not isinstance(selected, list) or not selected:
        return False, None, "no candidates selected"

    by_id = {cand.id: cand for cand in candidates_for(case, target)}
    projected = []
    for item in selected:
        cand_id = item.get("id") if isinstance(item, Mapping) else None
        cand = by_id.get(cand_id) if isinstance(cand_id, str) else None
        if cand is None:
            return False, None, f"unknown candidate id {cand_id!r}"
        projected.append(getattr(cand, metric.projection))

    if target.cardinality == "many":
        return True, projected, None
    if len(projected) != 1:
        return False, None, "expected single candidate"
    return True, projected[0], None


def score_case_answers(
    answers: Mapping[str, Any],
    case: EvaluationCase,
    spec: EvaluationSpec,
    reference: ReferenceCase,
) -> dict[str, dict[str, Any]]:
    """Score one case's target_answers against a held-out ReferenceCase."""
    validate_reference(spec, reference)
    scores: dict[str, dict[str, Any]] = {}
    for metric in spec.metrics:
        target = _target_for(spec, metric.target)
        truth = _reference_value(reference, metric)
        valid, prediction, failure_reason = _project(
            answers.get(metric.target), metric, target, case
        )

        if metric.kind == "exact":
            if not valid:
                value = 0.0
            elif target.cardinality == "many":
                value = float(set(prediction) == set(truth))
            else:
                value = float(prediction == truth)
            scores[metric.id] = {
                "kind": metric.kind,
                "valid": valid,
                "prediction": prediction,
                "truth": truth,
                "value": value,
                "error": failure_reason,
            }
        elif metric.kind in {"binary_f1", "binary_precision"}:
            truth_pos = _binary_reference(truth, metric, reference)
            pred_pos = (prediction == metric.positive_id) if valid else None
            acc = float(pred_pos is not None and pred_pos == truth_pos)
            scores[metric.id] = {
                "kind": metric.kind,
                "valid": valid,
                "prediction": prediction,
                "prediction_positive": pred_pos,
                "truth": truth,
                "truth_positive": truth_pos,
                "value": acc,
                "error": failure_reason,
            }
        elif metric.kind == "set_f1":
            truth_set = set(truth)
            pred_set = set(prediction) if valid else set()
            overlap = len(pred_set & truth_set)
            denom = len(pred_set) + len(truth_set)
            f1 = 2 * overlap / denom if denom else float(valid)
            scores[metric.id] = {
                "kind": metric.kind,
                "valid": valid,
                "prediction": sorted(pred_set),
                "truth": sorted(truth_set),
                "overlap": overlap,
                "predicted_count": len(pred_set),
                "reference_count": len(truth_set),
                "value": f1,
                "error": failure_reason,
            }
        elif metric.kind == "mae":
            truth_num = _finite_number(truth, description=f"{reference.case_id}.{metric.label}")
            if valid:
                pred_num = _finite_number(prediction, description=f"prediction.{metric.id}")
                err_val = abs(pred_num - truth_num)
            else:
                pred_num = None
                assert metric.failure_penalty is not None
                err_val = float(metric.failure_penalty)
            scores[metric.id] = {
                "kind": metric.kind,
                "valid": valid,
                "prediction": pred_num,
                "truth": truth_num,
                "value": err_val,
                "error": failure_reason,
            }
    return scores


def aggregate_metric_scores(
    case_scores: Sequence[Mapping[str, Mapping[str, Any]]], spec: EvaluationSpec
) -> dict[str, dict[str, Any]]:
    """Aggregate per-case metric outputs into corpus-level summary metrics."""
    summary: dict[str, dict[str, Any]] = {}
    for metric in spec.metrics:
        entries = [row[metric.id] for row in case_scores]
        mean_val = sum(e["value"] for e in entries) / len(entries) if entries else 0.0
        invalid = sum(not e["valid"] for e in entries)
        item: dict[str, Any] = {"kind": metric.kind, "value": mean_val, "invalid": invalid}
        if metric.kind in {"binary_f1", "binary_precision"}:
            tp = fp = fn = tn = 0
            for e in entries:
                t = bool(e["truth_positive"])
                p = e["prediction_positive"]
                if p is None:
                    fn += int(t)
                    fp += int(not t)
                elif p and t:
                    tp += 1
                elif p and not t:
                    fp += 1
                elif not p and t:
                    fn += 1
                else:
                    tn += 1
            if metric.kind == "binary_f1":
                denom = 2 * tp + fp + fn
                item["value"] = (2 * tp / denom) if denom else 0.0
            else:
                denom = tp + fp
                item["value"] = (tp / denom) if denom else 0.0
            item.update({"accuracy": mean_val, "tp": tp, "fp": fp, "fn": fn, "tn": tn})
        elif metric.kind == "set_f1":
            overlap = sum(e["overlap"] for e in entries)
            pred_cnt = sum(e["predicted_count"] for e in entries)
            ref_cnt = sum(e["reference_count"] for e in entries)
            denom = pred_cnt + ref_cnt
            item["micro_f1"] = (2 * overlap / denom) if denom else float(invalid == 0)
        summary[metric.id] = item
    return summary
