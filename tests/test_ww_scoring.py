import pytest

from experiments.open_models.ww import scoring as m


@pytest.mark.parametrize(
    "pred,ref",
    [
        ("Orchestrator (thought)", "Orchestrator"),
        ("Orchestrator (termination condition)", "Orchestrator"),
        ("Orchestrator (-> WebSurfer)", "Orchestrator"),
        (" **Websurfer** ", "WebSurfer"),
        ("Verification Expert", "Verification_Expert"),
        ("Data-Analysis_Expert", "DataAnalysis_Expert"),
        ("ＷｅｂＳｕｒｆｅｒ", "WebSurfer"),
    ],
)
def test_spelling_and_role_variants(pred, ref):
    assert m.agent_matches(pred, ref)
    assert m.agent_matches(ref, pred)


@pytest.mark.parametrize(
    "pred,ref",
    [
        ("Orchestrator or WebSurfer", "Orchestrator"),
        ("Orchestrator (or WebSurfer)", "Orchestrator"),
        ("WebSurfer", "WebServing_Expert"),
        ("DataVerification_Expert", "DataValidation_Expert"),
        ("Verification", "Verification_Expert"),
        ("Orchestrator (-> WebSurfer)", "WebSurfer"),
        ("", ""),
        (None, None),
    ],
)
def test_distinct_or_ambiguous_names_stay_wrong(pred, ref):
    assert not m.agent_matches(pred, ref)


def test_joint_normalizes_agent_but_keeps_exact_step():
    r = {
        "prediction": {"agent": "orchestrator (thought)", "step": 2},
        "reference": {"agent": "Orchestrator", "step": 3},
    }
    assert m.field_matches(r, "agent")
    assert not m.field_matches(r, "step")


def test_rescoring_keeps_failures_and_unprocessed_cases_in_denominator(tmp_path, monkeypatch):
    import hashlib
    import json

    import pandas as pd

    from experiments.open_models.tracking import recalculate_metrics as audit

    source = pd.DataFrame(
        [
            {"question_ID": f"t{i}", "mistake_agent": "Orchestrator", "mistake_step": 1}
            for i in [1, 2, 3]
        ]
    )
    monkeypatch.setattr(audit.pd, "read_parquet", lambda _: source)
    results = [
        {"status": "ok", "prediction": {"agent": "Orchestrator (thought)", "step": 2}},
        {"status": "failed", "error": "invalid output"},
    ]
    for i, r in enumerate(results, 1):
        r["reference"] = {"agent": "Orchestrator", "step": 2}
        p = tmp_path / "hand" / f"t{i}" / "result.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(r))
    before = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("**/result.json")
    }
    groups, changes = audit.ww_metrics(tmp_path, {"hand": 3})
    g = groups["hand"]
    assert (g["planned"], g["observed"], g["valid"]) == (3, 2, 1)
    assert g["normalized"] == {"agent": 1 / 3, "step": 1 / 3, "joint": 1 / 3}
    assert g["strict"] == {"agent": 0, "step": 1 / 3, "joint": 0}
    assert len(changes) == 1
    assert before == {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("**/result.json")
    }


def test_run_registry_preserves_history_and_neutral_names(tmp_path, monkeypatch):
    import json

    from experiments.open_models.tracking import run_identity_and_costs

    registry = tmp_path / "run-registry.json"
    monkeypatch.setattr(run_identity_and_costs, "BASE", tmp_path)
    monkeypatch.setattr(run_identity_and_costs, "REGISTRY", registry)
    root = tmp_path / "artifacts-old/model/judges-2"
    historical = {"run_id": "historical-run-123", "root": str(root.relative_to(tmp_path))}
    previous = tmp_path / "previous-run-registry.json"
    previous.write_text(json.dumps({historical["root"]: historical}))
    assert run_identity_and_costs.identity(root) == historical
    assert registry.exists()
    fresh_root = tmp_path / "artifacts-new/model/judges-2"
    fresh = run_identity_and_costs.identity(fresh_root)
    assert fresh["run_id"].startswith("autojudge-ww-")
    assert run_identity_and_costs.identity(root) == historical
