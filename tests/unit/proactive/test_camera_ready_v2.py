from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import pytest

from agent.evaluation.proactive import camera_ready_v2 as runner
from agent.evaluation.proactive.multi_patient import MultiPatientEntry


@pytest.fixture
def protocol():
    return json.loads(runner.PROTOCOL_PATH.read_text())


def _args(tmp_path: Path, group: str = "rr") -> argparse.Namespace:
    return argparse.Namespace(
        dataset="icentia11k", dataset_root=tmp_path, output_dir=tmp_path / "out",
        group=group, llm_mode="live" if group.endswith("-llm") else "disabled",
        window_seconds=10, stride_seconds=10, max_windows=3, max_segments=1,
        eval_target="intervention", pre_onset_tolerance_windows=0,
        output_json=None, output_jsonl=None, patient_id="00012", segment_id=None,
    )


def _write_logs(directory: Path, mode: str = "rr", llm_enabled: bool = False):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "multi_patient_summary.csv").write_text("patient_id,f1\n00012,0.0\n")
    records = [{"record_type": "run_start", "llm_enabled": llm_enabled, "settings": {"dataset": "icentia11k"}}]
    records.extend({
        "record_type": "window", "patient_id": "00012", "segment_id": "00",
        "window_index": index, "offset_s": index * 10, "window_duration_s": 10,
        "truth_label": "AF", "af_detection_layer": {
            "mode": mode, "raw_positive": True, "entry_positive": True,
        },
        "af_screening_layer": {}, "window_evidence": {"model": {"valid": True}},
        "judge_layer": {"attempt_count": 0, "valid": True},
        "judge_invoked": False, "intervene": False,
        "gate_eligible": False, "judge_layer_cached": False, "llm_path_entered": False,
        "notified_event_types": [],
    } for index in range(3))
    records.append({"record_type": "run_complete", "windows_written": 3})
    path = directory / "00012_seg00_intervention.windows.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    return path, records


def test_v2_retains_original_cohort_and_fixed_settings(protocol):
    old = json.loads(runner.PROTOCOL_PATH.with_name("camera_ready_protocol.json").read_text())
    assert protocol["cohorts"] == old["cohorts"]
    assert sum(len(entries) for entries in protocol["cohorts"].values()) == 69
    for setting in (
        "checkpoint_sha256", "window_seconds", "stride_seconds", "max_windows",
        "max_segments", "entry_score_threshold", "confirmation_seconds", "recovery_seconds",
    ):
        assert protocol[setting] == old[setting]
    assert protocol["name"] != old["name"]
    assert tuple(protocol["groups"]) == runner.GROUPS


@pytest.mark.parametrize("group,mode,enabled", [
    ("rr", "rr", False), ("ecgfounder", "ecgfounder", False),
    ("rr-ecgfounder", "or", False), ("rr-ecgfounder-llm", "or", True),
])
def test_factory_routes_detector_and_disables_environment_llm(monkeypatch, protocol, group, mode, enabled):
    import agent.proactive.pipeline as pipeline_module
    from agent.encoder.ecgfounder_runtime import ecgfounder_rhythm_evidence

    monkeypatch.setenv("LLM_PROACTIVE_ENABLED", "true")
    monkeypatch.setattr(pipeline_module, "ProactivePipeline", lambda **kwargs: kwargs)
    configured = runner.make_pipeline(group, protocol, "live" if enabled else "disabled")
    assert configured["af_detection_mode"] == mode
    assert configured["evidence_provider"] is (None if mode == "rr" else ecgfounder_rhythm_evidence)
    assert configured["llm_judge"].enabled is enabled
    assert configured["af_confirmation_seconds"] == 30
    assert configured["notification_recovery_seconds"] == 20
    assert configured["af_entry_score_threshold"] == .9


@pytest.mark.parametrize("group,llm_mode", [("rr", "live"), ("ecgfounder", "env"), ("rr-ecgfounder-llm", "disabled")])
def test_factory_rejects_implicit_or_wrong_llm_mode(protocol, group, llm_mode):
    with pytest.raises(ValueError, match="explicit live"):
        runner.make_pipeline(group, protocol, llm_mode)


def test_real_factory_uses_af_only_rules_and_explicit_llm_for_all_four_groups(protocol):
    for group, settings in protocol["groups"].items():
        pipeline = runner.make_pipeline(group, protocol, "live" if settings["llm_enabled"] else "disabled")
        assert pipeline.af_detection_mode == settings["mode"]
        assert not pipeline.decision.rules
        assert pipeline.decision.llm_judge.enabled is settings["llm_enabled"]


@pytest.mark.parametrize("changes", [
    {"dataset_root": None}, {"output_dir": None}, {"window_seconds": 20},
    {"stride_seconds": 5}, {"max_segments": 2}, {"max_windows": 501},
    {"max_windows": 0}, {"eval_target": "transition"},
    {"pre_onset_tolerance_windows": 1}, {"output_json": Path("other.json")},
    {"group": "rr-ecgfounder-llm", "llm_mode": "disabled"},
    {"group": "rr", "llm_mode": "live"},
])
def test_protocol_cli_guards(tmp_path, protocol, changes):
    args = _args(tmp_path)
    vars(args).update(changes)
    with pytest.raises(SystemExit) as error:
        runner._validate_args(argparse.ArgumentParser(), args, protocol)
    assert error.value.code == 2


def test_preflight_rejects_occupied_output_before_loading_models(monkeypatch, tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    (output / "existing.json").write_text("original")
    monkeypatch.setattr(runner, "_preflight_model", lambda *_: pytest.fail("Must not load model"))
    monkeypatch.setattr(sys, "argv", ["camera_ready_v2", "--group", "ecgfounder",
        "--dataset-root", str(tmp_path), "--output-dir", str(output), "--preflight-only"])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
    assert (output / "existing.json").read_text() == "original"


def test_model_preflight_does_not_download_unverified_assets(monkeypatch, tmp_path, protocol):
    import agent.encoder.ecgfounder_runtime as runtime

    weight = tmp_path / "checkpoint.pt"
    monkeypatch.setattr(runtime, "ecgfounder_checkpoint_1lead_path", lambda: weight)
    monkeypatch.setattr(runtime, "load_ecgfounder_runtime", lambda *_: pytest.fail("Must not load missing assets"))
    with pytest.raises(ValueError, match="no automatic download"):
        runner._preflight_model(protocol)
    weight.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="no automatic download"):
        runner._preflight_model(protocol)
    adapted_protocol = copy.deepcopy(protocol)
    adapted_protocol["checkpoint_sha256"] = runner._sha256(weight)
    monkeypatch.setattr(runtime, "ecgfounder_repo_root", lambda: tmp_path / "missing_source")
    with pytest.raises(ValueError, match="source or task labels missing"):
        runner._preflight_model(adapted_protocol)


def test_model_preflight_rejects_checkpoint_key_mismatch(monkeypatch, tmp_path, protocol):
    import agent.encoder.ecgfounder_runtime as runtime

    weight = tmp_path / "checkpoint.pt"
    weight.write_bytes(b"test-only checkpoint")
    for name in ("tasks.txt", "net1d.py"):
        (tmp_path / name).touch()
    adapted_protocol = copy.deepcopy(protocol)
    adapted_protocol["checkpoint_sha256"] = runner._sha256(weight)
    monkeypatch.setattr(runtime, "ecgfounder_checkpoint_1lead_path", lambda: weight)
    monkeypatch.setattr(runtime, "ecgfounder_repo_root", lambda: tmp_path)
    monkeypatch.setattr(runtime, "load_ecgfounder_runtime", lambda *_: {
        "missing_keys": ["test"], "unexpected_keys": [],
    })
    with pytest.raises(ValueError, match="key mismatch"):
        runner._preflight_model(adapted_protocol)


def test_frozen_patients_pin_segments_and_reject_cohort_changes(monkeypatch, tmp_path, protocol):
    import agent.data.icentia11k_loader as loaders

    record = tmp_path / "record"
    for suffix in (".hea", ".dat", ".atr"):
        record.with_suffix(suffix).touch()

    class Loader:
        def build_record_name(self, *_):
            return str(record)

        def normalize_segment_id(self, value):
            return value

    monkeypatch.setattr(loaders, "Icentia11kLoader", lambda **_: Loader())
    monkeypatch.setattr(runner, "build_multi_patient_entries", lambda **_: [MultiPatientEntry("00012", None, "test")])
    args = _args(tmp_path)
    assert runner._frozen_patients(args, protocol) == [MultiPatientEntry("00012", "00", "test")]
    args.patient_id = None
    with pytest.raises(ValueError, match="frozen original cohort"):
        runner._frozen_patients(args, protocol)
    args.patient_id = "00012"
    monkeypatch.setattr(runner, "build_multi_patient_entries", lambda **_: [MultiPatientEntry("00012", "01", "test")])
    with pytest.raises(ValueError, match="Unexpected segment"):
        runner._frozen_patients(args, protocol)


@pytest.mark.parametrize("case,expected", [
    ("missing_complete", "incomplete"), ("wrong_count", "window_count"),
    ("duplicate_log", "log_patient_set"), ("wrong_segment", "unexpected_stream"),
    ("offset", "window_sequence"), ("mode", "detection_contract"),
    ("missing_layer", "invalid_log"), ("llm_attempt", "unexpected_LLM"),
    ("model_failure", "model"), ("missing_model", "model"),
    ("no_llm_attempt", "without_actual_attempts"), ("wrong_report", "report_patient_set"),
])
def test_completion_rejects_incomplete_or_wrong_run(tmp_path, protocol, case, expected):
    group = "rr-ecgfounder-llm" if case == "no_llm_attempt" else "rr-ecgfounder"
    args = _args(tmp_path, group)
    path, records = _write_logs(args.output_dir, mode="or", llm_enabled=case == "no_llm_attempt")
    row = records[1]
    if case == "missing_complete":
        records.pop()
    elif case == "wrong_count":
        records.pop(2)
        records[-1]["windows_written"] = 2
    elif case == "duplicate_log":
        (args.output_dir / "duplicate.windows.jsonl").write_text(path.read_text())
    elif case == "wrong_segment":
        for record in records[1:-1]:
            record["segment_id"] = "01"
    elif case == "offset":
        row["offset_s"] = 10
    elif case == "mode":
        row["af_detection_layer"]["mode"] = "ecgfounder"
    elif case == "missing_layer":
        del row["af_detection_layer"]
    elif case == "llm_attempt":
        row["judge_layer"].update(attempt_count=1)
    elif case == "no_llm_attempt":
        row["gate_eligible"] = True
    elif case == "model_failure":
        row["window_evidence"]["model"] = {"valid": False, "error_type": "model_crash"}
    elif case == "missing_model":
        del row["window_evidence"]
    elif case == "wrong_report":
        (args.output_dir / "multi_patient_summary.csv").write_text("patient_id,f1\n99999,0.0\n")
    path.write_text("\n".join(map(json.dumps, records)) + "\n")
    completion = runner._completion(args, protocol, [MultiPatientEntry("00012", "00", "test")], args.output_dir)
    assert not completion["complete"]
    assert any(expected in failure for failure in completion["failures"])


def test_known_input_error_is_reportable_not_runtime_failure(tmp_path, protocol):
    args = _args(tmp_path, "ecgfounder")
    path, records = _write_logs(args.output_dir, mode="ecgfounder")
    records[1]["window_evidence"]["model"] = {"valid": False, "error_type": "known_missing_samples"}
    records[1]["af_detection_layer"].update(raw_positive=None, entry_positive=None)
    path.write_text("\n".join(map(json.dumps, records)) + "\n")
    completion = runner._completion(args, protocol, [MultiPatientEntry("00012", "00", "test")], args.output_dir)
    assert completion["complete"]
    assert completion["windows"] == 3


def test_cached_failed_llm_decision_keeps_completion_and_counts_real_calls_only(tmp_path, protocol):
    args = _args(tmp_path, "rr-ecgfounder-llm")
    path, records = _write_logs(args.output_dir, mode="or", llm_enabled=True)
    for record in records[1:-1]:
        record["judge_layer"].update(attempt_count=2, valid=False)
        record["gate_eligible"] = True
        record["judge_layer_cached"] = True
    records[1].update(judge_invoked=True, judge_layer_cached=False, llm_path_entered=True)
    path.write_text("\n".join(map(json.dumps, records)) + "\n")
    completion = runner._completion(args, protocol, [MultiPatientEntry("00012", "00", "test")], args.output_dir)
    assert completion["complete"]
    assert completion["LLM_attempts"] == 2
    assert completion["logged_attempt_count_sum_including_cached_repeats"] == 6
    assert completion["actual_judge_evaluation_windows"] == 1
    assert completion["actual_failed_judge_evaluations"] == 1
    assert completion["LLM_failed_eligible_windows"] == 3


def test_smoke_writes_distinct_metrics_and_never_claims_full_cohort(monkeypatch, tmp_path):
    output = tmp_path / "out"
    frozen = [MultiPatientEntry("00012", "00", "test")]
    monkeypatch.setattr(runner, "_frozen_patients", lambda *_: frozen)
    monkeypatch.setattr(runner, "make_pipeline", lambda *_: object())
    monkeypatch.setattr(runner, "_preflight_model", lambda *_: pytest.fail("RR must not load ECGFounder"))
    captured = {}

    def evaluate(args, *, entries, pipeline_factory):
        captured["entries"] = entries
        assert pipeline_factory() is not None
        assert args.output_dir == output / "legacy_diagnostics"
        _write_logs(args.output_dir)

    monkeypatch.setattr(runner, "run_multi_patient_evaluation", evaluate)
    monkeypatch.setattr(sys, "argv", ["camera_ready_v2", "--group", "rr", "--patient-id", "00012",
        "--max-windows", "3", "--dataset-root", str(tmp_path), "--output-dir", str(output)])
    assert runner.main() == 0
    assert captured["entries"] == frozen
    plan = json.loads((output / "run_plan.json").read_text())
    completion = json.loads((output / "completion.json").read_text())
    assert plan["run_scope"] == completion["run_scope"] == "bounded_smoke"
    assert completion["complete"] and completion["windows"] == 3
    assert "agent/evaluation/proactive/camera_ready_protocol_v2.json" in plan["source_hashes"]
    for guideline in ("af_2023", "brady_2018", "svt_2015"):
        path = runner.REPO / f"agent/proactive/guidelines/summaries/{guideline}.md"
        assert plan["source_hashes"][str(path.relative_to(runner.REPO))] == runner._sha256(path)
    metrics = json.loads((output / "metrics_summary.json").read_text())["metrics"]
    assert metrics["window_af_detection_accuracy"] == 1
    assert metrics["af_condition_coverage"] == 1
    assert metrics["alert_false_negative_rate"] == 1
    assert not (output / "multi_patient_summary.csv").exists()


def test_multi_patient_explicit_entries_bypass_discovery(monkeypatch, tmp_path):
    from agent.evaluation.proactive import multi_patient
    import agent.data.icentia11k_loader as loaders

    args = _args(tmp_path)
    monkeypatch.setattr(loaders, "Icentia11kLoader", lambda **_: object())
    monkeypatch.setattr(multi_patient, "build_multi_patient_entries", lambda **_: pytest.fail("Must use explicit cohort"))
    observed = []

    def run_one(**kwargs):
        observed.append(kwargs["patient"])
        return {"patient_id": kwargs["patient"].patient_id, "f1": "0.0", "note": "test"}

    monkeypatch.setattr(multi_patient, "_run_one_patient", run_one)
    frozen = [MultiPatientEntry("00012", "00", "test")]
    assert multi_patient.run_multi_patient_evaluation(args, entries=frozen, pipeline_factory=lambda: None) == 0
    assert observed == frozen
