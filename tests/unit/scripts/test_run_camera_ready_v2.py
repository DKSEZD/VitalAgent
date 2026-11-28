from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts.analysis import run_camera_ready_v2 as batch


@pytest.fixture
def setup(monkeypatch, tmp_path):
    protocol = json.loads(batch.PROTOCOL_PATH.read_text())
    for dataset in batch.DATASETS:
        protocol["cohorts"][dataset] = [dict(protocol["cohorts"][dataset][0], expected_windows=5)]
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol))
    snapshot = {"agent/proactive/pipeline.py": "frozen"}
    monkeypatch.setattr(batch, "PROTOCOL_PATH", path)
    monkeypatch.setattr(batch, "_snapshot", lambda: snapshot)
    return protocol, snapshot


def _write_run(output: Path, dataset: str, group: str, protocol: dict, snapshot: dict):
    directory = output / group / dataset
    logs = directory / "legacy_diagnostics"
    logs.mkdir(parents=True)
    patient = protocol["cohorts"][dataset][0]
    settings = protocol["groups"][group]
    records = [{"record_type": "run_start", "settings": {"dataset": dataset}, "llm_enabled": settings["llm_enabled"]}]
    truth = ["N", "AF", "AF", "AF", "N"]
    rr_values = [False, True, False, True, False]
    ecg_values = [False, False, True, True, False]
    duration = 0
    for index, label in enumerate(truth):
        rr_positive, ecg_positive = rr_values[index], ecg_values[index]
        positive = rr_positive if group == "rr" else ecg_positive if group == "ecgfounder" else rr_positive or ecg_positive
        duration = duration + 10 if positive else 0
        notified = group.startswith("rr-ecgfounder") and index == 3
        notified = notified or (settings["llm_enabled"] and index == 4)
        detection = {
            "mode": settings["mode"], "raw_positive": positive, "entry_positive": positive,
            "rr_positive": rr_positive, "rr_rhythm_class": "AF" if rr_positive else "N",
            "ecg_positive": None if group == "rr" else ecg_positive,
            "ecg_entry_positive": None if group == "rr" else ecg_positive,
            "ecg_rhythm_class": "Unknown" if group == "rr" else "AF" if ecg_positive else "NonAF",
        }
        records.append({
            "record_type": "window", "patient_id": patient["patient_id"], "segment_id": patient["segment_id"],
            "window_index": index, "offset_s": index * 10, "window_duration_s": 10,
            "truth_label": label, "raw_truth_labels": [label],
            "vitals": {"hr_bpm": 70, "rr_intervals_ms": [800, 900, 700]},
            "intervene": notified, "notified_event_types": ["af"] if notified else [],
            "af_detection_layer": detection, "af_screening_layer": {"entry_duration_s": duration},
            "window_evidence": {"model": {"valid": True}}, "short_state": {"hr_bpm": 70},
        })
    records.append({"record_type": "run_complete", "windows_written": 5})
    (logs / f"{patient['patient_id']}_seg{patient['segment_id']}_intervention.windows.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    plan = {
        "group": group, "dataset": dataset, "run_scope": "full_dataset_cohort", "max_windows": 500,
        "protocol": protocol, "patients": protocol["cohorts"][dataset], "LLM_enabled": settings["llm_enabled"],
        "source_hashes": snapshot, "ecgfounder": None if group == "rr" else {"checkpoint_sha256": "fixed", "device": "cpu"},
        "model": "test-model", "temperature": 0, "max_tokens": 100,
    }
    completion = {
        "group": group, "dataset": dataset, "complete": True, "run_scope": "full_dataset_cohort",
        "patients": 1, "logs": 1, "windows": 5, "LLM_attempts": 2 if settings["llm_enabled"] else 0,
        "actual_judge_evaluation_windows": 2 if settings["llm_enabled"] else 0,
        "actual_failed_judge_evaluations": 0, "judge_cached_windows": 0,
    }
    (directory / "run_plan.json").write_text(json.dumps(plan))
    (directory / "completion.json").write_text(json.dumps(completion))
    (directory / "metrics_summary.json").write_text("{}")


def _write_all(output, protocol, snapshot):
    for group in batch.GROUPS:
        for dataset in batch.DATASETS:
            _write_run(output, dataset, group, protocol, snapshot)


def _change_window(output, protocol, group, mutate):
    dataset = "icentia11k"
    patient = protocol["cohorts"][dataset][0]
    path = output / group / dataset / "legacy_diagnostics" / f"{patient['patient_id']}_seg{patient['segment_id']}_intervention.windows.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    mutate(records[2])
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def test_summary_micro_pools_both_datasets_and_renders_raw_denominators(tmp_path, setup):
    protocol, snapshot = setup
    _write_all(tmp_path, protocol, snapshot)
    summary = batch.summarize_batch(tmp_path, protocol, snapshot)
    assert summary["complete"] and summary["run_scope"] == "full_original_cohort"
    assert summary["alignment_audit"]["aligned_windows_per_group"] == 10
    assert summary["alignment_audit"]["streams"] == 2
    fused = summary["groups"]["rr-ecgfounder"]
    llm = summary["groups"]["rr-ecgfounder-llm"]
    assert fused["counts"]["known_gt_windows"] == 10
    assert fused["metrics"]["af_condition_coverage"] == 1
    assert llm["metrics"]["alert_false_positive_rate"] == .5
    assert llm["metrics"]["alert_false_negative_rate"] == 0
    markdown = batch._results_markdown(summary)
    assert "100.000% (10/10)" in markdown
    assert "50.000% (2/4)" in markdown
    assert "(2/0.027778 h)" in markdown
    assert "not independent confirmation" in markdown


@pytest.mark.parametrize("field,changed,error", [
    ("truth_label", "N", "truth_label differs"),
    ("vitals", {"hr_bpm": 99}, "vitals differs"),
    ("offset_s", 11, "offset_s differs"),
])
def test_alignment_rejects_different_input_or_gt(tmp_path, setup, field, changed, error):
    protocol, snapshot = setup
    _write_all(tmp_path, protocol, snapshot)
    _change_window(tmp_path, protocol, "rr-ecgfounder-llm", lambda row: row.update({field: changed}))
    with pytest.raises(ValueError, match=error):
        batch.summarize_batch(tmp_path, protocol, snapshot)


@pytest.mark.parametrize("field,error", [
    ("rr_positive", "RR branch differs"),
    ("ecg_positive", "ECGFounder branch differs"),
    ("entry_positive", "LLM changed detector"),
])
def test_alignment_rejects_branch_or_llm_detector_changes(tmp_path, setup, field, error):
    protocol, snapshot = setup
    _write_all(tmp_path, protocol, snapshot)

    def mutate(row):
        layer = row["af_detection_layer"]
        layer[field] = not layer[field]

    _change_window(tmp_path, protocol, "rr-ecgfounder-llm", mutate)
    with pytest.raises(ValueError, match=error):
        batch.summarize_batch(tmp_path, protocol, snapshot)


def test_alignment_rejects_changed_screening_and_saved_truth_leak(tmp_path, setup):
    protocol, snapshot = setup
    _write_all(tmp_path, protocol, snapshot)
    _change_window(tmp_path, protocol, "rr-ecgfounder-llm", lambda row: row["af_screening_layer"].update(entry_duration_s=999))
    with pytest.raises(ValueError, match="LLM changed detector"):
        batch.summarize_batch(tmp_path, protocol, snapshot)
    _change_window(tmp_path, protocol, "rr", lambda row: row["window_evidence"].update(nested={"truth_label": "AF"}))
    with pytest.raises(ValueError, match="ground-truth field"):
        batch.summarize_batch(tmp_path, protocol, snapshot)


@pytest.mark.parametrize("target,field,value,error", [
    ("completion", "complete", False, "incomplete"),
    ("completion", "run_scope", "bounded_smoke", "incomplete"),
    ("completion", "windows", 4, "completion counts"),
    ("run_plan", "source_hashes", {"changed": "value"}, "source hashes"),
    ("run_plan", "LLM_enabled", True, "LLM mode mismatch"),
    ("run_plan", "patients", [], "cohort mismatch"),
])
def test_summary_rejects_incomplete_or_incompatible_runs(tmp_path, setup, target, field, value, error):
    protocol, snapshot = setup
    _write_all(tmp_path, protocol, snapshot)
    path = tmp_path / "rr" / "icentia11k" / f"{target}.json"
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=error):
        batch.summarize_batch(tmp_path, protocol, snapshot)


def test_all_failed_llm_is_invalid_but_partial_failures_are_reported(tmp_path, setup):
    protocol, snapshot = setup
    _write_all(tmp_path, protocol, snapshot)
    path = tmp_path / "rr-ecgfounder-llm" / "icentia11k" / "completion.json"
    record = json.loads(path.read_text())
    record["actual_failed_judge_evaluations"] = 2
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="every actual LLM evaluation failed"):
        batch.summarize_batch(tmp_path, protocol, snapshot)
    record["actual_failed_judge_evaluations"] = 1
    path.write_text(json.dumps(record))
    summary = batch.summarize_batch(tmp_path, protocol, snapshot)
    assert summary["llm_validity"][0]["status"] == "partial_failures"
    assert summary["llm_validity"][0]["successful_evaluations"] == 1


def test_source_change_is_rejected_before_reading_results(monkeypatch, tmp_path, setup):
    protocol, snapshot = setup
    monkeypatch.setattr(batch, "_snapshot", lambda: {"agent/proactive/pipeline.py": "changed"})
    with pytest.raises(ValueError, match="snapshot changed"):
        batch.summarize_batch(tmp_path, protocol, snapshot)


@pytest.mark.parametrize("relative_path", ["summaries/af_2023.md", "fulltext/af_2023/section.md"])
def test_guideline_changes_invalidate_source_snapshot(monkeypatch, tmp_path, relative_path):
    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}")
    script = tmp_path / "run.py"
    script.write_text("")
    guideline = tmp_path / "agent/proactive/guidelines" / relative_path
    guideline.parent.mkdir(parents=True)
    guideline.write_text("Original guideline")
    monkeypatch.setattr(batch, "REPO", tmp_path)
    monkeypatch.setattr(batch, "PROTOCOL_PATH", protocol)
    monkeypatch.setattr(batch, "__file__", str(script))
    snapshot = batch._snapshot()
    assert str(guideline.relative_to(tmp_path)) in snapshot
    batch._assert_snapshot(snapshot)
    guideline.write_text("Updated guideline")
    with pytest.raises(ValueError, match="snapshot changed"):
        batch._assert_snapshot(snapshot)


def test_batch_requires_explicit_live_and_an_empty_directory(tmp_path, setup):
    command = ["--icentia-root", str(tmp_path), "--afppg-root", str(tmp_path), "--output-dir", str(tmp_path / "out")]
    with pytest.raises(SystemExit) as error:
        batch.main(command)
    assert error.value.code == 2
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "existing").touch()
    with pytest.raises(SystemExit) as error:
        batch.main(command + ["--llm-mode", "live"])
    assert error.value.code == 2


def test_failed_preflight_starts_no_formal_runs(monkeypatch, tmp_path, setup):
    calls = []

    def execute(command, log):
        calls.append(command)
        log.write_text("preflight failed")
        return 2

    monkeypatch.setattr(batch, "_execute", execute)
    output = tmp_path / "out"
    assert batch.main(["--icentia-root", str(tmp_path), "--afppg-root", str(tmp_path),
        "--output-dir", str(output), "--llm-mode", "live"]) == 1
    assert len(calls) == 1 and "--preflight-only" in calls[0]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["jobs"] == {}
    assert not (output / "four_group_summary.json").exists()


def test_full_fake_batch_runs_eight_isolated_commands_and_status_is_read_only(monkeypatch, tmp_path, setup, capsys):
    protocol, snapshot = setup
    output = tmp_path / "out"
    calls = []

    def execute(command, log):
        calls.append(command)
        assert command[1:3] == ["-m", "agent.evaluation.proactive.camera_ready_v2"]
        log.write_text("test output")
        if "--preflight-only" not in command:
            dataset = command[command.index("--dataset") + 1]
            group = command[command.index("--group") + 1]
            mode = command[command.index("--llm-mode") + 1]
            assert mode == ("live" if group.endswith("-llm") else "disabled")
            _write_run(output, dataset, group, protocol, snapshot)
        return 0

    monkeypatch.setattr(batch, "_execute", execute)
    assert batch.main(["--icentia-root", str(tmp_path), "--afppg-root", str(tmp_path),
        "--output-dir", str(output), "--llm-mode", "live", "--workers", "2"]) == 0
    assert len(calls) == 10
    assert all("--preflight-only" in command for command in calls[:2])
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["complete"] and len(manifest["jobs"]) == 8
    assert all(job["status"] == "complete" for job in manifest["jobs"].values())
    assert (output / "results.md").is_file()
    before = deepcopy(calls)
    assert batch.main(["--status", str(output)]) == 0
    assert calls == before
    assert '"complete": true' in capsys.readouterr().out


def test_formal_child_failure_does_not_publish_success(monkeypatch, tmp_path, setup):
    protocol, snapshot = setup
    output = tmp_path / "out"

    def execute(command, log):
        log.write_text("test output")
        if "--preflight-only" in command:
            return 0
        dataset = command[command.index("--dataset") + 1]
        group = command[command.index("--group") + 1]
        if group == "ecgfounder" and dataset == "icentia11k":
            return 3
        _write_run(output, dataset, group, protocol, snapshot)
        return 0

    monkeypatch.setattr(batch, "_execute", execute)
    assert batch.main(["--icentia-root", str(tmp_path), "--afppg-root", str(tmp_path),
        "--output-dir", str(output), "--llm-mode", "live"]) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert not manifest["complete"] and manifest["status"] == "failed"
    assert manifest["jobs"]["ecgfounder/icentia11k"]["status"] == "failed"
    assert not (output / "four_group_summary.json").exists()
