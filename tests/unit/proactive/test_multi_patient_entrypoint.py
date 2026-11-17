from __future__ import annotations

import csv
import sys

import pytest

from agent.evaluation.proactive import main as cli
from agent.evaluation.proactive import multi_patient


@pytest.mark.parametrize("profile", ["existing", "camera-ready"])
def test_cli_output_directory_uses_shared_pipeline_factory(monkeypatch, tmp_path, profile):
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        "vitalagent-proactive-eval", "--dataset-root", str(tmp_path),
        "--patient-id", "00012", "--segment-id", "00",
        "--output-dir", str(output), "--llm-mode", "disabled",
        "--monitoring-profile", profile,
    ])
    monkeypatch.setattr(multi_patient, "_patient_windows", lambda **kwargs: ("00", []))
    original_factory = cli._make_pipeline
    pipelines = []

    def make_pipeline(llm_mode, monitoring_profile):
        pipeline = original_factory(llm_mode, monitoring_profile)
        pipelines.append(pipeline)
        return pipeline

    monkeypatch.setattr(cli, "_make_pipeline", make_pipeline)

    assert cli.main() == 0
    assert len(pipelines) == 1
    assert pipelines[0].decision.llm_judge.enabled is False
    assert (pipelines[0].evidence_provider is not None) == (profile == "camera-ready")
    with (output / "multi_patient_summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["patient_id"] == "00012"
    assert rows[0]["f1"] != "ERROR"


@pytest.mark.parametrize("failed_patients", [{"00012"}, {"00012", "00013"}])
def test_cli_reports_failure_and_keeps_processing_patients(monkeypatch, tmp_path, failed_patients):
    output = tmp_path / "output"
    patient_ids = ["00012", "00013"]
    for patient_id in patient_ids:
        (tmp_path / "p00" / f"p{patient_id}").mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", [
        "vitalagent-proactive-eval", "--dataset-root", str(tmp_path),
        "--output-dir", str(output), "--llm-mode", "disabled",
    ])
    visited = []

    def patient_windows(*, patient, **kwargs):
        visited.append(patient.patient_id)
        if patient.patient_id in failed_patients:
            raise ValueError("Invalid test recording")
        return "00", []

    monkeypatch.setattr(multi_patient, "_patient_windows", patient_windows)

    assert cli.main() == 1
    assert visited == patient_ids
    with (output / "multi_patient_summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["patient_id"] for row in rows] == patient_ids
    assert {row["patient_id"] for row in rows if row["f1"] == "ERROR"} == failed_patients
