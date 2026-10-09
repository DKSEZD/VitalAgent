from __future__ import annotations

import json
import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from agent.data.streaming import ECGWindow, RhythmSpan, WindowAnnotations
from agent.evaluation.proactive.logging import WindowLogger
from agent.evaluation.proactive.main import _build_parser
from agent.evaluation.proactive.metrics import evaluate_intervention_replay, evaluate_transition_detection
from agent.evaluation.proactive.multi_patient import MultiPatientEntry, _run_one_patient


def _windows():
    return [ECGWindow(
        signal=np.zeros(100), fs=10, patient_id="001", segment_id="ecg",
        window_index=i, start_sample=i * 100, end_sample=(i + 1) * 100,
        n_samples=100, stream_offset_s=i * 10.0,
        annotations=WindowAnnotations(rhythm_spans=[RhythmSpan(0, 100, label)]),
    ) for i, label in enumerate(["N", "AFIB", "AFIB", "N"])]


class _Pipeline:
    def __init__(self):
        self.state = {"short": {"rhythm_class": "N"}}
        self.tracker = SimpleNamespace(get_current_state=lambda: self.state)
        self.decision = SimpleNamespace(llm_judge=SimpleNamespace(enabled=True))
        self.results = []

    def process_window(self, window):
        pred = ["N", "AF", "AF", "N"][window.window_index]
        self.state = {"short": {"rhythm_class": pred, "hr_bpm": 75}}
        emit = window.window_index == 1
        result = {
            "rhythm_class": pred, "intervene": emit,
            "condition_active": window.window_index in {1, 2},
            "urgency": "medium" if emit else "none", "triggered_rules": ["test"] if emit else [],
            "vitals": {"hr_bpm": 75}, "rule_layer": {"intervene": emit},
            "judge_layer": {"intervene": False}, "judge_layer_cached": window.window_index == 2,
        }
        self.results.append(result)
        return result


@pytest.mark.parametrize("evaluate", [evaluate_transition_detection, evaluate_intervention_replay])
def test_logging_preserves_results_and_captures_non_alert_and_cached_windows(tmp_path, evaluate):
    before = evaluate(_windows(), _Pipeline())
    path = tmp_path / "windows.jsonl"
    pipeline = _Pipeline()
    with WindowLogger(pipeline, _build_parser().parse_args([]), path) as logged:
        after = evaluate(_windows(), logged)
    assert before.report.to_dict() == after.report.to_dict()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[-1]["record_type"] == "run_complete"
    rows = [r for r in records if r["record_type"] == "window"]
    assert len(rows) == 4
    assert rows[2]["condition_active"] is True
    assert rows[2]["intervene"] is False
    assert rows[2]["gate_eligible"] is True
    assert rows[2]["gate_evaluated"] is False
    assert rows[2]["llm_path_entered"] is False
    assert rows[2]["truth_label"] == "AF"
    assert "signal" not in rows[0]
    assert "gate_eligible" not in pipeline.results[0]  # No mutation of original outputs.


def test_original_judge_errors_are_captured_and_interrupts_keep_partial_logs(tmp_path):
    path = tmp_path / "windows.jsonl"
    logger = logging.getLogger("agent.proactive.llm_judge")
    handlers_before = list(logging.getLogger("agent.proactive").handlers)
    with pytest.raises(KeyboardInterrupt):
        with WindowLogger(_Pipeline(), _build_parser().parse_args([]), path) as logged:
            original = logged._pipeline.process_window
            def with_warning(window):
                logger.warning("LLM judge returned unparseable output: %s", "private-response")
                return original(window)
            logged._pipeline.process_window = with_warning
            logged.process_window(_windows()[0])
            assert len(path.read_text().splitlines()) == 2  # Flushed before process exits.
            raise KeyboardInterrupt()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[1]["warnings"][0]["message_template"].startswith("LLM judge returned unparseable")
    assert "private-response" not in path.read_text()
    assert records[-1]["record_type"] == "run_failed"
    assert logging.getLogger("agent.proactive").handlers == handlers_before


def test_multi_patient_entry_saves_logs_by_default(tmp_path, monkeypatch):
    import agent.evaluation.proactive.multi_patient as runner
    monkeypatch.setattr(runner, "_patient_windows", lambda **kw: ("ecg", _windows()))
    args = _build_parser().parse_args(["--dataset", "afppgecg", "--llm-mode", "disabled"])
    row = _run_one_patient(
        patient=MultiPatientEntry("001", None, "test"), dataset="afppgecg",
        loader=None, streamer=None, args=args, pipeline_factory=_Pipeline, output_dir=tmp_path,
    )
    assert row["f1"] != "ERROR"
    records = [json.loads(line) for line in (tmp_path / "001_segecg_d3.windows.jsonl").read_text().splitlines()]
    assert records[-1]["windows_written"] == 4


def test_start_record_keeps_program_invocation_and_directory(tmp_path, monkeypatch):
    argv = ["vitalagent-proactive-eval", "--dataset", "icentia11k", "--max-windows", "500"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "windows.jsonl"
    with WindowLogger(_Pipeline(), _build_parser().parse_args(argv[1:]), path):
        pass
    start = json.loads(path.read_text().splitlines()[0])
    assert start["argv"] == argv
    assert start["python_executable"] == sys.executable
    assert start["working_directory"] == str(tmp_path)
    assert start["settings"]["max_windows"] == 500


def test_numpy_signal_quality_is_logged_without_changing_original_result(tmp_path):
    pipeline = _Pipeline()
    original = pipeline.process_window
    def with_numpy_quality(window):
        result = original(window)
        result["vitals"]["signal_quality_score"] = np.float32(0.5)
        return result
    pipeline.process_window = with_numpy_quality
    path = tmp_path / "windows.jsonl"
    with WindowLogger(pipeline, _build_parser().parse_args([]), path) as logged:
        result = logged.process_window(_windows()[0])
    row = json.loads(path.read_text().splitlines()[1])
    assert row["vitals"]["signal_quality_score"] == 0.5
    assert isinstance(result["vitals"]["signal_quality_score"], np.float32)
    assert json.loads(path.read_text().splitlines()[-1])["record_type"] == "run_complete"


def test_failure_backoff_is_not_logged_as_a_new_llm_path(tmp_path):
    pipeline = _Pipeline()
    original = pipeline.process_window
    def backed_off(window):
        result = original(window)
        result.update(judge_invoked=False, judge_layer_cached=False,
                      judge_layer={"intervene": False, "valid": False,
                                   "error_type": "TimeoutError", "attempt_count": 0})
        return result
    pipeline.process_window = backed_off
    path = tmp_path / "windows.jsonl"
    with WindowLogger(pipeline, _build_parser().parse_args([]), path) as logged:
        logged.process_window(_windows()[1])
    row = json.loads(path.read_text().splitlines()[1])
    assert row["gate_eligible"] is True
    assert row["gate_evaluated"] is False
    assert row["llm_path_entered"] is False
    assert row["judge_layer"]["valid"] is False
