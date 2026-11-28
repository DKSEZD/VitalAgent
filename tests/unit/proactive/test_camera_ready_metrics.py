from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from agent.evaluation.proactive.camera_ready_metrics import summarize_camera_ready_logs


def _window(
    index: int, truth: str, raw: bool | None = True, entry: bool | None = True,
    *, emitted: bool = False, notified: list[str] | None = None,
    offset: float | None = None, patient: str = "patient", segment: str = "segment",
    interrupted: bool = False, mode: str = "rr_ecgfounder",
) -> dict:
    return {
        "record_type": "window", "patient_id": patient, "segment_id": segment,
        "window_index": index, "offset_s": index * 10.0 if offset is None else offset,
        "window_duration_s": 10.0, "truth_label": truth,
        "rhythm_class": "Unknown" if raw is None else "AF" if raw else "N",
        "intervene": emitted, "notified_event_types": notified or [],
        "af_detection_layer": {"mode": mode, "raw_positive": raw, "entry_positive": entry},
        "window_evidence": {"continuity_interrupted": interrupted},
        "condition_active": True, "event_urgencies": {"af": "low"},
        "alert_event_ids": {"af": 1},
    }


def _write_log(
    path: Path, windows: list[dict], *, dataset: str = "dataset", llm_enabled: bool = False,
) -> Path:
    records = [
        {"record_type": "run_start", "settings": {"dataset": dataset}, "llm_enabled": llm_enabled},
        *windows,
        {"record_type": "run_complete", "windows_written": len(windows)},
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def test_fixed_window_denominators_and_actual_af_notifications(tmp_path):
    windows = [
        _window(0, "N", False, False),
        _window(1, "Other", emitted=True, notified=["af"]),
        _window(2, "Unknown", None, None, emitted=True, notified=["af"]),
        _window(3, "AF", emitted=True, notified=["af"]),
        _window(4, "AF", None, None),
        _window(5, "N", None, None),
        _window(6, "AF", emitted=True, notified=["tachycardia"]),
        _window(7, "AF"),
        _window(8, "AF", emitted=False, notified=["af"]),
        _window(9, "N", False, False, emitted=True, notified=["tachycardia"]),
    ]
    summary = summarize_camera_ready_logs(_write_log(tmp_path / "test.windows.jsonl", windows))
    counts, metrics = summary["counts"], summary["metrics"]
    assert counts["known_gt_windows"] == 9
    assert counts["gt_non_af_windows"] == 4
    assert counts["unknown_prediction_windows"] == 3
    assert counts["unknown_prediction_known_gt_windows"] == 2
    assert counts["correct_detection_windows"] == 6
    assert counts["af_notification_windows"] == 3
    assert counts["af_notification_unknown_gt_windows"] == 1
    assert counts["af_episodes"] == 2
    assert counts["condition_covered_af_episodes"] == 1
    assert counts["alerted_af_episodes"] == counts["missed_af_episodes"] == 1
    assert counts["short_af_episodes"] == 1
    assert metrics["window_af_detection_accuracy"] == pytest.approx(6 / 9)
    assert metrics["alert_false_positive_rate"] == pytest.approx(1 / 4)
    assert metrics["alert_false_negative_rate"] == pytest.approx(1 / 2)
    assert metrics["af_condition_coverage"] == pytest.approx(1 / 2)
    assert metrics["unmatched_af_alerts_per_hour"] == pytest.approx(3600 / 90)


def test_episode_boundaries_suppression_upgrade_and_last_window(tmp_path):
    windows = [
        _window(0, "N", emitted=True, notified=["af"]),
        _window(1, "AF"),
        _window(2, "AF"),
        _window(3, "AF"),
        _window(4, "N", False, False),
        _window(5, "AF"),
        _window(6, "AF", emitted=True, notified=["af"]),
        _window(7, "AF", emitted=True, notified=["af"]),
        _window(8, "Unknown"),
        _window(9, "AF"),
        _window(10, "AF"),
        _window(11, "AF", emitted=True, notified=["af"]),
    ]
    windows[6]["emission_reason"] = "escalation"
    summary = summarize_camera_ready_logs(_write_log(tmp_path / "test.windows.jsonl", windows))
    counts = summary["counts"]
    assert counts["af_episodes"] == counts["condition_covered_af_episodes"] == 3
    assert counts["alerted_af_episodes"] == 2
    assert counts["missed_af_episodes"] == 1
    assert counts["af_notification_af_windows"] == 3
    assert counts["af_notification_non_af_windows"] == 1
    assert summary["metrics"]["alert_false_negative_rate"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("boundary", ["non_af", "unknown_gt", "time_gap", "index_gap", "interrupted", "stream"])
def test_confirmation_cannot_borrow_across_boundaries(tmp_path, boundary):
    windows = [_window(0, "AF"), _window(1, "AF"), _window(2, "AF"), _window(3, "AF")]
    if boundary in ("non_af", "unknown_gt"):
        windows[1]["truth_label"] = "N" if boundary == "non_af" else "Unknown"
    elif boundary == "time_gap":
        windows[2]["offset_s"] = 30.0
        windows[3]["offset_s"] = 40.0
    elif boundary == "index_gap":
        windows[2]["window_index"] = 3
        windows[3]["window_index"] = 4
    elif boundary == "interrupted":
        windows[2]["window_evidence"]["continuity_interrupted"] = True
    else:
        windows[2]["segment_id"] = windows[3]["segment_id"] = "second"
    summary = summarize_camera_ready_logs(_write_log(tmp_path / "test.windows.jsonl", windows))
    assert summary["counts"]["af_episodes"] == 2
    assert summary["counts"]["condition_covered_af_episodes"] == 0
    assert summary["counts"]["short_af_episodes"] == 2


def test_unknown_predictions_break_confirmation_but_not_gt_episode(tmp_path):
    windows = [
        _window(0, "AF"), _window(1, "AF"), _window(2, "AF", None, None),
        _window(3, "AF"), _window(4, "AF"),
    ]
    summary = summarize_camera_ready_logs(_write_log(tmp_path / "test.windows.jsonl", windows))
    assert summary["counts"]["af_episodes"] == 1
    assert summary["counts"]["condition_covered_af_episodes"] == 0
    assert summary["metrics"]["window_af_detection_accuracy"] == pytest.approx(4 / 5)


def test_condition_uses_entry_positive_not_raw_detection_or_notified_state(tmp_path):
    windows = [_window(index, "AF", entry=False) for index in range(3)]
    summary = summarize_camera_ready_logs(_write_log(tmp_path / "test.windows.jsonl", windows))
    assert summary["metrics"]["window_af_detection_accuracy"] == 1.0
    assert summary["metrics"]["af_condition_coverage"] == 0.0
    assert summary["metrics"]["alert_false_negative_rate"] == 1.0


def test_micro_aggregation_preserves_dataset_and_stream_counts(tmp_path):
    first = _write_log(tmp_path / "first.windows.jsonl", [_window(0, "AF")], dataset="small")
    second = _write_log(
        tmp_path / "second.windows.jsonl",
        [_window(index, "N", False, False) for index in range(9)], dataset="large",
    )
    first_records = [json.loads(line) for line in first.read_text().splitlines()]
    first_records[1]["af_detection_layer"].update(raw_positive=False, entry_positive=False)
    first.write_text("".join(json.dumps(record) + "\n" for record in first_records))
    summary = summarize_camera_ready_logs([first, second])
    assert summary["metrics"]["window_af_detection_accuracy"] == pytest.approx(0.9)
    assert summary["per_dataset"]["small"]["metrics"]["window_af_detection_accuracy"] == 0.0
    assert summary["per_dataset"]["large"]["metrics"]["window_af_detection_accuracy"] == 1.0
    assert len(summary["per_stream"]) == 2


@pytest.mark.parametrize("truth", ["Unknown", "AF", "N"])
def test_empty_denominators_are_none_without_rewarding_silence(tmp_path, truth):
    window = _window(0, truth, None, None)
    summary = summarize_camera_ready_logs(_write_log(tmp_path / "test.windows.jsonl", [window]))
    metrics = summary["metrics"]
    if truth == "Unknown":
        assert all(value is None for value in metrics.values())
    elif truth == "AF":
        assert metrics["alert_false_positive_rate"] is None
        assert metrics["alert_false_negative_rate"] == 1.0
        assert metrics["window_af_detection_accuracy"] == 0.0
    else:
        assert metrics["af_condition_coverage"] is None
        assert metrics["alert_false_negative_rate"] is None
        assert metrics["alert_false_positive_rate"] == 0.0


@pytest.mark.parametrize(
    "damage, error",
    [
        ("missing_start", "First log record"),
        ("missing_complete", "complete run"),
        ("run_failed", "Unexpected record_type"),
        ("wrong_count", "windows_written"),
        ("after_complete", "after run_complete"),
        ("duplicate_index", "Duplicate or out-of-order"),
        ("overlap", "Overlapping or out-of-order"),
        ("legacy", "Missing af_detection_layer"),
        ("missing_prediction", "raw_positive"),
        ("nonfinite_time", "finite number"),
        ("bad_truth", "truth_label"),
        ("mixed_mode", "one detection mode"),
    ],
)
def test_incomplete_or_ambiguous_logs_are_rejected(tmp_path, damage, error):
    path = _write_log(tmp_path / "test.windows.jsonl", [_window(0, "AF"), _window(1, "AF")])
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if damage == "missing_start":
        records.pop(0)
    elif damage == "missing_complete":
        records.pop()
    elif damage == "run_failed":
        records[-1]["record_type"] = "run_failed"
    elif damage == "wrong_count":
        records[-1]["windows_written"] = 99
    elif damage == "after_complete":
        records.append(records[1])
    elif damage == "duplicate_index":
        records[2]["window_index"] = 0
    elif damage == "overlap":
        records[2]["offset_s"] = 5.0
    elif damage == "legacy":
        del records[1]["af_detection_layer"]
    elif damage == "missing_prediction":
        del records[1]["af_detection_layer"]["raw_positive"]
    elif damage == "nonfinite_time":
        records[1]["offset_s"] = float("nan")
    elif damage == "bad_truth":
        records[1]["truth_label"] = "misspelled"
    else:
        records[2]["af_detection_layer"]["mode"] = "rr"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match=error):
        summarize_camera_ready_logs(path)


def test_repeated_files_streams_and_mixed_llm_runs_are_rejected(tmp_path):
    first = _write_log(tmp_path / "first.windows.jsonl", [_window(0, "AF")])
    second = _write_log(tmp_path / "second.windows.jsonl", [_window(0, "AF")])
    with pytest.raises(ValueError, match="Duplicate window log paths"):
        summarize_camera_ready_logs([first, first])
    with pytest.raises(ValueError, match="stream occurs in multiple logs"):
        summarize_camera_ready_logs([first, second])
    _write_log(second, [_window(0, "AF", patient="second")], llm_enabled=True)
    with pytest.raises(ValueError, match="one detection mode and LLM setting"):
        summarize_camera_ready_logs([first, second])


def test_cli_writes_same_official_summary(tmp_path):
    path = _write_log(tmp_path / "test.windows.jsonl", [_window(0, "N", False, False)])
    output = tmp_path / "report" / "summary.json"
    result = subprocess.run(
        [sys.executable, "-m", "agent.evaluation.proactive.camera_ready_metrics",
         "--log-dir", str(tmp_path), "--output", str(output)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text()) == summarize_camera_ready_logs(path)
