from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from agent.data.streaming import ECGWindow
from agent.proactive.af_detection import build_af_detection
from agent.proactive.llm_judge import JudgeDecision
from agent.proactive.intervention_decision import Urgency
from agent.proactive.pipeline import ProactivePipeline


def _window(index=0, *, patient_id="test"):
    signal = np.sin(np.arange(2500) / 20)
    return ECGWindow(
        signal=signal, fs=250, patient_id=patient_id, segment_id="00",
        window_index=index, start_sample=index * 2500, end_sample=(index + 1) * 2500,
        n_samples=2500, stream_offset_s=index * 10.0,
    )


def _model(score):
    return {
        "hr_available": True,
        "rhythm_available": score is not None,
        "rhythm_class": "Unknown" if score is None else "AF" if score > .5 else "NonAF",
        "model": {"valid": score is not None, "af_score": score, "afl_score": .01},
    }


class _Judge:
    enabled = False

    def evaluate(self, state):
        return JudgeDecision.no_alert()


def _pipeline(monkeypatch, mode, rr_labels, scores, *, judge=None, heart_rate=72):
    rr_source, model_source = iter(rr_labels), iter(scores)
    monkeypatch.setattr("agent.proactive.pipeline.classify_rhythm", lambda intervals: next(rr_source))
    vitals = {"hr_bpm": heart_rate, "rr_intervals_ms": [700, 900, 500, 1000, 600], "sdnn_ms": 20}
    processor = SimpleNamespace(extract_vitals=lambda *args, **kwargs: SimpleNamespace(to_dict=lambda: vitals))
    return ProactivePipeline(
        af_detection_mode=mode,
        evidence_provider=None if mode == "rr" else lambda window: _model(next(model_source)),
        signal_processor=processor, llm_judge=judge or _Judge(),
        af_confirmation_seconds=30, notification_recovery_seconds=20, af_entry_score_threshold=.9,
    )


@pytest.mark.parametrize("mode, expected_alerts", [("rr", []), ("ecgfounder", []), ("or", [2])])
def test_alternating_detector_support_is_fused_before_confirmation(monkeypatch, mode, expected_alerts):
    pipeline = _pipeline(monkeypatch, mode, ["AF", "N", "AF"], [.1, .95, .1])
    results = [pipeline.process_window(_window(index)) for index in range(3)]
    assert [index for index, result in enumerate(results) if result["intervene"]] == expected_alerts
    if mode == "or":
        assert all(result["af_detection_layer"]["entry_positive"] is True for result in results)
        assert results[-1]["af_screening_layer"]["entry_duration_s"] == 30


def test_ecg_only_ignores_rr_and_keeps_existing_raw_and_entry_thresholds(monkeypatch):
    pipeline = _pipeline(monkeypatch, "ecgfounder", ["AF"] * 7, [.5, .7, .9, .9, .9, .6, .1])
    results = [pipeline.process_window(_window(index)) for index in range(7)]
    assert [result["af_detection_layer"]["raw_positive"] for result in results] == [False, True, True, True, True, True, False]
    assert [index for index, result in enumerate(results) if result["intervene"]] == [4]
    assert results[5]["condition_active"]
    assert not results[6]["condition_active"]


@pytest.mark.parametrize("mode", ["rr", "ecgfounder", "or"])
def test_extreme_heart_rate_is_not_an_af_fallback(monkeypatch, mode):
    pipeline = _pipeline(monkeypatch, mode, ["N"] * 3, [.1] * 3, heart_rate=220)
    assert pipeline.decision.rules == ()
    results = [pipeline.process_window(_window(index)) for index in range(3)]
    assert not any(result["intervene"] for result in results)


@pytest.mark.parametrize(
    "rr_label, score, raw_positive, entry_positive",
    [("AF", None, True, True), ("Unknown", .95, True, True),
     ("N", None, False, False), ("Unknown", .1, False, False),
     ("Unknown", None, None, None), ("Unknown", .7, True, False),
     ("Other", .1, False, False), ("N", .7, True, False)],
)
def test_or_uses_available_evidence_and_preserves_all_missing(rr_label, score, raw_positive, entry_positive):
    evidence, detection = build_af_detection(
        _window(), {"hr_bpm": 72}, rr_label, _model(score), mode="or", entry_score_threshold=.9,
    )
    assert detection["raw_positive"] is raw_positive
    assert detection["entry_positive"] is entry_positive
    assert evidence["rhythm_available"] is (raw_positive is not None)


@pytest.mark.parametrize(
    "rr_labels, scores",
    [(["Unknown"] * 8, [.95] * 3 + [.1] * 2 + [.95] * 3),
     (["AF"] * 3 + ["N"] * 2 + ["AF"] * 3, [None] * 8)],
)
def test_or_available_branch_confirms_recovers_and_notifies_again(monkeypatch, rr_labels, scores):
    pipeline = _pipeline(monkeypatch, "or", rr_labels, scores)
    results = [pipeline.process_window(_window(index)) for index in range(8)]
    assert [index for index, result in enumerate(results) if result["intervene"]] == [2, 7]
    assert results[2]["af_screening_layer"]["entry_duration_s"] == 30
    assert results[3]["alert_event_ids"] == {"af": 1}
    assert results[3]["af_screening_layer"]["negative_duration_s"] == 10
    assert results[4]["af_screening_layer"]["negative_duration_s"] == 20
    assert not results[4]["af_screening_layer"]["confirmed"]
    assert results[4]["alert_event_ids"] == {}
    assert results[7]["alert_event_ids"] == {"af": 2}


def test_or_both_missing_interrupt_confirmation_without_recovering_identity(monkeypatch):
    labels = ["AF"] * 2 + ["Unknown"] * 2 + ["AF"] * 3 + ["Unknown"] * 2 + ["AF"] * 3
    pipeline = _pipeline(monkeypatch, "or", labels, [None] * len(labels))
    results = [pipeline.process_window(_window(index)) for index in range(len(labels))]
    assert [index for index, result in enumerate(results) if result["intervene"]] == [6]
    for index in (2, 3, 7, 8):
        assert results[index]["af_detection_layer"]["raw_positive"] is None
        assert results[index]["af_screening_layer"]["status"] == "input_unavailable"
        assert results[index]["af_screening_layer"]["entry_duration_s"] == 0
        assert results[index]["af_screening_layer"]["negative_duration_s"] == 0
    assert results[7]["alert_event_ids"] == results[8]["alert_event_ids"] == {"af": 1}
    assert results[11]["emission_reason"] == "same_event_suppressed"


@pytest.mark.parametrize(
    "mode, rr_label, score, expected",
    [("rr", "N", .99, False), ("rr", "Unknown", .99, None),
     ("ecgfounder", "AF", .1, False), ("ecgfounder", "AF", None, None)],
)
def test_single_detector_modes_do_not_use_the_other_branch(mode, rr_label, score, expected):
    _, detection = build_af_detection(
        _window(), {"hr_bpm": 72}, rr_label, _model(score), mode=mode, entry_score_threshold=.9,
    )
    assert detection["raw_positive"] is expected
    assert detection["entry_positive"] is expected


def test_unknown_interrupts_confirmation_but_does_not_reopen_notified_identity(monkeypatch):
    labels = ["AF"] * 3 + ["Unknown"] + ["AF"] * 3 + ["N"] * 2 + ["AF"] * 3
    pipeline = _pipeline(monkeypatch, "rr", labels, [])
    results = [pipeline.process_window(_window(index)) for index in range(len(labels))]
    assert [index for index, result in enumerate(results) if result["intervene"]] == [2, 11]
    assert results[3]["alert_event_ids"] == {"af": 1}
    assert results[3]["af_screening_layer"]["status"] == "input_unavailable"
    assert results[6]["emission_reason"] == "same_event_suppressed"
    assert results[8]["alert_event_ids"] == {}


def test_clock_gap_restarts_confirmation_without_using_gt(monkeypatch):
    pipeline = _pipeline(monkeypatch, "rr", ["AF"] * 4, [])
    results = [pipeline.process_window(_window(index)) for index in (0, 2, 3, 4)]
    assert results[1]["window_evidence"]["continuity_interrupted"]
    assert [result["window_index"] for result in results if result["intervene"]] == [4]


def test_llm_cannot_bypass_entry_or_introduce_non_af_alerts(monkeypatch):
    class Judge:
        enabled = True

        def evaluate(self, state):
            return JudgeDecision(intervene=True, urgency=Urgency.HIGH, event_types=["af", "tachycardia"])

    pipeline = _pipeline(monkeypatch, "or", ["N"] * 3, [.95] * 3, judge=Judge(), heart_rate=220)
    results = [pipeline.process_window(_window(index)) for index in range(3)]
    assert not results[0]["intervene"] and not results[1]["intervene"]
    assert results[2]["notified_event_types"] == ["af"]
    assert results[2]["event_urgencies"] == {"af": "high"}


@pytest.mark.parametrize("rr_labels,scores", [
    (["AF"] * 3 + ["N"] * 3, [None] * 3 + [.95, .96, .7]),
    (["AF"] * 6, [None] * 3 + [.1, .11, .95]),
])
def test_detector_evidence_changes_refresh_judge_but_score_jitter_caches(monkeypatch, rr_labels, scores):
    calls = []

    class Judge:
        enabled = True

        def evaluate(self, state):
            calls.append(state["window_evidence"]["af_detection_layer"].copy())
            return JudgeDecision.no_alert()

    pipeline = _pipeline(monkeypatch, "or", rr_labels, scores, judge=Judge())
    results = [pipeline.process_window(_window(index)) for index in range(6)]
    assert all(result["rhythm_class"] == "AF" for result in results)
    assert [result["judge_invoked"] for result in results] == [True, False, True, True, False, True]
    assert len(calls) == 4
    assert calls[-2] == results[3]["af_detection_layer"]
    assert calls[-1] == results[5]["af_detection_layer"]


@pytest.mark.parametrize("mode", ["ecgfounder", "or"])
@pytest.mark.parametrize("threshold,score,raw,entry", [
    (.4, .4, False, False), (.5, .5, False, False), (0, .2, False, False),
    (.4, .6, True, True), (.8, .7, True, False), (.8, .8, True, True),
])
def test_model_entry_requires_raw_positive_for_configurable_threshold(mode, threshold, score, raw, entry):
    _, detection = build_af_detection(
        _window(), {"hr_bpm": 72}, "N", _model(score), mode=mode, entry_score_threshold=threshold,
    )
    assert detection["raw_positive"] is raw
    assert detection["entry_positive"] is entry
    assert detection["ecg_entry_positive"] is entry


def test_rr_only_vitals_failure_produces_unknown_instead_of_aborting():
    def fail(*args, **kwargs):
        raise ValueError("unavailable peaks")

    pipeline = ProactivePipeline(
        af_detection_mode="rr", af_confirmation_seconds=30, notification_recovery_seconds=20,
        af_entry_score_threshold=.9, signal_processor=SimpleNamespace(extract_vitals=fail), llm_judge=_Judge(),
    )
    result = pipeline.process_window(_window())
    assert result["rhythm_class"] == "Unknown"
    assert result["af_detection_layer"]["raw_positive"] is None
    assert not result["intervene"]


def test_invalid_waveform_cannot_be_overridden_by_detector_labels():
    window = _window()
    window.signal[:] = np.nan
    evidence, detection = build_af_detection(
        window, {"hr_bpm": 72}, "AF", _model(.99), mode="or", entry_score_threshold=.9,
    )
    assert detection["raw_positive"] is None
    assert not evidence["hr_available"]


def test_rr_only_rejects_accidental_model_provider():
    with pytest.raises(ValueError, match="must not use"):
        ProactivePipeline(af_detection_mode="rr", evidence_provider=lambda window: _model(.95),
                          af_confirmation_seconds=30, af_entry_score_threshold=.9)
