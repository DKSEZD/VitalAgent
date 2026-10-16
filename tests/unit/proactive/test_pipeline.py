from __future__ import annotations

from typing import Iterable

import numpy as np

from agent.data.streaming import ECGWindow
from agent.proactive.intervention_decision import InterventionResult, Urgency, InterventionDecisionOutcome
from agent.proactive.llm_judge import CitedSection, JudgeDecision
from agent.proactive.pipeline import ProactivePipeline


def _make_window(window_index: int = 0, fs: int = 250) -> ECGWindow:
    signal = np.zeros(fs * 10, dtype=float)
    return ECGWindow(
        signal=signal,
        fs=fs,
        patient_id="00012",
        segment_id="03",
        window_index=window_index,
        start_sample=window_index * len(signal),
        end_sample=(window_index + 1) * len(signal),
        n_samples=len(signal),
        stream_offset_s=float(window_index * 10),
    )


class _DummyVitals:
    def __init__(
        self,
        hr_bpm: float = 72.0,
        rr_intervals_ms: list[float] | None = None,
        sdnn_ms: float = 60.0,
        rmssd_ms: float = 12.0,
    ) -> None:
        self._payload = {
            "hr_bpm": hr_bpm,
            "rr_intervals_ms": rr_intervals_ms or [820.0, 830.0, 840.0, 835.0, 825.0],
            "sdnn_ms": sdnn_ms,
            "rmssd_ms": rmssd_ms,
        }

    def to_dict(self) -> dict[str, float | list[float]]:
        return dict(self._payload)


def _install_vitals_stub(pipeline: ProactivePipeline, vitals: _DummyVitals | None = None) -> None:
    payload = vitals or _DummyVitals()
    pipeline.signal_processor.extract_vitals = lambda *args, **kwargs: payload  # type: ignore[method-assign]


def _install_decision_sequence(
    pipeline: ProactivePipeline,
    results: Iterable[InterventionResult],
) -> None:
    sequence = iter(results)
    pipeline.decision.rule_judge.evaluate = lambda state, embedding_zscore=0.0: next(sequence)  # type: ignore[method-assign]


def test_pipeline_process_window_passes_window_sampling_rate() -> None:
    pipeline = ProactivePipeline()
    captured: dict[str, int] = {}

    def fake_extract_vitals(signal, lead_index=0, fs=None):
        captured["fs"] = fs
        return _DummyVitals(sdnn_ms=10.0)

    pipeline.signal_processor.extract_vitals = fake_extract_vitals  # type: ignore[method-assign]
    _install_decision_sequence(
        pipeline,
        [
            InterventionResult(
                intervene=False,
                urgency=Urgency.NONE,
                reason="No intervention rules triggered.",
                triggered_rules=[],
            )
        ],
    )

    result = pipeline.process_window(_make_window(fs=500))

    assert captured["fs"] == 500
    assert result["intervene"] is False
    assert result["condition_active"] is False


def test_pipeline_import_and_process_window_shape() -> None:
    pipeline = ProactivePipeline()
    _install_vitals_stub(pipeline, _DummyVitals(hr_bpm=75.0, sdnn_ms=55.0, rmssd_ms=14.0))
    _install_decision_sequence(
        pipeline,
        [
            InterventionResult(
                intervene=True,
                urgency=Urgency.CRITICAL,
                reason="Critical bradycardia threshold crossed",
                triggered_rules=["extreme_bradycardia"],
            )
        ],
    )

    result = pipeline.process_window(_make_window())

    assert result["intervene"] is True
    assert result["condition_active"] is True
    assert result["urgency"] == "critical"
    assert result["segment_id"] == "03"
    assert result["modality"] == "ecg"
    assert result["rule_layer"]["triggered_rules"] == ["extreme_bradycardia"]
    assert result["judge_layer"]["intervene"] is False


def test_process_window_deduplicates_identical_active_alerts() -> None:
    pipeline = ProactivePipeline()
    _install_vitals_stub(pipeline)
    _install_decision_sequence(
        pipeline,
        [
            InterventionResult(True, Urgency.CRITICAL, "first", ["extreme_bradycardia"]),
            InterventionResult(True, Urgency.CRITICAL, "repeat", ["extreme_bradycardia"]),
        ],
    )

    first = pipeline.process_window(_make_window(0))
    second = pipeline.process_window(_make_window(1))

    assert first["intervene"] is True
    assert first["condition_active"] is True
    assert second["intervene"] is False
    assert second["condition_active"] is True
    assert pipeline.tracker.medium_window.anomaly_count == 1


def test_process_window_reemits_after_recovery_and_recurrence() -> None:
    pipeline = ProactivePipeline()
    _install_vitals_stub(pipeline)
    _install_decision_sequence(
        pipeline,
        [
            InterventionResult(True, Urgency.CRITICAL, "active", ["extreme_bradycardia"]),
            InterventionResult(False, Urgency.NONE, "", []),
            InterventionResult(True, Urgency.CRITICAL, "active-again", ["extreme_bradycardia"]),
        ],
    )

    first = pipeline.process_window(_make_window(0))
    recovered = pipeline.process_window(_make_window(1))
    recurrent = pipeline.process_window(_make_window(2))

    assert first["intervene"] is True
    assert recovered["intervene"] is False
    assert recovered["condition_active"] is False
    assert recurrent["intervene"] is True
    assert pipeline.tracker.medium_window.anomaly_count == 2


def test_process_window_reemits_when_triggered_rules_change() -> None:
    pipeline = ProactivePipeline()
    _install_vitals_stub(pipeline)
    _install_decision_sequence(
        pipeline,
        [
            InterventionResult(True, Urgency.CRITICAL, "rule-a", ["extreme_bradycardia"]),
            InterventionResult(True, Urgency.MEDIUM, "rule-b", ["sustained_tachycardia"]),
        ],
    )

    first = pipeline.process_window(_make_window(0))
    second = pipeline.process_window(_make_window(1))

    assert first["intervene"] is True
    assert second["intervene"] is True
    assert pipeline.tracker.medium_window.anomaly_count == 2


def test_process_window_reemits_on_urgency_escalation() -> None:
    pipeline = ProactivePipeline()
    _install_vitals_stub(pipeline)
    _install_decision_sequence(
        pipeline,
        [
            InterventionResult(True, Urgency.MEDIUM, "medium", ["sustained_tachycardia"]),
            InterventionResult(True, Urgency.CRITICAL, "critical", ["sustained_tachycardia"]),
        ],
    )

    first = pipeline.process_window(_make_window(0))
    second = pipeline.process_window(_make_window(1))

    assert first["intervene"] is True
    assert second["intervene"] is True
    assert second["urgency"] == "critical"


def _typed_alert(events, urgency=Urgency.MEDIUM, citations=None):
    return InterventionResult(True, urgency, "test", citations or [], events)


def test_same_af_event_ignores_citations_and_keeps_notification_id():
    pipeline = ProactivePipeline()
    first = _typed_alert({"af": Urgency.MEDIUM}, citations=["llm:af-2023.definition"])
    second = _typed_alert({"af": Urgency.MEDIUM}, citations=["llm:af-2023.rate-control-targets"])
    assert pipeline._should_emit_intervention(first)
    event_id = pipeline._open_alert_events["af"].event_id
    assert not pipeline._should_emit_intervention(second)
    assert pipeline._open_alert_events["af"].event_id == event_id
    assert pipeline._emission_reason == "same_event_suppressed"


def test_downgrade_and_return_to_notified_peak_do_not_renotify():
    pipeline = ProactivePipeline()
    emitted = [pipeline._should_emit_intervention(_typed_alert({"af": u}, u))
               for u in [Urgency.MEDIUM, Urgency.LOW, Urgency.MEDIUM, Urgency.HIGH]]
    assert emitted == [True, False, False, True]
    assert pipeline._open_alert_events["af"].event_id == 1


def test_extreme_and_sustained_tachycardia_share_notification_identity():
    pipeline = ProactivePipeline()
    assert pipeline._should_emit_intervention(InterventionResult(True, Urgency.CRITICAL, "extreme", ["extreme_tachycardia"]))
    assert not pipeline._should_emit_intervention(InterventionResult(True, Urgency.MEDIUM, "sustained", ["sustained_tachycardia"]))
    assert set(pipeline._open_alert_events) == {"tachycardia"}


def test_new_type_and_type_specific_escalation_are_not_masked_by_other_event():
    pipeline = ProactivePipeline()
    assert pipeline._should_emit_intervention(_typed_alert({"tachycardia": Urgency.CRITICAL}, Urgency.CRITICAL))
    tachy_id = pipeline._open_alert_events["tachycardia"].event_id
    assert pipeline._should_emit_intervention(_typed_alert({"tachycardia": Urgency.CRITICAL, "af": Urgency.LOW}, Urgency.CRITICAL))
    assert pipeline._notified_event_types == ["af"]
    af_id = pipeline._open_alert_events["af"].event_id
    assert pipeline._open_alert_events["tachycardia"].event_id == tachy_id
    # Global urgency decreases, but AF itself genuinely escalates from low to medium.
    assert pipeline._should_emit_intervention(_typed_alert({"af": Urgency.MEDIUM}))
    assert pipeline._notified_event_types == ["af"]
    assert pipeline._open_alert_events["af"].event_id == af_id


def test_af_can_recur_while_tachycardia_stays_active():
    pipeline = ProactivePipeline()
    both = _typed_alert({"tachycardia": Urgency.MEDIUM, "af": Urgency.LOW})
    assert pipeline._should_emit_intervention(both)
    first_af = pipeline._open_alert_events["af"].event_id
    assert not pipeline._should_emit_intervention(_typed_alert({"tachycardia": Urgency.MEDIUM}))
    assert pipeline._should_emit_intervention(both)
    assert pipeline._notified_event_types == ["af"]
    assert pipeline._open_alert_events["af"].event_id != first_af


def test_judge_failure_preserves_identity_but_valid_recovery_closes_it():
    pipeline = ProactivePipeline()
    af = _typed_alert({"af": Urgency.MEDIUM})
    assert pipeline._should_emit_intervention(af)
    event_id = pipeline._open_alert_events["af"].event_id
    assert not pipeline._should_emit_intervention(InterventionResult(), judgement_valid=False)
    assert pipeline._emission_reason == "judge_unavailable"
    assert not pipeline._should_emit_intervention(af)
    assert pipeline._open_alert_events["af"].event_id == event_id
    assert not pipeline._should_emit_intervention(InterventionResult())
    assert pipeline._open_alert_events == {}
    assert pipeline._should_emit_intervention(af)
    assert pipeline._open_alert_events["af"].event_id != event_id


def test_process_window_records_notification_types_ids_and_suppression(monkeypatch):
    pipeline = ProactivePipeline()
    _install_vitals_stub(pipeline)
    outcomes = []
    for section in ["definition", "rate-control-targets"]:
        judge = JudgeDecision(intervene=True, urgency=Urgency.MEDIUM, event_types=["af"],
                              cited_sections=[CitedSection("af-2023", section)])
        outcomes.append(InterventionDecisionOutcome(judge.to_intervention_result(), InterventionResult(), judge))
    sequence = iter(outcomes)
    monkeypatch.setattr(pipeline.decision, "evaluate", lambda state: next(sequence))
    first = pipeline.process_window(_make_window(0))
    second = pipeline.process_window(_make_window(1))
    assert first["intervene"] and not second["intervene"]
    assert first["alert_event_ids"] == second["alert_event_ids"] == {"af": 1}
    assert first["notified_event_types"] == ["af"] and second["notified_event_types"] == []
    assert first["triggered_rules"] != second["triggered_rules"]
    assert second["emission_reason"] == "same_event_suppressed"


def test_run_on_windows_appends_hourly_and_final_snapshots() -> None:
    pipeline = ProactivePipeline()
    snapshot_calls: list[int] = []

    pipeline.process_window = lambda window: {  # type: ignore[method-assign]
        "intervene": False,
        "condition_active": False,
        "urgency": "none",
        "reason": "",
        "triggered_rules": [],
        "vitals": {},
        "embedding_zscore": 0.0,
        "window_index": window.window_index,
        "patient_id": window.patient_id,
        "segment_id": window.segment_id,
        "stream_offset_s": window.stream_offset_s,
    }
    pipeline.tracker.append_daily_snapshot = lambda: snapshot_calls.append(len(snapshot_calls) + 1)  # type: ignore[method-assign]

    results = pipeline.run_on_windows(_make_window(i) for i in range(361))

    assert len(results) == 361
    assert snapshot_calls == [1, 2]


def _evidence(rhythm="AF", hr_available=True, rhythm_available=True):
    return {"hr_available": hr_available, "rhythm_available": rhythm_available, "rhythm_class": rhythm}


def test_candidate_confirmation_gap_and_recovery_keep_independent_identity(monkeypatch):
    evidence = [_evidence()] * 3 + [_evidence("Unknown", False, False)] + [_evidence()] * 3 + [_evidence("NonAF")] * 2 + [_evidence()] * 3
    source = iter(evidence)
    pipeline = ProactivePipeline(evidence_provider=lambda window: next(source),
                                 af_confirmation_seconds=30, notification_recovery_seconds=20)
    _install_vitals_stub(pipeline)
    def decision(state):
        available = state["short"]["rhythm_available"]
        judge = (JudgeDecision(intervene=True, urgency=Urgency.LOW, event_types=["af"])
                 if available and state["short"]["rhythm_class"] == "AF" else
                 JudgeDecision.no_alert() if available else JudgeDecision.failed("input_unavailable"))
        return InterventionDecisionOutcome(judge.to_intervention_result(), InterventionResult(), judge)
    monkeypatch.setattr(pipeline.decision, "evaluate", decision)
    results = [pipeline.process_window(_make_window(i)) for i in range(len(evidence))]
    assert [r["window_index"] for r in results if r["intervene"]] == [2, 11]
    assert results[3]["alert_event_ids"] == {"af": 1}
    assert results[4]["af_confirmation_pending"]
    assert results[6]["alert_event_ids"] == {"af": 1}
    assert results[7]["alert_event_ids"] == {"af": 1}
    assert results[8]["alert_event_ids"] == {}
    assert results[11]["alert_event_ids"] == {"af": 2}
    assert results[2]["window_available_at_s"] == 30


def test_candidate_unavailable_vitals_cannot_fire_real_hr_rule_or_judge():
    class Judge:
        enabled = True
        def evaluate(self, state):
            raise AssertionError("Rejected input must not enter judge")
    pipeline = ProactivePipeline(llm_judge=Judge(), evidence_provider=lambda w: _evidence("Unknown", False, False))
    _install_vitals_stub(pipeline, _DummyVitals(hr_bpm=12))
    result = pipeline.process_window(_make_window())
    assert result["vitals"]["hr_bpm"] == 12
    assert pipeline.tracker.short_window.hr_bpm is None
    assert not result["intervene"]
    assert result["judge_layer"]["error_type"] == "input_unavailable"
    assert result["judge_layer"]["attempt_count"] == 0
    assert pipeline.decision._failure_cooldown_windows == 0
    assert result["emission_reason"] == "input_unavailable"


def test_confirmation_does_not_suppress_other_valid_notification_types(monkeypatch):
    pipeline = ProactivePipeline(evidence_provider=lambda w: _evidence(), af_confirmation_seconds=30)
    _install_vitals_stub(pipeline)
    alert = _typed_alert({"af": Urgency.MEDIUM, "bradycardia": Urgency.CRITICAL})
    monkeypatch.setattr(pipeline.decision, "evaluate", lambda state: InterventionDecisionOutcome(alert, alert, JudgeDecision.no_alert()))
    result = pipeline.process_window(_make_window())
    assert result["condition_active"] and result["intervene"]
    assert result["notified_event_types"] == ["bradycardia"]
    assert result["urgency"] == "critical"


def test_candidate_clock_gap_resets_duration_and_cache_but_preserves_identity(monkeypatch):
    pipeline = ProactivePipeline(evidence_provider=lambda w: _evidence(),
                                 af_confirmation_seconds=30, notification_recovery_seconds=20)
    _install_vitals_stub(pipeline)
    af = _typed_alert({"af": Urgency.LOW})
    monkeypatch.setattr(pipeline.decision, "evaluate", lambda state: InterventionDecisionOutcome(af, InterventionResult(), JudgeDecision.no_alert()))
    for i in range(3):
        pipeline.process_window(_make_window(i))
    identity = pipeline._open_alert_events["af"].event_id
    pipeline.decision._judge_cache = JudgeDecision.no_alert()
    result = pipeline.process_window(_make_window(4))  # window 3 absent
    assert result["window_evidence"]["continuity_interrupted"]
    assert pipeline.tracker.short_window.af_episode_duration_s == 10
    assert pipeline.tracker.short_window.tachycardia_sample_count == 1
    assert not result["intervene"]
    assert pipeline._open_alert_events["af"].event_id == identity
    assert pipeline.decision._judge_cache is None


def test_candidate_peak_failure_keeps_independent_af_evidence():
    pipeline = ProactivePipeline(evidence_provider=lambda w: _evidence())
    def failed_vitals(*args, **kwargs):
        raise ValueError("peak extraction failed")
    pipeline.signal_processor.extract_vitals = failed_vitals
    result = pipeline.process_window(_make_window())
    short = pipeline.tracker.get_current_state()["short"]
    assert short["hr_available"] is False
    assert short["rhythm_available"] is True
    assert short["af_episode_duration_s"] == 10
    assert result["vitals"] == {}


def test_model_unavailable_does_not_disable_valid_hr_rule():
    pipeline = ProactivePipeline(evidence_provider=lambda w: _evidence("Unknown", True, True))
    _install_vitals_stub(pipeline, _DummyVitals(hr_bpm=25))
    result = pipeline.process_window(_make_window())
    assert result["intervene"]
    assert result["notified_event_types"] == ["bradycardia"]
    assert pipeline.tracker.short_window.af_episode_duration_s is None
    assert pipeline.tracker.short_window.rhythm_available is False


def _scored_evidence(score, *, available=True):
    return {**_evidence("AF" if score > .5 else "NonAF", rhythm_available=available),
            "model": {"valid": available, "af_score": score, "afl_score": .01}}


def test_fixed_screening_normal_hr_weak_entry_and_confirmed_support():
    source = iter(map(_scored_evidence, [.95, .7, .95, .95, .95, .6, .1, .6, .1, .1, .95, .95, .95]))
    pipeline = ProactivePipeline(evidence_provider=lambda w: next(source), af_confirmation_seconds=30,
                                 notification_recovery_seconds=20, af_entry_score_threshold=.9)
    _install_vitals_stub(pipeline)
    results = [pipeline.process_window(_make_window(i)) for i in range(13)]
    assert [r["window_index"] for r in results if r["intervene"]] == [4, 12]
    assert not results[1]["af_screening_layer"]["confirmed"]
    assert results[5]["af_screening_layer"]["intervene"]
    assert not results[6]["condition_active"] and results[6]["alert_event_ids"] == {"af": 1}
    assert results[7]["condition_active"] and results[7]["alert_event_ids"] == {"af": 1}
    assert results[9]["alert_event_ids"] == {}
    assert all(not r["rule_layer"]["intervene"] for r in results)


def test_fixed_screening_gap_or_missing_clears_entry_without_reopening_identity():
    source = iter([_scored_evidence(.95)]*3 + [_scored_evidence(.95, available=False)] + [_scored_evidence(.95)]*6)
    pipeline = ProactivePipeline(evidence_provider=lambda w: next(source), af_confirmation_seconds=30,
                                 notification_recovery_seconds=20, af_entry_score_threshold=.9)
    _install_vitals_stub(pipeline)
    indices = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10]
    results = [pipeline.process_window(_make_window(i)) for i in indices]
    assert [r["window_index"] for r in results if r["intervene"]] == [2]
    assert results[3]["af_screening_layer"]["status"] == "input_unavailable"
    assert results[6]["af_screening_layer"]["intervene"]
    assert results[7]["window_evidence"]["continuity_interrupted"]
    assert not results[7]["af_screening_layer"]["confirmed"]
    assert results[9]["af_screening_layer"]["intervene"]
    assert all(r["alert_event_ids"] == {"af": 1} for r in results[2:])


def test_fixed_screening_is_independent_of_llm_failure():
    class Judge:
        enabled = False
        def evaluate(self, state):
            return JudgeDecision.failed("provider_unavailable")
    pipeline = ProactivePipeline(llm_judge=Judge(), evidence_provider=lambda w: _scored_evidence(.95),
                                 af_confirmation_seconds=30, notification_recovery_seconds=20,
                                 af_entry_score_threshold=.9)
    _install_vitals_stub(pipeline)
    results = [pipeline.process_window(_make_window(i)) for i in range(3)]
    assert results[-1]["notified_event_types"] == ["af"]
    assert results[-1]["judge_layer"]["valid"] is False


def test_fixed_entry_filters_early_llm_af_but_keeps_hr_and_allows_escalation():
    class Judge:
        enabled = True
        def evaluate(self, state):
            return JudgeDecision(intervene=True, urgency=Urgency.MEDIUM, event_types=["af"])
    source = iter(map(_scored_evidence, [.95, .7, .95, .95, .95]))
    pipeline = ProactivePipeline(llm_judge=Judge(), evidence_provider=lambda w: next(source),
                                 af_confirmation_seconds=30, notification_recovery_seconds=20,
                                 af_entry_score_threshold=.9)
    _install_vitals_stub(pipeline, _DummyVitals(hr_bpm=25))
    results = [pipeline.process_window(_make_window(i)) for i in range(5)]
    assert results[0]["notified_event_types"] == ["bradycardia"]
    assert all("af" not in r["event_urgencies"] for r in results[:4])
    assert results[4]["notified_event_types"] == ["af"]
    assert results[4]["event_urgencies"]["af"] == "medium"
