"""
Tests for judge-invocation dedup in ProactivePipeline.

These tests verify that when the LLM judge is in LIVE mode, the
pipeline skips redundant judge calls across windows whose rule-layer
outcome has not changed. The tests also verify that:

  - STUB mode behaviour is unchanged (no caching, judge called every
    time it would have been called before).
  - The dedup cache is force-refreshed after a configured number of
    windows even if the rule outcome has not changed.
  - Changes to the rule outcome (triggered rules or urgency)
    invalidate the cache.
  - Critical physiological changes invalidate the cache while small
    numerical changes in the same evidence band retain it.
  - ``judge_layer_cached`` is surfaced in the per-window result dict.

These tests DO NOT touch a real LLM. They install a fake judge whose
``enabled`` property and ``evaluate`` method are both mocked.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from agent.data.streaming import ECGWindow
from agent.proactive.intervention_decision import (
    InterventionDecision,
    InterventionResult,
    Urgency,
    _JUDGE_FORCE_REFRESH_WINDOWS,
    _rule_outcome_signature,
)
from agent.proactive.llm_judge import JudgeDecision, ProactiveLLMJudge, _parse_judge_response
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


class _FakeVitals:
    """Minimal VitalParams replacement that vitals.to_dict() can serialise."""

    def __init__(self, hr_bpm: float | None = 75.0) -> None:
        self._hr = hr_bpm

    def to_dict(self) -> dict[str, Any]:
        return {
            "hr_bpm": self._hr,
            "rr_intervals_ms": [800.0] * 6 if self._hr is not None else None,
            "sdnn_ms": 50.0,
            "rmssd_ms": 15.0,
        }


def _install_vitals(pipeline: ProactivePipeline, hr_bpm: float | None = 75.0) -> None:
    vitals = _FakeVitals(hr_bpm=hr_bpm)
    pipeline.signal_processor.extract_vitals = lambda *a, **kw: vitals  # type: ignore[method-assign]


def _install_rule_layer_noop(pipeline: ProactivePipeline) -> None:
    pipeline.decision.rule_judge.evaluate = lambda state, embedding_zscore=0.0: InterventionResult(  # type: ignore[method-assign]
        intervene=False,
        urgency=Urgency.NONE,
        reason="",
        triggered_rules=[],
    )


def _install_rule_layer_sequence(
    pipeline: ProactivePipeline,
    results: list[InterventionResult],
) -> None:
    sequence = iter(results)
    pipeline.decision.rule_judge.evaluate = lambda state, embedding_zscore=0.0: next(sequence)  # type: ignore[method-assign]


def _install_live_fake_judge(
    pipeline: ProactivePipeline,
    responses: list[JudgeDecision] | None = None,
) -> MagicMock:
    fake_judge = MagicMock()
    fake_judge.enabled = True

    if responses is None:
        responses = [JudgeDecision.no_alert()]
    fake_judge.evaluate.side_effect = lambda state, patient_context=None: (
        responses[min(fake_judge.evaluate.call_count - 1, len(responses) - 1)]
    )
    pipeline.decision.llm_judge = fake_judge
    return fake_judge


def _stub_state_on_tracker(
    pipeline: ProactivePipeline,
    hr_bpm: float | None,
    tachy_ratio: float | None = None,
    rhythm_class: str | None = None,
    rhythm_regular: bool | None = None,
) -> None:
    def _state() -> dict[str, Any]:
        return {
            "short": {
                "hr_bpm": hr_bpm,
                "rhythm_class": rhythm_class,
                "rhythm_regular": rhythm_regular,
                "tachycardia_ratio_5min": tachy_ratio,
                "tachycardia_sample_count": 30 if tachy_ratio is not None else 0,
            },
            "medium": {},
            "long": {},
            "embedding": {"latest_zscore": 0.0},
        }

    pipeline.tracker.get_current_state = _state  # type: ignore[method-assign]


def test_rule_outcome_signature_for_no_alert_is_empty_rule_set_and_none_urgency() -> None:
    result = InterventionResult(
        intervene=False,
        urgency=Urgency.NONE,
        reason="",
        triggered_rules=[],
    )

    assert _rule_outcome_signature(result) == (frozenset(), Urgency.NONE)


def test_rule_outcome_signature_ignores_trigger_order_but_keeps_urgency() -> None:
    result_a = InterventionResult(
        intervene=True,
        urgency=Urgency.CRITICAL,
        reason="",
        triggered_rules=["extreme_bradycardia", "sustained_tachycardia"],
    )
    result_b = InterventionResult(
        intervene=True,
        urgency=Urgency.CRITICAL,
        reason="",
        triggered_rules=["sustained_tachycardia", "extreme_bradycardia"],
    )
    result_c = InterventionResult(
        intervene=True,
        urgency=Urgency.HIGH,
        reason="",
        triggered_rules=["extreme_bradycardia", "sustained_tachycardia"],
    )

    assert _rule_outcome_signature(result_a) == _rule_outcome_signature(result_b)
    assert _rule_outcome_signature(result_a) != _rule_outcome_signature(result_c)


def test_stub_mode_always_calls_judge_and_never_sets_cached() -> None:
    pipeline = ProactivePipeline()
    _install_vitals(pipeline, hr_bpm=135.0)
    _install_rule_layer_noop(pipeline)

    fake_judge = MagicMock()
    fake_judge.enabled = False
    fake_judge.evaluate.return_value = JudgeDecision.no_alert()
    pipeline.decision.llm_judge = fake_judge

    for i in range(5):
        result = pipeline.process_window(_make_window(i))
        assert result["judge_layer_cached"] is False

    assert fake_judge.evaluate.call_count == 5
    assert pipeline.decision._judge_cache is None
    assert pipeline.decision._last_judge_signature is None


def test_live_mode_caches_when_rule_outcome_is_unchanged() -> None:
    pipeline = ProactivePipeline()
    _install_vitals(pipeline, hr_bpm=135.0)
    _install_rule_layer_noop(pipeline)
    _stub_state_on_tracker(
        pipeline,
        hr_bpm=135.0,
        tachy_ratio=0.6,
        rhythm_class="N",
        rhythm_regular=True,
    )
    fake_judge = _install_live_fake_judge(pipeline)

    r0 = pipeline.process_window(_make_window(0))
    r1 = pipeline.process_window(_make_window(1))
    r2 = pipeline.process_window(_make_window(2))

    assert fake_judge.evaluate.call_count == 1
    assert r0["judge_layer_cached"] is False
    assert r1["judge_layer_cached"] is True
    assert r2["judge_layer_cached"] is True


def test_live_mode_keeps_cache_for_numeric_changes_in_same_evidence_band() -> None:
    pipeline = ProactivePipeline()
    _install_vitals(pipeline, hr_bpm=135.0)
    _install_rule_layer_noop(pipeline)
    fake_judge = _install_live_fake_judge(pipeline)

    _stub_state_on_tracker(
        pipeline,
        hr_bpm=135.0,
        tachy_ratio=0.6,
        rhythm_class="N",
        rhythm_regular=True,
    )
    pipeline.process_window(_make_window(0))

    _stub_state_on_tracker(
        pipeline,
        hr_bpm=152.0,
        tachy_ratio=0.7,
        rhythm_class="N",
        rhythm_regular=True,
    )
    r1 = pipeline.process_window(_make_window(1))

    assert fake_judge.evaluate.call_count == 1
    assert r1["judge_layer_cached"] is True


def _af_state(hr=93.3, duration=20.0):
    return {
        "short": {"hr_bpm": hr, "rhythm_class": "AF", "rhythm_regular": False,
                  "af_episode_duration_s": duration, "tachycardia_ratio_5min": 0.0},
        "window_meta": {"window_duration_s": 10},
    }


def test_input_rejection_clears_verdict_without_provider_failure_cooldown():
    judge = MagicMock(enabled=True)
    judge.evaluate.return_value = JudgeDecision(intervene=True, urgency=Urgency.LOW, event_types=["af"])
    decision = InterventionDecision(llm_judge=judge)
    positive = _af_state(duration=30)
    positive["short"].update(hr_available=True, rhythm_available=True)
    assert decision.evaluate(positive).final_result.intervene
    assert decision.evaluate(positive).judge_cached
    rejected = _af_state(hr=12, duration=80)
    rejected["short"].update(hr_available=False, rhythm_available=False, tachycardia_ratio_5min=.95, tachycardia_sample_count=30)
    outcome = decision.evaluate(rejected)
    assert not outcome.final_result.intervene
    assert outcome.judge_decision.error_type == "input_unavailable"
    assert not outcome.judge_invoked
    assert decision._judge_cache is None
    assert decision._failure_cooldown_windows == 0
    assert rejected["short"]["hr_bpm"] == 12
    assert decision.evaluate(positive).judge_invoked
    assert judge.evaluate.call_count == 2


def test_availability_change_refreshes_cache_and_payload_masks_stale_values():
    from agent.proactive.llm_judge import _build_user_message
    import json

    judge = MagicMock(enabled=True)
    judge.evaluate.return_value = JudgeDecision.no_alert()
    decision = InterventionDecision(llm_judge=judge)
    first = _af_state(duration=30)
    first["short"].update(hr_available=True, rhythm_available=True)
    decision.evaluate(first)
    second = _af_state(hr=12, duration=40)
    second["short"].update(hr_available=False, rhythm_available=True)
    assert decision.evaluate(second).judge_invoked
    message = _build_user_message(second, {})
    payload = json.loads(message[message.index("{"):])
    assert payload["short_window"]["hr_bpm"] is None
    assert payload["short_window"]["rhythm_class"] == "AF"


def test_input_rejection_does_not_clear_an_existing_provider_cooldown():
    judge = MagicMock(enabled=True)
    judge.evaluate.return_value = JudgeDecision.failed("provider_timeout")
    decision = InterventionDecision(llm_judge=judge)
    healthy = _af_state(duration=30)
    healthy["short"].update(hr_available=True, rhythm_available=True)
    assert decision.evaluate(healthy).judge_decision.error_type == "provider_timeout"
    budget = decision._failure_cooldown_windows
    rejected = _af_state(duration=30)
    rejected["short"].update(hr_available=False, rhythm_available=False)
    assert decision.evaluate(rejected).judge_decision.error_type == "input_unavailable"
    assert decision._failure_cooldown_windows == budget
    assert decision.evaluate(healthy).judge_decision.error_type == "provider_timeout"
    assert judge.evaluate.call_count == 1


def test_normal_to_af_and_confirmation_boundary_refresh_without_changing_hr_rules(monkeypatch):
    calls = []
    judge = ProactiveLLMJudge(force_enabled=True)
    def verdict(state, context):
        calls.append(dict(state["short"]))
        if state["short"]["af_episode_duration_s"] >= 30:
            return JudgeDecision(intervene=True, urgency=Urgency.LOW)
        return JudgeDecision.no_alert()
    monkeypatch.setattr(judge, "_call_llm", verdict)
    decision = InterventionDecision(llm_judge=judge)
    normal = {"short": {"hr_bpm": 75, "rhythm_class": "N", "rhythm_regular": True,
                         "af_episode_duration_s": None, "tachycardia_ratio_5min": 0.0}}
    assert decision.evaluate(normal).final_result.intervene is False
    assert calls == []  # Gate closed; this is not an API judgment.
    first = decision.evaluate(_af_state())
    assert not first.judge_cached and len(calls) == 1
    assert decision.evaluate(_af_state(duration=25)).judge_cached
    confirmed = decision.evaluate(_af_state(duration=30))
    assert not confirmed.judge_cached and confirmed.final_result.intervene
    assert confirmed.rule_result.intervene is False
    assert decision.evaluate(_af_state(duration=70)).judge_cached
    assert len(calls) == 2
    # Gate was already eligible for AF, but the HR band change still matters.
    assert not decision.evaluate(_af_state(hr=156.5, duration=70)).judge_cached
    assert decision.evaluate(_af_state(hr=135.2, duration=80)).judge_cached
    assert len(calls) == 3
    resolved = decision.evaluate(normal)
    assert not resolved.judge_cached and not resolved.final_result.intervene
    assert len(calls) == 3  # Closed gate cannot carry a cached positive forward.


def test_tachycardia_gate_boundary_refreshes_and_stable_ratio_caches(monkeypatch):
    calls = []
    judge = ProactiveLLMJudge(force_enabled=True)
    monkeypatch.setattr(judge, "_call_llm", lambda *a: calls.append(True) or JudgeDecision.no_alert())
    decision = InterventionDecision(llm_judge=judge)
    state = {"short": {"hr_bpm": 75, "rhythm_class": "N", "rhythm_regular": True,
                        "tachycardia_ratio_5min": 0.49}}
    decision.evaluate(state)
    state["short"]["tachycardia_ratio_5min"] = 0.5
    assert not decision.evaluate(state).judge_cached
    state["short"]["tachycardia_ratio_5min"] = 0.6
    assert decision.evaluate(state).judge_cached
    assert len(calls) == 1


@pytest.mark.parametrize("raw", ["invalid JSON", "{}", '{"intervene": "false"}', '{"intervene": 1}', '{"intervene": true, "urgency": "invalid"}'])
def test_bad_response_is_unavailable_not_valid_negative(raw):
    decision = _parse_judge_response(raw=raw, token_usage={"total_tokens": 7}, tool_call_count=1)
    assert decision.valid is False
    assert decision.error_type in {"invalid_json", "invalid_fields"}
    assert not decision.intervene
    assert decision.token_usage == {"total_tokens": 7}


def test_unavailable_verdict_cannot_emit_an_alert_even_with_inconsistent_fields():
    decision = JudgeDecision(intervene=True, urgency=Urgency.CRITICAL, valid=False, error_type="invalid_fields")
    assert not decision.to_intervention_result().intervene


def test_parse_failure_retries_once_and_successful_negative_can_be_cached(monkeypatch):
    judge = ProactiveLLMJudge(force_enabled=True)
    replies = iter(["invalid JSON", '{"intervene": false, "urgency": "none"}'])
    calls = []
    def response(*args):
        calls.append(True)
        return _parse_judge_response(raw=next(replies), token_usage={"total_tokens": 7}, tool_call_count=0)
    monkeypatch.setattr(judge, "_call_llm", response)
    decision = InterventionDecision(llm_judge=judge)
    first = decision.evaluate(_af_state(duration=40))
    assert first.judge_decision.valid and first.judge_decision.attempt_count == 2
    assert first.judge_decision.token_usage["total_tokens"] == 14
    assert not first.judge_cached
    assert decision.evaluate(_af_state(duration=70)).judge_cached
    assert len(calls) == 2


def test_repeated_call_failure_has_bounded_backoff_and_never_caches_negative(monkeypatch):
    judge = ProactiveLLMJudge(force_enabled=True)
    calls = []
    def response(*args):
        calls.append(True)
        if len(calls) <= 2:
            raise TimeoutError("simulated failure")
        return JudgeDecision(intervene=True, urgency=Urgency.LOW)
    monkeypatch.setattr(judge, "_call_llm", response)
    decision = InterventionDecision(llm_judge=judge)
    first = decision.evaluate(_af_state())
    assert not first.judge_decision.valid and first.judge_decision.attempt_count == 2
    assert decision._judge_cache is None and decision._last_judge_signature is None
    for i in range(_JUDGE_FORCE_REFRESH_WINDOWS):
        # Changing physiology cannot cause a retry storm during a provider outage.
        result = decision.evaluate(_af_state(hr=75 if i % 2 else 120, duration=(i + 3) * 10))
        assert not result.judge_cached and not result.judge_invoked
        assert not result.judge_decision.valid and result.judge_decision.attempt_count == 0
    assert len(calls) == 2
    recovered = decision.evaluate(_af_state(duration=240))
    assert recovered.judge_invoked and recovered.judge_decision.valid
    assert recovered.final_result.intervene and len(calls) == 3


def test_failed_refresh_discards_old_positive_and_keeps_rule_layer_working(monkeypatch):
    judge = ProactiveLLMJudge(force_enabled=True)
    calls = []
    def response(*args):
        calls.append(True)
        return JudgeDecision(intervene=True, urgency=Urgency.LOW) if len(calls) == 1 else JudgeDecision.failed("invalid_json")
    monkeypatch.setattr(judge, "_call_llm", response)
    decision = InterventionDecision(llm_judge=judge)
    assert decision.evaluate(_af_state(duration=40)).final_result.intervene
    for _ in range(_JUDGE_FORCE_REFRESH_WINDOWS):
        assert decision.evaluate(_af_state(duration=70)).judge_cached
    failed = decision.evaluate(_af_state(duration=80))
    assert not failed.judge_decision.valid and not failed.final_result.intervene
    assert decision._judge_cache is None and len(calls) == 3
    critical = decision.evaluate(_af_state(hr=250, duration=90))
    assert not critical.judge_invoked
    assert critical.rule_result.intervene and critical.final_result.urgency is Urgency.CRITICAL
    assert len(calls) == 3


def test_closed_gate_does_not_cancel_provider_failure_cooldown(monkeypatch):
    judge = ProactiveLLMJudge(force_enabled=True)
    calls = []
    monkeypatch.setattr(judge, "_call_llm", lambda *a: calls.append(True) or JudgeDecision.failed("invalid_json"))
    decision = InterventionDecision(llm_judge=judge)
    decision.evaluate(_af_state())
    normal = {"short": {"hr_bpm": 75, "rhythm_class": "N", "rhythm_regular": True}}
    skipped = decision.evaluate(normal)
    assert skipped.judge_invoked and skipped.judge_decision.valid
    still_failed = decision.evaluate(_af_state(duration=40))
    assert not still_failed.judge_invoked and not still_failed.judge_decision.valid
    assert len(calls) == 2


def test_backoff_does_not_repeat_previous_failed_request_usage(monkeypatch):
    judge = ProactiveLLMJudge(force_enabled=True)
    monkeypatch.setattr(judge, "_call_llm", lambda *a: _parse_judge_response(
        raw="invalid JSON", token_usage={"total_tokens": 7}, tool_call_count=1,
    ))
    decision = InterventionDecision(llm_judge=judge)
    failed = decision.evaluate(_af_state()).judge_decision
    assert failed.token_usage["total_tokens"] == 14 and failed.tool_call_count == 2
    blocked = decision.evaluate(_af_state(duration=30)).judge_decision
    assert not blocked.valid and blocked.attempt_count == 0
    assert blocked.token_usage == {} and blocked.tool_call_count == 0


def test_parser_separates_notification_types_from_guideline_citations():
    raw = '{"intervene": true, "urgency": "medium", "event_types": ["AF", "af"], "cited_sections": [{"guideline_id": "svt-2015", "section_id": "tachycardia-definition"}]}'
    decision = _parse_judge_response(raw=raw, token_usage={}, tool_call_count=0)
    assert decision.valid and decision.event_types == ["af"]
    assert decision.to_intervention_result().event_urgencies == {"af": Urgency.MEDIUM}


@pytest.mark.parametrize("events", [None, [], "af", ["sleep"], ["llm:af-2023.definition"]])
def test_positive_response_requires_explicit_valid_notification_types(events):
    import json
    raw = json.dumps({"intervene": True, "urgency": "medium", "event_types": events})
    decision = _parse_judge_response(raw=raw, token_usage={}, tool_call_count=0)
    assert not decision.valid and decision.error_type == "invalid_fields"


def test_live_mode_reinvokes_when_triggered_rules_change() -> None:
    pipeline = ProactivePipeline()
    _install_vitals(pipeline, hr_bpm=95.0)
    _install_rule_layer_sequence(
        pipeline,
        [
            InterventionResult(True, Urgency.CRITICAL, "first", ["extreme_bradycardia"]),
            InterventionResult(True, Urgency.MEDIUM, "second", ["sustained_tachycardia"]),
        ],
    )
    fake_judge = _install_live_fake_judge(pipeline)

    pipeline.process_window(_make_window(0))
    r1 = pipeline.process_window(_make_window(1))

    assert fake_judge.evaluate.call_count == 2
    assert r1["judge_layer_cached"] is False


def test_live_mode_reinvokes_when_urgency_changes_for_same_rule_set() -> None:
    pipeline = ProactivePipeline()
    _install_vitals(pipeline, hr_bpm=105.0)
    _install_rule_layer_sequence(
        pipeline,
        [
            InterventionResult(True, Urgency.MEDIUM, "medium", ["sustained_tachycardia"]),
            InterventionResult(True, Urgency.CRITICAL, "critical", ["sustained_tachycardia"]),
        ],
    )
    fake_judge = _install_live_fake_judge(pipeline)

    pipeline.process_window(_make_window(0))
    r1 = pipeline.process_window(_make_window(1))

    assert fake_judge.evaluate.call_count == 2
    assert r1["judge_layer_cached"] is False


def test_live_mode_reinvokes_when_rule_layer_clears_alert() -> None:
    pipeline = ProactivePipeline()
    _install_vitals(pipeline, hr_bpm=72.0)
    _install_rule_layer_sequence(
        pipeline,
        [
            InterventionResult(True, Urgency.CRITICAL, "active", ["extreme_bradycardia"]),
            InterventionResult(False, Urgency.NONE, "", []),
        ],
    )
    fake_judge = _install_live_fake_judge(pipeline)

    pipeline.process_window(_make_window(0))
    r1 = pipeline.process_window(_make_window(1))

    assert fake_judge.evaluate.call_count == 2
    assert r1["judge_layer_cached"] is False


def test_live_mode_force_refresh_after_configured_windows() -> None:
    pipeline = ProactivePipeline()
    _install_vitals(pipeline, hr_bpm=135.0)
    _install_rule_layer_noop(pipeline)
    _stub_state_on_tracker(
        pipeline,
        hr_bpm=135.0,
        tachy_ratio=0.6,
        rhythm_class="N",
        rhythm_regular=True,
    )
    fake_judge = _install_live_fake_judge(pipeline)

    total = _JUDGE_FORCE_REFRESH_WINDOWS + 2
    cached_flags = []
    for i in range(total):
        r = pipeline.process_window(_make_window(i))
        cached_flags.append(r["judge_layer_cached"])

    assert cached_flags[0] is False
    assert all(cached_flags[1:1 + _JUDGE_FORCE_REFRESH_WINDOWS])
    assert cached_flags[1 + _JUDGE_FORCE_REFRESH_WINDOWS] is False
    assert fake_judge.evaluate.call_count == 2
