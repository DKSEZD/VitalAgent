"""
Proactive Pipeline — orchestrates the proactive monitoring path.

Flow (Phase 1):

    ECG window
        |
        v
    Signal Processor -> vital params
        |
        v
    Health State Tracker (numeric + optional embedding channel)
        |
        v
    InterventionDecision
        +--> RuleBasedJudge               (guideline-grounded rules)
        +--> ProactiveLLMJudge            (contextual LLM reasoning, dedup'd)
        v
    Final intervention result

The pipeline owns signal processing and health-state tracking. The
high-level ``InterventionDecision`` owns the judge layers and final
decision merge.

Phase 2: wire in real ECG encoder embeddings; enable the LLM judge in
live mode (currently a stub that returns no-alert).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Iterator

import numpy as np

from agent.encoder import ECGSignalProcessor
from agent.proactive.af_detection import build_af_detection
from agent.proactive.intervention_decision import (
    InterventionDecision,
    InterventionResult,
    Modality,
    Urgency,
    _merge_results,
    _notification_events,
    _urgency_rank,
)
from agent.proactive.llm_judge import JudgeDecision, ProactiveLLMJudge
from agent.proactive.tracker import HealthStateTracker
from agent.proactive.rhythm_classifier import classify_rhythm

if TYPE_CHECKING:
    from agent.data.streaming import ECGWindow

logger = logging.getLogger(__name__)

_TREND_SNAPSHOT_INTERVAL_WINDOWS = 360


@dataclass
class _AlertEvent:
    event_id: int
    highest_notified_urgency: Urgency


class ProactivePipeline:
    """End-to-end proactive monitoring pipeline."""

    def __init__(
        self,
        sampling_rate: int = 250,
        enable_embedding: bool = False,
        embedding_dim: int = 768,
        modality: Modality = Modality.ECG,
        decision: InterventionDecision | None = None,
        llm_judge: ProactiveLLMJudge | None = None,
        signal_processor: object | None = None,
        evidence_provider: Callable[[Any], dict[str, Any]] | None = None,
        af_confirmation_seconds: float = 0.0,
        notification_recovery_seconds: float = 0.0,
        af_entry_score_threshold: float | None = None,
        af_detection_mode: str | None = None,
    ) -> None:
        self.signal_processor = (
            signal_processor
            if signal_processor is not None
            else ECGSignalProcessor(sampling_rate=sampling_rate)
        )
        self.tracker = HealthStateTracker()
        self.modality = modality
        if af_detection_mode not in {None, "rr", "ecgfounder", "or"}:
            raise ValueError("AF detection mode must be rr, ecgfounder, or or.")
        if af_detection_mode in {"ecgfounder", "or"} and evidence_provider is None:
            raise ValueError("ECGFounder detection requires an evidence provider.")
        if af_detection_mode == "rr" and evidence_provider is not None:
            raise ValueError("RR-only detection must not use a model evidence provider.")
        if af_detection_mode is not None and (af_entry_score_threshold is None or af_confirmation_seconds <= 0):
            raise ValueError("AF comparison requires a threshold and a positive confirmation duration.")
        self.af_detection_mode = af_detection_mode
        self.decision = decision if decision is not None else InterventionDecision(
            modality=modality,
            llm_judge=llm_judge,
            rules=() if af_detection_mode is not None else None,
        )
        self.enable_embedding = enable_embedding
        self.embedding_dim = embedding_dim
        if any(not np.isfinite(value) or value < 0 for value in (
            af_confirmation_seconds, notification_recovery_seconds,
        )):
            raise ValueError("Confirmation and recovery durations must be finite and nonnegative.")
        self.evidence_provider = evidence_provider
        self.af_confirmation_seconds = af_confirmation_seconds
        self.notification_recovery_seconds = notification_recovery_seconds
        if af_entry_score_threshold is not None and (
            not np.isfinite(af_entry_score_threshold) or not 0 <= af_entry_score_threshold <= 1
            or (evidence_provider is None and af_detection_mode != "rr") or af_confirmation_seconds <= 0
        ):
            raise ValueError("Score-based AF screening requires evidence, a positive confirmation duration, and a threshold in [0, 1].")
        self.af_entry_score_threshold = af_entry_score_threshold
        self._af_entry_duration_s = 0.0
        self._af_negative_duration_s = 0.0
        self._af_confirmed = False
        self._recovery_durations: dict[str, float] = {}
        self._last_candidate_stream: tuple[str, str] | None = None
        self._last_candidate_end_s: float | None = None

        self._open_alert_events: dict[str, _AlertEvent] = {}
        self._next_alert_event_id = 0
        self._notified_event_types: list[str] = []
        self._emission_reason = "condition_inactive"

        logger.info(
            "ProactivePipeline initialised (modality=%s, sampling_rate=%d, "
            "embedding=%s, rules=%d, llm_judge=%s).",
            self.modality.value,
            sampling_rate,
            enable_embedding,
            len(self.decision.rules),
            "active" if self.decision.llm_judge.enabled else "stub",
        )

    # ------------------------------------------------------------------
    # Per-window processing
    # ------------------------------------------------------------------

    def process_window(self, window: Any) -> dict[str, Any]:
        """Process one window through both decision layers."""
        # 1. Signal processing -> vital params
        #    PPGWindow carries accel for motion-quality gating; ECGWindow does not.
        extra = {}
        accel = getattr(window, "accel", None)
        if accel is not None:
            extra["accel"] = accel
        try:
            vitals = self.signal_processor.extract_vitals(
                window.signal, lead_index=0, fs=window.fs, **extra
            )
            vitals_dict = vitals.to_dict()
        except Exception as exc:
            if self.evidence_provider is None and self.af_detection_mode is None:
                raise
            logger.warning("Window vitals unavailable (%s).", type(exc).__name__)
            vitals_dict = {}

        # 1b. Rhythm classification from RR intervals
        rr_intervals = vitals_dict.get("rr_intervals_ms")
        rhythm_class = classify_rhythm(rr_intervals)
        rr_rhythm_class = rhythm_class
        detection = None
        evidence = None
        availability = {}
        if self.evidence_provider is not None or self.af_detection_mode is not None:
            key = (window.patient_id, window.segment_id)
            stream_changed = self._last_candidate_stream is not None and key != self._last_candidate_stream
            clock_gap = self._last_candidate_end_s is not None and not np.isclose(
                window.stream_offset_s, self._last_candidate_end_s, rtol=0, atol=1e-6,
            )
            if stream_changed or clock_gap:
                self._reset_af_screening()
                if stream_changed:
                    self.tracker = HealthStateTracker()
                    self._open_alert_events.clear()
                else:
                    self.tracker.interrupt_short_window()
                self._recovery_durations.clear()
                self.decision.invalidate_evidence_cache()
            self._last_candidate_stream = key
            self._last_candidate_end_s = window.stream_offset_s + float(window.n_samples) / float(window.fs)
            try:
                evidence = dict(self.evidence_provider(window)) if self.evidence_provider is not None else {}
                if self.evidence_provider is not None and any(type(evidence.get(name)) is not bool for name in ("hr_available", "rhythm_available")):
                    raise ValueError("Candidate evidence must provide boolean availability.")
                if self.evidence_provider is not None and evidence.get("rhythm_class") not in {"AF", "NonAF", "Unknown"}:
                    raise ValueError("Candidate evidence must provide a known rhythm class.")
                if self.evidence_provider is not None:
                    evidence["rhythm_available"] = evidence["rhythm_available"] and evidence["rhythm_class"] != "Unknown"
            except Exception as exc:
                logger.warning("Window evidence unavailable (%s).", type(exc).__name__)
                evidence = {"hr_available": False, "rhythm_available": False,
                            "rhythm_class": "Unknown", "error_type": type(exc).__name__}
            if self.af_detection_mode is not None:
                evidence, detection = build_af_detection(
                    window, vitals_dict, rr_rhythm_class, evidence,
                    mode=self.af_detection_mode, entry_score_threshold=self.af_entry_score_threshold,
                )
            evidence["continuity_interrupted"] = bool(stream_changed or clock_gap)
            rhythm_class = evidence["rhythm_class"] if evidence["rhythm_available"] else "Unknown"
            availability = {name: evidence[name] for name in ("hr_available", "rhythm_available")}

        # 2. Tracker update (numeric channel + rhythm)
        window_duration_s = float(window.n_samples) / float(window.fs or 1)
        self.tracker.update_vitals(
            vitals_dict,
            rhythm_class=rhythm_class,
            window_duration_s=window_duration_s,
            **availability,
        )

        # 3. Embedding channel (stub in Phase 1)
        if self.enable_embedding:
            embedding = self._encode_embedding(window.signal)
            self.tracker.update_embedding(embedding)

        state = self.tracker.get_current_state()

        # Expose window-level metadata that triggers may need
        # (e.g. how long a sustain-window rule should consider the reading).
        state["window_meta"] = {
            "window_duration_s": float(window.n_samples) / float(window.fs or 1),
        }
        if evidence is not None:
            state["window_evidence"] = evidence

        # 4. High-level intervention decision: run rule-based and LLM
        #    judges, then merge their outputs.
        decision_outcome = self.decision.evaluate(state)
        merged = decision_outcome.final_result
        if self.af_detection_mode is not None:
            events = {name: urgency for name, urgency in _notification_events(merged).items() if name == "af"}
            merged = replace(merged, intervene=bool(events), event_urgencies=events,
                             urgency=events.get("af", Urgency.NONE))
        screening = None
        if self.af_entry_score_threshold is not None:
            screening = self._update_af_screening(evidence, rhythm_class, window_duration_s, detection)
            # The same AF entry condition applies to rule-only and rule+LLM.
            # Keep HR/other events even while AF confirmation is pending.
            events = _notification_events(merged)
            if not screening["intervene"]:
                events.pop("af", None)
                merged = replace(merged, intervene=bool(events), event_urgencies=events,
                                 urgency=max(events.values(), key=_urgency_rank) if events else Urgency.NONE)
            else:
                merged = _merge_results(merged, InterventionResult(
                    intervene=True, urgency=Urgency.LOW,
                    reason="Fixed AF screening evidence confirmed; not a clinical diagnosis.",
                    triggered_rules=["fixed_af_screening"], event_urgencies={"af": Urgency.LOW},
                ))
        confirmation_pending = False
        if screening is not None:
            confirmation_pending = screening["status"] == "entry_pending"
        elif self.af_confirmation_seconds > 0:
            events = _notification_events(merged)
            duration = state["short"].get("af_episode_duration_s")
            if "af" in events and (duration is None or duration < self.af_confirmation_seconds):
                confirmation_pending = True
                events.pop("af")
                merged = replace(merged, intervene=bool(events), event_urgencies=events,
                                 urgency=max(events.values(), key=_urgency_rank) if events else Urgency.NONE)

        condition_active = merged.intervene
        recovery_available = None
        if evidence is not None:
            short = state["short"]
            hr_ok = short.get("hr_available") is True
            rhythm_ok = short.get("rhythm_available") is True
            recovery_available = {
                "af": rhythm_ok and rhythm_class == "NonAF",
                "bradycardia": hr_ok, "tachycardia": hr_ok,
                "irregular_rhythm": rhythm_ok, "other": hr_ok or rhythm_ok,
            }
        emit_intervention = self._should_emit_intervention(
            merged, judgement_valid=decision_outcome.judge_decision.valid,
            window_duration_s=window_duration_s, recovery_available=recovery_available,
        )
        if confirmation_pending and not condition_active:
            self._emission_reason = "af_confirmation_pending"
        if evidence is not None and state["short"].get("hr_available") is False and state["short"].get("rhythm_available") is False:
            self._emission_reason = "input_unavailable"

        # 6. Bookkeeping: count distinct emitted events for any future
        #    long-window rules.
        if emit_intervention:
            self.tracker.increment_anomaly_count()

        return {
            "intervene": emit_intervention,
            "condition_active": condition_active,
            "urgency": merged.urgency.value,
            "reason": merged.reason,
            "triggered_rules": merged.triggered_rules or [],
            "vitals": vitals_dict,
            "embedding_zscore": state["embedding"]["latest_zscore"],
            "window_index": window.window_index,
            "patient_id": window.patient_id,
            "segment_id": window.segment_id,
            "stream_offset_s": window.stream_offset_s,
            "modality": self.modality.value,
            "rhythm_class": rhythm_class,
            # New in Phase 1: separate rule vs judge breakdown for
            # downstream evaluation and paper ablation.
            "rule_layer": _result_to_dict(decision_outcome.rule_result),
            "judge_layer": _judge_to_dict(decision_outcome.judge_decision),
            "judge_layer_cached": decision_outcome.judge_cached,
            "judge_invoked": decision_outcome.judge_invoked,
            "event_urgencies": {name: urgency.value for name, urgency in _notification_events(merged).items()},
            "alert_event_ids": {name: event.event_id for name, event in self._open_alert_events.items()},
            "notified_event_types": list(self._notified_event_types),
            "emission_reason": self._emission_reason,
            **({"af_detection_layer": detection} if detection is not None else {}),
            **({"af_screening_layer": screening} if screening is not None else {}),
            **({"window_evidence": evidence,
                "window_available_at_s": window.stream_offset_s + window_duration_s,
                "af_confirmation_pending": confirmation_pending,
                "recovery_durations_s": dict(self._recovery_durations)} if evidence is not None else {}),
        }

    # Keep backward compat with skeleton's method name
    def process_segment(self, window: ECGWindow) -> dict[str, Any] | None:
        result = self.process_window(window)
        if result["intervene"]:
            return result
        return None

    # ------------------------------------------------------------------
    # Stream-level processing
    # ------------------------------------------------------------------

    def run_on_windows(
        self,
        windows: Iterator[ECGWindow],
        max_windows: int | None = None,
        log_every: int = 100,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        interventions = 0
        windows_since_snapshot = 0

        for i, window in enumerate(windows):
            if max_windows is not None and i >= max_windows:
                break

            result = self.process_window(window)
            results.append(result)
            windows_since_snapshot += 1

            if windows_since_snapshot >= _TREND_SNAPSHOT_INTERVAL_WINDOWS:
                self.tracker.append_daily_snapshot()
                windows_since_snapshot = 0

            if result["intervene"]:
                interventions += 1
                logger.info(
                    "[Window %d] INTERVENTION: %s (urgency=%s)",
                    window.window_index,
                    result["reason"],
                    result["urgency"],
                )

            if (i + 1) % log_every == 0:
                logger.info(
                    "Processed %d windows (%d interventions so far).",
                    i + 1,
                    interventions,
                )

        if windows_since_snapshot > 0:
            self.tracker.append_daily_snapshot()

        logger.info(
            "Pipeline complete: %d windows, %d interventions (%.1f%%).",
            len(results),
            interventions,
            100 * interventions / max(len(results), 1),
        )
        return results

    # ------------------------------------------------------------------
    # Notification identity; candidate mode can wait for valid recovery.
    # ------------------------------------------------------------------

    def _reset_af_screening(self) -> None:
        self._af_entry_duration_s = self._af_negative_duration_s = 0.0
        self._af_confirmed = False

    def _update_af_screening(self, evidence, rhythm_class, duration_s, detection=None) -> dict[str, Any]:
        """Frozen strict entry policy; raw detection and notification identity are separate."""
        model = (evidence or {}).get("model") or {}
        scores = (model.get("af_score"), model.get("afl_score"))
        available = bool((evidence or {}).get("rhythm_available") and model.get("valid") is True)
        available = available and all(isinstance(s, (int, float)) and np.isfinite(s) and 0 <= s <= 1 for s in scores)
        raw_positive = available and rhythm_class == "AF" and max(scores) > .5
        entry_positive = available and max(scores) >= self.af_entry_score_threshold
        if detection is not None:
            available = detection["raw_positive"] is not None
            raw_positive = detection["raw_positive"] is True
            entry_positive = detection["entry_positive"] is True
        ready = False
        if not available:
            self._reset_af_screening()
            status = "input_unavailable"
        elif not raw_positive:
            self._af_entry_duration_s = 0.0
            self._af_negative_duration_s += duration_s
            if self._af_negative_duration_s >= self.notification_recovery_seconds:
                self._af_confirmed = False
            status = "raw_nonpositive"
        else:
            self._af_negative_duration_s = 0.0
            if self._af_confirmed:
                ready = True
                status = "confirmed_with_raw_support"
            else:
                self._af_entry_duration_s = (self._af_entry_duration_s + duration_s
                                            if entry_positive else 0.0)
                ready = self._af_entry_duration_s >= self.af_confirmation_seconds
                self._af_confirmed = ready
                status = "confirmed" if ready else "entry_pending"
        return {"intervene": ready, "status": status, "confirmed": self._af_confirmed,
                "entry_duration_s": self._af_entry_duration_s,
                "negative_duration_s": self._af_negative_duration_s,
                "entry_score_threshold": self.af_entry_score_threshold,
                "confirmation_seconds": self.af_confirmation_seconds,
                "event_urgencies": {"af": "low"} if ready else {}}

    def _should_emit_intervention(
        self, result: InterventionResult, *, judgement_valid: bool = True,
        window_duration_s: float = 10.0, recovery_available: dict[str, bool] | None = None,
    ) -> bool:
        """
        Notify on a new event type or escalation beyond its notified peak.
        A valid judgement can close absent types; unavailable is not recovery.
        """
        events = _notification_events(result)
        self._notified_event_types = []
        for name in set(self._open_alert_events) - set(events):
            can_recover = judgement_valid and (recovery_available is None or recovery_available.get(name, True))
            if not can_recover:
                self._recovery_durations[name] = 0.0
                continue
            self._recovery_durations[name] = self._recovery_durations.get(name, 0.0) + window_duration_s
            if self._recovery_durations[name] >= self.notification_recovery_seconds:
                del self._open_alert_events[name]
                self._recovery_durations.pop(name, None)
        reasons = set()
        for name, urgency in sorted(events.items()):
            self._recovery_durations.pop(name, None)
            previous = self._open_alert_events.get(name)
            if previous is None:
                self._next_alert_event_id += 1
                self._open_alert_events[name] = _AlertEvent(self._next_alert_event_id, urgency)
                self._notified_event_types.append(name)
                reasons.add("new_event")
            elif _urgency_rank(urgency) > _urgency_rank(previous.highest_notified_urgency):
                previous.highest_notified_urgency = urgency
                self._notified_event_types.append(name)
                reasons.add("escalation")
        self._emission_reason = (
            "|".join(sorted(reasons)) if reasons else
            "same_event_suppressed" if events else
            "condition_inactive" if judgement_valid else "judge_unavailable"
        )
        return bool(self._notified_event_types)

    # ------------------------------------------------------------------
    # Embedding stub
    # ------------------------------------------------------------------

    def _encode_embedding(self, signal: np.ndarray) -> np.ndarray:
        del signal
        return np.random.randn(self.embedding_dim).astype(np.float32)


def _result_to_dict(result: InterventionResult) -> dict[str, Any]:
    return {
        "intervene": result.intervene,
        "urgency": result.urgency.value,
        "reason": result.reason,
        "triggered_rules": result.triggered_rules or [],
        "event_urgencies": {name: urgency.value for name, urgency in _notification_events(result).items()},
    }


def _judge_to_dict(decision: JudgeDecision) -> dict[str, Any]:
    return {
        "intervene": decision.intervene,
        "urgency": decision.urgency.value,
        "reason": decision.reason,
        "advice": decision.advice,
        "valid": decision.valid,
        "error_type": decision.error_type,
        "attempt_count": decision.attempt_count,
        "event_types": list(decision.event_types),
        "cited_sections": [
            {"guideline_id": c.guideline_id, "section_id": c.section_id}
            for c in decision.cited_sections
        ],
    }
