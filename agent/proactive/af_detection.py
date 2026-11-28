"""Window-level AF evidence for the four-group camera-ready comparison."""

from __future__ import annotations

from typing import Any

import numpy as np


def _positive_union(values: list[bool | None]) -> bool | None:
    if any(value is True for value in values):
        return True
    if any(value is False for value in values):
        return False
    return None


def build_af_detection(
    window: Any,
    vitals: dict[str, Any],
    rr_rhythm_class: str,
    model_evidence: dict[str, Any] | None,
    *,
    mode: str,
    entry_score_threshold: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fuse raw labels and entry evidence separately, before temporal confirmation."""
    if mode not in {"rr", "ecgfounder", "or"}:
        raise ValueError(f"Unknown AF detection mode: {mode}")
    signal = np.asarray(window.signal, dtype=float)
    sample_mask = getattr(window, "sample_valid_mask", None)
    waveform_available = bool(
        signal.size == window.fs * 10
        and np.all(np.isfinite(signal))
        and np.ptp(signal) > 0
        and (sample_mask is None or np.all(sample_mask))
    )
    heart_rate = vitals.get("hr_bpm")
    hr_available = bool(
        waveform_available
        and isinstance(heart_rate, (int, float))
        and np.isfinite(heart_rate)
        and heart_rate > 0
    )
    rr_positive = (
        rr_rhythm_class == "AF"
        if waveform_available and rr_rhythm_class in {"AF", "N", "Other"}
        else None
    )
    evidence = dict(model_evidence or {})
    model = evidence.get("model") or {}
    scores = (model.get("af_score"), model.get("afl_score"))
    model_available = bool(
        waveform_available
        and evidence.get("rhythm_available") is True
        and model.get("valid") is True
        and all(
            isinstance(score, (int, float)) and np.isfinite(score) and 0 <= score <= 1
            for score in scores
        )
    )
    ecg_positive = bool(max(scores) > 0.5) if model_available else None
    ecg_entry_positive = bool(ecg_positive and max(scores) >= entry_score_threshold) if model_available else None
    if mode == "rr":
        raw_positive = entry_positive = rr_positive
    elif mode == "ecgfounder":
        raw_positive, entry_positive = ecg_positive, ecg_entry_positive
    else:
        raw_positive = _positive_union([rr_positive, ecg_positive])
        entry_positive = _positive_union([rr_positive, ecg_entry_positive])
    detection = {
        "mode": mode,
        "raw_positive": raw_positive,
        "entry_positive": entry_positive,
        "rr_rhythm_class": rr_rhythm_class if waveform_available else "Unknown",
        "rr_positive": rr_positive,
        "ecg_rhythm_class": "Unknown" if ecg_positive is None else "AF" if ecg_positive else "NonAF",
        "ecg_positive": ecg_positive,
        "ecg_entry_positive": ecg_entry_positive,
    }
    evidence.update(
        source=f"camera_ready_v2_{mode}",
        af_detection_layer=detection,
        hr_available=hr_available,
        rhythm_available=raw_positive is not None,
        rhythm_class="Unknown" if raw_positive is None else "AF" if raw_positive else "NonAF",
    )
    return evidence, detection
