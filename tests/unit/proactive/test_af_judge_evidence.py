from __future__ import annotations

from copy import deepcopy
import json

import pytest

from agent.proactive.llm_judge import _build_user_message


def _state():
    return {
        "short": {
            "hr_bpm": 72,
            "rhythm_class": "AF",
            "rhythm_regular": False,
            "af_episode_duration_s": 30,
            "tachycardia_ratio_5min": 0.0,
            "tachycardia_sample_count": 3,
            "hr_available": True,
            "rhythm_available": True,
        },
        "window_evidence": {
            "source": "ecgfounder_camera_ready_native",
            "model": {"valid": True, "af_score": 0.95, "afl_score": 0.01},
        },
    }


def test_v1_prompt_is_unchanged_without_detector_provenance():
    state = _state()
    context = {"age": 60}
    expected_payload = {
        "short_window": state["short"],
        "patient_context": context,
        "window_evidence": {
            "source": "ecgfounder_camera_ready_native",
            "quality_label": None,
            "model_valid": True,
            "af_score": 0.95,
            "afl_score": 0.01,
        },
    }
    expected_message = (
        "Evaluate the following window. Reply with the JSON decision object.\n"
        "Unavailable evidence is not a normal result. NonAF means this tool did not "
        "detect AF/AFL, not normal sinus rhythm. AF is coarse AF/AFL-positive evidence; "
        "the separate head scores do not constitute a diagnosis. AF duration counts consecutive usable "
        "positive windows. Scores and quality labels are not calibrated medical confidence.\n\n"
        f"{json.dumps(expected_payload, indent=2)}"
    )
    message = _build_user_message(state, context)
    assert message == expected_message
    assert "af_detection_layer" not in message
    assert "Detector provenance" not in message


@pytest.mark.parametrize("model_available", [True, False])
def test_v2_rr_positive_explains_negative_or_unavailable_ecg_evidence(model_available):
    state = _state()
    detection = {
        "mode": "or",
        "raw_positive": True,
        "entry_positive": True,
        "rr_rhythm_class": "AF",
        "rr_positive": True,
        "ecg_rhythm_class": "NonAF" if model_available else "Unknown",
        "ecg_positive": False if model_available else None,
        "ecg_entry_positive": False if model_available else None,
    }
    state["window_evidence"].update(
        source="camera_ready_v2_or",
        model={
            "valid": model_available,
            "af_score": 0.1 if model_available else None,
            "afl_score": 0.01 if model_available else None,
        },
        af_detection_layer=detection,
    )
    original = deepcopy(state)
    message = _build_user_message(state, {})
    payload = json.loads(message.rsplit("\n\n", 1)[1])
    assert payload["short_window"]["rhythm_class"] == "AF"
    assert payload["window_evidence"]["af_detection_layer"] == detection
    assert payload["window_evidence"]["model_valid"] is model_available
    assert payload["window_evidence"]["af_score"] == (0.1 if model_available else None)
    assert "per-window evidence union before temporal confirmation" in message
    assert "RR-positive evidence can therefore yield AF when ECGFounder is negative or unavailable" in message
    assert "raw detection uses max(AF score, AFL score) > 0.5" in message
    assert "entry evidence requires raw-positive detection and the configured entry threshold" in message
    assert "the configured confirmation duration" in message
    assert ">= 0.9" not in message
    assert "30-second" not in message
    assert "reported AF duration counts raw-positive windows" in message
    assert state == original


def test_v2_unknown_branch_does_not_override_available_negative():
    state = _state()
    state["short"].update(rhythm_class="NonAF", rhythm_regular=True, af_episode_duration_s=0)
    detection = {
        "mode": "or", "raw_positive": False, "entry_positive": False,
        "rr_rhythm_class": "Unknown", "rr_positive": None,
        "ecg_rhythm_class": "NonAF", "ecg_positive": False, "ecg_entry_positive": False,
    }
    state["window_evidence"].update(
        source="camera_ready_v2_or", af_detection_layer=detection,
        model={"valid": True, "af_score": .1, "afl_score": .01},
    )
    message = _build_user_message(state, {})
    payload = json.loads(message.rsplit("\n\n", 1)[1])
    assert payload["short_window"]["rhythm_class"] == "NonAF"
    assert payload["window_evidence"]["af_detection_layer"] == detection
    assert "use the available branch for raw and entry decisions" in message
    assert "both branches are unavailable is the fused result Unknown" in message
