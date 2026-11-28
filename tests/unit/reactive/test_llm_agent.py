from __future__ import annotations

import pytest

from agent.config import reset_config
from agent.reactive import llm_agent


@pytest.fixture(autouse=True)
def reset_config_cache() -> None:
    reset_config()
    yield
    reset_config()


def test_build_answer_system_prompt_includes_ecg_rules_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_ECG_DIAGNOSIS", "true")
    reset_config()

    prompt = llm_agent.build_answer_system_prompt(
        "Does this ECG show atrial fibrillation?",
    )

    assert "weighted evidence" in prompt
    assert "match_scope == specific" in prompt
    assert "do not treat that absence as proof" in prompt
    assert "covers relatively well" in prompt


def test_build_answer_system_prompt_omits_ecg_rules_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_ECG_DIAGNOSIS", "false")
    reset_config()

    prompt = llm_agent.build_answer_system_prompt(
        "Does this ECG show atrial fibrillation?",
    )

    assert "weighted evidence" not in prompt
    assert "match_scope == specific" not in prompt


def test_build_answer_system_prompt_marks_low_trust_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_ECG_DIAGNOSIS", "true")
    reset_config()

    prompt = llm_agent.build_answer_system_prompt(
        "Does this ECG show symptoms of inverted t-waves in lead aVL?",
    )

    assert "lead-specific, form-related, interval-focused, or region-qualified" in prompt
    assert "Prioritize `get_ecg_description`" in prompt


def test_build_answer_system_prompt_uses_single_lead_note_for_lead_i_high_trust(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_ECG_DIAGNOSIS", "true")
    reset_config()

    prompt = llm_agent.build_answer_system_prompt(
        "Does this ECG show symptoms of digitalis effect in lead I?",
    )

    assert "single-lead mode on Lead I" in prompt
    assert "strong evidence for Lead I" in prompt


def test_build_answer_system_prompt_respects_uncertainty_qualifier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_ECG_DIAGNOSIS", "true")
    reset_config()

    prompt = llm_agent.build_answer_system_prompt(
        "What diagnostic symptoms does this ECG show, including uncertain symptoms?",
    )

    assert "including uncertain symptoms" in prompt
    assert "weak candidates" in prompt


def test_build_answer_system_prompt_includes_ppg_limitations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_ECG_DIAGNOSIS", "false")
    reset_config()

    prompt = llm_agent.build_answer_system_prompt(
        "Is this pulse signal irregular?",
    )

    assert "PPG / pulse-signal evidence" in prompt
    assert "does NOT by itself confirm an ECG diagnosis" in prompt


def test_build_answer_system_prompt_enforces_answer_labels_and_rhythm_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_ECG_DIAGNOSIS", "false")
    reset_config()

    prompt = llm_agent.build_answer_system_prompt(
        "Has the rhythm changed compared with the previous window?",
    )

    assert "first line MUST be exactly one of those labels" in prompt
    assert 'Do not answer "none" unless "none" is one of the allowed labels' in prompt
    assert "indeterminate or insufficient evidence should be answered as \"No\"" in prompt
    assert "NOT on heart-rate mean or interval-duration changes alone" in prompt


def test_build_answer_system_prompt_requires_confirmatory_rhythm_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_ECG_DIAGNOSIS", "false")
    reset_config()

    prompt = llm_agent.build_answer_system_prompt(
        "Does this window show AF, and has the rhythm changed?",
    )

    assert "RR/PP-interval irregularity metrics" in prompt
    assert "signal_quality_score > 0.6" in prompt
    assert "quality_label" in prompt
    assert "`rhythm_screen` differ" in prompt
    assert "RR-CoV deltas under 0.10" in prompt
    assert "if categorical fields are unchanged, answer \"No\"" in prompt


def test_wesad_evidence_exception_overrides_forced_labels_and_feature_guessing() -> None:
    prompt = llm_agent.build_answer_system_prompt(
        "For this WESAD window, is the labelled state baseline, stress, amusement, or meditation?",
    )

    assert "take precedence over every answer-format" in prompt
    assert "write `insufficient_evidence` on the first line" in prompt
    assert "`protocol_label` is a dataset protocol annotation" in prompt
    assert "describe any differing model prediction separately as an estimate" in prompt
    assert "Describe it as a model estimate" in prompt
    assert "active subject was excluded from training" in prompt
    assert "tb6 stress_presence, tb7-8 stress_ratio/duration, tb9 dominant_stress_state" in prompt
    assert "Do not infer stress or baseline from these values alone" in prompt
    assert "resting/personal baseline unless" in prompt
    assert "different estimators, not a shared" in prompt
    assert "only fall back to" not in prompt


def test_wesad_raw_statistics_can_stream_insufficient_evidence_with_four_allowed_labels() -> None:
    from agent.llm import LLMProfile, LLMStreamEvent
    from agent.schemas import IntentType, Plan, ToolResult

    class Service:
        messages = None

        def stream(self, *, profile, messages):
            self.messages = messages
            yield LLMStreamEvent(delta="insufficient_evidence\nNo protocol label or usable classifier result was provided.")

    service = Service()
    agent = llm_agent.LLMAgent(
        llm_service=service,
        profile=LLMProfile("agent", "k", "https://example.com/v1", "demo-model", 0.0, 64),
    )
    plan = Plan(intent=IntentType.STATUS_QUERY, reasoning="Use the available raw window.", steps=[])
    data = {"dataset": "wesad", "data": {"chest_ecg": {"mean_bpm": 80.2}, "eda": {"mean": 4.3774}}}
    result = ToolResult(step_id=1, tool_name="analyze_wesad_window_signal", success=True, data=data)
    events = list(agent.generate_answer(
        user_query='For this WESAD window, choose baseline, stress, amusement, or meditation. Allowed answer labels: ["baseline", "stress", "amusement", "meditation"]',
        plan=plan, tool_results=[result],
    ))

    assert "".join(event.delta or "" for event in events).splitlines()[0] == "insufficient_evidence"
    assert "WESAD evidence exception" in service.messages[0]["content"]
    assert "Allowed answer labels" in service.messages[1]["content"]
    assert '"mean_bpm": 80.2' in service.messages[1]["content"]
    assert '"protocol_label"' not in service.messages[1]["content"]
    assert result.data == data
