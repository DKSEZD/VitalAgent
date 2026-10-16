from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from agent.encoder import ecgfounder_runtime


@pytest.fixture(autouse=True)
def clear_runtime_cache() -> None:
    ecgfounder_runtime.load_ecgfounder_runtime.cache_clear()
    yield
    ecgfounder_runtime.load_ecgfounder_runtime.cache_clear()


def test_ensure_ecgfounder_available_downloads_only_requested_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    repo_root = tmp_path / "ECGFounder"
    repo_root.mkdir()
    (repo_root / "tasks.txt").write_text("TASK_A\n")
    downloads: list[str] = []

    monkeypatch.setattr(ecgfounder_runtime, "ecgfounder_repo_root", lambda: repo_root)
    monkeypatch.setattr(
        ecgfounder_runtime,
        "_download_ecgfounder_checkpoint",
        lambda destination_path, url: downloads.append(destination_path.name)
        or destination_path.parent.mkdir(parents=True, exist_ok=True)
        or destination_path.write_bytes(b"checkpoint"),
    )

    ecgfounder_runtime.ensure_ecgfounder_available("single_lead")
    assert downloads == ["1_lead_ECGFounder.pth"]

    downloads.clear()
    ecgfounder_runtime.ensure_ecgfounder_available("12_lead")
    assert downloads == ["12_lead_ECGFounder.pth"]


def test_load_ecgfounder_runtime_caches_per_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    repo_root = tmp_path / "ECGFounder"
    repo_root.mkdir()
    (repo_root / "tasks.txt").write_text("TASK_A\nTASK_B\n")
    ensure_calls: list[str] = []
    model_channels: list[int] = []

    class FakeModel:
        def __init__(self, in_channels: int, **kwargs):
            model_channels.append(in_channels)
            self.in_channels = in_channels

        def load_state_dict(self, state_dict, strict: bool = False):
            return SimpleNamespace(missing_keys=[], unexpected_keys=[])

        def to(self, device):
            return self

        def eval(self):
            return self

    fake_torch = SimpleNamespace(
        device=lambda name: name,
        cuda=SimpleNamespace(is_available=lambda: False),
        load=lambda path, map_location=None, weights_only=False: {"state_dict": {}},
    )

    monkeypatch.setattr(ecgfounder_runtime, "ecgfounder_repo_root", lambda: repo_root)
    monkeypatch.setattr(
        ecgfounder_runtime,
        "ensure_ecgfounder_available",
        lambda mode="12_lead": ensure_calls.append(mode),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "net1d", SimpleNamespace(Net1D=FakeModel))

    runtime_12_a = ecgfounder_runtime.load_ecgfounder_runtime("12_lead")
    runtime_12_b = ecgfounder_runtime.load_ecgfounder_runtime("12_lead")
    runtime_1 = ecgfounder_runtime.load_ecgfounder_runtime("single_lead")

    assert runtime_12_a is runtime_12_b
    assert ensure_calls == ["12_lead", "single_lead"]
    assert model_channels == [12, 1]
    assert runtime_12_a["in_channels"] == 12
    assert runtime_1["in_channels"] == 1
    assert runtime_12_a["mode"] == "12_lead"
    assert runtime_1["mode"] == "single_lead"


@pytest.mark.parametrize("sampling_rate", [128, 250, 500])
def test_prepare_window_preserves_time_and_frequency(sampling_rate):
    t = np.arange(sampling_rate * 10) / sampling_rate
    signal = np.sin(2 * np.pi * 5 * t) + 0.2 * np.sin(2 * np.pi * 0.2 * t)
    prepared = ecgfounder_runtime.prepare_ecgfounder_window(signal, sampling_rate)
    assert prepared.shape == (1, 5000)
    assert prepared.dtype == np.float32
    spectrum = np.abs(np.fft.rfft(prepared[0]))
    assert np.argmax(spectrum) / 10 == 5
    assert abs(float(prepared.mean())) < 1e-6


@pytest.mark.parametrize("seconds", [0, 5, 30])
def test_prepare_window_rejects_incomplete_or_long_records(seconds):
    with pytest.raises(ValueError, match="complete_10_second"):
        ecgfounder_runtime.prepare_ecgfounder_window(np.arange(seconds * 250), 250)


@pytest.mark.parametrize("sampling_rate", [0, -250, 250.0, True])
def test_prepare_window_rejects_invalid_sampling_rate(sampling_rate):
    with pytest.raises(ValueError, match="invalid_sampling_rate"):
        ecgfounder_runtime.prepare_ecgfounder_window(np.arange(2500), sampling_rate)


@pytest.mark.parametrize("value", [0., 7., np.nan, np.inf])
def test_invalid_window_never_loads_model(monkeypatch, value):
    def fail_load(*args, **kwargs):
        pytest.fail("Invalid signal must not load or download a model")

    monkeypatch.setattr(ecgfounder_runtime, "load_ecgfounder_runtime", fail_load)
    result = ecgfounder_runtime.infer_ecgfounder_window(np.full(2500, value), 250)
    assert not result["valid"]
    assert result["af_score"] is None and result["afl_score"] is None


def test_candidate_requires_local_assets_without_downloading(monkeypatch, tmp_path):
    monkeypatch.setattr(ecgfounder_runtime, "ecgfounder_repo_root", lambda: tmp_path)
    t = np.arange(2500) / 250
    result = ecgfounder_runtime.infer_ecgfounder_window(np.sin(2 * np.pi * 5 * t), 250)
    assert result["error_type"] == "local_assets_missing"


def test_known_partial_missing_block_is_rejected_before_loading(monkeypatch):
    t = np.arange(2500) / 250
    signal = np.sin(2 * np.pi * 5 * t)
    mask = np.ones(2500, dtype=bool)
    mask[123] = False
    monkeypatch.setattr(ecgfounder_runtime, "load_ecgfounder_runtime", lambda mode: pytest.fail("must not load"))
    result = ecgfounder_runtime.infer_ecgfounder_window(signal, 250, sample_valid_mask=mask)
    assert not result["valid"]
    assert result["error_type"] == "known_missing_samples"


@pytest.mark.parametrize("mask", [np.ones(3, dtype=bool), np.ones(2500)])
def test_invalid_missing_mask_is_rejected(mask):
    t = np.arange(2500) / 250
    with pytest.raises(ValueError, match="invalid_sample_valid_mask"):
        ecgfounder_runtime.prepare_ecgfounder_window(np.sin(2 * np.pi * 5 * t), 250, sample_valid_mask=mask)


@pytest.mark.parametrize("missing_keys", [[], ["classifier.weight"]])
def test_candidate_checks_head_and_returns_separate_scores(monkeypatch, tmp_path, missing_keys):
    import torch

    monkeypatch.setattr(ecgfounder_runtime, "ecgfounder_repo_root", lambda: tmp_path)
    checkpoint = tmp_path / "checkpoint" / "1_lead_ECGFounder.pth"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"local-test-placeholder")
    (tmp_path / "tasks.txt").write_text("ATRIAL FLUTTER\nATRIAL FIBRILLATION\n")
    runtime = {
        "torch": torch, "device": "cpu", "missing_keys": missing_keys,
        "unexpected_keys": [], "tasks": ["ATRIAL FLUTTER", "ATRIAL FIBRILLATION"],
        "model": lambda x: torch.tensor([[-2., 2.]]),
    }
    monkeypatch.setattr(ecgfounder_runtime, "load_ecgfounder_runtime", lambda mode: runtime)
    t = np.arange(2500) / 250
    result = ecgfounder_runtime.infer_ecgfounder_window(np.sin(2 * np.pi * 5 * t), 250)
    if missing_keys:
        assert not result["valid"]
        assert result["error_type"] == "checkpoint_keys_mismatch"
    else:
        assert result["valid"]
        assert result["af_score"] > 0.8
        assert result["afl_score"] < 0.2


@pytest.mark.parametrize("quality,model_valid,expected_hr,expected_rhythm,label", [
    ("Unacceptable", True, False, False, "Unknown"),
    ("Barely acceptable", False, True, False, "Unknown"),
    ("Barely acceptable", True, True, True, "NonAF"),
])
def test_evidence_distinguishes_sqi_and_model_failure(monkeypatch, quality, model_valid, expected_hr, expected_rhythm, label):
    import neurokit2 as nk

    monkeypatch.setattr(nk, "ecg_quality", lambda *args, **kwargs: quality)
    prediction = {"valid": model_valid, "af_score": .1, "afl_score": .2,
                  "error_type": None if model_valid else "local_assets_missing"}
    monkeypatch.setattr(ecgfounder_runtime, "infer_ecgfounder_window", lambda *args, **kwargs: prediction)
    t = np.arange(2500)/250
    result = ecgfounder_runtime.ecgfounder_window_evidence(np.sin(2*np.pi*5*t), 250)
    assert result["hr_available"] is expected_hr
    assert result["rhythm_available"] is expected_rhythm
    assert result["rhythm_class"] == label
    assert result["model"] is prediction


@pytest.mark.parametrize("model_valid,missing,expected_hr,expected_rhythm", [
    (True, False, True, True), (False, False, True, False), (True, True, False, False),
])
def test_camera_ready_evidence_has_independent_hr_and_rhythm_availability(
    monkeypatch, model_valid, missing, expected_hr, expected_rhythm,
):
    from types import SimpleNamespace

    prediction = {"valid": model_valid, "af_score": .1, "afl_score": .8}
    monkeypatch.setattr(ecgfounder_runtime, "infer_ecgfounder_window", lambda *a, **kw: prediction)
    t = np.arange(2500)/250
    mask = np.ones(2500, dtype=bool)
    if missing:
        mask[10] = False
    window = SimpleNamespace(signal=np.sin(2*np.pi*5*t), fs=250, sample_valid_mask=mask)
    result = ecgfounder_runtime.ecgfounder_rhythm_evidence(window)
    assert result["hr_available"] is expected_hr
    assert result["rhythm_available"] is expected_rhythm
    assert result["rhythm_class"] == ("AF" if expected_rhythm else "Unknown")
