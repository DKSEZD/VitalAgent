"""ECGFounder runtime/setup helpers for encoder and tool layers."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

ECGFounderMode = Literal["12_lead", "single_lead"]
_DEFAULT_MODE: ECGFounderMode = "12_lead"
ECGFOUNDER_WINDOW_PREPROCESSING = "ecgfounder-04edac7-filter-bandpass-500hz-10s"


class ECGFounderSetupError(RuntimeError):
    """Raised when ECGFounder assets cannot be prepared automatically."""


def ecgfounder_repo_root() -> Path:
    return Path(__file__).resolve().parents[2] / "external" / "ECGFounder"


def _normalize_mode(mode: ECGFounderMode | str) -> ECGFounderMode:
    if mode not in {"12_lead", "single_lead"}:
        raise ValueError(
            f"Unsupported ECGFounder mode {mode!r}. Expected '12_lead' or 'single_lead'."
        )
    return mode


def ecgfounder_checkpoint_path(mode: ECGFounderMode = _DEFAULT_MODE) -> Path:
    normalized_mode = _normalize_mode(mode)
    if normalized_mode == "single_lead":
        return ecgfounder_checkpoint_1lead_path()
    return ecgfounder_repo_root() / "checkpoint" / "12_lead_ECGFounder.pth"


def ecgfounder_checkpoint_1lead_path() -> Path:
    return ecgfounder_repo_root() / "checkpoint" / "1_lead_ECGFounder.pth"


def ecgfounder_repo_url() -> str:
    return os.getenv(
        "ECGFOUNDER_REPO_URL",
        "https://github.com/PKUDigitalHealth/ECGFounder.git",
    )


def ecgfounder_checkpoint_url() -> str:
    # Keep backward compatibility with existing env var name.
    return os.getenv(
        "ECGFOUNDER_CHECKPOINT_URL",
        "https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/12_lead_ECGFounder.pth",
    )


def ecgfounder_checkpoint_12lead_url() -> str:
    return os.getenv("ECGFOUNDER_CHECKPOINT_12LEAD_URL", ecgfounder_checkpoint_url())


def ecgfounder_checkpoint_1lead_url() -> str:
    return os.getenv(
        "ECGFOUNDER_CHECKPOINT_1LEAD_URL",
        "https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/1_lead_ECGFounder.pth",
    )


def _download_ecgfounder_checkpoint(destination_path: Path, url: str) -> None:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination_path.with_suffix(destination_path.suffix + ".tmp")

    try:
        with urllib.request.urlopen(url, timeout=120) as response, temp_path.open("wb") as f:
            shutil.copyfileobj(response, f)
        if temp_path.stat().st_size <= 0:
            raise ECGFounderSetupError(
                f"Downloaded checkpoint is empty from {url}."
            )
        temp_path.replace(destination_path)
        logger.info("ECGFounder checkpoint downloaded to %s", destination_path)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise ECGFounderSetupError(
            "Failed to auto-download ECGFounder checkpoint from "
            f"{url}: {exc}"
        ) from exc


def ensure_ecgfounder_available(mode: ECGFounderMode = _DEFAULT_MODE) -> None:
    normalized_mode = _normalize_mode(mode)
    repo_root = ecgfounder_repo_root()
    checkpoint_12lead_path = ecgfounder_checkpoint_path("12_lead")
    checkpoint_1lead_path = ecgfounder_checkpoint_1lead_path()
    tasks_path = repo_root / "tasks.txt"

    if not repo_root.exists():
        git_executable = shutil.which("git")
        if not git_executable:
            raise ECGFounderSetupError(
                "ECGFounder is missing and Git is not installed/available in PATH. "
                f"Please install Git or manually clone to {repo_root}."
            )

        repo_root.parent.mkdir(parents=True, exist_ok=True)
        clone_cmd = [
            git_executable,
            "clone",
            "--depth",
            "1",
            ecgfounder_repo_url(),
            str(repo_root),
        ]
        try:
            subprocess.run(clone_cmd, check=True, capture_output=True, text=True)
            logger.info("ECGFounder repository cloned to %s", repo_root)
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or "").strip()
            stdout = (exc.stdout or "").strip()
            detail = stderr or stdout or repr(exc)
            raise ECGFounderSetupError(
                f"Failed to auto-download ECGFounder from {ecgfounder_repo_url()}: {detail}"
            ) from exc

    if not tasks_path.exists():
        raise ECGFounderSetupError(
            "ECGFounder task list not found after setup: "
            f"{tasks_path}. Please verify repository contents."
        )

    if normalized_mode == "single_lead":
        checkpoint_targets = [
            (checkpoint_1lead_path, ecgfounder_checkpoint_1lead_url(), "1-lead"),
        ]
    else:
        checkpoint_targets = [
            (checkpoint_12lead_path, ecgfounder_checkpoint_12lead_url(), "12-lead"),
        ]

    for checkpoint_path, checkpoint_url, checkpoint_name in checkpoint_targets:
        if not checkpoint_path.exists() or checkpoint_path.stat().st_size <= 0:
            _download_ecgfounder_checkpoint(checkpoint_path, checkpoint_url)

        if not checkpoint_path.exists() or checkpoint_path.stat().st_size <= 0:
            raise ECGFounderSetupError(
                "ECGFounder checkpoint not found after attempted auto-download: "
                f"{checkpoint_path} ({checkpoint_name})."
            )


def resample_signal_to_length(signal: np.ndarray, target_length: int = 5000) -> np.ndarray:
    """Resample a multi-lead signal to the fixed length expected by ECGFounder."""
    if signal.ndim != 2:
        raise ValueError(f"Expected 2D signal array, got shape {signal.shape}")
    num_leads, current_length = signal.shape
    if current_length == target_length:
        return signal.astype(np.float32, copy=False)
    if current_length <= 1:
        raise ValueError("Signal is too short to resample.")

    x_old = np.linspace(0.0, 1.0, num=current_length, endpoint=True)
    x_new = np.linspace(0.0, 1.0, num=target_length, endpoint=True)
    resampled = np.empty((num_leads, target_length), dtype=np.float32)
    for idx in range(num_leads):
        resampled[idx] = np.interp(x_new, x_old, signal[idx]).astype(np.float32)
    return resampled


def z_score_normalize(signal: np.ndarray) -> np.ndarray:
    mean = float(np.mean(signal))
    std = float(np.std(signal))
    return ((signal - mean) / (std + 1e-8)).astype(np.float32)


def prepare_ecgfounder_window(
    signal: np.ndarray, sampling_rate: int, *, sample_valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Prepare one complete 10-second single-lead window, without time stretching.

    Filtering follows upstream util.filter_bandpass at revision 04edac7.
    All filtering stays inside the completed window; its result is available
    after the window ends. This is not the paper's different filter recipe.
    Flat/nonfinite/incomplete input is rejected rather than called normal.
    Accepted finite input is not a guarantee of clinically usable signal.
    """
    from scipy.signal import butter, filtfilt, iirnotch, medfilt

    if (
        isinstance(sampling_rate, bool)
        or not isinstance(sampling_rate, (int, np.integer))
        or sampling_rate <= 0
    ):
        raise ValueError("invalid_sampling_rate")
    single = np.asarray(signal, dtype=float)
    if single.ndim == 2 and single.shape[0] == 1:
        single = single[0]
    if single.ndim != 1:
        raise ValueError("expected_single_lead")
    if single.size != sampling_rate * 10:
        raise ValueError("expected_complete_10_second_window")
    if sample_valid_mask is not None:
        mask = np.asarray(sample_valid_mask)
        if mask.dtype != np.bool_ or mask.shape != single.shape:
            raise ValueError("invalid_sample_valid_mask")
        if not np.all(mask):
            raise ValueError("known_missing_samples")
    if not np.all(np.isfinite(single)):
        raise ValueError("nonfinite_signal")
    if np.ptp(single) == 0:
        raise ValueError("flat_signal")

    # A verified 10-second input makes the existing length interpolation
    # equivalent to resampling to 500 Hz, without compressing a longer record.
    prepared = resample_signal_to_length(single.reshape(1, -1), 5000)
    b, a = iirnotch(50, 30, fs=500)
    prepared[0] = filtfilt(b, a, prepared[0])
    b, a = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=500)
    prepared[0] = filtfilt(b, a, prepared[0])
    prepared[0] -= medfilt(prepared[0], kernel_size=201)
    if not np.all(np.isfinite(prepared)) or np.std(prepared) == 0:
        raise ValueError("invalid_preprocessed_signal")
    return z_score_normalize(prepared)


def infer_ecgfounder_window(
    signal: np.ndarray, sampling_rate: int, *, sample_valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return local single-lead AF/AFL scores without choosing alert thresholds.

    This candidate entry point does not download assets or change proactive
    defaults. ``valid`` means the input contract and inference succeeded;
    signal quality and score calibration still require independent validation.
    """
    result: dict[str, Any] = {
        "valid": False,
        "error_type": None,
        "af_score": None,
        "afl_score": None,
        "preprocessing": ECGFOUNDER_WINDOW_PREPROCESSING,
    }
    try:
        prepared = prepare_ecgfounder_window(
            signal, sampling_rate, sample_valid_mask=sample_valid_mask,
        )
        checkpoint_path = ecgfounder_checkpoint_1lead_path()
        tasks_path = ecgfounder_repo_root() / "tasks.txt"
        if not checkpoint_path.is_file() or not tasks_path.is_file():
            raise ECGFounderSetupError("local_assets_missing")
        if checkpoint_path.stat().st_size == 0:
            raise ECGFounderSetupError("local_checkpoint_empty")
        runtime = load_ecgfounder_runtime("single_lead")
        if runtime["missing_keys"] or runtime["unexpected_keys"]:
            raise ECGFounderSetupError("checkpoint_keys_mismatch")
        tasks = runtime["tasks"]
        if len(tasks) != len(set(tasks)) or not {
            "ATRIAL FIBRILLATION", "ATRIAL FLUTTER",
        }.issubset(tasks):
            raise ECGFounderSetupError("diagnostic_labels_mismatch")
        torch = runtime["torch"]
        with torch.inference_mode():
            input_tensor = torch.from_numpy(prepared).unsqueeze(0).to(runtime["device"])
            probabilities = torch.sigmoid(runtime["model"](input_tensor)).cpu().numpy()
        if probabilities.shape != (1, len(tasks)) or not np.all(np.isfinite(probabilities)):
            raise ECGFounderSetupError("invalid_model_output")
        scores = dict(zip(tasks, probabilities[0], strict=True))
        result.update(
            valid=True,
            af_score=float(scores["ATRIAL FIBRILLATION"]),
            afl_score=float(scores["ATRIAL FLUTTER"]),
        )
    except (ValueError, ECGFounderSetupError, OSError, RuntimeError) as exc:
        result["error_type"] = str(exc)
    return result


def ecgfounder_rhythm_evidence(window: Any) -> dict[str, Any]:
    """Camera-ready ECG evidence: native inference, AF/AFL union, no SQI veto."""
    signal = np.asarray(window.signal, dtype=float)
    mask = getattr(window, "sample_valid_mask", None)
    hr_available = bool(signal.size == window.fs * 10 and np.all(np.isfinite(signal))
                        and np.ptp(signal) > 0 and (mask is None or np.all(mask)))
    prediction = infer_ecgfounder_window(window.signal, window.fs, sample_valid_mask=mask)
    available = bool(hr_available and prediction["valid"])
    label = ("AF" if max(prediction["af_score"], prediction["afl_score"]) > .5
             else "NonAF") if available else "Unknown"
    return {"source": "ecgfounder_camera_ready_native", "model": prediction,
            "hr_available": hr_available, "rhythm_available": available, "rhythm_class": label}


def ecgfounder_window_evidence(
    signal: np.ndarray, sampling_rate: int, *, sample_valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Explicit development candidate: separate model validity and SQI availability.

    Zhao's default Unacceptable category abstains; other categories are not
    calibrated medical confidence. A nonpositive AF/AFL score is NonAF, not N.
    HR acceptance and rhythm acceptance remain separate if inference fails.
    No network assets are fetched by this entry point.
    """
    evidence: dict[str, Any] = {
        "source": "ecgfounder_zhao_candidate",
        "hr_available": False, "rhythm_available": False,
        "rhythm_class": "Unknown", "quality_label": None,
        "quality_error_type": None,
    }
    try:
        import neurokit2 as nk

        prepare_ecgfounder_window(signal, sampling_rate, sample_valid_mask=sample_valid_mask)
        single = np.asarray(signal, dtype=float).reshape(-1)
        corrected, _ = nk.ecg_invert(single, sampling_rate=sampling_rate)
        cleaned = nk.ecg_clean(corrected, sampling_rate=sampling_rate)
        quality = nk.ecg_quality(cleaned, sampling_rate=sampling_rate, method="zhao2018")
        if quality not in {"Excellent", "Barely acceptable", "Unacceptable"}:
            raise ValueError("invalid_quality_label")
        evidence["quality_label"] = quality
        evidence["hr_available"] = quality != "Unacceptable"
    except Exception as exc:
        evidence["quality_error_type"] = str(exc)
    prediction = infer_ecgfounder_window(signal, sampling_rate, sample_valid_mask=sample_valid_mask)
    evidence["model"] = prediction
    evidence["rhythm_available"] = evidence["hr_available"] and prediction["valid"]
    if evidence["rhythm_available"]:
        evidence["rhythm_class"] = (
            "AF" if max(prediction["af_score"], prediction["afl_score"]) > 0.5 else "NonAF"
        )
    return evidence


@lru_cache(maxsize=2)
def load_ecgfounder_runtime(mode: ECGFounderMode = _DEFAULT_MODE) -> dict[str, Any]:
    normalized_mode = _normalize_mode(mode)
    repo_root = ecgfounder_repo_root()
    checkpoint_path = ecgfounder_checkpoint_path(normalized_mode)
    tasks_path = repo_root / "tasks.txt"

    ensure_ecgfounder_available(normalized_mode)

    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    import torch  # type: ignore[import-not-found]
    from net1d import Net1D  # type: ignore[import-not-found]

    tasks = [line.strip() for line in tasks_path.read_text().splitlines() if line.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_channels = 1 if normalized_mode == "single_lead" else 12
    model = Net1D(
        in_channels=in_channels,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=len(tasks),
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    load_result = model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    return {
        "mode": normalized_mode,
        "torch": torch,
        "device": device,
        "model": model,
        "tasks": tasks,
        "in_channels": in_channels,
        "checkpoint_path": str(checkpoint_path),
        "missing_keys": list(getattr(load_result, "missing_keys", [])),
        "unexpected_keys": list(getattr(load_result, "unexpected_keys", [])),
    }
