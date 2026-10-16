"""Record the existing pipeline's outputs without changing its decisions."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

from agent.config import get_llm_profile
from agent.evaluation.proactive.metrics import derive_window_truth_label
from agent.proactive.llm_judge import should_invoke_judge


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        # Templates identify call/parse failures without persisting API exception text.
        self.messages.append({
            "logger": record.name, "level": record.levelname,
            "message_template": str(record.msg),
            "error_type": record.exc_info[0].__name__ if record.exc_info else None,
        })


class WindowLogger:
    """Evaluation-only proxy. Return the original result unchanged; flush every window."""

    def __init__(self, pipeline: Any, args: Any, path: Path) -> None:
        self._pipeline = pipeline
        self._warnings = _Warnings()
        self._logger = logging.getLogger("agent.proactive")
        self._count = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", encoding="utf-8", buffering=1)
        decision = getattr(pipeline, "decision", None)
        self._enabled = getattr(getattr(decision, "llm_judge", None), "enabled", None)
        profile = get_llm_profile("proactive")
        self._write({
            "record_type": "run_start",
            "argv": list(sys.argv),
            "python_executable": sys.executable,
            "working_directory": str(Path.cwd()),
            "settings": {key: str(value) if isinstance(value, Path) else value
                         for key in ("dataset", "dataset_root", "patient_id", "segment_id",
                                     "max_windows", "max_segments", "window_seconds", "stride_seconds",
                                     "eval_target", "debounce", "pre_onset_tolerance_windows", "llm_mode", "monitoring_profile")
                         if (value := getattr(args, key, None)) is not None},
            "llm_enabled": self._enabled, "model": profile.model,
            "temperature": profile.temperature, "max_tokens": profile.max_tokens,
        })

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pipeline, name)

    def __enter__(self) -> WindowLogger:
        self._logger.addHandler(self._warnings)
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._logger.removeHandler(self._warnings)
        try:
            self._write({"record_type": "run_failed" if exc_type else "run_complete",
                         "windows_written": self._count,
                         "error_type": exc_type.__name__ if exc_type else None})
        finally:
            self._file.close()

    def _write(self, payload: dict[str, Any]) -> None:
        self._file.write(json.dumps(payload, ensure_ascii=False, default=_json_scalar) + "\n")

    def process_window(self, window: Any) -> dict[str, Any]:
        self._warnings.messages.clear()
        result = self._pipeline.process_window(window)
        state = self._pipeline.tracker.get_current_state()
        cached = result.get("judge_layer_cached")
        invoked = result.get("judge_invoked", not cached if isinstance(cached, bool) else None)
        gate_eligible = should_invoke_judge(state)
        self._write({
            "record_type": "window", **result,
            "patient_id": window.patient_id, "segment_id": window.segment_id,
            "window_index": window.window_index, "offset_s": window.stream_offset_s,
            "window_duration_s": float(window.n_samples) / float(window.fs),
            "truth_label": derive_window_truth_label(window),
            "raw_truth_labels": [str(s.rhythm_type) for s in (window.annotations.rhythm_spans if window.annotations else [])],
            "short_state": dict(state.get("short") or {}),
            "gate_eligible": gate_eligible,
            "gate_evaluated": invoked,
            "llm_path_entered": bool(self._enabled and invoked and gate_eligible)
                                if isinstance(invoked, bool) and isinstance(self._enabled, bool) else None,
            "warnings": list(self._warnings.messages),
        })
        self._count += 1
        return result
