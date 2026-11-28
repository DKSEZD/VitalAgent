"""Official window, condition, and AF-notification metrics for camera-ready logs."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Iterable


@dataclass
class _Counts:
    windows: int = 0
    known_gt_windows: int = 0
    unknown_gt_windows: int = 0
    gt_af_windows: int = 0
    gt_non_af_windows: int = 0
    correct_detection_windows: int = 0
    unknown_prediction_windows: int = 0
    unknown_prediction_known_gt_windows: int = 0
    known_gt_monitoring_seconds: float = 0.0
    unknown_gt_monitoring_seconds: float = 0.0
    af_notification_windows: int = 0
    af_notification_af_windows: int = 0
    af_notification_non_af_windows: int = 0
    af_notification_unknown_gt_windows: int = 0
    af_episodes: int = 0
    condition_covered_af_episodes: int = 0
    alerted_af_episodes: int = 0
    missed_af_episodes: int = 0
    short_af_episodes: int = 0

    def add(self, other: _Counts) -> None:
        for name, value in asdict(other).items():
            setattr(self, name, getattr(self, name) + value)


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def _summary(counts: _Counts) -> dict[str, Any]:
    return {
        "counts": asdict(counts),
        "metrics": {
            "window_af_detection_accuracy": _ratio(
                counts.correct_detection_windows, counts.known_gt_windows,
            ),
            "af_condition_coverage": _ratio(
                counts.condition_covered_af_episodes, counts.af_episodes,
            ),
            "alert_false_positive_rate": _ratio(
                counts.af_notification_non_af_windows, counts.gt_non_af_windows,
            ),
            "alert_false_negative_rate": _ratio(
                counts.missed_af_episodes, counts.af_episodes,
            ),
            "unmatched_af_alerts_per_hour": _ratio(
                counts.af_notification_non_af_windows,
                counts.known_gt_monitoring_seconds / 3600.0,
            ),
        },
    }


@dataclass(frozen=True)
class _Window:
    patient_id: str
    segment_id: str
    index: int
    offset_s: float
    duration_s: float
    truth: str
    raw_positive: bool | None
    entry_positive: bool | None
    af_notified: bool
    continuity_interrupted: bool
    mode: str


def _finite_number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
    return float(value)


def _parse_window(record: dict[str, Any]) -> _Window:
    for name in ("patient_id", "segment_id"):
        if not isinstance(record.get(name), str) or not record[name]:
            raise ValueError(f"{name} must be a nonempty string")
    index = record.get("window_index")
    if type(index) is not int or index < 0:
        raise ValueError("window_index must be a nonnegative integer")
    truth = record.get("truth_label")
    if truth not in ("AF", "N", "Other", "Unknown"):
        raise ValueError(f"Unsupported truth_label: {truth!r}")
    layer = record.get("af_detection_layer")
    if not isinstance(layer, dict):
        raise ValueError("Missing af_detection_layer; legacy logs cannot produce these official metrics")
    for name in ("raw_positive", "entry_positive"):
        if name not in layer or (layer[name] is not None and type(layer[name]) is not bool):
            raise ValueError(f"af_detection_layer.{name} must be a boolean or null")
    if layer["entry_positive"] is True and layer["raw_positive"] is not True:
        raise ValueError("entry_positive cannot be true without raw_positive")
    mode = layer.get("mode")
    if not isinstance(mode, str) or not mode:
        raise ValueError("af_detection_layer.mode must be a nonempty string")
    if type(record.get("intervene")) is not bool:
        raise ValueError("intervene must be a boolean")
    notified_types = record.get("notified_event_types")
    if not isinstance(notified_types, list) or any(not isinstance(name, str) for name in notified_types):
        raise ValueError("notified_event_types must be a list of strings")
    evidence = record.get("window_evidence") or {}
    if not isinstance(evidence, dict):
        raise ValueError("window_evidence must be an object or null")
    interrupted = evidence.get("continuity_interrupted", False)
    if type(interrupted) is not bool:
        raise ValueError("window_evidence.continuity_interrupted must be a boolean")
    return _Window(
        patient_id=record["patient_id"], segment_id=record["segment_id"], index=index,
        offset_s=_finite_number(record.get("offset_s"), "offset_s"),
        duration_s=_finite_number(record.get("window_duration_s"), "window_duration_s", positive=True),
        truth=truth, raw_positive=layer["raw_positive"], entry_positive=layer["entry_positive"],
        af_notified=record["intervene"] and "af" in notified_types,
        continuity_interrupted=interrupted, mode=mode,
    )


@dataclass
class _Stream:
    confirmation_seconds: float
    counts: _Counts = field(default_factory=_Counts)
    previous: _Window | None = None
    episode_duration_s: float = 0.0
    positive_duration_s: float = 0.0
    episode_covered: bool = False
    episode_alerted: bool = False

    def finish_episode(self) -> None:
        if self.episode_duration_s:
            self.counts.af_episodes += 1
            self.counts.condition_covered_af_episodes += int(self.episode_covered)
            self.counts.alerted_af_episodes += int(self.episode_alerted)
            self.counts.missed_af_episodes += int(not self.episode_alerted)
            self.counts.short_af_episodes += int(self.episode_duration_s + 1e-6 < self.confirmation_seconds)
        self.episode_duration_s = self.positive_duration_s = 0.0
        self.episode_covered = self.episode_alerted = False

    def consume(self, window: _Window) -> None:
        boundary = window.continuity_interrupted
        if self.previous is not None:
            previous_end = self.previous.offset_s + self.previous.duration_s
            if window.index <= self.previous.index:
                raise ValueError("Duplicate or out-of-order window_index within a stream")
            if window.offset_s < previous_end - 1e-6:
                raise ValueError("Overlapping or out-of-order window times within a stream")
            boundary = boundary or window.index != self.previous.index + 1 or not math.isclose(
                window.offset_s, previous_end, rel_tol=0.0, abs_tol=1e-6,
            )
        if boundary or window.truth != "AF":
            self.finish_episode()
        counts = self.counts
        counts.windows += 1
        counts.unknown_prediction_windows += int(window.raw_positive is None)
        counts.af_notification_windows += int(window.af_notified)
        if window.truth == "Unknown":
            counts.unknown_gt_windows += 1
            counts.unknown_gt_monitoring_seconds += window.duration_s
            counts.af_notification_unknown_gt_windows += int(window.af_notified)
        else:
            counts.known_gt_windows += 1
            counts.known_gt_monitoring_seconds += window.duration_s
            counts.unknown_prediction_known_gt_windows += int(window.raw_positive is None)
            counts.correct_detection_windows += int(window.raw_positive is (window.truth == "AF"))
            if window.truth == "AF":
                counts.gt_af_windows += 1
                counts.af_notification_af_windows += int(window.af_notified)
                self.episode_duration_s += window.duration_s
                self.positive_duration_s = (
                    self.positive_duration_s + window.duration_s if window.entry_positive is True else 0.0
                )
                self.episode_covered = self.episode_covered or (
                    self.positive_duration_s + 1e-6 >= self.confirmation_seconds
                )
                self.episode_alerted = self.episode_alerted or window.af_notified
            else:
                counts.gt_non_af_windows += 1
                counts.af_notification_non_af_windows += int(window.af_notified)
        self.previous = window


def summarize_camera_ready_logs(
    paths: Iterable[str | Path] | str | Path, confirmation_seconds: float = 30.0,
) -> dict[str, Any]:
    """Micro-average one configuration's completed, non-overlapping window logs.

    GT N and Other are non-AF. Unknown predictions remain incorrect in the fixed
    known-GT accuracy denominator. An AF notification requires an emitted result
    whose notified types include AF, and is matched to its producing window's GT.
    Condition runs restart at every GT episode boundary; short episodes remain
    in the denominator. All rates are fractions, except unmatched alerts/hour.
    """
    confirmation_seconds = _finite_number(confirmation_seconds, "confirmation_seconds", positive=True)
    if isinstance(paths, (str, Path)):
        paths = [paths]
    log_paths = [Path(path).resolve() for path in paths]
    if not log_paths:
        raise ValueError("No window logs supplied")
    if len(set(log_paths)) != len(log_paths):
        raise ValueError("Duplicate window log paths")
    streams: dict[tuple[str, str, str], _Stream] = {}
    stream_sources: dict[tuple[str, str, str], Path] = {}
    modes: set[str] = set()
    llm_settings: set[bool | None] = set()
    for path in log_paths:
        started = completed = False
        window_count = 0
        active_key = None
        dataset = "unspecified"
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("Log records must be JSON objects")
                    record_type = record.get("record_type")
                    if not started:
                        if record_type != "run_start":
                            raise ValueError("First log record must be run_start")
                        settings = record.get("settings", {})
                        if not isinstance(settings, dict):
                            raise ValueError("run_start.settings must be an object")
                        dataset = settings.get("dataset") or "unspecified"
                        if not isinstance(dataset, str):
                            raise ValueError("run_start.settings.dataset must be a string")
                        llm_enabled = record.get("llm_enabled")
                        if llm_enabled is not None and type(llm_enabled) is not bool:
                            raise ValueError("run_start.llm_enabled must be a boolean or null")
                        llm_settings.add(llm_enabled)
                        started = True
                    elif completed:
                        raise ValueError("Records found after run_complete")
                    elif record_type == "run_complete":
                        written = record.get("windows_written")
                        if type(written) is not int or written != window_count:
                            raise ValueError("run_complete.windows_written does not match window records")
                        if record.get("error_type") is not None:
                            raise ValueError("run_complete contains an error")
                        completed = True
                    elif record_type == "window":
                        window = _parse_window(record)
                        modes.add(window.mode)
                        key = (dataset, window.patient_id, window.segment_id)
                        if key in stream_sources and stream_sources[key] != path:
                            raise ValueError("A stream occurs in multiple logs; duplicate or split runs are not supported")
                        if active_key is not None and active_key != key:
                            streams[active_key].finish_episode()
                        stream_sources[key] = path
                        stream = streams.setdefault(key, _Stream(confirmation_seconds))
                        stream.consume(window)
                        active_key = key
                        window_count += 1
                    else:
                        raise ValueError(f"Unexpected record_type: {record_type!r}")
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
        if not completed or not window_count:
            raise ValueError(f"{path}: expected a complete run containing window records")
        if active_key is not None:
            streams[active_key].finish_episode()
    if len(modes) != 1 or len(llm_settings) != 1:
        raise ValueError("Summarize only one detection mode and LLM setting at a time")
    total = _Counts()
    dataset_counts: dict[str, _Counts] = {}
    per_stream = []
    for (dataset, patient_id, segment_id), stream in sorted(streams.items()):
        total.add(stream.counts)
        dataset_counts.setdefault(dataset, _Counts()).add(stream.counts)
        per_stream.append({
            "dataset": dataset, "patient_id": patient_id, "segment_id": segment_id,
            **_summary(stream.counts),
        })
    return {
        "schema_version": 1,
        "configuration_modes": sorted(modes),
        "llm_enabled": next(iter(llm_settings)),
        "confirmation_seconds": confirmation_seconds,
        "source_logs": [str(path) for path in log_paths],
        "metric_units": {
            "window_af_detection_accuracy": "correct predictions / known-GT windows",
            "af_condition_coverage": "episodes with a confirmed within-episode run / GT AF episodes",
            "alert_false_positive_rate": "AF-notified GT non-AF windows / known-GT non-AF windows",
            "alert_false_negative_rate": "GT AF episodes without an actual AF notification / GT AF episodes",
            "unmatched_af_alerts_per_hour": "AF-notified GT non-AF windows / known-GT monitoring hours",
        },
        **_summary(total),
        "per_stream": per_stream,
        "per_dataset": {dataset: _summary(counts) for dataset, counts in sorted(dataset_counts.items())},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirmation-seconds", type=float, default=30.0)
    args = parser.parse_args(argv)
    if not args.log_dir.is_dir():
        parser.error(f"Log directory unavailable: {args.log_dir}")
    try:
        summary = summarize_camera_ready_logs(
            sorted(args.log_dir.rglob("*.windows.jsonl")), args.confirmation_seconds,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Official camera-ready metrics: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
