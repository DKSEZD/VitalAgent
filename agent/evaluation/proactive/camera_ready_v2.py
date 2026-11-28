"""Frozen AF-only four-group runner with window, episode and notification metrics."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

from agent.evaluation.proactive.main import _build_parser
from agent.evaluation.proactive.multi_patient import (
    MultiPatientEntry,
    build_multi_patient_entries,
    run_multi_patient_evaluation,
)

REPO = Path(__file__).resolve().parents[3]
PROTOCOL_PATH = Path(__file__).with_name("camera_ready_protocol_v2.json")
GROUPS = ("rr", "ecgfounder", "rr-ecgfounder", "rr-ecgfounder-llm")
EXPECTED_INPUT_ERRORS = {
    "flat_signal", "nonfinite_signal", "known_missing_samples",
    "expected_complete_10_second_window", "invalid_preprocessed_signal",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_pipeline(group: str, protocol: dict[str, Any], llm_mode: str = "disabled"):
    from agent.proactive.llm_judge import ProactiveLLMJudge
    from agent.proactive.pipeline import ProactivePipeline

    if group not in GROUPS:
        raise ValueError(f"Unknown camera-ready v2 group: {group}")
    settings = protocol["groups"][group]
    if llm_mode != ("live" if settings["llm_enabled"] else "disabled"):
        raise ValueError("Only the LLM group uses explicit live mode; all other groups require disabled.")
    evidence_provider = None
    if settings["mode"] != "rr":
        from agent.encoder.ecgfounder_runtime import ecgfounder_rhythm_evidence

        evidence_provider = ecgfounder_rhythm_evidence
    return ProactivePipeline(
        af_detection_mode=settings["mode"],
        evidence_provider=evidence_provider,
        af_confirmation_seconds=protocol["confirmation_seconds"],
        notification_recovery_seconds=protocol["recovery_seconds"],
        af_entry_score_threshold=protocol["entry_score_threshold"],
        llm_judge=ProactiveLLMJudge(force_enabled=settings["llm_enabled"]),
    )


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    if args.dataset_root is None or args.output_dir is None:
        parser.error("Supply explicit --dataset-root and a new --output-dir.")
    if args.group == "rr-ecgfounder-llm" and args.llm_mode != "live":
        parser.error("The LLM group requires explicit --llm-mode live; it makes real API calls.")
    if args.group != "rr-ecgfounder-llm" and args.llm_mode != "disabled":
        parser.error("Non-LLM groups require --llm-mode disabled.")
    if (args.window_seconds != protocol["window_seconds"]
            or args.stride_seconds not in (None, protocol["stride_seconds"])
            or args.max_segments != protocol["max_segments"]):
        parser.error("The fixed protocol requires non-overlapping 10s windows and one segment.")
    if args.max_windows is None or not 1 <= args.max_windows <= protocol["max_windows"]:
        parser.error("Use --max-windows 500, or a smaller explicit cap for smoke only.")
    if args.eval_target != "intervention" or args.pre_onset_tolerance_windows != 0:
        parser.error("The fixed protocol requires intervention replay without pre-onset tolerance.")
    if args.output_json is not None or args.output_jsonl is not None:
        parser.error("Use --output-dir for complete per-patient logs and reports.")
    if not args.dataset_root.is_dir():
        parser.error(f"Dataset root unavailable: {args.dataset_root}")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error(f"Output directory must be new or empty: {args.output_dir}")


def _frozen_patients(args: argparse.Namespace, protocol: dict[str, Any]) -> list[MultiPatientEntry]:
    if args.dataset == "icentia11k":
        from agent.data.icentia11k_loader import Icentia11kLoader

        loader = Icentia11kLoader(local_root=args.dataset_root)
    else:
        from agent.data.afppgecg_adapter import AFPPGECGSegmentLoader

        loader = AFPPGECGSegmentLoader(dataset_root=args.dataset_root)
    patients = build_multi_patient_entries(
        dataset=args.dataset, loader=loader, dataset_root=args.dataset_root,
        requested_patient_ids=[args.patient_id] if args.patient_id else None,
        explicit_segment_id=args.segment_id,
    )
    reference = {row["patient_id"]: row for row in protocol["cohorts"][args.dataset]}
    actual = {patient.patient_id for patient in patients}
    if len(actual) != len(patients) or (
        args.patient_id and (len(actual) != 1 or not actual <= reference.keys())
    ) or (not args.patient_id and actual != reference.keys()):
        raise ValueError("Discovered patients differ from the frozen original cohort.")
    frozen = []
    for patient in patients:
        segment = reference[patient.patient_id]["segment_id"]
        if patient.segment_id is not None and loader.normalize_segment_id(patient.segment_id) != segment:
            raise ValueError(f"Unexpected segment for {patient.patient_id}: {patient.segment_id} != {segment}")
        if args.dataset == "icentia11k":
            record = Path(loader.build_record_name(patient.patient_id, segment))
            if any(not record.with_suffix(suffix).is_file() for suffix in (".hea", ".dat", ".atr")):
                raise ValueError(f"Required frozen local record missing: {record}")
        else:
            segments = loader.get_patient_segments(patient.patient_id)
            if not segments or segments[0].segment_id != segment:
                raise ValueError(f"Unexpected AFPPGECG segment for {patient.patient_id}")
        frozen.append(replace(patient, segment_id=segment))
    return sorted(frozen, key=lambda patient: patient.patient_id)


def _preflight_model(protocol: dict[str, Any]) -> dict[str, Any]:
    from agent.encoder.ecgfounder_runtime import (
        ecgfounder_checkpoint_1lead_path,
        ecgfounder_repo_root,
        load_ecgfounder_runtime,
    )

    weight = ecgfounder_checkpoint_1lead_path()
    if not weight.is_file() or _sha256(weight) != protocol["checkpoint_sha256"]:
        raise ValueError("Verified local ECGFounder checkpoint is missing or changed; no automatic download.")
    model_files = [ecgfounder_repo_root() / name for name in ("tasks.txt", "net1d.py")]
    if any(not path.is_file() for path in model_files):
        raise ValueError("Local ECGFounder source or task labels missing; no automatic download.")
    runtime = load_ecgfounder_runtime("single_lead")
    if runtime["missing_keys"] or runtime["unexpected_keys"]:
        raise ValueError("ECGFounder checkpoint key mismatch.")
    labels = runtime["tasks"]
    if len(labels) != len(set(labels)) or not {"ATRIAL FIBRILLATION", "ATRIAL FLUTTER"}.issubset(labels):
        raise ValueError("ECGFounder diagnostic label mismatch.")
    return {
        "checkpoint_path": str(weight.resolve()), "checkpoint_sha256": protocol["checkpoint_sha256"],
        "device": str(runtime["device"]),
        "asset_hashes": {str(path.resolve()): _sha256(path) for path in model_files},
    }


def _completion(
    args: argparse.Namespace, protocol: dict[str, Any], patients: list[MultiPatientEntry],
    log_dir: Path,
) -> dict[str, Any]:
    failures = []
    reference = {row["patient_id"]: row for row in protocol["cohorts"][args.dataset]}
    expected_patients = Counter(patient.patient_id for patient in patients)
    summary = log_dir / "multi_patient_summary.csv"
    reports = []
    if summary.is_file():
        with summary.open(newline="", encoding="utf-8") as handle:
            reports = list(csv.DictReader(handle))
    if Counter(row.get("patient_id") for row in reports) != expected_patients:
        failures.append("report_patient_set")
    failures.extend(f"report:{row.get('patient_id')}" for row in reports if row.get("f1") == "ERROR")
    logs = sorted(log_dir.glob("*.windows.jsonl"))
    logged_patients: Counter[str] = Counter()
    windows = attempts = failed_eligible = cached = eligible_windows = 0
    logged_attempts = actual_evaluations = actual_failed_evaluations = 0
    expected_mode = protocol["groups"][args.group]["mode"]
    llm_enabled = protocol["groups"][args.group]["llm_enabled"]
    for path in logs:
        try:
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            rows = [row for row in records if row["record_type"] == "window"]
            if not records or records[0]["record_type"] != "run_start" or records[-1]["record_type"] != "run_complete":
                failures.append(f"{path.name}:incomplete")
                continue
            if records[0].get("llm_enabled") is not llm_enabled:
                failures.append(f"{path.name}:LLM_mode")
            if records[-1].get("windows_written") != len(rows):
                failures.append(f"{path.name}:completion_window_count")
            identities = {(row["patient_id"], row["segment_id"]) for row in rows}
            if len(identities) != 1:
                failures.append(f"{path.name}:stream_identity")
                continue
            patient_id, segment_id = identities.pop()
            logged_patients[patient_id] += 1
            if patient_id not in expected_patients or segment_id != reference[patient_id]["segment_id"]:
                failures.append(f"{path.name}:unexpected_stream")
                continue
            expected = min(args.max_windows, reference[patient_id]["expected_windows"])
            if len(rows) != expected:
                failures.append(f"{path.name}:window_count")
            windows += len(rows)
            for index, row in enumerate(rows):
                if (row["window_index"] != index
                        or not math.isclose(row["offset_s"], index * protocol["stride_seconds"], abs_tol=1e-6)
                        or not math.isclose(row["window_duration_s"], protocol["window_seconds"], abs_tol=1e-6)):
                    failures.append(f"{path.name}:window_sequence:{index}")
                detection = row["af_detection_layer"]
                if (detection["mode"] != expected_mode or "af_screening_layer" not in row
                        or any(value is not None and type(value) is not bool
                               for value in (detection["raw_positive"], detection["entry_positive"]))):
                    failures.append(f"{path.name}:detection_contract:{index}")
                judge = row["judge_layer"]
                logged_attempts += judge["attempt_count"]
                if row["judge_invoked"] and judge["attempt_count"] > 0:
                    attempts += judge["attempt_count"]
                    actual_evaluations += 1
                    actual_failed_evaluations += not judge["valid"]
                eligible_windows += bool(row["gate_eligible"])
                failed_eligible += bool(row["gate_eligible"] and not judge["valid"])
                cached += bool(row["judge_layer_cached"])
                if not llm_enabled and (row["llm_path_entered"] or judge["attempt_count"]):
                    failures.append(f"{path.name}:unexpected_LLM:{index}")
                if expected_mode != "rr":
                    model = (row.get("window_evidence") or {}).get("model")
                    if not model or (not model.get("valid") and model.get("error_type") not in EXPECTED_INPUT_ERRORS):
                        failures.append(f"{path.name}:model:{index}")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            failures.append(f"{path.name}:invalid_log:{type(exc).__name__}")
    if logged_patients != expected_patients:
        failures.append("log_patient_set")
    if llm_enabled and eligible_windows and attempts == 0:
        failures.append("LLM_eligible_windows_without_actual_attempts")
    return {
        "group": args.group, "dataset": args.dataset, "patients": len(reports),
        "logs": len(logs), "windows": windows, "LLM_attempts": attempts,
        "logged_attempt_count_sum_including_cached_repeats": logged_attempts,
        "actual_judge_evaluation_windows": actual_evaluations,
        "actual_failed_judge_evaluations": actual_failed_evaluations,
        "LLM_failed_eligible_windows": failed_eligible, "judge_cached_windows": cached,
        "failures": failures, "complete": not failures,
    }


def main() -> int:
    parser = _build_parser()
    parser.description = __doc__
    parser.set_defaults(max_windows=500, eval_target="intervention", llm_mode="disabled")
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL_PATH.read_text())
    _validate_args(parser, args, protocol)
    args.stride_seconds = protocol["stride_seconds"]
    args.monitoring_profile = protocol["name"]
    try:
        patients = _frozen_patients(args, protocol)
        model = _preflight_model(protocol) if args.group != "rr" else None
        make_pipeline(args.group, protocol, args.llm_mode)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    scope = "full_dataset_cohort" if args.patient_id is None and args.max_windows == protocol["max_windows"] else "bounded_smoke"
    print("PREFLIGHT", args.dataset, args.group, len(patients), "patients; scope =", scope,
          "; live LLM =", args.group == "rr-ecgfounder-llm", flush=True)
    if args.preflight_only:
        print("PREFLIGHT COMPLETE; no waveform inference or LLM calls", flush=True)
        return 0
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sources = sorted(set(
        list((REPO / "agent/proactive").glob("*.py"))
        + list((REPO / "agent/proactive/guidelines").rglob("*.md"))
        + list(Path(__file__).parent.glob("*.py"))
        + [PROTOCOL_PATH, REPO / "agent/config.py", REPO / "agent/encoder/ecgfounder_runtime.py",
           REPO / "agent/encoder/ecg_signal_processor.py", REPO / "agent/data/streaming.py",
           REPO / "agent/data/afppgecg_adapter.py", REPO / "agent/data/icentia11k_loader.py",
           REPO / "agent/data/ppg_loader.py"]
    ))
    from agent.config import get_llm_profile

    llm_profile = get_llm_profile("proactive")
    plan = {
        "argv": sys.argv, "python": sys.executable, "cwd": str(Path.cwd()),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "protocol": protocol, "group": args.group, "dataset": args.dataset,
        "dataset_root": str(args.dataset_root.resolve()), "max_windows": args.max_windows,
        "patients": [row for row in protocol["cohorts"][args.dataset]
                     if row["patient_id"] in {patient.patient_id for patient in patients}],
        "monitoring_profile": args.monitoring_profile, "LLM_enabled": args.group == "rr-ecgfounder-llm",
        "model": llm_profile.model, "temperature": llm_profile.temperature, "max_tokens": llm_profile.max_tokens,
        "ecgfounder": model, "role": "original_cohort_reevaluation_not_independent_confirmation",
        "run_scope": scope, "full_original_cohort_requires": "Both dataset cohorts completed for the same group",
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "metric_note": "Official v2 results: metrics_summary.json; legacy_diagnostics reports are not v2 metrics.",
        "source_hashes": {str(path.relative_to(REPO)): _sha256(path) for path in sources},
    }
    (output / "run_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    args.output_dir = output / "legacy_diagnostics"
    print("Legacy replay diagnostics follow; official v2 metrics are generated from the window logs.", flush=True)
    run_multi_patient_evaluation(
        args, entries=patients,
        pipeline_factory=lambda: make_pipeline(args.group, protocol, args.llm_mode),
    )
    completion = _completion(args, protocol, patients, args.output_dir)
    completion["run_scope"] = scope
    if completion["complete"]:
        from agent.evaluation.proactive.camera_ready_metrics import summarize_camera_ready_logs

        try:
            metrics = summarize_camera_ready_logs(
                sorted(args.output_dir.glob("*.windows.jsonl")),
                confirmation_seconds=protocol["confirmation_seconds"],
            )
            (output / "metrics_summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            completion["failures"].append(f"metrics:{type(exc).__name__}:{exc}")
            completion["complete"] = False
    (output / "completion.json").write_text(json.dumps(completion, indent=2) + "\n")
    if not completion["complete"]:
        raise RuntimeError(f"Incomplete evaluation: {completion}")
    print("COMPLETE", output / "completion.json", "; scope =", scope, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
