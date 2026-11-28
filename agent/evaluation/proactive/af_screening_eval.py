"""Frozen original-cohort runner: RR reference, ECGFounder rules, or rules+LLM."""
from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from agent.evaluation.proactive.main import _build_parser, _make_pipeline
from agent.evaluation.proactive.multi_patient import build_multi_patient_entries, run_multi_patient_evaluation
import agent.evaluation.proactive.multi_patient as multi_patient_module

REPO = Path(__file__).resolve().parents[3]
PROTOCOL_PATH = Path(__file__).with_name("af_screening_protocol.json")


def main() -> int:
    parser = _build_parser()
    parser.description = __doc__
    parser.set_defaults(max_windows=500, eval_target="intervention", llm_mode="disabled")
    parser.add_argument("--group", choices=("reference", "rules", "llm"), default="rules")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL_PATH.read_text())
    if args.dataset_root is None or args.output_dir is None:
        parser.error("Supply explicit --dataset-root and a new --output-dir.")
    if args.group == "llm" and args.llm_mode != "live":
        parser.error("The llm group requires explicit --llm-mode live; it makes real API calls.")
    if args.group != "llm" and args.llm_mode != "disabled":
        parser.error("Reference/rules groups require --llm-mode disabled.")
    if args.window_seconds != 10 or args.stride_seconds not in (None, 10) or args.max_segments != 1:
        parser.error("The fixed protocol requires non-overlapping10s windows and one segment.")
    if args.max_windows is None or not 1 <= args.max_windows <= 500:
        parser.error("Use --max-windows500, or a smaller explicit cap for smoke only.")
    if args.eval_target != "intervention" or args.pre_onset_tolerance_windows != 0:
        parser.error("The fixed protocol uses intervention replay without pre-onset tolerance.")
    if args.output_json is not None or args.output_jsonl is not None:
        parser.error("Use --output-dir for complete per-patient logs/reports.")
    if not args.dataset_root.is_dir():
        parser.error(f"Dataset root unavailable: {args.dataset_root}")
    if args.dataset == "icentia11k":
        from agent.data.icentia11k_loader import Icentia11kLoader
        loader = Icentia11kLoader(local_root=args.dataset_root)
    else:
        from agent.data.afppgecg_adapter import AFPPGECGSegmentLoader
        loader = AFPPGECGSegmentLoader(dataset_root=args.dataset_root)
    patients = build_multi_patient_entries(dataset=args.dataset, loader=loader, dataset_root=args.dataset_root,
        requested_patient_ids=[args.patient_id] if args.patient_id else None, explicit_segment_id=args.segment_id)
    reference = {r["patient_id"]: r for r in protocol["cohorts"][args.dataset]}
    actual = {p.patient_id for p in patients}
    if (args.patient_id and (len(actual) != 1 or not actual <= reference.keys())) or (
        not args.patient_id and actual != reference.keys()
    ):
        parser.error("Discovered patients differ from the frozen original cohort.")
    frozen_patients = []
    for patient in patients:
        segment = reference[patient.patient_id]["segment_id"]
        if patient.segment_id is not None and patient.segment_id != segment:
            parser.error(f"Unexpected segment for {patient.patient_id}: {patient.segment_id} != {segment}")
        if args.dataset == "icentia11k":
            record = Path(loader.build_record_name(patient.patient_id, segment))
            if any(not record.with_suffix(s).is_file() for s in (".hea", ".dat", ".atr")):
                parser.error(f"Required frozen local record missing: {record}")
            frozen_patients.append(replace(patient, segment_id=segment))
        else:
            if loader.get_patient_segments(patient.patient_id)[0].segment_id != segment:
                parser.error(f"Unexpected AFPPGECG segment for {patient.patient_id}")
            frozen_patients.append(patient)
    profile = "existing" if args.group == "reference" else "af-screening"
    args.monitoring_profile = profile
    if profile == "af-screening":
        from agent.encoder.ecgfounder_runtime import ecgfounder_checkpoint_1lead_path, load_ecgfounder_runtime
        weight = ecgfounder_checkpoint_1lead_path()
        if not weight.is_file() or hashlib.sha256(weight.read_bytes()).hexdigest() != protocol["checkpoint_sha256"]:
            parser.error("Verified local ECGFounder checkpoint is missing or changed; no automatic download.")
        runtime = load_ecgfounder_runtime("single_lead")
        if runtime["missing_keys"] or runtime["unexpected_keys"]:
            parser.error("ECGFounder checkpoint key mismatch.")
        pipeline = _make_pipeline("disabled", profile)
        assert pipeline.af_entry_score_threshold == protocol["entry_score_threshold"]
        assert pipeline.af_confirmation_seconds == protocol["confirmation_seconds"]
        assert pipeline.notification_recovery_seconds == protocol["recovery_seconds"]
    print("PREFLIGHT", args.dataset, args.group, len(patients), "patients", args.max_windows,
          "windows/patient cap; live LLM =", args.group == "llm", flush=True)
    if args.preflight_only:
        print("PREFLIGHT COMPLETE; no waveform inference or LLM calls", flush=True)
        return 0
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    sources = list((REPO/"agent/proactive").glob("*.py")) + list(Path(__file__).parent.glob("*.py"))
    sources += [PROTOCOL_PATH, REPO/"agent/encoder/ecgfounder_runtime.py", REPO/"agent/encoder/ecg_signal_processor.py"]
    sources += [REPO/"agent/data/streaming.py", REPO/"agent/data/afppgecg_adapter.py", REPO/"agent/data/icentia11k_loader.py"]
    from agent.config import get_llm_profile
    llm_profile = get_llm_profile("proactive")
    plan = {"argv": sys.argv, "python": sys.executable, "cwd": str(Path.cwd()),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "protocol": protocol, "group": args.group, "dataset": args.dataset,
        "dataset_root": str(args.dataset_root.resolve()), "max_windows": args.max_windows,
        "patients": [reference[p.patient_id] for p in patients], "monitoring_profile": profile,
        "LLM_enabled": args.group == "llm", "model": llm_profile.model,
        "temperature": llm_profile.temperature, "max_tokens": llm_profile.max_tokens,
        "role": "original_cohort_regression_not_new_independent_confirmation",
        "run_scope": "full_original_cohort" if args.patient_id is None and args.max_windows == 500 else "bounded_smoke",
        "metric_note": "Official report keeps legacy start/all-alert matching; derive typed end-availability episode metrics from window logs.",
        "source_hashes": {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (out/"run_plan.json").write_text(json.dumps(plan, indent=2)+"\n")
    original_builder = multi_patient_module.build_multi_patient_entries
    multi_patient_module.build_multi_patient_entries = lambda **kwargs: frozen_patients
    try:
        run_multi_patient_evaluation(args, pipeline_factory=lambda: _make_pipeline(args.llm_mode, profile))
    finally:
        multi_patient_module.build_multi_patient_entries = original_builder
    with (out/"multi_patient_summary.csv").open() as f:
        reports = list(csv.DictReader(f))
    failures = [r["patient_id"] for r in reports if r.get("f1") == "ERROR"]
    windows = attempts = failed_eligible_windows = cached_windows = 0
    logs = list(out.glob("*.windows.jsonl"))
    for path in logs:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if records[-1]["record_type"] != "run_complete":
            failures.append(path.name)
        rows = [r for r in records if r["record_type"] == "window"]
        expected = min(args.max_windows, reference[rows[0]["patient_id"]]["expected_windows"]) if rows else -1
        if len(rows) != expected:
            failures.append(path.name+":window_count")
        windows += len(rows)
        attempts += sum(r["judge_layer"]["attempt_count"] for r in rows)
        failed_eligible_windows += sum(r["gate_eligible"] and not r["judge_layer"]["valid"] for r in rows)
        cached_windows += sum(r["judge_layer_cached"] for r in rows)
        if profile == "af-screening" and any("af_screening_layer" not in r or not r.get("window_evidence", {}).get("model") for r in rows):
            failures.append(path.name+":missing_model_or_screening")
        if profile == "af-screening":
            expected_input_errors = {"flat_signal", "nonfinite_signal", "known_missing_samples",
                                     "expected_complete_10_second_window", "invalid_preprocessed_signal"}
            for row in rows:
                model = (row.get("window_evidence") or {}).get("model") or {}
                if not model.get("valid") and model.get("error_type") not in expected_input_errors:
                    failures.append(path.name+":model:"+str(model.get("error_type")))
        if args.group != "llm" and any(r["llm_path_entered"] or r["judge_layer"]["attempt_count"] for r in rows):
            failures.append(path.name+":unexpected_LLM")
    completion = {"group": args.group, "patients": len(reports), "logs": len(logs), "windows": windows,
                  "LLM_attempts": attempts, "LLM_failed_eligible_windows": failed_eligible_windows,
                  "judge_cached_windows": cached_windows,
                  "failures": failures, "complete": not failures and len(logs)==len(patients)}
    (out/"completion.json").write_text(json.dumps(completion, indent=2)+"\n")
    if not completion["complete"]:
        raise RuntimeError(f"Incomplete evaluation: {completion}")
    print("COMPLETE", out/"completion.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
