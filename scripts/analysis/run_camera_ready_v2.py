"""Run and audit all four AF configurations on both frozen dataset cohorts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from importlib import import_module
from itertools import zip_longest
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock
from typing import Any, Iterator

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

summarize_camera_ready_logs = import_module(
    "agent.evaluation.proactive.camera_ready_metrics",
).summarize_camera_ready_logs
runner = import_module("agent.evaluation.proactive.camera_ready_v2")
GROUPS, PROTOCOL_PATH = runner.GROUPS, runner.PROTOCOL_PATH

DATASETS = ("icentia11k", "afppgecg")
GROUP_LABELS = {
    "rr": "RR-based rule baseline",
    "ecgfounder": "ECGFounder-only",
    "rr-ecgfounder": "RR + ECGFounder (OR)",
    "rr-ecgfounder-llm": "RR + ECGFounder (OR) + LLM judge",
}
FORBIDDEN_EVIDENCE_KEYS = {
    "truth_label", "raw_truth_labels", "ground_truth", "gt_label", "gt_rhythm",
    "annotations", "rhythm_annotations", "rhythm_spans", "beat_annotations",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _snapshot() -> dict[str, str]:
    paths = sorted(
        set((REPO / "agent").rglob("*.py"))
        | set((REPO / "agent/proactive/guidelines").rglob("*.md"))
        | {PROTOCOL_PATH, Path(__file__).resolve()}
    )
    return {str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _assert_snapshot(snapshot: dict[str, str]) -> None:
    if _snapshot() != snapshot:
        raise ValueError("Source snapshot changed during the batch; results cannot be combined.")


def _command(dataset: str, root: Path, group: str, output: Path, *, preflight: bool = False) -> list[str]:
    command = [
        sys.executable, "-m", "agent.evaluation.proactive.camera_ready_v2",
        "--dataset", dataset, "--dataset-root", str(root), "--group", group,
        "--output-dir", str(output), "--max-windows", "500",
        "--window-seconds", "10", "--stride-seconds", "10",
        "--llm-mode", "live" if group == "rr-ecgfounder-llm" else "disabled",
    ]
    return command + (["--preflight-only"] if preflight else [])


def _execute(command: list[str], log: Path) -> int:
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.run(command, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT, check=False)
    return process.returncode


def _verify_run(
    output: Path, dataset: str, group: str, protocol: dict[str, Any], snapshot: dict[str, str],
) -> dict[str, Any]:
    plan = json.loads((output / "run_plan.json").read_text())
    completion = json.loads((output / "completion.json").read_text())
    if completion.get("complete") is not True or completion.get("run_scope") != "full_dataset_cohort":
        raise ValueError(f"{dataset}/{group}: run is incomplete or not a full dataset cohort")
    if plan.get("run_scope") != "full_dataset_cohort" or plan.get("max_windows") != protocol["max_windows"]:
        raise ValueError(f"{dataset}/{group}: plan is not a full dataset cohort")
    for record in (plan, completion):
        if record.get("dataset") != dataset or record.get("group") != group:
            raise ValueError(f"{dataset}/{group}: configuration identity mismatch")
    if plan.get("protocol") != protocol or plan.get("patients") != protocol["cohorts"][dataset]:
        raise ValueError(f"{dataset}/{group}: frozen protocol or cohort mismatch")
    if plan.get("LLM_enabled") is not protocol["groups"][group]["llm_enabled"]:
        raise ValueError(f"{dataset}/{group}: LLM mode mismatch")
    hashes = plan.get("source_hashes")
    if not isinstance(hashes, dict) or not hashes or any(snapshot.get(name) != digest for name, digest in hashes.items()):
        raise ValueError(f"{dataset}/{group}: run source hashes differ from batch snapshot")
    cohort = protocol["cohorts"][dataset]
    expected_windows = sum(min(protocol["max_windows"], patient["expected_windows"]) for patient in cohort)
    if (completion.get("patients") != len(cohort) or completion.get("logs") != len(cohort)
            or completion.get("windows") != expected_windows
            or len(list((output / "legacy_diagnostics").glob("*.windows.jsonl"))) != len(cohort)):
        raise ValueError(f"{dataset}/{group}: completion counts differ from the frozen cohort")
    if not (output / "metrics_summary.json").is_file():
        raise ValueError(f"{dataset}/{group}: official metrics summary is missing")
    return {"plan": plan, "completion": completion}


def _window_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record.get("record_type") == "window":
                    yield record


def _same(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _assert_no_truth_payload(value: Any, context: str) -> None:
    if isinstance(value, dict):
        if FORBIDDEN_EVIDENCE_KEYS.intersection(value):
            raise ValueError(f"{context}: ground-truth field found in a saved input/evidence payload")
        for nested in value.values():
            _assert_no_truth_payload(nested, context)
    elif isinstance(value, list):
        for nested in value:
            _assert_no_truth_payload(nested, context)


def _audit_alignment(output: Path, protocol: dict[str, Any]) -> dict[str, Any]:
    aligned_windows = streams = 0
    for dataset in DATASETS:
        for patient in protocol["cohorts"][dataset]:
            filename = f"{patient['patient_id']}_seg{patient['segment_id']}_intervention.windows.jsonl"
            paths = [output / group / dataset / "legacy_diagnostics" / filename for group in GROUPS]
            expected_windows = min(protocol["max_windows"], patient["expected_windows"])
            seen = 0
            for index, rows in enumerate(zip_longest(*(_window_rows(path) for path in paths))):
                context = f"{dataset}/{patient['patient_id']}/{index}"
                if any(row is None for row in rows):
                    raise ValueError(f"{context}: different window counts across configurations")
                rr, ecg, fused, llm = rows
                for row in rows:
                    for field in ("patient_id", "segment_id", "window_index", "offset_s", "window_duration_s",
                                  "truth_label", "raw_truth_labels", "vitals"):
                        if field not in row or not _same(row[field], rr[field]):
                            raise ValueError(f"{context}: {field} differs across configurations or is missing")
                    for field in ("vitals", "window_evidence", "af_detection_layer", "short_state"):
                        _assert_no_truth_payload(row.get(field), context)
                if rr["patient_id"] != patient["patient_id"] or rr["segment_id"] != patient["segment_id"]:
                    raise ValueError(f"{context}: wrong frozen stream identity")
                layers = [row["af_detection_layer"] for row in rows]
                for other in (layers[2], layers[3]):
                    if any(not _same(layers[0][name], other[name]) for name in ("rr_positive", "rr_rhythm_class")):
                        raise ValueError(f"{context}: RR branch differs between RR and fused groups")
                    if any(not _same(layers[1][name], other[name])
                           for name in ("ecg_positive", "ecg_entry_positive", "ecg_rhythm_class")):
                        raise ValueError(f"{context}: ECGFounder branch differs between model and fused groups")
                if not _same(layers[2], layers[3]) or not _same(fused["af_screening_layer"], llm["af_screening_layer"]):
                    raise ValueError(f"{context}: LLM changed detector evidence or deterministic screening")
                seen += 1
            if seen != expected_windows:
                raise ValueError(f"{dataset}/{patient['patient_id']}: wrong frozen window count")
            streams += 1
            aligned_windows += seen
    return {
        "passed": True, "streams": streams, "aligned_windows_per_group": aligned_windows,
        "checks": ["window and GT alignment", "identical extracted vitals", "identical RR branch",
                   "identical ECGFounder branch", "identical OR and OR+LLM detection and screening"],
        "ground_truth_payload_check": {
            "passed": True, "fields_checked": ["vitals", "window_evidence", "af_detection_layer", "short_state"],
            "forbidden_keys": sorted(FORBIDDEN_EVIDENCE_KEYS),
            "scope": "Persisted evidence only; model and LLM interface isolation also relies on source review and tests.",
        },
    }


def _fraction(numerator: int | float, denominator: int | float) -> str:
    return f"{100 * numerator / denominator:.3f}% ({numerator}/{denominator})" if denominator else f"N/A ({numerator}/0)"


def _results_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Camera-ready v2: full original-cohort reevaluation", "",
        "All four groups completed both frozen dataset cohorts. Rates pool counts across datasets.",
        "This is a reevaluation of the original cohort, not independent confirmation.", "",
        "| Configuration | Window AF accuracy | Episode condition coverage | Window alert FPR | Episode alert FNR | Candidate unmatched AF alerts/h |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        counts = summary["groups"][group]["counts"]
        hours = counts["known_gt_monitoring_seconds"] / 3600
        unmatched = counts["af_notification_non_af_windows"]
        cells = [
            GROUP_LABELS[group],
            _fraction(counts["correct_detection_windows"], counts["known_gt_windows"]),
            _fraction(counts["condition_covered_af_episodes"], counts["af_episodes"]),
            _fraction(unmatched, counts["gt_non_af_windows"]),
            _fraction(counts["missed_af_episodes"], counts["af_episodes"]),
            f"{unmatched / hours:.3f} ({unmatched}/{hours:.6f} h)" if hours else "N/A (0/0 h)",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "", "Every percentage includes its numerator/denominator. Unknown GT is excluded from evaluable denominators;",
        "unknown predictions with known GT remain errors. Short AF episodes remain in the episode denominator.",
        "Unmatched AF alerts/h uses all known-GT monitoring hours and remains a candidate supplementary metric.",
        "One emitted AF notification per window is possible in the current pipeline.", "",
        "## LLM execution accounting", "",
    ]
    for dataset in DATASETS:
        completion = summary["runs"][f"rr-ecgfounder-llm/{dataset}"]["completion"]
        lines.append(
            f"- {dataset}: {completion.get('LLM_attempts', 0)} actual attempts; "
            f"{completion.get('actual_failed_judge_evaluations', 0)} failed judge evaluations; "
            f"{completion.get('judge_cached_windows', 0)} cached windows."
        )
    lines += [
        "", "Run completion confirms processing completeness; individual LLM failures remain reported with the existing fallback.",
        "Saved model/LLM evidence was checked for GT fields; this check alone is not proof about every execution path.",
    ]
    return "\n".join(lines) + "\n"


def summarize_batch(output: Path, protocol: dict[str, Any], snapshot: dict[str, str]) -> dict[str, Any]:
    _assert_snapshot(snapshot)
    runs = {
        f"{group}/{dataset}": _verify_run(output / group / dataset, dataset, group, protocol, snapshot)
        for group in GROUPS for dataset in DATASETS
    }
    source_hashes = [record["plan"]["source_hashes"] for record in runs.values()]
    if any(hashes != source_hashes[0] for hashes in source_hashes[1:]):
        raise ValueError("Source hash inventories differ across runs")
    model_assets = [record["plan"]["ecgfounder"] for key, record in runs.items() if not key.startswith("rr/")]
    if any(assets != model_assets[0] for assets in model_assets[1:]):
        raise ValueError("ECGFounder assets or device differ across runs")
    llm_runs = [record for key, record in runs.items() if key.startswith("rr-ecgfounder-llm/")]
    llm_settings = [{key: record["plan"][key] for key in ("model", "temperature", "max_tokens")} for record in llm_runs]
    if any(settings != llm_settings[0] for settings in llm_settings[1:]):
        raise ValueError("LLM settings differ across dataset runs")
    llm_validity = []
    for record in llm_runs:
        completion = record["completion"]
        evaluations = completion.get("actual_judge_evaluation_windows", 0)
        failed = completion.get("actual_failed_judge_evaluations", 0)
        if evaluations > 0 and failed == evaluations:
            raise ValueError(f"{completion['dataset']}: every actual LLM evaluation failed; restore API access before claiming an LLM comparison")
        if failed > evaluations:
            raise ValueError("Invalid LLM execution counts")
        llm_validity.append({
            "dataset": completion["dataset"], "actual_evaluations": evaluations,
            "successful_evaluations": evaluations - failed, "failed_evaluations": failed,
            "status": "not_exercised" if evaluations == 0 else "partial_failures" if failed else "all_valid",
        })
    audit = _audit_alignment(output, protocol)
    groups = {}
    for group in GROUPS:
        logs = sorted((output / group).glob("*/legacy_diagnostics/*.windows.jsonl"))
        summary = summarize_camera_ready_logs(logs, confirmation_seconds=protocol["confirmation_seconds"])
        if (set(summary["per_dataset"]) != set(DATASETS)
                or summary["configuration_modes"] != [protocol["groups"][group]["mode"]]
                or summary["llm_enabled"] is not protocol["groups"][group]["llm_enabled"]):
            raise ValueError(f"{group}: combined metrics configuration mismatch")
        groups[group] = summary
    return {
        "schema_version": 1, "complete": True, "run_scope": "full_original_cohort",
        "created_at": _now(), "protocol": protocol, "source_snapshot": snapshot,
        "alignment_audit": audit, "llm_validity": llm_validity, "groups": groups, "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icentia-root", type=Path)
    parser.add_argument("--afppg-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--llm-mode", choices=("live",), help="Required explicit consent to real LLM API calls.")
    parser.add_argument("--status", type=Path, help="Read an existing batch directory's manifest without running anything.")
    args = parser.parse_args(argv)
    if args.status:
        print((args.status / "manifest.json").read_text())
        return 0
    if args.llm_mode != "live":
        parser.error("All four groups require explicit --llm-mode live; the LLM group makes real API calls.")
    if args.icentia_root is None or args.afppg_root is None or args.output_dir is None:
        parser.error("Supply --icentia-root, --afppg-root and a new --output-dir.")
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8.")
    roots = {"icentia11k": args.icentia_root.resolve(), "afppgecg": args.afppg_root.resolve()}
    if any(not path.is_dir() for path in roots.values()):
        parser.error("Both explicit local dataset roots must be available.")
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("The batch output directory must be new or empty.")
    protocol = json.loads(PROTOCOL_PATH.read_text())
    snapshot = _snapshot()
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir()
    manifest_path = output / "manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 1, "status": "preflight", "complete": False, "created_at": _now(),
        "output_dir": str(output), "workers": args.workers, "llm_mode": "live",
        "source_snapshot": snapshot, "protocol": protocol, "preflights": {}, "jobs": {},
    }
    lock = Lock()

    def update(section: str, key: str, **values: Any) -> None:
        with lock:
            manifest[section].setdefault(key, {}).update(values)
            manifest["updated_at"] = _now()
            _write_json(manifest_path, manifest)

    _write_json(manifest_path, manifest)
    try:
        for dataset in DATASETS:
            command = _command(dataset, roots[dataset], "ecgfounder", output / "ecgfounder" / dataset, preflight=True)
            log = output / "logs" / f"preflight_{dataset}.log"
            update("preflights", dataset, command=command, log=str(log), status="running", started_at=_now())
            _assert_snapshot(snapshot)
            code = _execute(command, log)
            update("preflights", dataset, returncode=code, status="complete" if code == 0 else "failed", finished_at=_now())
            if code:
                raise ValueError(f"Preflight failed for {dataset}; no formal run was started. See {log}.")
        _assert_snapshot(snapshot)
        manifest["status"] = "running"
        for group in GROUPS:
            for dataset in DATASETS:
                key = f"{group}/{dataset}"
                update("jobs", key, status="pending", output_dir=str(output / group / dataset))

        def run_job(group: str, dataset: str) -> bool:
            key = f"{group}/{dataset}"
            directory = output / group / dataset
            command = _command(dataset, roots[dataset], group, directory)
            log = output / "logs" / f"{group}_{dataset}.log"
            update("jobs", key, status="running", command=command, log=str(log), started_at=_now())
            try:
                _assert_snapshot(snapshot)
                code = _execute(command, log)
                if code:
                    raise ValueError(f"Subprocess returned {code}; see {log}.")
                _assert_snapshot(snapshot)
                run = _verify_run(directory, dataset, group, protocol, snapshot)
                update("jobs", key, status="complete", returncode=code, completion=run["completion"], finished_at=_now())
                return True
            except (OSError, ValueError, KeyError, TypeError) as exc:
                update("jobs", key, status="failed", error=str(exc), finished_at=_now())
                return False

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_job, group, dataset) for group in GROUPS for dataset in DATASETS]
            outcomes = [future.result() for future in as_completed(futures)]
        if not all(outcomes):
            raise ValueError("One or more formal runs failed; no combined successful result is published.")
        manifest["status"] = "auditing"
        _write_json(manifest_path, manifest)
        summary = summarize_batch(output, protocol, snapshot)
        _write_json(output / "four_group_summary.json", summary)
        (output / "results.md").write_text(_results_markdown(summary), encoding="utf-8")
        manifest.update(status="complete", complete=True, finished_at=_now(), summary=str(output / "four_group_summary.json"))
        _write_json(manifest_path, manifest)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        manifest.update(status="failed", complete=False, error=str(exc), finished_at=_now())
        _write_json(manifest_path, manifest)
        print(f"BATCH FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"BATCH COMPLETE: {output / 'results.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
