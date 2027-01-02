#!/usr/bin/env python3
"""Unified Nirmal benchmark CLI: plan, measure, validate, and render.

Examples (PowerShell, from the repository root):

    python benchmarks/run_benchmark.py plan --out D:\\benchmarks\\plan.json
    python benchmarks/run_benchmark.py measure --case ... --input ... `
        --model-artifact ... --read-only-root ... `
        --result-json ... --out ... --command -- <real benchmark command...>
    python benchmarks/run_benchmark.py validate D:\\benchmarks\\record.json
    python benchmarks/run_benchmark.py render --input D:\\benchmarks\\plan.json `
        --input D:\\benchmarks\\record.json --out D:\\benchmarks\\report.md

The measure command executes the supplied argument vector directly with
``shell=False``, hashes artifacts before/after the run, parses only genuine
stage result JSON, and refuses to publish a record when the command fails or a
result is missing or malformed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import uuid

from benchmark_cases import BenchmarkCase, build_plan, get_case
from benchmark_measure import (
    BenchmarkMeasurementError,
    build_disk_footprint,
    capture_hardware,
    file_identity,
    hash_input_artifacts,
    load_json_file,
    load_settings_json,
    probe_tool_versions,
    publish_json,
    redact_command_args,
    resolve_runtime,
    run_measured_command,
    validate_fresh_path,
    validate_output_path,
    is_within,
    verify_inputs_unchanged,
)
from benchmark_schema import (
    APPLICATIONS,
    MEASURED_STAGES,
    PLAN_TYPE,
    RECORD_TYPE,
    BenchmarkValidationError,
    build_measured_record,
    parse_stage_result,
    validate_plan,
    validate_record,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "--dry-run":
        raw_argv = ["plan", "--dry-run", *raw_argv[1:]]
    elif raw_argv and raw_argv[0] == "--validate-only":
        raw_argv = ["validate", *raw_argv[1:]]
    trailing_command: list[str] | None = None
    if "--" in raw_argv:
        separator = raw_argv.index("--")
        trailing_command = raw_argv[separator + 1 :]
        raw_argv = raw_argv[:separator]

    parser = argparse.ArgumentParser(
        description="Plan, measure, validate, and render reproducible Nirmal benchmark records.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="operation", required=True)

    plan = subparsers.add_parser(
        "plan",
        help="write NOT RUN records for the canonical benchmark case matrix",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    plan.add_argument("--case", action="append", default=None, help="canonical case id to include (repeatable)")
    plan.add_argument("--out", type=Path, default=None, help="plan JSON output path; stdout when omitted")
    plan.add_argument("--output-dir", type=Path, default=None, help="write benchmark-plan.json under this user-supplied directory")
    plan.add_argument("--dry-run", action="store_true", help="emit gated/skipped cases without executing a benchmark")
    plan.add_argument("--force", action="store_true", help="replace an existing plan JSON file")
    plan.add_argument("--read-only-root", action="append", default=[], help="directory that must not be written")

    measure = subparsers.add_parser(
        "measure",
        help="run one real benchmark command and publish a validated measured record",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    measure.add_argument("--case", required=True, help="benchmark case id")
    measure.add_argument("--title", default=None, help="record title; defaults to the canonical case title")
    measure.add_argument("--stage", choices=MEASURED_STAGES, default=None, help="stage parser contract")
    measure.add_argument("--application", choices=("nirmal", "kukkiri"), default=None, help="benchmarked application")
    measure.add_argument("--input", action="append", default=[], help="input media/artifact file to hash (repeatable)")
    measure.add_argument("--model-artifact", action="append", default=[], help="model weights artifact to hash (repeatable)")
    measure.add_argument("--metadata-artifact", action="append", default=[], help="model metadata artifact to hash (repeatable)")
    measure.add_argument("--output", action="append", default=[], help="declared output file produced by the command (repeatable)")
    measure.add_argument("--read-only-root", action="append", default=[], help="read-only root that outputs must stay outside (repeatable)")
    measure.add_argument("--output-dir", type=Path, default=None, help="user-supplied directory for default result and record JSON paths")
    measure.add_argument("--result-json", type=Path, default=None, help="fresh path where the command writes stage result JSON")
    measure.add_argument("--out", type=Path, default=None, help="fresh path for the validated benchmark record JSON")
    measure.add_argument("--temp-dir", type=Path, default=None, help="existing user-supplied temp directory to use and sample during the command")
    measure.add_argument("--dry-run", action="store_true", help="validate paths and print the command without executing it")
    measure.add_argument("--force", action="store_true", help="replace an existing --out record JSON file")
    measure.add_argument("--settings-json", type=Path, default=None, help="optional JSON object overriding/adding benchmark settings")
    measure.add_argument("--runtime-exe", type=Path, default=None, help="optional benchmark runtime interpreter to probe for versions")
    measure.add_argument("--timeout-seconds", type=float, default=None, help="optional command timeout in seconds")
    measure.add_argument(
        "--sample-interval-seconds",
        type=float,
        default=0.05,
        help="process memory sampling interval in seconds",
    )
    measure.add_argument("--note", action="append", default=[], help="free-form note to record with the run (repeatable)")
    measure.add_argument(
        "--command",
        nargs=argparse.REMAINDER,
        default=[],
        help="real benchmark command after -- (executed without a shell)",
    )

    validate = subparsers.add_parser(
        "validate",
        help="validate benchmark record JSON, plan JSON, or arrays of records",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    validate.add_argument("paths", nargs="+", type=Path, help="JSON files to validate")
    validate.add_argument("--verify-artifacts", action="store_true", help="also hash every artifact path and compare it with recorded provenance")

    render = subparsers.add_parser(
        "render",
        help="render validated records/plans as markdown without fabricating comparisons",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    render.add_argument("--input", action="append", type=Path, required=True, help="record, plan, or record-array JSON (repeatable)")
    render.add_argument("--out", type=Path, default=None, help="markdown output path; stdout when omitted")
    render.add_argument("--force", action="store_true", help="replace an existing markdown output file")
    render.add_argument("--read-only-root", action="append", default=[], help="directory that must not be written")

    compare = subparsers.add_parser(
        "compare",
        help="publish a comparison only from matching measured Nirmal and Kukkiri records",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    compare.add_argument("--nirmal", type=Path, required=True, help="measured Nirmal record JSON")
    compare.add_argument("--kukkiri", type=Path, required=True, help="measured Kukkiri record JSON")
    compare.add_argument("--out", type=Path, default=None, help="markdown output path; stdout when omitted")
    compare.add_argument("--force", action="store_true", help="replace an existing markdown output file")
    compare.add_argument("--read-only-root", action="append", default=[], help="directory that must not be written")
    args = parser.parse_args(raw_argv)
    if trailing_command is not None:
        if args.operation != "measure":
            parser.error("-- command separator is only valid for the measure subcommand")
        if args.command:
            parser.error("--command accepts a command either after -- or as trailing arguments, not both")
        args.command = trailing_command
    return args


def _strip_command_prefix(parts: list[str]) -> list[str]:
    if parts and parts[0] == "--":
        return parts[1:]
    return list(parts)


def _resolve_measure_metadata(
    args: argparse.Namespace,
) -> tuple[str, str, str, str, BenchmarkCase | None]:
    try:
        case = get_case(args.case)
    except KeyError:
        case = None
    if case is not None:
        if args.stage is not None and args.stage != case.stage:
            raise ValueError(
                f"--stage {args.stage} does not match canonical case stage {case.stage}"
            )
        if args.application is not None and args.application != case.application:
            raise ValueError(
                f"--application {args.application} does not match canonical case application {case.application}"
            )
        stage = args.stage or case.stage
        application = args.application or case.application
        title = args.title or case.title
    else:
        if args.stage is None:
            raise ValueError("--stage is required when --case is not a canonical case id")
        stage = args.stage
        application = args.application or "nirmal"
        title = args.title or args.case
    if application == "comparison":
        raise ValueError(
            "comparison cases cannot be measured directly; measure per-application records first"
        )
    if application not in APPLICATIONS:
        raise ValueError(f"invalid application {application!r}")
    if stage not in MEASURED_STAGES:
        raise ValueError(
            f"stage {stage!r} has no measured schema v1 result contract; leave it NOT RUN"
        )
    return args.case, title, stage, application, case


def _run_plan(args: argparse.Namespace) -> int:
    plan = build_plan(args.case if args.case else None)
    if args.out is not None and args.output_dir is not None:
        raise ValueError("use either --out or --output-dir, not both")
    requested_output = args.out
    if args.output_dir is not None:
        requested_output = args.output_dir / "benchmark-plan.json"
    read_only_roots = [Path(root).expanduser().resolve(strict=False) for root in args.read_only_root]
    if requested_output is None:
        print(json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
        return 0
    output = validate_output_path(requested_output, force=args.force, read_only_roots=read_only_roots)
    publish_json(output, plan, force=args.force)
    print(json.dumps({
        "plan_path": str(output),
        "document_type": PLAN_TYPE,
        "records": len(plan["records"]),
        "statuses": sorted({record["status"] for record in plan["records"]}),
    }, sort_keys=True))
    return 0


def _run_measure(args: argparse.Namespace) -> int:
    case_id, title, stage, application, case = _resolve_measure_metadata(args)
    command = _strip_command_prefix(args.command)
    if not command:
        raise ValueError("--command requires a benchmark command after --")
    if args.timeout_seconds is not None and (
        not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0
    ):
        raise ValueError("--timeout-seconds must be a positive finite number")
    if not math.isfinite(args.sample_interval_seconds) or args.sample_interval_seconds <= 0:
        raise ValueError("--sample-interval-seconds must be a positive finite number")
    if not args.input:
        raise ValueError("measure requires at least one --input artifact")
    if case is not None and not args.dry_run:
        if case.execution_state in ("gated", "skipped"):
            raise ValueError(
                f"canonical case {case_id!r} is {case.execution_state}; "
                "only a ready canonical case can produce a measured record"
            )
        if case.execution_state != "ready":
            raise ValueError(
                f"canonical case {case_id!r} has invalid measurement state "
                f"{case.execution_state!r}; expected 'ready'"
            )
        if case.requires_model_artifact and not args.model_artifact:
            raise ValueError(
                f"ready model-dependent canonical case {case_id!r} requires "
                "at least one --model-artifact"
            )

    output_dir: Path | None = None
    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve(strict=False)
        if output_dir.exists() and not output_dir.is_dir():
            raise ValueError(f"--output-dir is not a directory: {output_dir}")
    result_arg = args.result_json or (output_dir / "stage-result.json" if output_dir is not None else None)
    out_arg = args.out or (output_dir / "benchmark-record.json" if output_dir is not None else None)
    if result_arg is None or out_arg is None:
        raise ValueError("provide --output-dir or both --result-json and --out")
    command = [
        item.replace("{output_dir}", str(output_dir) if output_dir is not None else "{output_dir}")
        .replace("{result_json}", str(result_arg))
        for item in command
    ]
    display_command = redact_command_args(command)

    read_only_roots = [Path(root).expanduser().resolve(strict=False) for root in args.read_only_root]
    temp_root: Path | None = None
    if args.temp_dir is not None:
        temp_root = args.temp_dir.expanduser().resolve(strict=True)
        if not temp_root.is_dir():
            raise ValueError(f"--temp-dir is not a directory: {temp_root}")
        for root in read_only_roots:
            if is_within(temp_root, root):
                raise ValueError(f"--temp-dir must be outside read-only root {root}")
    entries: list[tuple[str, str | Path]] = []
    entries.extend(("input", path) for path in args.input)
    entries.extend(("model", path) for path in args.model_artifact)
    entries.extend(("model_metadata", path) for path in args.metadata_artifact)
    pending = hash_input_artifacts(entries)
    if (
        case is not None
        and not args.dry_run
        and case.requires_model_artifact
        and not any(item.role == "model" and item.identity["size_bytes"] > 0 for item in pending)
    ):
        raise ValueError(
            f"ready model-dependent canonical case {case_id!r} requires a non-empty model artifact file"
        )
    protected_inputs = [item.path for item in pending]

    raw_out = Path(out_arg).expanduser().resolve(strict=False)
    raw_result = Path(result_arg).expanduser().resolve(strict=False)
    raw_outputs = [Path(path).expanduser().resolve(strict=False) for path in args.output]
    if len({os.path.normcase(str(path)) for path in raw_outputs}) != len(raw_outputs):
        raise ValueError("duplicate declared --output path")

    result_json = validate_fresh_path(
        raw_result,
        label="stage result JSON",
        protected_paths=[*protected_inputs, raw_out, *raw_outputs],
        read_only_roots=read_only_roots,
    )
    declared_outputs: list[Path] = []
    for raw_output in raw_outputs:
        declared_outputs.append(
            validate_fresh_path(
                raw_output,
                label="declared stage output",
                protected_paths=[*protected_inputs, raw_out, result_json, *declared_outputs],
                read_only_roots=read_only_roots,
            )
        )
    output = validate_output_path(
        raw_out,
        force=args.force,
        protected_paths=[*protected_inputs, result_json, *declared_outputs],
        read_only_roots=read_only_roots,
    )

    cli_settings: dict[str, object] | None = None
    if args.settings_json is not None:
        cli_settings = load_settings_json(args.settings_json)

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "execution": "not_started",
            "case_id": case_id,
            "stage": stage,
            "application": application,
            "command": display_command,
            "input_paths": [item.path for item in pending],
            "result_json_path": str(result_json),
            "record_path": str(output),
            "output_dir": str(output_dir) if output_dir is not None else None,
            "temp_dir": str(temp_root) if temp_root is not None else None,
        }, sort_keys=True, ensure_ascii=False))
        return 0

    hardware = capture_hardware()
    tools = probe_tool_versions()
    run = run_measured_command(
        command,
        timeout_seconds=args.timeout_seconds,
        sample_interval_seconds=args.sample_interval_seconds,
        temp_dir=temp_root,
        env=(
            dict(os.environ, TMP=str(temp_root), TEMP=str(temp_root), TMPDIR=str(temp_root))
            if temp_root is not None else None
        ),
    )
    if run["exit_code"] != 0:
        raise BenchmarkMeasurementError(
            f"benchmark command exited with code {run['exit_code']}; no measured record was published"
        )
    verify_inputs_unchanged(pending)
    if not result_json.is_file():
        raise BenchmarkMeasurementError(
            f"benchmark command did not produce the declared stage result JSON: {result_json}"
        )
    payload = load_json_file(result_json)
    parsed = parse_stage_result(stage, payload)

    output_artifacts: list[dict[str, object]] = []
    for path in declared_outputs:
        if not path.is_file():
            raise BenchmarkMeasurementError(
                f"benchmark command did not produce the declared stage output: {path}"
            )
        output_artifacts.append(file_identity(path, role="output"))
    result_artifact = file_identity(result_json, role="result")
    artifacts = [item.identity for item in pending] + output_artifacts + [result_artifact]

    runtime = resolve_runtime(
        parsed["reported_software"],
        runtime_executable=args.runtime_exe,
        tools=tools,
    )
    settings: dict[str, object] = dict(parsed["settings"] or {})
    if cli_settings:
        settings.update(cli_settings)
    timing = {
        "wall_seconds": run["wall_seconds"],
        "command_exit_code": run["exit_code"],
        "reported": dict(parsed["reported_timing"]),
    }
    run_id = f"run-{uuid.uuid4()}"
    record = build_measured_record(
        run_id=run_id,
        case_id=case_id,
        title=title,
        stage=stage,
        application=application,
        command=display_command,
        started_at=run["started_at"],
        completed_at=run["completed_at"],
        generated_at=run["completed_at"],
        hardware=hardware,
        runtime=runtime,
        artifacts=artifacts,
        settings=settings,
        timing=timing,
        parsed=parsed,
        memory=run["memory"],
        disk_footprint=build_disk_footprint(artifacts, peak_temp_dir=run["peak_temp_dir"]),
        notes=list(args.note),
    )
    publish_json(output, record, force=args.force)
    print(json.dumps({
        "record_path": str(output),
        "run_id": run_id,
        "status": record["status"],
        "case_id": case_id,
        "stage": stage,
        "application": application,
        "wall_seconds": record["timing"]["wall_seconds"],
        "frames_per_second": record["throughput"]["frames_per_second"],
        "source_frames": record["frames"]["source_frames"],
        "skipped_frames": record["frames"]["skipped_frames"],
    }, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


def _load_document(path: Path) -> tuple[str, list[dict[str, object]]]:
    payload = load_json_file(path)
    if isinstance(payload, dict):
        if payload.get("record_type") == RECORD_TYPE:
            validate_record(payload)
            return "record", [payload]
        if payload.get("document_type") == PLAN_TYPE:
            validate_plan(payload)
            return "plan", list(payload["records"])
        raise BenchmarkValidationError(
            "JSON object is neither a benchmark record nor a benchmark plan"
        )
    if isinstance(payload, list):
        if not payload:
            raise BenchmarkValidationError("JSON array of records must not be empty")
        for index, record in enumerate(payload):
            try:
                validate_record(record)
            except BenchmarkValidationError as exc:
                raise BenchmarkValidationError(f"record[{index}]: {exc}") from exc
        return "record_list", list(payload)
    raise BenchmarkValidationError("JSON document must be an object or array of records")


def _run_validate(args: argparse.Namespace) -> int:
    summaries: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    record_count = 0
    for path in args.paths:
        try:
            kind, records = _load_document(path)
            if args.verify_artifacts:
                for record in records:
                    if record["status"] != "measured":
                        continue
                    for artifact in record["artifacts"]:
                        identity = file_identity(artifact["path"], role=artifact["role"])
                        if identity["sha256"] != artifact["sha256"] or identity["size_bytes"] != artifact["size_bytes"]:
                            raise BenchmarkValidationError(
                                f"artifact provenance mismatch for {artifact['path']}"
                            )
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        summaries.append({"path": str(path), "kind": kind, "records": len(records)})
        record_count += len(records)
    if errors:
        print(
            json.dumps({"valid": False, "errors": errors}, indent=2, sort_keys=True, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    print(json.dumps({
        "valid": True,
        "validation": "strict-python-schema",
        "documents": summaries,
        "records": record_count,
    }, sort_keys=True, ensure_ascii=False))
    return 0


def _single_measured_record(path: Path, application: str) -> dict[str, object]:
    kind, records = _load_document(path)
    if kind != "record" or len(records) != 1:
        raise BenchmarkValidationError(f"{application} comparison input must be one record document")
    record = records[0]
    if record["status"] != "measured":
        raise BenchmarkValidationError(f"{application} comparison input is not a measured run")
    if record["application"] != application:
        raise BenchmarkValidationError(f"comparison input must have application {application}")
    return record


def render_comparison(nirmal: dict[str, object], kukkiri: dict[str, object]) -> str:
    """Render metrics only after both measured records pass provenance alignment checks."""

    validate_record(nirmal)
    validate_record(kukkiri)
    if nirmal["status"] != "measured" or kukkiri["status"] != "measured":
        raise BenchmarkValidationError("comparison requires two measured records")
    if nirmal["application"] != "nirmal" or kukkiri["application"] != "kukkiri":
        raise BenchmarkValidationError("comparison requires one measured Nirmal and one measured Kukkiri record")
    if nirmal["stage"] != kukkiri["stage"]:
        raise BenchmarkValidationError("comparison records must measure the same stage")
    if nirmal["stage"] == "end_to_end":
        raise BenchmarkValidationError("schema v1 has no measured end_to_end contract")

    def json_values_equal(left: object, right: object) -> bool:
        if type(left) is not type(right):
            return False
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(
                json_values_equal(left[key], right[key]) for key in left
            )
        if isinstance(left, list):
            return len(left) == len(right) and all(
                json_values_equal(left_item, right_item)
                for left_item, right_item in zip(left, right)
            )
        return left == right

    def input_fingerprints(record: dict[str, object]) -> list[tuple[int, str]]:
        return sorted(
            (artifact["size_bytes"], artifact["sha256"])
            for artifact in record["artifacts"]
            if artifact["role"] == "input"
        )
    if not input_fingerprints(nirmal) or input_fingerprints(nirmal) != input_fingerprints(kukkiri):
        raise BenchmarkValidationError("comparison records must use identical input artifact size and SHA-256")
    if not json_values_equal(nirmal["settings"], kukkiri["settings"]):
        raise BenchmarkValidationError("comparison records must use identical settings")
    hardware_keys = (
        "platform",
        "os",
        "cpu_model",
        "cpu_count",
        "ram_total",
        "gpus",
        "gpu_probe",
    )
    if any(
        not json_values_equal(nirmal["hardware"].get(key), kukkiri["hardware"].get(key))
        for key in hardware_keys
    ):
        raise BenchmarkValidationError("comparison records must use identical hardware")
    if nirmal["frames"]["source_frames"] != kukkiri["frames"]["source_frames"]:
        raise BenchmarkValidationError("comparison records must report identical frames.source_frames")

    nr = nirmal["timing"]["wall_seconds"]
    kr = kukkiri["timing"]["wall_seconds"]
    ratio = nr / kr
    return "\n".join([
        "# Measured benchmark comparison",
        "",
        f"Stage: `{nirmal['stage']}`",
        f"Fixture SHA-256: `{input_fingerprints(nirmal)[0][1]}`",
        f"Settings: `{json.dumps(nirmal['settings'], sort_keys=True, ensure_ascii=False)}`",
        "",
        "| Metric | Nirmal | Kukkiri |",
        "| --- | ---: | ---: |",
        f"| Wall time (s) | {nr:.6f} | {kr:.6f} |",
        f"| Nirmal / Kukkiri wall-time ratio | {ratio:.6f} | — |",
        f"| Source frames | {nirmal['frames']['source_frames']} | {kukkiri['frames']['source_frames']} |",
        f"| Frames/s | {nirmal['throughput']['frames_per_second']:.6f} | {kukkiri['throughput']['frames_per_second']:.6f} |",
        f"| Peak RAM bytes | {nirmal['memory']['peak_ram']['value']} | {kukkiri['memory']['peak_ram']['value']} |",
        f"| Peak VRAM bytes | {nirmal['memory']['peak_vram']['value']} | {kukkiri['memory']['peak_vram']['value']} |",
        f"| Quality status | {nirmal['quality']['status']} | {kukkiri['quality']['status']} |",
        "",
        f"Nirmal run: `{nirmal['run_id']}`; Kukkiri run: `{kukkiri['run_id']}`.",
        (
            "Both records passed harness validation and use matching input hashes, settings, "
            "hardware, and source frame counts."
        ),
        "",
    ])


def _run_compare(args: argparse.Namespace) -> int:
    nirmal = _single_measured_record(args.nirmal, "nirmal")
    kukkiri = _single_measured_record(args.kukkiri, "kukkiri")
    markdown = render_comparison(nirmal, kukkiri)
    if args.out is None:
        sys.stdout.write(markdown)
        return 0
    read_only_roots = [Path(root).expanduser().resolve(strict=False) for root in args.read_only_root]
    output = validate_output_path(args.out, force=args.force, read_only_roots=read_only_roots)
    _publish_text(output, markdown, force=args.force)
    print(json.dumps({"comparison_path": str(output), "status": "measured", "stage": nirmal["stage"]}, sort_keys=True))
    return 0


def _escape_table_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _measurement_text(measurement: dict[str, object]) -> str:
    if measurement["value"] is None:
        return f"unavailable ({measurement['reason']})"
    return f"{measurement['value']} bytes [{measurement['method']}]"


def _render_record(record: dict[str, object]) -> list[str]:
    lines: list[str] = []
    status_label = str(record["execution_state"]).upper()
    lines.append(
        f"### `{record['case_id']}` — {record['title']} "
        f"({record['application']} / {record['stage']}) — {status_label}"
    )
    lines.append("")
    if record["status"] == "not_run":
        lines.append(f"- Status: `{status_label}` (NOT RUN)")
        lines.append("- Prerequisites:")
        for prerequisite in record["prerequisites"]:
            lines.append(f"  - {prerequisite}")
        notes = record.get("notes") or []
        if notes:
            lines.append("- Notes:")
            for note in notes:
                lines.append(f"  - {note}")
        lines.append("")
        return lines

    lines.append(f"- Run ID: `{record['run_id']}`")
    lines.append(f"- Generated at: `{record['generated_at']}` ({record['started_at']} to {record['completed_at']})")
    timing = record["timing"]
    throughput = record["throughput"]
    lines.append(f"- Wall time: {timing['wall_seconds']:.6f} s (wrapper command wall time, exit code {timing['command_exit_code']})")
    lines.append(
        f"- Throughput: {throughput['frames_per_second']:.6f} source frames/s "
        f"({throughput['basis']})"
    )
    if throughput["stage_reported_frames_per_second"] is not None:
        lines.append(
            f"- Stage-reported throughput: {throughput['stage_reported_frames_per_second']:.6f} source frames/s "
            f"({throughput['stage_reported_basis']})"
        )
    if throughput["detector_calls"] is not None:
        lines.append(
            f"- Detector calls: {throughput['detector_calls']} "
            f"(rate: {throughput['detector_calls_per_second']})"
        )
    frames = record["frames"]
    breakdown = ", ".join(f"{key}={value}" for key, value in sorted(frames["skipped_breakdown"].items()))
    lines.append(
        f"- Frames: source={frames['source_frames']}, processed={frames['processed_frames']}, "
        f"skipped={frames['skipped_frames']}"
        + (f" ({breakdown})" if breakdown else "")
    )
    lines.append(f"- Peak process RAM: {_measurement_text(record['memory']['peak_ram'])}")
    lines.append(f"- Peak VRAM: {_measurement_text(record['memory']['peak_vram'])}")
    disk = record["disk_footprint"]
    lines.append(
        f"- Disk footprint: total={disk['total_bytes']} bytes "
        f"(input={disk['input_bytes']}, model={disk['model_bytes']}, output={disk['output_bytes']})"
    )
    lines.append(f"- Peak temp directory footprint: {_measurement_text(disk['peak_temp_dir'])}")
    quality = record["quality"]
    if quality["status"] == "not_applicable":
        lines.append("- Quality: not_applicable")
    else:
        lines.append(
            f"- Quality: status={quality['status']}, thresholds_calibrated={quality['thresholds_calibrated']}"
        )
        for name, metric in sorted(quality["metrics"].items()):
            value = "null" if metric["value"] is None else f"{metric['value']}"
            lines.append(
                f"  - `{name}`: value={value}, status={metric['status']}, "
                f"threshold={metric['threshold']}, reason={metric['reason']}"
            )
    hardware = record["hardware"]
    gpu_text = (
        "; ".join(
            f"GPU {gpu['index']}: {gpu['name']} ({gpu['total_vram_bytes']} bytes VRAM, driver {gpu['driver_version']}, cc {gpu['compute_capability']})"
            for gpu in hardware["gpus"]
        )
        if hardware["gpus"]
        else f"unavailable ({hardware['gpu_probe']['reason']})"
    )
    lines.append(
        f"- Hardware: {hardware['os']} / {hardware['platform']}; CPU {hardware['cpu_model']} "
        f"x{hardware['cpu_count']}; RAM total {hardware['ram_total']['value']} bytes "
        f"[{hardware['ram_total']['method']}]; {gpu_text}"
    )
    runtime = record["runtime"]
    packages = ", ".join(f"{name}=={version}" for name, version in sorted(runtime["packages"].items()))
    lines.append(
        f"- Runtime: source={runtime['source']}, Python {runtime['python']} "
        f"({runtime['implementation']}, {runtime['executable']}); packages: {packages or 'none reported'}"
    )
    lines.append("- Artifacts:")
    for artifact in record["artifacts"]:
        lines.append(
            f"  - `{artifact['role']}` `{artifact['path']}` "
            f"({artifact['size_bytes']} bytes, sha256 `{artifact['sha256']}`)"
        )
    lines.append("- Stage result summary: `" + json.dumps(record["result"], sort_keys=True) + "`")
    lines.append("- Command:")
    lines.append("")
    lines.append("```text")
    lines.append(" ".join(redact_command_args(record["command"])))
    lines.append("```")
    notes = record.get("notes") or []
    if notes:
        lines.append("- Notes:")
        for note in notes:
            lines.append(f"  - {note}")
    lines.append("")
    return lines


def render_markdown(records: list[dict[str, object]], *, source_documents: list[str] | None = None) -> str:
    """Render validated benchmark records as markdown without inventing comparisons."""

    lines: list[str] = [
        "# Nirmal benchmark results",
        "",
        "Rendered from validated benchmark records only. `GATED` and `SKIPPED` rows contain no measured values.",
        "No Nirmal-versus-Kukkiri ratio is computed here: a head-to-head comparison requires",
        "measured records for both real applications on identical fixtures and settings.",
        "",
    ]
    if source_documents:
        lines.append("Source documents:")
        for source in source_documents:
            lines.append(f"- `{source}`")
        lines.append("")
    lines.extend([
        "## Summary",
        "",
        "| Case ID | Stage | Application | State | Wall time (s) | Throughput (source frames/s) | Source frames | Processed frames | Skipped frames | Quality |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for record in records:
        case_id = _escape_table_cell(str(record["case_id"]))
        if record["status"] == "not_run":
            lines.append(
                f"| `{case_id}` | {record['stage']} | {record['application']} | {record['execution_state'].upper()} "
                "| — | — | — | — | — | — |"
            )
        else:
            timing = record["timing"]
            throughput = record["throughput"]
            frames = record["frames"]
            quality = record["quality"]
            lines.append(
                f"| `{case_id}` | {record['stage']} | {record['application']} | MEASURED "
                f"| {timing['wall_seconds']:.6f} | {throughput['frames_per_second']:.6f} "
                f"| {frames['source_frames']} | {frames['processed_frames']} "
                f"| {frames['skipped_frames']} | {quality['status']} |"
            )
    lines.extend(["", "## Case records", ""])
    for record in records:
        lines.extend(_render_record(record))
    return "\n".join(lines).rstrip() + "\n"


def _publish_text(output: Path, text: str, *, force: bool) -> None:
    if not force and output.exists():
        raise FileExistsError(f"output already exists (pass --force to replace it): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if force:
            os.replace(temporary_path, output)
        else:
            os.rename(temporary_path, output)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _run_render(args: argparse.Namespace) -> int:
    records: list[dict[str, object]] = []
    sources: list[str] = []
    for path in args.input:
        kind, loaded = _load_document(path)
        records.extend(loaded)
        sources.append(f"{path} ({kind}, {len(loaded)} record(s))")
    markdown = render_markdown(records, source_documents=sources)
    if args.out is None:
        sys.stdout.write(markdown)
        return 0
    read_only_roots = [Path(root).expanduser().resolve(strict=False) for root in args.read_only_root]
    output = validate_output_path(args.out, force=args.force, read_only_roots=read_only_roots)
    _publish_text(output, markdown, force=args.force)
    print(json.dumps({
        "report_path": str(output),
        "records": len(records),
        "not_run": sum(1 for record in records if record["status"] == "not_run"),
        "measured": sum(1 for record in records if record["status"] == "measured"),
    }, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.operation == "plan":
            return _run_plan(args)
        if args.operation == "measure":
            return _run_measure(args)
        if args.operation == "validate":
            return _run_validate(args)
        if args.operation == "render":
            return _run_render(args)
        if args.operation == "compare":
            return _run_compare(args)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        print(f"{args.operation} failed: {exc}", file=sys.stderr)
        return 2
    raise AssertionError(f"unhandled operation {args.operation!r}")


if __name__ == "__main__":
    raise SystemExit(main())
