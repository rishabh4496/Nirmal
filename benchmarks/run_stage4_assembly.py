#!/usr/bin/env python3
"""Run a Stage 4 assembly diagnostic from supplied Stage 2/3 artifacts.

Checkpoint JSON and RGB spill files are not independently authenticated as
products of Stage 2/3. This driver can report the elapsed assembly operation,
but its output is diagnostic-only and cannot be used as product performance
evidence. Missing or mismatched evidence produces a schema-valid gated record.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

from benchmark_measure import publish_json, sha256_file
from benchmark_schema import STAGE4_DIAGNOSTIC_SCOPE, build_not_run_record

from nirmal.core.errors import NirmalError
from nirmal.muxer.frame_mux import FrameMuxConfig, FrameMuxResult, ReplacementFrameStore
from nirmal.muxer.verified import assemble_verified_output
from nirmal.restore.decode import probe_video_stream
from nirmal.verifier import (
    CheckStatus,
    MetricCheck,
    RetryRecommendation,
    VerificationResult,
    VerificationStatus,
)


CASE_ID = "nirmal.stage4.assemble.representative"
TITLE = "Stage 4 verified frame assembly on representative clips"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FRAME_NAME = re.compile(r"^frame_([0-9]{8,})\.rgb$")


class Stage4BenchmarkPrerequisiteError(ValueError):
    """Raised when supplied artifacts cannot authorize a Stage 4 run."""


def _strict_json(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON value {value!r} is not allowed")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def _parse_verification_result(value: Any, *, source_sha256: str) -> VerificationResult:
    if not isinstance(value, dict):
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint contains a malformed verification result")
    if value.get("source_sha256") != source_sha256:
        raise Stage4BenchmarkPrerequisiteError(
            "Stage 3 result source SHA-256 does not match the supplied source media"
        )

    frame_count = value.get("frame_count")
    start_frame = value.get("start_frame")
    end_frame = value.get("end_frame")
    calibrated = value.get("thresholds_calibrated")
    if (
        isinstance(frame_count, bool)
        or not isinstance(frame_count, int)
        or frame_count <= 0
        or isinstance(start_frame, bool)
        or not isinstance(start_frame, int)
        or start_frame < 0
        or isinstance(end_frame, bool)
        or end_frame != start_frame + frame_count - 1
        or not isinstance(calibrated, bool)
    ):
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint contains an invalid verified frame range")

    raw_metrics = value.get("metrics")
    if not isinstance(raw_metrics, dict) or not raw_metrics:
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint is missing verification metrics")
    metrics: dict[str, MetricCheck] = {}
    for name, raw_metric in raw_metrics.items():
        if not isinstance(name, str) or not isinstance(raw_metric, dict):
            raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint contains malformed metrics")
        try:
            status = CheckStatus(raw_metric.get("status"))
        except (TypeError, ValueError) as exc:
            raise Stage4BenchmarkPrerequisiteError(f"Stage 3 metric {name!r} has an invalid status") from exc
        metric_value = raw_metric.get("value")
        threshold = raw_metric.get("threshold")
        for label, number in (("value", metric_value), ("threshold", threshold)):
            if number is not None and (
                isinstance(number, bool)
                or not isinstance(number, (int, float))
                or not math.isfinite(float(number))
            ):
                raise Stage4BenchmarkPrerequisiteError(f"Stage 3 metric {name!r} has an invalid {label}")
        if metric_value is None and status is not CheckStatus.UNAVAILABLE:
            raise Stage4BenchmarkPrerequisiteError(
                f"Stage 3 metric {name!r} must have a value unless its status is unavailable"
            )
        if metric_value is not None and status is CheckStatus.UNAVAILABLE:
            raise Stage4BenchmarkPrerequisiteError(
                f"Stage 3 metric {name!r} must have a null value when its status is unavailable"
            )
        reason = raw_metric.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise Stage4BenchmarkPrerequisiteError(f"Stage 3 metric {name!r} has an invalid reason")
        metrics[name] = MetricCheck(status=status, value=metric_value, threshold=threshold, reason=reason)

    raw_retry = value.get("retry")
    if not isinstance(raw_retry, dict):
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint is missing its retry result")
    recommended = raw_retry.get("recommended")
    retries_used = raw_retry.get("retries_used")
    max_retries = raw_retry.get("max_retries")
    retry_reason = raw_retry.get("reason")
    if (
        not isinstance(recommended, bool)
        or isinstance(retries_used, bool)
        or not isinstance(retries_used, int)
        or retries_used < 0
        or isinstance(max_retries, bool)
        or not isinstance(max_retries, int)
        or max_retries < 0
        or not isinstance(retry_reason, str)
    ):
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint contains an invalid retry result")
    if retries_used > max_retries:
        raise Stage4BenchmarkPrerequisiteError("Stage 3 retry result retries_used must not exceed max_retries")

    try:
        status = VerificationStatus(value.get("status"))
    except (TypeError, ValueError) as exc:
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint contains an invalid verification status") from exc
    if status is VerificationStatus.PASS and recommended:
        raise Stage4BenchmarkPrerequisiteError(
            "Stage 3 checkpoint cannot mark a span PASS while retry is recommended"
        )
    return VerificationResult(
        status=status,
        metrics=metrics,
        frame_count=frame_count,
        retry=RetryRecommendation(
            recommended=recommended,
            retries_used=retries_used,
            max_retries=max_retries,
            reason=retry_reason,
        ),
        thresholds_calibrated=calibrated,
        start_frame=start_frame,
        source_sha256=source_sha256,
    )


def _load_stage3_checkpoint(path: Path, *, source_sha256: str) -> tuple[tuple[VerificationResult, ...], dict[int, str], str, bool]:
    try:
        payload = _strict_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise Stage4BenchmarkPrerequisiteError(f"Stage 3 report is not readable valid JSON: {exc}") from exc
    version = payload.get("checkpoint_version") if isinstance(payload, dict) else None
    if (
        not isinstance(payload, dict)
        or isinstance(version, bool)
        or not isinstance(version, int)
        or version != 1
        or payload.get("complete") is not True
    ):
        raise Stage4BenchmarkPrerequisiteError(
            "Stage 3 report must be a complete version 1 verification checkpoint"
        )
    report_source_sha256 = payload.get("source_sha256")
    if not isinstance(report_source_sha256, str) or not _SHA256.fullmatch(report_source_sha256):
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint has no valid source SHA-256")
    if report_source_sha256 != source_sha256:
        raise Stage4BenchmarkPrerequisiteError(
            "Stage 3 checkpoint source SHA-256 does not match the supplied source media"
        )

    raw_results = payload.get("results")
    if not isinstance(raw_results, list) or not raw_results:
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint must contain one or more PASS results")
    results: list[VerificationResult] = []
    for item in raw_results:
        if not isinstance(item, dict):
            raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint contains a malformed span result")
        result = _parse_verification_result(item, source_sha256=source_sha256)
        if result.status is not VerificationStatus.PASS:
            raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint contains a non-PASS span result")
        results.append(result)

    raw_digests = payload.get("replacement_sha256_by_frame")
    if not isinstance(raw_digests, dict) or not raw_digests:
        raise Stage4BenchmarkPrerequisiteError(
            "Stage 3 checkpoint must bind replacement frame indices to SHA-256 digests"
        )
    digests: dict[int, str] = {}
    for raw_index, digest in raw_digests.items():
        if (
            not isinstance(raw_index, str)
            or not raw_index.isdecimal()
            or str(int(raw_index)) != raw_index
            or not isinstance(digest, str)
            or not _SHA256.fullmatch(digest)
        ):
            raise Stage4BenchmarkPrerequisiteError("Stage 3 replacement digest map is malformed")
        digests[int(raw_index)] = digest

    span_ranges = sorted((result.start_frame, result.end_frame) for result in results)
    expected_frame_count = sum(end - start + 1 for start, end in span_ranges)
    if expected_frame_count != len(digests):
        raise Stage4BenchmarkPrerequisiteError(
            "Stage 3 replacement digest map does not exactly match verified span coverage"
        )
    previous_end = -1
    digest_indices = iter(sorted(digests))
    for start_frame, end_frame in span_ranges:
        if start_frame <= previous_end:
            raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint contains overlapping span frame ranges")
        for frame_index in range(start_frame, end_frame + 1):
            if next(digest_indices, None) != frame_index:
                raise Stage4BenchmarkPrerequisiteError(
                    "Stage 3 replacement digest map does not exactly match verified span coverage"
                )
        previous_end = end_frame

    verified_frames = sum(result.frame_count for result in results)
    summary_counts = (
        payload.get("span_count"),
        payload.get("verified_span_count"),
        payload.get("verified_frame_count"),
    )
    if any(isinstance(count, bool) or not isinstance(count, int) for count in summary_counts):
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint summary counts are malformed")
    if (
        summary_counts[0] != len(results)
        or summary_counts[1] != len(results)
        or summary_counts[2] != verified_frames
    ):
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint summary does not match its span results")
    calibrated = all(result.thresholds_calibrated for result in results)
    if payload.get("thresholds_calibrated") is not calibrated:
        raise Stage4BenchmarkPrerequisiteError("Stage 3 checkpoint calibration summary is inconsistent")
    return tuple(results), digests, report_source_sha256, calibrated


def _replacement_paths(directory: Path, expected: dict[int, str]) -> dict[int, Path]:
    if not directory.is_dir():
        raise Stage4BenchmarkPrerequisiteError("Stage 2 replacement artifact directory is unavailable")
    indexed: dict[int, Path] = {}
    for entry in directory.iterdir():
        match = _FRAME_NAME.fullmatch(entry.name)
        if entry.is_symlink() or not entry.is_file() or match is None:
            raise Stage4BenchmarkPrerequisiteError(
                f"Stage 2 replacement directory contains an unexpected entry: {entry.name}"
            )
        frame_index = int(match.group(1))
        if entry.name != f"frame_{frame_index:08d}.rgb" or frame_index in indexed:
            raise Stage4BenchmarkPrerequisiteError("Stage 2 replacement directory contains a duplicate or noncanonical frame name")
        indexed[frame_index] = entry
    if sorted(indexed) != sorted(expected):
        raise Stage4BenchmarkPrerequisiteError(
            "Stage 2 replacement artifacts do not exactly match Stage 3 verified frame coverage"
        )
    return indexed


def _as_stage4_payload(result: FrameMuxResult, *, elapsed_seconds: float, evidence: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": result.status.value,
        "measurement_scope": STAGE4_DIAGNOSTIC_SCOPE,
        "total_video_frames": result.total_video_frames,
        "replaced_frame_count": result.replaced_frame_count,
        "passthrough_frame_count": result.passthrough_frame_count,
        "video_reencoded": result.video_reencoded,
        "clean_passthrough_packet_copied": result.clean_passthrough_packet_copied,
        "audio_streams_copied": result.audio_streams_copied,
        "subtitle_streams_copied": result.subtitle_streams_copied,
        "timeline_verified": result.timeline_verified,
        "timing": {"stage4_assembly_seconds": elapsed_seconds},
        "settings": evidence,
        "software": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
    }
    if result.error_code is not None:
        payload["error_code"] = result.error_code
    if result.error_message is not None:
        payload["error_message"] = result.error_message
    return payload


def run_stage4_assembly(
    *,
    source_path: str | Path,
    replacement_dir: str | Path,
    stage3_report: str | Path,
    output_path: str | Path,
) -> tuple[dict[str, Any], FrameMuxResult]:
    """Run the real verified assembly API and return its Stage 4 payload.

    The replacement directory is treated as read-only. The store is closed with
    spill preservation so its caller-owned Stage 2 files are never removed.
    """
    source = Path(source_path).expanduser().resolve(strict=True)
    report = Path(stage3_report).expanduser().resolve(strict=True)
    replacements_dir = Path(replacement_dir).expanduser().resolve(strict=True)
    output = Path(output_path).expanduser().resolve(strict=False)
    if not source.is_file():
        raise Stage4BenchmarkPrerequisiteError("source media must be a regular file")
    if not report.is_file():
        raise Stage4BenchmarkPrerequisiteError("Stage 3 report must be a regular file")
    if not replacements_dir.is_dir():
        raise Stage4BenchmarkPrerequisiteError("Stage 2 replacement artifacts must be a directory")
    if output == source or output == report or output == replacements_dir or output.is_relative_to(replacements_dir):
        raise Stage4BenchmarkPrerequisiteError("Stage 4 output must not replace or be inside an input artifact")

    source_sha256 = sha256_file(source)
    report_sha256 = sha256_file(report)
    results, expected_digests, _, thresholds_calibrated = _load_stage3_checkpoint(
        report,
        source_sha256=source_sha256,
    )
    if sha256_file(report) != report_sha256:
        raise Stage4BenchmarkPrerequisiteError("Stage 3 report changed while its evidence was being read")
    paths = _replacement_paths(replacements_dir, expected_digests)
    stream = probe_video_stream(source)
    store = ReplacementFrameStore(
        expected_hw=(stream.height, stream.width),
        max_memory_frames=0,
        max_memory_bytes=0,
        spill_dir=replacements_dir,
    )
    try:
        for frame_index, digest in expected_digests.items():
            store.index_existing_spill(frame_index, expected_sha256=digest)
        evidence = {
            "source_sha256": source_sha256,
            "stage3_report_sha256": report_sha256,
            "stage3_span_ranges": [[result.start_frame, result.end_frame] for result in results],
            "replacement_frame_count": len(paths),
            "stage3_thresholds_calibrated": thresholds_calibrated,
        }
        started = time.perf_counter()
        result = assemble_verified_output(
            source,
            output,
            store,
            results,
            source_sha256=source_sha256,
            config=FrameMuxConfig(),
            expected_replacement_sha256=expected_digests,
        )
        elapsed = time.perf_counter() - started
        if sha256_file(source) != source_sha256:
            raise Stage4BenchmarkPrerequisiteError("source media changed during Stage 4 assembly")
        if sha256_file(report) != report_sha256:
            raise Stage4BenchmarkPrerequisiteError("Stage 3 report changed during Stage 4 assembly")
        for frame_index, digest in expected_digests.items():
            if store.frame_sha256(frame_index) != digest:
                raise Stage4BenchmarkPrerequisiteError(
                    f"Stage 2 replacement frame {frame_index} changed during Stage 4 assembly"
                )
        payload = _as_stage4_payload(result, elapsed_seconds=elapsed, evidence=evidence)
        return payload, result
    finally:
        store.close(preserve_spill_files=True)


def _gated_record(message: str | None = None) -> dict[str, Any]:
    prerequisites = [
        "A readable source video file whose SHA-256 matches the Stage 3 checkpoint",
        "A complete Stage 3 version 1 checkpoint with PASS results for every replacement frame",
        "The Stage 2 full-frame RGB replacement spill files named frame_XXXXXXXX.rgb",
        "A Stage 4 output path and a fresh result JSON path outside the input artifacts",
    ]
    return build_not_run_record(
        case_id=CASE_ID,
        title=TITLE,
        stage="stage4_assemble",
        application="nirmal",
        execution_state="gated",
        prerequisites=prerequisites,
        notes=(message,) if message else (),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Nirmal Stage 4 assembly and report diagnostic elapsed time; "
            "unattested Stage 2/3 artifacts cannot establish product performance."
        )
    )
    parser.add_argument("--source", type=Path, help="source video used by Stage 2 and Stage 3")
    parser.add_argument("--replacement-dir", type=Path, help="directory of Stage 2 frame_XXXXXXXX.rgb spill files")
    parser.add_argument("--stage3-report", type=Path, help="complete Stage 3 verification checkpoint JSON")
    parser.add_argument("--output", type=Path, help="fresh Stage 4 output media path")
    parser.add_argument("--result-json", type=Path, help="fresh path for the Stage 4 result JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    missing = [
        name
        for name, value in (
            ("--source", args.source),
            ("--replacement-dir", args.replacement_dir),
            ("--stage3-report", args.stage3_report),
            ("--output", args.output),
            ("--result-json", args.result_json),
        )
        if value is None
    ]
    if missing:
        print(json.dumps(_gated_record("Missing required evidence or output arguments: " + ", ".join(missing)), indent=2))
        return 2

    result_json = args.result_json.expanduser().resolve(strict=False)
    try:
        if result_json.exists():
            raise Stage4BenchmarkPrerequisiteError("result JSON path must be fresh")
        source = args.source.expanduser().resolve(strict=False)
        report = args.stage3_report.expanduser().resolve(strict=False)
        replacements = args.replacement_dir.expanduser().resolve(strict=False)
        output = args.output.expanduser().resolve(strict=False)
        if result_json in {source, report, output} or result_json == replacements or result_json.is_relative_to(replacements):
            raise Stage4BenchmarkPrerequisiteError("result JSON path must be outside all input and media output paths")
        payload, result = run_stage4_assembly(
            source_path=args.source,
            replacement_dir=args.replacement_dir,
            stage3_report=args.stage3_report,
            output_path=args.output,
        )
        publish_json(result_json, payload, force=False)
        if not result.ok:
            print(json.dumps({"status": result.status.value, "error_code": result.error_code, "error_message": result.error_message}))
            return 2
    except (NirmalError, OSError, ValueError, RuntimeError) as exc:
        print(json.dumps(_gated_record(str(exc)), indent=2))
        return 2

    print(json.dumps({
        "status": "completed",
        "execution_state": "diagnostic_only",
        "measurement_scope": STAGE4_DIAGNOSTIC_SCOPE,
        "stage": "stage4_assemble",
        "stage4_assembly_seconds": payload["timing"]["stage4_assembly_seconds"],
        "output_path": result.output_path,
        "result_json_path": str(result_json),
    }, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
