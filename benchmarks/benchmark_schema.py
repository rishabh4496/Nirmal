"""Machine-readable schema, parsers, and strict validation for Nirmal benchmarks.

This module is pure Python standard library. It contains no inference code and
never invents benchmark values: measured records require every declared field,
while ``not_run`` records must carry explicit prerequisites and no measured
values. Stage payload parsers only normalize genuine result JSON emitted by a
benchmark driver; they do not execute or simulate a stage.

Schema version 1 is also documented by ``benchmarks/schema/benchmark.schema.json``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
import re
from typing import Any

SCHEMA_VERSION = 1
RECORD_TYPE = "nirmal-benchmark-record"
PLAN_TYPE = "nirmal-benchmark-plan"
STAGE4_DIAGNOSTIC_SCOPE = "assembly_api_only_unattested_artifacts"

STAGES = (
    "stage1_scan",
    "stage2_restore",
    "stage3_verify",
    "stage4_assemble",
    "upscale",
    "end_to_end",
)
MEASURED_STAGES = ("stage1_scan", "stage2_restore", "stage3_verify", "stage4_assemble", "upscale")
APPLICATIONS = ("nirmal", "kukkiri", "comparison")

RECORD_STATUSES = ("measured", "not_run")
EXECUTION_STATES = ("measured", "ready", "gated", "skipped")

RECORD_KEYS = (
    "schema_version",
    "record_type",
    "run_id",
    "case_id",
    "title",
    "stage",
    "application",
    "status",
    "execution_state",
    "generated_at",
    "started_at",
    "completed_at",
    "command",
    "notes",
    "prerequisites",
    "hardware",
    "runtime",
    "artifacts",
    "settings",
    "timing",
    "throughput",
    "frames",
    "memory",
    "disk_footprint",
    "quality",
    "result",
)
MEASURED_ONLY_KEYS = (
    "started_at",
    "completed_at",
    "hardware",
    "runtime",
    "artifacts",
    "settings",
    "timing",
    "throughput",
    "frames",
    "memory",
    "disk_footprint",
    "quality",
    "result",
)

ARTIFACT_ROLES = ("input", "model", "model_metadata", "output", "result")
QUALITY_STATUSES = ("pass", "borderline", "fail", "unavailable", "not_applicable")
CHECK_STATUSES = ("pass", "borderline", "fail", "unavailable")
STAGE1_SPAN_KINDS = ("clean_passthrough", "mosaic_ltx", "prior_demosaic_rescue")
RESTORE_SPAN_STATUSES = (
    "restored",
    "skipped_clean",
    "skipped_disabled",
    "missing_roi",
    "unavailable",
    "failed",
    "cancelled",
)
MANIFEST_RESTORE_STATUSES = ("completed", "partial", "unavailable", "failed", "cancelled")
MUX_STATUSES = ("completed", "unavailable", "failed", "cancelled")
RUNTIME_SOURCES = ("stage_payload", "runtime_exe_probe", "wrapper_environment")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class BenchmarkValidationError(ValueError):
    """Raised when a benchmark record, plan, or stage payload violates schema v1."""


def _fail(path: str, message: str) -> None:
    raise BenchmarkValidationError(f"{path}: {message}")


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_dict(value: Any, path: str, *, keys: tuple[str, ...] | None = None) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    if keys is not None:
        expected = set(keys)
        actual = set(value)
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing:
            _fail(path, f"missing required key(s): {', '.join(missing)}")
        if extra:
            _fail(path, f"unexpected key(s): {', '.join(extra)}")
    for key in value:
        if not isinstance(key, str):
            _fail(path, "object keys must be strings")
    return value


def _require_nonempty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(path, "must be a non-empty string")
    if value.strip().casefold() in {"tbd", "todo", "placeholder", "fake", "example", "your_value", "changeme", "unknown", "n/a", "na"}:
        _fail(path, "must not contain a placeholder value")
    return value


def _require_optional_nonempty_str(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _require_nonempty_str(value, path)


def _require_int(value: Any, path: str, *, minimum: int = 0) -> int:
    if not _is_int(value) or value < minimum:
        _fail(path, f"must be an integer >= {minimum}")
    return value


def _require_optional_int(value: Any, path: str, *, minimum: int = 0) -> int | None:
    if value is None:
        return None
    return _require_int(value, path, minimum=minimum)


def _require_number(value: Any, path: str, *, minimum: float | None = None, strictly_positive: bool = False) -> float:
    if not _is_number(value):
        _fail(path, "must be a finite number")
    number = float(value)
    if strictly_positive and number <= 0.0:
        _fail(path, "must be > 0")
    if minimum is not None and number < minimum:
        _fail(path, f"must be >= {minimum}")
    return number


def _require_optional_number(
    value: Any,
    path: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float | None:
    if value is None:
        return None
    return _require_number(value, path, minimum=minimum, strictly_positive=strictly_positive)


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _fail(path, "must be a boolean")
    return value


def _require_sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        _fail(path, "must be a 64-character lowercase hexadecimal SHA-256 digest")
    if value == "0" * 64:
        _fail(path, "must not use the all-zero placeholder digest")
    return value


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _validate_utc_timestamp(value: Any, path: str) -> datetime:
    text = _require_nonempty_str(value, path)
    candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise BenchmarkValidationError(f"{path}: must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        _fail(path, "must include a UTC timezone designator")
    if parsed.utcoffset().total_seconds() != 0:
        _fail(path, "must be a UTC timestamp")
    return parsed


def _validate_json_value(value: Any, path: str) -> None:
    if isinstance(value, str):
        if value.strip().casefold() in {"tbd", "todo", "placeholder", "fake", "example", "your_value", "changeme", "unknown", "n/a", "na"}:
            _fail(path, "must not contain a placeholder value")
        return
    if value is None or isinstance(value, bool) or _is_int(value):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(path, "numbers must be finite")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                _fail(path, "object keys must be strings")
            _validate_json_value(item, f"{path}.{key}")
        return
    _fail(path, "must be JSON-compatible")


def _validate_string_list(value: Any, path: str, *, nonempty_items: bool = True) -> list[str]:
    if not isinstance(value, list):
        _fail(path, "must be a list of strings")
    for index, item in enumerate(value):
        if not isinstance(item, str):
            _fail(f"{path}[{index}]", "must be a string")
        if nonempty_items and not item.strip():
            _fail(f"{path}[{index}]", "must be non-empty")
    return value


def _validate_measurement(value: Any, path: str) -> None:
    obj = _require_dict(value, path, keys=("value", "method", "reason"))
    if obj["value"] is None:
        _require_nonempty_str(obj["reason"], f"{path}.reason")
        _require_optional_nonempty_str(obj["method"], f"{path}.method")
    else:
        _require_int(obj["value"], f"{path}.value", minimum=0)
        _require_nonempty_str(obj["method"], f"{path}.method")
        if obj["reason"] is not None:
            _fail(f"{path}.reason", "must be null when a value is present")


def _validate_artifact_list(value: Any, path: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        _fail(path, "must be a non-empty list of artifacts")
    seen_paths: set[str] = set()
    for index, item in enumerate(value):
        item_path = f"{path}[{index}]"
        artifact = _require_dict(item, item_path, keys=("role", "path", "size_bytes", "sha256"))
        if artifact["role"] not in ARTIFACT_ROLES:
            _fail(f"{item_path}.role", f"must be one of {', '.join(ARTIFACT_ROLES)}")
        artifact_path = _require_nonempty_str(artifact["path"], f"{item_path}.path")
        normalized = artifact_path.casefold()
        if normalized in seen_paths:
            _fail(f"{item_path}.path", "duplicate artifact path")
        seen_paths.add(normalized)
        _require_int(artifact["size_bytes"], f"{item_path}.size_bytes", minimum=1)
        _require_sha256(artifact["sha256"], f"{item_path}.sha256")
    return value


def _validate_hardware(value: Any, path: str) -> None:
    hardware = _require_dict(
        value,
        path,
        keys=("platform", "os", "cpu_model", "cpu_count", "ram_total", "gpus", "gpu_probe"),
    )
    _require_nonempty_str(hardware["platform"], f"{path}.platform")
    _require_nonempty_str(hardware["os"], f"{path}.os")
    _require_nonempty_str(hardware["cpu_model"], f"{path}.cpu_model")
    _require_optional_int(hardware["cpu_count"], f"{path}.cpu_count", minimum=1)
    _validate_measurement(hardware["ram_total"], f"{path}.ram_total")
    if hardware["ram_total"]["value"] == 0:
        _fail(f"{path}.ram_total.value", "must be positive when available")

    if not isinstance(hardware["gpus"], list):
        _fail(f"{path}.gpus", "must be a list")
    gpu_indexes: set[int] = set()
    for index, raw_gpu in enumerate(hardware["gpus"]):
        gpu_path = f"{path}.gpus[{index}]"
        gpu = _require_dict(
            raw_gpu,
            gpu_path,
            keys=("index", "name", "driver_version", "total_vram_bytes", "compute_capability"),
        )
        gpu_index = _require_int(gpu["index"], f"{gpu_path}.index", minimum=0)
        if gpu_index in gpu_indexes:
            _fail(f"{gpu_path}.index", "duplicate GPU index")
        gpu_indexes.add(gpu_index)
        _require_nonempty_str(gpu["name"], f"{gpu_path}.name")
        _require_optional_nonempty_str(gpu["driver_version"], f"{gpu_path}.driver_version")
        _require_int(gpu["total_vram_bytes"], f"{gpu_path}.total_vram_bytes", minimum=1)
        _require_optional_nonempty_str(gpu["compute_capability"], f"{gpu_path}.compute_capability")

    probe = _require_dict(hardware["gpu_probe"], f"{path}.gpu_probe", keys=("available", "method", "reason"))
    available = _require_bool(probe["available"], f"{path}.gpu_probe.available")
    _require_nonempty_str(probe["method"], f"{path}.gpu_probe.method")
    if available:
        if not hardware["gpus"]:
            _fail(f"{path}.gpus", "must contain at least one GPU when gpu_probe.available is true")
        if probe["reason"] is not None:
            _fail(f"{path}.gpu_probe.reason", "must be null when gpu_probe.available is true")
    else:
        if hardware["gpus"]:
            _fail(f"{path}.gpus", "must be empty when gpu_probe.available is false")
        _require_nonempty_str(probe["reason"], f"{path}.gpu_probe.reason")


def _validate_string_map(value: Any, path: str) -> None:
    obj = _require_dict(value, path)
    for key, item in obj.items():
        _require_nonempty_str(key, f"{path}.<key>")
        _require_nonempty_str(item, f"{path}.{key}")


def _validate_runtime(value: Any, path: str) -> None:
    runtime = _require_dict(
        value,
        path,
        keys=("source", "python", "implementation", "executable", "packages", "tools"),
    )
    source = runtime["source"]
    if source not in RUNTIME_SOURCES:
        _fail(f"{path}.source", f"must be one of {', '.join(RUNTIME_SOURCES)}")
    _require_nonempty_str(runtime["python"], f"{path}.python")
    implementation = _require_optional_nonempty_str(runtime["implementation"], f"{path}.implementation")
    executable = _require_optional_nonempty_str(runtime["executable"], f"{path}.executable")
    if source == "wrapper_environment" and (implementation is None or executable is None):
        _fail(path, "wrapper_environment runtime requires implementation and executable")
    if source == "runtime_exe_probe" and executable is None:
        _fail(f"{path}.executable", "runtime_exe_probe runtime requires an executable path")
    _validate_string_map(runtime["packages"], f"{path}.packages")
    _validate_string_map(runtime["tools"], f"{path}.tools")


def _validate_timing(value: Any, path: str) -> None:
    timing = _require_dict(value, path, keys=("wall_seconds", "command_exit_code", "reported"))
    _require_number(timing["wall_seconds"], f"{path}.wall_seconds", strictly_positive=True)
    exit_code = timing["command_exit_code"]
    if not _is_int(exit_code) or exit_code != 0:
        _fail(f"{path}.command_exit_code", "measured records require a successful exit code of 0")
    reported = _require_dict(timing["reported"], f"{path}.reported")
    for key, item in reported.items():
        _require_nonempty_str(key, f"{path}.reported.<key>")
        _require_number(item, f"{path}.reported.{key}", minimum=0.0)


def _validate_frames(value: Any, path: str) -> dict[str, Any]:
    frames = _require_dict(
        value,
        path,
        keys=("source_frames", "processed_frames", "skipped_frames", "skipped_breakdown"),
    )
    source_frames = _require_int(frames["source_frames"], f"{path}.source_frames", minimum=1)
    processed_frames = _require_int(frames["processed_frames"], f"{path}.processed_frames", minimum=0)
    skipped_frames = _require_int(frames["skipped_frames"], f"{path}.skipped_frames", minimum=0)
    breakdown = _require_dict(frames["skipped_breakdown"], f"{path}.skipped_breakdown")
    breakdown_total = 0
    for key, item in breakdown.items():
        _require_nonempty_str(key, f"{path}.skipped_breakdown.<key>")
        breakdown_total += _require_int(item, f"{path}.skipped_breakdown.{key}", minimum=0)
    if breakdown_total != skipped_frames:
        _fail(
            f"{path}.skipped_frames",
            "must equal the sum of skipped_breakdown counts",
        )
    if processed_frames + skipped_frames > source_frames:
        _fail(path, "processed_frames + skipped_frames must not exceed source_frames")
    return frames


def _validate_metric_check(value: Any, path: str) -> None:
    metric = _require_dict(value, path, keys=("value", "status", "threshold", "reason"))
    status = metric["status"]
    if status not in CHECK_STATUSES:
        _fail(f"{path}.status", f"must be one of {', '.join(CHECK_STATUSES)}")
    _require_optional_number(metric["value"], f"{path}.value")
    _require_optional_number(metric["threshold"], f"{path}.threshold")
    if metric["reason"] is not None:
        _require_nonempty_str(metric["reason"], f"{path}.reason")
    if metric["value"] is None and status != "unavailable":
        _fail(f"{path}.status", "must be unavailable when value is null")
    if metric["value"] is not None and status == "unavailable":
        _fail(f"{path}.value", "must be null when status is unavailable")


def _derived_quality_status(metrics: dict[str, Any]) -> str:
    statuses = {metric["status"] for metric in metrics.values()}
    if "unavailable" in statuses:
        return "unavailable"
    if "fail" in statuses:
        return "fail"
    if "borderline" in statuses:
        return "borderline"
    return "pass"


def _validate_quality(value: Any, path: str) -> None:
    quality = _require_dict(value, path, keys=("status", "thresholds_calibrated", "metrics"))
    status = quality["status"]
    if status not in QUALITY_STATUSES:
        _fail(f"{path}.status", f"must be one of {', '.join(QUALITY_STATUSES)}")
    metrics = _require_dict(quality["metrics"], f"{path}.metrics")
    if status == "not_applicable":
        if quality["thresholds_calibrated"] is not None:
            _fail(f"{path}.thresholds_calibrated", "must be null when status is not_applicable")
        if metrics:
            _fail(f"{path}.metrics", "must be empty when status is not_applicable")
        return
    _require_bool(quality["thresholds_calibrated"], f"{path}.thresholds_calibrated")
    if not metrics:
        _fail(f"{path}.metrics", "must contain at least one metric when quality status is reported")
    for name, metric in metrics.items():
        _require_nonempty_str(name, f"{path}.metrics.<key>")
        _validate_metric_check(metric, f"{path}.metrics.{name}")
    if _derived_quality_status(metrics) != status:
        _fail(f"{path}.status", "must match the aggregate status of the metric checks")


def _validate_throughput(value: Any, path: str, *, timing: dict[str, Any], frames: dict[str, Any]) -> None:
    throughput = _require_dict(
        value,
        path,
        keys=(
            "frames_per_second",
            "unit",
            "basis",
            "stage_reported_frames_per_second",
            "stage_reported_basis",
            "detector_calls",
            "detector_calls_per_second",
        ),
    )
    fps = _require_number(throughput["frames_per_second"], f"{path}.frames_per_second", strictly_positive=True)
    _require_nonempty_str(throughput["unit"], f"{path}.unit")
    _require_nonempty_str(throughput["basis"], f"{path}.basis")
    expected = frames["source_frames"] / timing["wall_seconds"]
    if abs(fps - expected) > max(1e-4, abs(expected) * 1e-4):
        _fail(
            f"{path}.frames_per_second",
            "must equal frames.source_frames / timing.wall_seconds",
        )
    stage_reported = _require_optional_number(
        throughput["stage_reported_frames_per_second"],
        f"{path}.stage_reported_frames_per_second",
        strictly_positive=True,
    )
    stage_basis = throughput["stage_reported_basis"]
    if stage_reported is None:
        if stage_basis is not None:
            _fail(f"{path}.stage_reported_basis", "must be null when stage_reported_frames_per_second is null")
    else:
        _require_nonempty_str(stage_basis, f"{path}.stage_reported_basis")
    detector_calls = _require_optional_int(throughput["detector_calls"], f"{path}.detector_calls", minimum=0)
    detector_rate = _require_optional_number(
        throughput["detector_calls_per_second"],
        f"{path}.detector_calls_per_second",
        minimum=0.0,
    )
    if detector_rate is not None:
        if detector_calls is None or detector_calls == 0:
            _fail(f"{path}.detector_calls", "must be a positive integer when detector_calls_per_second is present")


def _validate_disk_footprint(value: Any, path: str, *, artifacts: list[dict[str, Any]]) -> None:
    disk = _require_dict(
        value,
        path,
        keys=("input_bytes", "model_bytes", "output_bytes", "total_bytes", "peak_temp_dir", "method"),
    )
    input_bytes = _require_int(disk["input_bytes"], f"{path}.input_bytes", minimum=0)
    model_bytes = _require_int(disk["model_bytes"], f"{path}.model_bytes", minimum=0)
    output_bytes = _require_int(disk["output_bytes"], f"{path}.output_bytes", minimum=0)
    total_bytes = _require_int(disk["total_bytes"], f"{path}.total_bytes", minimum=0)
    _validate_measurement(disk["peak_temp_dir"], f"{path}.peak_temp_dir")
    _require_nonempty_str(disk["method"], f"{path}.method")
    if total_bytes != input_bytes + model_bytes + output_bytes:
        _fail(f"{path}.total_bytes", "must equal input_bytes + model_bytes + output_bytes")
    expected_input = sum(a["size_bytes"] for a in artifacts if a["role"] == "input")
    expected_model = sum(a["size_bytes"] for a in artifacts if a["role"] in ("model", "model_metadata"))
    expected_output = sum(a["size_bytes"] for a in artifacts if a["role"] == "output")
    if input_bytes != expected_input:
        _fail(f"{path}.input_bytes", "must equal the sum of input artifact sizes")
    if model_bytes != expected_model:
        _fail(f"{path}.model_bytes", "must equal the sum of model and model_metadata artifact sizes")
    if output_bytes != expected_output:
        _fail(f"{path}.output_bytes", "must equal the sum of output artifact sizes")


def _validate_memory(value: Any, path: str) -> None:
    memory = _require_dict(value, path, keys=("peak_ram", "peak_vram"))
    _validate_measurement(memory["peak_ram"], f"{path}.peak_ram")
    _validate_measurement(memory["peak_vram"], f"{path}.peak_vram")
    if memory["peak_ram"]["value"] == 0:
        _fail(f"{path}.peak_ram.value", "must be positive when available")


def _validate_settings(value: Any, path: str) -> None:
    obj = _require_dict(value, path)
    _validate_json_value(obj, path)


def _validate_stage1_result(result: dict[str, Any], path: str) -> None:
    _require_dict(
        result,
        path,
        keys=("kind", "spans_total", "spans_by_kind", "detector_calls", "detector_inference_seconds"),
    )
    total = _require_int(result["spans_total"], f"{path}.spans_total", minimum=0)
    counts = _require_dict(result["spans_by_kind"], f"{path}.spans_by_kind", keys=STAGE1_SPAN_KINDS)
    count_sum = 0
    for kind in STAGE1_SPAN_KINDS:
        count_sum += _require_int(counts[kind], f"{path}.spans_by_kind.{kind}", minimum=0)
    if count_sum != total:
        _fail(f"{path}.spans_total", "must equal the sum of spans_by_kind counts")
    _require_int(result["detector_calls"], f"{path}.detector_calls", minimum=0)
    _require_optional_number(
        result["detector_inference_seconds"],
        f"{path}.detector_inference_seconds",
        minimum=0.0,
    )


def _validate_stage2_result(result: dict[str, Any], path: str) -> None:
    _require_dict(
        result,
        path,
        keys=("kind", "manifest_status", "span_count", "inference_calls", "span_statuses"),
    )
    if result["manifest_status"] not in MANIFEST_RESTORE_STATUSES:
        _fail(f"{path}.manifest_status", f"must be one of {', '.join(MANIFEST_RESTORE_STATUSES)}")
    span_count = _require_int(result["span_count"], f"{path}.span_count", minimum=0)
    _require_int(result["inference_calls"], f"{path}.inference_calls", minimum=0)
    statuses = _require_dict(result["span_statuses"], f"{path}.span_statuses", keys=RESTORE_SPAN_STATUSES)
    status_sum = 0
    for status in RESTORE_SPAN_STATUSES:
        status_sum += _require_int(statuses[status], f"{path}.span_statuses.{status}", minimum=0)
    if status_sum != span_count:
        _fail(f"{path}.span_count", "must equal the sum of span_statuses counts")


def _validate_stage3_result(
    result: dict[str, Any],
    path: str,
    *,
    frames: dict[str, Any],
    quality: dict[str, Any],
) -> None:
    _require_dict(
        result,
        path,
        keys=(
            "kind",
            "verification_status",
            "frame_count",
            "retry_recommended",
            "retries_used",
            "max_retries",
        ),
    )
    status = result["verification_status"]
    if status not in CHECK_STATUSES:
        _fail(f"{path}.verification_status", f"must be one of {', '.join(CHECK_STATUSES)}")
    if quality["status"] == "not_applicable" or quality["status"] != status:
        _fail(f"{path}.verification_status", "must match quality.status")
    frame_count = _require_int(result["frame_count"], f"{path}.frame_count", minimum=1)
    _require_bool(result["retry_recommended"], f"{path}.retry_recommended")
    retries_used = _require_int(result["retries_used"], f"{path}.retries_used", minimum=0)
    max_retries = _require_int(result["max_retries"], f"{path}.max_retries", minimum=0)
    if retries_used > max_retries:
        _fail(f"{path}.retries_used", "must not exceed max_retries")
    if frames["processed_frames"] != frame_count:
        _fail(f"{path}.frame_count", "must equal frames.processed_frames")
    if frames["skipped_frames"] != 0:
        _fail(f"{path}.frame_count", "Stage 3 verification records must report zero skipped frames")


def _validate_stage4_result(result: dict[str, Any], path: str, *, frames: dict[str, Any]) -> None:
    _require_dict(
        result,
        path,
        keys=(
            "kind",
            "mux_status",
            "total_video_frames",
            "replaced_frame_count",
            "passthrough_frame_count",
            "video_reencoded",
            "clean_passthrough_packet_copied",
            "audio_streams_copied",
            "subtitle_streams_copied",
            "timeline_verified",
        ),
    )
    if result["mux_status"] not in MUX_STATUSES:
        _fail(f"{path}.mux_status", f"must be one of {', '.join(MUX_STATUSES)}")
    if result["mux_status"] != "completed":
        _fail(f"{path}.mux_status", "measured Stage 4 records require mux_status completed")
    total = _require_int(result["total_video_frames"], f"{path}.total_video_frames", minimum=1)
    replaced = _require_int(result["replaced_frame_count"], f"{path}.replaced_frame_count", minimum=0)
    passthrough = _require_int(result["passthrough_frame_count"], f"{path}.passthrough_frame_count", minimum=0)
    if replaced + passthrough != total:
        _fail(f"{path}.total_video_frames", "must equal replaced_frame_count + passthrough_frame_count")
    _require_bool(result["video_reencoded"], f"{path}.video_reencoded")
    _require_bool(
        result["clean_passthrough_packet_copied"],
        f"{path}.clean_passthrough_packet_copied",
    )
    _require_int(result["audio_streams_copied"], f"{path}.audio_streams_copied", minimum=0)
    _require_int(result["subtitle_streams_copied"], f"{path}.subtitle_streams_copied", minimum=0)
    _require_bool(result["timeline_verified"], f"{path}.timeline_verified")
    if frames["source_frames"] != total or frames["processed_frames"] != total:
        _fail(f"{path}.total_video_frames", "must equal frames.source_frames and frames.processed_frames")
    if frames["skipped_frames"] != 0:
        _fail(f"{path}.total_video_frames", "Stage 4 mux records must report zero skipped frames")


def _validate_upscale_result(result: dict[str, Any], path: str, *, frames: dict[str, Any]) -> None:
    _require_dict(
        result,
        path,
        keys=("kind", "engine", "scale_factor", "frames_upscaled", "tile_count"),
    )
    _require_nonempty_str(result["engine"], f"{path}.engine")
    _require_number(result["scale_factor"], f"{path}.scale_factor", strictly_positive=True)
    frames_upscaled = _require_int(result["frames_upscaled"], f"{path}.frames_upscaled", minimum=0)
    _require_optional_int(result["tile_count"], f"{path}.tile_count", minimum=0)
    if frames["processed_frames"] != frames_upscaled:
        _fail(f"{path}.frames_upscaled", "must equal frames.processed_frames")


def _validate_result(
    stage: str,
    value: Any,
    path: str,
    *,
    frames: dict[str, Any],
    quality: dict[str, Any],
) -> None:
    result = _require_dict(value, path)
    if result.get("kind") != stage:
        _fail(f"{path}.kind", f"must equal stage {stage!r}")
    if stage == "stage1_scan":
        _validate_stage1_result(result, path)
    elif stage == "stage2_restore":
        _validate_stage2_result(result, path)
        allowed_skipped = set(RESTORE_SPAN_STATUSES) - {"restored"}
        illegal = sorted(set(frames["skipped_breakdown"]) - allowed_skipped)
        if illegal:
            _fail(
                f"{path}.kind",
                f"Stage 2 skipped_breakdown has unknown span status key(s): {', '.join(illegal)}",
            )
    elif stage == "stage3_verify":
        _validate_stage3_result(result, path, frames=frames, quality=quality)
    elif stage == "stage4_assemble":
        _validate_stage4_result(result, path, frames=frames)
    elif stage == "upscale":
        _validate_upscale_result(result, path, frames=frames)
    else:
        _fail(f"{path}.kind", f"measured stage {stage!r} has no schema v1 result contract")


def _get_canonical_case(case_id: str) -> Any | None:
    # Imported lazily because benchmark_cases uses this module to build plans.
    try:
        from benchmark_cases import get_case
    except ModuleNotFoundError as exc:
        if exc.name != "benchmark_cases":
            raise
        from .benchmark_cases import get_case
    try:
        return get_case(case_id)
    except KeyError:
        return None


def validate_record(record: Any) -> dict[str, Any]:
    """Validate one benchmark record against schema v1 and return it unchanged."""

    obj = _require_dict(record, "record", keys=RECORD_KEYS)
    if not _is_int(obj["schema_version"]) or obj["schema_version"] != SCHEMA_VERSION:
        _fail("record.schema_version", f"must be {SCHEMA_VERSION}")
    if obj["record_type"] != RECORD_TYPE:
        _fail("record.record_type", f"must be {RECORD_TYPE!r}")
    _require_nonempty_str(obj["run_id"], "record.run_id")
    _require_nonempty_str(obj["case_id"], "record.case_id")
    _require_nonempty_str(obj["title"], "record.title")
    if obj["stage"] not in STAGES:
        _fail("record.stage", f"must be one of {', '.join(STAGES)}")
    if obj["application"] not in APPLICATIONS:
        _fail("record.application", f"must be one of {', '.join(APPLICATIONS)}")
    if obj["status"] not in RECORD_STATUSES:
        _fail("record.status", f"must be one of {', '.join(RECORD_STATUSES)}")
    if obj["execution_state"] not in EXECUTION_STATES:
        _fail("record.execution_state", f"must be one of {', '.join(EXECUTION_STATES)}")
    _validate_utc_timestamp(obj["generated_at"], "record.generated_at")
    _validate_string_list(obj["notes"], "record.notes")
    _validate_string_list(obj["prerequisites"], "record.prerequisites")

    canonical_case = _get_canonical_case(obj["case_id"])
    if canonical_case is not None:
        if obj["stage"] != canonical_case.stage:
            _fail("record.stage", "must match the canonical case stage")
        if obj["application"] != canonical_case.application:
            _fail("record.application", "must match the canonical case application")

    if obj["status"] == "not_run":
        if obj["execution_state"] not in ("ready", "gated", "skipped"):
            _fail("record.execution_state", "not_run records must be ready, gated, or skipped")
        if canonical_case is not None and obj["execution_state"] != canonical_case.execution_state:
            _fail(
                "record.execution_state",
                f"must match canonical case execution_state {canonical_case.execution_state!r}",
            )
        if not obj["prerequisites"]:
            _fail("record.prerequisites", "not_run records require explicit prerequisites")
        if obj["command"] != []:
            _fail("record.command", "not_run records must not contain an executed command")
        for key in MEASURED_ONLY_KEYS:
            if obj[key] is not None:
                _fail(f"record.{key}", "must be null for not_run records")
        return obj

    if not isinstance(obj["command"], list) or not obj["command"]:
        _fail("record.command", "measured records require the executed command as a non-empty list")
    if obj["execution_state"] != "measured":
        _fail("record.execution_state", "measured records require execution_state measured")
    for index, item in enumerate(obj["command"]):
        _require_nonempty_str(item, f"record.command[{index}]")
    if obj["prerequisites"]:
        _fail("record.prerequisites", "measured records must not carry not_run prerequisites")
    if obj["application"] == "comparison":
        _fail("record.application", "comparison records are not measured directly; compare measured per-application records")
    for key in MEASURED_ONLY_KEYS:
        if obj[key] is None:
            _fail(f"record.{key}", "measured records require this field")

    started = _validate_utc_timestamp(obj["started_at"], "record.started_at")
    completed = _validate_utc_timestamp(obj["completed_at"], "record.completed_at")
    if completed < started:
        _fail("record.completed_at", "must not precede started_at")

    if not isinstance(obj["artifacts"], list):
        _fail("record.artifacts", "must be a non-empty list")
    _validate_artifact_list(obj["artifacts"], "record.artifacts")
    roles = [artifact["role"] for artifact in obj["artifacts"]]
    if "input" not in roles:
        _fail("record.artifacts", "measured records require at least one input artifact")
    if roles.count("result") != 1:
        _fail("record.artifacts", "measured records require exactly one result artifact")

    if canonical_case is not None:
        if canonical_case.execution_state != "ready":
            _fail(
                "record.case_id",
                f"canonical case is {canonical_case.execution_state}; only ready canonical cases may be measured",
            )
        if canonical_case.requires_model_artifact and "model" not in roles:
            _fail(
                "record.artifacts",
                "ready model-dependent canonical cases require at least one model artifact",
            )

    _validate_hardware(obj["hardware"], "record.hardware")
    _validate_runtime(obj["runtime"], "record.runtime")
    _validate_settings(obj["settings"], "record.settings")
    _validate_timing(obj["timing"], "record.timing")
    frames = _validate_frames(obj["frames"], "record.frames")
    _validate_throughput(
        obj["throughput"],
        "record.throughput",
        timing=obj["timing"],
        frames=frames,
    )
    _validate_memory(obj["memory"], "record.memory")
    _validate_disk_footprint(obj["disk_footprint"], "record.disk_footprint", artifacts=obj["artifacts"])
    _validate_quality(obj["quality"], "record.quality")
    _validate_result(
        obj["stage"],
        obj["result"],
        "record.result",
        frames=frames,
        quality=obj["quality"],
    )
    return obj


def validate_plan(plan: Any) -> dict[str, Any]:
    """Validate a benchmark plan document containing only NOT RUN records."""

    obj = _require_dict(
        plan,
        "plan",
        keys=("schema_version", "document_type", "generated_at", "records"),
    )
    if not _is_int(obj["schema_version"]) or obj["schema_version"] != SCHEMA_VERSION:
        _fail("plan.schema_version", f"must be {SCHEMA_VERSION}")
    if obj["document_type"] != PLAN_TYPE:
        _fail("plan.document_type", f"must be {PLAN_TYPE!r}")
    _validate_utc_timestamp(obj["generated_at"], "plan.generated_at")
    records = obj["records"]
    if not isinstance(records, list) or not records:
        _fail("plan.records", "must be a non-empty list of records")
    seen_cases: set[str] = set()
    for index, record in enumerate(records):
        if isinstance(record, dict) and record.get("status") != "not_run":
            _fail(f"plan.records[{index}].status", "plans may contain only not_run records")
        validate_record(record)
        if record["case_id"] in seen_cases:
            _fail(f"plan.records[{index}].case_id", "duplicate case_id in plan")
        seen_cases.add(record["case_id"])
    return obj


def not_applicable_quality() -> dict[str, Any]:
    return {"status": "not_applicable", "thresholds_calibrated": None, "metrics": {}}


def _optional_reported_fields(payload: dict[str, Any]) -> dict[str, Any]:
    reported_timing: dict[str, float] = {}
    raw_timing = payload.get("timing")
    if raw_timing is not None:
        if not isinstance(raw_timing, dict):
            raise BenchmarkValidationError("stage payload timing must be an object")
        for key, value in raw_timing.items():
            if not isinstance(key, str) or not key.strip():
                raise BenchmarkValidationError("stage payload timing keys must be non-empty strings")
            if value is None:
                continue
            if not _is_number(value) or float(value) < 0.0:
                raise BenchmarkValidationError(f"stage payload timing.{key} must be a non-negative number")
            reported_timing[key] = float(value)

    reported_software: dict[str, Any] = {"python": None, "implementation": None, "packages": {}}
    raw_software = payload.get("software")
    if raw_software is not None:
        if not isinstance(raw_software, dict):
            raise BenchmarkValidationError("stage payload software must be an object")
        for key, value in raw_software.items():
            if not isinstance(key, str) or not key.strip():
                raise BenchmarkValidationError("stage payload software keys must be non-empty strings")
            if key == "python":
                if value is not None:
                    reported_software["python"] = _require_nonempty_str(value, "stage payload software.python")
            elif key == "implementation":
                if value is not None:
                    reported_software["implementation"] = _require_nonempty_str(
                        value, "stage payload software.implementation"
                    )
            else:
                if value is None:
                    continue
                reported_software["packages"][key.replace("_", "-")] = _require_nonempty_str(
                    value, f"stage payload software.{key}"
                )

    settings: dict[str, Any] | None = None
    if "settings" in payload and payload["settings"] is not None:
        if not isinstance(payload["settings"], dict):
            raise BenchmarkValidationError("stage payload settings must be an object")
        _validate_json_value(payload["settings"], "stage payload settings")
        settings = payload["settings"]

    return {
        "reported_timing": reported_timing,
        "reported_software": reported_software,
        "settings": settings,
    }


def _parse_stage1_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("benchmark") != "nirmal-stage1-scan":
        raise BenchmarkValidationError("Stage 1 result JSON must have benchmark == 'nirmal-stage1-scan'")
    if payload.get("schema_version") != 1:
        raise BenchmarkValidationError("Stage 1 result JSON must have schema_version == 1")
    media = payload.get("media")
    if not isinstance(media, dict):
        raise BenchmarkValidationError("Stage 1 result JSON is missing media metadata")
    source_frames = _require_int(media.get("frame_count"), "stage1.media.frame_count", minimum=1)

    spans = payload.get("spans")
    if not isinstance(spans, dict):
        raise BenchmarkValidationError("Stage 1 result JSON is missing spans summary")
    spans_total = _require_int(spans.get("total"), "stage1.spans.total", minimum=0)
    raw_counts = spans.get("counts_by_kind")
    if not isinstance(raw_counts, dict):
        raise BenchmarkValidationError("Stage 1 result JSON is missing spans.counts_by_kind")
    spans_by_kind: dict[str, int] = {}
    count_sum = 0
    for kind in STAGE1_SPAN_KINDS:
        count = _require_int(raw_counts.get(kind, 0), f"stage1.spans.counts_by_kind.{kind}", minimum=0)
        spans_by_kind[kind] = count
        count_sum += count
    if count_sum != spans_total:
        raise BenchmarkValidationError("Stage 1 spans.counts_by_kind does not sum to spans.total")

    throughput = payload.get("throughput")
    if not isinstance(throughput, dict):
        raise BenchmarkValidationError("Stage 1 result JSON is missing throughput")
    detector_calls = _require_int(throughput.get("detector_calls"), "stage1.throughput.detector_calls", minimum=0)
    stage_fps = _require_optional_number(
        throughput.get("frames_per_second_including_probe_decode_and_scan"),
        "stage1.throughput.frames_per_second_including_probe_decode_and_scan",
        strictly_positive=True,
    )
    detector_fps = _require_optional_number(
        throughput.get("detector_calls_per_second_excluding_decode"),
        "stage1.throughput.detector_calls_per_second_excluding_decode",
        minimum=0.0,
    )

    timing = payload.get("timing")
    if not isinstance(timing, dict):
        raise BenchmarkValidationError("Stage 1 result JSON is missing timing")
    detector_seconds = _require_optional_number(
        timing.get("detector_inference_seconds"),
        "stage1.timing.detector_inference_seconds",
        minimum=0.0,
    )
    if detector_fps is not None and detector_calls == 0:
        raise BenchmarkValidationError("Stage 1 detector throughput is present without detector calls")

    extra = _optional_reported_fields(payload)
    result = {
        "kind": "stage1_scan",
        "spans_total": spans_total,
        "spans_by_kind": spans_by_kind,
        "detector_calls": detector_calls,
        "detector_inference_seconds": detector_seconds,
    }
    return {
        "source_frames": source_frames,
        "processed_frames": source_frames,
        "skipped_frames": 0,
        "skipped_breakdown": {},
        "quality": not_applicable_quality(),
        "result": result,
        "reported_timing": extra["reported_timing"],
        "reported_throughput": {
            "stage_reported_frames_per_second": stage_fps,
            "stage_reported_basis": (
                "source frames / scanner scan wall time (excludes model load)" if stage_fps is not None else None
            ),
            "detector_calls": detector_calls,
            "detector_calls_per_second": detector_fps,
        },
        "reported_software": extra["reported_software"],
        "settings": extra["settings"],
    }


def _parse_stage2_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if "manifest" in payload and isinstance(payload["manifest"], dict):
        manifest = payload["manifest"]
        source_frames_raw = payload.get("source_frames")
    else:
        manifest = payload
        source_frames_raw = payload.get("source_frames")
    raw_media = payload.get("media")
    if source_frames_raw is None and isinstance(raw_media, dict):
        source_frames_raw = raw_media.get("frame_count")
    if source_frames_raw is None:
        raise BenchmarkValidationError("Stage 2 result JSON must include source_frames")
    source_frames = _require_int(source_frames_raw, "stage2.source_frames", minimum=1)

    manifest_status = manifest.get("manifest_status", manifest.get("status"))
    if manifest_status not in MANIFEST_RESTORE_STATUSES:
        raise BenchmarkValidationError(
            f"Stage 2 manifest_status must be one of {', '.join(MANIFEST_RESTORE_STATUSES)}"
        )
    raw_spans = manifest.get("span_results")
    if not isinstance(raw_spans, list):
        raise BenchmarkValidationError("Stage 2 result JSON must include a span_results list")

    span_statuses = {status: 0 for status in RESTORE_SPAN_STATUSES}
    skipped_breakdown: dict[str, int] = {}
    processed_frames = 0
    skipped_frames = 0
    inference_sum = 0
    intervals: list[tuple[int, int]] = []
    for index, raw_span in enumerate(raw_spans):
        if not isinstance(raw_span, dict):
            raise BenchmarkValidationError(f"Stage 2 span_results[{index}] must be an object")
        status = raw_span.get("status")
        if status not in RESTORE_SPAN_STATUSES:
            raise BenchmarkValidationError(
                f"Stage 2 span_results[{index}].status must be one of {', '.join(RESTORE_SPAN_STATUSES)}"
            )
        start_frame = _require_int(raw_span.get("start_frame"), f"stage2.span_results[{index}].start_frame", minimum=0)
        end_frame = _require_int(raw_span.get("end_frame"), f"stage2.span_results[{index}].end_frame", minimum=start_frame)
        inference_calls = _require_int(
            raw_span.get("inference_calls", 0),
            f"stage2.span_results[{index}].inference_calls",
            minimum=0,
        )
        inference_sum += inference_calls
        span_statuses[status] += 1
        frame_count = end_frame - start_frame + 1
        if status == "restored":
            processed_frames += frame_count
        else:
            skipped_frames += frame_count
            skipped_breakdown[status] = skipped_breakdown.get(status, 0) + frame_count
        intervals.append((start_frame, end_frame))

    intervals.sort()
    for previous, current in zip(intervals, intervals[1:]):
        if current[0] <= previous[1]:
            raise BenchmarkValidationError("Stage 2 span_results contain overlapping frame ranges")
    if processed_frames + skipped_frames > source_frames:
        raise BenchmarkValidationError("Stage 2 span_results cover more frames than source_frames")

    total_inference_raw = manifest.get("total_inference_calls")
    if total_inference_raw is None:
        total_inference = inference_sum
    else:
        total_inference = _require_int(total_inference_raw, "stage2.total_inference_calls", minimum=0)
        if total_inference != inference_sum:
            raise BenchmarkValidationError(
                "Stage 2 total_inference_calls must equal the sum of per-span inference_calls"
            )

    extra = _optional_reported_fields(payload)
    result = {
        "kind": "stage2_restore",
        "manifest_status": manifest_status,
        "span_count": len(raw_spans),
        "inference_calls": total_inference,
        "span_statuses": span_statuses,
    }
    return {
        "source_frames": source_frames,
        "processed_frames": processed_frames,
        "skipped_frames": skipped_frames,
        "skipped_breakdown": skipped_breakdown,
        "quality": not_applicable_quality(),
        "result": result,
        "reported_timing": extra["reported_timing"],
        "reported_throughput": {
            "stage_reported_frames_per_second": None,
            "stage_reported_basis": None,
            "detector_calls": None,
            "detector_calls_per_second": None,
        },
        "reported_software": extra["reported_software"],
        "settings": extra["settings"],
    }


def _parse_verification_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], int]:
    if "results" in payload:
        results = payload["results"]
        if not isinstance(results, list) or len(results) != 1:
            raise BenchmarkValidationError(
                "Stage 3 benchmark payload must contain exactly one verification result"
            )
        result_payload = results[0]
        if not isinstance(result_payload, dict):
            raise BenchmarkValidationError("Stage 3 results[0] must be an object")
        default_source_frames = payload.get("source_frames", payload.get("verified_frame_count"))
    else:
        result_payload = payload
        default_source_frames = payload.get("source_frames")

    status = result_payload.get("status")
    if status not in CHECK_STATUSES:
        raise BenchmarkValidationError(f"Stage 3 status must be one of {', '.join(CHECK_STATUSES)}")
    frame_count = _require_int(result_payload.get("frame_count"), "stage3.frame_count", minimum=1)
    _require_bool(result_payload.get("thresholds_calibrated"), "stage3.thresholds_calibrated")
    raw_metrics = result_payload.get("metrics")
    if not isinstance(raw_metrics, dict) or not raw_metrics:
        raise BenchmarkValidationError("Stage 3 metrics must be a non-empty object")
    metrics: dict[str, Any] = {}
    for name, raw_metric in raw_metrics.items():
        if not isinstance(name, str) or not name.strip():
            raise BenchmarkValidationError("Stage 3 metric names must be non-empty strings")
        if not isinstance(raw_metric, dict):
            raise BenchmarkValidationError(f"Stage 3 metrics.{name} must be an object")
        metric = {
            "value": raw_metric.get("value"),
            "status": raw_metric.get("status"),
            "threshold": raw_metric.get("threshold"),
            "reason": raw_metric.get("reason"),
        }
        _validate_metric_check(metric, f"stage3.metrics.{name}")
        metrics[name] = metric
    quality = {
        "status": status,
        "thresholds_calibrated": result_payload["thresholds_calibrated"],
        "metrics": metrics,
    }
    _validate_quality(quality, "stage3.quality")

    retry = result_payload.get("retry")
    if not isinstance(retry, dict):
        raise BenchmarkValidationError("Stage 3 retry must be an object")
    retry_recommended = _require_bool(retry.get("recommended"), "stage3.retry.recommended")
    retries_used = _require_int(retry.get("retries_used"), "stage3.retry.retries_used", minimum=0)
    max_retries = _require_int(retry.get("max_retries"), "stage3.retry.max_retries", minimum=0)
    if retry.get("reason") is not None:
        _require_nonempty_str(retry["reason"], "stage3.retry.reason")

    if default_source_frames is None:
        source_frames = frame_count
    else:
        source_frames = _require_int(default_source_frames, "stage3.source_frames", minimum=1)
        if source_frames < frame_count:
            raise BenchmarkValidationError("Stage 3 source_frames must be >= frame_count")
    result = {
        "kind": "stage3_verify",
        "verification_status": status,
        "frame_count": frame_count,
        "retry_recommended": retry_recommended,
        "retries_used": retries_used,
        "max_retries": max_retries,
    }
    return result, quality, source_frames


def _parse_stage3_payload(payload: dict[str, Any]) -> dict[str, Any]:
    result, quality, source_frames = _parse_verification_payload(payload)
    frame_count = result["frame_count"]
    extra = _optional_reported_fields(payload)
    return {
        "source_frames": source_frames,
        "processed_frames": frame_count,
        "skipped_frames": 0,
        "skipped_breakdown": {},
        "quality": quality,
        "result": result,
        "reported_timing": extra["reported_timing"],
        "reported_throughput": {
            "stage_reported_frames_per_second": None,
            "stage_reported_basis": None,
            "detector_calls": None,
            "detector_calls_per_second": None,
        },
        "reported_software": extra["reported_software"],
        "settings": extra["settings"],
    }


def _parse_stage4_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("measurement_scope") == STAGE4_DIAGNOSTIC_SCOPE:
        raise BenchmarkValidationError(
            "Stage 4 artifact-only assembly timing is diagnostic and cannot be reported as measured product performance"
        )
    if "status" in payload:
        status = payload["status"]
    elif payload.get("complete") is True:
        status = "completed"
    else:
        status = None
    if status not in MUX_STATUSES:
        raise BenchmarkValidationError(f"Stage 4 status must be one of {', '.join(MUX_STATUSES)}")
    if status != "completed":
        raise BenchmarkValidationError("Stage 4 benchmark result JSON must report mux status completed")

    total = _require_int(payload.get("total_video_frames"), "stage4.total_video_frames", minimum=1)
    replaced = _require_int(payload.get("replaced_frame_count"), "stage4.replaced_frame_count", minimum=0)
    passthrough = _require_int(
        payload.get("passthrough_frame_count"),
        "stage4.passthrough_frame_count",
        minimum=0,
    )
    if replaced + passthrough != total:
        raise BenchmarkValidationError(
            "Stage 4 total_video_frames must equal replaced_frame_count + passthrough_frame_count"
        )
    video_reencoded = _require_bool(payload.get("video_reencoded"), "stage4.video_reencoded")
    clean_copied = _require_bool(
        payload.get("clean_passthrough_packet_copied"),
        "stage4.clean_passthrough_packet_copied",
    )
    audio_copied = _require_int(payload.get("audio_streams_copied"), "stage4.audio_streams_copied", minimum=0)
    subtitle_copied = _require_int(
        payload.get("subtitle_streams_copied"),
        "stage4.subtitle_streams_copied",
        minimum=0,
    )
    timeline_verified = _require_bool(payload.get("timeline_verified"), "stage4.timeline_verified")

    extra = _optional_reported_fields(payload)
    result = {
        "kind": "stage4_assemble",
        "mux_status": "completed",
        "total_video_frames": total,
        "replaced_frame_count": replaced,
        "passthrough_frame_count": passthrough,
        "video_reencoded": video_reencoded,
        "clean_passthrough_packet_copied": clean_copied,
        "audio_streams_copied": audio_copied,
        "subtitle_streams_copied": subtitle_copied,
        "timeline_verified": timeline_verified,
    }
    return {
        "source_frames": total,
        "processed_frames": total,
        "skipped_frames": 0,
        "skipped_breakdown": {},
        "quality": not_applicable_quality(),
        "result": result,
        "reported_timing": extra["reported_timing"],
        "reported_throughput": {
            "stage_reported_frames_per_second": None,
            "stage_reported_basis": None,
            "detector_calls": None,
            "detector_calls_per_second": None,
        },
        "reported_software": extra["reported_software"],
        "settings": extra["settings"],
    }


def _parse_upscale_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("status") != "completed":
        raise BenchmarkValidationError("Upscale benchmark result JSON must report status 'completed'")
    engine = _require_nonempty_str(payload.get("engine"), "upscale.engine")
    scale_factor = _require_number(payload.get("scale_factor"), "upscale.scale_factor", strictly_positive=True)
    source_frames = _require_int(payload.get("source_frames"), "upscale.source_frames", minimum=1)
    frames_upscaled = _require_int(payload.get("frames_upscaled"), "upscale.frames_upscaled", minimum=0)
    skipped_frames = _require_int(payload.get("skipped_frames", 0), "upscale.skipped_frames", minimum=0)
    raw_breakdown = payload.get("skipped_breakdown", {})
    if not isinstance(raw_breakdown, dict):
        raise BenchmarkValidationError("upscale.skipped_breakdown must be an object")
    breakdown: dict[str, int] = {}
    breakdown_total = 0
    for key, value in raw_breakdown.items():
        if not isinstance(key, str) or not key.strip():
            raise BenchmarkValidationError("upscale.skipped_breakdown keys must be non-empty strings")
        breakdown_total += _require_int(value, f"upscale.skipped_breakdown.{key}", minimum=0)
        breakdown[key] = value
    if breakdown_total != skipped_frames:
        raise BenchmarkValidationError("upscale.skipped_frames must equal the sum of skipped_breakdown")
    if frames_upscaled + skipped_frames > source_frames:
        raise BenchmarkValidationError("upscale.frames_upscaled + skipped_frames exceeds source_frames")
    tile_count = _require_optional_int(payload.get("tile_count"), "upscale.tile_count", minimum=0)

    if payload.get("verification") is not None:
        if not isinstance(payload["verification"], dict):
            raise BenchmarkValidationError("upscale.verification must be an object")
        verification_payload = dict(payload["verification"])
        verification_payload.setdefault("source_frames", frames_upscaled)
        _result, quality, _source_frames = _parse_verification_payload(verification_payload)
    else:
        quality = not_applicable_quality()

    extra = _optional_reported_fields(payload)
    result = {
        "kind": "upscale",
        "engine": engine,
        "scale_factor": scale_factor,
        "frames_upscaled": frames_upscaled,
        "tile_count": tile_count,
    }
    return {
        "source_frames": source_frames,
        "processed_frames": frames_upscaled,
        "skipped_frames": skipped_frames,
        "skipped_breakdown": breakdown,
        "quality": quality,
        "result": result,
        "reported_timing": extra["reported_timing"],
        "reported_throughput": {
            "stage_reported_frames_per_second": None,
            "stage_reported_basis": None,
            "detector_calls": None,
            "detector_calls_per_second": None,
        },
        "reported_software": extra["reported_software"],
        "settings": extra["settings"],
    }


def parse_stage_result(stage: str, payload: Any) -> dict[str, Any]:
    """Parse a genuine stage result payload into unified benchmark fields.

    ``stage`` must be one of ``stage1_scan``, ``stage2_restore``,
    ``stage3_verify``, ``stage4_assemble``, or ``upscale``. The payload is never
    synthesized here; malformed or unsupported payloads raise
    :class:`BenchmarkValidationError`.
    """

    if stage not in MEASURED_STAGES:
        raise BenchmarkValidationError(
            f"stage must be one of {', '.join(MEASURED_STAGES)}; got {stage!r}"
        )
    if not isinstance(payload, dict):
        raise BenchmarkValidationError("stage payload must be a JSON object")

    if stage == "stage1_scan":
        parsed = _parse_stage1_payload(payload)
    elif stage == "stage2_restore":
        parsed = _parse_stage2_payload(payload)
    elif stage == "stage3_verify":
        parsed = _parse_stage3_payload(payload)
    elif stage == "stage4_assemble":
        parsed = _parse_stage4_payload(payload)
    else:
        parsed = _parse_upscale_payload(payload)

    allowed_top = {
        "source_frames",
        "processed_frames",
        "skipped_frames",
        "skipped_breakdown",
        "quality",
        "result",
        "reported_timing",
        "reported_throughput",
        "reported_software",
        "settings",
    }
    if set(parsed) != allowed_top:
        raise BenchmarkValidationError("internal parser output shape mismatch")
    return parsed


def build_not_run_record(
    *,
    case_id: str,
    title: str,
    stage: str,
    application: str,
    execution_state: str = "gated",
    prerequisites: list[str] | tuple[str, ...],
    notes: list[str] | tuple[str, ...] = (),
    generated_at: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build and validate an explicit not-run record for a ready/gated/skipped case."""

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "record_type": RECORD_TYPE,
        "run_id": run_id or f"not-run:{case_id}",
        "case_id": case_id,
        "title": title,
        "stage": stage,
        "application": application,
        "status": "not_run",
        "execution_state": execution_state,
        "generated_at": generated_at or utc_now(),
        "started_at": None,
        "completed_at": None,
        "command": [],
        "notes": list(notes),
        "prerequisites": list(prerequisites),
        "hardware": None,
        "runtime": None,
        "artifacts": None,
        "settings": None,
        "timing": None,
        "throughput": None,
        "frames": None,
        "memory": None,
        "disk_footprint": None,
        "quality": None,
        "result": None,
    }
    return validate_record(record)


def build_measured_record(
    *,
    run_id: str,
    case_id: str,
    title: str,
    stage: str,
    application: str,
    command: list[str],
    started_at: str,
    completed_at: str,
    generated_at: str | None = None,
    hardware: dict[str, Any],
    runtime: dict[str, Any],
    artifacts: list[dict[str, Any]],
    settings: dict[str, Any],
    timing: dict[str, Any],
    parsed: dict[str, Any],
    memory: dict[str, Any],
    disk_footprint: dict[str, Any],
    notes: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build and validate one measured record from measured inputs."""

    frames = {
        "source_frames": parsed["source_frames"],
        "processed_frames": parsed["processed_frames"],
        "skipped_frames": parsed["skipped_frames"],
        "skipped_breakdown": dict(parsed["skipped_breakdown"]),
    }
    wall_seconds = _require_number(timing.get("wall_seconds"), "timing.wall_seconds", strictly_positive=True)
    fps = round(frames["source_frames"] / wall_seconds, 6)
    if fps <= 0.0:
        # Extremely slow runs can round to zero; keep a positive representable value.
        fps = frames["source_frames"] / wall_seconds
    reported_throughput = parsed["reported_throughput"]
    throughput = {
        "frames_per_second": fps,
        "unit": "source_frames_per_second",
        "basis": "source_frames / timing.wall_seconds",
        "stage_reported_frames_per_second": reported_throughput.get("stage_reported_frames_per_second"),
        "stage_reported_basis": reported_throughput.get("stage_reported_basis"),
        "detector_calls": reported_throughput.get("detector_calls"),
        "detector_calls_per_second": reported_throughput.get("detector_calls_per_second"),
    }
    record = {
        "schema_version": SCHEMA_VERSION,
        "record_type": RECORD_TYPE,
        "run_id": run_id,
        "case_id": case_id,
        "title": title,
        "stage": stage,
        "application": application,
        "status": "measured",
        "execution_state": "measured",
        "generated_at": generated_at or completed_at,
        "started_at": started_at,
        "completed_at": completed_at,
        "command": list(command),
        "notes": list(notes),
        "prerequisites": [],
        "hardware": hardware,
        "runtime": runtime,
        "artifacts": list(artifacts),
        "settings": dict(settings),
        "timing": dict(timing),
        "throughput": throughput,
        "frames": frames,
        "memory": memory,
        "disk_footprint": disk_footprint,
        "quality": parsed["quality"],
        "result": parsed["result"],
    }
    return validate_record(record)
