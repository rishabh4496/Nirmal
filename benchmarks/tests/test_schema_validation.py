"""Validation and stage-payload parsing tests for benchmark schema v1."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import benchmark_schema as schema
import run_benchmark
from benchmark_cases import CANONICAL_CASES, build_plan
from benchmark_measure import build_disk_footprint
from benchmark_schema import (
    BenchmarkValidationError,
    build_measured_record,
    build_not_run_record,
    parse_stage_result,
    validate_plan,
    validate_record,
)


def _build_record(
    stage: str,
    payload: dict,
    *,
    hardware: dict,
    runtime: dict,
    artifacts: list[dict],
    memory: dict,
) -> dict:
    parsed = parse_stage_result(stage, payload)
    artifacts_copy = copy.deepcopy(artifacts)
    timing = {
        "wall_seconds": 2.0,
        "command_exit_code": 0,
        "reported": dict(parsed["reported_timing"]),
    }
    return build_measured_record(
        run_id=f"run-test-{stage}",
        case_id=f"test.{stage}",
        title=f"Test fixture for {stage}",
        stage=stage,
        application="nirmal",
        command=["python", "benchmarks/run_benchmark.py"],
        started_at="2026-12-29T00:00:00Z",
        completed_at="2026-12-29T00:00:02Z",
        hardware=hardware,
        runtime=runtime,
        artifacts=artifacts_copy,
        settings=dict(parsed["settings"] or {}),
        timing=timing,
        parsed=parsed,
        memory=memory,
        disk_footprint=build_disk_footprint(artifacts_copy),
    )


def test_parse_stage1_payload(stage1_payload: dict) -> None:
    parsed = parse_stage_result("stage1_scan", stage1_payload)
    assert parsed["source_frames"] == 24
    assert parsed["processed_frames"] == 24
    assert parsed["skipped_frames"] == 0
    assert parsed["skipped_breakdown"] == {}
    assert parsed["quality"] == schema.not_applicable_quality()
    assert parsed["result"] == {
        "kind": "stage1_scan",
        "spans_total": 1,
        "spans_by_kind": {"clean_passthrough": 1, "mosaic_ltx": 0, "prior_demosaic_rescue": 0},
        "detector_calls": 4,
        "detector_inference_seconds": 0.2,
    }
    assert parsed["reported_timing"]["scan_elapsed_seconds"] == 1.92
    assert parsed["reported_throughput"]["stage_reported_frames_per_second"] == 12.5
    assert parsed["reported_throughput"]["stage_reported_basis"]
    assert parsed["reported_throughput"]["detector_calls"] == 4
    assert parsed["reported_software"]["python"] == "3.12.10"
    assert parsed["reported_software"]["implementation"] == "CPython"
    assert parsed["reported_software"]["packages"]["nirmal-core"] == "0.1.0"
    assert parsed["reported_software"]["packages"]["torch"] == "2.14.0+cu130"
    assert parsed["settings"] == {"device": "cuda", "coarse_stride": 6}


def test_parse_stage1_rejects_wrong_benchmark(stage1_payload: dict) -> None:
    stage1_payload["benchmark"] = "other"
    with pytest.raises(BenchmarkValidationError, match="benchmark"):
        parse_stage_result("stage1_scan", stage1_payload)


def test_parse_stage2_payload(stage2_payload: dict) -> None:
    parsed = parse_stage_result("stage2_restore", stage2_payload)
    assert parsed["source_frames"] == 10
    assert parsed["processed_frames"] == 3
    assert parsed["skipped_frames"] == 7
    assert parsed["skipped_breakdown"] == {"skipped_clean": 3, "skipped_disabled": 4}
    assert parsed["result"] == {
        "kind": "stage2_restore",
        "manifest_status": "completed",
        "span_count": 3,
        "inference_calls": 3,
        "span_statuses": {
            "restored": 1,
            "skipped_clean": 1,
            "skipped_disabled": 1,
            "missing_roi": 0,
            "unavailable": 0,
            "failed": 0,
            "cancelled": 0,
        },
    }
    assert parsed["quality"] == schema.not_applicable_quality()
    assert parsed["settings"] == {"device": "cuda"}


def test_parse_stage2_accepts_nested_manifest_payload(stage2_payload: dict) -> None:
    nested = {
        "source_frames": stage2_payload["source_frames"],
        "manifest": {
            "status": stage2_payload["status"],
            "total_inference_calls": stage2_payload["total_inference_calls"],
            "span_results": stage2_payload["span_results"],
        },
        "media": {"frame_count": 10},
    }
    parsed = parse_stage_result("stage2_restore", nested)
    assert parsed["processed_frames"] == 3
    assert parsed["skipped_frames"] == 7


def test_parse_stage2_rejects_invalid_payloads(stage2_payload: dict) -> None:
    overlapping = copy.deepcopy(stage2_payload)
    overlapping["span_results"][1]["start_frame"] = 2
    overlapping["span_results"][1]["end_frame"] = 4
    with pytest.raises(BenchmarkValidationError, match="overlapping"):
        parse_stage_result("stage2_restore", overlapping)

    mismatch = copy.deepcopy(stage2_payload)
    mismatch["total_inference_calls"] = 99
    with pytest.raises(BenchmarkValidationError, match="total_inference_calls"):
        parse_stage_result("stage2_restore", mismatch)

    missing_source = copy.deepcopy(stage2_payload)
    del missing_source["source_frames"]
    with pytest.raises(BenchmarkValidationError, match="source_frames"):
        parse_stage_result("stage2_restore", missing_source)

    too_many = copy.deepcopy(stage2_payload)
    too_many["source_frames"] = 5
    with pytest.raises(BenchmarkValidationError, match="cover more frames"):
        parse_stage_result("stage2_restore", too_many)


def test_parse_stage3_payload(stage3_payload: dict) -> None:
    parsed = parse_stage_result("stage3_verify", stage3_payload)
    assert parsed["source_frames"] == 4
    assert parsed["processed_frames"] == 4
    assert parsed["skipped_frames"] == 0
    assert parsed["quality"]["status"] == "unavailable"
    assert parsed["quality"]["thresholds_calibrated"] is False
    assert parsed["quality"]["metrics"]["residual_mosaic_fraction"] == {
        "value": None,
        "status": "unavailable",
        "threshold": 0.05,
        "reason": "no residual detector supplied",
    }
    assert parsed["result"] == {
        "kind": "stage3_verify",
        "verification_status": "unavailable",
        "frame_count": 4,
        "retry_recommended": False,
        "retries_used": 0,
        "max_retries": 2,
    }
    assert parsed["settings"] == {"residual_block_threshold": 0.05}


def test_parse_stage3_passing_and_wrapper(stage3_passing_payload: dict) -> None:
    parsed = parse_stage_result("stage3_verify", stage3_passing_payload)
    assert parsed["quality"]["status"] == "pass"
    assert parsed["result"]["verification_status"] == "pass"

    wrapper = {
        "verified_frame_count": 4,
        "results": [stage3_passing_payload],
    }
    parsed_wrapper = parse_stage_result("stage3_verify", wrapper)
    assert parsed_wrapper["source_frames"] == 4
    assert parsed_wrapper["quality"]["status"] == "pass"


def test_parse_stage3_rejects_invalid_payloads(stage3_payload: dict) -> None:
    mismatch = copy.deepcopy(stage3_payload)
    mismatch["status"] = "pass"
    with pytest.raises(BenchmarkValidationError, match="aggregate status"):
        parse_stage_result("stage3_verify", mismatch)

    missing_metric_value = copy.deepcopy(stage3_payload)
    missing_metric_value["metrics"]["sharpness_gain"]["value"] = None
    missing_metric_value["metrics"]["sharpness_gain"]["status"] = "pass"
    with pytest.raises(BenchmarkValidationError, match="unavailable"):
        parse_stage_result("stage3_verify", missing_metric_value)

    multiple = {"results": [stage3_payload, stage3_payload]}
    with pytest.raises(BenchmarkValidationError, match="exactly one verification result"):
        parse_stage_result("stage3_verify", multiple)

    no_metrics = copy.deepcopy(stage3_payload)
    no_metrics["metrics"] = {}
    with pytest.raises(BenchmarkValidationError, match="metrics"):
        parse_stage_result("stage3_verify", no_metrics)

    no_retry = copy.deepcopy(stage3_payload)
    del no_retry["retry"]
    with pytest.raises(BenchmarkValidationError, match="retry"):
        parse_stage_result("stage3_verify", no_retry)


def test_parse_stage4_direct_and_jobs_shapes(stage4_payload: dict) -> None:
    parsed = parse_stage_result("stage4_assemble", stage4_payload)
    assert parsed["source_frames"] == 10
    assert parsed["processed_frames"] == 10
    assert parsed["skipped_frames"] == 0
    assert parsed["quality"] == schema.not_applicable_quality()
    assert parsed["result"] == {
        "kind": "stage4_assemble",
        "mux_status": "completed",
        "total_video_frames": 10,
        "replaced_frame_count": 3,
        "passthrough_frame_count": 7,
        "video_reencoded": True,
        "clean_passthrough_packet_copied": False,
        "audio_streams_copied": 1,
        "subtitle_streams_copied": 0,
        "timeline_verified": True,
    }

    jobs_payload = {
        "complete": True,
        "strategy": "frame_replacement_reencode",
        "total_video_frames": 10,
        "replaced_frame_count": 3,
        "passthrough_frame_count": 7,
        "video_reencoded": True,
        "clean_passthrough_packet_copied": False,
        "timeline_verified": True,
        "audio_streams_copied": 1,
        "subtitle_streams_copied": 0,
    }
    parsed_jobs = parse_stage_result("stage4_assemble", jobs_payload)
    assert parsed_jobs["result"] == parsed["result"]


def test_parse_stage4_rejects_invalid_payloads(stage4_payload: dict) -> None:
    failed = copy.deepcopy(stage4_payload)
    failed["status"] = "failed"
    with pytest.raises(BenchmarkValidationError, match="completed"):
        parse_stage_result("stage4_assemble", failed)

    mismatch = copy.deepcopy(stage4_payload)
    mismatch["replaced_frame_count"] = 9
    with pytest.raises(BenchmarkValidationError, match="total_video_frames"):
        parse_stage_result("stage4_assemble", mismatch)

    missing_status = copy.deepcopy(stage4_payload)
    del missing_status["status"]
    with pytest.raises(BenchmarkValidationError, match="status"):
        parse_stage_result("stage4_assemble", missing_status)


def test_parse_upscale_payload(upscale_payload: dict, stage3_passing_payload: dict) -> None:
    parsed = parse_stage_result("upscale", upscale_payload)
    assert parsed["source_frames"] == 2
    assert parsed["processed_frames"] == 1
    assert parsed["skipped_frames"] == 1
    assert parsed["skipped_breakdown"] == {"clean_passthrough": 1}
    assert parsed["quality"] == schema.not_applicable_quality()
    assert parsed["result"] == {
        "kind": "upscale",
        "engine": "realesrgan-x4plus",
        "scale_factor": 4.0,
        "frames_upscaled": 1,
        "tile_count": 4,
    }

    with_verification = copy.deepcopy(upscale_payload)
    with_verification["source_frames"] = 1
    with_verification["frames_upscaled"] = 1
    with_verification["skipped_frames"] = 0
    with_verification["skipped_breakdown"] = {}
    verification = copy.deepcopy(stage3_passing_payload)
    verification["frame_count"] = 1
    verification["end_frame"] = 0
    with_verification["verification"] = verification
    parsed_with_verification = parse_stage_result("upscale", with_verification)
    assert parsed_with_verification["quality"]["status"] == "pass"


def test_parse_upscale_rejects_invalid_payloads(upscale_payload: dict) -> None:
    failed = copy.deepcopy(upscale_payload)
    failed["status"] = "failed"
    with pytest.raises(BenchmarkValidationError, match="completed"):
        parse_stage_result("upscale", failed)

    breakdown = copy.deepcopy(upscale_payload)
    breakdown["skipped_breakdown"] = {"clean_passthrough": 0}
    with pytest.raises(BenchmarkValidationError, match="skipped_frames"):
        parse_stage_result("upscale", breakdown)

    too_many = copy.deepcopy(upscale_payload)
    too_many["frames_upscaled"] = 2
    with pytest.raises(BenchmarkValidationError, match="exceeds source_frames"):
        parse_stage_result("upscale", too_many)

    bad_scale = copy.deepcopy(upscale_payload)
    bad_scale["scale_factor"] = 0
    with pytest.raises(BenchmarkValidationError, match="scale_factor"):
        parse_stage_result("upscale", bad_scale)


@pytest.mark.parametrize(
    ("stage", "payload_fixture"),
    [
        ("stage1_scan", "stage1_payload"),
        ("stage2_restore", "stage2_payload"),
        ("stage3_verify", "stage3_payload"),
        ("stage4_assemble", "stage4_payload"),
        ("upscale", "upscale_payload"),
    ],
)
def test_build_measured_record_for_each_stage(
    stage: str,
    payload_fixture: str,
    request: pytest.FixtureRequest,
    sample_hardware: dict,
    sample_runtime: dict,
    sample_artifacts: list[dict],
    sample_memory: dict,
) -> None:
    payload = request.getfixturevalue(payload_fixture)
    record = _build_record(
        stage,
        payload,
        hardware=sample_hardware,
        runtime=sample_runtime,
        artifacts=sample_artifacts,
        memory=sample_memory,
    )
    validate_record(record)
    assert record["status"] == "measured"
    assert record["record_type"] == schema.RECORD_TYPE
    assert record["result"]["kind"] == stage
    assert record["frames"]["skipped_frames"] == sum(
        record["frames"]["skipped_breakdown"].values()
    )
    expected_fps = record["frames"]["source_frames"] / record["timing"]["wall_seconds"]
    assert record["throughput"]["frames_per_second"] == pytest.approx(expected_fps, rel=1e-5)


def test_measured_record_rejects_inconsistencies(
    stage1_payload: dict,
    stage2_payload: dict,
    stage3_payload: dict,
    sample_hardware: dict,
    sample_runtime: dict,
    sample_artifacts: list[dict],
    sample_memory: dict,
) -> None:
    record = _build_record(
        "stage2_restore",
        stage2_payload,
        hardware=sample_hardware,
        runtime=sample_runtime,
        artifacts=sample_artifacts,
        memory=sample_memory,
    )

    bad = copy.deepcopy(record)
    bad["throughput"]["frames_per_second"] += 1.0
    with pytest.raises(BenchmarkValidationError, match="must equal frames.source_frames"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["frames"]["skipped_frames"] += 1
    with pytest.raises(BenchmarkValidationError, match="skipped_breakdown"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["disk_footprint"]["total_bytes"] += 1
    with pytest.raises(BenchmarkValidationError, match="total_bytes"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["artifacts"] = [a for a in bad["artifacts"] if a["role"] != "input"]
    with pytest.raises(BenchmarkValidationError, match="input"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["artifacts"] = [a for a in bad["artifacts"] if a["role"] != "result"]
    with pytest.raises(BenchmarkValidationError, match="result"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["prerequisites"] = ["should not be present"]
    with pytest.raises(BenchmarkValidationError, match="prerequisites"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["command"] = []
    with pytest.raises(BenchmarkValidationError, match="command"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["result"]["kind"] = "stage1_scan"
    with pytest.raises(BenchmarkValidationError, match="kind"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["memory"]["peak_vram"]["reason"] = None
    with pytest.raises(BenchmarkValidationError, match="reason"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["application"] = "comparison"
    with pytest.raises(BenchmarkValidationError, match="comparison"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["stage"] = "end_to_end"
    bad["result"]["kind"] = "end_to_end"
    with pytest.raises(BenchmarkValidationError, match="end_to_end"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["started_at"] = "2026-12-29T00:00:00"
    with pytest.raises(BenchmarkValidationError, match="UTC"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["unexpected"] = True
    with pytest.raises(BenchmarkValidationError, match="unexpected key"):
        validate_record(bad)

    stage3_record = _build_record(
        "stage3_verify",
        stage3_payload,
        hardware=sample_hardware,
        runtime=sample_runtime,
        artifacts=sample_artifacts,
        memory=sample_memory,
    )
    bad_stage3 = copy.deepcopy(stage3_record)
    bad_stage3["result"]["verification_status"] = "fail"
    with pytest.raises(BenchmarkValidationError, match="quality.status"):
        validate_record(bad_stage3)


def test_measured_stage4_requires_completed(
    stage4_payload: dict,
    sample_hardware: dict,
    sample_runtime: dict,
    sample_artifacts: list[dict],
    sample_memory: dict,
) -> None:
    record = _build_record(
        "stage4_assemble",
        stage4_payload,
        hardware=sample_hardware,
        runtime=sample_runtime,
        artifacts=sample_artifacts,
        memory=sample_memory,
    )
    bad = copy.deepcopy(record)
    bad["result"]["mux_status"] = "failed"
    with pytest.raises(BenchmarkValidationError, match="completed"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["result"]["replaced_frame_count"] = 1
    with pytest.raises(BenchmarkValidationError, match="replaced_frame_count"):
        validate_record(bad)


def test_render_comparison_requires_strict_settings_and_complete_hardware_match(
    stage1_payload: dict,
    sample_hardware: dict,
    sample_runtime: dict,
    sample_artifacts: list[dict],
    sample_memory: dict,
) -> None:
    nirmal = _build_record(
        "stage1_scan",
        stage1_payload,
        hardware=sample_hardware,
        runtime=sample_runtime,
        artifacts=sample_artifacts,
        memory=sample_memory,
    )
    nirmal["application"] = "nirmal"
    nirmal["run_id"] = "run-nirmal"
    nirmal["case_id"] = "test-fixture.nirmal.stage1"
    kukkiri = copy.deepcopy(nirmal)
    kukkiri["application"] = "kukkiri"
    kukkiri["run_id"] = "run-kukkiri"
    kukkiri["case_id"] = "test-fixture.kukkiri.stage1"
    nirmal["settings"] = {"nested": {"flag": True, "scale": 2}, "items": [False, 1]}
    kukkiri["settings"] = {"items": [False, 1], "nested": {"scale": 2, "flag": True}}

    comparison = run_benchmark.render_comparison(nirmal, kukkiri)
    assert (
        "Both records passed harness validation and use matching input hashes, "
        "settings, hardware, and source frame counts."
    ) in comparison
    not_run = build_not_run_record(
        case_id="test-fixture.not-run",
        title="Not run fixture",
        stage="stage1_scan",
        application="nirmal",
        execution_state="ready",
        prerequisites=["Synthetic comparison validation"],
        generated_at="2026-12-29T00:00:00Z",
    )
    with pytest.raises(BenchmarkValidationError, match="two measured records"):
        run_benchmark.render_comparison(not_run, kukkiri)

    for mismatched_settings in (
        {"nested": {"flag": 1, "scale": 2}, "items": [False, 1]},
        {"nested": {"flag": True, "scale": 2.0}, "items": [False, 1]},
        {"nested": {"flag": True, "scale": 2}, "items": [False, 1.0]},
    ):
        mismatched = copy.deepcopy(kukkiri)
        mismatched["settings"] = mismatched_settings
        with pytest.raises(BenchmarkValidationError, match="identical settings"):
            run_benchmark.render_comparison(nirmal, mismatched)

    for hardware_field, hardware_value in (
        (
            "ram_total",
            {"value": 34359738368, "method": "test RAM probe", "reason": None},
        ),
        (
            "gpu_probe",
            {"available": True, "method": "other GPU probe", "reason": None},
        ),
    ):
        mismatched_hardware = copy.deepcopy(kukkiri)
        mismatched_hardware["hardware"][hardware_field] = hardware_value
        with pytest.raises(BenchmarkValidationError, match="identical hardware"):
            run_benchmark.render_comparison(nirmal, mismatched_hardware)

    mismatched_frames = copy.deepcopy(kukkiri)
    mismatched_frames["frames"]["source_frames"] = 23
    mismatched_frames["frames"]["processed_frames"] = 23
    mismatched_frames["throughput"]["frames_per_second"] = 11.5
    with pytest.raises(BenchmarkValidationError, match="frames.source_frames"):
        run_benchmark.render_comparison(nirmal, mismatched_frames)


def test_validation_rejects_placeholders_and_wrong_execution_state(
    stage1_payload: dict,
    sample_hardware: dict,
    sample_runtime: dict,
    sample_artifacts: list[dict],
    sample_memory: dict,
) -> None:
    record = _build_record(
        "stage1_scan",
        stage1_payload,
        hardware=sample_hardware,
        runtime=sample_runtime,
        artifacts=sample_artifacts,
        memory=sample_memory,
    )
    bad = copy.deepcopy(record)
    bad["run_id"] = "TBD"
    with pytest.raises(BenchmarkValidationError, match="placeholder"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["artifacts"][0]["sha256"] = "0" * 64
    with pytest.raises(BenchmarkValidationError, match="placeholder digest"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["execution_state"] = "gated"
    with pytest.raises(BenchmarkValidationError, match="execution_state measured"):
        validate_record(bad)


def test_not_run_record_and_plan_rules() -> None:
    record = build_not_run_record(
        case_id="test.not_run",
        title="Not run fixture",
        stage="upscale",
        application="nirmal",
        prerequisites=["Verified upscaler artifact", "Representative clip"],
        notes=["No measurement was attempted."],
        generated_at="2026-12-29T00:00:00Z",
    )
    validate_record(record)
    assert record["status"] == "not_run"
    assert record["command"] == []
    for key in schema.MEASURED_ONLY_KEYS:
        assert record[key] is None

    ready = copy.deepcopy(record)
    ready["execution_state"] = "ready"
    validate_record(ready)

    with pytest.raises(BenchmarkValidationError, match="prerequisites"):
        build_not_run_record(
            case_id="test.empty",
            title="Empty prerequisites",
            stage="upscale",
            application="nirmal",
            prerequisites=[],
        )

    bad = copy.deepcopy(record)
    bad["command"] = ["echo", "not allowed"]
    with pytest.raises(BenchmarkValidationError, match="command"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["hardware"] = {}
    with pytest.raises(BenchmarkValidationError, match="hardware"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["started_at"] = "2026-12-29T00:00:00Z"
    with pytest.raises(BenchmarkValidationError, match="started_at"):
        validate_record(bad)

    bad = copy.deepcopy(record)
    bad["prerequisites"] = []
    with pytest.raises(BenchmarkValidationError, match="prerequisites"):
        validate_record(bad)

    plan = build_plan(generated_at="2026-12-29T00:00:00Z")
    validate_plan(plan)
    assert len(plan["records"]) == len(CANONICAL_CASES)
    assert all(item["status"] == "not_run" for item in plan["records"])
    assert all(item["prerequisites"] for item in plan["records"])
    assert len({item["case_id"] for item in plan["records"]}) == len(CANONICAL_CASES)
    assert {item["stage"] for item in plan["records"]} >= {
        "stage1_scan",
        "stage2_restore",
        "stage3_verify",
        "stage4_assemble",
        "upscale",
        "end_to_end",
    }
    comparison = next(
        item for item in plan["records"] if item["application"] == "comparison"
    )
    assert comparison["case_id"].startswith("comparison.")
    assert comparison["status"] == "not_run"
    assert comparison["execution_state"] == "gated"
    states = {record["case_id"]: record["execution_state"] for record in plan["records"]}
    assert states["nirmal.stage1.scan.sparse-70-clean"] == "gated"
    assert states["nirmal.stage1.scan.ts-zero-frames"] == "skipped"
    assert states["nirmal.stage1.scan.prior-demosaiced-rescue"] == "gated"
    assert states["nirmal.upscale.representative"] == "gated"
    assert states["kukkiri.end-to-end.representative"] == "gated"

    duplicate = copy.deepcopy(plan)
    duplicate["records"].append(copy.deepcopy(plan["records"][0]))
    with pytest.raises(BenchmarkValidationError, match="duplicate case_id"):
        validate_plan(duplicate)

    measured_in_plan = copy.deepcopy(plan)
    measured_in_plan["records"][0]["status"] = "measured"
    with pytest.raises(BenchmarkValidationError, match="only not_run"):
        validate_plan(measured_in_plan)


def test_schema_json_matches_python_schema() -> None:
    schema_path = Path(__file__).resolve().parents[1] / "schema" / "benchmark.schema.json"
    document = json.loads(schema_path.read_text(encoding="utf-8"))
    defs = document["$defs"]
    assert document["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert set(defs["record"]["properties"]) == set(schema.RECORD_KEYS)
    assert set(defs["record"]["required"]) == set(schema.RECORD_KEYS)
    assert defs["record"]["properties"]["record_type"]["const"] == schema.RECORD_TYPE
    assert defs["record"]["properties"]["stage"]["enum"] == list(schema.STAGES)
    assert defs["record"]["properties"]["application"]["enum"] == list(schema.APPLICATIONS)
    assert defs["plan"]["properties"]["document_type"]["const"] == schema.PLAN_TYPE
    not_run_then = defs["record"]["allOf"][0]["then"]["properties"]
    assert set(not_run_then) - {"command", "prerequisites", "execution_state"} == set(schema.MEASURED_ONLY_KEYS)
    assert defs["record"]["properties"]["execution_state"]["enum"] == list(schema.EXECUTION_STATES)
    assert "ready" in defs["record"]["allOf"][0]["then"]["properties"]["execution_state"]["enum"]
    assert set(defs["diskFootprint"]["required"]) == {
        "input_bytes", "model_bytes", "output_bytes", "total_bytes", "peak_temp_dir", "method"
    }
    assert defs["stage1Result"]["properties"]["kind"]["const"] == "stage1_scan"
    assert defs["stage2Result"]["properties"]["kind"]["const"] == "stage2_restore"
    assert defs["stage3Result"]["properties"]["kind"]["const"] == "stage3_verify"
    assert defs["stage4Result"]["properties"]["kind"]["const"] == "stage4_assemble"
    assert defs["upscaleResult"]["properties"]["kind"]["const"] == "upscale"
    assert defs["record"]["allOf"][1]["then"]["allOf"]
    schema_canonical_cases: dict[str, dict[str, str]] = {}
    for rule in defs["record"]["allOf"]:
        case_id = rule.get("if", {}).get("properties", {}).get("case_id")
        fields = rule.get("then", {}).get("properties", {})
        if case_id is None or not {"stage", "application", "execution_state"} <= set(fields):
            continue
        case_ids = case_id["enum"] if "enum" in case_id else [case_id["const"]]
        for canonical_id in case_ids:
            schema_canonical_cases[canonical_id] = {
                name: fields[name]["const"] for name in ("stage", "application", "execution_state")
            }
    expected_canonical_cases = {
        case.case_id: {
            "stage": case.stage,
            "application": case.application,
            "execution_state": case.execution_state,
        }
        for case in CANONICAL_CASES
    }
    assert schema_canonical_cases == expected_canonical_cases
    assert set(defs["plan"]["required"]) == {
        "schema_version",
        "document_type",
        "generated_at",
        "records",
    }


def test_canonical_not_run_record_matches_python_and_json_schema() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema_path = Path(__file__).resolve().parents[1] / "schema" / "benchmark.schema.json"
    document = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(document)
    case = next(item for item in CANONICAL_CASES if item.case_id == "nirmal.stage1.scan.ts-zero-frames")
    record = build_not_run_record(
        case_id=case.case_id,
        title=case.title,
        stage=case.stage,
        application=case.application,
        execution_state=case.execution_state,
        prerequisites=list(case.prerequisites),
        notes=list(case.notes),
        generated_at="2026-12-29T00:00:00Z",
    )
    validate_record(record)
    validator.validate(record)

    for field, value in (
        ("stage", "stage2_restore"),
        ("application", "kukkiri"),
        ("execution_state", "ready"),
    ):
        invalid = copy.deepcopy(record)
        invalid[field] = value
        with pytest.raises(BenchmarkValidationError):
            validate_record(invalid)
        assert not validator.is_valid(invalid), field


@pytest.mark.parametrize(
    ("value", "should_accept"),
    [
        ("cuda", True),
        ("", True),
        ("  \u0085", True),
        ("\ufeffTBD\ufeff", True),
        ("TBD", False),
        ("\u0085TBD\u0085", False),
        ("\u001cplaceholder\u00a0", False),
        ("fa\u212ae", False),
        ("un\u212anown", False),
        ("n/a", False),
        ("NA", False),
    ],
)
def test_settings_json_schema_matches_python_placeholder_validation(
    value: str,
    should_accept: bool,
    stage1_payload: dict,
    sample_hardware: dict,
    sample_runtime: dict,
    sample_artifacts: list[dict],
    sample_memory: dict,
) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema_path = Path(__file__).resolve().parents[1] / "schema" / "benchmark.schema.json"
    document = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(document)
    record = _build_record(
        "stage1_scan",
        stage1_payload,
        hardware=sample_hardware,
        runtime=sample_runtime,
        artifacts=sample_artifacts,
        memory=sample_memory,
    )
    record["settings"] = {"nested": {"label": value}, "items": [value]}

    if should_accept:
        validate_record(record)
        assert validator.is_valid(record), value
    else:
        with pytest.raises(BenchmarkValidationError):
            validate_record(record)
        assert not validator.is_valid(record), value


@pytest.mark.parametrize(
    ("value", "should_accept"),
    [
        ("runtime", True),
        ("", False),
        ("   ", False),
        ("\u0085", False),
        ("\ufeff", True),
        ("TBD", False),
        ("\u0085TBD\u0085", False),
        ("fa\u212ae", False),
        ("un\u212anown", False),
    ],
)
def test_nonempty_string_json_schema_matches_python_validation(
    value: str,
    should_accept: bool,
    stage1_payload: dict,
    sample_hardware: dict,
    sample_runtime: dict,
    sample_artifacts: list[dict],
    sample_memory: dict,
) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema_path = Path(__file__).resolve().parents[1] / "schema" / "benchmark.schema.json"
    document = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(document)
    record = _build_record(
        "stage1_scan",
        stage1_payload,
        hardware=sample_hardware,
        runtime=sample_runtime,
        artifacts=sample_artifacts,
        memory=sample_memory,
    )
    record["run_id"] = value

    if should_accept:
        validate_record(record)
        assert validator.is_valid(record), repr(value)
    else:
        with pytest.raises(BenchmarkValidationError):
            validate_record(record)
        assert not validator.is_valid(record), repr(value)
