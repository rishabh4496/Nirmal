"""Shared fixtures for benchmark schema/measurement tests (no inference)."""

from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))


@pytest.fixture
def stage1_payload() -> dict:
    return {
        "benchmark": "nirmal-stage1-scan",
        "schema_version": 1,
        "media": {"frame_count": 24},
        "spans": {
            "total": 1,
            "counts_by_kind": {
                "clean_passthrough": 1,
                "mosaic_ltx": 0,
                "prior_demosaic_rescue": 0,
            },
        },
        "throughput": {
            "frames_per_second_including_probe_decode_and_scan": 12.5,
            "detector_calls": 4,
            "detector_calls_per_second_excluding_decode": 20.0,
        },
        "timing": {
            "scan_elapsed_seconds": 1.92,
            "model_load_seconds": 0.5,
            "detector_inference_seconds": 0.2,
        },
        "software": {
            "python": "3.12.10",
            "implementation": "CPython",
            "nirmal_core": "0.1.0",
            "torch": "2.14.0+cu130",
            "numpy": "2.5.5",
        },
        "settings": {"device": "cuda", "coarse_stride": 6},
    }


@pytest.fixture
def stage2_payload() -> dict:
    return {
        "source_frames": 10,
        "status": "completed",
        "total_inference_calls": 3,
        "span_results": [
            {"span_id": "a", "status": "restored", "start_frame": 0, "end_frame": 2, "inference_calls": 2},
            {"span_id": "b", "status": "skipped_clean", "start_frame": 3, "end_frame": 5, "inference_calls": 0},
            {"span_id": "c", "status": "skipped_disabled", "start_frame": 6, "end_frame": 9, "inference_calls": 1},
        ],
        "settings": {"device": "cuda"},
    }


@pytest.fixture
def stage3_payload() -> dict:
    return {
        "status": "unavailable",
        "frame_count": 4,
        "start_frame": 0,
        "end_frame": 3,
        "source_sha256": "a" * 64,
        "thresholds_calibrated": False,
        "metrics": {
            "residual_mosaic_fraction": {
                "status": "unavailable",
                "value": None,
                "threshold": 0.05,
                "reason": "no residual detector supplied",
            },
            "sharpness_gain": {"status": "pass", "value": 0.4, "threshold": 0.2, "reason": None},
            "temporal_excess": {"status": "pass", "value": 0.01, "threshold": 0.05, "reason": None},
            "seam_edge_excess": {"status": "pass", "value": 0.0, "threshold": 0.05, "reason": None},
        },
        "retry": {
            "recommended": False,
            "retries_used": 0,
            "max_retries": 2,
            "reason": "retry only follows a confirmed verification failure",
        },
        "settings": {"residual_block_threshold": 0.05},
    }


@pytest.fixture
def stage3_passing_payload(stage3_payload: dict) -> dict:
    payload = copy.deepcopy(stage3_payload)
    payload["status"] = "pass"
    payload["metrics"]["residual_mosaic_fraction"] = {
        "status": "pass",
        "value": 0.0,
        "threshold": 0.05,
        "reason": None,
    }
    return payload


@pytest.fixture
def stage4_payload() -> dict:
    return {
        "status": "completed",
        "total_video_frames": 10,
        "replaced_frame_count": 3,
        "passthrough_frame_count": 7,
        "video_reencoded": True,
        "clean_passthrough_packet_copied": False,
        "audio_streams_copied": 1,
        "subtitle_streams_copied": 0,
        "timeline_verified": True,
    }


@pytest.fixture
def upscale_payload() -> dict:
    return {
        "status": "completed",
        "engine": "realesrgan-x4plus",
        "scale_factor": 4.0,
        "source_frames": 2,
        "frames_upscaled": 1,
        "skipped_frames": 1,
        "skipped_breakdown": {"clean_passthrough": 1},
        "tile_count": 4,
    }


@pytest.fixture
def sample_hardware() -> dict:
    return {
        "platform": "Windows-11-test-platform",
        "os": "Windows 11",
        "cpu_model": "Test CPU",
        "cpu_count": 8,
        "ram_total": {"value": 17179869184, "method": "test RAM probe", "reason": None},
        "gpus": [
            {
                "index": 0,
                "name": "Test GPU",
                "driver_version": "1.0",
                "total_vram_bytes": 8589934592,
                "compute_capability": "8.9",
            }
        ],
        "gpu_probe": {"available": True, "method": "test GPU probe", "reason": None},
    }


@pytest.fixture
def sample_runtime() -> dict:
    return {
        "source": "stage_payload",
        "python": "3.12.10",
        "implementation": "CPython",
        "executable": None,
        "packages": {"torch": "2.14.0+cu130"},
        "tools": {"ffmpeg": "ffmpeg version test"},
    }


@pytest.fixture
def sample_artifacts() -> list[dict]:
    return [
        {"role": "input", "path": "C:/bench/input.mp4", "size_bytes": 100, "sha256": "a" * 64},
        {"role": "model", "path": "C:/bench/model.bin", "size_bytes": 200, "sha256": "b" * 64},
        {"role": "model_metadata", "path": "C:/bench/model.json", "size_bytes": 50, "sha256": "c" * 64},
        {"role": "output", "path": "C:/bench/output.mp4", "size_bytes": 300, "sha256": "d" * 64},
        {"role": "result", "path": "C:/bench/result.json", "size_bytes": 40, "sha256": "e" * 64},
    ]


@pytest.fixture
def sample_memory() -> dict:
    return {
        "peak_ram": {"value": 123456, "method": "test peak RSS sampler", "reason": None},
        "peak_vram": {
            "value": None,
            "method": "test nvidia-smi compute-apps probe",
            "reason": "per-process used_memory unavailable on test host",
        },
    }
