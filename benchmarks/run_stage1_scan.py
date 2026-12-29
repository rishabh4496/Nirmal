#!/usr/bin/env python3
"""Run a real, reproducible Stage 1 scanner benchmark against local media."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import uuid


def _fraction(value: object) -> dict[str, int] | None:
    if value is None:
        return None
    return {"numerator": int(value.numerator), "denominator": int(value.denominator)}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Nirmal's real Stage 1 RF-DETR continuous scanner on one local video "
            "and write a machine-readable benchmark result."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=Path, help="source video file (read-only)")
    parser.add_argument("--weights-root", required=True, type=Path, help="local verified RF-DETR artifact directory or detector.safetensors")
    parser.add_argument("--output-json", required=True, type=Path, help="new JSON result path; existing files require --force")
    parser.add_argument("--device", default="cuda", help="PyTorch inference device, such as cuda, cuda:1, or cpu")
    parser.add_argument("--coarse-stride", type=int, default=6, help="coarse scout frame stride")
    parser.add_argument("--threshold", type=float, default=0.35, help="RF-DETR confidence threshold in [0, 1]")
    parser.add_argument(
        "--prior-demosaic-sensitivity", choices=("normal", "high"), default="normal",
        help="scene-relative prior-demosaic detector sensitivity",
    )
    parser.add_argument("--gap-bridge-frames", type=int, default=18, help="maximum positive-hit gap merged within a shot")
    parser.add_argument("--context-padding-frames", type=int, default=12, help="context frames added around positive spans")
    parser.add_argument("--minimum-area-percent", type=float, default=2.0, help="minimum ROI area as a percentage of frame area")
    parser.add_argument("--force", action="store_true", help="replace an existing output JSON file")
    args = parser.parse_args(argv)

    if args.coarse_stride < 1:
        parser.error("--coarse-stride must be at least 1")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be in [0, 1]")
    if args.gap_bridge_frames < 0:
        parser.error("--gap-bridge-frames must be non-negative")
    if args.context_padding_frames < 0:
        parser.error("--context-padding-frames must be non-negative")
    if not 0.0 <= args.minimum_area_percent <= 100.0:
        parser.error("--minimum-area-percent must be in [0, 100]")
    if args.device != "cpu" and args.device != "cuda" and not (
        args.device.startswith("cuda:") and args.device[5:].isdigit()
    ):
        parser.error("--device must be cpu, cuda, or cuda:<index>")
    return args


def _validated_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    source = args.input.expanduser().resolve(strict=True)
    weights = args.weights_root.expanduser().resolve(strict=True)
    output = args.output_json.expanduser().resolve(strict=False)
    if not source.is_file():
        raise ValueError(f"input is not a file: {source}")
    if not (weights.is_file() or weights.is_dir()):
        raise ValueError(f"weights root is not a file or directory: {weights}")
    if output.exists() and not args.force:
        raise FileExistsError(f"output already exists (pass --force to replace it): {output}")
    if output == source:
        raise ValueError("output JSON must not replace the source video")
    model_root = weights.parent if weights.is_file() else weights
    try:
        output.relative_to(model_root)
    except ValueError:
        pass
    else:
        raise ValueError("output JSON must be outside the read-only model weights tree")
    if output.exists() and not output.is_file():
        raise ValueError(f"output path exists but is not a regular file: {output}")
    return source, weights, output


class _MeasuredDetector:
    """Count actual RF-DETR calls while preserving the verified artifact identity."""

    def __init__(self, detector: object) -> None:
        self._detector = detector
        self.artifact = detector.artifact
        self.calls = 0
        self.inference_seconds = 0.0

    def detect(self, *args: object, **kwargs: object):
        started = time.perf_counter()
        try:
            return self._detector.detect(*args, **kwargs)
        finally:
            self.inference_seconds += max(0.0, time.perf_counter() - started)
            self.calls += 1


def _gpu_report(device: str, torch_module: object) -> dict[str, object]:
    torch = torch_module
    report: dict[str, object] = {
        "requested_device": device,
        "inference_device": device,
        "inference_uses_gpu": device.startswith("cuda"),
        "reported_gpu_index": None,
        "name": None,
        "total_vram_bytes": None,
        "compute_capability": None,
        "driver_version": None,
        "torch_cuda_runtime": getattr(getattr(torch, "version", None), "cuda", None),
        "cuda_available": False,
    }
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False
    report["cuda_available"] = cuda_available
    if not cuda_available:
        if device.startswith("cuda"):
            raise RuntimeError("CUDA was requested, but PyTorch reports CUDA unavailable")
        return report

    count = int(torch.cuda.device_count())
    index = int(device.split(":", 1)[1]) if device.startswith("cuda:") else 0
    if device.startswith("cuda") and index >= count:
        raise RuntimeError(f"requested CUDA device {index} is unavailable; PyTorch sees {count} device(s)")
    report["inference_device"] = f"cuda:{index}" if device.startswith("cuda") else device
    report["reported_gpu_index"] = index
    properties = torch.cuda.get_device_properties(index)
    report["name"] = str(properties.name)
    report["total_vram_bytes"] = int(properties.total_memory)
    report["compute_capability"] = f"{properties.major}.{properties.minor}"

    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return report
    driver_versions = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if driver_versions:
        report["driver_version"] = driver_versions[0]
    return report


def _media_report(probe: object) -> dict[str, object]:
    streams = []
    for stream in probe.streams:
        streams.append({
            "index": stream.index,
            "type": stream.codec_type,
            "codec": stream.codec_name,
            "codec_tag": stream.codec_tag,
            "profile": stream.profile,
            "level": stream.level,
            "width": stream.width,
            "height": stream.height,
            "pixel_format": stream.pixel_format,
            "time_base": _fraction(stream.time_base),
            "average_frame_rate": _fraction(stream.average_frame_rate),
            "nominal_frame_rate": _fraction(stream.nominal_frame_rate),
            "sample_rate": stream.sample_rate,
            "channels": stream.channels,
            "frame_count": stream.frame_count,
            "codec_signature_sha256": stream.codec_signature_sha256,
        })
    video = probe.video_stream
    return {
        "path": probe.path,
        "format": probe.format_name,
        "duration_seconds": float(probe.duration) if probe.duration is not None else None,
        "duration_rational": _fraction(probe.duration),
        "frame_count": probe.frame_count,
        "frame_rate": _fraction(probe.frame_rate),
        "video_stream_index": probe.video_stream_index,
        "width": video.width,
        "height": video.height,
        "pixel_format": video.pixel_format,
        "variable_frame_rate": probe.variable_frame_rate,
        "timestamp_discontinuity": probe.timestamp_discontinuity,
        "timeline_source": probe.timeline_source,
        "fallback_reasons": list(probe.fallback_reasons),
        "streams": streams,
    }


def _publish_json(output: Path, result: dict[str, object], *, force: bool) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent,
            prefix=f".{output.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if force:
            os.replace(temporary_path, output)
        else:
            # On Windows, rename fails if a concurrent invocation created output.
            # The preflight above also gives the user a clear --force explanation.
            os.rename(temporary_path, output)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    source, weights_root, output = _validated_paths(args)

    from nirmal.scanner.detector import RfdetrDetector
    from nirmal.scanner.manifest import sha256_file
    from nirmal.scanner.scan import scan_video
    import torch

    gpu = _gpu_report(args.device, torch)
    started_at = _utc_now()
    total_started = time.perf_counter()
    input_hash_started = time.perf_counter()
    input_sha256 = sha256_file(source)
    input_hash_seconds = time.perf_counter() - input_hash_started

    model_load_started = time.perf_counter()
    detector = RfdetrDetector.load_verified(weights_root, device=args.device)
    model_load_seconds = time.perf_counter() - model_load_started
    measured_detector = _MeasuredDetector(detector)

    progress_by_phase: dict[str, dict[str, object]] = {}

    def on_progress(event: dict[str, object]) -> None:
        phase = event.get("phase")
        if isinstance(phase, str):
            progress_by_phase[phase] = {
                key: event.get(key)
                for key in (
                    "processed_samples", "total_samples", "progress_percent",
                    "elapsed_seconds", "samples_per_second", "phase_eta_seconds",
                    "last_processed_frame", "detector_fps",
                )
            }
        percent = event.get("progress_percent")
        if isinstance(phase, str) and isinstance(percent, (int, float)):
            print(f"[{phase}] {percent:.1f}%", file=sys.stderr)

    scan_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="nirmal-stage1-benchmark-") as scratch:
        scan_result = scan_video(
            source,
            job_id=str(uuid.uuid4()),
            detector=measured_detector,
            coarse_stride=args.coarse_stride,
            threshold=args.threshold,
            prior_demosaic_sensitivity=args.prior_demosaic_sensitivity,
            gap_bridge_frames=args.gap_bridge_frames,
            context_padding_frames=args.context_padding_frames,
            minimum_area_percent=args.minimum_area_percent,
            respect_hard_cuts=True,
            journal_path=Path(scratch) / "scan.sqlite3",
            progress_callback=on_progress,
        )
    scan_elapsed = time.perf_counter() - scan_started

    if sha256_file(source) != input_sha256:
        raise RuntimeError("input video changed during the scan; refusing to publish a benchmark result")
    if sha256_file(detector.artifact.weights_path) != detector.artifact.weights_sha256:
        raise RuntimeError("verified detector weights changed during the scan; refusing to publish a benchmark result")
    if sha256_file(detector.artifact.metadata_path) != detector.artifact.metadata_sha256:
        raise RuntimeError("verified detector metadata changed during the scan; refusing to publish a benchmark result")

    spans = scan_result.manifest.spans
    span_counts = Counter(span.kind for span in spans)
    duration_seconds = scan_elapsed
    frames_per_second = scan_result.probe.frame_count / duration_seconds if duration_seconds > 0 else None
    detector_fps = (
        measured_detector.calls / measured_detector.inference_seconds
        if measured_detector.inference_seconds > 0 else None
    )
    completed_at = _utc_now()
    result: dict[str, object] = {
        "schema_version": 1,
        "benchmark": "nirmal-stage1-scan",
        "run_id": f"stage1-benchmark-{uuid.uuid4()}",
        "started_at": started_at,
        "completed_at": completed_at,
        "command": [sys.executable, *sys.argv],
        "input": {
            "path": str(source),
            "size_bytes": source.stat().st_size,
            "sha256": input_sha256,
            "hash_elapsed_seconds": round(input_hash_seconds, 6),
        },
        "detector": {
            "id": "rfdetr-seg-medium",
            "weights_path": detector.artifact.weights_path,
            "weights_sha256": detector.artifact.weights_sha256,
            "metadata_path": detector.artifact.metadata_path,
            "metadata_sha256": detector.artifact.metadata_sha256,
            "license_id": detector.artifact.license_id,
            "class_names": list(detector.artifact.class_names),
            "trained_resolution": detector.artifact.resolution,
        },
        "settings": {
            "device": args.device,
            "coarse_stride": args.coarse_stride,
            "threshold": args.threshold,
            "prior_demosaic_sensitivity": args.prior_demosaic_sensitivity,
            "gap_bridge_frames": args.gap_bridge_frames,
            "context_padding_frames": args.context_padding_frames,
            "minimum_area_percent": args.minimum_area_percent,
            "respect_hard_cuts": True,
        },
        "media": _media_report(scan_result.probe),
        "timing": {
            "input_hash_seconds": round(input_hash_seconds, 6),
            "model_load_seconds": round(model_load_seconds, 6),
            "scan_elapsed_seconds": round(scan_elapsed, 6),
            "total_elapsed_seconds": round(time.perf_counter() - total_started, 6),
            "detector_inference_seconds": round(measured_detector.inference_seconds, 6),
        },
        "throughput": {
            "frames_per_second_including_probe_decode_and_scan": round(frames_per_second, 6) if frames_per_second is not None else None,
            "detector_calls": measured_detector.calls,
            "detector_calls_per_second_excluding_decode": round(detector_fps, 6) if detector_fps is not None else None,
            "unit_note": "Scanner throughput is source frames divided by scan wall time; detector throughput is measured RF-DETR detect calls divided by their wall time.",
        },
        "spans": {
            "total": len(spans),
            "counts_by_kind": {kind: int(span_counts.get(kind, 0)) for kind in (
                "clean_passthrough", "mosaic_ltx", "prior_demosaic_rescue"
            )},
            "items": [
                {
                    "span_id": span.span_id,
                    "start_frame": span.start_frame,
                    "end_frame": span.end_frame,
                    "kind": span.kind,
                    "state": span.state,
                    "shot_id": span.shot_id,
                    "confidence": span.confidence,
                    "roi_count": len(span.rois),
                    "context_start_frame": span.context_start_frame,
                    "context_end_frame": span.context_end_frame,
                }
                for span in spans
            ],
        },
        "progress_observations_by_phase": progress_by_phase,
        "hardware": {"gpu": gpu, "os": platform.platform()},
        "software": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "nirmal_core": _version("nirmal-core"),
            "torch": _version("torch"),
            "torchvision": _version("torchvision"),
            "rfdetr": _version("rfdetr"),
            "safetensors": _version("safetensors"),
            "av": _version("av"),
            "numpy": _version("numpy"),
        },
        "result_path": str(output),
    }
    _publish_json(output, result, force=args.force)
    return result


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = run_benchmark(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"benchmark failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "result_path": result["result_path"],
        "scan_elapsed_seconds": result["timing"]["scan_elapsed_seconds"],
        "frames_per_second": result["throughput"]["frames_per_second_including_probe_decode_and_scan"],
        "detector_calls": result["throughput"]["detector_calls"],
        "spans": result["spans"]["total"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
