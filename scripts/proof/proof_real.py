"""Evaluate a restored video against its source for the un-cheatable proof gate (P2-6).

Checks (each one is recorded with its value, threshold and pass/fail):

Region coverage (per ROI, per sampled frame)
  * ``region.<name>.coverage``  - share of ROI frames actually processed
      - mosaic regions: block-lattice energy falls by >= ``LATTICE_REMOVAL_MIN``
      - blur regions: Laplacian sharpness rises by >= ``SHARPNESS_RECOVERY_MIN``
  * ``region.<name>.lattice_removal`` / ``region.<name>.sharpness_recovery`` -
    median ratio across frames
  * ``region.face_mosaic`` and ``region.torso_blur`` are REQUIRED. Each is judged
    separately, so a face-only pass fails on the torso check.

Seams and smear
  * ``region.<name>.seam``  - fraction of frames with a seam score >= 2.0 must stay
    within ``SEAM_FRAME_FRACTION_MAX`` on the restored ROI boundaries
  * ``region.face*.smear`` - 95th-percentile anisotropy on the face ROI

Fidelity
  * ``fidelity.outside_mask`` - PSNR, MAE and within-2 rate outside every ROI

Media contract
  * ``media.frame_count``, ``media.pts_strictly_increasing``,
    ``media.dimensions``, ``media.audio_pcm_sha256_bit_exact``,
    ``media.audio_duration``, ``media.color_preserved``, ``media.color_expected``,
    ``media.ffmpeg_xerror_decode``

Contact sheet
  * ``contact_sheet.rendered`` - the mandatory 8-keyframe PNG with its SHA-256 index

The thresholds are provisional and live in ``THRESHOLDS`` so they are visible
in every report. This module imports nothing from ``nirmal``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import av
import numpy as np

try:
    from . import FFMPEG, FFPROBE, run_command, sha256_bytes
    from . import contact_sheet as contact_sheet_mod
    from .detectors import (
        SEAM_THRESHOLD,
        SMEAR_THRESHOLD,
        check_non_roi_exact,
        clip_box,
        detect_boundary_seams,
        flicker_step,
        measure_block_lattice_energy,
        measure_blur_sharpness,
        measure_smear_anisotropy,
        normalize_regions,
        region_box,
    )
except ImportError:  # executed as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from proof import FFMPEG, FFPROBE, run_command, sha256_bytes  # type: ignore
    from proof import contact_sheet as contact_sheet_mod  # type: ignore
    from proof.detectors import (  # type: ignore
        SEAM_THRESHOLD,
        SMEAR_THRESHOLD,
        check_non_roi_exact,
        clip_box,
        detect_boundary_seams,
        flicker_step,
        measure_block_lattice_energy,
        measure_blur_sharpness,
        measure_smear_anisotropy,
        normalize_regions,
        region_box,
    )

SCHEMA = "nirmal-proof-report/1"
SIDECAR_SUFFIX = ".nirmal-proof.json"
REQUIRED_REGIONS = {"face_mosaic": "mosaic", "torso_blur": "blur"}

THRESHOLDS: dict[str, float] = {
    "lattice_removal_min": 2.0,
    "sharpness_recovery_min": 1.5,
    "coverage_min": 0.95,
    "seam_frame_fraction_max": 0.05,
    "smear_p95_max": SMEAR_THRESHOLD,
    "seam_score_min": SEAM_THRESHOLD,
    "fidelity_psnr_min_db": 36.0,
    "fidelity_within2_min_pct": 95.0,
    "fidelity_mae_max": 1.0,
    "audio_duration_tolerance_s": 0.05,
}

COLOR_FAMILIES = {
    "bt601": {"space": {"smpte170m", "bt470bg"}, "primaries": {"smpte170m", "bt470bg"}, "transfer": {"smpte170m", "bt470bg"}},
    "bt709": {"space": {"bt709"}, "primaries": {"bt709"}, "transfer": {"bt709"}},
}


def _check(passed: bool, value: Any, threshold: Any, detail: str = "") -> dict[str, Any]:
    return {"pass": bool(passed), "value": _jsonable(value), "threshold": _jsonable(threshold), "detail": detail}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# ---------------------------------------------------------------------------
# Media contract
# ---------------------------------------------------------------------------

def probe_streams(path: Path) -> dict[str, Any]:
    proc = run_command([FFPROBE, "-hide_banner", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)])
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _stream(probe: Mapping[str, Any], kind: str) -> dict[str, Any] | None:
    return next((s for s in probe.get("streams", []) if s.get("codec_type") == kind), None)


def decode_timeline(path: Path) -> dict[str, Any]:
    """Decode every video frame once and check the presentation timeline."""
    count = 0
    width = height = None
    prev_pts: int | None = None
    strictly_increasing = True
    first_violation: int | None = None
    missing_pts = 0
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            if width is None:
                width, height = frame.width, frame.height
            if frame.pts is None:
                missing_pts += 1
            else:
                if prev_pts is not None and frame.pts <= prev_pts and strictly_increasing:
                    strictly_increasing = False
                    first_violation = count
                prev_pts = frame.pts
            count += 1
    return {
        "frames": count,
        "width": width,
        "height": height,
        "pts_strictly_increasing": strictly_increasing and missing_pts == 0 and count > 0,
        "pts_first_violation_index": first_violation,
        "missing_pts": missing_pts,
    }


def audio_pcm_sha256(path: Path) -> dict[str, Any]:
    """SHA-256 of the decoded s16le PCM of the first audio stream (bit-exact comparison)."""
    proc = run_command(
        [
            FFMPEG, "-nostdin", "-hide_banner", "-v", "error", "-xerror",
            "-i", str(path), "-map", "0:a:0", "-vn",
            "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1",
        ],
        binary_stdout=True,
        timeout=900,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"audio decode failed on {path}: {proc.stderr.strip()}")
    data = proc.stdout
    return {"sha256": sha256_bytes(data), "bytes": len(data)}


def ffmpeg_xerror_decode(path: Path) -> dict[str, Any]:
    proc = run_command(
        [FFMPEG, "-nostdin", "-hide_banner", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
        timeout=900,
    )
    stderr = proc.stderr.strip()
    return {"returncode": proc.returncode, "stderr": stderr, "clean": proc.returncode == 0 and stderr == ""}


def media_contract(
    source: Path,
    restored: Path,
    *,
    expected_frames: int | None = None,
    expected_color: str | None = None,
) -> dict[str, dict[str, Any]]:
    src_tl = decode_timeline(source)
    out_tl = decode_timeline(restored)
    src_probe = probe_streams(source)
    out_probe = probe_streams(restored)
    src_v = _stream(src_probe, "video") or {}
    out_v = _stream(out_probe, "video") or {}
    src_a = _stream(src_probe, "audio")
    out_a = _stream(out_probe, "audio")
    checks: dict[str, dict[str, Any]] = {}

    frame_detail = f"source={src_tl['frames']} restored={out_tl['frames']}"
    frames_ok = src_tl["frames"] == out_tl["frames"] and src_tl["frames"] > 0
    if expected_frames is not None:
        frames_ok = frames_ok and out_tl["frames"] == int(expected_frames)
        frame_detail += f" expected={expected_frames}"
    checks["media.frame_count"] = _check(frames_ok, out_tl["frames"], src_tl["frames"], frame_detail)

    checks["media.pts_strictly_increasing"] = _check(
        out_tl["pts_strictly_increasing"], out_tl["pts_strictly_increasing"], True,
        f"first violation at index {out_tl['pts_first_violation_index']}, missing={out_tl['missing_pts']}",
    )

    dims_src = (src_tl["width"], src_tl["height"])
    dims_out = (out_tl["width"], out_tl["height"])
    checks["media.dimensions"] = _check(dims_src == dims_out and None not in dims_out, list(dims_out), list(dims_src))

    if src_a is None and out_a is None:
        checks["media.audio_pcm_sha256_bit_exact"] = _check(True, None, None, "no audio stream in either file")
        checks["media.audio_duration"] = _check(True, None, None, "no audio stream in either file")
    elif (src_a is None) != (out_a is None):
        checks["media.audio_pcm_sha256_bit_exact"] = _check(False, out_a is not None, src_a is not None, "audio stream present in only one file")
        checks["media.audio_duration"] = _check(False, None, None, "audio stream present in only one file")
    else:
        src_pcm = audio_pcm_sha256(source)
        out_pcm = audio_pcm_sha256(restored)
        checks["media.audio_pcm_sha256_bit_exact"] = _check(
            src_pcm["sha256"] == out_pcm["sha256"], out_pcm["sha256"], src_pcm["sha256"],
            f"source bytes={src_pcm['bytes']} restored bytes={out_pcm['bytes']}",
        )
        src_dur = _pcm_duration(src_pcm["bytes"], src_a)
        out_dur = _pcm_duration(out_pcm["bytes"], out_a)
        tol = THRESHOLDS["audio_duration_tolerance_s"]
        checks["media.audio_duration"] = _check(
            abs(src_dur - out_dur) <= tol, round(out_dur, 4), round(src_dur, 4), f"tolerance {tol}s",
        )

    src_color = (src_v.get("color_space"), src_v.get("color_primaries"), src_v.get("color_transfer"), src_v.get("color_range"))
    out_color = (out_v.get("color_space"), out_v.get("color_primaries"), out_v.get("color_transfer"), out_v.get("color_range"))
    checks["media.color_preserved"] = _check(src_color == out_color, list(out_color), list(src_color), "space/primaries/transfer/range")
    if expected_color is not None:
        family = COLOR_FAMILIES.get(expected_color)
        if family is None:
            checks["media.color_expected"] = _check(False, None, expected_color, f"unknown colour family {expected_color!r}")
        else:
            ok = (
                out_v.get("color_space") in family["space"]
                and out_v.get("color_primaries") in family["primaries"]
                and out_v.get("color_transfer") in family["transfer"]
            )
            checks["media.color_expected"] = _check(ok, list(out_color), expected_color, f"expected {expected_color}")

    xerr = ffmpeg_xerror_decode(restored)
    checks["media.ffmpeg_xerror_decode"] = _check(xerr["clean"], xerr["returncode"], 0, xerr["stderr"][:500] or "clean decode")

    timeline = {"source": src_tl, "restored": out_tl}
    return {"checks": checks, "timeline": timeline, "color": {"source": list(src_color), "restored": list(out_color)}}


def _pcm_duration(byte_count: int, audio_stream: Mapping[str, Any]) -> float:
    rate = int(audio_stream.get("sample_rate") or 0)
    channels = int(audio_stream.get("channels") or 0)
    if rate <= 0 or channels <= 0:
        return 0.0
    return byte_count / float(channels * 2 * rate)


# ---------------------------------------------------------------------------
# Pixel evaluation (streaming; no ffmpeg here, so it is unit-testable)
# ---------------------------------------------------------------------------

def _new_state(kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "roi_frames": 0,
        "processed": 0,
        "ratios": [],
        "src_metric": [],
        "out_metric": [],
        "seam": [],
        "smear": [],
        "out_flicker": [],
        "src_flicker": [],
        "prev_out": None,
        "prev_src": None,
    }


def evaluate_pixels(
    src_frames: Iterable[Any],
    out_frames: Iterable[Any],
    regions: Mapping[str, Mapping[str, Any]],
    *,
    sample_stride: int = 1,
) -> dict[str, Any]:
    """Run every pixel-level check over paired frame streams.

    ``regions`` must already be normalised (see ``detectors.normalize_regions``).
    Heavy metrics run on every ``sample_stride``-th frame; flicker runs on all frames.
    """
    if sample_stride < 1:
        raise ValueError("sample_stride must be >= 1")
    states = {name: _new_state(reg["kind"]) for name, reg in regions.items()}
    fid = {"n_values": 0, "sum_abs": 0.0, "sum_sq": 0.0, "within_2": 0, "max_abs": 0}
    frames_compared = 0
    shape_mismatch_at: int | None = None
    stopped_at: int | None = None

    for t, (src_raw, out_raw) in enumerate(itertools.zip_longest(src_frames, out_frames)):
        if src_raw is None or out_raw is None:
            stopped_at = t
            break
        src = np.asarray(src_raw)
        out = np.asarray(out_raw)
        if src.shape != out.shape:
            shape_mismatch_at = t
            break
        frames_compared += 1
        h, w = src.shape[:2]

        boxes: dict[str, tuple[int, int, int, int]] = {}
        mask = np.zeros((h, w), dtype=bool)
        for name, reg in regions.items():
            raw_box = region_box(reg, t)
            if raw_box is None:
                continue
            box = clip_box(raw_box, h, w)
            boxes[name] = box
            x0, y0, x1, y1 = box
            mask[y0:y1, x0:x1] = True

        for name, box in boxes.items():
            st = states[name]
            x0, y0, x1, y1 = box
            src_roi = src[y0:y1, x0:x1]
            out_roi = out[y0:y1, x0:x1]
            v_out = flicker_step(st["prev_out"], out_roi)
            v_src = flicker_step(st["prev_src"], src_roi)
            if v_out is not None:
                st["out_flicker"].append(v_out)
            if v_src is not None:
                st["src_flicker"].append(v_src)
            st["prev_out"] = out_roi
            st["prev_src"] = src_roi

        if t % sample_stride == 0:
            for name, box in boxes.items():
                st = states[name]
                st["roi_frames"] += 1
                x0, y0, x1, y1 = box
                src_roi = src[y0:y1, x0:x1]
                out_roi = out[y0:y1, x0:x1]
                if st["kind"] == "mosaic":
                    src_m = measure_block_lattice_energy(src_roi)
                    out_m = measure_block_lattice_energy(out_roi)
                    ratio = src_m / max(out_m, 1e-6)
                    processed = ratio >= THRESHOLDS["lattice_removal_min"]
                else:
                    src_m = measure_blur_sharpness(src_roi)
                    out_m = measure_blur_sharpness(out_roi)
                    ratio = out_m / max(src_m, 1e-9)
                    processed = ratio >= THRESHOLDS["sharpness_recovery_min"]
                st["processed"] += int(processed)
                st["ratios"].append(ratio)
                st["src_metric"].append(src_m)
                st["out_metric"].append(out_m)
                seam = detect_boundary_seams(out, box)
                st["seam"].append(seam["max_score"])
                if name.startswith("face"):
                    st["smear"].append(measure_smear_anisotropy(out_roi))

            fid_frame = check_non_roi_exact(src, out, mask)
            fid["n_values"] += fid_frame["n_values"]
            fid["sum_abs"] += fid_frame["sum_abs"]
            fid["sum_sq"] += fid_frame["sum_sq"]
            fid["within_2"] += fid_frame["within_2_count"]
            fid["max_abs"] = max(fid["max_abs"], fid_frame["max_abs_diff"])

    checks: dict[str, dict[str, Any]] = {}
    metrics: dict[str, Any] = {
        "frames_compared": frames_compared,
        "shape_mismatch_at": shape_mismatch_at,
        "stopped_at": stopped_at,
        "sample_stride": sample_stride,
        "regions": {},
    }

    for name, st in states.items():
        region_checks, region_metrics = _region_checks(name, st)
        checks.update(region_checks)
        metrics["regions"][name] = region_metrics

    for name, kind in REQUIRED_REGIONS.items():
        if name not in regions:
            checks[f"region.{name}.coverage"] = _check(False, 0.0, THRESHOLDS["coverage_min"], f"required region {name!r} missing from sidecar")
        elif regions[name]["kind"] != kind:
            checks[f"region.{name}.coverage"] = _check(
                False, regions[name]["kind"], kind, f"required region {name!r} must be kind {kind!r}"
            )
    checks["regions.required_present"] = _check(
        all(name in regions and regions[name]["kind"] == kind for name, kind in REQUIRED_REGIONS.items()),
        sorted(regions), sorted(REQUIRED_REGIONS),
        "face_mosaic (mosaic) and torso_blur (blur) are both required",
    )

    checks["fidelity.outside_mask"], metrics["fidelity"] = _fidelity_check(fid)
    if shape_mismatch_at is not None:
        checks["pixels.shape_match"] = _check(False, shape_mismatch_at, None, "frame shapes differ")
    return {"checks": checks, "metrics": metrics}


def _region_checks(name: str, st: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    roi = st["roi_frames"]
    coverage = st["processed"] / roi if roi else 0.0
    checks[f"region.{name}.coverage"] = _check(
        roi > 0 and coverage >= THRESHOLDS["coverage_min"], round(coverage, 4), THRESHOLDS["coverage_min"],
        f"{st['processed']}/{roi} sampled ROI frames processed",
    )
    median_ratio = float(np.median(st["ratios"])) if st["ratios"] else 0.0
    if st["kind"] == "mosaic":
        checks[f"region.{name}.lattice_removal"] = _check(
            roi > 0 and median_ratio >= THRESHOLDS["lattice_removal_min"], round(median_ratio, 4),
            THRESHOLDS["lattice_removal_min"], "median source/restored block-lattice energy ratio",
        )
    else:
        checks[f"region.{name}.sharpness_recovery"] = _check(
            roi > 0 and median_ratio >= THRESHOLDS["sharpness_recovery_min"], round(median_ratio, 4),
            THRESHOLDS["sharpness_recovery_min"], "median restored/source Laplacian sharpness ratio",
        )

    seam_frac = float(np.mean([s >= THRESHOLDS["seam_score_min"] for s in st["seam"]])) if st["seam"] else 1.0
    checks[f"region.{name}.seam"] = _check(
        roi > 0 and seam_frac <= THRESHOLDS["seam_frame_fraction_max"], round(seam_frac, 4),
        THRESHOLDS["seam_frame_fraction_max"],
        f"fraction of frames with boundary seam score >= {THRESHOLDS['seam_score_min']}; max={max(st['seam'], default=0.0):.3f}",
    )

    smear_p95 = float(np.percentile(st["smear"], 95)) if st["smear"] else None
    if name.startswith("face"):
        checks[f"region.{name}.smear"] = _check(
            smear_p95 is not None and smear_p95 <= THRESHOLDS["smear_p95_max"], smear_p95,
            THRESHOLDS["smear_p95_max"], "95th percentile of restored face anisotropy",
        )

    metrics = {
        "kind": st["kind"],
        "roi_frames_sampled": roi,
        "processed_frames": st["processed"],
        "coverage": round(coverage, 4),
        "median_ratio": round(median_ratio, 4),
        "source_metric_median": float(np.median(st["src_metric"])) if st["src_metric"] else None,
        "restored_metric_median": float(np.median(st["out_metric"])) if st["out_metric"] else None,
        "seam_max": max(st["seam"], default=None),
        "smear_p95": smear_p95,
        "flicker_restored_mean": float(np.mean(st["out_flicker"])) if st["out_flicker"] else None,
        "flicker_source_mean": float(np.mean(st["src_flicker"])) if st["src_flicker"] else None,
    }
    return checks, metrics


def _fidelity_check(fid: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    n = int(fid["n_values"])
    if n == 0:
        return _check(False, None, None, "no pixels outside the ROI mask"), {"n_values": 0}
    mse = float(fid["sum_sq"]) / n
    psnr = 100.0 if mse == 0 else min(100.0, 10.0 * math.log10(255.0**2 / mse))
    mae = float(fid["sum_abs"]) / n
    within2 = 100.0 * int(fid["within_2"]) / n
    passed = (
        psnr >= THRESHOLDS["fidelity_psnr_min_db"]
        and within2 >= THRESHOLDS["fidelity_within2_min_pct"]
        and mae <= THRESHOLDS["fidelity_mae_max"]
    )
    metrics = {
        "n_values": n,
        "psnr_db": round(psnr, 4),
        "mae": round(mae, 6),
        "pct_within_2": round(within2, 4),
        "max_abs_diff": int(fid["max_abs"]),
    }
    check = _check(
        passed, {"psnr_db": round(psnr, 3), "mae": round(mae, 4), "pct_within_2": round(within2, 3)},
        {
            "psnr_db_min": THRESHOLDS["fidelity_psnr_min_db"],
            "mae_max": THRESHOLDS["fidelity_mae_max"],
            "pct_within_2_min": THRESHOLDS["fidelity_within2_min_pct"],
        },
        "outside-mask fidelity",
    )
    return check, metrics


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

def resolve_sidecar(restored: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    for candidate in (
        restored.with_name(restored.stem + SIDECAR_SUFFIX),
        restored.with_name(restored.name + SIDECAR_SUFFIX),
    ):
        if candidate.exists():
            return candidate
    return None


def _frame_stream(path: Path) -> Iterator[np.ndarray]:
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def evaluate(
    source: Path,
    restored: Path,
    *,
    sidecar: Path | None = None,
    out_dir: Path | None = None,
    sample_stride: int = 1,
) -> dict[str, Any]:
    """Run every check and render the mandatory 8-keyframe contact sheet."""
    source = Path(source)
    restored = Path(restored)
    sidecar_path = resolve_sidecar(restored, sidecar)
    data: dict[str, Any] = {}
    if sidecar_path is not None:
        data = json.loads(Path(sidecar_path).read_text(encoding="utf-8"))
    raw_regions: dict[str, Any] = data.get("regions", {}) or {}
    regions = normalize_regions(raw_regions)
    expected_color = data.get("expected_color")
    raw_frames = data.get("frames")
    if isinstance(raw_frames, int) and not isinstance(raw_frames, bool):
        expected_frames = raw_frames
    elif isinstance(data.get("frame_count"), int) and not isinstance(data.get("frame_count"), bool):
        expected_frames = data["frame_count"]
    else:
        expected_frames = None

    media = media_contract(source, restored, expected_frames=expected_frames, expected_color=expected_color)
    pixels = evaluate_pixels(_frame_stream(source), _frame_stream(restored), regions, sample_stride=sample_stride)

    checks: dict[str, dict[str, Any]] = {}
    checks.update(media["checks"])
    checks.update(pixels["checks"])

    out_root = Path(out_dir) if out_dir is not None else restored.parent / "proof"
    out_root.mkdir(parents=True, exist_ok=True)
    png_path = out_root / "contact_sheet.png"
    try:
        index = contact_sheet_mod.render_contact_sheet(source, restored, png_path, regions=raw_regions)
        checks["contact_sheet.rendered"] = _check(True, index["sha256"], None, f"{index['keyframe_count']} keyframes")
        sheet_info: dict[str, Any] | None = {"png": str(png_path), "sha256": index["sha256"], "index": index["index_path"]}
    except Exception as exc:  # the sheet is mandatory: a render failure fails the proof
        checks["contact_sheet.rendered"] = _check(False, None, None, f"{type(exc).__name__}: {exc}")
        sheet_info = None

    failed = sorted(k for k, v in checks.items() if not v["pass"])
    report = {
        "schema": SCHEMA,
        "source": str(source),
        "restored": str(restored),
        "sidecar": str(sidecar_path) if sidecar_path else None,
        "pass": not failed,
        "failed_checks": failed,
        "checks": checks,
        "metrics": {"pixels": pixels["metrics"], "timeline": media["timeline"], "color": media["color"]},
        "thresholds": THRESHOLDS,
        "contact_sheet": sheet_info,
    }
    report = _jsonable(report)
    (out_root / "proof_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a restored video against its source (proof gate).")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--restored", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, default=None, help=f"defaults to <restored>{SIDECAR_SUFFIX} when present")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--sample-stride", type=int, default=1)
    args = parser.parse_args(argv)
    report = evaluate(args.source, args.restored, sidecar=args.sidecar, out_dir=args.out_dir, sample_stride=args.sample_stride)
    summary = {
        "pass": report["pass"],
        "failed_checks": report["failed_checks"],
        "contact_sheet": report["contact_sheet"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
