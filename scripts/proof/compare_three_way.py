"""Independent 3-way ground-truth quality validator: Original vs Mosaic vs Restored.

Compares an unblurred/unmosaicked ground-truth Original video, its degraded
Mosaic/Blur input video, and Nirmal's Restored output video across:
  * Full-frame PSNR, SSIM, MAE, and FFmpeg libvmaf (when available)
  * Ground-truth degraded-region PSNR, SSIM, block-lattice removal, and sharpness recovery
  * Outside-mask background fidelity (Restored vs Mosaic Input)
  * Deterministic 8-keyframe 4-column visual contact sheet:
        Original (GT) | Mosaic/Blur Input | Nirmal Restored | 4x |Restored - Original|

Never imports ``nirmal`` and never modifies any input or output video.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import re
import sys
from itertools import zip_longest
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

try:
    from . import FFMPEG, run_command
    from .detectors import (
        clip_box,
        detect_boundary_seams,
        luma,
        measure_block_lattice_energy,
        measure_blur_sharpness,
        measure_smear_anisotropy,
        normalize_regions,
        region_box,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from proof import FFMPEG, run_command  # type: ignore
    from proof.detectors import (  # type: ignore
        clip_box,
        detect_boundary_seams,
        luma,
        measure_block_lattice_energy,
        measure_blur_sharpness,
        measure_smear_anisotropy,
        normalize_regions,
        region_box,
    )

SCHEMA = "nirmal-three-way-validation/1"
CELL_SIZE = (480, 270)
LABEL_WIDTH = 280
HEADER_HEIGHT = 44
MARGIN = 8
DIFF_GAIN = 4


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _ssim_2d(a: np.ndarray, b: np.ndarray) -> float:
    """Windowed SSIM on 2D float64 luma arrays (0..255)."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = ndimage.gaussian_filter(a, sigma=1.5)
    mu2 = ndimage.gaussian_filter(b, sigma=1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2
    sigma1_sq = np.maximum(0.0, ndimage.gaussian_filter(a * a, sigma=1.5) - mu1_sq)
    sigma2_sq = np.maximum(0.0, ndimage.gaussian_filter(b * b, sigma=1.5) - mu2_sq)
    sigma12 = ndimage.gaussian_filter(a * b, sigma=1.5) - mu12
    num = (2.0 * mu12 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return min(100.0, 10.0 * math.log10((255.0 ** 2) / mse))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def _ffmpeg_vmaf(distorted: Path, reference: Path, frames: int) -> float | None:
    """Measure FFmpeg libvmaf score on the first ``frames`` aligned frames."""
    flt = (
        f"[0:v]trim=end_frame={frames},setpts=PTS-STARTPTS[dist];"
        f"[1:v]trim=end_frame={frames},setpts=PTS-STARTPTS[ref];"
        "[dist][ref]libvmaf=n_threads=4"
    )
    proc = run_command(
        [
            FFMPEG, "-nostdin", "-hide_banner", "-v", "info",
            "-i", str(distorted), "-i", str(reference),
            "-filter_complex", flt, "-f", "null", "-",
        ],
        timeout=600,
    )
    if proc.returncode != 0:
        return None
    match = re.search(r"VMAF score:\s*([0-9]+(?:\.[0-9]+)?)", proc.stderr)
    return float(match.group(1)) if match else None


def _probe_fps(path: Path) -> float:
    with av.open(str(path), mode="r") as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        if rate is not None and float(rate) > 0:
            return float(rate)
    return 24.0


def _iter_video_frames(path: Path) -> Iterator[np.ndarray]:
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def evaluate_three_way(
    original_path: Path,
    mosaic_path: Path,
    restored_path: Path,
    *,
    sidecar_path: Path | None = None,
    out_dir: Path,
    sample_stride: int = 4,
    compute_vmaf: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = _probe_fps(original_path)
    stride = max(1, sample_stride)

    regions: dict[str, Any] = {}
    if sidecar_path is not None and sidecar_path.is_file():
        raw_sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        regions = normalize_regions(raw_sidecar.get("regions", {}) or {})

    # Aggregate full-frame & ground-truth-degraded-mask metrics while streaming
    full_mos_psnr, full_res_psnr = [], []
    full_mos_ssim, full_res_ssim = [], []
    full_mos_mae, full_res_mae = [], []
    deg_mos_psnr, deg_res_psnr = [], []
    deg_mos_mae, deg_res_mae = [], []
    outside_res_vs_mos_psnr, outside_res_vs_mos_mae = [], []
    per_region_stats: dict[str, dict[str, list[float]]] = {
        name: {
            "mos_psnr_gt": [], "res_psnr_gt": [],
            "mos_ssim_gt": [], "res_ssim_gt": [],
            "mos_lattice": [], "res_lattice": [], "orig_lattice": [],
            "mos_sharp": [], "res_sharp": [], "orig_sharp": [],
            "res_seam": [], "res_smear": [],
        }
        for name in regions
    }

    n_orig = 0
    n_mos = 0
    n_res = 0
    n_common = 0
    for orig, mos, res in zip_longest(
        _iter_video_frames(original_path),
        _iter_video_frames(mosaic_path),
        _iter_video_frames(restored_path),
        fillvalue=None,
    ):
        if orig is not None:
            n_orig += 1
        if mos is not None:
            n_mos += 1
        if res is not None:
            n_res += 1
        if orig is None or mos is None or res is None:
            continue
        t = n_common
        n_common += 1
        if t % stride != 0:
            continue

        h, w = orig.shape[:2]
        full_mos_psnr.append(_psnr(mos, orig))
        full_res_psnr.append(_psnr(res, orig))
        full_mos_mae.append(_mae(mos, orig))
        full_res_mae.append(_mae(res, orig))
        o_y, m_y, r_y = luma(orig), luma(mos), luma(res)
        full_mos_ssim.append(_ssim_2d(m_y, o_y))
        full_res_ssim.append(_ssim_2d(r_y, o_y))

        # True degraded mask derived independently from |orig - mos| > 12 (morphologically smoothed)
        raw_diff = np.abs(orig.astype(np.float32) - mos.astype(np.float32)).mean(axis=2)
        gt_deg_mask = ndimage.binary_closing(raw_diff > 12.0, structure=np.ones((9, 9), dtype=bool))
        if int(gt_deg_mask.sum()) >= 64:
            deg_mos_psnr.append(_psnr(mos[gt_deg_mask], orig[gt_deg_mask]))
            deg_res_psnr.append(_psnr(res[gt_deg_mask], orig[gt_deg_mask]))
            deg_mos_mae.append(_mae(mos[gt_deg_mask], orig[gt_deg_mask]))
            deg_res_mae.append(_mae(res[gt_deg_mask], orig[gt_deg_mask]))

        roi_union = np.zeros((h, w), dtype=bool)
        for name, reg in regions.items():
            box = region_box(reg, t)
            if box is None:
                continue
            x0, y0, x1, y1 = clip_box(box, h, w)
            roi_union[y0:y1, x0:x1] = True
            o_crop, m_crop, r_crop = orig[y0:y1, x0:x1], mos[y0:y1, x0:x1], res[y0:y1, x0:x1]
            st = per_region_stats[name]
            st["mos_psnr_gt"].append(_psnr(m_crop, o_crop))
            st["res_psnr_gt"].append(_psnr(r_crop, o_crop))
            st["mos_ssim_gt"].append(_ssim_2d(luma(m_crop), luma(o_crop)))
            st["res_ssim_gt"].append(_ssim_2d(luma(r_crop), luma(o_crop)))
            st["orig_lattice"].append(measure_block_lattice_energy(o_crop))
            st["mos_lattice"].append(measure_block_lattice_energy(m_crop))
            st["res_lattice"].append(measure_block_lattice_energy(r_crop))
            st["orig_sharp"].append(measure_blur_sharpness(o_crop))
            st["mos_sharp"].append(measure_blur_sharpness(m_crop))
            st["res_sharp"].append(measure_blur_sharpness(r_crop))
            st["res_seam"].append(float(detect_boundary_seams(res, (x0, y0, x1, y1))["max_score"]))
            if name.startswith("face"):
                st["res_smear"].append(float(measure_smear_anisotropy(r_crop)))

        # Evaluate outside-mask background preservation (excluding dilated ROI + feather margin)
        outside = ~ndimage.binary_dilation(roi_union, iterations=28) if roi_union.any() else ~gt_deg_mask
        if int(outside.sum()) >= 64:
            outside_res_vs_mos_psnr.append(_psnr(res[outside], mos[outside]))
            outside_res_vs_mos_mae.append(_mae(res[outside], mos[outside]))

    if n_common < 8:
        raise ValueError(f"Need at least 8 overlapping frames, got {n_common}")

    vmaf_mos = _ffmpeg_vmaf(mosaic_path, original_path, n_common) if compute_vmaf else None
    vmaf_res = _ffmpeg_vmaf(restored_path, original_path, n_common) if compute_vmaf else None

    # Second streaming pass captures only the deterministic <=8 keyframes for the contact sheet
    key_indices = sorted({int(round(p)) for p in np.linspace(0, n_common - 1, 8)})
    key_set = set(key_indices)
    max_key = key_indices[-1]
    key_orig: dict[int, np.ndarray] = {}
    key_mos: dict[int, np.ndarray] = {}
    key_res: dict[int, np.ndarray] = {}
    for t, (orig, mos, res) in enumerate(
        zip(
            _iter_video_frames(original_path),
            _iter_video_frames(mosaic_path),
            _iter_video_frames(restored_path),
        )
    ):
        if t in key_set:
            key_orig[t] = orig
            key_mos[t] = mos
            key_res[t] = res
        if t >= max_key:
            break

    sheet_path = out_dir / "three_way_sheet.png"
    sheet_sha = _render_three_way_sheet(
        key_orig, key_mos, key_res, key_indices, sheet_path, fps=fps
    )

    def _mean(values: Sequence[float]) -> float | None:
        return round(float(np.mean(values)), 4) if values else None

    region_summary: dict[str, Any] = {}
    for name, st in per_region_stats.items():
        if not st["mos_psnr_gt"]:
            continue
        mos_lat = float(np.median(st["mos_lattice"]))
        res_lat = float(np.median(st["res_lattice"]))
        mos_sh = float(np.median(st["mos_sharp"]))
        res_sh = float(np.median(st["res_sharp"]))
        region_summary[name] = {
            "samples": len(st["mos_psnr_gt"]),
            "mosaic_vs_orig_psnr_db": _mean(st["mos_psnr_gt"]),
            "restored_vs_orig_psnr_db": _mean(st["res_psnr_gt"]),
            "psnr_gain_db": round(float(np.mean(st["res_psnr_gt"]) - np.mean(st["mos_psnr_gt"])), 4),
            "mosaic_vs_orig_ssim": _mean(st["mos_ssim_gt"]),
            "restored_vs_orig_ssim": _mean(st["res_ssim_gt"]),
            "ssim_gain": round(float(np.mean(st["res_ssim_gt"]) - np.mean(st["mos_ssim_gt"])), 4),
            "lattice_orig_med": round(float(np.median(st["orig_lattice"])), 3),
            "lattice_mosaic_med": round(mos_lat, 3),
            "lattice_restored_med": round(res_lat, 3),
            "lattice_removal_ratio": round(mos_lat / max(res_lat, 1e-6), 3),
            "sharpness_orig_med": round(float(np.median(st["orig_sharp"])), 3),
            "sharpness_mosaic_med": round(mos_sh, 3),
            "sharpness_restored_med": round(res_sh, 3),
            "sharpness_recovery_ratio": round(res_sh / max(mos_sh, 1e-6), 3),
            "seam_max": round(max(st["res_seam"]), 3),
            "seam_median": round(float(np.median(st["res_seam"])), 3),
            "smear_p95": round(float(np.percentile(st["res_smear"], 95)), 3) if st["res_smear"] else None,
        }

    report = {
        "schema": SCHEMA,
        "original": str(original_path),
        "mosaic": str(mosaic_path),
        "restored": str(restored_path),
        "frames_original": n_orig,
        "frames_mosaic": n_mos,
        "frames_restored": n_res,
        "frames_aligned_compared": n_common,
        "fps": round(fps, 4),
        "full_frame": {
            "mosaic_vs_orig_psnr_db": _mean(full_mos_psnr),
            "restored_vs_orig_psnr_db": _mean(full_res_psnr),
            "psnr_gain_db": round(float(np.mean(full_res_psnr) - np.mean(full_mos_psnr)), 4),
            "mosaic_vs_orig_ssim": _mean(full_mos_ssim),
            "restored_vs_orig_ssim": _mean(full_res_ssim),
            "ssim_gain": round(float(np.mean(full_res_ssim) - np.mean(full_mos_ssim)), 4),
            "mosaic_vs_orig_mae": _mean(full_mos_mae),
            "restored_vs_orig_mae": _mean(full_res_mae),
            "mosaic_vs_orig_vmaf": round(vmaf_mos, 3) if vmaf_mos is not None else None,
            "restored_vs_orig_vmaf": round(vmaf_res, 3) if vmaf_res is not None else None,
            "vmaf_gain": round(vmaf_res - vmaf_mos, 3) if (vmaf_mos is not None and vmaf_res is not None) else None,
        },
        "gt_degraded_area": {
            "mosaic_vs_orig_psnr_db": _mean(deg_mos_psnr),
            "restored_vs_orig_psnr_db": _mean(deg_res_psnr),
            "psnr_gain_db": round(float(np.mean(deg_res_psnr) - np.mean(deg_mos_psnr)), 4) if deg_res_psnr else None,
            "mosaic_vs_orig_mae": _mean(deg_mos_mae),
            "restored_vs_orig_mae": _mean(deg_res_mae),
        },
        "outside_mask_preservation": {
            "restored_vs_mosaic_psnr_db": _mean(outside_res_vs_mos_psnr),
            "restored_vs_mosaic_mae": _mean(outside_res_vs_mos_mae),
        },
        "regions": region_summary,
        "contact_sheet": {"png": str(sheet_path), "sha256": sheet_sha, "keyframes": key_indices},
    }
    (out_dir / "three_way_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _render_three_way_sheet(
    orig_frames: Mapping[int, np.ndarray] | Sequence[np.ndarray],
    mos_frames: Mapping[int, np.ndarray] | Sequence[np.ndarray],
    res_frames: Mapping[int, np.ndarray] | Sequence[np.ndarray],
    key_indices: Sequence[int],
    output_png: Path,
    fps: float = 24.0,
) -> str:
    cols = ("Original (Ground Truth)", "Mosaic / Blur Input", "Nirmal Restored", "4x |Restored - Original|")
    cw, ch = CELL_SIZE
    width = LABEL_WIDTH + len(cols) * cw + (len(cols) + 1) * MARGIN
    height = HEADER_HEIGHT + len(key_indices) * (ch + MARGIN) + MARGIN
    canvas = Image.new("RGB", (width, height), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    hdr_font = _font(20)
    lbl_font = _font(16)

    for ci, title in enumerate(cols):
        x = LABEL_WIDTH + MARGIN + ci * (cw + MARGIN)
        draw.text((x + 6, 10), title, fill=(235, 240, 248), font=hdr_font)

    for ri, idx in enumerate(key_indices):
        y = HEADER_HEIGHT + MARGIN + ri * (ch + MARGIN)
        orig, mos, res = orig_frames[idx], mos_frames[idx], res_frames[idx]
        p_mos = _psnr(mos, orig)
        p_res = _psnr(res, orig)
        diff = np.clip(np.abs(res.astype(np.int16) - orig.astype(np.int16)) * DIFF_GAIN, 0, 255).astype(np.uint8)
        panels = [orig, mos, res, diff]
        label = (
            f"Frame {idx:03d}\n"
            f"t = {idx / fps:.2f}s\n\n"
            f"Mosaic PSNR:\n  {p_mos:.2f} dB\n"
            f"Restored PSNR:\n  {p_res:.2f} dB\n"
            f"Gain: {p_res - p_mos:+.2f} dB"
        )
        draw.text((14, y + 18), label, fill=(220, 226, 236), font=lbl_font)
        for ci, panel in enumerate(panels):
            x = LABEL_WIDTH + MARGIN + ci * (cw + MARGIN)
            im = Image.fromarray(panel, mode="RGB").resize(CELL_SIZE, Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y))

    canvas.save(output_png)
    return hashlib.sha256(output_png.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="3-way Ground-Truth Video Quality Validator")
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--mosaic", type=Path, required=True)
    parser.add_argument("--restored", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-stride", type=int, default=4)
    parser.add_argument("--no-vmaf", action="store_true")
    args = parser.parse_args(argv)
    report = evaluate_three_way(
        args.original,
        args.mosaic,
        args.restored,
        sidecar_path=args.sidecar,
        out_dir=args.out_dir,
        sample_stride=args.sample_stride,
        compute_vmaf=not args.no_vmaf,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
