"""Generate the deterministic synthetic ground-truth clip for the proof gate (P2-6).

Outputs (in ``--out-dir``):
  * ``clean.mp4``        - reference clip, BT.601-tagged, 1280x720 @ 24 fps by default
  * ``degraded.mp4``     - same content with the three degradations applied
  * ``ground_truth.json`` - exact per-frame ROI boxes plus raw-frame SHA-256 values

Degradations (applied to exactly the ROI boxes recorded in the JSON):
  * D1 ``face_mosaic``  - coarse 24x24 px block mosaic over the moving face
  * D2 ``fine_mosaic``  - fine 8x8 px block mosaic over a fixed patterned badge
  * D3 ``torso_blur``   - Gaussian blur, sigma 18, over the torso

Content is generated from fixed seeds and closed-form math only, so the raw
frame stream is bit-identical on every run. The scene cuts hard at the
mid-point so shot transitions appear in the clip. Audio is a deterministic
stereo tone track muxed into both clips with identical bytes.

Raw frames are written to a temporary file and passed to ffmpeg with ``-i``
rather than piped on stdin, because the lane requires ``stdin=DEVNULL``.

This module imports nothing from ``nirmal``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

try:
    from . import DEFAULT_WORK_ROOT, FFMPEG, FFPROBE, run_command
except ImportError:  # executed as a plain script: python scripts/proof/make_ground_truth.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from proof import DEFAULT_WORK_ROOT, FFMPEG, FFPROBE, run_command  # type: ignore

SCHEMA = "nirmal-proof-ground-truth/1"
SEED = 20261231
WIDTH = 1280
HEIGHT = 720
FPS = 24
FRAMES = 72
AUDIO_RATE = 48000
FACE_BLOCK = 24
FINE_BLOCK = 8
TORSO_SIGMA = 18.0
COLOR_TAGS = {
    "matrix": "bt601",
    "color_space": "smpte170m",
    "color_primaries": "smpte170m",
    "color_transfer": "smpte170m",
    "color_range": "tv",
}


def _textures(width: int, height: int) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(SEED)
    def field(sigma: float, amp: float) -> np.ndarray:
        base = rng.normal(0.0, 1.0, (height, width))
        smoothed = ndimage.gaussian_filter(base, sigma=sigma, mode="wrap")
        return amp * smoothed / (smoothed.std() + 1e-9)
    return {
        "bg_a": field(2.0, 18.0),
        "bg_b": field(2.0, 16.0),
        "skin": field(0.8, 6.0),
        "cloth": field(0.7, 5.0),
    }


def _boxes_for_frame(t: int, n_frames: int, width: int, height: int) -> dict[str, list[int] | None]:
    """Closed-form geometry. Fractions of frame size keep the layout scale-free."""
    phase = 2.0 * math.pi * t / max(n_frames, 1)
    cx = width * (0.5 + 0.14 * math.sin(phase))
    cy = height * (0.42 + 0.03 * math.sin(2.0 * phase))
    r = height * (0.21 - 0.10 * (0.5 + 0.5 * math.cos(phase)))

    def clip(x0: float, y0: float, x1: float, y1: float) -> list[int]:
        return [
            max(0, int(round(x0))),
            max(0, int(round(y0))),
            min(width, int(round(x1))),
            min(height, int(round(y1))),
        ]

    return {
        "face_mosaic": clip(cx - 0.8 * r, cy - r, cx + 0.8 * r, cy + r),
        "torso_blur": clip(cx - 1.3 * r, cy + 1.1 * r, cx + 1.3 * r, cy + 3.3 * r),
        "fine_mosaic": clip(0.75 * width, 0.13 * height, 0.95 * width, 0.27 * height),
        "_face_center": [cx, cy, r],  # internal: used only to paint the clean frame
    }


def render_clean_frame(t: int, n_frames: int, width: int, height: int, tex: dict[str, np.ndarray]) -> np.ndarray:
    """Clean RGB frame ``t`` as uint8 ``(H, W, 3)``."""
    geo = _boxes_for_frame(t, n_frames, width, height)
    cx, cy, r = geo.pop("_face_center")
    shift_y, shift_x = (3 * t) % height, (5 * t) % width
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)

    scene_b = t >= n_frames // 2
    if not scene_b:
        top = np.array([40.0, 70.0, 110.0])
        bottom = np.array([90.0, 140.0, 150.0])
        blend = (yy / max(height - 1, 1))[..., None]
        bg = top * (1 - blend) + bottom * blend
        bg_tex = np.roll(tex["bg_a"], (shift_y, shift_x), axis=(0, 1))
    else:
        dist = np.sqrt(((xx - width / 2) / (width / 2)) ** 2 + ((yy - height / 2) / (height / 2)) ** 2)
        inner = np.array([150.0, 90.0, 60.0])
        outer = np.array([60.0, 40.0, 30.0])
        blend = np.clip(dist, 0.0, 1.0)[..., None]
        bg = inner * (1 - blend) + outer * blend
        bg_tex = np.roll(tex["bg_b"], (-shift_y, shift_x), axis=(0, 1))
    frame = bg + bg_tex[..., None]

    # Torso: blue cloth with irregular fine grain. No periodic stripes, which
    # would look like a seam or lattice to the independent detectors. The cloth
    # is painted wider than its ROI, so the ROI edges sit inside continuous
    # content (a real object edge on the ROI boundary would read as a seam).
    tx0, ty0 = max(0, int(round(cx - 1.6 * r))), max(0, int(round(cy + 0.8 * r)))
    tx1, ty1 = min(width, int(round(cx + 1.6 * r))), height
    cloth = np.roll(tex["cloth"], (shift_y, -shift_x), axis=(0, 1))[ty0:ty1, tx0:tx1][..., None]
    frame[ty0:ty1, tx0:tx1] = np.array([45.0, 95.0, 170.0]) + cloth

    # Badge for the fine mosaic: two-axis gradient plus fine grain. Smooth-ish
    # content with no periodic structure, so the 8 px mosaic is the only lattice.
    # Painted wider than its ROI for the same reason as the torso.
    bx0, by0, bx1, by1 = geo["fine_mosaic"]
    px0, py0 = max(0, bx0 - int(0.03 * width)), max(0, by0 - int(0.03 * height))
    px1, py1 = min(width, bx1 + int(0.03 * width)), min(height, by1 + int(0.03 * height))
    by_idx, bx_idx = np.mgrid[0 : py1 - py0, 0 : px1 - px0].astype(np.float64)
    gradient = 40.0 + 0.15 * bx_idx + 0.25 * by_idx
    grain = np.roll(tex["skin"], (shift_y, shift_x), axis=(0, 1))[py0:py1, px0:px1]
    frame[py0:py1, px0:px1] = (gradient + grain)[..., None]

    # Face: elliptical skin with shading, eyes and mouth; moves with the clip.
    rx, ry = 0.8 * r, r
    fx0, fy0, fx1, fy1 = geo["face_mosaic"]
    sub_y, sub_x = np.mgrid[fy0:fy1, fx0:fx1].astype(np.float64)
    d = ((sub_x - cx) / rx) ** 2 + ((sub_y - cy) / ry) ** 2
    inside = d <= 1.0
    skin = np.array([226.0, 178.0, 146.0]) * (1.0 - 0.18 * np.clip(d, 0.0, 1.0))[..., None]
    skin = skin + np.roll(tex["skin"], (shift_y, shift_x), axis=(0, 1))[fy0:fy1, fx0:fx1][..., None]
    eye_l = ((sub_x - (cx - 0.35 * rx)) / (0.12 * r)) ** 2 + ((sub_y - (cy - 0.2 * r)) / (0.06 * r)) ** 2 < 1.0
    eye_r = ((sub_x - (cx + 0.35 * rx)) / (0.12 * r)) ** 2 + ((sub_y - (cy - 0.2 * r)) / (0.06 * r)) ** 2 < 1.0
    mouth = ((sub_x - cx) / (0.35 * rx)) ** 2 + ((sub_y - (cy + 0.5 * r)) / (0.07 * r)) ** 2 < 1.0
    skin[eye_l | eye_r] = np.array([60.0, 40.0, 35.0])
    skin[mouth] = np.array([150.0, 70.0, 70.0])
    face_view = frame[fy0:fy1, fx0:fx1]
    face_view[inside] = skin[inside]

    return np.clip(np.round(frame), 0, 255).astype(np.uint8)


def _mosaic(frame: np.ndarray, box: list[int], block: int) -> None:
    x0, y0, x1, y1 = box
    region = frame[y0:y1, x0:x1].astype(np.float64)
    out = region.copy()
    for by in range(0, region.shape[0], block):
        for bx in range(0, region.shape[1], block):
            cell = region[by : by + block, bx : bx + block]
            out[by : by + block, bx : bx + block] = cell.mean(axis=(0, 1))
    frame[y0:y1, x0:x1] = np.clip(np.round(out), 0, 255).astype(np.uint8)


def _blur(frame: np.ndarray, box: list[int], sigma: float) -> None:
    x0, y0, x1, y1 = box
    region = frame[y0:y1, x0:x1].astype(np.float64)
    blurred = ndimage.gaussian_filter(region, sigma=(sigma, sigma, 0.0), mode="reflect")
    frame[y0:y1, x0:x1] = np.clip(np.round(blurred), 0, 255).astype(np.uint8)


def degrade_frame(clean: np.ndarray, boxes: dict[str, list[int] | None]) -> np.ndarray:
    out = clean.copy()
    if boxes["face_mosaic"] is not None:
        _mosaic(out, boxes["face_mosaic"], FACE_BLOCK)
    if boxes["fine_mosaic"] is not None:
        _mosaic(out, boxes["fine_mosaic"], FINE_BLOCK)
    if boxes["torso_blur"] is not None:
        _blur(out, boxes["torso_blur"], TORSO_SIGMA)
    return out


def _audio_wav(path: Path, frames: int, fps: int) -> None:
    n_samples = int(round(frames * AUDIO_RATE / fps))
    t = np.arange(n_samples, dtype=np.float64) / AUDIO_RATE
    left = 0.30 * np.sin(2.0 * math.pi * 440.0 * t)
    right = 0.20 * np.sin(2.0 * math.pi * 660.0 * t)
    stereo = np.stack([left, right], axis=1)
    pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(AUDIO_RATE)
        handle.writeframes(pcm.tobytes())


def _encode(raw_path: Path, wav_path: Path, out_path: Path, width: int, height: int, fps: int, crf: int) -> None:
    argv = [
        FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", str(raw_path),
        "-i", str(wav_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", "scale=out_color_matrix=bt601:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-x264-params",
        "colorprim=smpte170m:transfer=smpte170m:colormatrix=smpte170m:fullrange=off",
        "-colorspace", COLOR_TAGS["color_space"],
        "-color_primaries", COLOR_TAGS["color_primaries"],
        "-color_trc", COLOR_TAGS["color_transfer"],
        "-color_range", COLOR_TAGS["color_range"],
        "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE), "-ac", "2",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = run_command(argv)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed ({proc.returncode}): {proc.stderr.strip()}")


def probe_video(path: Path) -> dict[str, Any]:
    argv = [
        FFPROBE, "-hide_banner", "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", str(path),
    ]
    proc = run_command(argv)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def generate(
    out_dir: Path,
    *,
    width: int = WIDTH,
    height: int = HEIGHT,
    fps: int = FPS,
    frames: int = FRAMES,
    crf: int = 12,
) -> dict[str, Any]:
    """Write ``clean.mp4``, ``degraded.mp4`` and ``ground_truth.json`` into ``out_dir``."""
    if frames < 2:
        raise ValueError("need at least 2 frames")
    out_dir.mkdir(parents=True, exist_ok=True)
    tex = _textures(width, height)
    regions: dict[str, dict[str, Any]] = {
        "face_mosaic": {"kind": "mosaic", "block": FACE_BLOCK, "per_frame": []},
        "fine_mosaic": {"kind": "mosaic", "block": FINE_BLOCK, "per_frame": []},
        "torso_blur": {"kind": "blur", "sigma": TORSO_SIGMA, "per_frame": []},
    }
    tmp_dir = Path(tempfile.mkdtemp(prefix="gt-", dir=out_dir))
    try:
        raw_clean = tmp_dir / "clean.rgb24"
        raw_deg = tmp_dir / "degraded.rgb24"
        wav = tmp_dir / "audio.wav"
        _audio_wav(wav, frames, fps)
        h_clean, h_deg = hashlib.sha256(), hashlib.sha256()
        with open(raw_clean, "wb") as fc, open(raw_deg, "wb") as fd:
            for t in range(frames):
                clean = render_clean_frame(t, frames, width, height, tex)
                boxes = _boxes_for_frame(t, frames, width, height)
                boxes.pop("_face_center", None)
                degraded = degrade_frame(clean, boxes)
                fc.write(clean.tobytes())
                fd.write(degraded.tobytes())
                h_clean.update(clean.tobytes())
                h_deg.update(degraded.tobytes())
                for name in regions:
                    regions[name]["per_frame"].append(boxes[name])
        clean_mp4 = out_dir / "clean.mp4"
        degraded_mp4 = out_dir / "degraded.mp4"
        _encode(raw_clean, wav, clean_mp4, width, height, fps, crf)
        _encode(raw_deg, wav, degraded_mp4, width, height, fps, crf)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    probe = probe_video(clean_mp4)
    v = next(s for s in probe["streams"] if s["codec_type"] == "video")
    if (v.get("color_space"), v.get("color_primaries"), v.get("color_transfer")) not in {
        ("smpte170m", "smpte170m", "smpte170m"),
        ("smpte170m", "bt470bg", "smpte170m"),
    }:
        raise RuntimeError(f"BT.601 tags not preserved by encoder: {v.get('color_space')}/{v.get('color_primaries')}")

    truth = {
        "schema": SCHEMA,
        "seed": SEED,
        "video": {
            "width": width,
            "height": height,
            "fps": fps,
            "frames": frames,
            "pixel_format_raw": "rgb24",
            "color": dict(COLOR_TAGS),
            "scene_cut_frame": frames // 2,
        },
        "audio": {"sample_rate": AUDIO_RATE, "channels": 2, "duration_s": frames / fps},
        "expected_color": "bt601",
        "frames": frames,
        "regions": regions,
        "raw_sha256": {"clean": h_clean.hexdigest(), "degraded": h_deg.hexdigest()},
        "outputs": {"clean": clean_mp4.name, "degraded": degraded_mp4.name},
    }
    (out_dir / "ground_truth.json").write_text(json.dumps(truth, indent=2, sort_keys=True), encoding="utf-8")
    return truth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_WORK_ROOT / "ground_truth")
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--crf", type=int, default=12)
    args = parser.parse_args(argv)
    truth = generate(
        args.out_dir,
        width=args.width,
        height=args.height,
        fps=args.fps,
        frames=args.frames,
        crf=args.crf,
    )
    print(json.dumps({"out_dir": str(args.out_dir), "frames": truth["frames"], "raw_sha256": truth["raw_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
