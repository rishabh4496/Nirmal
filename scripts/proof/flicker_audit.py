"""All-frame flicker and untouched-degradation audit (proof lane S2).

Judges a restored video against the original (ground truth) and the mosaic
(the degraded input) on EVERY aligned frame, at full resolution, with no
sampling. It exists so that a hidden short flicker (for example a 3-frame
torso reversion to mosaic) or a back-facing torso dropout cannot ship.

Per frame, with float32 RGB and channel-mean absolute differences:

  degraded   = mean(|orig - mos|, ch) > 15.0              (ground-truth damage)
  untouched  = degraded & mean(|rest - mos|, ch) < 5.0    (restored == mosaic)
                        & mean(|rest - orig|, ch) > 12.0  (and is not the original)
  untouched_fraction = untouched.sum() / degraded.sum()    (needs >= 250 px)

Each fraction is also computed separately for the upper region (y < H*0.48,
face/head) and the lower region (y >= H*0.48, torso/body), so a leak is always
attributed. Temporal flicker inside the degraded region is measured as

  temp_jump = | mean(|rest[t] - rest[t-1]|) - mean(|orig[t] - orig[t-1]|) |
              over degraded[t] & degraded[t-1]                   (needs >= 250 px)

Gate: a frame FAILS if any of these exceed its threshold: whole-frame
untouched_fraction, upper untouched_fraction, lower untouched_fraction (each
region is gated on its own so a well-restored face cannot dilute a torso
dropout), or temp_jump. The clip passes only with zero failing frames and with
the restored and mosaic clips covering every original frame.

Hard rule: nothing under ``scripts/proof/`` imports the ``nirmal`` package. The
audit uses only PyAV, numpy, scipy and Pillow, so a pass can never be produced
by the code under test grading itself.

Exit codes: 0 pass (or any result with --no-fail), 2 fail, 3 input or
environment error, 64 command-line usage error.

Windows rules: ASCII-only console output, pathlib paths, and a
``__main__`` guard that calls ``multiprocessing.freeze_support()``.

Usage:
  python scripts/proof/flicker_audit.py --original orig.mp4 --mosaic mos.mp4 \
      --restored rest.mp4 [--before prev_rest.mp4] --out-dir DIR \
      [--timestamps 5.08,15.5,19.6] [--untouched-thresh 0.20] [--no-fail]
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
import time
from itertools import zip_longest
from pathlib import Path
from typing import Iterator, Sequence

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

# Fixed definitions from the audit spec.
DEGRADED_DIFF = 15.0
UNTOUCHED_MOSAIC_DIFF = 5.0
UNTOUCHED_ORIG_DIFF = 12.0
MIN_MASK_PIXELS = 250
SPLIT_FRACTION = 0.48

# Thresholds. untouched-thresh is the spec default. temporal-thresh is a
# judgement call; see the calibration note in the final report.
DEFAULT_UNTOUCHED_THRESH = 0.20
DEFAULT_TEMPORAL_THRESH = 8.0

STRIP_PICK_COUNT = 8
STRIP_MIN_SPACING = 12
WORST_JSON_COUNT = 20
PROGRESS_EVERY = 96

EXIT_PASS = 0
EXIT_FAIL = 2
EXIT_ERROR = 3
EXIT_USAGE = 64

UNTOUCHED_KEYS = ("untouched", "upper_untouched", "lower_untouched")
REGION_LABEL = {
    "upper": "upper (face/head)",
    "lower": "lower (torso/body)",
    "both": "both (face/head + torso/body)",
    "whole": "whole-frame only",
}


class AuditError(RuntimeError):
    """Input or environment problem: the audit could not run (exit 3)."""


class _UsageParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # pragma: no cover - argparse path
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def probe(path: Path) -> dict:
    """Return stream facts and colour metadata for one video."""
    if not path.is_file():
        raise AuditError(f"input not found: {path}")
    container = av.open(str(path))
    try:
        if not container.streams.video:
            raise AuditError(f"no video stream: {path}")
        stream = container.streams.video[0]
        codec = stream.codec_context
        rate = stream.average_rate or stream.guessed_rate
        if rate is None or float(rate) <= 0:
            raise AuditError(f"no usable frame rate: {path}")
        return {
            "path": str(path),
            "codec": codec.name,
            "width": int(codec.width),
            "height": int(codec.height),
            "fps": float(rate),
            "fps_fraction": str(rate),
            "stream_frame_count": int(stream.frames or 0),
            "colorspace": getattr(codec, "colorspace", None),
            "color_range": getattr(codec, "color_range", None),
            "color_primaries": getattr(codec, "color_primaries", None),
            "color_trc": getattr(codec, "color_trc", None),
        }
    finally:
        container.close()


def _iter_rgb(path: Path, counter: list[int]) -> Iterator[np.ndarray]:
    """Yield decoded frames as uint8 RGB and count every decoded frame."""
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for frame in container.decode(stream):
            counter[0] += 1
            yield frame.to_ndarray(format="rgb24")
    finally:
        container.close()


def _load_frames(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """Decode only the requested frame indices (for strip rendering)."""
    out: dict[int, np.ndarray] = {}
    if not wanted:
        return out
    limit = max(wanted)
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for index, frame in enumerate(container.decode(stream)):
            if index in wanted:
                out[index] = frame.to_ndarray(format="rgb24")
            if index >= limit:
                break
    finally:
        container.close()
    missing = sorted(wanted - set(out))
    if missing:
        raise AuditError(f"could not decode frames {missing} from {path}")
    return out


# ---------------------------------------------------------------------------
# Pixel metrics
# ---------------------------------------------------------------------------

def _mean_abs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pixel mean over RGB of |a - b| in float32."""
    return np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)


def degraded_and_untouched(orig: np.ndarray, mos: np.ndarray, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (degraded, untouched) boolean masks for one frame."""
    degraded = _mean_abs(orig, mos) > DEGRADED_DIFF
    untouched = (
        degraded
        & (_mean_abs(rest, mos) < UNTOUCHED_MOSAIC_DIFF)
        & (_mean_abs(rest, orig) > UNTOUCHED_ORIG_DIFF)
    )
    return degraded, untouched


def _ratio(num: int, den: int) -> float | None:
    """Fraction, or None when the denominator is below the evaluation floor."""
    if den < MIN_MASK_PIXELS:
        return None
    return round(num / den, 6)


def _largest_blob(mask: np.ndarray) -> dict | None:
    """Bounding box (x0, y0, x1, y1; x1/y1 exclusive) of the largest 4-connected blob."""
    labels, count = ndimage.label(mask)
    if count == 0:
        return None
    sizes = np.bincount(labels.ravel())[1:]
    best = int(np.argmax(sizes)) + 1
    ys, xs = np.nonzero(labels == best)
    return {
        "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
        "px": int(sizes[best - 1]),
    }


def _frame_record(
    index: int,
    fps: float,
    split_row: int,
    frames: dict[str, np.ndarray],
    prev: dict | None,
    untouched_thresh: float,
    temporal_thresh: float,
) -> tuple[dict, dict]:
    """Measure one aligned frame. Returns (record, state for the next frame)."""
    orig, mos, rest = frames["orig"], frames["mos"], frames["rest"]
    degraded, untouched = degraded_and_untouched(orig, mos, rest)

    deg_px = int(degraded.sum())
    unt_px = int(untouched.sum())
    up_deg = int(degraded[:split_row].sum())
    up_unt = int(untouched[:split_row].sum())
    lo_deg = int(degraded[split_row:].sum())
    lo_unt = int(untouched[split_row:].sum())

    whole_frac = _ratio(unt_px, deg_px)
    upper_frac = _ratio(up_unt, up_deg)
    lower_frac = _ratio(lo_unt, lo_deg)

    temp_jump = None
    temp_px = 0
    if prev is not None:
        both = degraded & prev["degraded"]
        temp_px = int(both.sum())
        if temp_px >= MIN_MASK_PIXELS:
            rest_step = float(_mean_abs(rest, prev["rest"])[both].mean())
            orig_step = float(_mean_abs(orig, prev["orig"])[both].mean())
            temp_jump = round(abs(rest_step - orig_step), 6)

    failures: list[str] = []
    if whole_frac is not None and whole_frac > untouched_thresh:
        failures.append("untouched")
    if upper_frac is not None and upper_frac > untouched_thresh:
        failures.append("upper_untouched")
    if lower_frac is not None and lower_frac > untouched_thresh:
        failures.append("lower_untouched")
    if temp_jump is not None and temp_jump > temporal_thresh:
        failures.append("temporal")

    blob = None
    if any(key in failures for key in UNTOUCHED_KEYS):
        blob = _largest_blob(untouched)

    score = max(v for v in (whole_frac, upper_frac, lower_frac, 0.0) if v is not None)
    record = {
        "frame": index,
        "t_s": round(index / fps, 6),
        "degraded_px": deg_px,
        "untouched_px": unt_px,
        "untouched_fraction": whole_frac,
        "upper_degraded_px": up_deg,
        "upper_untouched_px": up_unt,
        "upper_untouched_fraction": upper_frac,
        "lower_degraded_px": lo_deg,
        "lower_untouched_px": lo_unt,
        "lower_untouched_fraction": lower_frac,
        "temp_pixels": temp_px,
        "temp_jump": temp_jump,
        "score": round(float(score), 6),
        "failures": failures,
        "blob": blob,
    }
    if "before" in frames:
        # Informational only (never gated): the previous build's leak, same definition.
        before_unt = degraded & (_mean_abs(frames["before"], mos) < UNTOUCHED_MOSAIC_DIFF) & (
            _mean_abs(frames["before"], orig) > UNTOUCHED_ORIG_DIFF
        )
        record["before_untouched_fraction"] = _ratio(int(before_unt.sum()), deg_px)
        record["before_upper_untouched_fraction"] = _ratio(
            int(before_unt[:split_row].sum()), up_deg
        )
        record["before_lower_untouched_fraction"] = _ratio(
            int(before_unt[split_row:].sum()), lo_deg
        )

    state = {"orig": orig, "rest": rest, "degraded": degraded}
    return record, state


def _group_runs(failing: list[dict], fps: float) -> list[dict]:
    """Group failing frames into contiguous runs with a per-run summary."""
    groups: list[list[dict]] = []
    for rec in failing:
        if groups and rec["frame"] == groups[-1][-1]["frame"] + 1:
            groups[-1].append(rec)
        else:
            groups.append([rec])
    return [_run_summary(group, fps) for group in groups]


def _max_of(rows: list[dict], key: str) -> float | None:
    values = [row[key] for row in rows if row[key] is not None]
    return max(values) if values else None


def _run_summary(rows: list[dict], fps: float) -> dict:
    start = rows[0]["frame"]
    end = rows[-1]["frame"]
    has_upper = any("upper_untouched" in r["failures"] for r in rows)
    has_lower = any("lower_untouched" in r["failures"] for r in rows)
    if has_upper and has_lower:
        region = "both"
    elif has_upper:
        region = "upper"
    elif has_lower:
        region = "lower"
    else:
        region = "whole"

    untouched_rows = [r for r in rows if any(k in r["failures"] for k in UNTOUCHED_KEYS)]
    blob_rows = [r for r in rows if r["blob"] is not None]
    worst_blob = max(blob_rows, key=lambda r: r["score"]) if blob_rows else None
    worst = max(rows, key=lambda r: r["score"])
    return {
        "start_frame": start,
        "end_frame": end,
        "frame_count": len(rows),
        "start_s": round(start / fps, 6),
        "end_s": round(end / fps, 6),
        "region": region,
        "region_label": REGION_LABEL[region],
        "max_untouched_fraction": _max_of(rows, "untouched_fraction"),
        "max_upper_untouched_fraction": _max_of(rows, "upper_untouched_fraction"),
        "max_lower_untouched_fraction": _max_of(rows, "lower_untouched_fraction"),
        "untouched_frame_range": (
            [untouched_rows[0]["frame"], untouched_rows[-1]["frame"]] if untouched_rows else None
        ),
        "temporal_frames": [r["frame"] for r in rows if "temporal" in r["failures"]],
        "worst_frame": worst["frame"],
        "blob": (
            {"frame": worst_blob["frame"], **worst_blob["blob"]} if worst_blob is not None else None
        ),
    }


def _select_worst(records: list[dict], count: int, spacing: int) -> list[dict]:
    """Highest-scoring frames that are at least `spacing` frames apart."""
    ranked = sorted(
        records,
        key=lambda r: (r["score"], r["temp_jump"] or 0.0, -r["frame"]),
        reverse=True,
    )
    chosen: list[dict] = []
    for rec in ranked:
        if all(abs(rec["frame"] - other["frame"]) >= spacing for other in chosen):
            chosen.append(rec)
            if len(chosen) == count:
                break
    return chosen


# ---------------------------------------------------------------------------
# Contact strips
# ---------------------------------------------------------------------------

def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"


def _heatmap(rest: np.ndarray, untouched: np.ndarray) -> np.ndarray:
    out = rest.astype(np.float32) * 0.55
    red = np.array([255.0, 40.0, 40.0], dtype=np.float32)
    out[untouched] = 0.25 * rest[untouched].astype(np.float32) + 0.75 * red
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _compose_sheet(
    path: Path,
    column_titles: list[str],
    rows: list[dict],
    tile_w: int,
    tile_h: int,
) -> None:
    """Rows: {"label": str, "cells": [PIL.Image, ...]} with one cell per column."""
    gap = 4
    band = 28
    header = 30
    font_row = _font(18)
    font_head = _font(16)
    ncols = len(column_titles)
    width = ncols * tile_w + (ncols - 1) * gap
    row_h = band + tile_h + gap
    height = header + len(rows) * row_h
    canvas = Image.new("RGB", (width, height), (16, 16, 16))
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(column_titles):
        x = col * (tile_w + gap)
        draw.rectangle([x, 0, x + tile_w - 1, header - 1], fill=(40, 40, 70))
        draw.text((x + 6, 6), title, fill=(255, 255, 255), font=font_head)
    for r, row in enumerate(rows):
        y0 = header + r * row_h
        draw.rectangle([0, y0, width - 1, y0 + band - 1], fill=(0, 0, 0))
        draw.text((6, y0 + 5), row["label"], fill=(255, 255, 0), font=font_row)
        for col, cell in enumerate(row["cells"]):
            canvas.paste(cell, (col * (tile_w + gap), y0 + band))
    canvas.save(path, format="PNG")


def _tile(arr: np.ndarray, tile_w: int, tile_h: int) -> Image.Image:
    return Image.fromarray(arr).resize((tile_w, tile_h), Image.Resampling.BILINEAR)


def _split_line(img: Image.Image, split_row: int, full_h: int) -> None:
    y = int(round(split_row * img.height / full_h))
    ImageDraw.Draw(img).line([(0, y), (img.width, y)], fill=(0, 255, 255), width=1)


def render_worst_strip(
    out_path: Path,
    chosen: list[dict],
    paths: dict[str, Path],
    fps: float,
    split_row: int,
    full_h: int,
    tile_w: int = 312,
    tile_h: int = 176,
) -> None:
    wanted = {r["frame"] for r in chosen}
    loaded = {name: _load_frames(path, wanted) for name, path in paths.items()}
    has_before = "before" in paths
    titles = ["Original", "Mosaic"]
    if has_before:
        titles.append("Before (previous restore)")
    titles += ["Restored", "Untouched heatmap (red)"]

    rows = []
    for rec in chosen:
        f = rec["frame"]
        orig = loaded["orig"][f]
        mos = loaded["mos"][f]
        rest = loaded["rest"][f]
        _, untouched = degraded_and_untouched(orig, mos, rest)
        cells = [_tile(orig, tile_w, tile_h), _tile(mos, tile_w, tile_h)]
        if has_before:
            cells.append(_tile(loaded["before"][f], tile_w, tile_h))
        cells.append(_tile(rest, tile_w, tile_h))
        heat = _tile(_heatmap(rest, untouched), tile_w, tile_h)
        _split_line(heat, split_row, full_h)
        cells.append(heat)
        temp = f"{rec['temp_jump']:.2f}" if rec["temp_jump"] is not None else "n/a"
        label = (
            f"FRAME {f} | t={f / fps:.4f}s | UNTOUCHED {_pct(rec['untouched_fraction'])} "
            f"| upper {_pct(rec['upper_untouched_fraction'])} | lower {_pct(rec['lower_untouched_fraction'])} "
            f"| temp_jump {temp}"
        )
        rows.append({"label": label, "cells": cells})
    _compose_sheet(out_path, titles, rows, tile_w, tile_h)


def render_timestamp_strip(
    out_path: Path,
    plan: list[dict],
    paths: dict[str, Path],
    fps: float,
    per_frame: list[dict],
    tile_w: int = 320,
    tile_h: int = 180,
) -> None:
    wanted = {item["frame"] for entry in plan for item in entry["frames"]}
    loaded = {name: _load_frames(path, wanted) for name, path in paths.items()}
    has_before = "before" in paths
    titles = ["Original", "Mosaic"]
    if has_before:
        titles.append("Before (previous restore)")
    titles.append("Restored")

    rows = []
    for entry in plan:
        for item in entry["frames"]:
            f = item["frame"]
            rec = per_frame[f]
            cells = [_tile(loaded["orig"][f], tile_w, tile_h), _tile(loaded["mos"][f], tile_w, tile_h)]
            if has_before:
                cells.append(_tile(loaded["before"][f], tile_w, tile_h))
            cells.append(_tile(loaded["rest"][f], tile_w, tile_h))
            label = (
                f"{item['tag']} FRAME {f} | t={f / fps:.4f}s | requested {entry['requested_s']}s "
                f"| UNTOUCHED {_pct(rec['untouched_fraction'])} | lower {_pct(rec['lower_untouched_fraction'])}"
            )
            rows.append({"label": label, "cells": cells})
    _compose_sheet(out_path, titles, rows, tile_w, tile_h)


def _timestamp_plan(timestamps: Sequence[float], fps: float, n_frames: int) -> tuple[list[dict], list[str]]:
    """Nominal frame (round(t*fps), clamped) plus t-1, t, t+1 neighbours."""
    plan: list[dict] = []
    notes: list[str] = []
    for requested in timestamps:
        nominal = int(round(requested * fps))
        if nominal > n_frames - 1 or nominal < 0:
            notes.append(f"timestamp {requested}s maps to frame {nominal}; clamped to audited range 0..{n_frames - 1}")
        nominal = min(max(nominal, 0), n_frames - 1)
        frames = []
        for tag, offset in (("t-1", -1), ("t", 0), ("t+1", 1)):
            index = min(max(nominal + offset, 0), n_frames - 1)
            if frames and frames[-1]["frame"] == index:
                continue
            frames.append({"tag": tag, "frame": index})
        plan.append({"requested_s": requested, "nominal_frame": nominal, "frames": frames})
    return plan, notes


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _parse_timestamps(text: str) -> list[float]:
    values: list[float] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            value = float(chunk)
        except ValueError as exc:
            raise AuditError(f"bad timestamp {chunk!r} (use seconds, e.g. 5.08,15.5)") from exc
        if not math.isfinite(value) or value < 0:
            raise AuditError(f"timestamp must be a finite non-negative number: {chunk!r}")
        values.append(value)
    return values


def _color_warnings(infos: dict[str, dict]) -> list[str]:
    warnings = []
    ref = infos["orig"]
    for name in ("mos", "rest", "before"):
        other = infos.get(name)
        if other is None:
            continue
        for key in ("colorspace", "color_range", "color_primaries", "color_trc"):
            if other[key] != ref[key]:
                warnings.append(
                    f"{name} {key}={other[key]} differs from original {key}={ref[key]}; "
                    "pixels are compared as decoded RGB without compensation"
                )
    return warnings


def analyse(
    paths: dict[str, Path],
    fps: float,
    split_row: int,
    untouched_thresh: float,
    temporal_thresh: float,
) -> tuple[list[dict], dict[str, int]]:
    """Stream all aligned frames once. Returns (per-frame records, decoded counts)."""
    counters = {name: [0] for name in paths}
    gens = {name: _iter_rgb(path, counters[name]) for name, path in paths.items()}
    names = list(gens)
    records: list[dict] = []
    prev: dict | None = None
    started = time.time()
    for frame_tuple in zip_longest(*gens.values()):
        if any(item is None for item in frame_tuple):
            break
        frames = dict(zip(names, frame_tuple))
        expected_shape = frames["orig"].shape
        for name, arr in frames.items():
            if arr.shape != expected_shape:
                raise AuditError(f"{name} frame {len(records)} shape {arr.shape} != original {expected_shape}")
        index = len(records)
        record, prev = _frame_record(
            index, fps, split_row, frames, prev, untouched_thresh, temporal_thresh
        )
        records.append(record)
        if (index + 1) % PROGRESS_EVERY == 0:
            print(f"  audited {index + 1} frames ({time.time() - started:.1f}s)", flush=True)
    # Drain any longer streams so the decoded counts are exact.
    for gen in gens.values():
        for _ in gen:
            pass
    counts = {name: counter[0] for name, counter in counters.items()}
    return records, counts


def run(args: argparse.Namespace) -> int:
    started = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {"orig": Path(args.original), "mos": Path(args.mosaic), "rest": Path(args.restored)}
    if args.before:
        paths["before"] = Path(args.before)
    infos = {name: probe(path) for name, path in paths.items()}
    ref = infos["orig"]
    for name in ("mos", "rest", "before"):
        if name in infos and (infos[name]["width"], infos[name]["height"]) != (ref["width"], ref["height"]):
            raise AuditError(
                f"{name} is {infos[name]['width']}x{infos[name]['height']}, "
                f"original is {ref['width']}x{ref['height']}"
            )
    fps = ref["fps"]
    if any(
        name in infos and abs(infos[name]["fps"] - fps) > 1e-6
        for name in ("mos", "rest", "before")
    ):
        raise AuditError("frame rates differ between inputs (original, mosaic, restored, before)")
    height = ref["height"]
    split_row = int(math.ceil(height * SPLIT_FRACTION))  # rows y < H*0.48 are the upper region
    timestamps = _parse_timestamps(args.timestamps)

    warnings = _color_warnings(infos)
    print(f"flicker_audit: {ref['width']}x{ref['height']} @ {fps:.6f} fps; split row {split_row}", flush=True)
    records, counts = analyse(paths, fps, split_row, args.untouched_thresh, args.temporal_thresh)
    n_audited = len(records)
    if n_audited == 0:
        raise AuditError("no aligned frames could be decoded")
    if len(set(counts.values())) > 1:
        warnings.append(
            "frame count mismatch: "
            + ", ".join(f"{k}={v}" for k, v in counts.items())
            + f"; audited frames 0..{n_audited - 1} (stride 1)"
        )

    coverage_failures = []
    for name in ("mos", "rest"):
        if counts[name] < counts["orig"]:
            coverage_failures.append(
                f"{name} has {counts[name]} frames but original has {counts['orig']}; "
                "original frames without a counterpart cannot be audited"
            )

    failing = [r for r in records if r["failures"]]
    runs = _group_runs(failing, fps)
    worst = sorted(records, key=lambda r: (r["score"], r["temp_jump"] or 0.0), reverse=True)[:WORST_JSON_COUNT]

    passed = not failing and not coverage_failures
    exit_code = EXIT_PASS if passed or args.no_fail else EXIT_FAIL

    chosen = _select_worst(records, STRIP_PICK_COUNT, STRIP_MIN_SPACING)
    worst_strip = out_dir / "flicker_worst_strip.png"
    render_worst_strip(worst_strip, chosen, paths, fps, split_row, height)

    timestamp_plan, plan_notes = _timestamp_plan(timestamps, fps, n_audited)
    warnings.extend(plan_notes)
    timestamp_strip = None
    if timestamp_plan:
        timestamp_strip = out_dir / "flicker_timestamps_strip.png"
        render_timestamp_strip(timestamp_strip, timestamp_plan, paths, fps, records)

    summary = {
        "tool": "scripts/proof/flicker_audit.py",
        "version": 1,
        "inputs": {name: infos[name] for name in paths},
        "parameters": {
            "degraded_diff": DEGRADED_DIFF,
            "untouched_mosaic_diff": UNTOUCHED_MOSAIC_DIFF,
            "untouched_orig_diff": UNTOUCHED_ORIG_DIFF,
            "min_mask_pixels": MIN_MASK_PIXELS,
            "split_fraction": SPLIT_FRACTION,
            "split_row": split_row,
            "untouched_thresh": args.untouched_thresh,
            "temporal_thresh": args.temporal_thresh,
            "stride": 1,
        },
        "decoded_frame_counts": counts,
        "frames_audited": n_audited,
        "fps": fps,
        "warnings": warnings,
        "coverage_failures": coverage_failures,
        "passed": passed,
        "exit_code": exit_code,
        "no_fail": bool(args.no_fail),
        "failing_frame_count": len(failing),
        "failing_frames": [r["frame"] for r in failing],
        "untouched_failing_frames": [r["frame"] for r in failing if any(k in r["failures"] for k in UNTOUCHED_KEYS)],
        "temporal_failing_frames": [r["frame"] for r in failing if "temporal" in r["failures"]],
        "runs": runs,
        "worst_frames": worst,
        "worst_strip_frames": [r["frame"] for r in chosen],
        "timestamps": [
            {
                "requested_s": entry["requested_s"],
                "nominal_frame": entry["nominal_frame"],
                "frames": [
                    {
                        "tag": item["tag"],
                        "frame": item["frame"],
                        "t_s": round(item["frame"] / fps, 6),
                        "untouched_fraction": records[item["frame"]]["untouched_fraction"],
                        "upper_untouched_fraction": records[item["frame"]]["upper_untouched_fraction"],
                        "lower_untouched_fraction": records[item["frame"]]["lower_untouched_fraction"],
                        "temp_jump": records[item["frame"]]["temp_jump"],
                    }
                    for item in entry["frames"]
                ],
            }
            for entry in timestamp_plan
        ],
        "outputs": {
            "json": str(out_dir / "flicker_audit.json"),
            "worst_strip": str(worst_strip),
            "timestamps_strip": str(timestamp_strip) if timestamp_strip else None,
        },
        "per_frame": records,
        "elapsed_s": round(time.time() - started, 3),
    }
    (out_dir / "flicker_audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print(f"audited frames: {n_audited} (decoded: {counts})")
    print(f"failing frames: {len(failing)}")
    for run_item in runs:
        print(
            f"  run f={run_item['start_frame']}-{run_item['end_frame']} "
            f"(t={run_item['start_s']}s-{run_item['end_s']}s) region={run_item['region_label']} "
            f"max_untouched={_pct(run_item['max_untouched_fraction'])} "
            f"max_upper={_pct(run_item['max_upper_untouched_fraction'])} "
            f"max_lower={_pct(run_item['max_lower_untouched_fraction'])} "
            f"untouched_frames={run_item['untouched_frame_range']} temporal={run_item['temporal_frames']}"
        )
    for note in coverage_failures:
        print(f"coverage failure: {note}")
    for note in warnings:
        print(f"warning: {note}")
    print(f"RESULT: {'PASS' if passed else 'FAIL'} (exit {exit_code})")
    print(f"wrote {summary['outputs']['json']}")
    print(f"wrote {worst_strip}")
    if timestamp_strip:
        print(f"wrote {timestamp_strip}")
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = _UsageParser(description="All-frame flicker and untouched-degradation audit.")
    parser.add_argument("--original", required=True, help="ground-truth original video")
    parser.add_argument("--mosaic", required=True, help="degraded input video")
    parser.add_argument("--restored", required=True, help="restored output to judge")
    parser.add_argument("--before", default=None, help="optional previous restored output for comparison strips")
    parser.add_argument("--out-dir", required=True, help="directory for flicker_audit.json and PNG strips")
    parser.add_argument("--timestamps", default="", help="comma-separated seconds, e.g. 5.08,15.5,19.6")
    parser.add_argument(
        "--untouched-thresh",
        type=float,
        default=DEFAULT_UNTOUCHED_THRESH,
        help="fail a frame when any region's untouched fraction exceeds this (default 0.20)",
    )
    parser.add_argument(
        "--temporal-thresh",
        type=float,
        default=DEFAULT_TEMPORAL_THRESH,
        help="fail a frame when temp_jump exceeds this many 8-bit levels (default 8.0)",
    )
    parser.add_argument("--no-fail", action="store_true", help="always exit 0 (report-only); JSON still says passed=false")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (0.0 < args.untouched_thresh <= 1.0):
        parser.exit(EXIT_USAGE, "flicker_audit: error: --untouched-thresh must be in (0, 1]\n")
    if not (args.temporal_thresh >= 0.0):
        parser.exit(EXIT_USAGE, "flicker_audit: error: --temporal-thresh must be >= 0\n")
    try:
        return run(args)
    except AuditError as exc:
        print(f"flicker_audit: ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
