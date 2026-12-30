"""Deterministic 8-keyframe visual contact sheet for the proof gate (P2-6).

For each video pair the sheet has 8 rows (one per keyframe) and 4 columns:

    Input | Restored | 4x Amplified |Diff| | ROI + Seam Overlay

Keyframes are chosen deterministically from the source clip:
  * close-up      - largest face ROI area (2 frames, spaced apart)
  * full-body     - smallest face ROI area (2 frames, spaced apart)
  * high-motion   - largest source frame-to-frame change, excluding the cut (2 frames)
  * shot transition - the hardest cut (largest change) and the frame after it
If a category is unavailable (no ROI boxes, or too few distinct frames), the
remaining slots are filled with evenly spaced frames.

A JSON index is written beside the PNG with its SHA-256, byte size, the
keyframe table and the seam scores shown in the overlay column.

This module imports nothing from ``nirmal``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from . import sha256_bytes
    from .detectors import clip_box, detect_boundary_seams, luma, normalize_regions, region_box
except ImportError:  # executed as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from proof import sha256_bytes  # type: ignore
    from proof.detectors import clip_box, detect_boundary_seams, luma, normalize_regions, region_box  # type: ignore

SCHEMA = "nirmal-proof-contact-sheet/1"
COLUMN_TITLES = ("Input", "Restored", "4x Amplified |Diff|", "ROI + Seam Overlay")
KEYFRAME_COUNT = 8
CELL_SIZE = (480, 270)  # (width, height) of one panel
DIFF_GAIN = 4
SUPPRESS_RADIUS = 3
REGION_COLORS = {"face": (255, 72, 72), "torso": (72, 160, 255)}
DEFAULT_COLOR = (255, 215, 0)
LABEL_WIDTH = 330
HEADER_HEIGHT = 44
MARGIN = 8

Box = tuple[int, int, int, int]


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Source analysis and keyframe selection
# ---------------------------------------------------------------------------

def analyze_source(
    path: Path,
    regions: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    stride: int = 4,
) -> dict[str, list[float]]:
    """Per-frame timestamps, motion (downsampled luma change) and face-area fraction."""
    pts: list[float] = []
    motion: list[float] = []
    face_area: list[float] = []
    prev: np.ndarray | None = None
    with av.open(str(path)) as container:
        for t, frame in enumerate(container.decode(video=0)):
            rgb = frame.to_ndarray(format="rgb24")
            small = luma(rgb[::stride, ::stride])
            motion.append(0.0 if prev is None else float(np.mean(np.abs(small - prev))))
            prev = small
            pts.append(float(frame.time) if frame.time is not None else float(t))
            area = 0.0
            if regions:
                h, w = rgb.shape[:2]
                for name, region in regions.items():
                    if not name.startswith("face"):
                        continue
                    box = region_box(region, t)
                    if box is None:
                        continue
                    x0, y0, x1, y1 = clip_box(box, h, w)
                    area += (x1 - x0) * (y1 - y0) / float(h * w)
            face_area.append(area)
    return {"pts": pts, "motion": motion, "face_area": face_area}


def select_keyframes(motion: Sequence[float], face_area: Sequence[float], count: int = KEYFRAME_COUNT) -> list[tuple[int, str]]:
    """Return ``count`` distinct ``(frame_index, category)`` pairs, sorted by frame index."""
    n = len(motion)
    if n < count:
        raise ValueError(f"need at least {count} frames for a contact sheet, got {n}")
    mot = np.asarray(motion, dtype=np.float64).copy()
    mot[0] = 0.0
    area = np.asarray(face_area, dtype=np.float64)
    has_face = bool(area.max() > 0.0)

    chosen: dict[int, str] = {}

    def far_enough(idx: int) -> bool:
        return all(abs(idx - other) > SUPPRESS_RADIUS for other in chosen)

    def take(candidates: Sequence[int], category: str, slots: int) -> None:
        taken = 0
        for idx in candidates:
            if taken >= slots:
                break
            idx = int(idx)
            if idx in chosen or not far_enough(idx):
                continue
            chosen[idx] = category
            taken += 1

    transition = int(np.argmax(mot))
    motion_order = [
        int(i) for i in np.argsort(-mot, kind="stable")
        if mot[int(i)] > 0.0 and abs(int(i) - transition) > SUPPRESS_RADIUS
    ]

    if has_face:
        close_order = [int(i) for i in np.argsort(-area, kind="stable") if area[i] > 0]
        full_order = [int(i) for i in np.argsort(area, kind="stable") if area[i] > 0]
        take(close_order, "close_up", 2)
        take(full_order, "full_body", 2)
    # The hardest cut and the first frame of the new shot are placed explicitly;
    # the spacing rule would otherwise reject the frame right after the cut.
    for idx in (transition, transition + 1):
        if idx < n and idx not in chosen and len(chosen) < count:
            chosen[idx] = "shot_transition"
    take(motion_order, "high_motion", 2)

    # Fill any remaining slots with evenly spaced, still-unused frames.
    fill_positions = [int(round(p)) for p in np.linspace(0, n - 1, count * 4)]
    for idx in fill_positions:
        if len(chosen) >= count:
            break
        if idx not in chosen:
            chosen[idx] = "uniform"
    if len(chosen) < count:  # pathological: take any unused frames in order
        for idx in range(n):
            if len(chosen) >= count:
                break
            chosen.setdefault(idx, "uniform")

    ordered = sorted(chosen.items())[:count]
    return [(idx, cat) for idx, cat in ordered]


# ---------------------------------------------------------------------------
# Frame decoding and panel construction
# ---------------------------------------------------------------------------

def read_frames(path: Path, indices: Sequence[int]) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """Decode the requested frame indices as RGB arrays, plus their timestamps."""
    wanted = set(int(i) for i in indices)
    found: dict[int, np.ndarray] = {}
    times: dict[int, float] = {}
    with av.open(str(path)) as container:
        for t, frame in enumerate(container.decode(video=0)):
            if t in wanted:
                found[t] = frame.to_ndarray(format="rgb24")
                times[t] = float(frame.time) if frame.time is not None else float(t)
                if len(found) == len(wanted):
                    break
    missing = sorted(wanted - set(found))
    if missing:
        raise ValueError(f"{path} has no frames at indices {missing}")
    return found, times


def _as_panel(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB").resize(CELL_SIZE, Image.Resampling.LANCZOS)


def _overlay(restored: np.ndarray, regions: Mapping[str, Mapping[str, Any]], t: int) -> tuple[Image.Image, dict[str, float]]:
    img = Image.fromarray(restored.copy(), mode="RGB")
    draw = ImageDraw.Draw(img)
    scores: dict[str, float] = {}
    font = _font(max(14, restored.shape[0] // 28))
    for name, region in regions.items():
        box = region_box(region, t)
        if box is None:
            continue
        seam = detect_boundary_seams(restored, box)
        scores[name] = float(seam["max_score"])
        x0, y0, x1, y1 = seam["box"]
        color = next((c for key, c in REGION_COLORS.items() if name.startswith(key)), DEFAULT_COLOR)
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=color, width=3)
        label = f"{name} seam={seam['max_score']:.2f}"
        flag = " FLAG" if seam["seam_detected"] else ""
        draw.text((x0 + 4, max(0, y0 - font.size - 4)), label + flag, fill=color, font=font)
    return img.resize(CELL_SIZE, Image.Resampling.LANCZOS), scores


def build_rows(
    source_path: Path,
    restored_path: Path,
    keyframes: Sequence[tuple[int, str]],
    regions: Mapping[str, Mapping[str, Any]],
) -> tuple[list[list[Image.Image]], list[dict[str, Any]]]:
    indices = [idx for idx, _ in keyframes]
    src_frames, src_times = read_frames(source_path, indices)
    out_frames, _ = read_frames(restored_path, indices)
    rows: list[list[Image.Image]] = []
    table: list[dict[str, Any]] = []
    for idx, category in keyframes:
        src = src_frames[idx]
        out = out_frames[idx]
        if src.shape != out.shape:
            raise ValueError(f"frame {idx}: source {src.shape} and restored {out.shape} differ")
        diff = np.clip(np.abs(src.astype(np.int16) - out.astype(np.int16)) * DIFF_GAIN, 0, 255).astype(np.uint8)
        overlay, seam_scores = _overlay(out, regions, idx)
        rows.append([_as_panel(src), _as_panel(out), _as_panel(diff), overlay])
        table.append({"frame_index": idx, "category": category, "pts_s": round(src_times[idx], 6), "seam_scores": seam_scores})
    return rows, table


def compose_sheet(
    rows: Sequence[Sequence[Image.Image]],
    row_labels: Sequence[str],
    column_titles: Sequence[str] = COLUMN_TITLES,
) -> Image.Image:
    """Compose labelled rows of four panels into one PNG-ready image."""
    if not rows:
        raise ValueError("contact sheet needs at least one row")
    cell_w, cell_h = CELL_SIZE
    n_cols = len(column_titles)
    if any(len(row) != n_cols for row in rows):
        raise ValueError("every row must have one panel per column title")
    width = LABEL_WIDTH + n_cols * cell_w + (n_cols + 1) * MARGIN
    height = HEADER_HEIGHT + len(rows) * (cell_h + MARGIN) + MARGIN
    sheet = Image.new("RGB", (width, height), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    title_font = _font(22)
    label_font = _font(18)
    for col, title in enumerate(column_titles):
        x = LABEL_WIDTH + MARGIN + col * (cell_w + MARGIN)
        draw.text((x + 6, 10), title, fill=(235, 235, 235), font=title_font)
    for r, (row, label) in enumerate(zip(rows, row_labels)):
        y = HEADER_HEIGHT + MARGIN + r * (cell_h + MARGIN)
        draw.text((MARGIN, y + 10), label, fill=(210, 210, 210), font=label_font)
        for col, panel in enumerate(row):
            x = LABEL_WIDTH + MARGIN + col * (cell_w + MARGIN)
            sheet.paste(panel.convert("RGB").resize(CELL_SIZE), (x, y))
    return sheet


def write_sheet(sheet: Image.Image, png_path: Path) -> dict[str, Any]:
    """Save the PNG and return ``{"sha256", "bytes", "size"}`` for its exact bytes."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(png_path, format="PNG", compress_level=6)
    data = png_path.read_bytes()
    return {"sha256": sha256_bytes(data), "bytes": len(data), "size": list(sheet.size)}


def verify_contact_sheet(png_path: Path, index: Mapping[str, Any]) -> bool:
    """True when the PNG decodes and its SHA-256 and size match the index."""
    data = Path(png_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != index.get("sha256"):
        return False
    if len(data) != index.get("bytes"):
        return False
    with Image.open(png_path) as img:
        img.verify()
    with Image.open(png_path) as img:
        return list(img.size) == list(index.get("size", []))


def render_contact_sheet(
    source_path: Path,
    restored_path: Path,
    png_path: Path,
    *,
    regions: Mapping[str, Any] | None = None,
    stride: int = 4,
) -> dict[str, Any]:
    """Render the 8-keyframe contact sheet and write its JSON index beside it.

    ``regions`` is the raw sidecar/ground-truth ``regions`` mapping; it is
    normalised here exactly once.
    """
    source_path = Path(source_path)
    restored_path = Path(restored_path)
    png_path = Path(png_path)
    normalized = normalize_regions(regions or {})
    stats = analyze_source(source_path, normalized, stride=stride)
    keyframes = select_keyframes(stats["motion"], stats["face_area"])
    rows, table = build_rows(source_path, restored_path, keyframes, normalized)
    labels = [f"#{i + 1}  f{row['frame_index']}  {row['category']}  t={row['pts_s']:.3f}s" for i, row in enumerate(table)]
    sheet = compose_sheet(rows, labels)
    written = write_sheet(sheet, png_path)
    index = {
        "schema": SCHEMA,
        "png": png_path.name,
        "sha256": written["sha256"],
        "bytes": written["bytes"],
        "size": written["size"],
        "columns": list(COLUMN_TITLES),
        "source": str(source_path),
        "restored": str(restored_path),
        "keyframes": table,
        "keyframe_count": len(table),
    }
    index_path = png_path.with_name(png_path.stem + ".index.json")
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    index["index_path"] = str(index_path)
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render the 8-keyframe proof contact sheet.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--restored", type=Path, required=True)
    parser.add_argument("--png", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, default=None, help="JSON with a 'regions' mapping for ROI overlays")
    args = parser.parse_args(argv)
    regions: dict[str, Any] = {}
    if args.sidecar is not None:
        regions = json.loads(args.sidecar.read_text(encoding="utf-8")).get("regions", {})
    index = render_contact_sheet(args.source, args.restored, args.png, regions=regions)
    print(json.dumps({"png": str(args.png), "sha256": index["sha256"], "keyframes": index["keyframes"]}, indent=2))
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
