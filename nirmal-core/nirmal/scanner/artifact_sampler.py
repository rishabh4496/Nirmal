"""Deterministic, sparse visual sampling for restoration artifact previews.

The sampler uses the same CPU scanner primitives as the production detector,
then adds local frequency and structure-tensor checks to separate common blur
classes. Sampling seeks near one random frame in each duration stratum; it does
not decode an entire video to build a preview.
"""

from __future__ import annotations

import base64
import math
import random
import struct
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .types import Box


ARTIFACT_TYPE_CATALOG: dict[str, dict[str, Any]] = {
    "mosaic_fine": {
        "id": "mosaic_fine",
        "label": "Fine Pixelation Mosaic",
        "description": "Small pixel blocks with a detected grid size of 8 pixels or less.",
        "category": "mosaic",
        "default_selected": True,
        "span_kind": "mosaic_ltx",
    },
    "mosaic_coarse": {
        "id": "mosaic_coarse",
        "label": "Coarse Block Mosaic",
        "description": "Large pixel blocks with a detected grid size greater than 8 pixels.",
        "category": "mosaic",
        "default_selected": True,
        "span_kind": "mosaic_ltx",
    },
    "face_mosaic": {
        "id": "face_mosaic",
        "label": "Face Pixelation / Mosaic",
        "description": "A pixelated or block-mosaic region that overlaps a detected face.",
        "category": "face",
        "default_selected": True,
        "span_kind": "face_mosaic",
    },
    "prior_demosaic_smear": {
        "id": "prior_demosaic_smear",
        "label": "Prior-Demosaic / Smeared Patch",
        "description": "A localized patch whose detail is markedly lower than its textured surroundings.",
        "category": "blur",
        "default_selected": True,
        "span_kind": "prior_demosaic_rescue",
    },
    "localized_censor_blur": {
        "id": "localized_censor_blur",
        "label": "Localized Gaussian / Soft Censor Blur",
        "description": "A bounded soft-focus region with a sharp transition from surrounding detail.",
        "category": "blur",
        "default_selected": True,
        "span_kind": "localized_blur",
    },
    "face_blur": {
        "id": "face_blur",
        "label": "Blurred / Censored Face (Non-Mosaic)",
        "description": "A blurred region that overlaps a detected face and has no mosaic grid.",
        "category": "face",
        "default_selected": True,
        "span_kind": "face_mosaic",
    },
    "motion_blur": {
        "id": "motion_blur",
        "label": "Directional Motion Blur",
        "description": "A blurred patch with coherent directional edges in its structure tensor.",
        "category": "blur",
        "default_selected": True,
        "span_kind": "localized_blur",
    },
    "frosted_glass_blur": {
        "id": "frosted_glass_blur",
        "label": "Frosted-Glass / Scatter Blur",
        "description": "A low-detail patch with reduced mid/high radial frequency energy and low anisotropy.",
        "category": "blur",
        "default_selected": True,
        "span_kind": "localized_blur",
    },
    "censor_bar": {
        "id": "censor_bar",
        "label": "Solid / Flat Censor Bar or Band",
        "description": "A flat, sharply bounded opaque band or rectangle covering image content.",
        "category": "censor",
        "default_selected": True,
        "span_kind": "mosaic_ltx",
    },
    "codec_blocking": {
        "id": "codec_blocking",
        "label": "Compression Macroblocking",
        "description": "Low-amplitude global 8- or 16-pixel lattice evidence, shown for information only.",
        "category": "informational",
        "default_selected": False,
        "span_kind": None,
    },
}

_COLORS: dict[str, tuple[int, int, int]] = {
    "mosaic_fine": (0, 230, 255),
    "mosaic_coarse": (255, 160, 0),
    "face_mosaic": (255, 50, 180),
    "prior_demosaic_smear": (170, 75, 255),
    "localized_censor_blur": (255, 60, 60),
    "face_blur": (255, 80, 210),
    "motion_blur": (60, 220, 90),
    "frosted_glass_blur": (40, 180, 255),
    "censor_bar": (255, 220, 0),
    "codec_blocking": (180, 180, 180),
}


def _numpy_module():
    """Import NumPy only when a pixel operation is requested."""

    import numpy as np

    return np


def allowed_span_kinds_for_artifacts(
    selected_artifact_types: Sequence[str] | None,
) -> frozenset[str] | None:
    """Map UI artifact selections to persisted scanner span kinds.

    ``None`` intentionally means all known types for backward compatibility.
    An empty sequence means no restoration artifact kinds are enabled.
    """

    if selected_artifact_types is None:
        return None
    allowed: set[str] = set()
    for artifact_type in selected_artifact_types:
        if not isinstance(artifact_type, str) or artifact_type not in ARTIFACT_TYPE_CATALOG:
            raise ValueError(f"unknown artifact type: {artifact_type!r}")
        span_kind = ARTIFACT_TYPE_CATALOG[artifact_type]["span_kind"]
        if span_kind is not None:
            allowed.add(str(span_kind))
    return frozenset(allowed)


def _artifact_types_by_span_kind() -> dict[str, frozenset[str]]:
    grouped: dict[str, set[str]] = {}
    for artifact_type, metadata in ARTIFACT_TYPE_CATALOG.items():
        span_kind = metadata["span_kind"]
        if span_kind is not None:
            grouped.setdefault(str(span_kind), set()).add(artifact_type)
    return {span_kind: frozenset(artifact_types) for span_kind, artifact_types in grouped.items()}


def selection_needs_exact_subtype_filtering(
    selected_artifact_types: Sequence[str] | None,
) -> bool:
    """Whether selection omits a subtype that shares an enabled span kind."""

    if selected_artifact_types is None:
        return False
    allowed_span_kinds_for_artifacts(selected_artifact_types)
    selected = frozenset(selected_artifact_types)
    grouped = _artifact_types_by_span_kind()
    for span_kind, all_types in grouped.items():
        selected_for_kind = frozenset(
            artifact_type
            for artifact_type in selected
            if ARTIFACT_TYPE_CATALOG[artifact_type]["span_kind"] == span_kind
        )
        if selected_for_kind and selected_for_kind != all_types:
            return True
    return False


def filter_detections_by_artifact_selection(
    detections: Sequence[Any],
    image: Any,
    selected_artifact_types: Sequence[str] | None,
) -> tuple[tuple[Any, ...], int]:
    """Apply exact artifact selection to frame detections.

    The common ``None`` and full-subtype selections take a cheap span-kind
    path. Pixel classification runs only for kinds whose subtype selection is
    partial.
    """

    if selected_artifact_types is None:
        return tuple(detections), 0
    allowed_kinds = allowed_span_kinds_for_artifacts(selected_artifact_types)
    selected = frozenset(selected_artifact_types)
    grouped = _artifact_types_by_span_kind()
    selected_by_kind = {
        span_kind: frozenset(
            artifact_type
            for artifact_type in selected
            if ARTIFACT_TYPE_CATALOG[artifact_type]["span_kind"] == span_kind
        )
        for span_kind in grouped
    }

    # Avoid materializing or copying pixel data for the all-subtypes case.
    partial_kinds = {
        span_kind
        for span_kind, chosen in selected_by_kind.items()
        if chosen and chosen != grouped[span_kind]
    }
    if not partial_kinds:
        retained = tuple(
            item
            for item in detections
            if str(getattr(getattr(item, "kind", ""), "value", getattr(item, "kind", ""))) in (allowed_kinds or ())
        )
        return retained, len(detections) - len(retained)

    cpu_image = image
    if getattr(getattr(image, "device", None), "type", None) == "cuda":
        cpu_image = image.detach().cpu().numpy()

    retained_items: list[Any] = []
    filtered_count = 0
    for item in detections:
        kind = str(getattr(getattr(item, "kind", ""), "value", getattr(item, "kind", "")))
        if allowed_kinds is None or kind not in allowed_kinds:
            filtered_count += 1
            continue
        if kind not in partial_kinds:
            retained_items.append(item)
            continue
        artifact_type = classify_candidate_artifact_type(
            kind,
            image=cpu_image,
            box=getattr(item, "box", None),
        )
        if artifact_type in selected_by_kind[kind]:
            retained_items.append(item)
        else:
            filtered_count += 1
    return tuple(retained_items), filtered_count


def classify_candidate_artifact_type(
    candidate_kind: Any,
    *,
    image: Any | None = None,
    box: Box | Sequence[float] | None = None,
    block_w: int | None = None,
    block_h: int | None = None,
    face_boxes: Sequence[Box] = (),
    prior_demosaic: bool | None = None,
    motion_blur: bool | None = None,
    frosted_glass_blur: bool | None = None,
) -> str | None:
    """Classify a persisted candidate kind into one user-facing artifact ID.

    Optional precomputed flags let callers reuse expensive local image checks.
    When image is supplied, the same deterministic helpers used by sampling are
    run here, so scanner and preview decisions share a single classifier.
    """

    raw_kind = getattr(candidate_kind, "value", candidate_kind)
    raw_kind = getattr(raw_kind, "kind", raw_kind)
    raw_kind = getattr(raw_kind, "value", raw_kind)
    kind = str(raw_kind)
    if kind in ARTIFACT_TYPE_CATALOG:
        return kind

    candidate_box: Box | None
    if box is None:
        candidate_box = getattr(candidate_kind, "box", None)
    elif isinstance(box, Box):
        candidate_box = box
    else:
        try:
            x0, y0, x1, y1 = (float(value) for value in box)
            candidate_box = Box(x0, y0, x1, y1)
        except (TypeError, ValueError):
            candidate_box = None

    if kind == "face_mosaic":
        return "face_mosaic"
    if kind == "prior_demosaic_rescue":
        return "prior_demosaic_smear"
    if kind == "mosaic_ltx":
        if candidate_box is not None and any(_overlap_fraction(candidate_box, face) >= 0.15 for face in face_boxes):
            return "face_mosaic"
        # A detector-supplied fundamental pitch is measured from the localized
        # lattice itself. Keep that classification ahead of the flat-band
        # heuristic, which can otherwise mistake a coarse mosaic partly covered
        # by an opaque bar for the bar alone.
        if block_w is not None and block_h is not None:
            return "mosaic_coarse" if max(block_w, block_h) > 8 else "mosaic_fine"
        if image is not None and candidate_box is not None and _is_flat_censor_candidate(image, candidate_box):
            return "censor_bar"
        block_w, block_h = _estimate_grid_size(image, candidate_box)
        if block_w is None or block_h is None:
            return "mosaic_fine"
        return "mosaic_coarse" if max(block_w, block_h) > 8 else "mosaic_fine"
    if kind != "localized_blur":
        return None

    if candidate_box is not None and any(_overlap_fraction(candidate_box, face) >= 0.10 for face in face_boxes):
        return "face_blur"
    if image is not None and candidate_box is not None:
        if prior_demosaic is None:
            try:
                from .frequency import assess_prior_demosaic

                prior_demosaic = assess_prior_demosaic(image, candidate_box) is not None
            except (ImportError, ValueError):
                prior_demosaic = False
        if motion_blur is None:
            motion_blur = _is_directional_motion_blur(image, candidate_box)
        if frosted_glass_blur is None:
            frosted_glass_blur = _is_frosted_glass_blur(image, candidate_box)
    if prior_demosaic and (
        image is None
        or candidate_box is None
        or _has_demosaic_smear_signature(image, candidate_box)
    ):
        return "prior_demosaic_smear"
    if motion_blur:
        return "motion_blur"
    if frosted_glass_blur:
        return "frosted_glass_blur"
    return "localized_censor_blur"


def _overlap_fraction(inner: Box, outer: Box) -> float:
    x0, y0 = max(inner.x0, outer.x0), max(inner.y0, outer.y0)
    x1, y1 = min(inner.x1, outer.x1), min(inner.y1, outer.y1)
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return area / min(inner.area, outer.area) if min(inner.area, outer.area) > 0 else 0.0


def _clip_box(box: Box, width: int, height: int) -> tuple[int, int, int, int] | None:
    try:
        clipped = box.clamped(width, height)
    except ValueError:
        return None
    x0, y0, x1, y1 = (int(math.floor(clipped.x0)), int(math.floor(clipped.y0)), int(math.ceil(clipped.x1)), int(math.ceil(clipped.y1)))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _gray(image: Any) -> Any:
    np = _numpy_module()
    pixels = np.asarray(image, dtype=np.float32)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("image must be an RGB H x W x 3 array")
    return pixels[..., 0] * 0.299 + pixels[..., 1] * 0.587 + pixels[..., 2] * 0.114


def _estimate_grid_size(image: Any | None, box: Box | None) -> tuple[int | None, int | None]:
    if image is None or box is None:
        return None, None
    np = _numpy_module()
    pixels = np.asarray(image)
    bounds = _clip_box(box, pixels.shape[1], pixels.shape[0])
    if bounds is None:
        return None, None
    x0, y0, x1, y1 = bounds
    patch = _gray(pixels[y0:y1, x0:x1])
    if min(patch.shape) < 20:
        return None, None
    gx = np.abs(np.diff(patch, axis=1))
    gy = np.abs(np.diff(patch, axis=0))

    def choose_period(gradient: Any, axis: int) -> int | None:
        signal = np.mean(gradient, axis=0 if axis == 1 else 1)[1:-1]
        if signal.size < 9:
            return None
        candidates: list[tuple[float, int]] = []
        for period in range(3, min(64, signal.size // 3) + 1):
            best_score = 0.0
            for phase in range(period):
                selected = signal[phase::period]
                if selected.size < 3:
                    continue
                mask = np.ones(signal.size, dtype=bool)
                mask[phase::period] = False
                other = signal[mask]
                if other.size == 0:
                    continue
                peak = float(np.mean(selected))
                background = float(np.mean(other))
                consistency = max(0.0, 1.0 - float(np.std(selected)) / max(peak, 1e-5))
                contrast = peak / max(background, 1e-3)
                score = contrast * consistency
                if peak >= 0.5 and contrast >= 2.0 and consistency >= 0.35:
                    best_score = max(best_score, score)
            if best_score:
                candidates.append((best_score, period))
        # The smallest supported period is the grid's fundamental. Larger
        # multiples also align with every boundary and would overstate blocks.
        return min(candidates, key=lambda item: item[1])[1] if candidates else None

    return choose_period(gx, 1), choose_period(gy, 0)


def _has_local_mosaic_residual(image: Any, box: Box) -> bool:
    """Check for a repeated low-amplitude block lattice inside a soft patch."""

    np = _numpy_module()
    pixels = np.asarray(image)
    bounds = _clip_box(box, pixels.shape[1], pixels.shape[0])
    if bounds is None:
        return False
    x0, y0, x1, y1 = bounds
    patch = _gray(pixels[y0:y1, x0:x1])
    if min(patch.shape) < 30:
        return False
    for gradient, axis in ((np.abs(np.diff(patch, axis=1)), 1), (np.abs(np.diff(patch, axis=0)), 0)):
        length = gradient.shape[axis]
        baseline = float(np.mean(gradient))
        if baseline < 0.6:
            continue
        best_ratio = 0.0
        best_lines = 0
        for period in range(3, min(25, length // 3 + 1)):
            for phase in range(period):
                indices = np.arange(phase, length, period)
                if indices.size < 3:
                    continue
                aligned_energy = float(np.mean(gradient.take(indices, axis=axis)))
                ratio = aligned_energy / max(baseline, 1e-5)
                if ratio > best_ratio:
                    best_ratio, best_lines = ratio, int(indices.size)
        if best_ratio >= 1.22 and best_lines >= 4:
            return True
    return False


def _has_demosaic_smear_signature(image: Any, box: Box) -> bool:
    if _has_local_mosaic_residual(image, box):
        return True
    np = _numpy_module()
    pixels = np.asarray(image)
    bounds = _clip_box(box, pixels.shape[1], pixels.shape[0])
    if bounds is None:
        return False
    x0, y0, x1, y1 = bounds
    _low, mid, high, anisotropy = _radial_profile(_gray(pixels[y0:y1, x0:x1]))
    # Resampling smear often leaves axis-biased interpolation remnants even
    # after its visible grid has disappeared. Isotropic Gaussian blur does not.
    return anisotropy >= 0.68 and mid + high <= 0.12


def _structure_tensor_coherence(gray: Any) -> tuple[float, float]:
    np = _numpy_module()
    if min(gray.shape) < 12:
        return 0.0, 0.0
    gx = np.diff(gray, axis=1, prepend=gray[:, :1])
    gy = np.diff(gray, axis=0, prepend=gray[:1, :])
    tensor_xx = float(np.mean(gx * gx, dtype=np.float64))
    tensor_yy = float(np.mean(gy * gy, dtype=np.float64))
    tensor_xy = float(np.mean(gx * gy, dtype=np.float64))
    trace = tensor_xx + tensor_yy
    if trace <= 1e-8:
        return 0.0, 0.0
    delta = math.sqrt(max(0.0, (tensor_xx - tensor_yy) ** 2 + 4.0 * tensor_xy * tensor_xy))
    return min(1.0, max(0.0, delta / trace)), math.sqrt(trace)


def _is_directional_motion_blur(image: Any, box: Box) -> bool:
    np = _numpy_module()
    pixels = np.asarray(image)
    bounds = _clip_box(box, pixels.shape[1], pixels.shape[0])
    if bounds is None:
        return False
    x0, y0, x1, y1 = bounds
    coherence, energy = _structure_tensor_coherence(_gray(pixels[y0:y1, x0:x1]))
    return coherence >= 0.38 and energy >= 3.0


def _radial_profile(gray: Any) -> tuple[float, float, float, float]:
    np = _numpy_module()
    if min(gray.shape) < 16:
        return 0.0, 0.0, 0.0, 1.0
    patch = gray.astype(np.float64, copy=False)
    patch = patch - float(np.mean(patch))
    window = np.outer(np.hanning(patch.shape[0]), np.hanning(patch.shape[1]))
    spectrum = np.fft.fftshift(np.fft.fft2(patch * window))
    power = np.square(np.abs(spectrum), dtype=np.float64)
    yy, xx = np.indices(power.shape)
    cy, cx = (power.shape[0] - 1) / 2.0, (power.shape[1] - 1) / 2.0
    radius = np.sqrt(((yy - cy) / max(1.0, power.shape[0])) ** 2 + ((xx - cx) / max(1.0, power.shape[1])) ** 2)
    low = power[radius < 0.08]
    mid = power[(radius >= 0.08) & (radius < 0.22)]
    high = power[radius >= 0.22]
    total = float(power[radius >= 0.03].sum(dtype=np.float64))
    if total <= 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    angular = np.arctan2(yy - cy, xx - cx)
    annulus = (radius >= 0.05) & (radius < 0.42)
    sector_energy = np.asarray([
        float(power[annulus & (angular >= -math.pi + i * math.tau / 12) & (angular < -math.pi + (i + 1) * math.tau / 12)].sum())
        for i in range(12)
    ])
    anisotropy = float(np.std(sector_energy) / max(float(np.mean(sector_energy)), 1e-12))
    return float(low.sum()) / total, float(mid.sum()) / total, float(high.sum()) / total, anisotropy


def _is_frosted_glass_blur(image: Any, box: Box) -> bool:
    np = _numpy_module()
    pixels = np.asarray(image)
    bounds = _clip_box(box, pixels.shape[1], pixels.shape[0])
    if bounds is None:
        return False
    x0, y0, x1, y1 = bounds
    gray = _gray(pixels)
    patch = gray[y0:y1, x0:x1]
    if min(patch.shape) < 24:
        return False
    pad_x, pad_y = max(12, (x1 - x0) // 3), max(12, (y1 - y0) // 3)
    ox0, oy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    ox1, oy1 = min(gray.shape[1], x1 + pad_x), min(gray.shape[0], y1 + pad_y)
    outer = gray[oy0:oy1, ox0:ox1]
    ring_mask = np.ones(outer.shape, dtype=bool)
    ring_mask[y0 - oy0:y1 - oy0, x0 - ox0:x1 - ox0] = False
    if min(outer.shape) < 24 or not ring_mask.any():
        return False
    # Approximate the surrounding spectrum from the rectangular ring's valid
    # pixels while keeping its shape stable for the FFT comparison.
    ring = np.where(ring_mask, outer, float(np.mean(outer[ring_mask])))
    _, mid, high, anisotropy = _radial_profile(patch)
    _, ref_mid, ref_high, _ = _radial_profile(ring)
    candidate_detail = mid + high
    reference_detail = ref_mid + ref_high
    return (
        reference_detail >= 0.10
        and candidate_detail <= reference_detail * 0.68
        and anisotropy <= 0.62
    )


def _has_codec_lattice(image: Any) -> bool:
    np = _numpy_module()
    gray = _gray(image)
    height, width = gray.shape
    if min(height, width) < 48:
        return False
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    evidence = 0
    for gradient, axis in ((gx, 1), (gy, 0)):
        length = gradient.shape[axis]
        base = float(np.mean(gradient))
        if base < 0.7 or base > 34.0:
            continue
        for period in (8, 16):
            for phase in range(period):
                line_indices = np.arange(phase, length, period)
                if line_indices.size < 3:
                    continue
                line_energy = float(np.mean(gradient.take(line_indices, axis=axis)))
                if 1.16 <= line_energy / max(base, 1e-5) <= 2.8 and line_energy <= 24.0:
                    evidence += 1
                    break
            if evidence >= 2:
                return True
    return False


def _flat_censor_bands(image: Any) -> list[tuple[Box, float]]:
    """Find flat opaque bands with rectangular edges, independent of face boxes."""

    np = _numpy_module()
    try:
        from scipy import ndimage
    except ImportError:
        return []
    gray = _gray(image)
    height, width = gray.shape
    if min(height, width) < 32:
        return []
    mean = ndimage.uniform_filter(gray, size=5, mode="nearest")
    variance = ndimage.uniform_filter(gray * gray, size=5, mode="nearest") - mean * mean
    flat = variance < 2.5
    flat[:3, :] = flat[-3:, :] = False
    flat[:, :3] = flat[:, -3:] = False
    labels, _component_count = ndimage.label(ndimage.binary_opening(flat, structure=np.ones((3, 3), dtype=bool)))
    minimum_area = max(2400.0, width * height * 0.008)
    maximum_area = width * height * 0.25
    found: list[tuple[Box, float]] = []
    for label_index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        x0, x1 = int(x_slice.start), int(x_slice.stop)
        y0, y1 = int(y_slice.start), int(y_slice.stop)
        box_width, box_height = x1 - x0, y1 - y0
        area = box_width * box_height
        aspect = max(box_width / max(1, box_height), box_height / max(1, box_width))
        if not minimum_area <= area <= maximum_area or aspect < 2.4:
            continue
        if float(np.mean(labels[y0:y1, x0:x1] == label_index)) < 0.76:
            continue
        margin = max(3, min(10, min(box_width, box_height) // 5))
        outer_x0, outer_y0 = max(0, x0 - margin), max(0, y0 - margin)
        outer_x1, outer_y1 = min(width, x1 + margin), min(height, y1 + margin)
        outer = gray[outer_y0:outer_y1, outer_x0:outer_x1]
        ring = np.ones(outer.shape, dtype=bool)
        ring[y0 - outer_y0:y1 - outer_y0, x0 - outer_x0:x1 - outer_x0] = False
        inside_level = float(np.median(gray[y0:y1, x0:x1]))
        outside_level = float(np.median(outer[ring])) if ring.any() else inside_level
        edge_contrast = abs(inside_level - outside_level)
        if edge_contrast < 20.0:
            continue
        confidence = float(np.clip((edge_contrast - 20.0) / 100.0, 0.45, 1.0))
        found.append((Box(float(x0), float(y0), float(x1), float(y1)), confidence))
    return found


def _is_flat_censor_candidate(image: Any, box: Box) -> bool:
    np = _numpy_module()
    pixels = np.asarray(image)
    height, width = pixels.shape[:2]
    bounds = _clip_box(box, width, height)
    if bounds is None:
        return False
    x0, y0, x1, y1 = bounds
    box_width, box_height = x1 - x0, y1 - y0
    area = box_width * box_height
    minimum_area = max(2400.0, width * height * 0.008)
    aspect = max(box_width / max(1, box_height), box_height / max(1, box_width))
    if area < minimum_area or aspect < 2.4:
        return False
    gray = _gray(pixels)
    patch = gray[y0:y1, x0:x1]
    if float(np.var(patch)) >= 2.5:
        return False
    margin = max(3, min(10, min(box_width, box_height) // 5))
    outer_x0, outer_y0 = max(0, x0 - margin), max(0, y0 - margin)
    outer_x1, outer_y1 = min(width, x1 + margin), min(height, y1 + margin)
    outer = gray[outer_y0:outer_y1, outer_x0:outer_x1]
    ring = np.ones(outer.shape, dtype=bool)
    ring[y0 - outer_y0:y1 - outer_y0, x0 - outer_x0:x1 - outer_x0] = False
    return bool(ring.any() and abs(float(np.median(patch)) - float(np.median(outer[ring]))) >= 20.0)


def _draw_box(image: Any, box: Box, color: tuple[int, int, int], thickness: int = 3) -> Any:
    height, width = image.shape[:2]
    bounds = _clip_box(box, width, height)
    if bounds is None:
        return image
    x0, y0, x1, y1 = bounds
    for offset in range(max(1, thickness)):
        left, top = max(0, x0 + offset), max(0, y0 + offset)
        right, bottom = min(width, x1 - offset), min(height, y1 - offset)
        if right <= left or bottom <= top:
            break
        image[top:min(top + 1, bottom), left:right] = color
        image[max(top, bottom - 1):bottom, left:right] = color
        image[top:bottom, left:min(left + 1, right)] = color
        image[top:bottom, max(left, right - 1):right] = color
    return image


def _png_data_url(pixels: Any) -> str:
    np = _numpy_module()
    height, width = pixels.shape[:2]
    raw = b"".join(b"\x00" + np.ascontiguousarray(pixels[row], dtype=np.uint8).tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    payload = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, level=3))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(payload).decode("ascii")


def _crop_data_url(image: Any, box: Box, artifact_type: str) -> str:
    np = _numpy_module()
    height, width = image.shape[:2]
    bounds = _clip_box(box, width, height)
    if bounds is None:
        raise ValueError("artifact box does not intersect its sampled frame")
    x0, y0, x1, y1 = bounds
    pad_x = max(8, min(48, int((x1 - x0) * 0.18)))
    pad_y = max(8, min(48, int((y1 - y0) * 0.18)))
    crop_x0, crop_y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    crop_x1, crop_y1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
    crop = np.ascontiguousarray(image[crop_y0:crop_y1, crop_x0:crop_x1], dtype=np.uint8).copy()
    relative_box = Box(x0 - crop_x0, y0 - crop_y0, x1 - crop_x0, y1 - crop_y0)
    return _png_data_url(_draw_box(crop, relative_box, _COLORS[artifact_type]))


def _stratified_indices(frame_count: int, num_samples: int, seed: int) -> list[int]:
    count = min(max(1, int(num_samples)), max(1, int(frame_count)), 24)
    rng = random.Random(seed)
    indices: list[int] = []
    for stratum in range(count):
        start = (stratum * frame_count) // count
        stop = ((stratum + 1) * frame_count) // count
        stop = max(start + 1, stop)
        indices.append(rng.randrange(start, min(frame_count, stop)))
    return indices


def _frame_seconds(frame: Any, stream: Any) -> float | None:
    if frame.pts is None or stream.time_base is None:
        return None
    return float((frame.pts - int(stream.start_time or 0)) * stream.time_base)


def _fps(stream: Any) -> float | None:
    rate = stream.average_rate or stream.guessed_rate or stream.base_rate
    if rate is None or not getattr(rate, "denominator", 0):
        return None
    value = float(rate)
    return value if math.isfinite(value) and value > 0 else None


def _seek_sample_frames(
    path: Path,
    sample_indices: Sequence[int],
    fps: float | None,
    duration: float,
    frame_count: int,
) -> list[tuple[int, float, Any]]:
    import av

    samples: list[tuple[int, float, Any]] = []
    with av.open(str(path), mode="r") as container:
        stream = next(iter(container.streams.video), None)
        if stream is None:
            raise ValueError("The source file does not contain a video stream.")
        if stream.time_base is None:
            raise LookupError("video stream has no seekable timestamp time base")
        for requested_index in sample_indices:
            target_seconds = (
                requested_index / fps
                if fps
                else duration * requested_index / max(1, frame_count)
            )
            target_pts = int(stream.start_time or 0) + int(target_seconds / float(stream.time_base))
            try:
                container.seek(max(0, target_pts), stream=stream, backward=True, any_frame=False)
            except Exception as exc:
                raise LookupError("video container does not support timestamp seeking") from exc
            before: tuple[Any, float] | None = None
            chosen: tuple[Any, float] | None = None
            for frame in container.decode(stream):
                seconds = _frame_seconds(frame, stream)
                if seconds is None:
                    raise LookupError("decoded frame has no presentation timestamp")
                if seconds >= target_seconds:
                    after = (frame, seconds)
                    chosen = after if before is None or abs(after[1] - target_seconds) < abs(before[1] - target_seconds) else before
                    break
                before = (frame, seconds)
            if chosen is None:
                chosen = before
            if chosen is None:
                continue
            frame, seconds = chosen
            samples.append((requested_index, seconds, frame.to_ndarray(format="rgb24")))
    if not samples:
        raise LookupError("timestamp seeks returned no decodable frames")
    return samples


def _linear_fallback_frames(path: Path, sample_indices: Sequence[int]) -> list[tuple[int, float, Any]]:
    """Fallback for containers that lack usable timestamp seeking."""

    import av

    wanted = set(sample_indices)
    samples: list[tuple[int, float, Any]] = []
    with av.open(str(path), mode="r") as container:
        stream = next(iter(container.streams.video), None)
        if stream is None:
            raise ValueError("The source file does not contain a video stream.")
        for frame_index, frame in enumerate(container.decode(stream)):
            if frame_index in wanted:
                seconds = _frame_seconds(frame, stream)
                samples.append((frame_index, float(seconds or 0.0), frame.to_ndarray(format="rgb24")))
                if len(samples) == len(wanted):
                    break
    if not samples:
        raise ValueError("No video frames could be decoded from the source file.")
    return samples


def _detect_frame(image: Any, face_router: Any) -> list[tuple[str, Box, float]]:
    from .frequency import assess_prior_demosaic
    from .multi_pattern import detect_localized_blur, detect_mosaic_blocks

    height, width = image.shape[:2]
    mosaic_candidates = detect_mosaic_blocks(image, min_area_percent=0.15)
    try:
        face_boxes = tuple(face_router.detect_faces(image))
    except Exception:
        face_boxes = ()
    detections: list[tuple[str, Box, float]] = []
    face_mosaic_boxes: list[Box] = []
    for candidate in mosaic_candidates:
        artifact_type = classify_candidate_artifact_type(
            "mosaic_ltx",
            image=image,
            box=candidate.box,
            block_w=candidate.block_w,
            block_h=candidate.block_h,
            face_boxes=face_boxes,
        )
        if artifact_type is None:
            continue
        detections.append((artifact_type, candidate.box, float(candidate.confidence)))
        if artifact_type == "face_mosaic":
            face_mosaic_boxes.append(candidate.box)

    # A broad, image-relative flat-band search complements face-conditioned
    # detection so synthetic title bars and opaque censor strips are visible.
    try:
        from nirmal.restore.mosaic_recover import find_flat_censors

        flat_censors = find_flat_censors(
            image,
            [(0, 0, width, height)],
        )
    except (ImportError, ValueError, RuntimeError):
        flat_censors = []
    for x0, y0, x1, y1 in flat_censors:
        box = Box(float(x0), float(y0), float(x1), float(y1))
        box_width, box_height = x1 - x0, y1 - y0
        if max(box_width / max(1, box_height), box_height / max(1, box_width)) < 2.4:
            continue
        detections.append(("censor_bar", box, 0.90))
    for box, confidence in _flat_censor_bands(image):
        detections.append(("censor_bar", box, confidence))

    blur_candidates = detect_localized_blur(
        image,
        exclude_boxes=tuple(face_mosaic_boxes),
        min_area_percent=0.5,
    )
    for candidate in blur_candidates:
        prior_evidence = assess_prior_demosaic(image, candidate.box)
        artifact_type = classify_candidate_artifact_type(
            "localized_blur",
            image=image,
            box=candidate.box,
            face_boxes=face_boxes,
            prior_demosaic=prior_evidence is not None,
        )
        # The generic class remains visible alongside a more specific subtype;
        # this keeps soft censor blur selectable when the same region also has
        # scene-relative frequency-collapse evidence.
        detections.append(("localized_censor_blur", candidate.box, float(candidate.confidence)))
        if artifact_type not in {None, "localized_censor_blur"}:
            detections.append((artifact_type, candidate.box, float(candidate.confidence)))

    if _has_codec_lattice(image):
        detections.append(("codec_blocking", Box(0.0, 0.0, float(width), float(height)), 0.35))

    deduped: list[tuple[str, Box, float]] = []
    for item in sorted(detections, key=lambda candidate: (-candidate[2], candidate[0], candidate[1].y0, candidate[1].x0)):
        if any(item[0] == prior[0] and _overlap_fraction(item[1], prior[1]) >= 0.72 for prior in deduped):
            continue
        deduped.append(item)
    return deduped


def _load_face_router() -> Any:
    try:
        from .multi_pattern import YuNetFaceRouter

        return YuNetFaceRouter()
    except Exception:
        return type("NoFaceRouter", (), {"detect_faces": lambda self, *_args, **_kwargs: ()})()


def _decode_frame_by_index(path: Path, frame_index: int) -> Any:
    """Seek backward to a keyframe, then decode only up to the requested frame time."""

    import av

    if type(frame_index) is not int or frame_index < 0:
        raise ValueError("frame_index must be a non-negative integer")
    try:
        with av.open(str(path), mode="r") as container:
            stream = next(iter(container.streams.video), None)
            if stream is None:
                raise ValueError("The source file does not contain a video stream.")
            if stream.time_base is None:
                raise ValueError("The source video does not expose a seekable timestamp time base.")
            fps = _fps(stream)
            frame_count = int(stream.frames) if stream.frames and stream.frames > 0 else None
            duration = (
                float(stream.duration * stream.time_base)
                if stream.duration is not None and stream.time_base is not None
                else None
            )
            if frame_count is None and fps and duration and duration > 0:
                frame_count = max(1, int(round(duration * fps)))
            if frame_count is not None and frame_index >= frame_count:
                raise IndexError("frame_index is outside the video frame range.")
            if fps:
                target_seconds = frame_index / fps
            elif duration and frame_count:
                target_seconds = duration * frame_index / frame_count
            else:
                raise ValueError("The source video has no usable frame timing for a keyframe seek.")

            start_time = int(stream.start_time or 0)
            target_pts = start_time + int(target_seconds / float(stream.time_base))
            try:
                container.seek(max(0, target_pts), stream=stream, backward=True, any_frame=False)
            except Exception as exc:
                raise ValueError("The source video does not support keyframe seeking.") from exc

            before: tuple[Any, float] | None = None
            chosen: Any | None = None
            for frame in container.decode(stream):
                seconds = _frame_seconds(frame, stream)
                if seconds is None:
                    continue
                if seconds >= target_seconds:
                    if before is None or abs(seconds - target_seconds) < abs(before[1] - target_seconds):
                        chosen = frame
                    else:
                        chosen = before[0]
                    break
                before = (frame, seconds)
            if chosen is None and before is not None:
                chosen = before[0]
            if chosen is None:
                raise IndexError("frame_index is outside the video frame range.")
            np = _numpy_module()
            return np.ascontiguousarray(chosen.to_ndarray(format="rgb24"), dtype=np.uint8)
    except (IndexError, ValueError):
        raise
    except Exception as exc:
        raise ValueError(f"The requested video frame could not be decoded ({type(exc).__name__}).") from exc


def _point_candidate(
    candidates: Sequence[tuple[str, Box, float]],
    x_px: int,
    y_px: int,
    width: int,
    height: int,
) -> tuple[str, Box, float] | None:
    matches: list[tuple[tuple[int, int, float, float], tuple[str, Box, float]]] = []
    generic_types = {"localized_censor_blur"}
    for artifact_type, box, confidence in candidates:
        metadata = ARTIFACT_TYPE_CATALOG.get(artifact_type)
        if metadata is None or metadata["span_kind"] is None:
            continue
        bounds = _clip_box(box, width, height)
        if bounds is None:
            continue
        x0, y0, x1, y1 = bounds
        inside = x0 <= x_px < x1 and y0 <= y_px < y1
        pad = max(8.0, min(32.0, max(x1 - x0, y1 - y0) * 0.08))
        if not (x0 - pad <= x_px <= x1 + pad and y0 - pad <= y_px <= y1 + pad):
            continue
        dx = max(float(x0 - x_px), 0.0, float(x_px - x1))
        dy = max(float(y0 - y_px), 0.0, float(y_px - y1))
        rank = (0 if inside else 1, 1 if artifact_type in generic_types else 0, math.hypot(dx, dy), -confidence)
        matches.append((rank, (artifact_type, box, confidence)))
    return min(matches, key=lambda item: item[0])[1] if matches else None


def _point_roi_bounds(x_px: int, y_px: int, width: int, height: int) -> tuple[int, int, int, int]:
    roi_width = min(width, max(128, min(512, int(round(width * 0.35)))))
    roi_height = min(height, max(128, min(512, int(round(height * 0.45)))))
    x0 = min(max(0, x_px - roi_width // 2), max(0, width - roi_width))
    y0 = min(max(0, y_px - roi_height // 2), max(0, height - roi_height))
    return x0, y0, min(width, x0 + roi_width), min(height, y0 + roi_height)


def identify_artifact_at_point(
    source_path: str | Path,
    *,
    frame_index: int,
    x_norm: float,
    y_norm: float,
) -> dict[str, Any]:
    """Identify a supported artifact under or near one normalized frame point."""

    if type(frame_index) is not int or frame_index < 0:
        raise ValueError("frame_index must be a non-negative integer")
    if not math.isfinite(x_norm) or not 0.0 <= x_norm <= 1.0:
        raise ValueError("x_norm must be finite and in [0, 1]")
    if not math.isfinite(y_norm) or not 0.0 <= y_norm <= 1.0:
        raise ValueError("y_norm must be finite and in [0, 1]")

    path = Path(source_path).expanduser().resolve(strict=True)
    image = _decode_frame_by_index(path, frame_index)
    height, width = image.shape[:2]
    x_px = min(width - 1, int(math.floor(x_norm * width)))
    y_px = min(height - 1, int(math.floor(y_norm * height)))
    face_router = _load_face_router()
    candidates = _detect_frame(image, face_router)
    match = _point_candidate(candidates, x_px, y_px, width, height)

    if match is None:
        np = _numpy_module()
        x0, y0, x1, y1 = _point_roi_bounds(x_px, y_px, width, height)
        local_image = np.ascontiguousarray(image[y0:y1, x0:x1], dtype=np.uint8)
        local_candidates = []
        for artifact_type, local_box, confidence in _detect_frame(local_image, face_router):
            local_candidates.append((
                artifact_type,
                Box(local_box.x0 + x0, local_box.y0 + y0, local_box.x1 + x0, local_box.y1 + y0),
                confidence,
            ))
        match = _point_candidate(local_candidates, x_px, y_px, width, height)

    if match is None:
        return {
            "matched": False,
            "artifact_type": None,
            "label": None,
            "description": None,
            "target_span_kind": None,
            "confidence": None,
            "box": None,
            "frame_width": int(width),
            "frame_height": int(height),
            "frame_index": frame_index,
            "crop_data_url": None,
            "message": "No supported restoration artifact was identified at or near this point.",
        }

    artifact_type, box, confidence = match
    metadata = ARTIFACT_TYPE_CATALOG[artifact_type]
    return {
        "matched": True,
        "artifact_type": artifact_type,
        "label": metadata["label"],
        "description": metadata["description"],
        "target_span_kind": metadata["span_kind"],
        "confidence": round(float(confidence), 4),
        "box": [round(float(box.x0), 2), round(float(box.y0), 2), round(float(box.x1), 2), round(float(box.y1), 2)],
        "frame_width": int(width),
        "frame_height": int(height),
        "frame_index": frame_index,
        "crop_data_url": _crop_data_url(image, box, artifact_type),
        "message": f"Identified {metadata['label']} at frame {frame_index}.",
    }


def _try_load_still(path: Path) -> Any | None:
    try:
        np = _numpy_module()
        from PIL import Image

        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    except (ImportError, OSError, ValueError):
        return None


def sample_video_artifacts(
    source_path: str | Path,
    *,
    num_samples: int = 12,
    seed: int = 42,
    max_samples_per_type: int = 4,
) -> dict[str, Any]:
    """Probe and classify sparse deterministic frames from a local video/image."""

    if type(num_samples) is not int:
        raise TypeError("num_samples must be an integer")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if type(max_samples_per_type) is not int or max_samples_per_type < 1:
        raise ValueError("max_samples_per_type must be a positive integer")
    try:
        np = _numpy_module()
    except ImportError as exc:
        raise RuntimeError("NumPy is required to sample video artifacts in this runtime.")
    num_samples = min(24, max(1, num_samples))
    path = Path(source_path).expanduser().resolve(strict=True)
    still = _try_load_still(path)

    fps: float | None
    duration: float
    width: int
    height: int
    sampled_indices: list[int]
    samples: list[tuple[int, float, Any]]
    if still is not None:
        height, width = still.shape[:2]
        fps = None
        duration = 0.0
        sampled_indices = [0]
        samples = [(0, 0.0, still)]
    else:
        try:
            import av
        except ImportError as exc:
            raise RuntimeError("PyAV is required to sample video artifacts in this runtime.") from exc
        with av.open(str(path), mode="r") as container:
            stream = next(iter(container.streams.video), None)
            if stream is None:
                raise ValueError("The source file does not contain a video stream.")
            width = int(stream.codec_context.width or stream.width or 0)
            height = int(stream.codec_context.height or stream.height or 0)
            if width <= 0 or height <= 0:
                raise ValueError("The source video has invalid frame dimensions.")
            fps = _fps(stream)
            stream_duration = (
                float(stream.duration * stream.time_base)
                if stream.duration is not None and stream.time_base is not None
                else None
            )
            container_duration = float(container.duration / av.time_base) if container.duration is not None else None
            duration = stream_duration or container_duration or 0.0
            frame_count = int(stream.frames) if stream.frames and stream.frames > 0 else None
            if (frame_count is None or frame_count <= 0) and fps and duration > 0:
                frame_count = max(1, int(round(duration * fps)))
            if frame_count is None or frame_count <= 0:
                # A single metadata decode is allowed only when frame count is
                # unavailable; normal long-video samples use keyframe seeking.
                frame_count = 0
        if frame_count <= 0:
            try:
                with av.open(str(path), mode="r") as container:
                    stream = next(iter(container.streams.video), None)
                    if stream is None:
                        raise ValueError("The source file does not contain a video stream.")
                    frame_count = sum(1 for _ in container.decode(stream))
            except Exception as exc:
                raise ValueError(f"The source video could not be counted ({type(exc).__name__}).") from exc
        sampled_indices = _stratified_indices(frame_count, num_samples, seed)
        if (fps is None or fps <= 0) and duration <= 0:
            # Without usable timestamps, collect sparse indices in one fallback
            # pass instead of reopening and linearly decoding from frame zero.
            samples = _linear_fallback_frames(path, sampled_indices)
            fps = None
        else:
            try:
                samples = _seek_sample_frames(path, sampled_indices, fps, duration, frame_count)
            except LookupError:
                samples = _linear_fallback_frames(path, sampled_indices)
            if duration <= 0 and fps:
                duration = frame_count / fps

    face_router = _load_face_router()

    found_by_type: dict[str, list[dict[str, Any]]] = {artifact_type: [] for artifact_type in ARTIFACT_TYPE_CATALOG}
    for frame_index, timestamp, image in samples:
        image = np.ascontiguousarray(image, dtype=np.uint8)
        for artifact_type, box, confidence in _detect_frame(image, face_router):
            found_by_type[artifact_type].append({
                "frame_index": int(frame_index),
                "timestamp_sec": round(float(timestamp), 6),
                "confidence": round(float(confidence), 4),
                "box": [round(float(box.x0), 2), round(float(box.y0), 2), round(float(box.x1), 2), round(float(box.y1), 2)],
                "crop_data_url": _crop_data_url(image, box, artifact_type),
            })

    detected_types: list[dict[str, Any]] = []
    for artifact_type, metadata in ARTIFACT_TYPE_CATALOG.items():
        detections = found_by_type[artifact_type]
        if not detections:
            continue
        ordered = sorted(detections, key=lambda item: (-item["confidence"], item["frame_index"], item["box"]))
        detected_types.append({
            **metadata,
            "detection_count": len(detections),
            "detections": ordered[:max_samples_per_type],
        })
    summary_message = (
        f"Detected {len(detected_types)} artifact types across {len(samples)} sampled frame(s)."
        if detected_types
        else f"No supported restoration artifacts were detected in {len(samples)} sampled frame(s)."
    )
    return {
        "source_path": str(path),
        "duration_sec": round(float(duration), 6),
        "fps": round(float(fps), 6) if fps is not None else None,
        "width": int(width),
        "height": int(height),
        "sampled_frame_count": len(samples),
        "sampled_indices": [int(index) for index, _timestamp, _image in samples],
        "detected_types": detected_types,
        "all_catalog_types": [dict(item) for item in ARTIFACT_TYPE_CATALOG.values()],
        "summary_message": summary_message,
    }


__all__ = [
    "ARTIFACT_TYPE_CATALOG",
    "allowed_span_kinds_for_artifacts",
    "classify_candidate_artifact_type",
    "filter_detections_by_artifact_selection",
    "identify_artifact_at_point",
    "selection_needs_exact_subtype_filtering",
    "sample_video_artifacts",
]
