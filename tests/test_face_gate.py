"""Tests for the All-577-frame face gate (scripts/proof/face_gate.py, lane W4-All577-FaceGate).

Pixel-level checks (alignment, ghost, ring leak) run the real detector and
metric code on synthetic pixels. Identity checks feed real embedding
similarities into the real gate logic; they test the decision rules, not a
neural model. The YuNet and end-to-end tests run the real ONNX models and
skip unless ``NIRMAL_PROOF_MODEL_DIR`` (models) and ``NIRMAL_FACE_GATE_SAMPLE``
(a real 3-panel mosaic|blur|restored face PNG) are set. Nothing here mocks inference.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from types import SimpleNamespace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
PROOF_FILE = REPO_ROOT / "scripts" / "proof" / "face_gate.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.proof import face_gate as FG  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic pixel helpers
# ---------------------------------------------------------------------------

def _texture(h: int, w: int, seed: int, amp: float = 40.0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    chans = []
    for _ in range(3):
        field = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (h, w)), 1.0)
        chans.append(128.0 + amp * field / (field.std() + 1e-9))
    return np.clip(np.round(np.stack(chans, axis=-1)), 0, 255).astype(np.uint8)


def _mosaic_exact(img: np.ndarray, bh: int, bw: int) -> np.ndarray:
    h, w = img.shape[:2]
    hh, ww = h // bh * bh, w // bw * bw
    cells = img[:hh, :ww].astype(np.float64).reshape(hh // bh, bh, ww // bw, bw, 3).mean(axis=(1, 3))
    tiled = np.repeat(np.repeat(cells, bh, axis=0), bw, axis=1)
    out = img.copy()
    out[:hh, :ww] = np.clip(np.round(tiled), 0, 255).astype(np.uint8)
    return out


def _row(t: int, *, bucket: str = "close_up", shot1: bool = True, sim_gt: float = 0.9,
         sim_anchor: float = 0.9, lap_ratio: float = 1.0, hf_ratio: float = 1.0,
         dip: float = 1.0, ghost: float = 1.0, primary: bool = True, found: bool = True) -> dict:
    row = {
        "t": t, "face_index": 0, "primary": primary, "shot1": shot1, "bucket": bucket,
        "restored_found": found, "sim_gt": sim_gt if found else None,
        "sim_anchor": sim_anchor if found else None, "lap_ratio": lap_ratio if found else None,
        "hf_ratio": hf_ratio if found else None, "dip_ratio": dip if found else None,
        "ghost": ghost if found else None, "leak_any": False,
    }
    for side in FG.LEAK_SIDES:
        row[f"leak_{side}"] = False
    return row


def _gate(rows, *, frames_total=None, evaluated=None, identity_model="edgeface_base.onnx",
          anchor_index=0, seams=()) -> dict:
    n = len({r["t"] for r in rows})
    return FG.evaluate_checks(
        rows,
        frames_total=n if frames_total is None else frames_total,
        frames_evaluated=n if evaluated is None else evaluated,
        media={"pass": True},
        identity_model=identity_model,
        anchor_index=anchor_index,
        seams=list(seams),
    )


# ---------------------------------------------------------------------------
# Source media contract: restored output follows the degraded processor input
# ---------------------------------------------------------------------------

def _media_probe(*, color_space="smpte170m", color_primaries="bt470bg",
                 color_transfer="smpte170m", color_range="tv") -> dict:
    return {
        "width": 1280, "height": 720,
        "color_space": color_space, "color_primaries": color_primaries,
        "color_transfer": color_transfer, "color_range": color_range,
    }


def _media_probe_set(*, original=None, mosaic=None, restored=None) -> dict:
    actual = _media_probe()
    return {
        "original": original or actual.copy(),
        "mosaic": mosaic or actual.copy(),
        "restored": restored or actual.copy(),
    }


def test_media_checks_compare_restored_with_mosaic_input_not_clean_reference() -> None:
    original = _media_probe(color_primaries="bt709", color_transfer="iec61966-2-1")
    probes = _media_probe_set(original=original)

    result = FG._media_checks(
        probes,
        {"original": 577, "mosaic": 577, "restored": 577},
        {"original": True, "mosaic": True, "restored": True},
    )

    assert result["pass"] is True
    assert result["properties_equal"] is True
    assert result["stream_properties"]["original"]["color_primaries"] == "bt709"
    assert result["stream_properties"]["mosaic"] == result["stream_properties"]["restored"]


def test_media_checks_reject_restored_metadata_mismatch_with_mosaic_input() -> None:
    restored = _media_probe(color_transfer="bt709")
    probes = _media_probe_set(restored=restored)

    result = FG._media_checks(
        probes,
        {"original": 577, "mosaic": 577, "restored": 577},
        {"original": True, "mosaic": True, "restored": True},
    )

    assert result["pass"] is False
    assert result["properties_equal"] is False


def test_media_checks_reject_untagged_actual_mosaic_input() -> None:
    untagged = _media_probe(color_space="unknown")
    probes = _media_probe_set(mosaic=untagged, restored=untagged.copy())

    result = FG._media_checks(
        probes,
        {"original": 577, "mosaic": 577, "restored": 577},
        {"original": True, "mosaic": True, "restored": True},
    )

    assert result["pass"] is False
    assert result["color_tagged"] is False
    assert result["properties_equal"] is True


def test_media_checks_keep_frame_count_and_pts_requirements_strict() -> None:
    probes = _media_probe_set()
    equal_pts = {"original": True, "mosaic": True, "restored": True}
    bad_counts = FG._media_checks(
        probes,
        {"original": 577, "mosaic": 577, "restored": 576},
        equal_pts,
    )
    bad_pts = FG._media_checks(
        probes,
        {"original": 577, "mosaic": 577, "restored": 577},
        {"original": True, "mosaic": True, "restored": False},
    )

    assert bad_counts["pass"] is False
    assert bad_counts["frame_counts_equal"] is False
    assert bad_pts["pass"] is False
    assert bad_pts["pts_strictly_increasing"]["restored"] is False


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def test_umeyama_recovers_a_known_similarity_transform() -> None:
    src = np.array([[30.0, 40.0], [60.0, 42.0], [45.0, 60.0], [33.0, 78.0], [58.0, 80.0]])
    theta = np.deg2rad(23.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    dst = 1.7 * src @ rot.T + np.array([11.0, -4.0])
    m = FG.umeyama(src, dst)
    assert np.allclose(m[:, :2], 1.7 * rot, atol=1e-9)
    assert np.allclose(m[:, 2], [11.0, -4.0], atol=1e-9)


def test_align_crop_reads_the_source_through_the_inverse_mapping() -> None:
    # Horizontal ramp (value == x). The crop centre must read the source x
    # that the landmark similarity maps onto the template centre.
    frame = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (256, 1, 3))
    landmarks = FG.ARCFACE_TEMPLATE * 2.0 + np.array([40.0, 30.0])
    crop = FG.align_crop(frame, landmarks)
    assert crop.shape == (112, 112, 3) and crop.dtype == np.uint8

    m = FG.umeyama(landmarks, FG.ARCFACE_TEMPLATE)
    expected_x = (np.linalg.inv(m[:, :2]) @ (np.array([56.0, 56.0]) - m[:, 2]))[0]
    assert abs(float(crop[56, 56, 0]) - expected_x) <= 1.0


def test_scale_bucket_thresholds_match_the_spec() -> None:
    assert FG.scale_bucket((0, 0, 150, 150)) == "close_up"   # geom_mean 150 -> close_up
    assert FG.scale_bucket((0, 0, 100, 100)) == "medium"     # 100 -> medium
    assert FG.scale_bucket((0, 0, 80, 80)) == "medium"       # 80 is the medium floor
    assert FG.scale_bucket((0, 0, 79, 79)) == "zoomed_out"


# ---------------------------------------------------------------------------
# YuNet decode and NMS (decode math on hand-built head outputs)
# ---------------------------------------------------------------------------

def _empty_heads() -> dict:
    outs = {}
    for s in FG.YUNET_STRIDES:
        n = (FG.YUNET_INPUT // s) ** 2
        outs[f"cls_{s}"] = np.zeros((1, n, 1), np.float32)
        outs[f"obj_{s}"] = np.zeros((1, n, 1), np.float32)
        outs[f"bbox_{s}"] = np.zeros((1, n, 4), np.float32)
        outs[f"kps_{s}"] = np.zeros((1, n, 10), np.float32)
    return outs


def test_yunet_decode_places_box_score_and_landmarks_on_the_anchor_cell() -> None:
    outs = _empty_heads()
    stride, cols = 8, FG.YUNET_INPUT // 8
    r, c = 10, 20
    idx = r * cols + c
    outs["cls_8"][0, idx, 0] = 0.9
    outs["obj_8"][0, idx, 0] = 0.9
    # Zero offsets and zero log-size give an 8x8 box centred on the anchor cell.
    faces = FG.decode_yunet_outputs(outs)
    assert len(faces) == 1
    f = faces[0]
    assert f.score == pytest.approx(0.9)  # sqrt(0.9 * 0.9)
    cx, cy = c * stride, r * stride
    assert np.allclose(f.box, (cx - 4, cy - 4, cx + 4, cy + 4))
    assert np.allclose(f.landmarks, np.tile([cx, cy], (5, 1)))


def test_yunet_score_threshold_excludes_weak_candidates() -> None:
    outs = _empty_heads()
    outs["cls_8"][0, 5, 0] = 0.5
    outs["obj_8"][0, 5, 0] = 0.5  # sqrt(0.25) = 0.5 < 0.60
    assert FG.decode_yunet_outputs(outs) == []


def test_nms_keeps_the_stronger_of_two_overlapping_faces() -> None:
    a = FG.Face((0, 0, 100, 100), 0.95, np.zeros((5, 2)))
    b = FG.Face((5, 5, 105, 105), 0.80, np.zeros((5, 2)))
    c = FG.Face((300, 300, 380, 380), 0.70, np.zeros((5, 2)))
    kept = FG.nms([b, c, a])
    assert [round(f.score, 2) for f in kept] == [0.95, 0.70]


# ---------------------------------------------------------------------------
# Identity: drift must fail sim_gt and sim_anchor
# ---------------------------------------------------------------------------

def _identity_rows(drift: bool) -> list[dict]:
    """One person across 40 frames. Faithful restoration keeps the identity; drift swaps it at t>=30."""
    rng = np.random.RandomState(7)
    ident = rng.normal(size=512)
    ident /= np.linalg.norm(ident)
    emb_o = []
    for _ in range(40):
        v = ident + 0.10 * rng.normal(size=512) / np.sqrt(512)
        emb_o.append(v / np.linalg.norm(v))
    emb_o = np.stack(emb_o)
    anchor = None
    emb_r = []
    for t in range(40):
        if drift and t >= 30:
            v = rng.normal(size=512)  # an unrelated face
        else:
            v = emb_o[t] + 0.02 * rng.normal(size=512) / np.sqrt(512)
        emb_r.append(v / np.linalg.norm(v))
    emb_r = np.stack(emb_r)
    anchor = emb_r[0]
    rows = []
    for t in range(40):
        rows.append(_row(t, sim_gt=float(np.dot(emb_r[t], emb_o[t])),
                         sim_anchor=float(np.dot(emb_r[t], anchor))))
    return rows


def test_identity_drift_fails_sim_gt_and_sim_anchor_checks() -> None:
    result = _gate(_identity_rows(drift=True))
    assert result["checks"]["identity.sim_gt.close_up.p5"]["pass"] is False
    assert result["checks"]["identity.sim_anchor.close_up.p5"]["pass"] is False
    assert result["checks"]["identity.sim_gt.min"]["pass"] is False
    assert result["pass"] is False


def test_faithful_identity_passes_the_same_checks() -> None:
    result = _gate(_identity_rows(drift=False))
    for name in ("identity.sim_gt.close_up.p5", "identity.sim_anchor.close_up.p5", "identity.sim_gt.min"):
        assert result["checks"][name]["pass"] is True, (name, result["checks"][name])


# ---------------------------------------------------------------------------
# Zoomed-out sharpness and anti-overshoot
# ---------------------------------------------------------------------------

def test_zoomed_out_blur_fails_and_is_not_hidden_by_close_ups() -> None:
    rows = [_row(t, bucket="close_up", lap_ratio=1.05, hf_ratio=1.0, shot1=False) for t in range(60)]
    rows += [_row(60 + t, bucket="zoomed_out", lap_ratio=0.35, hf_ratio=0.4, shot1=False) for t in range(12)]
    pooled = [r["lap_ratio"] for r in rows]
    assert float(np.median(pooled)) >= FG.LAP_FLOOR  # a pooled median would hide the blur

    result = _gate(rows)
    assert result["checks"]["sharpness.zoomed_out.lap_ratio"]["pass"] is False
    assert result["checks"]["sharpness.zoomed_out.hf_ratio"]["pass"] is False
    assert result["checks"]["sharpness.close_up.lap_ratio"]["pass"] is True


def test_overshoot_halo_fails_the_upper_ceiling() -> None:
    rows = [_row(t, bucket="zoomed_out", shot1=False) for t in range(40)]
    rows += [_row(40 + t, bucket="zoomed_out", lap_ratio=2.4, shot1=False) for t in range(6)]
    result = _gate(rows)
    assert result["checks"]["sharpness.zoomed_out.lap_ratio"]["pass"] is False


def test_empty_bucket_fails_instead_of_passing_silently() -> None:
    rows = [_row(t, bucket="close_up") for t in range(20)]
    result = _gate(rows)
    assert result["checks"]["sharpness.zoomed_out.lap_ratio"]["pass"] is False
    assert result["checks"]["identity.sim_gt.zoomed_out.p5"]["pass"] is False


# ---------------------------------------------------------------------------
# Temporal dip and crossfade ghost at a seam (real pixel metrics)
# ---------------------------------------------------------------------------

def _seam_sequence(seam: int, n: int = 60) -> tuple[list[np.ndarray], list[np.ndarray]]:
    base = _texture(112, 112, seed=31)
    orig = [np.roll(base, t // 4, axis=1) for t in range(n)]
    restored = [c.copy() for c in orig]
    # Crossfade ghost: the restored frame blends two states ten frames apart.
    blend = 0.5 * orig[seam - 10].astype(np.float64) + 0.5 * orig[seam + 10].astype(np.float64)
    restored[seam] = np.clip(np.round(blend), 0, 255).astype(np.uint8)
    return orig, restored


def test_seam_ghost_frame_fails_temporal_ghost_and_seam_checks() -> None:
    seam = 30
    orig, restored = _seam_sequence(seam)
    lap_r = [FG.crop_sharpness(c)[0] for c in restored]
    lap_o = [FG.crop_sharpness(c)[0] for c in orig]
    ghost = FG.temporal_metrics(lap_r, lap_o, restored, orig)["ghost"]

    assert ghost[seam] > FG.GHOST_MAX
    assert ghost[5] < FG.GHOST_MAX and ghost[50] < FG.GHOST_MAX

    rows = [_row(t, ghost=float(ghost[t]) if np.isfinite(ghost[t]) else 1.0) for t in range(len(orig))]
    result = _gate(rows, seams=[seam])
    assert result["checks"]["temporal.ghost.max"]["pass"] is False
    assert result["checks"][f"seam.{seam}.ghost"]["pass"] is False
    assert result["checks"][f"seam.{seam}.ghost"]["ghost_at_seam"] > FG.GHOST_MAX


# ---------------------------------------------------------------------------
# Zero-leak ring check: right-hair mosaic must fail on the right side only
# ---------------------------------------------------------------------------

def test_right_hair_mosaic_leak_is_flagged_on_the_right_side_only() -> None:
    original = _texture(360, 640, seed=5)
    face = (200.0, 80.0, 300.0, 200.0)
    restored = original.copy()
    strip = (slice(16, 264), slice(300, 364))  # 64px right ring, face height plus 64px top and bottom
    restored[strip] = _mosaic_exact(restored[strip], 8, 8)

    profile = FG.leak_profile(restored, original, face)
    assert profile["right"]["leak"] is True
    assert profile["right"]["lattice_restored"] >= FG.LEAK_LATTICE_MAX
    assert profile["left"]["leak"] is False
    assert profile["top"]["leak"] is False
    assert profile["bottom"]["leak"] is False

    clean = FG.leak_profile(original, original, face)
    assert not any(clean[side]["leak"] for side in FG.LEAK_SIDES)

    rows = [_row(t) for t in range(3)]
    rows[1]["leak_any"] = True
    rows[1]["leak_right"] = True
    result = _gate(rows)
    assert result["checks"]["leak.ring.flagged_frames"]["pass"] is False
    assert result["checks"]["leak.ring.flagged_frames"]["sides"]["right"] == [1]


# ---------------------------------------------------------------------------
# Coverage, stride, model availability, typed errors
# ---------------------------------------------------------------------------

def test_skipped_frames_fail_the_stride_check() -> None:
    rows = [_row(t) for t in range(10)]
    result = _gate(rows, frames_total=10, evaluated=9)
    assert result["checks"]["stride.all_frames_evaluated"]["pass"] is False
    assert result["checks"]["stride.all_frames_evaluated"]["frames_skipped"] == 1


def test_missing_restored_face_fails_coverage() -> None:
    rows = [_row(t) for t in range(5)] + [_row(5, found=False)]
    result = _gate(rows)
    assert result["checks"]["identity.restored_face_found"]["pass"] is False
    assert result["checks"]["identity.restored_face_found"]["missing_count"] == 1


def test_frames_without_a_ground_truth_face_fail_coverage() -> None:
    # Frames 3 and 4 have no original face, so they carry no identity evidence.
    rows = [_row(t) for t in range(10) if t not in (3, 4)]
    result = FG.evaluate_checks(
        rows, frames_total=10, frames_evaluated=10, media={"pass": True},
        identity_model="edgeface_base.onnx", anchor_index=0, seams=[], no_gt_frames=[3, 4],
    )
    assert result["checks"]["coverage.ground_truth_face_every_frame"]["pass"] is False
    assert result["checks"]["coverage.ground_truth_face_every_frame"]["first_frames"] == [3, 4]


def test_restored_face_without_an_original_match_fails() -> None:
    rows = [_row(t) for t in range(8)]
    result = FG.evaluate_checks(
        rows, frames_total=8, frames_evaluated=8, media={"pass": True},
        identity_model="edgeface_base.onnx", anchor_index=0, seams=[], unmatched_frames=[5],
    )
    assert result["checks"]["identity.no_unmatched_restored_faces"]["pass"] is False
    assert result["checks"]["identity.no_unmatched_restored_faces"]["first_frames"] == [5]


def test_no_embedding_model_is_reported_unavailable_and_identity_fails(tmp_path: Path) -> None:
    path, name = FG.resolve_embedder(None, [tmp_path])
    assert path is None and name == "unavailable"
    result = _gate([_row(t) for t in range(5)], identity_model=name)
    assert result["checks"]["identity.model_available"]["pass"] is False
    assert result["pass"] is False


def test_explicit_missing_model_raises_a_typed_error(tmp_path: Path) -> None:
    with pytest.raises(FG.GateError) as info:
        FG.resolve_yunet(tmp_path / "absent.onnx")
    assert info.value.envelope["code"] == "model.yunet_missing"
    assert info.value.envelope["recoverable"] is False


# ---------------------------------------------------------------------------
# Proof pack rendering
# ---------------------------------------------------------------------------

def test_dense_and_worst_sheets_render_rows_and_stay_valid_png(tmp_path: Path) -> None:
    rng = np.random.RandomState(0)
    entries = []
    for i in range(48):
        if i == 3:
            entries.append({"label": "t=36 NO FACE", "O": None, "M": None, "R": None})
            continue
        entries.append({
            "label": f"t={i * 12} sim_gt=0.8{i % 9}",
            "O": rng.randint(0, 255, (112, 112, 3)).astype(np.uint8),
            "M": rng.randint(0, 255, (112, 112, 3)).astype(np.uint8),
            "R": rng.randint(0, 255, (112, 112, 3)).astype(np.uint8),
        })
    dense = FG.render_face_sheet(entries, tmp_path / "dense_48.png", title="dense")
    assert dense["rows"] == 48
    with Image.open(tmp_path / "dense_48.png") as img:
        img.verify()
    with Image.open(tmp_path / "dense_48.png") as img:
        assert img.size == tuple(dense["size"])
        assert img.size[1] == 36 + 48 * (112 + 4) + 4
    worst = FG.render_face_sheet(entries[:12], tmp_path / "worst12.png", title="worst")
    assert worst["rows"] == 12
    assert hashlib.sha256((tmp_path / "worst12.png").read_bytes()).hexdigest() == worst["sha256"]


# ---------------------------------------------------------------------------
# Structural rules for this module
# ---------------------------------------------------------------------------

def test_face_gate_never_imports_nirmal_and_never_calls_subprocess_directly() -> None:
    text = PROOF_FILE.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(PROOF_FILE))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not [m for m in imported if m == "nirmal" or m.startswith("nirmal.")]
    assert "subprocess" not in imported
    assert "subprocess." not in text


def test_face_gate_entry_point_guards_main_and_freeze_support() -> None:
    text = PROOF_FILE.read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in text
    assert "multiprocessing.freeze_support()" in text


def test_face_gate_onnx_sessions_require_cuda_provider() -> None:
    ort = SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
    with pytest.raises(FG.GateError) as exc_info:
        FG._cuda_onnx_session(Path("model.onnx"), ort)
    assert exc_info.value.envelope["code"] == "runtime.cuda_provider_missing"


# ---------------------------------------------------------------------------
# Real models and real media (skipped unless fixtures are provided)
# ---------------------------------------------------------------------------

_MODEL_DIR = os.environ.get("NIRMAL_PROOF_MODEL_DIR")
_SAMPLE = os.environ.get("NIRMAL_FACE_GATE_SAMPLE")
needs_fixtures = pytest.mark.skipif(
    not (_MODEL_DIR and _SAMPLE and Path(_SAMPLE).is_file()),
    reason="set NIRMAL_PROOF_MODEL_DIR (YuNet/EdgeFace ONNX) and NIRMAL_FACE_GATE_SAMPLE (3-panel face PNG)",
)


def _sample_panels() -> tuple[np.ndarray, np.ndarray]:
    """(mosaic panel, restored panel) from a 3-panel mosaic|blur|restored image, even-trimmed."""
    img = Image.open(_SAMPLE).convert("RGB")
    w, h = img.size
    third = w // 3
    mosaic = np.asarray(img.crop((0, 0, third, h)))
    restored = np.asarray(img.crop((2 * third, 0, 3 * third, h)))
    hh = min(mosaic.shape[0], restored.shape[0])
    ww = min(mosaic.shape[1], restored.shape[1])
    hh -= hh % 2
    ww -= ww % 2
    return mosaic[:hh, :ww], restored[:hh, :ww]


@needs_fixtures
def test_yunet_detects_the_real_face_in_the_restored_panel() -> None:
    _, restored = _sample_panels()
    faces = FG.YuNetDetector(FG.resolve_yunet(None)).detect(restored)
    assert len(faces) >= 1
    assert faces[0].score >= FG.YUNET_SCORE_MIN
    eyes = sorted(faces[0].landmarks[:2], key=lambda p: p[0])
    assert eyes[0][1] < faces[0].landmarks[2][1]  # eyes sit above the nose on a real face


def _write_clip(path: Path, frames: list[np.ndarray], fps: int = 12) -> None:
    import av

    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.codec_context.width = frames[0].shape[1]
    stream.codec_context.height = frames[0].shape[0]
    stream.codec_context.pix_fmt = "yuv420p"
    for i, arr in enumerate(frames):
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        frame.pts = i
        frame.time_base = Fraction(1, fps)
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


@needs_fixtures
def test_run_gate_end_to_end_on_real_face_frames_evaluates_every_frame(tmp_path: Path) -> None:
    mosaic, restored = _sample_panels()
    n = 12
    _write_clip(tmp_path / "original.mp4", [restored.copy() for _ in range(n)])
    _write_clip(tmp_path / "mosaic.mp4", [mosaic.copy() for _ in range(n)])
    _write_clip(tmp_path / "restored.mp4", [restored.copy() for _ in range(n)])

    report = FG.run_gate(tmp_path / "original.mp4", tmp_path / "mosaic.mp4", tmp_path / "restored.mp4",
                         out_dir=tmp_path / "proof", seams=[],
                         yunet_model=FG.resolve_yunet(None), embedder_model=FG.resolve_embedder(None)[0])
    assert report["stride"] == 1
    assert report["frames_total"] == n and report["frames_evaluated"] == n
    assert report["checks"]["stride.all_frames_evaluated"]["pass"] is True
    assert report["checks"]["identity.restored_face_found"]["pass"] is True
    assert report["identity_model"] != "unavailable"
    for name in ("dense_48.png", "worst12.png", "frame_manifest.csv", "face_gate_report.json"):
        assert (tmp_path / "proof" / name).is_file(), name
    saved = json.loads((tmp_path / "proof" / "face_gate_report.json").read_text(encoding="utf-8"))
    assert saved["verdict"] in ("PASS", "FAIL")
