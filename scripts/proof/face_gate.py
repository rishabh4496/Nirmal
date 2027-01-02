"""All-577-frame face-identity, zoomed-out sharpness, anti-blur and zero-leak gate.

Lane W4-All577-FaceGate (``scripts/proof``). Every aligned frame is evaluated
(stride=1, zero skipped frames). Inputs are three videos of the same clip:

* ``original``  - clean reference. It alone defines ground truth: YuNet boxes,
  5-point landmarks (score >= 0.60), scale buckets and the identity anchor.
* ``mosaic``    - degraded input. Used for the visual proof pack only.
* ``restored``  - the output under test. It must produce its own YuNet detection
  for every original face. A missing restored face is a failure, never a
  fallback to the original landmarks.

Media dimensions and color tags on ``restored`` are checked against ``mosaic``,
the actual processor input. The clean reference may use different tags.

Identity uses the BSD-3-Clause EdgeFace embedder (``edgeface_base.onnx``), with
``arcface_w600k_r50.onnx`` as the second candidate. If neither file exists the
report states ``identity_model="unavailable"`` and every identity check fails.

Memory: frames are streamed. Only 112x112 face crops, 512-d embeddings and
thumbnails are retained. Full-resolution frames are used only for the
ring/leak measurement and are dropped after each frame.

Hard rules (enforced by ``tests/test_proof_detectors.py`` and
``tests/test_face_gate.py``): no ``nirmal`` imports anywhere under
``scripts/proof``, no direct ``subprocess`` calls (probes go through
``run_command``), and the CLI entry point is guarded with
``multiprocessing.freeze_support()``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
import sys
import uuid
from itertools import zip_longest
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import av
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

try:
    from . import FFPROBE, REPO_ROOT, run_command, sha256_file
    from . import detectors as D
except ImportError:  # executed as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from proof import FFPROBE, REPO_ROOT, run_command, sha256_file  # type: ignore
    from proof import detectors as D  # type: ignore

SCHEMA = "nirmal.face_gate.v1"
STRIDE = 1
CROP = 112

# --- detector / embedder -----------------------------------------------------
YUNET_INPUT = 640
YUNET_STRIDES = (8, 16, 32)
YUNET_SCORE_MIN = 0.60
YUNET_NMS_IOU = 0.30
MATCH_IOU_MIN = 0.30
YUNET_NAME = "face_detection_yunet_2023mar.onnx"
EMBEDDER_NAMES = ("edgeface_base.onnx", "arcface_w600k_r50.onnx")
UNAVAILABLE = "unavailable"

# ArcFace 112x112 five-point template (x, y): eye L, eye R, nose, mouth L, mouth R.
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float64,
)

# --- buckets -----------------------------------------------------------------
CLOSE_UP_MIN_PX = 150.0   # geom_mean(w, h) >= 150 px
MEDIUM_MIN_PX = 80.0      # 80 <= geom_mean < 150 px ; below 80 px is zoomed_out
ANGLED_ROLL_DEG = 20.0
ANGLED_YAW_RATIO = 0.25
SHOT_CUT_MEAN_DIFF = 40.0  # mean abs gray change of 32x18 thumbnails
BUCKETS = ("close_up", "medium", "zoomed_out", "shot1")

# --- proof pack / windows ----------------------------------------------------
RING_PX = 64
MIN_SIDE_PX = 12
DENSE_EVERY_S = 0.5
DENSE_ROWS = 48
WORST_ROWS = 12
SEAM_WINDOW = 2
DIP_WINDOW = 2
DENSE_FILE = "dense_48.png"
WORST_FILE = "worst12.png"
REPORT_FILE = "face_gate_report.json"
MANIFEST_FILE = "frame_manifest.csv"

# --- acceptance thresholds ---------------------------------------------------
# Uncalibrated defaults. They are reported verbatim in every report so they can
# be audited and re-tuned against negative controls; they are never relaxed
# silently inside the gate.
ID_SIM_GT_MIN = 0.30       # no restored face may fall below this similarity to its original
ID_SIM_P5_MIN = 0.45       # per-bucket 5th percentile floor for sim_gt and sim_anchor
LAP_FLOOR = 0.70           # per-bucket 5th percentile floor for lap_ratio and hf_ratio
LAP_CEIL = 1.60            # per-bucket 99th percentile ceiling (anti-overshoot halo)
HF_FLOOR = 0.70
HF_CEIL = 1.80
DIP_RATIO_MIN = 0.85       # restored temporal sharpness dip must track the original dip
GHOST_MAX = 2.0            # crossfade ghost: restored temporal residual vs original residual
LEAK_LATTICE_MAX = 4.0     # block-lattice score at which a region is mosaic-like
LEAK_EXCESS_MIN = 2.0      # and at least this far above the original's own lattice score

THRESHOLDS = {
    "id_sim_gt_min": ID_SIM_GT_MIN,
    "id_sim_p5_min": ID_SIM_P5_MIN,
    "lap_floor": LAP_FLOOR,
    "lap_ceil": LAP_CEIL,
    "hf_floor": HF_FLOOR,
    "hf_ceil": HF_CEIL,
    "dip_ratio_min": DIP_RATIO_MIN,
    "ghost_max": GHOST_MAX,
    "leak_lattice_max": LEAK_LATTICE_MAX,
    "leak_excess_min": LEAK_EXCESS_MIN,
    "yunet_score_min": YUNET_SCORE_MIN,
    "seam_window": SEAM_WINDOW,
}

LEAK_SIDES = ("left", "right", "top", "bottom", "ring_union")


class GateError(RuntimeError):
    """Typed, non-crashing failure. ``envelope`` follows the error_envelope shape."""

    def __init__(self, code: str, stage: str, message: str, remediation: str) -> None:
        super().__init__(message)
        self.envelope = {
            "code": code,
            "stage": stage,
            "recoverable": False,
            "message": message,
            "remediation": remediation,
            "trace_id": uuid.uuid4().hex,
        }


class Face:
    __slots__ = ("box", "score", "landmarks")

    def __init__(self, box: tuple[float, float, float, float], score: float, landmarks: np.ndarray) -> None:
        self.box = tuple(float(v) for v in box)
        self.score = float(score)
        self.landmarks = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)


# ---------------------------------------------------------------------------
# Geometry: Umeyama similarity and 112x112 alignment
# ---------------------------------------------------------------------------

def umeyama(src: Any, dst: Any) -> np.ndarray:
    """Least-squares similarity (scale, rotation, translation) mapping ``src`` to ``dst``.

    Returns a 2x3 matrix ``[sR | t]`` with ``dst ~= sR @ src + t`` (Umeyama, 1991).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = float((xs * xs).sum() / n)
    if var_s <= 0:
        raise ValueError("degenerate landmarks: zero spread")
    cov = xd.T @ xs / n
    u, s, vt = np.linalg.svd(cov)
    sign = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[1, 1] = -1.0
    rot = u @ sign @ vt
    scale = float(np.trace(np.diag(s) @ sign) / var_s)
    trans = mu_d - scale * rot @ mu_s
    return np.hstack([scale * rot, trans[:, None]])


def align_crop(frame_rgb: Any, landmarks: Any) -> np.ndarray:
    """Warp a face to the 112x112 ArcFace template (bilinear, inverse mapping)."""
    m = umeyama(landmarks, ARCFACE_TEMPLATE)
    a, t = m[:, :2], m[:, 2]
    inv = np.linalg.inv(a)
    gy, gx = np.mgrid[0:CROP, 0:CROP].astype(np.float64)
    pts = np.stack([gx.ravel(), gy.ravel()])
    src = inv @ (pts - t[:, None])
    sx = src[0].reshape(CROP, CROP)
    sy = src[1].reshape(CROP, CROP)
    frame = np.asarray(frame_rgb)
    out = np.empty((CROP, CROP, 3), dtype=np.uint8)
    for c in range(3):
        vals = ndimage.map_coordinates(frame[..., c].astype(np.float64), [sy, sx], order=1, mode="nearest")
        out[..., c] = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
    return out


def geom_mean(box: Sequence[float]) -> float:
    x0, y0, x1, y1 = box
    return math.sqrt(max(x1 - x0, 0.0) * max(y1 - y0, 0.0))


def scale_bucket(box: Sequence[float]) -> str:
    g = geom_mean(box)
    if g >= CLOSE_UP_MIN_PX:
        return "close_up"
    if g >= MEDIUM_MIN_PX:
        return "medium"
    return "zoomed_out"


def is_angled(landmarks: Any) -> bool:
    """Head roll beyond 20 degrees, or nose far off the eye midline (yaw)."""
    lm = np.asarray(landmarks, dtype=np.float64)
    left, right = sorted(lm[:2], key=lambda p: p[0])
    d = right - left
    eye_dist = float(np.hypot(d[0], d[1]))
    if eye_dist < 1e-6:
        return True
    roll = math.degrees(math.atan2(d[1], d[0]))
    yaw = abs(lm[2][0] - (left[0] + right[0]) / 2.0) / eye_dist
    return abs(roll) > ANGLED_ROLL_DEG or yaw > ANGLED_YAW_RATIO


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# YuNet (CUDA onnxruntime): BGR 0..255 640x640 input and anchor-free decode
# ---------------------------------------------------------------------------

def decode_yunet_outputs(outs: Mapping[str, Any], score_min: float = YUNET_SCORE_MIN,
                         input_size: int = YUNET_INPUT) -> list[Face]:
    """Decode YuNet heads (strides 8/16/32) into faces in input-image pixels.

    ``score = sqrt(cls * obj)``; centre ``(c + dx) * s``; size ``exp(dw) * s``;
    landmarks ``(kps + (c, r)) * s`` in x, y order, right eye first.
    """
    faces: list[Face] = []
    for stride in YUNET_STRIDES:
        cols = input_size // stride
        cls = np.clip(np.asarray(outs[f"cls_{stride}"], dtype=np.float64).reshape(-1), 0.0, 1.0)
        obj = np.clip(np.asarray(outs[f"obj_{stride}"], dtype=np.float64).reshape(-1), 0.0, 1.0)
        bbox = np.asarray(outs[f"bbox_{stride}"], dtype=np.float64).reshape(-1, 4)
        kps = np.asarray(outs[f"kps_{stride}"], dtype=np.float64).reshape(-1, 5, 2)
        score = np.sqrt(cls * obj)
        idx = np.flatnonzero(score >= score_min)
        if idx.size == 0:
            continue
        r = (idx // cols).astype(np.float64)
        c = (idx % cols).astype(np.float64)
        cx = (c + bbox[idx, 0]) * stride
        cy = (r + bbox[idx, 1]) * stride
        w = np.exp(bbox[idx, 2]) * stride
        h = np.exp(bbox[idx, 3]) * stride
        pts = (kps[idx] + np.stack([c, r], axis=1)[:, None, :]) * stride
        for k in range(idx.size):
            faces.append(Face(
                (cx[k] - w[k] / 2, cy[k] - h[k] / 2, cx[k] + w[k] / 2, cy[k] + h[k] / 2),
                score[idx[k]],
                pts[k],
            ))
    return faces


def nms(faces: list[Face], iou_thr: float = YUNET_NMS_IOU) -> list[Face]:
    kept: list[Face] = []
    for face in sorted(faces, key=lambda f: -f.score):
        if all(_iou(face.box, k.box) < iou_thr for k in kept):
            kept.append(face)
    return kept


def _cuda_onnx_session(model_path: Path, ort: Any) -> Any:
    """Create a CUDA-backed ONNX Runtime session; never select CPU inference."""
    available = tuple(ort.get_available_providers())
    if "CUDAExecutionProvider" not in available:
        raise GateError(
            "runtime.cuda_provider_missing",
            "setup",
            "The face quality gate requires ONNX Runtime CUDAExecutionProvider.",
            "Run the gate with Nirmal's CUDA-enabled Python environment and verify that its NVIDIA CUDA provider loads.",
        )
    try:
        session = ort.InferenceSession(
            str(model_path),
            providers=["CUDAExecutionProvider"],
        )
    except Exception as exc:
        raise GateError(
            "runtime.cuda_session_failed",
            "setup",
            f"Could not create a CUDA ONNX Runtime session for {model_path.name}: {type(exc).__name__}: {exc}",
            "Repair the local CUDA-enabled ONNX Runtime installation and rerun the face quality gate.",
        ) from exc
    active = tuple(session.get_providers())
    if not active or active[0] != "CUDAExecutionProvider":
        raise GateError(
            "runtime.cuda_provider_inactive",
            "setup",
            f"ONNX Runtime did not activate CUDAExecutionProvider for {model_path.name}: {active}",
            "Repair the local CUDA-enabled ONNX Runtime installation and rerun the face quality gate.",
        )
    disable_fallback = getattr(session, "disable_fallback", None)
    if callable(disable_fallback):
        disable_fallback()
    return session


class YuNetDetector:
    """YuNet 2023-mar face detector using CUDA ONNX Runtime."""

    def __init__(self, model_path: Path, score_min: float = YUNET_SCORE_MIN) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.session = _cuda_onnx_session(self.model_path, ort)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.score_min = score_min

    def detect(self, frame_rgb: np.ndarray) -> list[Face]:
        h, w = frame_rgb.shape[:2]
        small = np.asarray(Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).resize(
            (YUNET_INPUT, YUNET_INPUT), Image.BILINEAR))
        bgr = np.ascontiguousarray(small[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        outs = dict(zip(self.output_names, self.session.run(None, {self.input_name: bgr})))
        faces = decode_yunet_outputs(outs, self.score_min, YUNET_INPUT)
        sx, sy = w / YUNET_INPUT, h / YUNET_INPUT
        scaled = []
        for f in faces:
            x0, y0, x1, y1 = f.box
            lm = f.landmarks * np.array([sx, sy])
            scaled.append(Face((x0 * sx, y0 * sy, x1 * sx, y1 * sy), f.score, lm))
        return nms(scaled)


# ---------------------------------------------------------------------------
# Identity embedder (CUDA onnxruntime) and model resolution
# ---------------------------------------------------------------------------

class FaceEmbedder:
    """CUDA 512-d L2-normalised embedder for 112x112 RGB crops."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.session = _cuda_onnx_session(self.model_path, ort)
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, crops_rgb: np.ndarray) -> np.ndarray:
        if len(crops_rgb) == 0:
            return np.zeros((0, 512), dtype=np.float64)
        x = (np.asarray(crops_rgb, dtype=np.float32) - 127.5) / 127.5
        x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        emb = self.session.run(None, {self.input_name: x})[0].astype(np.float64)
        return emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)


def model_search_dirs() -> list[Path]:
    dirs: list[Path] = []
    env = os.environ.get("NIRMAL_PROOF_MODEL_DIR")
    if env:
        dirs.append(Path(env))
    dirs.extend([
        REPO_ROOT / "models" / "identity",
        REPO_ROOT / "nirmal-core" / "models" / "restoration" / "specialists",
    ])
    return dirs


def resolve_yunet(explicit: Path | str | None, search_dirs: Sequence[Path] | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise GateError("model.yunet_missing", "setup", f"YuNet model not found: {path}",
                            "Pass --yunet with the path to face_detection_yunet_2023mar.onnx.")
        return path
    for d in (search_dirs if search_dirs is not None else model_search_dirs()):
        if (Path(d) / YUNET_NAME).is_file():
            return Path(d) / YUNET_NAME
    raise GateError("model.yunet_missing", "setup", f"{YUNET_NAME} not found in any model directory",
                    "Pass --yunet explicitly. The ground truth cannot be defined without YuNet.")


def resolve_embedder(explicit: Path | str | None,
                     search_dirs: Sequence[Path] | None = None) -> tuple[Path | None, str]:
    """Return ``(path, name)``; ``(None, "unavailable")`` only when no embedding ONNX exists on disk."""
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise GateError("model.embedder_missing", "setup", f"identity model not found: {path}",
                            "Pass an existing --embedder file or omit it to use the discovered model.")
        return path, path.name
    for d in (search_dirs if search_dirs is not None else model_search_dirs()):
        for name in EMBEDDER_NAMES:
            if (Path(d) / name).is_file():
                return Path(d) / name, name
    return None, UNAVAILABLE


# ---------------------------------------------------------------------------
# Sharpness, ring leak, temporal dip and crossfade ghost
# ---------------------------------------------------------------------------

def crop_sharpness(crop_rgb: np.ndarray) -> tuple[float, float]:
    """(Laplacian variance, high-frequency residual variance) of a crop's luma."""
    g = D.luma(crop_rgb)
    lap = float(ndimage.laplace(g, mode="reflect").var())
    hf = float((g - ndimage.gaussian_filter(g, 1.5)).var())
    return lap, hf


def leak_profile(restored: np.ndarray, original: np.ndarray, face_box: Sequence[float]) -> dict[str, dict]:
    """Block-lattice mosaic check on the 64px hair/head ring around a face.

    Each side strip (and the full ring union) is scored on the restored frame and
    on the original frame. A side leaks when the restored lattice is mosaic-like
    and clearly above the original's own lattice.
    """
    h, w = restored.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in face_box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    ex0, ey0 = max(0, x0 - RING_PX), max(0, y0 - RING_PX)
    ex1, ey1 = min(w, x1 + RING_PX), min(h, y1 + RING_PX)
    regions = {
        "left": (ex0, y0, x0, y1),
        "right": (x1, y0, ex1, y1),
        "top": (x0, ey0, x1, y0),
        "bottom": (x0, y1, x1, ey1),
        "ring_union": (ex0, ey0, ex1, ey1),
    }
    out: dict[str, dict] = {}
    for name, (a0, b0, a1, b1) in regions.items():
        if a1 - a0 < MIN_SIDE_PX or b1 - b0 < MIN_SIDE_PX:
            out[name] = {"lattice_restored": None, "lattice_original": None, "leak": False}
            continue
        lat_r = D.measure_block_lattice_energy(restored[b0:b1, a0:a1])
        lat_o = D.measure_block_lattice_energy(original[b0:b1, a0:a1])
        out[name] = {
            "lattice_restored": lat_r,
            "lattice_original": lat_o,
            "leak": bool(lat_r >= LEAK_LATTICE_MAX and lat_r - lat_o >= LEAK_EXCESS_MIN),
        }
    return out


def _local_dip(lap: np.ndarray, window: int = DIP_WINDOW) -> np.ndarray:
    """Sharpness relative to its local temporal median (a value < 1 is a dip)."""
    n = lap.shape[0]
    out = np.full(n, np.nan)
    for t in range(n):
        if not np.isfinite(lap[t]):
            continue
        seg = lap[max(0, t - window): t + window + 1]
        seg = seg[np.isfinite(seg)]
        out[t] = lap[t] / (float(np.median(seg)) + 1e-9)
    return out


def temporal_metrics(lap_restored: Sequence[float], lap_original: Sequence[float],
                     crops_restored: Sequence[np.ndarray | None],
                     crops_original: Sequence[np.ndarray | None]) -> dict[str, np.ndarray]:
    """Per-frame temporal dip ratio D_R/D_O and crossfade ghost GH over the primary track.

    GH(t) = mean|R_t - (R_{t-1}+R_{t+1})/2| / (mean|O_t - (O_{t-1}+O_{t+1})/2| + 1).
    A crossfade between two different states leaves a residual that the original's
    own motion does not, so GH rises well above 1 at the seam frame.
    """
    lap_r = np.asarray(lap_restored, dtype=np.float64)
    lap_o = np.asarray(lap_original, dtype=np.float64)
    n = lap_r.shape[0]
    d_r = _local_dip(lap_r)
    d_o = _local_dip(lap_o)
    safe_o = np.where(np.isfinite(d_o) & (d_o > 1e-9), d_o, 1.0)
    dip_ratio = np.where(np.isfinite(d_o) & (d_o > 1e-9), d_r / safe_o, np.nan)

    def gray(seq: Sequence[np.ndarray | None]) -> list[np.ndarray | None]:
        return [None if c is None else D.luma(c) for c in seq]

    gr, go = gray(crops_restored), gray(crops_original)
    ghost = np.full(n, np.nan)
    for t in range(1, n - 1):
        if any(g is None for g in (gr[t - 1], gr[t], gr[t + 1], go[t - 1], go[t], go[t + 1])):
            continue
        res_r = float(np.mean(np.abs(gr[t] - 0.5 * (gr[t - 1] + gr[t + 1]))))
        res_o = float(np.mean(np.abs(go[t] - 0.5 * (go[t - 1] + go[t + 1]))))
        ghost[t] = res_r / (res_o + 1.0)
    return {"dip_ratio": dip_ratio, "ghost": ghost}


def seam_report(seams: Sequence[int], dip_ratio: np.ndarray, ghost: np.ndarray) -> list[dict]:
    out = []
    n = ghost.shape[0]
    for s in seams:
        lo, hi = max(0, s - SEAM_WINDOW), min(n, s + SEAM_WINDOW + 1)
        g_win = ghost[lo:hi]
        d_win = dip_ratio[lo:hi]
        g_win = g_win[np.isfinite(g_win)]
        d_win = d_win[np.isfinite(d_win)]
        at = float(ghost[s]) if 0 <= s < n and np.isfinite(ghost[s]) else None
        out.append({
            "seam_frame": int(s),
            "window": [int(lo), int(hi - 1)],
            "ghost_at_seam": at,
            "ghost_max_window": float(g_win.max()) if g_win.size else None,
            "dip_ratio_min_window": float(d_win.min()) if d_win.size else None,
            "ghost_ok": bool(g_win.size and g_win.max() <= GHOST_MAX),
            "dip_ok": bool(d_win.size and d_win.min() >= DIP_RATIO_MIN),
        })
    return out


# ---------------------------------------------------------------------------
# Summaries and the gate checks
# ---------------------------------------------------------------------------

def summarize(values: Sequence[float | None]) -> dict:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "median": None, "p5": None, "p99": None, "min": None, "max": None}
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "p5": float(np.percentile(arr, 5)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _in_bucket(row: Mapping[str, Any], bucket: str) -> bool:
    return bool(row["shot1"]) if bucket == "shot1" else row["bucket"] == bucket


def _column(rows: Sequence[Mapping[str, Any]], key: str, frames_total: int) -> np.ndarray:
    out = np.full(frames_total, np.nan)
    for r in rows:
        if r[key] is not None:
            out[r["t"]] = r[key]
    return out


def evaluate_checks(rows: Sequence[Mapping[str, Any]], *, frames_total: int, frames_evaluated: int,
                    media: Mapping[str, Any], identity_model: str, anchor_index: int | None,
                    seams: Sequence[int], no_gt_frames: Sequence[int] = (),
                    unmatched_frames: Sequence[int] = ()) -> dict[str, Any]:
    """Apply every gate check. Empty samples fail; nothing passes by default.

    ``no_gt_frames``: frames where YuNet finds no face in the Original (no ground truth).
    ``unmatched_frames``: frames where the Restored has a face that matches no Original face.
    """
    checks: dict[str, dict] = {}

    def add(name: str, passed: bool, **detail: Any) -> None:
        checks[name] = {"pass": bool(passed), **detail}

    add("stride.all_frames_evaluated",
        frames_total > 0 and frames_evaluated == frames_total,
        stride=STRIDE, frames_total=frames_total, frames_evaluated=frames_evaluated,
        frames_skipped=frames_total - frames_evaluated)
    add("media.streams_match", bool(media.get("pass")), **{k: v for k, v in media.items() if k != "pass"})
    add("identity.model_available", identity_model != UNAVAILABLE, identity_model=identity_model)
    add("coverage.ground_truth_face_every_frame", not no_gt_frames,
        frames_without_ground_truth=len(no_gt_frames), first_frames=list(no_gt_frames[:50]))
    add("identity.no_unmatched_restored_faces", not unmatched_frames,
        frames_with_unmatched_restored=len(unmatched_frames), first_frames=list(unmatched_frames[:50]))

    face_rows = list(rows)
    missing = [r for r in face_rows if not r["restored_found"]]
    add("identity.restored_face_found", not missing,
        missing_count=len(missing), first_missing=[[r["t"], r["face_index"]] for r in missing[:20]])
    add("identity.anchor_available", anchor_index is not None, anchor_index=anchor_index)

    found = [r for r in face_rows if r["restored_found"]]
    gt_stats = summarize([r["sim_gt"] for r in found])
    add("identity.sim_gt.min", gt_stats["n"] > 0 and gt_stats["min"] >= ID_SIM_GT_MIN,
        value=gt_stats["min"], threshold=ID_SIM_GT_MIN, n=gt_stats["n"])

    for bucket in BUCKETS:
        members = [r for r in found if _in_bucket(r, bucket)]
        gt = summarize([r["sim_gt"] for r in members])
        add(f"identity.sim_gt.{bucket}.p5", gt["n"] > 0 and gt["p5"] >= ID_SIM_P5_MIN,
            threshold=ID_SIM_P5_MIN, **gt)
        an = summarize([r["sim_anchor"] for r in members])
        add(f"identity.sim_anchor.{bucket}.p5", an["n"] > 0 and an["p5"] >= ID_SIM_P5_MIN,
            threshold=ID_SIM_P5_MIN, **an)
        lap = summarize([r["lap_ratio"] for r in members])
        add(f"sharpness.{bucket}.lap_ratio",
            lap["n"] > 0 and lap["p5"] >= LAP_FLOOR and lap["p99"] <= LAP_CEIL,
            floor_p5=LAP_FLOOR, ceil_p99=LAP_CEIL, **lap)
        hf = summarize([r["hf_ratio"] for r in members])
        add(f"sharpness.{bucket}.hf_ratio",
            hf["n"] > 0 and hf["p5"] >= HF_FLOOR and hf["p99"] <= HF_CEIL,
            floor_p5=HF_FLOOR, ceil_p99=HF_CEIL, **hf)

    primary = [r for r in found if r["primary"]]
    dip = summarize([r["dip_ratio"] for r in primary])
    add("temporal.dip_ratio.min", dip["n"] > 0 and dip["min"] >= DIP_RATIO_MIN,
        threshold=DIP_RATIO_MIN, **dip)
    ghost = summarize([r["ghost"] for r in primary])
    add("temporal.ghost.max", ghost["n"] > 0 and ghost["max"] <= GHOST_MAX,
        threshold=GHOST_MAX, **ghost)

    seam_rows = seam_report(seams, _column(primary, "dip_ratio", frames_total),
                            _column(primary, "ghost", frames_total))
    for s in seam_rows:
        add(f"seam.{s['seam_frame']}.ghost", s["ghost_ok"], **s)
        add(f"seam.{s['seam_frame']}.dip", s["dip_ok"], **s)

    leaky = [r for r in face_rows if r["leak_any"]]
    add("leak.ring.flagged_frames", not leaky,
        flagged_rows=len(leaky),
        sides={side: sorted({r["t"] for r in face_rows if r.get(f"leak_{side}")})[:50] for side in LEAK_SIDES},
        first_flagged=[r["t"] for r in leaky[:50]])

    failed = sorted(k for k, v in checks.items() if not v["pass"])
    return {"checks": checks, "failed": failed, "pass": not failed, "seams": seam_rows}


# ---------------------------------------------------------------------------
# Media probing and streaming
# ---------------------------------------------------------------------------

def probe_video(path: Path) -> dict:
    proc = run_command([
        FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,pix_fmt,color_space,color_range,color_primaries,color_transfer,avg_frame_rate",
        "-of", "json", str(path),
    ])
    if proc.returncode != 0 or not proc.stdout.strip():
        raise GateError("media.probe_failed", "probe", f"ffprobe failed for {path.name}: {proc.stderr.strip()[-300:]}",
                        "Check that the file is a readable video and that ffprobe is on PATH.")
    streams = json.loads(proc.stdout).get("streams") or []
    if not streams:
        raise GateError("media.no_video", "probe", f"no video stream in {path.name}",
                        "Provide an encoded video file.")
    return streams[0]


def iter_video_frames(path: Path) -> Iterator[tuple[np.ndarray, float | None]]:
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            pts = None if frame.pts is None else float(frame.pts * stream.time_base)
            yield frame.to_ndarray(format="rgb24"), pts
    finally:
        container.close()


def _thumb(frame_rgb: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(frame_rgb).convert("L").resize((32, 18), Image.BILINEAR), dtype=np.float32)


def _strictly_increasing(values: Sequence[float | None]) -> bool:
    seq = [v for v in values if v is not None]
    return all(b > a for a, b in zip(seq, seq[1:]))


def _media_checks(probes: Mapping[str, dict], counts: Mapping[str, int], pts_ok: Mapping[str, bool]) -> dict:
    keys = ("width", "height", "color_space", "color_range", "color_primaries", "color_transfer")
    values = {name: {k: probes[name].get(k) for k in keys} for name in probes}
    base = values["mosaic"]
    same = values["restored"] == base
    counts_equal = len(set(counts.values())) == 1
    untagged = base.get("color_space") in (None, "", "unknown")
    passed = same and counts_equal and all(pts_ok.values()) and not untagged
    return {"pass": passed, "stream_properties": values, "decoded_frame_counts": dict(counts),
            "pts_strictly_increasing": dict(pts_ok), "color_tagged": not untagged,
            "frame_counts_equal": counts_equal, "properties_equal": same}


# ---------------------------------------------------------------------------
# Per-frame analysis
# ---------------------------------------------------------------------------

def _face_rows(t: int, pts: float | None, shot: int, orig: np.ndarray, mos: np.ndarray, rest: np.ndarray,
               faces_o: list[Face], faces_r: list[Face], embed: Callable[[np.ndarray], np.ndarray],
               emb_store: list[np.ndarray], crop_store: list[tuple], rows: list[dict]) -> tuple[int | None, int]:
    """Append one row per original face.

    Returns ``(primary_row_index, unmatched_restored_count)``. The primary row is the
    largest original face. ``unmatched_restored_count`` counts restored faces that
    match no original face (hallucinated or displaced identities).
    """
    if not faces_o:
        return None, len(faces_r)
    o_crops: list[np.ndarray] = []
    r_crops: list[np.ndarray] = []
    matched: list[tuple[Face, Face | None, float]] = []
    used_r: set[int] = set()
    for fo in faces_o:
        best, best_iou, best_j = None, 0.0, -1
        for j, fr in enumerate(faces_r):
            iou = _iou(fo.box, fr.box)
            if iou > best_iou:
                best, best_iou, best_j = fr, iou, j
        if best is not None and best_iou < MATCH_IOU_MIN:
            best = None
        if best is not None:
            used_r.add(best_j)
        matched.append((fo, best, best_iou))
        o_crops.append(align_crop(orig, fo.landmarks))
        if best is not None:
            r_crops.append(align_crop(rest, best.landmarks))
    unmatched = len(faces_r) - len(used_r)

    emb_o = embed(np.stack(o_crops))
    emb_r = embed(np.stack(r_crops)) if r_crops else np.zeros((0, 512))
    ri = 0
    primary_index = max(
        range(len(matched)),
        key=lambda idx: (
            max(0.0, matched[idx][0].box[2] - matched[idx][0].box[0])
            * max(0.0, matched[idx][0].box[3] - matched[idx][0].box[1])
        ),
    )
    primary_row: int | None = None
    for fi, (fo, fr, iou) in enumerate(matched):
        o_crop = o_crops[fi]
        m_crop = align_crop(mos, fo.landmarks)
        lap_o, hf_o = crop_sharpness(o_crop)
        row: dict[str, Any] = {
            "t": t, "pts_s": pts, "face_index": fi, "primary": fi == primary_index, "shot_index": shot,
            "shot1": shot == 0, "bucket": scale_bucket(fo.box), "geom_px": round(geom_mean(fo.box), 2),
            "angled": is_angled(fo.landmarks), "det_score_original": round(fo.score, 4),
            "box": [round(v, 2) for v in fo.box], "restored_found": fr is not None,
            "restored_iou": round(iou, 4), "restored_det_score": None,
            "sim_gt": None, "sim_anchor": None, "lap_original": lap_o, "lap_restored": None,
            "lap_ratio": None, "hf_original": hf_o, "hf_restored": None, "hf_ratio": None,
            "dip_ratio": None, "ghost": None, "severity": None, "_emb": -1,
        }
        r_crop = None
        if fr is not None:
            r_crop = r_crops[ri]
            row["restored_det_score"] = round(fr.score, 4)
            emb_store.append(emb_r[ri])
            row["_emb"] = len(emb_store) - 1
            lap_r, hf_r = crop_sharpness(r_crop)
            row["lap_restored"] = lap_r
            row["hf_restored"] = hf_r
            row["lap_ratio"] = lap_r / max(lap_o, 1e-9)
            row["hf_ratio"] = hf_r / max(hf_o, 1e-9)
            row["sim_gt"] = float(np.dot(emb_r[ri], emb_o[fi]))
            ri += 1
        leaks = leak_profile(rest, orig, fo.box)
        any_leak = False
        for side in LEAK_SIDES:
            info = leaks[side]
            row[f"leak_{side}_lattice_restored"] = info["lattice_restored"]
            row[f"leak_{side}_lattice_original"] = info["lattice_original"]
            row[f"leak_{side}"] = info["leak"]
            any_leak = any_leak or info["leak"]
        row["leak_any"] = any_leak
        rows.append(row)
        crop_store.append((o_crop, m_crop, r_crop))
        if fi == primary_index:
            primary_row = len(rows) - 1
    return primary_row, unmatched


def run_gate(original: Path | str, mosaic: Path | str, restored: Path | str, *, out_dir: Path | str,
             seams: Sequence[int] = (), yunet_model: Path | str | None = None,
             embedder_model: Path | str | None = None) -> dict[str, Any]:
    """Stream all three videos, compute every metric, write the proof pack and return the report."""
    paths = {"original": Path(original), "mosaic": Path(mosaic), "restored": Path(restored)}
    for name, p in paths.items():
        if not p.is_file():
            raise GateError("media.missing", "setup", f"{name} video not found: {p}",
                            "Pass an existing file for --original, --mosaic and --restored.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    probes = {name: probe_video(p) for name, p in paths.items()}
    yunet_path = resolve_yunet(yunet_model)
    emb_path, emb_name = resolve_embedder(embedder_model)
    yunet = YuNetDetector(yunet_path)
    embedder = FaceEmbedder(emb_path) if emb_path is not None else None
    embed: Callable[[np.ndarray], np.ndarray] = (
        embedder.embed if embedder is not None else (lambda crops: np.zeros((len(crops), 512)))
    )

    rows: list[dict] = []
    crop_store: list[tuple] = []
    emb_store: list[np.ndarray] = []
    primary_row_by_t: dict[int, int] = {}
    no_gt_frames: list[int] = []
    unmatched_frames: list[int] = []
    pts_seen: dict[str, list[float | None]] = {"original": [], "mosaic": [], "restored": []}
    counts = {"original": 0, "mosaic": 0, "restored": 0}
    evaluated = 0
    total = 0
    shot = 0
    prev_thumb: np.ndarray | None = None

    gens = [iter_video_frames(paths[k]) for k in ("original", "mosaic", "restored")]
    for t, items in enumerate(zip_longest(*gens)):
        total = t + 1
        for name, item in zip(("original", "mosaic", "restored"), items):
            if item is not None:
                counts[name] += 1
                pts_seen[name].append(item[1])
        if any(item is None for item in items):
            continue
        (orig, pts), (mos, _), (rest, _) = items
        thumb = _thumb(orig)
        if prev_thumb is not None and float(np.mean(np.abs(thumb - prev_thumb))) > SHOT_CUT_MEAN_DIFF:
            shot += 1
        prev_thumb = thumb
        faces_o = yunet.detect(orig)
        faces_r = yunet.detect(rest)
        if not faces_o:
            no_gt_frames.append(t)
        prim, unmatched = _face_rows(t, pts, shot, orig, mos, rest, faces_o, faces_r, embed,
                                     emb_store, crop_store, rows)
        if unmatched:
            unmatched_frames.append(t)
        if prim is not None:
            primary_row_by_t[t] = prim
        evaluated += 1

    # Identity anchor: sharpest close-up, chosen by ORIGINAL sharpness.
    anchor_candidates = [i for i, r in enumerate(rows) if r["restored_found"] and r["bucket"] == "close_up"]
    anchor_index = max(anchor_candidates, key=lambda i: rows[i]["lap_original"]) if anchor_candidates else None
    anchor_emb = emb_store[rows[anchor_index]["_emb"]] if anchor_index is not None else None
    for r in rows:
        if r["restored_found"] and anchor_emb is not None:
            r["sim_anchor"] = float(np.dot(emb_store[r["_emb"]], anchor_emb))

    # Temporal dip and ghost on the primary track (largest face per frame).
    lap_r_track = np.full(total, np.nan)
    lap_o_track = np.full(total, np.nan)
    crops_r_track: list[np.ndarray | None] = [None] * total
    crops_o_track: list[np.ndarray | None] = [None] * total
    for t, idx in primary_row_by_t.items():
        r = rows[idx]
        o_c, _, r_c = crop_store[idx]
        lap_o_track[t] = r["lap_original"]
        crops_o_track[t] = o_c
        if r["restored_found"]:
            lap_r_track[t] = r["lap_restored"]
            crops_r_track[t] = r_c
    temporal = temporal_metrics(lap_r_track, lap_o_track, crops_r_track, crops_o_track)
    for t, idx in primary_row_by_t.items():
        rows[idx]["dip_ratio"] = _nan_none(temporal["dip_ratio"][t])
        rows[idx]["ghost"] = _nan_none(temporal["ghost"][t])

    for r in rows:
        r["severity"] = _severity(r)

    pts_ok = {k: _strictly_increasing(v) for k, v in pts_seen.items()}
    media = _media_checks(probes, counts, pts_ok)
    frames_total = max(counts.values()) if counts else 0
    gate = evaluate_checks(
        rows, frames_total=frames_total, frames_evaluated=evaluated, media=media,
        identity_model=emb_name, anchor_index=anchor_index, seams=list(seams),
        no_gt_frames=no_gt_frames, unmatched_frames=unmatched_frames,
    )

    fps = _fps(probes["original"])
    dense_step = max(1, int(round(DENSE_EVERY_S * fps)))
    dense_ts = list(range(0, total, dense_step))[:DENSE_ROWS]
    dense_entries = [_entry(rows, crop_store, primary_row_by_t.get(t), t, fps) for t in dense_ts]
    dense_info = render_face_sheet(dense_entries, out / DENSE_FILE,
                                   title=f"dense: {len(dense_entries)} rows, every {dense_step} frames")
    worst_idx = sorted(range(len(rows)), key=lambda i: (-rows[i]["severity"], rows[i]["t"]))[:WORST_ROWS]
    worst_entries = [_entry_row(rows, crop_store, i, fps) for i in worst_idx]
    worst_info = render_face_sheet(worst_entries, out / WORST_FILE,
                                   title=f"worst {len(worst_entries)} rows by severity")
    manifest_path = out / MANIFEST_FILE
    _write_manifest(rows, manifest_path)

    report = {
        "schema": SCHEMA,
        "stride": STRIDE,
        "frames_total": frames_total,
        "frames_evaluated": evaluated,
        "frames_skipped": frames_total - evaluated,
        "faces_total": len(rows),
        "faces_restored_found": sum(1 for r in rows if r["restored_found"]),
        "frames_without_ground_truth_face": no_gt_frames,
        "frames_with_unmatched_restored_face": unmatched_frames,
        "identity_model": emb_name,
        "identity_model_sha256": sha256_file(emb_path) if emb_path is not None else None,
        "yunet_model": yunet_path.name,
        "yunet_model_sha256": sha256_file(yunet_path),
        "onnx_inference": {
            "requested_provider": "CUDAExecutionProvider",
            "yunet_session_providers": list(yunet.session.get_providers()),
            "identity_session_providers": (
                list(embedder.session.get_providers()) if embedder is not None else []
            ),
        },
        "inputs": {k: {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
                   for k, p in paths.items()},
        "media": media,
        "thresholds": THRESHOLDS,
        "anchor": None if anchor_index is None else {
            "t": rows[anchor_index]["t"], "lap_original": rows[anchor_index]["lap_original"]},
        "buckets": _bucket_report(rows),
        "checks": gate["checks"],
        "failed_checks": gate["failed"],
        "seams": gate["seams"],
        "worst_frames": [{"t": rows[i]["t"], "face_index": rows[i]["face_index"], "severity": rows[i]["severity"]}
                         for i in worst_idx],
        "proof_pack": {"dense_48": dense_info, "worst12": worst_info, "manifest": manifest_path.name},
        "verdict": "PASS" if gate["pass"] else "FAIL",
        "pass": gate["pass"],
    }
    (out / REPORT_FILE).write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    return report


def _nan_none(value: float) -> float | None:
    return None if value is None or not np.isfinite(value) else float(value)


def _severity(r: Mapping[str, Any]) -> float:
    if not r["restored_found"]:
        return 100.0
    s = max(0.0, 1.0 - r["sim_gt"])
    if r["sim_anchor"] is not None:
        s += max(0.0, 1.0 - r["sim_anchor"])
    s += max(0.0, LAP_FLOOR - r["lap_ratio"]) + max(0.0, r["lap_ratio"] - LAP_CEIL)
    s += max(0.0, HF_FLOOR - r["hf_ratio"]) + max(0.0, r["hf_ratio"] - HF_CEIL)
    if r["ghost"] is not None:
        s += max(0.0, r["ghost"] - GHOST_MAX)
    if r["dip_ratio"] is not None:
        s += max(0.0, DIP_RATIO_MIN - r["dip_ratio"])
    s += 1.0 if r["leak_any"] else 0.0
    return float(s)


def _fps(stream: Mapping[str, Any]) -> float:
    rate = str(stream.get("avg_frame_rate") or "")
    try:
        num, den = rate.split("/")
        value = float(num) / float(den)
        return value if value > 0 else 24.0
    except (ValueError, ZeroDivisionError):
        return 24.0


def _entry(rows: Sequence[Mapping[str, Any]], crop_store: Sequence[tuple], row_idx: int | None,
           t: int, fps: float) -> dict:
    if row_idx is None:
        return {"label": f"t={t} ({t / fps:.2f}s)\nNO FACE in original", "O": None, "M": None, "R": None}
    return _entry_row(rows, crop_store, row_idx, fps)


def _entry_row(rows: Sequence[Mapping[str, Any]], crop_store: Sequence[tuple], idx: int, fps: float) -> dict:
    r = rows[idx]
    o_c, m_c, r_c = crop_store[idx]
    sim_gt = "n/a" if r["sim_gt"] is None else f"{r['sim_gt']:.3f}"
    sim_an = "n/a" if r["sim_anchor"] is None else f"{r['sim_anchor']:.3f}"
    lap = "n/a" if r["lap_ratio"] is None else f"{r['lap_ratio']:.2f}"
    flags = []
    if r["shot1"]:
        flags.append("shot1")
    if not r["restored_found"]:
        flags.append("NO RESTORED FACE")
    if r["leak_any"]:
        flags.append("LEAK")
    label = (f"t={r['t']} ({r['t'] / fps:.2f}s) face {r['face_index']}\n"
             f"sim_gt={sim_gt}  sim_anchor={sim_an}\n"
             f"lap_ratio={lap}  bucket={r['bucket']}\n"
             + " ".join(flags))
    return {"label": label, "O": o_c, "M": m_c, "R": r_c}


def _panel(arr: np.ndarray | None) -> np.ndarray:
    if arr is None:
        return np.full((CROP, CROP, 3), 60, dtype=np.uint8)
    return arr


def render_face_sheet(entries: Sequence[Mapping[str, Any]], path: Path, *, title: str,
                      label_w: int = 360, margin: int = 4) -> dict:
    """Rows of Original | Mosaic | Restored | 4x zoom (centre 28 px) | |Diff vs Orig| x3."""
    header_h = 36
    cols = 5
    width = label_w + cols * (CROP + margin) + margin
    height = header_h + max(len(entries), 1) * (CROP + margin) + margin
    canvas = Image.new("RGB", (width, height), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), f"{title} | Original | Mosaic | Restored | 4x | Diff vs Orig", fill=(235, 235, 235))
    for i, entry in enumerate(entries):
        y = header_h + margin + i * (CROP + margin)
        draw.multiline_text((8, y + 4), entry["label"], fill=(230, 230, 230), spacing=4)
        o = _panel(entry.get("O"))
        m = _panel(entry.get("M"))
        r = _panel(entry.get("R"))
        zoom = np.asarray(Image.fromarray(r[42:70, 42:70]).resize((CROP, CROP), Image.NEAREST))
        if entry.get("O") is None or entry.get("R") is None:
            diff = np.full((CROP, CROP, 3), 60, dtype=np.uint8)
        else:
            diff = np.clip(np.abs(r.astype(np.int16) - o.astype(np.int16)) * 3, 0, 255).astype(np.uint8)
        for j, panel in enumerate([o, m, r, zoom, diff]):
            x = label_w + margin + j * (CROP + margin)
            canvas.paste(Image.fromarray(panel), (x, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    data = path.read_bytes()
    return {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            "size": [width, height], "rows": len(entries)}


def _write_manifest(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    fields: list[str] = []
    for r in rows:
        for k in r:
            if not k.startswith("_") and k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def _bucket_report(rows: Sequence[Mapping[str, Any]]) -> dict:
    out: dict[str, dict] = {}
    for bucket in BUCKETS:
        members = [r for r in rows if r["restored_found"] and _in_bucket(r, bucket)]
        worst = sorted(members, key=lambda r: r["sim_gt"])[:5]
        out[bucket] = {
            "sim_gt": summarize([r["sim_gt"] for r in members]),
            "sim_anchor": summarize([r["sim_anchor"] for r in members]),
            "lap_ratio": summarize([r["lap_ratio"] for r in members]),
            "hf_ratio": summarize([r["hf_ratio"] for r in members]),
            "worst_sim_gt_frames": [[r["t"], r["face_index"], r["sim_gt"]] for r in worst],
        }
    return out


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(float(value)) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="All-577-frame face identity / sharpness / leak gate.")
    parser.add_argument("--original", required=True, help="clean reference video (defines ground truth)")
    parser.add_argument("--mosaic", required=True, help="degraded input video")
    parser.add_argument("--restored", required=True, help="restored output under test")
    parser.add_argument("--out-dir", required=True, help="directory for the proof pack")
    parser.add_argument("--seams", required=True,
                        help="comma-separated LTX window seam frame indices; empty string for none")
    parser.add_argument("--yunet", default=None, help="path to face_detection_yunet_2023mar.onnx")
    parser.add_argument("--embedder", default=None, help="path to edgeface_base.onnx or arcface_w600k_r50.onnx")
    args = parser.parse_args(argv)
    seams = [int(s) for s in args.seams.split(",") if s.strip()]
    try:
        report = run_gate(args.original, args.mosaic, args.restored, out_dir=args.out_dir, seams=seams,
                          yunet_model=args.yunet, embedder_model=args.embedder)
    except GateError as err:
        print(json.dumps({"error": err.envelope}, indent=2))
        return 2
    print(json.dumps({
        "verdict": report["verdict"],
        "frames_total": report["frames_total"],
        "frames_evaluated": report["frames_evaluated"],
        "identity_model": report["identity_model"],
        "failed_checks": report["failed_checks"],
        "report": str(Path(args.out_dir) / REPORT_FILE),
    }, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
