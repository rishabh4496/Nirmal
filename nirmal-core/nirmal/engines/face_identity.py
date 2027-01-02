"""Local, five-point-aligned face identity tools for Nirmal's Pass 2.

The module deliberately keeps model inputs and outputs as NumPy arrays. ONNX
Runtime sessions are local, and the optional PyTorch restorer remains behind
``FaceRestorerClient`` so tensors and model objects never cross process edges.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Sequence

import numpy as np
from scipy import ndimage


logger = logging.getLogger(__name__)


ARCFACE_112_TEMPLATE = np.asarray(
    [
        (38.2946, 51.6963),
        (73.5318, 51.5014),
        (56.0252, 71.7366),
        (41.5493, 92.3655),
        (70.7299, 92.2041),
    ],
    dtype=np.float64,
)
SWAP_256_TEMPLATE = ARCFACE_112_TEMPLATE * (256.0 / 112.0)
# FaceFusion's arcface_128 normalized template scaled to 256x256 (verified 0.82 px
# self-swap MAE on hyperswap_1a_256.onnx vs 5.45 px for arcface_112).
HYPERSWAP_256_TEMPLATE = np.asarray(
    [
        (0.36167656, 0.40387734),
        (0.63696719, 0.40235469),
        (0.50019687, 0.56044219),
        (0.38710391, 0.72160547),
        (0.61507734, 0.72034453),
    ],
    dtype=np.float64,
) * 256.0
# FaceFusion's FFHQ alignment is also used by some 256px swapper exports.
GHOST_256_TEMPLATE = np.asarray(
    [
        (192.98138, 239.94708),
        (318.90277, 240.19360),
        (256.63416, 314.01935),
        (201.26117, 371.41043),
        (313.08905, 371.15118),
    ],
    dtype=np.float64,
) * 0.5
FFHQ_512_TEMPLATE = np.asarray(
    [
        (192.98138, 239.94708),
        (318.90277, 240.19360),
        (256.63416, 314.01935),
        (201.26117, 371.41043),
        (313.08905, 371.15118),
    ],
    dtype=np.float64,
)
for _template in (
    ARCFACE_112_TEMPLATE,
    SWAP_256_TEMPLATE,
    HYPERSWAP_256_TEMPLATE,
    GHOST_256_TEMPLATE,
    FFHQ_512_TEMPLATE,
):
    _template.setflags(write=False)

FaceTemplate = Literal["arcface112", "swap256", "hyperswap256", "ghost256", "ffhq512"]
_TEMPLATES: dict[str, tuple[np.ndarray, tuple[int, int]]] = {
    "arcface112": (ARCFACE_112_TEMPLATE, (112, 112)),
    "arcface_112": (ARCFACE_112_TEMPLATE, (112, 112)),
    "swap256": (SWAP_256_TEMPLATE, (256, 256)),
    "hyperswap256": (HYPERSWAP_256_TEMPLATE, (256, 256)),
    "hyperswap_1a_256": (HYPERSWAP_256_TEMPLATE, (256, 256)),
    "ghost256": (GHOST_256_TEMPLATE, (256, 256)),
    "ghost_2_256": (GHOST_256_TEMPLATE, (256, 256)),
    "ffhq512": (FFHQ_512_TEMPLATE, (512, 512)),
    "ffhq_512": (FFHQ_512_TEMPLATE, (512, 512)),
}


def get_face_template(template: FaceTemplate | str | np.ndarray) -> np.ndarray:
    """Return a validated copy of a named or caller-provided five-point template."""
    if isinstance(template, str):
        try:
            return _TEMPLATES[template.casefold()][0].copy()
        except KeyError as exc:
            choices = ", ".join(sorted({key for key in _TEMPLATES if "_" not in key}))
            raise ValueError(f"Unknown face template {template!r}; choose one of {choices}.") from exc
    points = np.asarray(template, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("A face template must contain five finite (x, y) points.")
    return points.copy()


def estimate_similarity_transform(
    source_points: np.ndarray,
    destination_points: np.ndarray,
) -> np.ndarray:
    """Estimate the source-to-destination 2D similarity transform by Umeyama SVD.

    The returned 2x3 matrix applies ``destination = A @ source + t`` to column
    ``(x, y)`` points. Reflections are excluded, matching face alignment use.
    """
    source = np.asarray(source_points, dtype=np.float64)
    destination = np.asarray(destination_points, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 2 or source.shape != destination.shape:
        raise ValueError("source_points and destination_points must have matching Nx2 shapes.")
    if source.shape[0] < 2 or not np.isfinite(source).all() or not np.isfinite(destination).all():
        raise ValueError("At least two finite point pairs are required.")
    source_mean = source.mean(axis=0)
    destination_mean = destination.mean(axis=0)
    source_centered = source - source_mean
    destination_centered = destination - destination_mean
    source_variance = float(np.sum(source_centered * source_centered) / source.shape[0])
    if source_variance <= np.finfo(np.float64).eps:
        raise ValueError("source_points do not define a non-degenerate similarity transform.")
    covariance = destination_centered.T @ source_centered / source.shape[0]
    left, singular_values, right_t = np.linalg.svd(covariance)
    sign = np.ones(2, dtype=np.float64)
    if np.linalg.det(left) * np.linalg.det(right_t) < 0.0:
        sign[-1] = -1.0
    rotation = left @ np.diag(sign) @ right_t
    scale = float(np.dot(singular_values, sign) / source_variance)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Point pairs do not define a positive-scale similarity transform.")
    linear = scale * rotation
    translation = destination_mean - linear @ source_mean
    return np.column_stack((linear, translation))


def _matrix3(transform: np.ndarray) -> np.ndarray:
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape == (2, 3):
        result = np.eye(3, dtype=np.float64)
        result[:2, :] = matrix
    elif matrix.shape == (3, 3):
        result = matrix.copy()
    else:
        raise ValueError("transform must have shape (2, 3) or (3, 3).")
    if not np.isfinite(result).all() or abs(float(np.linalg.det(result))) <= np.finfo(float).eps:
        raise ValueError("transform must be finite and invertible.")
    return result


def _default_onnx_providers(device: str = "auto") -> tuple[str, ...]:
    """Prefer ORT CUDA only when both the provider and the PyTorch runtime are ready."""
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")
    if device == "cpu":
        return ("CPUExecutionProvider",)
    try:
        import onnxruntime as ort
        import torch
        provider_available = "CUDAExecutionProvider" in ort.get_available_providers()
        cuda_available = torch.cuda.is_available()
    except Exception as exc:
        if device == "cuda":
            raise RuntimeError("ONNX CUDA execution was explicitly requested but is unavailable.") from exc
        logger.warning("ONNX CUDA execution is unavailable; using the CPU fallback: %s", exc)
        return ("CPUExecutionProvider",)
    if provider_available and cuda_available:
        return ("CUDAExecutionProvider", "CPUExecutionProvider")
    if device == "cuda":
        raise RuntimeError("ONNX CUDA execution was explicitly requested but the CUDA provider or runtime is unavailable.")
    logger.warning("ONNX CUDA execution is unavailable; using the CPU fallback.")
    return ("CPUExecutionProvider",)


def _ensure_ort_cuda_dlls() -> None:
    """Load PyTorch's CUDA DLLs before ORT tries to initialize its CUDA provider."""
    try:
        import torch  # noqa: F401
        return
    except Exception:
        pass
    try:
        import onnxruntime as ort

        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            preload(cuda=True, cudnn=True)
    except Exception:
        # ORT may already have loaded CUDA libraries or be a CPU-only build.
        pass


def _release_cuda_allocations() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _session_providers(session: object, requested: Sequence[str] | None = None) -> tuple[str, ...]:
    get_providers = getattr(session, "get_providers", None)
    if callable(get_providers):
        try:
            return tuple(str(provider) for provider in get_providers())
        except Exception:
            pass
    return tuple(requested or ())


def _affine_warp(
    image: np.ndarray,
    source_to_destination: np.ndarray,
    output_shape: tuple[int, int],
    *,
    order: int,
    cval: float,
    device: str = "auto",
) -> np.ndarray:
    source = np.asarray(image)
    if source.ndim not in (2, 3):
        raise ValueError("Affine warping expects an HxW or HxWxC array.")
    height, width = (int(output_shape[0]), int(output_shape[1]))
    if height < 1 or width < 1:
        raise ValueError("Warp output dimensions must be positive.")
    if order not in (0, 1, 2, 3, 4, 5):
        raise ValueError("Interpolation order must be between 0 and 5.")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")
    if device == "cuda" and order not in (1, 3):
        raise RuntimeError("CUDA affine warping only supports interpolation orders 1 and 3.")
    inverse = np.linalg.inv(_matrix3(source_to_destination))
    xy_matrix, xy_offset = inverse[:2, :2], inverse[:2, 2]
    if device != "cpu" and order in (1, 3):
        try:
            import torch
            import torch.nn.functional as functional

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable for affine warping.")
            source_height, source_width = source.shape[:2]
            source_channels = source[..., None] if source.ndim == 2 else source
            tensor = torch.as_tensor(
                np.ascontiguousarray(source_channels.transpose(2, 0, 1)[None]),
                dtype=torch.float32,
                device="cuda",
            )
            out_y, out_x = torch.meshgrid(
                torch.arange(height, dtype=torch.float32, device="cuda"),
                torch.arange(width, dtype=torch.float32, device="cuda"),
                indexing="ij",
            )
            source_x = inverse[0, 0] * out_x + inverse[0, 1] * out_y + inverse[0, 2]
            source_y = inverse[1, 0] * out_x + inverse[1, 1] * out_y + inverse[1, 2]
            # grid_sample's align_corners mapping sends source pixel centers 0 and W-1 to -1 and +1.
            grid_x = 2.0 * source_x / (source_width - 1) - 1.0 if source_width > 1 else torch.zeros_like(source_x)
            grid_y = 2.0 * source_y / (source_height - 1) - 1.0 if source_height > 1 else torch.zeros_like(source_y)
            grid = torch.stack((grid_x, grid_y), dim=-1)[None]
            if cval != 0.0:
                # Subtract and restore cval so zero padding represents the requested constant.
                tensor = tensor - float(cval)
            mode = "bilinear" if order == 1 else "bicubic"
            sampled = functional.grid_sample(
                tensor,
                grid,
                mode=mode,
                padding_mode="zeros",
                align_corners=True,
            )
            sampled = sampled + float(cval)
            inside = (
                (source_x >= 0.0)
                & (source_x <= source_width - 1)
                & (source_y >= 0.0)
                & (source_y <= source_height - 1)
            )
            sampled = torch.where(inside[None, None], sampled, float(cval))
            result = sampled[0].permute(1, 2, 0).cpu().numpy()
            if source.ndim == 2:
                result = result[..., 0]
            if np.issubdtype(source.dtype, np.integer):
                limits = np.iinfo(source.dtype)
                return np.clip(np.rint(result), limits.min, limits.max).astype(source.dtype)
            return result.astype(source.dtype, copy=False)
        except Exception:
            if device == "cuda":
                raise RuntimeError("CUDA affine warping was explicitly requested but failed.") from None
            logger.warning("CUDA affine warping is unavailable; using the CPU fallback.", exc_info=True)
    # scipy.ndimage addresses arrays in (y, x) order; transforms are (x, y).
    matrix_yx = xy_matrix[[1, 0]][:, [1, 0]]
    offset_yx = xy_offset[[1, 0]]

    def warp_channel(channel: np.ndarray) -> np.ndarray:
        return ndimage.affine_transform(
            np.asarray(channel, dtype=np.float64),
            matrix=matrix_yx,
            offset=offset_yx,
            output_shape=(height, width),
            order=order,
            mode="constant",
            cval=float(cval),
            prefilter=order > 1,
        )

    if source.ndim == 2:
        result = warp_channel(source)
    else:
        result = np.stack([warp_channel(source[..., channel]) for channel in range(source.shape[2])], axis=2)
    if np.issubdtype(source.dtype, np.integer):
        limits = np.iinfo(source.dtype)
        return np.clip(np.rint(result), limits.min, limits.max).astype(source.dtype)
    return result.astype(source.dtype, copy=False)


def _template_for_size(
    template: FaceTemplate | str | np.ndarray,
    output_size: int | tuple[int, int] | None,
) -> tuple[np.ndarray, tuple[int, int]]:
    if isinstance(template, str):
        try:
            points, native_shape = _TEMPLATES[template.casefold()]
        except KeyError as exc:
            get_face_template(template)  # raise the public, descriptive error
            raise exc
        target = points.copy()
    else:
        target = get_face_template(template)
        native_shape = (
            max(1, int(math.ceil(float(target[:, 1].max()) + 1.0))),
            max(1, int(math.ceil(float(target[:, 0].max()) + 1.0))),
        )
    if output_size is None:
        return target, native_shape
    if isinstance(output_size, int):
        output_height = output_width = int(output_size)
    else:
        output_height, output_width = int(output_size[0]), int(output_size[1])
    if output_height < 1 or output_width < 1:
        raise ValueError("output_size dimensions must be positive.")
    scale = np.asarray([output_width / native_shape[1], output_height / native_shape[0]])
    target *= scale
    return target, (output_height, output_width)


def warp_face_5pt(
    image: np.ndarray,
    landmarks_5pt: np.ndarray,
    template: FaceTemplate | str | np.ndarray = "arcface112",
    *,
    output_size: int | tuple[int, int] | None = None,
    order: int = 3,
    cval: float = 0.0,
    return_transform: bool = False,
    device: str = "auto",
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Align an image's five landmarks to a canonical template.

    ``landmarks_5pt`` and templates use ``(x, y)`` order. Images use normal
    NumPy ``(y, x, channels)`` layout. The affine maps input coordinates to the
    aligned face; with ``return_transform=True`` it is returned alongside the crop.
    """
    source = np.asarray(image)
    if source.ndim not in (2, 3) or source.shape[0] < 1 or source.shape[1] < 1:
        raise ValueError("image must be a non-empty HxW or HxWxC array.")
    target, shape = _template_for_size(template, output_size)
    transform = estimate_similarity_transform(landmarks_5pt, target)
    crop = _affine_warp(source, transform, shape, order=order, cval=cval, device=device)
    return (crop, transform) if return_transform else crop


def inverse_warp_face_5pt(
    aligned_face: np.ndarray,
    transform: np.ndarray,
    frame_shape: tuple[int, ...],
    *,
    order: int = 3,
    cval: float = 0.0,
    device: str = "auto",
) -> np.ndarray:
    """Warp an aligned crop back to frame coordinates using its forward affine."""
    if len(frame_shape) < 2:
        raise ValueError("frame_shape must include height and width.")
    return _affine_warp(
        aligned_face,
        np.linalg.inv(_matrix3(transform)),
        (int(frame_shape[0]), int(frame_shape[1])),
        order=order,
        cval=cval,
        device=device,
    )


@dataclass(frozen=True)
class DetectedFace:
    """A YuNet face result with an ``(x1, y1, x2, y2)`` box."""

    box: tuple[float, float, float, float]
    score: float
    landmarks_5pt: np.ndarray
    yaw_estimate_deg: float
    face_size_px: float

    @property
    def landmarks(self) -> np.ndarray:
        return self.landmarks_5pt


def _estimate_yaw(landmarks_5pt: np.ndarray) -> float:
    points = np.asarray(landmarks_5pt, dtype=np.float64)
    eye_midpoint = (points[0] + points[1]) * 0.5
    eye_distance = float(np.linalg.norm(points[1] - points[0]))
    if eye_distance <= 1e-8:
        return 0.0
    horizontal_asymmetry = float((points[2, 0] - eye_midpoint[0]) / eye_distance)
    return float(np.clip(np.degrees(np.arctan(2.0 * horizontal_asymmetry)), -90.0, 90.0))


def decode_yunet_outputs(
    output_names: Sequence[str],
    output_values: Sequence[np.ndarray],
    *,
    score_threshold: float = 0.60,
    nms_threshold: float = 0.30,
    top_k: int = 5000,
    image_size: tuple[int, int] = (640, 640),
) -> list[DetectedFace]:
    """Decode the named stride heads emitted by OpenCV's YuNet ONNX model."""
    if len(output_names) != len(output_values):
        raise ValueError("output_names and output_values must have the same length.")
    if not 0.0 <= score_threshold <= 1.0 or not 0.0 <= nms_threshold <= 1.0:
        raise ValueError("score_threshold and nms_threshold must be in [0, 1].")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    heads: dict[tuple[str, int], np.ndarray] = {}
    for name, value in zip(output_names, output_values):
        match = re.fullmatch(r"(cls|obj|bbox|kps)_(\d+)", name.casefold())
        if match:
            heads[(match.group(1), int(match.group(2)))] = np.asarray(value)
    strides = sorted({stride for kind, stride in heads if kind == "cls"})
    boxes: list[np.ndarray] = []
    boxes_xywh: list[np.ndarray] = []
    landmarks: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    for stride in strides:
        required = [(kind, stride) for kind in ("cls", "obj", "bbox", "kps")]
        if any(key not in heads for key in required):
            raise ValueError(f"YuNet stride {stride} is missing one or more output heads.")
        cls_head = np.asarray(heads[("cls", stride)]).reshape(-1, 1)
        obj_head = np.asarray(heads[("obj", stride)]).reshape(-1, 1)
        bbox_head = np.asarray(heads[("bbox", stride)]).reshape(-1, 4)
        kps_head = np.asarray(heads[("kps", stride)]).reshape(-1, 10)
        count = cls_head.shape[0]
        if obj_head.shape[0] != count or bbox_head.shape[0] != count or kps_head.shape[0] != count:
            raise ValueError(f"YuNet stride {stride} output head lengths disagree.")
        # FaceDetectorYN clamps both probabilities and combines them with sqrt.
        cls_probability = np.clip(cls_head.astype(np.float64), 0.0, 1.0)
        obj_probability = np.clip(obj_head.astype(np.float64), 0.0, 1.0)
        combined_scores = np.sqrt(cls_probability * obj_probability).reshape(-1)
        candidates = np.flatnonzero(combined_scores >= score_threshold)
        if not candidates.size:
            continue
        grid_height = int(math.ceil(image_size[0] / stride))
        grid_width = int(math.ceil(image_size[1] / stride))
        if count != grid_height * grid_width:
            raise ValueError(
                f"YuNet stride {stride} returned {count} cells; expected {grid_height * grid_width}."
            )
        grid_y, grid_x = np.divmod(candidates, grid_width)
        raw_box = bbox_head[candidates].astype(np.float64)
        center_x = (grid_x + raw_box[:, 0]) * stride
        center_y = (grid_y + raw_box[:, 1]) * stride
        width = np.exp(np.clip(raw_box[:, 2], -20.0, 20.0)) * stride
        height = np.exp(np.clip(raw_box[:, 3], -20.0, 20.0)) * stride
        x1, y1 = center_x - width * 0.5, center_y - height * 0.5
        boxes.append(np.column_stack((x1, y1, x1 + width, y1 + height)))
        boxes_xywh.append(np.column_stack((x1, y1, width, height)))
        raw_points = kps_head[candidates].astype(np.float64).reshape(-1, 5, 2)
        raw_points[..., 0] = (raw_points[..., 0] + grid_x[:, None]) * stride
        raw_points[..., 1] = (raw_points[..., 1] + grid_y[:, None]) * stride
        landmarks.append(raw_points)
        scores.append(combined_scores[candidates].astype(np.float64))
    if not scores:
        return []
    all_boxes = np.concatenate(boxes, axis=0)
    all_boxes_xywh = np.concatenate(boxes_xywh, axis=0)
    all_landmarks = np.concatenate(landmarks, axis=0)
    all_scores = np.concatenate(scores, axis=0)
    order = np.argsort(-all_scores, kind="stable")[:top_k]
    # OpenCV NMSBoxes receives Rect2i(x, y, width, height), truncating each
    # float component independently before calculating overlap.
    integer_rects = np.trunc(all_boxes_xywh).astype(np.int64)
    kept: list[int] = []
    for index in order:
        candidate = integer_rects[index]
        if candidate[2] <= 0 or candidate[3] <= 0:
            continue
        if kept:
            previous = integer_rects[kept]
            left_top = np.maximum(previous[:, :2], candidate[:2])
            right_bottom = np.minimum(previous[:, :2] + previous[:, 2:], candidate[:2] + candidate[2:])
            intersection = np.prod(np.maximum(right_bottom - left_top, 0.0), axis=1)
            previous_area = np.prod(previous[:, 2:], axis=1)
            candidate_area = float(np.prod(candidate[2:]))
            iou = intersection / np.maximum(previous_area + candidate_area - intersection, 1e-12)
            if np.any(iou > nms_threshold):
                continue
        kept.append(int(index))
    image_height, image_width = (float(image_size[0]), float(image_size[1]))
    result: list[DetectedFace] = []
    for index in kept:
        box = all_boxes[index]
        points = all_landmarks[index]
        result.append(
            DetectedFace(
                box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                score=float(all_scores[index]),
                landmarks_5pt=points.astype(np.float32),
                yaw_estimate_deg=_estimate_yaw(points),
                face_size_px=float(max(box[2] - box[0], box[3] - box[1])),
            )
        )
    # Variables keep the coordinate contract explicit even when an input is not 640 square.
    del image_height, image_width
    return result


def _model_root_candidates(
    model_dir: str | Path | None,
    weights_roots: Sequence[str | Path] | None = None,
) -> list[Path]:
    result: list[Path] = []
    if model_dir is not None:
        result.append(Path(model_dir).expanduser())
    for value in weights_roots or ():
        root = Path(value).expanduser()
        result.extend((root / "restoration" / "specialists", root / "specialists", root))
    for value in os.environ.get("NIRMAL_WEIGHTS_ROOTS", "").split(os.pathsep):
        if value.strip():
            root = Path(value.strip()).expanduser()
            result.extend((root / "restoration" / "specialists", root / "specialists", root))
    for name in ("KUKKIRI_WEIGHTS_ROOT", "NIRMAL_RESTORATION_MODEL_ROOT"):
        configured = os.environ.get(name, "").strip()
        if configured:
            root = Path(configured).expanduser()
            result.extend((root / "restoration" / "specialists", root / "specialists", root))
    configured = os.environ.get("NIRMAL_RESTORATION_MODEL_DIR")
    if configured:
        result.append(Path(configured).expanduser())
    models_root = os.environ.get("NIRMAL_MODELS_ROOT")
    if models_root:
        root = Path(models_root).expanduser()
        result.extend((root / "restoration" / "specialists", root / "specialists", root))
    try:
        from nirmal.model_paths import default_models_root

        root = default_models_root()
        result.extend((root / "restoration" / "specialists", root / "specialists", root))
    except (ImportError, OSError, TypeError, ValueError):
        pass
    try:
        from nirmal.api.model_hub import MANIFEST_NAME, LocalModelManifest

        data_dir = os.environ.get("NIRMAL_DATA_DIR", "").strip()
        app_data = os.environ.get("LOCALAPPDATA", "").strip()
        manifest_value = os.environ.get("NIRMAL_MODEL_HUB_MANIFEST", "").strip()
        manifest_path = (
            Path(manifest_value)
            if manifest_value
            else (Path(data_dir) / MANIFEST_NAME if data_dir else (Path(app_data) / "Nirmal" / "core" / MANIFEST_NAME if app_data else None))
        )
        if manifest_path is not None and manifest_path.is_dir():
            manifest_path = manifest_path / MANIFEST_NAME
        for root in LocalModelManifest(manifest_path).adopted_roots():
            result.extend((root / "restoration" / "specialists", root / "specialists", root))
    except (ImportError, OSError, TypeError, ValueError):
        pass
    checkout_root = Path(__file__).resolve().parents[3]
    result.extend(
        (
            checkout_root / "nirmal-core" / "models" / "restoration" / "specialists",
            checkout_root / "models" / "restoration" / "specialists",
            Path("F:/models for offine"),
            Path("F:/kukkiri/models"),
        )
    )
    unique: list[Path] = []
    seen: set[str] = set()
    for path in result:
        key = os.path.normcase(str(path.resolve(strict=False)))
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def resolve_face_model_path(
    filename: str,
    *,
    model_path: str | Path | None = None,
    model_dir: str | Path | None = None,
) -> Path:
    """Resolve an explicit model file or find it in local Nirmal model roots."""
    if model_path is not None:
        path = Path(model_path).expanduser()
        if path.is_file():
            return path
        raise FileNotFoundError(f"Face identity model does not exist: {path}")
    aliases = {
        "arcface_w600k_r50.onnx": ("buffalo_l/w600k_r50.onnx",),
        "xseg_3.onnx": ("xseg.onnx", "xseg/xseg.onnx"),
        "face_detection_yunet_2023mar.onnx": (
            "scrfd_34g_gnkps.onnx",
            "buffalo_l/det_10g.onnx",
        ),
    }
    names = (filename, *aliases.get(filename.casefold(), ()))
    candidates = [root / relative for root in _model_root_candidates(model_dir) for relative in names]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Could not find {filename}; searched: {searched or 'no local model roots'}")


def _make_onnx_session(
    path: str | Path,
    providers: Sequence[str] | None = None,
    *,
    device: str = "auto",
) -> object:
    import onnxruntime as ort

    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model does not exist: {model_path}")
    selected = tuple(providers) if providers is not None else _default_onnx_providers(device)
    if device == "cuda" and "CUDAExecutionProvider" not in selected:
        raise RuntimeError("ONNX CUDA execution was explicitly requested but the selected providers omit CUDA.")
    if "CUDAExecutionProvider" in selected:
        _ensure_ort_cuda_dlls()
    try:
        session = ort.InferenceSession(str(model_path), providers=list(selected))
        if "CUDAExecutionProvider" in selected:
            active = _session_providers(session, selected)
            if "CUDAExecutionProvider" not in active:
                if device == "cuda":
                    raise RuntimeError("ONNX CUDA execution was explicitly requested but the session activated CPU only.")
                logger.warning("ONNX Runtime activated CPU only; using the CPU fallback.")
        return session
    except Exception as exc:
        if "CUDAExecutionProvider" not in selected:
            raise
        if device == "cuda":
            raise RuntimeError("ONNX CUDA session initialization failed after CUDA was explicitly requested.") from exc
        logger.warning("ONNX CUDA session initialization failed; using the CPU fallback: %s", exc)
        return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])


def _input_numpy_dtype(value_info: object) -> np.dtype:
    tensor_type = str(getattr(value_info, "type", "tensor(float)")).casefold()
    if "float16" in tensor_type:
        return np.dtype(np.float16)
    if "double" in tensor_type or "float64" in tensor_type:
        return np.dtype(np.float64)
    if "uint8" in tensor_type:
        return np.dtype(np.uint8)
    return np.dtype(np.float32)


def _resize_image(image: np.ndarray, height: int, width: int) -> np.ndarray:
    source = np.asarray(image, dtype=np.float32)
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError("RGB resize expects an HxWx3 array.")
    in_height, in_width = source.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("Resize dimensions must be positive.")
    if (in_height, in_width) == (height, width):
        return source.copy()
    y = np.clip((np.arange(height, dtype=np.float32) + 0.5) * in_height / height - 0.5, 0, in_height - 1)
    x = np.clip((np.arange(width, dtype=np.float32) + 0.5) * in_width / width - 0.5, 0, in_width - 1)
    y0, x0 = np.floor(y).astype(np.intp), np.floor(x).astype(np.intp)
    y1, x1 = np.minimum(y0 + 1, in_height - 1), np.minimum(x0 + 1, in_width - 1)
    wy, wx = (y - y0)[:, None, None], (x - x0)[None, :, None]
    upper = source[y0[:, None], x0[None, :]] * (1.0 - wx) + source[y0[:, None], x1[None, :]] * wx
    lower = source[y1[:, None], x0[None, :]] * (1.0 - wx) + source[y1[:, None], x1[None, :]] * wx
    return upper * (1.0 - wy) + lower * wy


def _layout(shape: Sequence[object], channels: int = 3) -> Literal["NCHW", "NHWC"]:
    if len(shape) != 4:
        raise ValueError(f"Expected a rank-four ONNX image tensor, got shape {tuple(shape)}.")
    first = shape[1] if isinstance(shape[1], int) else None
    last = shape[3] if isinstance(shape[3], int) else None
    if first == channels and last != channels:
        return "NCHW"
    if last == channels and first != channels:
        return "NHWC"
    if first == channels:
        return "NCHW"
    if last == channels:
        return "NHWC"
    raise ValueError(f"Could not infer {channels}-channel layout from ONNX shape {tuple(shape)}.")


def _spatial_size(shape: Sequence[object], layout: str, default: tuple[int, int]) -> tuple[int, int]:
    if layout == "NCHW":
        height, width = shape[2], shape[3]
    else:
        height, width = shape[1], shape[2]
    return (
        int(height) if isinstance(height, int) and height > 0 else default[0],
        int(width) if isinstance(width, int) and width > 0 else default[1],
    )


class YuNet5PtDetector:
    """YuNet detector using the model's named stride-head decode."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        model_dir: str | Path | None = None,
        score_threshold: float = 0.60,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
        session: object | None = None,
        providers: Sequence[str] | None = None,
        device: str = "auto",
    ) -> None:
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be in [0, 1].")
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self._session = session
        if self._session is None:
            resolved = resolve_face_model_path(
                "face_detection_yunet_2023mar.onnx", model_path=model_path, model_dir=model_dir
            )
            self._session = _make_onnx_session(resolved, providers, device=device)
        self._active_providers = _session_providers(self._session, providers)
        inputs = self._session.get_inputs()
        if not inputs:
            raise ValueError("YuNet ONNX model has no input tensor.")
        self._input = inputs[0]
        self._input_name = self._input.name
        self._input_dtype = _input_numpy_dtype(self._input)
        self._output_names = [output.name for output in self._session.get_outputs()]
        if not self._output_names:
            raise ValueError("YuNet ONNX model has no output tensors.")
        self._closed = False

    @property
    def active_providers(self) -> tuple[str, ...]:
        return self._active_providers

    def detect_all(self, image: np.ndarray, *, color_order: Literal["BGR", "RGB"] = "BGR") -> list[DetectedFace]:
        """Return detections; the default input contract is uint8 BGR in 0..255."""
        if self._closed or self._session is None:
            raise RuntimeError("The YuNet detector is closed.")
        frame = np.asarray(image)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("YuNet input must be an HxWx3 uint8 image.")
        if color_order not in ("BGR", "RGB"):
            raise ValueError("color_order must be 'BGR' or 'RGB'.")
        height, width = frame.shape[:2]
        model_height, model_width = _spatial_size(self._input.shape, "NCHW", (640, 640))
        resized = _resize_image(frame, model_height, model_width)
        if color_order == "RGB":
            resized = resized[..., ::-1]
        tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=self._input_dtype)
        values = self._session.run(self._output_names, {self._input_name: tensor})
        decoded = decode_yunet_outputs(
            self._output_names,
            values,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            top_k=self.top_k,
            image_size=(model_height, model_width),
        )
        scale_x, scale_y = width / model_width, height / model_height
        results: list[DetectedFace] = []
        for face in decoded:
            x1, y1, x2, y2 = face.box
            points = face.landmarks_5pt.astype(np.float64)
            points[:, 0] *= scale_x
            points[:, 1] *= scale_y
            box = (
                x1 * scale_x,
                y1 * scale_y,
                x2 * scale_x,
                y2 * scale_y,
            )
            results.append(
                DetectedFace(
                    box=box,
                    score=face.score,
                    landmarks_5pt=points.astype(np.float32),
                    yaw_estimate_deg=_estimate_yaw(points),
                    face_size_px=max(box[2] - box[0], box[3] - box[1]),
                )
            )
        return results

    def detect(self, image: np.ndarray, *, color_order: Literal["BGR", "RGB"] = "BGR") -> DetectedFace | None:
        """Return the top-scoring face, or ``None`` when no face passes threshold."""
        faces = self.detect_all(image, color_order=color_order)
        return max(faces, key=lambda face: (face.score, face.face_size_px), default=None)

    def close(self) -> None:
        if self._closed:
            return
        self._session = None
        self._closed = True
        _release_cuda_allocations()

    def __enter__(self) -> YuNet5PtDetector:
        if self._closed:
            raise RuntimeError("The YuNet detector is closed.")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


class Scrfd5PtDetector:
    """Local ONNX Runtime decoder for SCRFD and buffalo_l detection models."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        score_threshold: float = 0.60,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
        session: object | None = None,
        providers: Sequence[str] | None = None,
        device: str = "auto",
    ) -> None:
        if not 0.0 <= score_threshold <= 1.0 or not 0.0 <= nms_threshold <= 1.0 or top_k < 1:
            raise ValueError("SCRFD thresholds must be in [0, 1] and top_k must be positive")
        self.model_path = Path(model_path)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self._session = session if session is not None else _make_onnx_session(self.model_path, providers, device=device)
        self._active_providers = _session_providers(self._session, providers)
        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise ValueError("SCRFD model must have exactly one image input")
        self._input = inputs[0]
        self._input_name = self._input.name
        self._input_dtype = _input_numpy_dtype(self._input)
        self._layout = _layout(self._input.shape)
        self._height, self._width = _spatial_size(self._input.shape, self._layout, (640, 640))
        self._output_names = [output.name for output in self._session.get_outputs()]
        self._closed = False

    @property
    def active_providers(self) -> tuple[str, ...]:
        return self._active_providers

    def detect_all(self, image: np.ndarray, *, color_order: Literal["BGR", "RGB"] = "BGR") -> list[DetectedFace]:
        if self._closed or self._session is None:
            raise RuntimeError("The SCRFD detector is closed")
        frame = np.asarray(image)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("SCRFD input must be an HxWx3 uint8 image")
        if color_order not in ("RGB", "BGR"):
            raise ValueError("color_order must be 'BGR' or 'RGB'")
        model = _resize_image(frame, self._height, self._width)
        if color_order == "BGR":
            model = model[..., ::-1]
        value = (model.astype(np.float32) - 127.5) / 128.0
        if self._layout == "NCHW":
            value = value.transpose(2, 0, 1)
        inputs = {self._input_name: np.ascontiguousarray(value[None], dtype=self._input_dtype)}
        outputs = self._session.run(self._output_names, inputs)
        heads: dict[tuple[str, int], np.ndarray] = {}
        for name, output in zip(self._output_names, outputs):
            match = re.search(r"(score|cls|bbox|kps)[_-]?(8|16|32)", name.casefold())
            if match:
                kind = "score" if match.group(1) in ("score", "cls") else match.group(1)
                heads[(kind, int(match.group(2)))] = np.asarray(output)
        strides = (8, 16, 32)
        has_named_stride = any(
            all((kind, stride) in heads for kind in ("score", "bbox", "kps"))
            for stride in strides
        )
        if not has_named_stride:
            kind_by_dim = {1: "score", 4: "bbox", 10: "kps"}
            cells_by_stride = {
                stride: int(math.ceil(self._height / stride)) * int(math.ceil(self._width / stride))
                for stride in strides
            }
            by_kind_count: dict[tuple[str, int], np.ndarray] = {}
            for output in outputs:
                arr = np.asarray(output)
                if arr.ndim < 2 or arr.shape[-1] not in kind_by_dim:
                    raise ValueError(
                        f"SCRFD output heads cannot be mapped: unexpected shape {arr.shape}"
                    )
                last_dim = int(arr.shape[-1])
                count = int(arr.size // last_dim)
                if count <= 0:
                    raise ValueError(
                        f"SCRFD output heads cannot be mapped: empty shape {arr.shape}"
                    )
                key = (kind_by_dim[last_dim], count)
                if key in by_kind_count:
                    raise ValueError(
                        f"SCRFD output heads cannot be mapped: duplicate {key[0]} head with {count} entries"
                    )
                by_kind_count[key] = arr
            counts = sorted({count for _, count in by_kind_count}, reverse=True)
            if len(counts) != len(strides):
                raise ValueError(
                    f"SCRFD output heads cannot be mapped: expected {len(strides)} stride levels, got {len(counts)}"
                )
            anchors_per_stride: list[int] = []
            for count, stride in zip(counts, strides):
                cells = cells_by_stride[stride]
                if cells <= 0 or count % cells != 0:
                    raise ValueError(
                        f"SCRFD output head count {count} is incompatible with stride {stride} ({cells} cells)"
                    )
                anchors_per_stride.append(count // cells)
            if len(set(anchors_per_stride)) != 1 or anchors_per_stride[0] < 1:
                raise ValueError(
                    f"SCRFD output heads have inconsistent anchor counts across strides: {anchors_per_stride}"
                )
            heads = {}
            for count, stride in zip(counts, strides):
                for kind in ("score", "bbox", "kps"):
                    if (kind, count) not in by_kind_count:
                        raise ValueError(
                            f"SCRFD stride {stride} (count={count}) is missing {kind} output head"
                        )
                    heads[(kind, stride)] = by_kind_count[(kind, count)]
        boxes: list[np.ndarray] = []
        landmarks: list[np.ndarray] = []
        scores: list[np.ndarray] = []
        for stride in (8, 16, 32):
            if any((kind, stride) not in heads for kind in ("score", "bbox", "kps")):
                continue
            score = np.asarray(heads[("score", stride)], dtype=np.float32).reshape(-1)
            if score.size and (float(score.min()) < 0.0 or float(score.max()) > 1.0):
                score = 1.0 / (1.0 + np.exp(-np.clip(score, -40.0, 40.0)))
            bbox = np.asarray(heads[("bbox", stride)], dtype=np.float32).reshape(-1, 4)
            kps = np.asarray(heads[("kps", stride)], dtype=np.float32).reshape(-1, 10)
            grid_h, grid_w = int(math.ceil(self._height / stride)), int(math.ceil(self._width / stride))
            cells = grid_h * grid_w
            anchors = score.size // cells if cells else 0
            if anchors < 1 or score.size != bbox.shape[0] or score.size != kps.shape[0] or score.size != cells * anchors:
                raise ValueError(f"SCRFD stride {stride} output heads have incompatible dimensions")
            selected = np.flatnonzero(score >= self.score_threshold)
            if not selected.size:
                continue
            yy, xx = np.divmod(selected // anchors, grid_w)
            centers = np.column_stack(((xx + 0.5) * stride, (yy + 0.5) * stride)).astype(np.float32)
            distances = bbox[selected] * float(stride)
            boxes.append(np.column_stack((centers[:, 0] - distances[:, 0], centers[:, 1] - distances[:, 1], centers[:, 0] + distances[:, 2], centers[:, 1] + distances[:, 3])))
            points = kps[selected].reshape(-1, 5, 2) * float(stride) + centers[:, None, :]
            landmarks.append(points)
            scores.append(score[selected])
        if not scores:
            return []
        all_boxes = np.concatenate(boxes)
        all_points = np.concatenate(landmarks)
        all_scores = np.concatenate(scores)
        order = np.argsort(-all_scores, kind="stable")[: self.top_k]
        kept: list[int] = []
        for index in order:
            candidate = all_boxes[index]
            if kept:
                previous = all_boxes[kept]
                left_top = np.maximum(previous[:, :2], candidate[:2])
                right_bottom = np.minimum(previous[:, 2:], candidate[2:])
                intersection = np.prod(np.maximum(right_bottom - left_top, 0.0), axis=1)
                area = max(0.0, candidate[2] - candidate[0]) * max(0.0, candidate[3] - candidate[1])
                prev_area = np.maximum(0.0, previous[:, 2] - previous[:, 0]) * np.maximum(0.0, previous[:, 3] - previous[:, 1])
                if np.any(intersection / np.maximum(prev_area + area - intersection, 1e-12) > self.nms_threshold):
                    continue
            kept.append(int(index))
        scale_x, scale_y = frame.shape[1] / self._width, frame.shape[0] / self._height
        result: list[DetectedFace] = []
        for index in kept:
            box = all_boxes[index].copy()
            box[[0, 2]] *= scale_x
            box[[1, 3]] *= scale_y
            points = all_points[index].copy()
            points[:, 0] *= scale_x
            points[:, 1] *= scale_y
            result.append(DetectedFace(tuple(float(v) for v in box), float(all_scores[index]), points, _estimate_yaw(points), float(max(box[2] - box[0], box[3] - box[1]))))
        return result

    def detect(self, image: np.ndarray, *, color_order: Literal["BGR", "RGB"] = "BGR") -> DetectedFace | None:
        faces = self.detect_all(image, color_order=color_order)
        return max(faces, key=lambda face: (face.score, face.face_size_px), default=None)

    def close(self) -> None:
        if self._closed:
            return
        self._session = None
        self._closed = True
        _release_cuda_allocations()

    def __enter__(self) -> Scrfd5PtDetector:
        if self._closed:
            raise RuntimeError("The SCRFD detector is closed")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


class ArcFaceEmbedder:
    """Dynamically described ONNX ArcFace embedding model."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        model_dir: str | Path | None = None,
        input_color_order: Literal["RGB", "BGR"] = "RGB",
        session: object | None = None,
        providers: Sequence[str] | None = None,
        device: str = "auto",
    ) -> None:
        self._session = session
        if self._session is None:
            resolved = resolve_face_model_path("arcface_w600k_r50.onnx", model_path=model_path, model_dir=model_dir)
            self._session = _make_onnx_session(resolved, providers, device=device)
        self._active_providers = _session_providers(self._session, providers)
        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise ValueError("ArcFace embedding model must have exactly one image input.")
        self._input = inputs[0]
        self._input_name = self._input.name
        self._input_dtype = _input_numpy_dtype(self._input)
        self._input_layout = _layout(self._input.shape)
        self._height, self._width = _spatial_size(self._input.shape, self._input_layout, (112, 112))
        self._output_names = [value.name for value in self._session.get_outputs()]
        if not self._output_names:
            raise ValueError("ArcFace embedding model has no outputs.")
        if input_color_order not in ("RGB", "BGR"):
            raise ValueError("input_color_order must be 'RGB' or 'BGR'.")
        self.input_color_order = input_color_order
        self._closed = False

    @property
    def active_providers(self) -> tuple[str, ...]:
        return self._active_providers

    def embed(self, face_rgb: np.ndarray, *, already_aligned: bool = False) -> np.ndarray:
        if self._closed or self._session is None:
            raise RuntimeError("The ArcFace embedder is closed.")
        image = np.asarray(face_rgb)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("face_rgb must be an HxWx3 uint8 RGB image.")
        if already_aligned:
            aligned = image
        else:
            aligned = image
        resized = _resize_image(aligned, self._height, self._width)
        if self.input_color_order == "BGR":
            resized = resized[..., ::-1]
        # ArcFace w600k_r50 uses the standard centered [-1, 1] face crop range.
        tensor = (resized / 127.5) - 1.0
        if self._input_layout == "NCHW":
            tensor = tensor.transpose(2, 0, 1)[None]
        else:
            tensor = tensor[None]
        outputs = self._session.run(self._output_names, {self._input_name: np.ascontiguousarray(tensor, dtype=self._input_dtype)})
        vectors = [np.asarray(value).reshape(-1) for value in outputs if np.asarray(value).size >= 16]
        if not vectors:
            raise ValueError("ArcFace model returned no embedding vector.")
        embedding = np.asarray(max(vectors, key=lambda item: item.size), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError("ArcFace returned a zero or non-finite embedding.")
        return embedding / norm

    def close(self) -> None:
        if not self._closed:
            self._session = None
            self._closed = True
            _release_cuda_allocations()

    def __enter__(self) -> ArcFaceEmbedder:
        if self._closed:
            raise RuntimeError("The ArcFace embedder is closed.")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


class OnnxFaceSwapper:
    """ONNX source-embedding face swapper for HyperSwap, GHOST, or inswapper."""

    SUPPORTED = {
        "hyperswap_1a_256.onnx": ("hyperswap_1a_256.onnx", 256, "minus1_1"),
        "ghost_2_256.onnx": ("ghost_2_256.onnx", 256, "minus1_1"),
        "inswapper_128_fp16.onnx": ("inswapper_128_fp16.onnx", 128, "0_1"),
    }

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_color_order: Literal["RGB", "BGR"] = "RGB",
        output_color_order: Literal["RGB", "BGR"] | None = None,
        input_range: Literal["auto", "0_1", "minus1_1", "0_255"] = "auto",
        output_range: Literal["auto", "0_1", "minus1_1", "0_255"] = "auto",
        session: object | None = None,
        providers: Sequence[str] | None = None,
        device: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self._session = session if session is not None else _make_onnx_session(self.model_path, providers, device=device)
        self._active_providers = _session_providers(self._session, providers)
        self._inputs = list(self._session.get_inputs())
        self._outputs = list(self._session.get_outputs())
        if len(self._inputs) < 2:
            raise ValueError("Face swapper needs distinct target-image and source-embedding inputs.")
        target_candidates = [value for value in self._inputs if len(value.shape) == 4]
        if len(target_candidates) != 1:
            raise ValueError("Could not uniquely identify the swapper's rank-four target input.")
        self._target = target_candidates[0]
        source_candidates = [value for value in self._inputs if value is not self._target]
        if len(source_candidates) != 1:
            raise ValueError("Could not uniquely identify the swapper's source embedding input.")
        self._source = source_candidates[0]
        self._target_layout = _layout(self._target.shape)
        default_size = 128 if "inswapper" in self.model_path.name.casefold() else 256
        self._height, self._width = _spatial_size(self._target.shape, self._target_layout, (default_size, default_size))
        self._target_dtype = _input_numpy_dtype(self._target)
        self._source_dtype = _input_numpy_dtype(self._source)
        self._image_output = self._find_image_output()
        self._mask_output = self._find_mask_output()
        self._output_names = [value.name for value in self._outputs]
        self.input_color_order = input_color_order
        self.output_color_order = output_color_order or input_color_order
        metadata = getattr(self._session.get_modelmeta(), "custom_metadata_map", {}) or {}
        model_range = next(
            (str(value).casefold() for key, value in metadata.items() if key.casefold() in {"input_range", "target_range", "normalization"}),
            "",
        )
        inferred_range: str | None = None
        if model_range in {"-1,1", "[-1,1]", "minus1_1", "minus_1_1"}:
            inferred_range = "minus1_1"
        elif model_range in {"0,1", "[0,1]", "0_1"}:
            inferred_range = "0_1"
        filename = self.model_path.name.casefold()
        if inferred_range is None:
            inferred_range = "0_1" if "inswapper" in filename else "minus1_1"
        self.input_range = inferred_range if input_range == "auto" else input_range
        self.output_range = output_range
        self._closed = False

    @property
    def active_providers(self) -> tuple[str, ...]:
        return self._active_providers

    def _find_image_output(self) -> object:
        candidates = [value for value in self._outputs if len(value.shape) == 4]
        for value in candidates:
            try:
                if _layout(value.shape) == "NCHW" and value.shape[1] == 3:
                    return value
                if _layout(value.shape) == "NHWC" and value.shape[3] == 3:
                    return value
            except ValueError:
                continue
        if not candidates:
            raise ValueError("Face swapper has no rank-four image output.")
        return candidates[0]

    def _find_mask_output(self) -> object | None:
        for value in self._outputs:
            if value is self._image_output or len(value.shape) != 4:
                continue
            try:
                layout = _layout(value.shape, channels=1)
                if layout in ("NCHW", "NHWC"):
                    return value
            except ValueError:
                continue
        return None

    @staticmethod
    def _source_tensor(embedding: np.ndarray, shape: Sequence[object], dtype: np.dtype) -> np.ndarray:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if not np.isfinite(vector).all() or vector.size < 2:
            raise ValueError("source_embedding must be a finite one-dimensional embedding.")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            raise ValueError("source_embedding must have non-zero length.")
        vector = vector / norm
        resolved_shape: list[int] = []
        known_product = 1
        unknown_index: int | None = None
        for index, item in enumerate(shape):
            if isinstance(item, int) and item > 0:
                resolved_shape.append(item)
                known_product *= item
            else:
                resolved_shape.append(-1)
                unknown_index = index
        if unknown_index is not None:
            if known_product == 0 or vector.size % known_product:
                raise ValueError(f"Embedding length {vector.size} does not fit model input shape {tuple(shape)}.")
            resolved_shape[unknown_index] = vector.size // known_product
        elif known_product != vector.size:
            raise ValueError(f"Embedding length {vector.size} does not fit model input shape {tuple(shape)}.")
        return np.ascontiguousarray(vector.reshape(resolved_shape), dtype=dtype)

    def swap_with_mask(self, target_face_rgb: np.ndarray, source_embedding: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if self._closed or self._session is None:
            raise RuntimeError("The ONNX face swapper is closed.")
        target = np.asarray(target_face_rgb)
        if target.dtype != np.uint8 or target.ndim != 3 or target.shape[2] != 3:
            raise ValueError("target_face_rgb must be an HxWx3 uint8 RGB image.")
        image = _resize_image(target, self._height, self._width)
        if self.input_color_order == "BGR":
            image = image[..., ::-1]
        if self.input_range == "minus1_1":
            image = image / 127.5 - 1.0
        elif self.input_range == "0_1":
            image = image / 255.0
        elif self.input_range != "0_255":
            raise ValueError(f"Unsupported swapper input range {self.input_range!r}.")
        if self._target_layout == "NCHW":
            image = image.transpose(2, 0, 1)[None]
        else:
            image = image[None]
        feeds = {
            self._target.name: np.ascontiguousarray(image, dtype=self._target_dtype),
            self._source.name: self._source_tensor(source_embedding, self._source.shape, self._source_dtype),
        }
        outputs = self._session.run(self._output_names, feeds)
        output_by_name = dict(zip(self._output_names, outputs))
        raw = np.asarray(output_by_name[self._image_output.name])
        if raw.ndim != 4:
            raise ValueError(f"Face swapper output must be rank four, got {raw.shape}.")
        layout = _layout(self._image_output.shape)
        image = raw[0].transpose(1, 2, 0) if layout == "NCHW" else raw[0]
        image = np.asarray(image, dtype=np.float32)
        if self.output_range == "auto":
            minimum, maximum = float(np.nanmin(image)), float(np.nanmax(image))
            output_range = "minus1_1" if minimum < -0.01 else ("0_1" if maximum <= 1.5 else "0_255")
        else:
            output_range = self.output_range
        if output_range == "minus1_1":
            image = (np.clip(image, -1.0, 1.0) + 1.0) * 127.5
        elif output_range == "0_1":
            image = np.clip(image, 0.0, 1.0) * 255.0
        elif output_range != "0_255":
            raise ValueError(f"Unsupported swapper output range {output_range!r}.")
        else:
            image = np.clip(image, 0.0, 255.0)
        if self.output_color_order == "BGR":
            image = image[..., ::-1]
        if image.shape[:2] != target.shape[:2]:
            image = _resize_image(image, target.shape[0], target.shape[1])

        model_mask: np.ndarray | None = None
        if self._mask_output is not None and self._mask_output.name in output_by_name:
            raw_m = np.asarray(output_by_name[self._mask_output.name], dtype=np.float32)
            m_layout = _layout(self._mask_output.shape, channels=1)
            m2d = raw_m[0, 0] if m_layout == "NCHW" else raw_m[0, ..., 0]
            if m2d.size and (float(np.nanmin(m2d)) < 0.0 or float(np.nanmax(m2d)) > 1.0):
                m2d = 1.0 / (1.0 + np.exp(-np.clip(m2d, -40.0, 40.0)))
            m2d = np.clip(m2d, 0.0, 1.0).astype(np.float32)
            if m2d.shape != target.shape[:2]:
                m2d = _resize_image(np.repeat(m2d[..., None], 3, axis=2), target.shape[0], target.shape[1])[..., 0]
            model_mask = np.clip(m2d, 0.0, 1.0).astype(np.float32)

        return np.clip(np.rint(image), 0, 255).astype(np.uint8), model_mask

    def swap(self, target_face_rgb: np.ndarray, source_embedding: np.ndarray) -> np.ndarray:
        swapped, _ = self.swap_with_mask(target_face_rgb, source_embedding)
        return swapped

    def close(self) -> None:
        if not self._closed:
            self._session = None
            self._closed = True
            _release_cuda_allocations()

    def __enter__(self) -> OnnxFaceSwapper:
        if self._closed:
            raise RuntimeError("The ONNX face swapper is closed.")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


class XSegOcclusionMasker:
    """XSeg visible-face mask; low values are kept out of swap/restoration edits."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        model_dir: str | Path | None = None,
        erosion_px: int = 2,
        smoothing_sigma: float = 1.0,
        session: object | None = None,
        providers: Sequence[str] | None = None,
        device: str = "auto",
    ) -> None:
        if erosion_px < 0 or erosion_px > 8:
            raise ValueError("erosion_px must be between 0 and 8.")
        if not math.isfinite(smoothing_sigma) or smoothing_sigma < 0.0:
            raise ValueError("smoothing_sigma must be finite and non-negative.")
        self._session = session
        if self._session is None:
            resolved = resolve_face_model_path("xseg_3.onnx", model_path=model_path, model_dir=model_dir)
            self._session = _make_onnx_session(resolved, providers, device=device)
        self._active_providers = _session_providers(self._session, providers)
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or not outputs:
            raise ValueError("XSeg must have one image input and at least one mask output.")
        self._input = inputs[0]
        self._input_name = self._input.name
        self._input_dtype = _input_numpy_dtype(self._input)
        self._input_layout = _layout(self._input.shape)
        self._height, self._width = _spatial_size(self._input.shape, self._input_layout, (256, 256))
        mask_candidates = [value for value in outputs if len(value.shape) == 4]
        if not mask_candidates:
            raise ValueError("XSeg model has no rank-four mask output.")
        self._mask_output = mask_candidates[0]
        self._erosion_px = erosion_px
        self._smoothing_sigma = smoothing_sigma
        self._closed = False

    @property
    def active_providers(self) -> tuple[str, ...]:
        return self._active_providers

    def mask(self, face_rgb: np.ndarray) -> np.ndarray:
        if self._closed or self._session is None:
            raise RuntimeError("The XSeg masker is closed.")
        face = np.asarray(face_rgb)
        if face.dtype != np.uint8 or face.ndim != 3 or face.shape[2] != 3:
            raise ValueError("face_rgb must be an HxWx3 uint8 RGB image.")
        image = _resize_image(face, self._height, self._width) / 255.0
        if self._input_layout == "NCHW":
            image = image.transpose(2, 0, 1)[None]
        else:
            image = image[None]
        values = self._session.run([self._mask_output.name], {self._input_name: np.ascontiguousarray(image, dtype=self._input_dtype)})
        raw = np.asarray(values[0], dtype=np.float32)
        layout = _layout(self._mask_output.shape, channels=1)
        mask = raw[0, 0] if layout == "NCHW" else raw[0, ..., 0]
        if mask.size and (float(np.nanmin(mask)) < 0.0 or float(np.nanmax(mask)) > 1.0):
            mask = 1.0 / (1.0 + np.exp(-np.clip(mask, -40.0, 40.0)))
        mask = np.clip(mask, 0.0, 1.0)
        if mask.shape != face.shape[:2]:
            mask = _resize_image(np.repeat(mask[..., None], 3, axis=2), face.shape[0], face.shape[1])[..., 0]
        if self._smoothing_sigma > 0.0:
            mask = ndimage.gaussian_filter(mask, sigma=self._smoothing_sigma, mode="nearest")
        if self._erosion_px:
            size = self._erosion_px * 2 + 1
            mask = ndimage.minimum_filter(mask, size=size, mode="constant", cval=0.0)
        return np.clip(mask, 0.0, 1.0).astype(np.float32)

    def close(self) -> None:
        if not self._closed:
            self._session = None
            self._closed = True
            _release_cuda_allocations()

    def __enter__(self) -> XSegOcclusionMasker:
        if self._closed:
            raise RuntimeError("The XSeg masker is closed.")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


@dataclass(frozen=True)
class IdentityAnchor:
    embedding: np.ndarray
    anchor_frame_index: int | None
    anchor_count: int
    source_mode: Literal["self_anchor", "reference_photo"]
    confidence: Literal["normal", "low"] = "normal"


def _detect_rgb(detector: object, frame_rgb: np.ndarray) -> list[DetectedFace]:
    frame_bgr = np.ascontiguousarray(frame_rgb[..., ::-1])
    if hasattr(detector, "detect_all"):
        faces = detector.detect_all(frame_bgr, color_order="BGR")
        return list(faces)
    face = detector.detect(frame_bgr, color_order="BGR")
    return [] if face is None else [face]


def _sharpness(image: np.ndarray) -> float:
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    gray = rgb @ np.asarray((0.2126, 0.7152, 0.0722), dtype=np.float32)
    return float(np.var(ndimage.laplace(gray)))


def _normalized_embedding(embedding: np.ndarray) -> np.ndarray:
    value = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(value))
    if value.size < 2 or not np.isfinite(value).all() or norm <= 1e-12:
        raise ValueError("The face embedder returned an invalid identity embedding.")
    return value / norm


def load_reference_face_anchor(
    reference_face_path: str | Path,
    detector: YuNet5PtDetector | object,
    embedder: ArcFaceEmbedder | object,
) -> IdentityAnchor:
    """Load a user reference photo, detect its face, and embed that face directly."""
    from PIL import Image, ImageOps

    path = Path(reference_face_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Reference face photo does not exist: {path}")
    with Image.open(path) as source_image:
        image = np.asarray(ImageOps.exif_transpose(source_image).convert("RGB"), dtype=np.uint8)
    faces = _detect_rgb(detector, image)
    if not faces:
        raise ValueError(f"No face was detected in reference photo {path}.")
    face = max(faces, key=lambda item: (item.score, item.face_size_px))
    aligned = warp_face_5pt(image, face.landmarks_5pt, "arcface112")
    embedding = _normalized_embedding(embedder.embed(aligned, already_aligned=True))
    return IdentityAnchor(embedding, None, 1, "reference_photo", "normal")


@dataclass
class _AnchorCandidate:
    frame_index: int
    face: DetectedFace
    embedding: np.ndarray
    sharpness: float


def select_self_reference_anchor(
    restored_frames_rgb: Sequence[np.ndarray],
    detector: YuNet5PtDetector | object,
    embedder: ArcFaceEmbedder | object,
    *,
    reference_face_path: str | Path | None = None,
    score_threshold: float = 0.72,
    max_abs_yaw_deg: float = 22.0,
    min_face_size_px: float = 140.0,
    cluster_cosine_threshold: float = 0.45,
    reference_frame_index: int | None = None,
) -> IdentityAnchor:
    """Select a medoid anchor from restored frames, without reading ground truth."""
    if reference_face_path is not None:
        return load_reference_face_anchor(reference_face_path, detector, embedder)
    if len(restored_frames_rgb) == 0:
        raise ValueError("At least one restored frame is required for self-anchoring.")
    if reference_frame_index is not None and (
        isinstance(reference_frame_index, bool)
        or not isinstance(reference_frame_index, int)
        or not 0 <= reference_frame_index < len(restored_frames_rgb)
    ):
        raise ValueError("reference_frame_index must identify a frame in the restored sequence.")
    if not 0.0 <= score_threshold <= 1.0 or not 0.0 <= cluster_cosine_threshold <= 1.0:
        raise ValueError("Anchor score and cosine thresholds must be in [0, 1].")
    eligible: list[_AnchorCandidate] = []
    visible: list[_AnchorCandidate] = []
    selected_indices = range(len(restored_frames_rgb)) if reference_frame_index is None else (reference_frame_index,)
    for frame_index in selected_indices:
        raw_frame = restored_frames_rgb[frame_index]
        frame = np.asarray(raw_frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"restored_frames_rgb[{frame_index}] must be an HxWx3 uint8 RGB frame.")
        for face in _detect_rgb(detector, frame):
            if face.score < 0.60:
                continue
            aligned = warp_face_5pt(frame, face.landmarks_5pt, "arcface112")
            embedding = _normalized_embedding(embedder.embed(aligned, already_aligned=True))
            item = _AnchorCandidate(frame_index, face, embedding, _sharpness(aligned))
            visible.append(item)
            if (
                face.score >= score_threshold
                and abs(face.yaw_estimate_deg) <= max_abs_yaw_deg
                and face.face_size_px >= min_face_size_px
            ):
                eligible.append(item)
    low_confidence = not bool(eligible)
    pool = eligible if eligible else visible
    if not pool:
        raise ValueError("No face passed the YuNet detection threshold; no identity anchor can be selected.")
    if low_confidence:
        selected = max(pool, key=lambda item: (item.face.face_size_px, item.sharpness, item.face.score))
        return IdentityAnchor(selected.embedding.copy(), selected.frame_index, 1, "self_anchor", "low")

    matrix = np.stack([item.embedding for item in pool])
    similarities = matrix @ matrix.T
    best_group: list[int] = []
    best_key = (-1, -math.inf, -math.inf)
    for center in range(len(pool)):
        group = np.flatnonzero(similarities[center] >= cluster_cosine_threshold).tolist()
        if not group:
            group = [center]
        group_matrix = similarities[np.ix_(group, group)]
        average_similarity = float(group_matrix.mean())
        sharpness_sum = float(sum(pool[index].sharpness for index in group))
        key = (len(group), average_similarity, sharpness_sum)
        if key > best_key:
            best_key, best_group = key, group
    group_similarities = similarities[np.ix_(best_group, best_group)]
    medoid_local = int(np.argmax(group_similarities.mean(axis=1)))
    medoid = pool[best_group[medoid_local]]
    return IdentityAnchor(
        embedding=medoid.embedding.copy(),
        anchor_frame_index=medoid.frame_index,
        anchor_count=len(best_group),
        source_mode="self_anchor",
        confidence="normal",
    )


SwapperBackend = Literal["off", "hyperswap_1a_256", "ghost_2_256", "inswapper_128_fp16"]


@dataclass(frozen=True)
class FaceIdentityConfig:
    """Configuration for offline Pass 2 identity locking."""

    swapper_backend: SwapperBackend = "off"
    allow_non_commercial_identity_models: bool = False
    model_dir: str | Path | None = None
    detection_model_path: str | Path | None = None
    arcface_model_path: str | Path | None = None
    swapper_model_path: str | Path | None = None
    xseg_model_path: str | Path | None = None
    detection_score_threshold: float = 0.60
    anchor_score_threshold: float = 0.72
    anchor_max_abs_yaw_deg: float = 22.0
    anchor_min_face_size_px: float = 140.0
    anchor_cluster_cosine_threshold: float = 0.45
    temporal_alpha: float = 0.22
    restore_aligned_faces: bool = True
    restoration_backend: Literal["auto", "codeformer", "gfpgan"] = "auto"
    restoration_device: str = "cuda"
    reference_frame_index: int | None = None
    face_fidelity: float = 0.7
    weights_roots: Sequence[str | Path] | None = None

    def __post_init__(self) -> None:
        if self.swapper_backend not in ("off", "hyperswap_1a_256", "ghost_2_256", "inswapper_128_fp16"):
            raise ValueError(f"Unsupported swapper backend {self.swapper_backend!r}.")
        for name in ("detection_score_threshold", "anchor_score_threshold", "anchor_cluster_cosine_threshold", "temporal_alpha"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1].")
        if not math.isfinite(self.anchor_max_abs_yaw_deg) or self.anchor_max_abs_yaw_deg < 0.0:
            raise ValueError("anchor_max_abs_yaw_deg must be finite and non-negative.")
        if not math.isfinite(self.anchor_min_face_size_px) or self.anchor_min_face_size_px <= 0.0:
            raise ValueError("anchor_min_face_size_px must be finite and positive.")
        if self.reference_frame_index is not None and (
            isinstance(self.reference_frame_index, bool)
            or not isinstance(self.reference_frame_index, int)
            or self.reference_frame_index < 0
        ):
            raise ValueError("reference_frame_index must be a non-negative integer or None.")
        if not math.isfinite(self.face_fidelity) or not 0.0 <= self.face_fidelity <= 1.0:
            raise ValueError("face_fidelity must be finite and in [0, 1].")
        if self.weights_roots is not None:
            object.__setattr__(self, "weights_roots", tuple(Path(root).expanduser() for root in self.weights_roots))


@dataclass
class _TemporalFaceState:
    frame_index: int
    aligned_rgb: np.ndarray
    center_xy: tuple[float, float]
    face_size_px: float
    yaw_deg: float


def yaw_blend_weight(yaw_estimate_deg: float) -> float:
    """Keep full strength through 35 degrees and cosine-fade to zero at 68."""
    yaw = abs(float(yaw_estimate_deg))
    if yaw <= 35.0:
        return 1.0
    if yaw >= 68.0:
        return 0.0
    phase = (yaw - 35.0) / (68.0 - 35.0)
    return float(0.5 * (1.0 + math.cos(math.pi * phase)))


def _identity_blend_for_size(face_size_px: float) -> float:
    if face_size_px < 120.0:
        return 1.0
    if face_size_px < 220.0:
        return 0.92
    return 0.58


def _restoration_settings(face_size_px: float) -> tuple[float, float]:
    """Empirically calibrated CodeFormer opacity: avoid crunchiness on small faces."""
    if face_size_px < 120.0:
        return 0.50, 0.0
    if face_size_px < 200.0:
        return 0.50, 0.15
    return 0.50, 0.28


def _inner_face_mask(shape: tuple[int, int], *, feather: float = 0.10) -> np.ndarray:
    height, width = shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    nx = (x - (width - 1) * 0.5) / max(1.0, width * 0.445)
    ny = (y - (height - 1) * 0.52) / max(1.0, height * 0.48)
    radius = np.sqrt(nx * nx + ny * ny)
    start = 1.0 - feather
    mask = np.zeros(shape, dtype=np.float32)
    mask[radius <= start] = 1.0
    edge = (radius > start) & (radius < 1.0)
    phase = np.clip((radius[edge] - start) / feather, 0.0, 1.0)
    mask[edge] = 0.5 * (1.0 + np.cos(np.pi * phase))
    return mask


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    value = np.clip(np.asarray(rgb, dtype=np.float64) / 255.0, 0.0, 1.0)
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.asarray(
        [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]],
        dtype=np.float64,
    ).T
    xyz /= np.asarray([0.95047, 1.0, 1.08883], dtype=np.float64)
    delta = 6.0 / 29.0
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3.0 * delta**2) + 4.0 / 29.0)
    return np.stack((116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])), axis=-1)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    value = np.asarray(lab, dtype=np.float64)
    fy = (value[..., 0] + 16.0) / 116.0
    fx = fy + value[..., 1] / 500.0
    fz = fy - value[..., 2] / 200.0
    f = np.stack((fx, fy, fz), axis=-1)
    delta = 6.0 / 29.0
    xyz = np.where(f > delta, f**3, 3.0 * delta**2 * (f - 4.0 / 29.0))
    xyz *= np.asarray([0.95047, 1.0, 1.08883], dtype=np.float64)
    linear = xyz @ np.asarray(
        [[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]],
        dtype=np.float64,
    ).T
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.maximum(linear, 0.0) ** (1.0 / 2.4) - 0.055)
    return np.clip(srgb * 255.0, 0.0, 255.0)


def _match_lab_lighting(candidate_rgb: np.ndarray, source_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    candidate = np.asarray(candidate_rgb, dtype=np.float32)
    source = np.asarray(source_rgb, dtype=np.float32)
    region = np.asarray(mask) > 0.5
    if candidate.shape != source.shape or candidate.ndim != 3 or candidate.shape[2] != 3:
        raise ValueError("CIELAB lighting match requires same-shaped RGB images.")
    if int(region.sum()) < 16:
        return candidate
    target_lab, source_lab = _rgb_to_lab(candidate), _rgb_to_lab(source)
    actual = target_lab[region]
    desired = source_lab[region]
    actual_mean, desired_mean = actual.mean(axis=0), desired.mean(axis=0)
    actual_std, desired_std = actual.std(axis=0), desired.std(axis=0)
    gain = np.clip(desired_std / np.maximum(actual_std, 1.0), 0.75, 1.33)
    matched = (target_lab - actual_mean) * gain + desired_mean
    return _lab_to_rgb(matched).astype(np.float32)


class FaceIdentityLocker:
    """Pass 2 per-frame identity lock with occlusion-safe aligned compositing."""

    def __init__(
        self,
        config: FaceIdentityConfig | None = None,
        *,
        detector: YuNet5PtDetector | object | None = None,
        embedder: ArcFaceEmbedder | object | None = None,
        swapper: OnnxFaceSwapper | object | None = None,
        occlusion_masker: XSegOcclusionMasker | object | None = None,
        restorer: object | None = None,
    ) -> None:
        self.config = config or FaceIdentityConfig()
        if (self.config.swapper_backend != "off" or swapper is not None) and not self.config.allow_non_commercial_identity_models:
            raise PermissionError(
                "Identity swapping is disabled until allow_non_commercial_identity_models=True. "
                "The selected ResearchRAIL/non-commercial identity model and its GPL-3.0 project context "
                "require an explicit local opt-in."
            )
        self._closed = False
        self.anchor: IdentityAnchor | None = None
        self._temporal: _TemporalFaceState | None = None
        self._owned: list[object] = []
        try:
            if detector is None:
                detector_path = resolve_face_model_path(
                    "face_detection_yunet_2023mar.onnx",
                    model_path=self.config.detection_model_path,
                    model_dir=self.config.model_dir,
                )
                detector_type = (
                    Scrfd5PtDetector
                    if detector_path.name.casefold() in {"scrfd_34g_gnkps.onnx", "det_10g.onnx"}
                    else YuNet5PtDetector
                )
                detector = self._own(
                    detector_type(
                        detector_path,
                        score_threshold=self.config.detection_score_threshold,
                        device="auto",
                    )
                )
            self.detector = detector
            self.embedder = embedder
            self.swapper = swapper
            self.occlusion_masker = occlusion_masker
            self.restorer = restorer
            for resource in (self.detector, self.embedder, self.swapper, self.occlusion_masker, self.restorer):
                if resource is not None:
                    self._own(resource)
            if self.config.swapper_backend != "off":
                if self.embedder is None:
                    path = resolve_face_model_path(
                        "arcface_w600k_r50.onnx",
                        model_path=self.config.arcface_model_path,
                        model_dir=self.config.model_dir,
                    )
                    self.embedder = self._own(ArcFaceEmbedder(path))
                if self.swapper is None:
                    default_model = {
                        "hyperswap_1a_256": "hyperswap_1a_256.onnx",
                        "ghost_2_256": "ghost_2_256.onnx",
                        "inswapper_128_fp16": "inswapper_128_fp16.onnx",
                    }[self.config.swapper_backend]
                    path = resolve_face_model_path(
                        default_model,
                        model_path=self.config.swapper_model_path,
                        model_dir=self.config.model_dir,
                    )
                    self.swapper = self._own(OnnxFaceSwapper(path))
                if self.occlusion_masker is None:
                    path = resolve_face_model_path(
                        "xseg_3.onnx",
                        model_path=self.config.xseg_model_path,
                        model_dir=self.config.model_dir,
                    )
                    self.occlusion_masker = self._own(XSegOcclusionMasker(path))
        except Exception:
            self.close()
            raise

    def _own(self, resource: object) -> object:
        if not any(existing is resource for existing in self._owned):
            self._owned.append(resource)
        return resource

    @property
    def diagnostics(self) -> dict[str, dict[str, tuple[str, ...]]]:
        """Expose the providers actually selected by loaded ONNX model sessions."""
        providers = {
            name: tuple(getattr(model, "active_providers"))
            for name, model in (
                ("detector", self.detector),
                ("embedder", self.embedder),
                ("swapper", self.swapper),
                ("occlusion_masker", self.occlusion_masker),
            )
            if model is not None and hasattr(model, "active_providers")
        }
        return {"active_providers": providers}

    def set_anchor(self, anchor: IdentityAnchor) -> None:
        if self._closed:
            raise RuntimeError("The face identity locker is closed.")
        self.anchor = IdentityAnchor(
            embedding=_normalized_embedding(anchor.embedding),
            anchor_frame_index=anchor.anchor_frame_index,
            anchor_count=int(anchor.anchor_count),
            source_mode=anchor.source_mode,
            confidence=anchor.confidence,
        )

    def select_anchor(
        self,
        restored_frames_rgb: Sequence[np.ndarray],
        *,
        reference_face_path: str | Path | None = None,
        reference_frame_index: int | None = None,
    ) -> IdentityAnchor:
        if self.embedder is None:
            raise RuntimeError("An ArcFace embedder is required to select an identity anchor.")
        anchor = select_self_reference_anchor(
            restored_frames_rgb,
            self.detector,
            self.embedder,
            reference_face_path=reference_face_path,
            reference_frame_index=(
                self.config.reference_frame_index
                if reference_frame_index is None
                else reference_frame_index
            ),
            score_threshold=self.config.anchor_score_threshold,
            max_abs_yaw_deg=self.config.anchor_max_abs_yaw_deg,
            min_face_size_px=self.config.anchor_min_face_size_px,
            cluster_cosine_threshold=self.config.anchor_cluster_cosine_threshold,
        )
        self.set_anchor(anchor)
        return self.anchor  # type: ignore[return-value]

    def _ensure_restorer(self) -> object | None:
        if not self.config.restore_aligned_faces:
            return None
        if self.restorer is not None:
            return self.restorer
        from nirmal.engines.face_restorer import FaceRestoreConfig, FaceRestorerClient

        checkpoint_dir: Path | None = None
        for root in _model_root_candidates(self.config.model_dir, self.config.weights_roots):
            if any((root / name).is_file() for name in ("codeformer.pth", "GFPGANv1.4.pth")):
                checkpoint_dir = root
                break
        self.restorer = FaceRestorerClient(
            FaceRestoreConfig(
                backend=self.config.restoration_backend,
                device=self.config.restoration_device,
                fidelity_weight=self.config.face_fidelity,
                weights_roots=self.config.weights_roots,
            ),
            checkpoint_dir=checkpoint_dir,
        )
        return self._own(self.restorer)

    @staticmethod
    def _box_center(face: DetectedFace) -> tuple[float, float]:
        return ((face.box[0] + face.box[2]) * 0.5, (face.box[1] + face.box[3]) * 0.5)

    def _motion_allowed(self, face: DetectedFace, frame_index: int) -> bool:
        previous = self._temporal
        if previous is None or previous.frame_index != frame_index - 1:
            return False
        center = self._box_center(face)
        center_motion = math.hypot(center[0] - previous.center_xy[0], center[1] - previous.center_xy[1])
        reference_size = max(1.0, (face.face_size_px + previous.face_size_px) * 0.5)
        scale_change = abs(math.log(max(face.face_size_px, 1.0) / max(previous.face_size_px, 1.0)))
        yaw_change = abs(face.yaw_estimate_deg - previous.yaw_deg)
        return center_motion / reference_size <= 0.35 and scale_change <= 0.35 and yaw_change <= 25.0

    def process_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        frame_index: int,
        hard_cut: bool = False,
    ) -> np.ndarray:
        """Process one RGB frame; all locations outside the soft face mask are exact."""
        if self._closed:
            raise RuntimeError("The face identity locker is closed.")
        frame = np.asarray(frame_rgb)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame_rgb must be an HxWx3 uint8 RGB frame.")
        if hard_cut or (self._temporal is not None and self._temporal.frame_index != frame_index - 1):
            self._temporal = None
        detections = [face for face in _detect_rgb(self.detector, frame) if face.score >= self.config.detection_score_threshold]
        if not detections:
            self._temporal = None
            return frame.copy()
        face = max(detections, key=lambda item: (item.score, item.face_size_px))
        backend_template: FaceTemplate = {
            "off": "swap256",
            "hyperswap_1a_256": "hyperswap256",
            "ghost_2_256": "ghost256",
            "inswapper_128_fp16": "arcface112",
        }[self.config.swapper_backend]
        output_size = 128 if self.config.swapper_backend == "inswapper_128_fp16" else 256
        aligned, transform = warp_face_5pt(
            frame,
            face.landmarks_5pt,
            backend_template,
            output_size=output_size,
            return_transform=True,
        )
        if aligned.ndim == 2:
            aligned = np.repeat(aligned[..., None], 3, axis=2)
        source = aligned.astype(np.float32)
        candidate = source.copy()
        inner_mask = _inner_face_mask(aligned.shape[:2])
        visibility = np.ones(aligned.shape[:2], dtype=np.float32)
        if self.occlusion_masker is not None:
            # XSeg is trained on FFHQ alignment; warp in FFHQ 256x256 when using HyperSwap
            # and project back into the swapper's canonical space for pixel-exact hand/hair cuts.
            if backend_template == "hyperswap256":
                ffhq_256, ffhq_tf = warp_face_5pt(
                    frame, face.landmarks_5pt, "ffhq512", output_size=256, return_transform=True
                )
                xseg_ffhq = np.asarray(self.occlusion_masker.mask(ffhq_256), dtype=np.float32)
                ffhq_to_swap = _matrix3(transform) @ np.linalg.inv(_matrix3(ffhq_tf))
                visibility = _affine_warp(
                    xseg_ffhq, ffhq_to_swap, aligned.shape[:2], order=1, cval=0.0
                ).astype(np.float32)
            else:
                visibility = np.asarray(self.occlusion_masker.mask(aligned), dtype=np.float32)
            if visibility.shape != aligned.shape[:2]:
                raise ValueError("Occlusion masker returned a mask with the wrong geometry.")
            visibility = np.clip(visibility, 0.0, 1.0)
        swap_model_mask = np.ones(aligned.shape[:2], dtype=np.float32)
        if self.swapper is not None:
            if self.anchor is None:
                raise RuntimeError("Set or select a self/reference identity anchor before processing frames.")
            yaw_weight = yaw_blend_weight(face.yaw_estimate_deg)
            strength = _identity_blend_for_size(face.face_size_px) * yaw_weight
            if strength > 0.0:
                if hasattr(self.swapper, "swap_with_mask"):
                    swapped_raw, model_mask = self.swapper.swap_with_mask(aligned, self.anchor.embedding)
                    swapped = np.asarray(swapped_raw, dtype=np.float32)
                    if model_mask is not None and model_mask.shape == aligned.shape[:2]:
                        swap_model_mask = np.clip(model_mask.astype(np.float32), 0.0, 1.0)
                else:
                    swapped = np.asarray(self.swapper.swap(aligned, self.anchor.embedding), dtype=np.float32)
                if swapped.shape != source.shape:
                    raise ValueError("The face swapper returned an image with the wrong aligned size.")
                swap_mask = inner_mask * visibility * swap_model_mask * strength
                candidate = source * (1.0 - swap_mask[..., None]) + swapped * swap_mask[..., None]
        restorer = self._ensure_restorer()
        if restorer is not None:
            _, blend_opacity = _restoration_settings(face.face_size_px)
            fidelity_weight = self.config.face_fidelity
            if blend_opacity > 0.0:
                restored = np.asarray(
                    restorer.restore_aligned_face(
                        np.clip(np.rint(candidate), 0, 255).astype(np.uint8),
                        fidelity_weight=fidelity_weight,
                        blend_opacity=blend_opacity,
                    ),
                    dtype=np.float32,
                )
                if restored.shape != source.shape:
                    raise ValueError("The face restorer returned an image with the wrong aligned size.")
                restore_mask = inner_mask * visibility * swap_model_mask
                candidate = candidate * (1.0 - restore_mask[..., None]) + restored * restore_mask[..., None]
        effective_mask = inner_mask * visibility * swap_model_mask
        if self.swapper is not None or restorer is not None:
            candidate = _match_lab_lighting(candidate, source, effective_mask)
        if self._motion_allowed(face, frame_index) and self._temporal is not None and self.config.temporal_alpha > 0.0:
            temporal_mask = effective_mask * self.config.temporal_alpha
            candidate = candidate * (1.0 - temporal_mask[..., None]) + self._temporal.aligned_rgb.astype(np.float32) * temporal_mask[..., None]

        composite_mask = effective_mask
        warped_face = inverse_warp_face_5pt(candidate.astype(np.float32), transform, frame.shape, order=3, cval=0.0)
        warped_mask = inverse_warp_face_5pt(composite_mask.astype(np.float32), transform, frame.shape, order=1, cval=0.0)
        alpha = np.clip(warped_mask, 0.0, 1.0)
        result = frame.copy()
        active = alpha > 0.0
        if np.any(active):
            original = frame.astype(np.float32)
            blended = original * (1.0 - alpha[..., None]) + np.asarray(warped_face, dtype=np.float32) * alpha[..., None]
            result[active] = np.clip(np.rint(blended[active]), 0, 255).astype(np.uint8)
        self._temporal = _TemporalFaceState(
            frame_index=frame_index,
            aligned_rgb=np.clip(candidate, 0, 255).astype(np.float32),
            center_xy=self._box_center(face),
            face_size_px=face.face_size_px,
            yaw_deg=face.yaw_estimate_deg,
        )
        return result

    def process_frames(
        self,
        frames_rgb: Sequence[np.ndarray],
        *,
        hard_cut_frames: Sequence[int] = (),
        reference_face_path: str | Path | None = None,
        reference_frame_index: int | None = None,
        anchor: IdentityAnchor | None = None,
    ) -> list[np.ndarray]:
        """Select a self-anchor if needed, then process a sequence with cut resets."""
        if self._closed:
            raise RuntimeError("The face identity locker is closed.")
        if len(frames_rgb) == 0:
            return []
        if self.swapper is not None:
            if anchor is not None:
                self.set_anchor(anchor)
            elif self.anchor is None:
                self.select_anchor(
                    frames_rgb,
                    reference_face_path=reference_face_path,
                    reference_frame_index=reference_frame_index,
                )
        hard_cuts = {int(index) for index in hard_cut_frames}
        return [
            self.process_frame(frame, frame_index=index, hard_cut=index in hard_cuts)
            for index, frame in enumerate(frames_rgb)
        ]

    def refine(
        self,
        frames_rgb: Sequence[np.ndarray],
        regions: Sequence[object] | None = None,
        *,
        hard_cut_frames: Sequence[int] = (),
        cancel_check: object | None = None,
        reference_face_path: str | Path | None = None,
        reference_frame_index: int | None = None,
    ) -> list[np.ndarray]:
        """Adapter matching MultiSpecialistOrchestrator's face_identity_refiner hook."""
        del regions
        if len(frames_rgb) == 0:
            return []
        if self.swapper is not None and self.anchor is None:
            selected_reference_index = (
                self.config.reference_frame_index
                if reference_frame_index is None
                else reference_frame_index
            )
            if selected_reference_index is not None or reference_face_path is not None:
                self.select_anchor(
                    frames_rgb,
                    reference_face_path=reference_face_path,
                    reference_frame_index=selected_reference_index,
                )
            else:
                # Sample at most 150 frames for a default self-anchor.
                stride = max(1, len(frames_rgb) // 150)
                sample = [np.asarray(frames_rgb[i]) for i in range(0, len(frames_rgb), stride)]
                self.select_anchor(sample, reference_face_path=reference_face_path)
        hard_cuts = {int(index) for index in hard_cut_frames}
        out: list[np.ndarray] = []
        for index in range(len(frames_rgb)):
            if callable(cancel_check) and cancel_check():
                raise RuntimeError("FaceIdentityLocker cancelled during refine()")
            out.append(
                self.process_frame(
                    np.asarray(frames_rgb[index]),
                    frame_index=index,
                    hard_cut=index in hard_cuts,
                )
            )
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._temporal = None
        seen: set[int] = set()
        for resource in reversed(self._owned):
            if id(resource) in seen:
                continue
            seen.add(id(resource))
            close = getattr(resource, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        self._owned.clear()
        self._closed = True
        _release_cuda_allocations()

    def __enter__(self) -> FaceIdentityLocker:
        if self._closed:
            raise RuntimeError("The face identity locker is closed.")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


__all__ = [
    "ARCFACE_112_TEMPLATE",
    "SWAP_256_TEMPLATE",
    "GHOST_256_TEMPLATE",
    "FFHQ_512_TEMPLATE",
    "ArcFaceEmbedder",
    "DetectedFace",
    "FaceIdentityConfig",
    "FaceIdentityLocker",
    "IdentityAnchor",
    "OnnxFaceSwapper",
    "XSegOcclusionMasker",
    "YuNet5PtDetector",
    "Scrfd5PtDetector",
    "decode_yunet_outputs",
    "estimate_similarity_transform",
    "get_face_template",
    "inverse_warp_face_5pt",
    "load_reference_face_anchor",
    "resolve_face_model_path",
    "select_self_reference_anchor",
    "warp_face_5pt",
    "yaw_blend_weight",
]
