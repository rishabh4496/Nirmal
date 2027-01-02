"""Single-face restoration with crop context, temporal blending, and soft compositing.

The model dependencies are imported only when a client is constructed. Frames
cross this interface as ordinary RGB NumPy arrays; tensors stay inside the
client and are never intended to cross a worker or process boundary.
"""

from __future__ import annotations

import gc
import inspect
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Literal, Sequence

import numpy as np


BackendName = Literal["auto", "codeformer", "gfpgan"]
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceRestoreConfig:
    """Runtime and image-processing settings for face restoration."""

    backend: BackendName = "auto"
    fidelity_weight: float = 0.45
    pre_antialias_sigma: float | None = None
    context_expand: float = 1.35
    temporal_blend_alpha: float = 0.35
    color_match_border: bool = True
    device: str = "cuda"
    batch_size: int = 4
    use_fp16: bool = True
    weights_roots: Sequence[Path] | None = None

    def __post_init__(self) -> None:
        if self.backend not in ("auto", "codeformer", "gfpgan"):
            raise ValueError("backend must be 'auto', 'codeformer', or 'gfpgan'.")
        if not math.isfinite(self.fidelity_weight) or not 0.0 <= self.fidelity_weight <= 1.0:
            raise ValueError("fidelity_weight must be finite and in [0, 1].")
        if self.pre_antialias_sigma is not None and (
            not math.isfinite(self.pre_antialias_sigma) or self.pre_antialias_sigma <= 0.0
        ):
            raise ValueError("pre_antialias_sigma must be finite and positive when provided.")
        if not math.isfinite(self.context_expand) or self.context_expand < 1.0:
            raise ValueError("context_expand must be finite and at least 1.0.")
        if not math.isfinite(self.temporal_blend_alpha) or not 0.0 <= self.temporal_blend_alpha <= 1.0:
            raise ValueError("temporal_blend_alpha must be finite and in [0, 1].")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty PyTorch device string.")
        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool) or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if not isinstance(self.use_fp16, bool):
            raise ValueError("use_fp16 must be a boolean.")
        if self.weights_roots is not None:
            object.__setattr__(
                self,
                "weights_roots",
                tuple(Path(root).expanduser() for root in self.weights_roots),
            )


class FaceRestorerUnavailableError(RuntimeError):
    """Raised when neither an installed backend nor a usable checkpoint is available."""


class FaceRestorerClient:
    """Load a Spandrel face model and restore face crops or a short frame span.

    ``checkpoint_dir`` may point to a directory containing ``codeformer.pth``
    and/or ``GFPGANv1.4.pth``. When omitted, the client checks the configured
    environment variable and model directories next to the Nirmal checkout.
    """

    MODEL_FILES: dict[str, str] = {
        "codeformer": "codeformer.pth",
        "gfpgan": "GFPGANv1.4.pth",
    }

    def __init__(
        self,
        config: FaceRestoreConfig | None = None,
        *,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        self.config = config or FaceRestoreConfig()
        self._torch: object | None = None
        self._descriptor: object | None = None
        self._model: object | None = None
        self._model_kwargs: dict[str, float] = {}
        self._backend: str | None = None
        self._checkpoint: Path | None = None
        self._closed = False
        self._lock = RLock()
        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self._load_model()

    @property
    def backend(self) -> str:
        """Name of the backend that was loaded."""
        if self._backend is None:
            raise RuntimeError("The face-restorer model is not loaded.")
        return self._backend

    @property
    def checkpoint(self) -> Path | None:
        """Path of the loaded local checkpoint."""
        return self._checkpoint

    def __enter__(self) -> FaceRestorerClient:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    @classmethod
    def _candidate_checkpoint_dirs(
        cls, weights_roots: Sequence[Path] | None = None
    ) -> list[Path]:
        candidates: list[Path] = []
        for root in weights_roots or ():
            candidates.extend((Path(root).expanduser() / "restoration" / "specialists", Path(root).expanduser() / "specialists", Path(root).expanduser()))
        for value in os.environ.get("NIRMAL_WEIGHTS_ROOTS", "").split(os.pathsep):
            if value.strip():
                root = Path(value.strip()).expanduser()
                candidates.extend((root / "restoration" / "specialists", root / "specialists", root))
        for name in ("KUKKIRI_WEIGHTS_ROOT", "NIRMAL_RESTORATION_MODEL_ROOT"):
            configured = os.environ.get(name, "").strip()
            if configured:
                root = Path(configured).expanduser()
                candidates.extend((root / "restoration" / "specialists", root / "specialists", root))
        configured = os.environ.get("NIRMAL_RESTORATION_MODEL_DIR")
        if configured:
            candidates.append(Path(configured).expanduser())

        models_root = os.environ.get("NIRMAL_MODELS_ROOT")
        if models_root:
            root = Path(models_root).expanduser()
            candidates.extend((root / "restoration" / "specialists", root / "specialists", root))
        try:
            from nirmal.model_paths import default_models_root

            root = default_models_root()
            candidates.extend((root / "restoration" / "specialists", root / "specialists", root))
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
            adopted_roots = LocalModelManifest(manifest_path).adopted_roots()
            for root in adopted_roots:
                candidates.extend((root / "restoration" / "specialists", root / "specialists", root))
        except (ImportError, OSError, TypeError, ValueError):
            pass

        checkout_root = Path(__file__).resolve().parents[3]
        candidates.extend(
            (
                checkout_root / "nirmal-core" / "models" / "restoration" / "specialists",
                checkout_root / "models" / "restoration" / "specialists",
                Path("F:/models for offine"),
                Path("F:/kukkiri/models"),
            )
        )
        unique: list[Path] = []
        seen: set[str] = set()
        for candidate in candidates:
            key = os.path.normcase(str(candidate.resolve(strict=False)))
            if key not in seen:
                seen.add(key)
                unique.append(candidate)
        return unique

    def _checkpoint_dirs(self) -> list[Path]:
        if self._checkpoint_dir is None:
            return self._candidate_checkpoint_dirs(self.config.weights_roots)
        if self._checkpoint_dir.suffix.lower() in {".pth", ".onnx"}:
            return [self._checkpoint_dir.parent]
        return [self._checkpoint_dir]

    def _find_checkpoint(self, backend: str) -> Path | None:
        expected = self.MODEL_FILES[backend]
        if self._checkpoint_dir is not None and self._checkpoint_dir.suffix.lower() == ".pth":
            return self._checkpoint_dir if self._checkpoint_dir.name.casefold() == expected.casefold() else None
        for directory in self._checkpoint_dirs():
            path = directory / expected
            if path.is_file():
                return path
        return None

    def _load_model(self) -> None:
        import torch

        try:
            selected_device = torch.device(self.config.device)
        except (TypeError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Invalid face-restoration device {self.config.device!r}: {exc}") from exc
        if selected_device.type == "cuda" and not torch.cuda.is_available():
            raise FaceRestorerUnavailableError(
                f"CUDA device {selected_device} was requested, but CUDA is unavailable."
            )
        if selected_device.type == "cuda" and selected_device.index is not None:
            if selected_device.index >= torch.cuda.device_count():
                raise FaceRestorerUnavailableError(f"CUDA device {selected_device} is not present.")

        requested = (
            ("codeformer", "gfpgan")
            if self.config.backend == "auto"
            else (self.config.backend,)
        )
        failures: list[str] = []
        for backend in requested:
            checkpoint = self._find_checkpoint(backend)
            if checkpoint is None:
                failures.append(f"{backend}: {self.MODEL_FILES[backend]} was not found")
                continue
            try:
                descriptor = self._load_descriptor(checkpoint, selected_device)
                model = descriptor.model
                model.eval()
                self._torch = torch
                self._descriptor = descriptor
                self._model = model
                self._model_kwargs = self._fidelity_kwargs(
                    model,
                    backend,
                    self.config.fidelity_weight,
                )
                self._backend = backend
                self._checkpoint = checkpoint
                if failures:
                    logger.warning(
                        "Face restoration selected %s after earlier local model failures: %s",
                        backend,
                        "; ".join(failures),
                    )
                return
            except Exception as exc:
                failures.append(f"{backend}: {type(exc).__name__}: {exc}")
                self._descriptor = None
                self._model = None
                gc.collect()
                if selected_device.type == "cuda":
                    torch.cuda.empty_cache()

        # Offline installs often ship GPEN ONNX without CodeFormer/GFPGAN .pth
        # weights. Keep this path local and use CUDAExecutionProvider when
        # available; otherwise the tensor fallback below remains fully CUDA.
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None
        if ort is not None:
            onnx_candidates = ([self._checkpoint_dir] if self._checkpoint_dir is not None and self._checkpoint_dir.suffix.lower() == ".onnx" else []) + [
                directory / filename
                for directory in self._checkpoint_dirs()
                for filename in ("GPEN-BFR-512.onnx", "GPEN-BFR-256.onnx", "GPEN-BFR-1024.onnx")
            ]
            onnx_path = next((path for path in onnx_candidates if path.is_file()), None)
            if onnx_path is not None:
                try:
                    available = set(ort.get_available_providers())
                    if selected_device.type == "cuda" and "CUDAExecutionProvider" in available:
                        preload = getattr(ort, "preload_dlls", None)
                        if callable(preload):
                            try:
                                preload(cuda=True, cudnn=True)
                            except Exception:
                                pass
                        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    else:
                        providers = ["CPUExecutionProvider"]
                    session = ort.InferenceSession(str(onnx_path), providers=providers)
                    input_meta = session.get_inputs()[0]
                    output_meta = session.get_outputs()[0]
                    self._torch = torch
                    self._descriptor = None
                    self._model = None
                    self._onnx_session = session
                    self._onnx_input_name = input_meta.name
                    self._onnx_output_name = output_meta.name
                    self._onnx_path = onnx_path
                    self._backend = "gpen_onnx"
                    self._checkpoint = onnx_path
                    logger.warning(
                        "Face restoration selected GPEN ONNX after local checkpoint failures: %s",
                        "; ".join(failures) if failures else "no CodeFormer/GFPGAN checkpoint was found",
                    )
                    return
                except Exception as exc:
                    failures.append(f"gpen_onnx: {type(exc).__name__}: {exc}")

        # Clean algorithmic fallback for offline machines without optional
        # face weights. This is an actual CUDA tensor detail pass, not passthrough.
        self._torch = torch
        self._descriptor = None
        self._model = None
        self._backend = f"{selected_device.type}_tensor_bilateral_detail"
        self._checkpoint = None
        self._onnx_session = None
        self._onnx_input_name = None
        self._onnx_output_name = None
        self._onnx_path = None
        logger.warning(
            "Face restoration fell back to %s after local checkpoint loading failed: %s",
            self._backend,
            "; ".join(failures) if failures else "no local CodeFormer/GFPGAN/GPEN checkpoint was found",
        )
        return

    @staticmethod
    def _load_descriptor(checkpoint: Path, device: object) -> object:
        import spandrel

        registry = spandrel.MAIN_REGISTRY.copy()
        try:
            import spandrel_extra_arches
        except ImportError:
            pass
        else:
            registry.add(*spandrel_extra_arches.EXTRA_REGISTRY, ignore_duplicates=True)
        descriptor = spandrel.ModelLoader(device=device, registry=registry).load_from_file(checkpoint)
        if not isinstance(descriptor, spandrel.ImageModelDescriptor):
            raise ValueError("Spandrel did not identify the checkpoint as an image model.")
        if descriptor.input_channels != 3 or descriptor.output_channels != 3:
            raise ValueError("Face restoration requires a three-channel RGB image model.")
        if int(descriptor.scale) != 1:
            raise ValueError(f"Face restoration requires scale 1, got scale {descriptor.scale}.")
        return descriptor

    @staticmethod
    def _fidelity_kwargs(model: object, backend: str, fidelity_weight: float) -> dict[str, float]:
        if backend != "codeformer":
            return {}
        try:
            signature = inspect.signature(model.forward)
        except (AttributeError, TypeError, ValueError):
            return {"weight": fidelity_weight}
        parameters = signature.parameters
        if "weight" in parameters:
            return {"weight": fidelity_weight}
        if "w" in parameters:
            return {"w": fidelity_weight}
        if any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
            return {"weight": fidelity_weight}
        return {}

    def _ensure_open(self) -> None:
        if self._closed or self._backend is None or self._torch is None:
            raise RuntimeError("The face-restorer client is closed or has no loaded model.")

    @staticmethod
    def _validate_rgb(image: np.ndarray, *, name: str) -> np.ndarray:
        array = np.asarray(image)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"{name} must be an HxWx3 uint8 RGB array.")
        if array.shape[0] < 1 or array.shape[1] < 1:
            raise ValueError(f"{name} must have non-zero width and height.")
        return array

    @staticmethod
    def _resize_rgb(image: np.ndarray, height: int, width: int) -> np.ndarray:
        """Resize an HWC image with center-aligned bilinear interpolation."""
        source = np.asarray(image, dtype=np.float32)
        if source.ndim != 3 or source.shape[2] != 3:
            raise ValueError("RGB resize expects an HxWx3 array.")
        in_height, in_width = source.shape[:2]
        if in_height == height and in_width == width:
            return source.copy()
        if height < 1 or width < 1:
            raise ValueError("Resize dimensions must be positive.")
        y = np.clip((np.arange(height, dtype=np.float32) + 0.5) * in_height / height - 0.5, 0, in_height - 1)
        x = np.clip((np.arange(width, dtype=np.float32) + 0.5) * in_width / width - 0.5, 0, in_width - 1)
        y0 = np.floor(y).astype(np.intp)
        x0 = np.floor(x).astype(np.intp)
        y1 = np.minimum(y0 + 1, in_height - 1)
        x1 = np.minimum(x0 + 1, in_width - 1)
        wy = (y - y0)[:, None, None]
        wx = (x - x0)[None, :, None]
        top = source[y0[:, None], x0[None, :]] * (1.0 - wx) + source[y0[:, None], x1[None, :]] * wx
        bottom = source[y1[:, None], x0[None, :]] * (1.0 - wx) + source[y1[:, None], x1[None, :]] * wx
        return top * (1.0 - wy) + bottom * wy

    @staticmethod
    def _expand_box_to_square(
        box: tuple[int, int, int, int],
        frame_shape: tuple[int, ...],
        context_expand: float,
    ) -> tuple[int, int, int, int]:
        """Return a centered square crop around a clipped half-open face box."""
        if len(frame_shape) < 2:
            raise ValueError("frame_shape must contain height and width.")
        frame_height, frame_width = int(frame_shape[0]), int(frame_shape[1])
        if frame_height < 1 or frame_width < 1:
            raise ValueError("Frame dimensions must be positive.")
        if len(box) != 4:
            raise ValueError("Face boxes must contain x1, y1, x2, and y2.")
        x1, y1, x2, y2 = (int(value) for value in box)
        x1, x2 = max(0, min(frame_width, x1)), max(0, min(frame_width, x2))
        y1, y2 = max(0, min(frame_height, y1)), max(0, min(frame_height, y2))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Face box must overlap the frame and have positive area.")
        side = max(1, int(math.ceil(max(x2 - x1, y2 - y1) * context_expand)))
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        crop_x1 = int(math.floor(center_x - side / 2.0))
        crop_y1 = int(math.floor(center_y - side / 2.0))
        return crop_x1, crop_y1, crop_x1 + side, crop_y1 + side

    @staticmethod
    def _extract_square_crop(
        frame: np.ndarray,
        bounds: tuple[int, int, int, int],
    ) -> np.ndarray:
        x1, y1, x2, y2 = bounds
        height, width = frame.shape[:2]
        side_x, side_y = x2 - x1, y2 - y1
        if side_x != side_y or side_x < 1:
            raise ValueError("Crop bounds must describe a positive square.")
        src_x1, src_y1 = max(0, x1), max(0, y1)
        src_x2, src_y2 = min(width, x2), min(height, y2)
        if src_x2 <= src_x1 or src_y2 <= src_y1:
            raise ValueError("Face crop does not intersect the frame.")
        crop = frame[src_y1:src_y2, src_x1:src_x2]
        pad = (
            (max(0, -y1), max(0, y2 - height)),
            (max(0, -x1), max(0, x2 - width)),
            (0, 0),
        )
        if any(before or after for before, after in pad[:2]):
            mode = "reflect" if crop.shape[0] > 1 and crop.shape[1] > 1 else "edge"
            crop = np.pad(crop, pad, mode=mode)
        if crop.shape[:2] != (side_y, side_x):
            raise ValueError("Unable to form a square crop from the requested bounds.")
        return crop

    @staticmethod
    def _map_box_to_crop(
        box: tuple[int, int, int, int],
        bounds: tuple[int, int, int, int],
        output_size: int = 512,
    ) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        crop_x1, crop_y1, crop_x2, crop_y2 = bounds
        side = crop_x2 - crop_x1
        scale = output_size / side
        return (
            max(0, min(output_size, int(math.floor((x1 - crop_x1) * scale)))),
            max(0, min(output_size, int(math.floor((y1 - crop_y1) * scale)))),
            max(0, min(output_size, int(math.ceil((x2 - crop_x1) * scale)))),
            max(0, min(output_size, int(math.ceil((y2 - crop_y1) * scale)))),
        )

    @staticmethod
    def _estimate_axis_period(
        grad_1d: np.ndarray,
        min_period: int = 6,
        max_period: int = 48,
    ) -> int | None:
        """Detect an isolated mosaic block-boundary period from a 1D gradient profile."""
        n = int(grad_1d.shape[0])
        if n < min_period * 3:
            return None
        padded = np.pad(grad_1d, (2, 2), mode="edge")
        local_bg = (padded[:-4] + padded[1:-3] + padded[3:-1] + padded[4:]) * 0.25
        hp = np.maximum(0.0, grad_1d - local_bg)
        if float(hp.std()) < 0.35:
            return None
        hi = min(max_period, n // 2)
        scores: dict[int, float] = {}
        for lag in range(min_period, hi + 1):
            a = hp[:-lag]
            b = hp[lag:]
            denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
            if denom > 1e-8:
                scores[lag] = float(np.dot(a, b) / denom)
        if not scores:
            return None

        def _prominence(lag: int) -> float:
            neighbors = [scores[k] for k in (lag - 2, lag - 1, lag + 1, lag + 2) if k in scores]
            base = float(np.median(neighbors)) if neighbors else 0.0
            return scores[lag] - base

        best_lag = max(scores, key=lambda k: scores[k])
        best_score = scores[best_lag]
        best_prom = _prominence(best_lag)
        if best_score < 0.28 or best_prom < 0.20:
            return None

        # Prefer fundamental periods over 2x/3x harmonics (e.g., 38 -> 19, 32 -> 16).
        for div in (2, 3):
            center = int(round(best_lag / div))
            best_sub: int | None = None
            for cand in range(max(min_period, center - 1), min(hi, center + 1) + 1):
                if (
                    cand in scores
                    and scores[cand] >= 0.55 * best_score
                    and scores[cand] >= 0.28
                    and _prominence(cand) >= 0.20
                ):
                    if best_sub is None or scores[cand] > scores[best_sub]:
                        best_sub = cand
            if best_sub is not None:
                return best_sub
        return best_lag

    @classmethod
    def _estimate_mosaic_block_size(
        cls,
        crop_rgb: np.ndarray,
        *,
        min_period: int = 6,
        max_period: int = 48,
    ) -> tuple[int, int] | None:
        """Estimate rectangular mosaic block size (block_w, block_h) or return None.

        Uses high-pass 1D gradient autocorrelation so smooth natural gradients and
        clean/blurred portraits return None instead of triggering over-smoothing.
        """
        arr = np.asarray(crop_rgb, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return None
        if arr.shape[0] < min_period * 3 + 1 or arr.shape[1] < min_period * 3 + 1:
            return None
        gray = arr.mean(axis=2)
        gx = np.abs(np.diff(gray, axis=1)).mean(axis=0)
        gy = np.abs(np.diff(gray, axis=0)).mean(axis=1)
        period_x = cls._estimate_axis_period(gx, min_period=min_period, max_period=max_period)
        if period_x is None:
            return None
        period_y = cls._estimate_axis_period(gy, min_period=min_period, max_period=max_period)
        if period_y is None:
            return None
        return (period_x, period_y)

    @classmethod
    def _resolve_antialias_sigma(
        cls,
        region_rgb: np.ndarray | None,
        block_size: tuple[int, int] | None,
        configured_sigma: float | None,
        *,
        crop_scale: float = 1.0,
    ) -> float | tuple[float, float]:
        if configured_sigma is not None:
            return float(configured_sigma)
        effective_block = block_size
        if effective_block is None and region_rgb is not None:
            effective_block = cls._estimate_mosaic_block_size(region_rgb)
        if effective_block is None:
            return 2.0
        block_width, block_height = (max(1, int(value)) for value in effective_block)
        scale = max(0.25, float(crop_scale))
        sigma_x = float(np.clip(0.42 * block_width * scale, 1.5, 22.0))
        sigma_y = float(np.clip(0.42 * block_height * scale, 1.5, 22.0))
        return (sigma_x, sigma_y)

    @staticmethod
    def _gaussian_blur_region(
        region: np.ndarray,
        sigma: float | tuple[float, float],
    ) -> np.ndarray:
        if isinstance(sigma, tuple):
            sigma_x, sigma_y = float(sigma[0]), float(sigma[1])
        else:
            sigma_x = sigma_y = float(sigma)
        result = np.asarray(region, dtype=np.float32)
        mode = "reflect" if result.shape[0] > 1 and result.shape[1] > 1 else "edge"
        if sigma_y > 0.0:
            ry = max(1, int(math.ceil(3.0 * sigma_y)))
            py = np.arange(-ry, ry + 1, dtype=np.float32)
            ky = np.exp(-(py * py) / (2.0 * sigma_y * sigma_y))
            ky /= ky.sum()
            padded_y = np.pad(result, ((ry, ry), (0, 0), (0, 0)), mode=mode)
            filtered_y = np.zeros_like(result)
            for offset, weight in enumerate(ky):
                filtered_y += padded_y[offset : offset + result.shape[0]] * weight
        else:
            filtered_y = result
        if sigma_x > 0.0:
            rx = max(1, int(math.ceil(3.0 * sigma_x)))
            px = np.arange(-rx, rx + 1, dtype=np.float32)
            kx = np.exp(-(px * px) / (2.0 * sigma_x * sigma_x))
            kx /= kx.sum()
            padded_x = np.pad(filtered_y, ((0, 0), (rx, rx), (0, 0)), mode=mode)
            filtered_x = np.zeros_like(filtered_y)
            for offset, weight in enumerate(kx):
                filtered_x += padded_x[:, offset : offset + filtered_y.shape[1]] * weight
            return filtered_x
        return filtered_y

    @staticmethod
    def _gaussian_blur_region_torch(
        region_t: object,
        sigma: float | tuple[float, float],
    ) -> object:
        import torch
        import torch.nn.functional as F

        if isinstance(sigma, tuple):
            sigma_x, sigma_y = float(sigma[0]), float(sigma[1])
        else:
            sigma_x = sigma_y = float(sigma)
        out = region_t
        channels = int(out.shape[1])
        if sigma_y > 0.0:
            ry = max(1, int(math.ceil(3.0 * sigma_y)))
            py = torch.arange(-ry, ry + 1, device=out.device, dtype=out.dtype)
            ky = torch.exp(-(py * py) / (2.0 * sigma_y * sigma_y))
            ky = (ky / ky.sum()).view(1, 1, -1, 1).expand(channels, 1, -1, 1).contiguous()
            h = int(out.shape[2])
            if h > 1 and ry < h:
                out = F.pad(out, (0, 0, ry, ry), mode="reflect")
            else:
                out = F.pad(out, (0, 0, ry, ry), mode="replicate")
            out = F.conv2d(out, ky, groups=channels)
        if sigma_x > 0.0:
            rx = max(1, int(math.ceil(3.0 * sigma_x)))
            px = torch.arange(-rx, rx + 1, device=out.device, dtype=out.dtype)
            kx = torch.exp(-(px * px) / (2.0 * sigma_x * sigma_x))
            kx = (kx / kx.sum()).view(1, 1, 1, -1).expand(channels, 1, 1, -1).contiguous()
            w = int(out.shape[3])
            if w > 1 and rx < w:
                out = F.pad(out, (rx, rx, 0, 0), mode="reflect")
            else:
                out = F.pad(out, (rx, rx, 0, 0), mode="replicate")
            out = F.conv2d(out, kx, groups=channels)
        return out

    @classmethod
    def _antialias_mosaic(
        cls,
        crop_rgb: np.ndarray,
        mosaic_box: tuple[int, int, int, int],
        block_size: tuple[int, int] | None,
        configured_sigma: float | None,
        *,
        crop_scale: float = 1.0,
    ) -> np.ndarray:
        result = np.asarray(crop_rgb, dtype=np.float32).copy()
        x1, y1, x2, y2 = mosaic_box
        x1, x2 = max(0, x1), min(result.shape[1], x2)
        y1, y2 = max(0, y1), min(result.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return result
        region = result[y1:y2, x1:x2]
        sigma = cls._resolve_antialias_sigma(
            region,
            block_size,
            configured_sigma,
            crop_scale=crop_scale,
        )
        result[y1:y2, x1:x2] = cls._gaussian_blur_region(region, sigma)
        return result

    @classmethod
    def _antialias_mosaic_torch(
        cls,
        crop_t: object,
        mosaic_box: tuple[int, int, int, int],
        block_size: tuple[int, int] | None,
        configured_sigma: float | None,
        *,
        crop_scale: float = 1.0,
    ) -> object:
        """Apply separable Gaussian pre-antialiasing directly on a (1, 3, H, W) tensor."""
        result = crop_t.clone()
        height, width = int(result.shape[2]), int(result.shape[3])
        x1, y1, x2, y2 = mosaic_box
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return result
        region_np: np.ndarray | None = None
        if configured_sigma is None and block_size is None:
            region_np = (
                result[0, :, y1:y2, x1:x2]
                .detach()
                .to(device="cpu", dtype=result.dtype)
                .permute(1, 2, 0)
                .numpy()
            )
        sigma = cls._resolve_antialias_sigma(
            region_np,
            block_size,
            configured_sigma,
            crop_scale=crop_scale,
        )
        result[:, :, y1:y2, x1:x2] = cls._gaussian_blur_region_torch(
            result[:, :, y1:y2, x1:x2],
            sigma,
        )
        return result

    @staticmethod
    def _feather_mask(shape: tuple[int, int], feather: float = 0.12) -> np.ndarray:
        """Build a smooth elliptical cosine mask with exact zero outside its ellipse."""
        height, width = int(shape[0]), int(shape[1])
        if height < 1 or width < 1:
            raise ValueError("Feather-mask dimensions must be positive.")
        if not 0.0 < feather < 1.0:
            raise ValueError("feather must be between zero and one.")
        y, x = np.ogrid[:height, :width]
        center_x, center_y = (width - 1) / 2.0, (height - 1) / 2.0
        radius_x, radius_y = max((width - 1) / 2.0, 0.5), max((height - 1) / 2.0, 0.5)
        distance = np.sqrt(((x - center_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2)
        start = 1.0 - feather
        mask = np.zeros((height, width), dtype=np.float32)
        mask[distance <= start] = 1.0
        transition = (distance > start) & (distance < 1.0)
        phase = np.clip((distance[transition] - start) / feather, 0.0, 1.0)
        mask[transition] = 0.5 * (1.0 + np.cos(np.pi * phase))
        return mask

    @staticmethod
    def _color_match_border(
        restored_rgb: np.ndarray,
        source_rgb: np.ndarray,
        *,
        border_fraction: float = 0.12,
    ) -> np.ndarray:
        """Match per-channel RGB mean and standard deviation on the crop border."""
        restored = np.asarray(restored_rgb, dtype=np.float32)
        source = np.asarray(source_rgb, dtype=np.float32)
        if restored.shape != source.shape or restored.ndim != 3 or restored.shape[2] != 3:
            raise ValueError("Color matching requires same-shaped HxWx3 RGB arrays.")
        if not 0.0 < border_fraction < 0.5:
            raise ValueError("border_fraction must be between zero and one half.")
        height, width = restored.shape[:2]
        by = max(1, int(round(height * border_fraction)))
        bx = max(1, int(round(width * border_fraction)))
        ring = np.zeros((height, width), dtype=bool)
        ring[:by] = True
        ring[-by:] = True
        ring[:, :bx] = True
        ring[:, -bx:] = True
        actual = restored[ring]
        target = source[ring]
        actual_mean = actual.mean(axis=0)
        target_mean = target.mean(axis=0)
        actual_std = actual.std(axis=0)
        target_std = target.std(axis=0)
        safe_std = np.maximum(actual_std, 1.0)
        gain = np.clip(target_std / safe_std, 0.70, 1.40)
        matched = (restored - actual_mean) * gain + target_mean
        constant_channels = actual_std < 1.0
        if np.any(constant_channels):
            matched[..., constant_channels] = restored[..., constant_channels] + (
                target_mean[constant_channels] - actual_mean[constant_channels]
            )
        return np.clip(matched, 0.0, 255.0)

    @staticmethod
    def _color_match_border_torch(
        restored_t: object,
        source_t: object,
        *,
        border_fraction: float = 0.12,
    ) -> object:
        """Batched GPU border mean/std color matching for (B, 3, H, W) float tensors."""
        import torch

        if restored_t.shape != source_t.shape or restored_t.ndim != 4 or int(restored_t.shape[1]) != 3:
            raise ValueError("Color matching requires same-shaped Bx3xHxW RGB tensors.")
        if not 0.0 < border_fraction < 0.5:
            raise ValueError("border_fraction must be between zero and one half.")
        batch, _, height, width = (int(dim) for dim in restored_t.shape)
        by = max(1, int(round(height * border_fraction)))
        bx = max(1, int(round(width * border_fraction)))
        ring = torch.zeros((height, width), device=restored_t.device, dtype=torch.bool)
        ring[:by, :] = True
        ring[-by:, :] = True
        ring[:, :bx] = True
        ring[:, -bx:] = True
        flat_r = restored_t[:, :, ring]  # (B, 3, N)
        flat_s = source_t[:, :, ring]    # (B, 3, N)
        actual_mean = flat_r.mean(dim=2).view(batch, 3, 1, 1)
        target_mean = flat_s.mean(dim=2).view(batch, 3, 1, 1)
        actual_std = flat_r.std(dim=2, unbiased=False).view(batch, 3, 1, 1)
        target_std = flat_s.std(dim=2, unbiased=False).view(batch, 3, 1, 1)
        safe_std = actual_std.clamp_min(1.0)
        gain = (target_std / safe_std).clamp(0.70, 1.40)
        matched = (restored_t - actual_mean) * gain + target_mean
        constant = actual_std < 1.0
        if bool(constant.any()):
            shifted = restored_t + (target_mean - actual_mean)
            matched = torch.where(constant, shifted, matched)
        return matched.clamp(0.0, 255.0)

    def _effective_batch_size(self, requested: int | None = None) -> int:
        if requested is not None:
            if not isinstance(requested, int) or isinstance(requested, bool) or requested < 1:
                raise ValueError("batch_size must be a positive integer.")
            return requested
        if self._backend == "gpen_onnx" and self._onnx_session is not None:
            try:
                input_shape = self._onnx_session.get_inputs()[0].shape
                if (
                    input_shape
                    and isinstance(input_shape[0], int)
                    and not isinstance(input_shape[0], bool)
                    and input_shape[0] == 1
                ):
                    return 1
            except Exception:
                pass
        torch = self._torch
        is_cuda = (
            torch is not None
            and str(self.config.device).startswith("cuda")
            and torch.cuda.is_available()
        )
        if is_cuda and self._backend == "gfpgan":
            return 1
        return max(1, int(self.config.batch_size))

    def _run_model_batch(
        self,
        batch_t: object,
        *,
        fidelity_weight: float | None = None,
        use_fp16: bool | None = None,
    ) -> object:
        """Run a (B, 3, 512, 512) float32 tensor in [0, 255] through the model.

        Returns a (B, 3, 512, 512) float32 tensor in [0, 255] on the model device,
        retrying only affected items in FP32 if FP16 produces NaN or Inf values.
        """
        self._ensure_open()
        torch = self._torch
        assert torch is not None
        if not isinstance(batch_t, torch.Tensor) or batch_t.ndim != 4 or tuple(batch_t.shape[1:]) != (3, 512, 512):
            shape = getattr(batch_t, "shape", None)
            raise ValueError(f"The face model input must have shape (B, 3, 512, 512), got {shape}.")
        batch_size = int(batch_t.shape[0])
        tensor = batch_t.to(device=self.config.device, dtype=torch.float32) / 255.0
        if str(tensor.device).startswith("cuda"):
            tensor = tensor.contiguous(memory_format=torch.channels_last)
        effective_fidelity = self.config.fidelity_weight if fidelity_weight is None else fidelity_weight
        if not math.isfinite(float(effective_fidelity)) or not 0.0 <= float(effective_fidelity) <= 1.0:
            raise ValueError("fidelity_weight must be finite and in [0, 1].")

        if self._backend is not None and self._backend.endswith("_tensor_bilateral_detail"):
            # Edge-aware 3x3 bilateral base plus fidelity-controlled detail lift.
            padded = torch.nn.functional.pad(tensor, (1, 1, 1, 1), mode="replicate")
            patches = torch.nn.functional.unfold(padded, kernel_size=3).view(batch_size, 3, 9, 512 * 512)
            center = tensor.view(batch_size, 3, 1, 512 * 512)
            color_distance = (patches - center).square().mean(dim=1, keepdim=True)
            spatial = torch.tensor(
                [0.3679, 0.6065, 0.3679, 0.6065, 1.0, 0.6065, 0.3679, 0.6065, 0.3679],
                device=tensor.device,
                dtype=tensor.dtype,
            ).view(1, 1, 9, 1)
            weights = spatial * torch.exp(-color_distance / (2.0 * 0.08 * 0.08))
            base = (patches * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1e-6)
            base = base.view(batch_size, 3, 512, 512)
            detail = tensor - base
            enhanced = (tensor + detail * (0.45 * (1.0 - float(effective_fidelity)))).clamp(0.0, 1.0)
            return enhanced.mul(255.0)

        if self._backend == "gpen_onnx":
            session = self._onnx_session
            if session is None:
                raise RuntimeError("The GPEN ONNX session is unavailable.")
            input_meta = session.get_inputs()[0]
            shape = input_meta.shape
            model_h = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 512
            model_w = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 512
            model_input = torch.nn.functional.interpolate(tensor, size=(model_h, model_w), mode="bilinear", align_corners=False)
            input_type = str(input_meta.type).casefold()
            if "float16" in input_type:
                model_input = model_input.mul(2.0).sub(1.0)
                np_dtype = np.float16
            elif "double" in input_type or "float64" in input_type:
                model_input = model_input.mul(2.0).sub(1.0)
                np_dtype = np.float64
            elif "float" in input_type:
                model_input = model_input.mul(2.0).sub(1.0)
                np_dtype = np.float32
            elif "uint8" in input_type:
                model_input = model_input.mul(255.0).round().clamp(0.0, 255.0)
                np_dtype = np.uint8
            else:
                np_dtype = np.float32
            onnx_feed = np.ascontiguousarray(
                model_input.contiguous().detach().cpu().numpy().astype(np_dtype, copy=False)
            )
            output = session.run([self._onnx_output_name], {self._onnx_input_name: onnx_feed})[0]
            output_array = np.asarray(output, dtype=np.float32)
            if not np.isfinite(output_array).all():
                raise ValueError("GPEN ONNX returned NaN or Inf values.")
            signed_output = float(output_array.min()) < -0.05
            result = torch.from_numpy(output_array).to(device=tensor.device)
            if result.ndim != 4 or result.shape[1] != 3:
                raise ValueError(f"GPEN ONNX output has unsupported shape {tuple(result.shape)}")
            if signed_output:
                result = (result.clamp(-1.0, 1.0) + 1.0) * 0.5
            else:
                result = result.clamp(0.0, 1.0)
            result = torch.nn.functional.interpolate(result, size=(512, 512), mode="bilinear", align_corners=False)
            result = result * (1.0 - float(effective_fidelity)) + tensor * float(effective_fidelity)
            return result.clamp(0.0, 1.0).mul(255.0)

        source_01 = tensor
        assert self._model is not None
        # Official CodeFormer and GFPGAN checkpoints are trained on [-1, 1] RGB inputs
        # and produce [-1, 1] outputs. Only normalize real Spandrel models (fake test
        # stubs operating in [0, 1] remain compatible when _descriptor is None).
        uses_signed_range = self._descriptor is not None and self._backend in {"codeformer", "gfpgan"}
        model_input = tensor * 2.0 - 1.0 if uses_signed_range else tensor
        model_kwargs = self._model_kwargs
        if fidelity_weight is not None:
            if not math.isfinite(fidelity_weight) or not 0.0 <= fidelity_weight <= 1.0:
                raise ValueError("fidelity_weight must be finite and in [0, 1].")
            if self._backend is not None:
                model_kwargs = self._fidelity_kwargs(self._model, self._backend, fidelity_weight)
        want_fp16 = self.config.use_fp16 if use_fp16 is None else bool(use_fp16)
        run_fp16 = want_fp16 and str(tensor.device).startswith("cuda") and torch.cuda.is_available()

        def _invoke(inp: object, fp16: bool) -> object:
            with torch.inference_mode():
                if fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        res = self._model(inp, **model_kwargs)
                else:
                    res = self._model(inp, **model_kwargs)
            if isinstance(res, (tuple, list)):
                if not res:
                    raise ValueError("The face model returned an empty output sequence.")
                res = res[0]
            if not isinstance(res, torch.Tensor) or res.ndim != 4 or tuple(res.shape) != (int(inp.shape[0]), 3, 512, 512):
                shape = getattr(res, "shape", None)
                raise ValueError(f"The face model returned shape {shape}; expected ({int(inp.shape[0])}, 3, 512, 512).")
            return res

        output = _invoke(model_input, run_fp16)
        if not bool(torch.isfinite(output).all()):
            if run_fp16:
                # Retry the batch in float32 as a unit. Per-item bool()/item()
                # checks synchronize the CUDA stream once for every face crop.
                output = _invoke(model_input, False)
            if not bool(torch.isfinite(output).all()):
                raise ValueError("The face model returned NaN or Inf values.")

        out_f32 = output.detach().to(dtype=torch.float32)
        if uses_signed_range:
            out_f32 = (out_f32.clamp(-1.0, 1.0) + 1.0) * 0.5
        else:
            out_f32 = out_f32.clamp(0.0, 1.0)
        if self._backend == "gfpgan":
            out_f32 = out_f32 * (1.0 - float(effective_fidelity)) + source_01 * float(effective_fidelity)
        return out_f32.clamp(0.0, 1.0).mul(255.0)

    def restore_aligned_batch(self, batch_t: object, *, fidelity_weight: float | None = None) -> object:
        """Restore FFHQ-aligned faces given as (B, 3, 512, 512) floats in [0, 255]."""
        with self._lock:
            return self._run_model_batch(batch_t, fidelity_weight=fidelity_weight)

    def _run_model(
        self,
        crop_rgb: np.ndarray,
        *,
        fidelity_weight: float | None = None,
        use_fp16: bool = False,
    ) -> np.ndarray:
        self._ensure_open()
        image = np.asarray(crop_rgb, dtype=np.float32)
        if image.shape != (512, 512, 3):
            raise ValueError("The face model input must be a 512x512 RGB crop.")
        torch = self._torch
        assert torch is not None
        batch_t = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)[None]))
        out_t = self._run_model_batch(
            batch_t,
            fidelity_weight=fidelity_weight,
            use_fp16=use_fp16,
        )
        return (
            out_t[0]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .permute(1, 2, 0)
            .numpy()
            .copy()
        )

    def restore_aligned_face(
        self,
        aligned_rgb: np.ndarray,
        *,
        fidelity_weight: float | None = None,
        blend_opacity: float = 1.0,
        use_fp16: bool = True,
    ) -> np.ndarray:
        """Restore an already aligned face, preserving its size and blending gently.

        The per-call fidelity setting is applied only to this inference and never
        mutates the client's configured default or a concurrent request's settings.
        """
        face = self._validate_rgb(aligned_rgb, name="aligned_rgb")
        if fidelity_weight is not None and (
            not math.isfinite(fidelity_weight) or not 0.0 <= fidelity_weight <= 1.0
        ):
            raise ValueError("fidelity_weight must be finite and in [0, 1].")
        if not math.isfinite(blend_opacity) or not 0.0 <= blend_opacity <= 1.0:
            raise ValueError("blend_opacity must be finite and in [0, 1].")
        with self._lock:
            self._ensure_open()
            torch = self._torch
            assert torch is not None
            source = torch.from_numpy(np.array(face, copy=True, order="C"))
            source = source.permute(2, 0, 1).unsqueeze(0).to(
                device=self.config.device, dtype=torch.float32
            ).div_(255.0)
            if str(source.device).startswith("cuda"):
                source = source.contiguous(memory_format=torch.channels_last)
            model_input = torch.nn.functional.interpolate(
                source,
                size=(512, 512),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).mul_(255.0)
            restored = self._run_model_batch(
                model_input,
                fidelity_weight=fidelity_weight,
                use_fp16=use_fp16,
            ).div_(255.0)
            native = torch.nn.functional.interpolate(
                restored,
                size=tuple(int(value) for value in face.shape[:2]),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            blended = source.mul(1.0 - blend_opacity).add_(native, alpha=blend_opacity)
            return (
                blended[0]
                .clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .to(device="cpu", dtype=torch.uint8)
                .permute(1, 2, 0)
                .numpy()
                .copy()
            )

    def restore_face_crop(
        self,
        crop_rgb: np.ndarray,
        *,
        block_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Restore a standalone uint8 RGB face crop and return its original size."""
        crop = self._validate_rgb(crop_rgb, name="crop_rgb")
        with self._lock:
            self._ensure_open()
            model_crop = self._resize_rgb(crop, 512, 512)
            model_crop = self._antialias_mosaic(
                model_crop,
                (0, 0, 512, 512),
                block_size,
                self.config.pre_antialias_sigma,
            )
            restored = self._run_model(model_crop)
            native = self._resize_rgb(restored, crop.shape[0], crop.shape[1])
            return np.clip(np.rint(native), 0, 255).astype(np.uint8)

    @staticmethod
    def _build_composite_mask(
        crop_shape: tuple[int, int],
        bounds: tuple[int, int, int, int],
        face_box: tuple[int, int, int, int],
        *,
        coarse_mosaic: bool,
    ) -> np.ndarray:
        """Build a soft composite mask with zero values outside the face region."""
        if coarse_mosaic:
            return FaceRestorerClient._feather_mask(crop_shape, feather=0.22)
        # Composite tightly inside the detected mosaic box (plus a soft feather
        # margin) so surrounding hair, shoulders, and background stay 100% untouched.
        bx1, by1, _bx2, _by2 = bounds
        fx1, fy1, fx2, fy2 = face_box
        pad_x = max(6, int(round((fx2 - fx1) * 0.12)))
        pad_y = max(6, int(round((fy2 - fy1) * 0.12)))
        local_x1 = max(0, (fx1 - bx1) - pad_x)
        local_y1 = max(0, (fy1 - by1) - pad_y)
        local_x2 = min(crop_shape[1], (fx2 - bx1) + pad_x)
        local_y2 = min(crop_shape[0], (fy2 - by1) + pad_y)
        mask = np.zeros(crop_shape, dtype=np.float32)
        if local_x2 > local_x1 and local_y2 > local_y1:
            sub_h = local_y2 - local_y1
            sub_w = local_x2 - local_x1
            feath_x = max(2, int(round(sub_w * 0.14)))
            feath_y = max(2, int(round(sub_h * 0.14)))
            yy = np.arange(sub_h, dtype=np.float32)
            xx = np.arange(sub_w, dtype=np.float32)
            wy = np.minimum(
                np.clip(yy / feath_y, 0.0, 1.0),
                np.clip((sub_h - 1 - yy) / feath_y, 0.0, 1.0),
            )
            wx = np.minimum(
                np.clip(xx / feath_x, 0.0, 1.0),
                np.clip((sub_w - 1 - xx) / feath_x, 0.0, 1.0),
            )
            wy = 0.5 - 0.5 * np.cos(np.pi * wy)
            wx = 0.5 - 0.5 * np.cos(np.pi * wx)
            mask[local_y1:local_y2, local_x1:local_x2] = wy[:, None] * wx[None, :]
        return mask

    def restore_face_sequence(
        self,
        frames_rgb: Sequence[np.ndarray],
        boxes: Sequence[tuple[int, int, int, int]],
        *,
        temporal_group_ids: Sequence[Any] | None = None,
        block_size: tuple[int, int] | None = None,
        batch_size: int | None = None,
        use_fp16: bool | None = None,
    ) -> list[np.ndarray]:
        """Restore one detected face in each frame and composite it with a soft ellipse."""
        if len(frames_rgb) != len(boxes):
            raise ValueError("frames_rgb and boxes must have the same length.")
        if temporal_group_ids is not None and len(temporal_group_ids) != len(frames_rgb):
            raise ValueError("temporal_group_ids must have the same length as frames_rgb.")
        frames = [self._validate_rgb(frame, name=f"frames_rgb[{index}]") for index, frame in enumerate(frames_rgb)]
        if not frames:
            return []

        restored_frames: list[np.ndarray] = []
        with self._lock:
            self._ensure_open()
            torch = self._torch
            assert torch is not None
            import torch.nn.functional as F

            eff_batch = self._effective_batch_size(batch_size)
            is_cuda = str(self.config.device).startswith("cuda") and torch.cuda.is_available()
            want_fp16 = self.config.use_fp16 if use_fp16 is None else bool(use_fp16)

            # Prepare per-frame metadata & native crops (auto-detect block size on native face pixels).
            prepared: list[tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int], np.ndarray, tuple[int, int] | None, bool]] = []
            for frame, raw_box in zip(frames, boxes):
                height, width = frame.shape[:2]
                face_box = self._clip_box(raw_box, width, height)
                fx1, fy1, fx2, fy2 = face_box
                effective_block = block_size
                if effective_block is None and self.config.pre_antialias_sigma is None:
                    effective_block = self._estimate_mosaic_block_size(frame[fy1:fy2, fx1:fx2])
                coarse_mosaic = effective_block is not None and max(effective_block) >= 16
                effective_expand = (
                    max(self.config.context_expand, 1.45)
                    if coarse_mosaic
                    else self.config.context_expand
                )
                bounds = self._expand_box_to_square(face_box, frame.shape, effective_expand)
                crop = self._extract_square_crop(frame, bounds)
                prepared.append((frame, face_box, bounds, crop, effective_block, coarse_mosaic))

            if is_cuda:
                previous_input_t: object | None = None
                previous_restored_t: object | None = None
                previous_group_id: Any = object()
                for start in range(0, len(prepared), eff_batch):
                    chunk = prepared[start : start + eff_batch]
                    src_list: list[object] = []
                    aa_list: list[object] = []
                    for _frame, face_box, bounds, crop, eff_block, _coarse in chunk:
                        crop_t = (
                            torch.from_numpy(np.ascontiguousarray(crop))
                            .to(device=self.config.device, dtype=torch.float32)
                            .permute(2, 0, 1)
                            .unsqueeze(0)
                        )
                        model_crop_t = F.interpolate(crop_t, size=(512, 512), mode="bilinear", align_corners=False)
                        mosaic_rect = self._map_box_to_crop(face_box, bounds)
                        if self.config.pre_antialias_sigma is not None or eff_block is not None:
                            antialiased_t = self._antialias_mosaic_torch(
                                model_crop_t,
                                mosaic_rect,
                                eff_block,
                                self.config.pre_antialias_sigma,
                                crop_scale=512.0 / max(1, crop.shape[0]),
                            )
                        else:
                            antialiased_t = model_crop_t
                        src_list.append(model_crop_t)
                        aa_list.append(antialiased_t)

                    src_batch_t = torch.cat(src_list, dim=0)
                    aa_batch_t = torch.cat(aa_list, dim=0)
                    restored_batch_t = self._run_model_batch(aa_batch_t, use_fp16=want_fp16)
                    if self.config.color_match_border:
                        restored_batch_t = self._color_match_border_torch(restored_batch_t, src_batch_t)

                    for i, (frame, face_box, bounds, crop, _eff_block, coarse_mosaic) in enumerate(chunk):
                        prepared_index = start + i
                        current_group_id = (
                            temporal_group_ids[prepared_index]
                            if temporal_group_ids is not None
                            else 0
                        )
                        if current_group_id != previous_group_id:
                            previous_input_t = None
                            previous_restored_t = None
                        curr_in_t = src_batch_t[i : i + 1]
                        curr_rest_t = restored_batch_t[i : i + 1]
                        if (
                            self.config.temporal_blend_alpha > 0.0
                            and previous_input_t is not None
                            and previous_restored_t is not None
                        ):
                            curr_rest_t = self._temporal_blend_torch(
                                curr_rest_t,
                                previous_restored_t,
                                previous_input_t,
                                curr_in_t,
                                self.config.temporal_blend_alpha,
                            )
                        previous_input_t = curr_in_t
                        previous_restored_t = curr_rest_t
                        previous_group_id = current_group_id
                        native_t = F.interpolate(
                            curr_rest_t,
                            size=(crop.shape[0], crop.shape[1]),
                            mode="bilinear",
                            align_corners=False,
                        )
                        native_restored = (
                            native_t[0].detach().to(device="cpu", dtype=torch.float32).permute(1, 2, 0).numpy()
                        )
                        mask = self._build_composite_mask(
                            crop.shape[:2],
                            bounds,
                            face_box,
                            coarse_mosaic=coarse_mosaic,
                        )
                        restored_frames.append(self._composite_crop(frame, native_restored, mask, bounds))
            else:
                previous_input: np.ndarray | None = None
                previous_restored: np.ndarray | None = None
                previous_group_id: Any = object()
                for start in range(0, len(prepared), eff_batch):
                    chunk = prepared[start : start + eff_batch]
                    src_crops: list[np.ndarray] = []
                    aa_crops: list[np.ndarray] = []
                    for _frame, face_box, bounds, crop, eff_block, _coarse in chunk:
                        model_crop = self._resize_rgb(crop, 512, 512)
                        mosaic_rect = self._map_box_to_crop(face_box, bounds)
                        if self.config.pre_antialias_sigma is not None or eff_block is not None:
                            antialiased = self._antialias_mosaic(
                                model_crop,
                                mosaic_rect,
                                eff_block,
                                self.config.pre_antialias_sigma,
                                crop_scale=512.0 / max(1, crop.shape[0]),
                            )
                        else:
                            antialiased = model_crop
                        src_crops.append(model_crop)
                        aa_crops.append(antialiased)

                    aa_batch = np.stack([c.transpose(2, 0, 1) for c in aa_crops], axis=0)
                    restored_batch_t = self._run_model_batch(
                        torch.from_numpy(np.ascontiguousarray(aa_batch)),
                        use_fp16=want_fp16,
                    )
                    restored_batch = (
                        restored_batch_t.detach().to(device="cpu", dtype=torch.float32).permute(0, 2, 3, 1).numpy()
                    )

                    for i, (frame, face_box, bounds, crop, _eff_block, coarse_mosaic) in enumerate(chunk):
                        prepared_index = start + i
                        current_group_id = (
                            temporal_group_ids[prepared_index]
                            if temporal_group_ids is not None
                            else 0
                        )
                        if current_group_id != previous_group_id:
                            previous_input = None
                            previous_restored = None
                        model_crop = src_crops[i]
                        restored = restored_batch[i].copy()
                        if self.config.color_match_border:
                            restored = self._color_match_border(restored, model_crop)
                        if previous_input is not None and previous_restored is not None:
                            restored = self._temporal_blend(
                                restored,
                                previous_restored,
                                previous_input,
                                model_crop,
                                self.config.temporal_blend_alpha,
                            )
                        previous_input = model_crop
                        previous_restored = restored
                        previous_group_id = current_group_id
                        native_restored = self._resize_rgb(restored, crop.shape[0], crop.shape[1])
                        mask = self._build_composite_mask(
                            crop.shape[:2],
                            bounds,
                            face_box,
                            coarse_mosaic=coarse_mosaic,
                        )
                        restored_frames.append(self._composite_crop(frame, native_restored, mask, bounds))
        return restored_frames

    @staticmethod
    def _clip_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
        if len(box) != 4:
            raise ValueError("Face boxes must contain x1, y1, x2, and y2.")
        x1, y1, x2, y2 = (int(value) for value in box)
        clipped = (max(0, min(width, x1)), max(0, min(height, y1)), max(0, min(width, x2)), max(0, min(height, y2)))
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            raise ValueError("Face box must overlap the frame and have positive area.")
        return clipped

    @staticmethod
    def _composite_crop(
        frame: np.ndarray,
        restored_crop: np.ndarray,
        mask: np.ndarray,
        bounds: tuple[int, int, int, int],
    ) -> np.ndarray:
        x1, y1, x2, y2 = bounds
        if restored_crop.shape[:2] != mask.shape or restored_crop.shape[2] != 3:
            raise ValueError("The restored crop and feather mask must have matching geometry.")
        height, width = frame.shape[:2]
        dst_x1, dst_y1 = max(0, x1), max(0, y1)
        dst_x2, dst_y2 = min(width, x2), min(height, y2)
        if dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
            return frame.copy()
        src_x1, src_y1 = dst_x1 - x1, dst_y1 - y1
        src_x2, src_y2 = src_x1 + dst_x2 - dst_x1, src_y1 + dst_y2 - dst_y1
        alpha = np.clip(mask[src_y1:src_y2, src_x1:src_x2], 0.0, 1.0)
        active = alpha > 0.0
        result = frame.copy()
        if np.any(active):
            original = frame[dst_y1:dst_y2, dst_x1:dst_x2].astype(np.float32)
            restored = np.asarray(restored_crop[src_y1:src_y2, src_x1:src_x2], dtype=np.float32)
            blended = original * (1.0 - alpha[..., None]) + restored * alpha[..., None]
            region = result[dst_y1:dst_y2, dst_x1:dst_x2]
            region[active] = np.clip(np.rint(blended[active]), 0, 255).astype(np.uint8)
        return result

    @classmethod
    def _estimate_translation(
        cls,
        previous_rgb: np.ndarray,
        current_rgb: np.ndarray,
        *,
        thumbnail_size: int = 64,
        max_shift: int = 6,
    ) -> tuple[int, int, float]:
        previous = cls._resize_rgb(previous_rgb, thumbnail_size, thumbnail_size).mean(axis=2)
        current = cls._resize_rgb(current_rgb, thumbnail_size, thumbnail_size).mean(axis=2)
        height, width = previous.shape
        best = (-1.0, 0, 0)
        for dy in range(-max_shift, max_shift + 1):
            prev_y1, prev_y2 = max(0, -dy), min(height, height - dy)
            curr_y1, curr_y2 = prev_y1 + dy, prev_y2 + dy
            for dx in range(-max_shift, max_shift + 1):
                prev_x1, prev_x2 = max(0, -dx), min(width, width - dx)
                curr_x1, curr_x2 = prev_x1 + dx, prev_x2 + dx
                a = previous[prev_y1:prev_y2, prev_x1:prev_x2]
                b = current[curr_y1:curr_y2, curr_x1:curr_x2]
                if a.size < (thumbnail_size * thumbnail_size) // 3:
                    continue
                a_centered, b_centered = a - a.mean(), b - b.mean()
                norm = float(np.sqrt(np.sum(a_centered * a_centered) * np.sum(b_centered * b_centered)))
                if norm <= 1e-6:
                    mse = float(np.mean((a - b) ** 2))
                    similarity = math.exp(-mse / (35.0 * 35.0))
                else:
                    similarity = float(np.sum(a_centered * b_centered) / norm)
                    similarity = max(0.0, min(1.0, similarity))
                candidate_motion = math.hypot(dx, dy)
                best_motion = math.hypot(best[1], best[2])
                if similarity > best[0] + 1e-6 or (
                    abs(similarity - best[0]) <= 1e-6 and candidate_motion < best_motion
                ):
                    best = (similarity, dx, dy)
        if best[0] < 0.0:
            return 0, 0, 0.0
        return best[1], best[2], best[0]

    @staticmethod
    def _translate_rgb(image: np.ndarray, dx: float, dy: float, fill: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        out_y, out_x = np.mgrid[0:height, 0:width].astype(np.float32)
        src_x, src_y = out_x - dx, out_y - dy
        valid = (src_x >= 0) & (src_x <= width - 1) & (src_y >= 0) & (src_y <= height - 1)
        x0 = np.floor(np.clip(src_x, 0, width - 1)).astype(np.intp)
        y0 = np.floor(np.clip(src_y, 0, height - 1)).astype(np.intp)
        x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
        wx, wy = (src_x - x0)[..., None], (src_y - y0)[..., None]
        top = image[y0, x0] * (1.0 - wx) + image[y0, x1] * wx
        bottom = image[y1, x0] * (1.0 - wx) + image[y1, x1] * wx
        translated = top * (1.0 - wy) + bottom * wy
        return np.where(valid[..., None], translated, fill)

    @classmethod
    def _temporal_blend(
        cls,
        current_restored: np.ndarray,
        previous_restored: np.ndarray,
        previous_input: np.ndarray,
        current_input: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        if alpha <= 0.0:
            return current_restored
        dx, dy, similarity = cls._estimate_translation(previous_input, current_input)
        motion = math.hypot(dx, dy)
        blend_weight = alpha * similarity * math.exp(-motion / 8.0)
        if blend_weight <= 1e-4:
            return current_restored
        scale_x = current_restored.shape[1] / 64.0
        scale_y = current_restored.shape[0] / 64.0
        aligned_previous = cls._translate_rgb(
            previous_restored,
            dx * scale_x,
            dy * scale_y,
            current_restored,
        )
        return current_restored * (1.0 - blend_weight) + aligned_previous * blend_weight

    @classmethod
    def _estimate_translation_torch(
        cls,
        previous_t: object,
        current_t: object,
        *,
        thumbnail_size: int = 64,
        max_shift: int = 6,
    ) -> tuple[int, int, float]:
        import torch
        import torch.nn.functional as F

        prev_gray = F.interpolate(
            previous_t,
            size=(thumbnail_size, thumbnail_size),
            mode="bilinear",
            align_corners=False,
        ).mean(dim=1, keepdim=True)
        curr_gray = F.interpolate(
            current_t,
            size=(thumbnail_size, thumbnail_size),
            mode="bilinear",
            align_corners=False,
        ).mean(dim=1, keepdim=True)
        height, width = int(prev_gray.shape[2]), int(prev_gray.shape[3])
        pad = int(max_shift)
        # Single vectorized unfold evaluates every (dx, dy) in [-pad, pad]^2 in one GPU pass.
        curr_pad = F.pad(curr_gray, (pad, pad, pad, pad), mode="constant", value=0.0)
        mask_pad = F.pad(
            torch.ones_like(curr_gray),
            (pad, pad, pad, pad),
            mode="constant",
            value=0.0,
        )
        b_win = F.unfold(curr_pad, kernel_size=(height, width))[0]  # (H*W, K)
        m_win = F.unfold(mask_pad, kernel_size=(height, width))[0]  # (H*W, K)
        a_flat = prev_gray.reshape(height * width, 1)               # (H*W, 1)
        cnt = m_win.sum(dim=0, keepdim=True).clamp_min(1.0)         # (1, K)
        min_area = (thumbnail_size * thumbnail_size) // 3
        valid_shift = (m_win.sum(dim=0) >= min_area)

        a_masked = a_flat * m_win
        b_masked = b_win * m_win
        a_mean = a_masked.sum(dim=0, keepdim=True) / cnt
        b_mean = b_masked.sum(dim=0, keepdim=True) / cnt
        ac = (a_flat - a_mean) * m_win
        bc = (b_win - b_mean) * m_win
        aa = (ac * ac).sum(dim=0)
        bb = (bc * bc).sum(dim=0)
        ab = (ac * bc).sum(dim=0)
        norm = torch.sqrt(aa * bb)
        ncc = (ab / norm.clamp_min(1e-6)).clamp(0.0, 1.0)
        diff = (a_flat - b_win) * m_win
        mse = (diff * diff).sum(dim=0) / cnt.squeeze(0)
        fallback = torch.exp(-mse / (35.0 * 35.0))
        sims = torch.where(norm <= 1e-6, fallback, ncc)
        sims = torch.where(valid_shift, sims, torch.full_like(sims, -1.0))

        sim_vals = sims.detach().to(device="cpu", dtype=torch.float32).tolist()
        side = 2 * pad + 1
        best = (-1.0, 0, 0, float("inf"))
        for idx, sim_v in enumerate(sim_vals):
            if sim_v < 0.0:
                continue
            dy = (idx // side) - pad
            dx = (idx % side) - pad
            motion = math.hypot(dx, dy)
            if sim_v > best[0] + 1e-6 or (abs(sim_v - best[0]) <= 1e-6 and motion < best[3]):
                best = (sim_v, dx, dy, motion)
        if best[0] < 0.0:
            return 0, 0, 0.0
        return best[1], best[2], best[0]

    @staticmethod
    def _translate_rgb_torch(image_t: object, dx: float, dy: float, fill_t: object) -> object:
        import torch
        import torch.nn.functional as F

        _, _, height, width = (int(dim) for dim in image_t.shape)
        yy = torch.arange(height, device=image_t.device, dtype=torch.float32) - float(dy)
        xx = torch.arange(width, device=image_t.device, dtype=torch.float32) - float(dx)
        valid_y = (yy >= 0.0) & (yy <= float(height - 1))
        valid_x = (xx >= 0.0) & (xx <= float(width - 1))
        valid = (valid_y[:, None] & valid_x[None, :]).view(1, 1, height, width)
        norm_x = (xx / max(1.0, float(width - 1))) * 2.0 - 1.0 if width > 1 else torch.zeros_like(xx)
        norm_y = (yy / max(1.0, float(height - 1))) * 2.0 - 1.0 if height > 1 else torch.zeros_like(yy)
        grid_y, grid_x = torch.meshgrid(norm_y, norm_x, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
        translated = F.grid_sample(
            image_t.to(dtype=torch.float32),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return torch.where(valid, translated, fill_t)

    @classmethod
    def _temporal_blend_torch(
        cls,
        current_restored_t: object,
        previous_restored_t: object,
        previous_input_t: object,
        current_input_t: object,
        alpha: float,
    ) -> object:
        if alpha <= 0.0:
            return current_restored_t
        dx, dy, similarity = cls._estimate_translation_torch(previous_input_t, current_input_t)
        motion = math.hypot(dx, dy)
        blend_weight = alpha * similarity * math.exp(-motion / 8.0)
        if blend_weight <= 1e-4:
            return current_restored_t
        scale_x = float(current_restored_t.shape[3]) / 64.0
        scale_y = float(current_restored_t.shape[2]) / 64.0
        aligned_prev = cls._translate_rgb_torch(
            previous_restored_t,
            dx * scale_x,
            dy * scale_y,
            current_restored_t,
        )
        return current_restored_t * (1.0 - blend_weight) + aligned_prev * blend_weight

    def close(self) -> None:
        """Release model references and reclaim CUDA allocations, when present."""
        with self._lock:
            if self._closed:
                return
            torch = self._torch
            self._model = None
            self._descriptor = None
            self._model_kwargs.clear()
            self._backend = None
            self._checkpoint = None
            self._onnx_session = None
            self._onnx_input_name = None
            self._onnx_output_name = None
            self._onnx_path = None
            self._torch = None
            self._closed = True
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
