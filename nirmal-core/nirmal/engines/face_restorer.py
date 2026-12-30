"""Single-face restoration with crop context, temporal blending, and soft compositing.

The model dependencies are imported only when a client is constructed. Frames
cross this interface as ordinary RGB NumPy arrays; tensors stay inside the
client and are never intended to cross a worker or process boundary.
"""

from __future__ import annotations

import gc
import inspect
import math
import os
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Literal, Sequence

import numpy as np


BackendName = Literal["auto", "codeformer", "gfpgan"]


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
    def _candidate_checkpoint_dirs(cls) -> list[Path]:
        candidates: list[Path] = []
        configured = os.environ.get("NIRMAL_RESTORATION_MODEL_DIR")
        if configured:
            candidates.append(Path(configured).expanduser())

        models_root = os.environ.get("NIRMAL_MODELS_ROOT")
        if models_root:
            candidates.append(Path(models_root).expanduser() / "restoration" / "specialists")

        checkout_root = Path(__file__).resolve().parents[3]
        candidates.extend(
            (
                checkout_root / "nirmal-core" / "models" / "restoration" / "specialists",
                checkout_root / "models" / "restoration" / "specialists",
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
            return self._candidate_checkpoint_dirs()
        if self._checkpoint_dir.suffix.lower() == ".pth":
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
                return
            except Exception as exc:
                failures.append(f"{backend}: {type(exc).__name__}: {exc}")
                self._descriptor = None
                self._model = None
                gc.collect()
                if selected_device.type == "cuda":
                    torch.cuda.empty_cache()

        directories = ", ".join(str(path) for path in self._checkpoint_dirs()) or "no model directory"
        raise FaceRestorerUnavailableError(
            "Could not load a face-restoration backend. "
            f"Checked {directories}. Details: {'; '.join(failures)}"
        )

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
        if self._closed or self._model is None or self._torch is None:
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
        if configured_sigma is not None:
            sigma: float | tuple[float, float] = configured_sigma
        elif block_size is None:
            sigma = 2.0
        else:
            block_width, block_height = (max(1, int(value)) for value in block_size)
            scale = max(0.25, float(crop_scale))
            sigma_x = float(np.clip(0.32 * block_width * scale, 1.5, 9.0))
            sigma_y = float(np.clip(0.32 * block_height * scale, 1.5, 9.0))
            sigma = (sigma_x, sigma_y)
        result[y1:y2, x1:x2] = cls._gaussian_blur_region(result[y1:y2, x1:x2], sigma)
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
        assert torch is not None and self._model is not None
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)[None])).to(
            device=self.config.device,
            dtype=torch.float32,
        )
        # Official CodeFormer and GFPGAN checkpoints are trained on [-1, 1] RGB inputs
        # and produce [-1, 1] outputs. Only normalize real Spandrel models (fake test
        # stubs operating in [0, 1] remain compatible when _descriptor is None).
        uses_signed_range = self._descriptor is not None and self._backend in {"codeformer", "gfpgan"}
        tensor = tensor / 255.0
        if uses_signed_range:
            tensor = tensor * 2.0 - 1.0
        model_kwargs = self._model_kwargs
        if fidelity_weight is not None:
            if not math.isfinite(fidelity_weight) or not 0.0 <= fidelity_weight <= 1.0:
                raise ValueError("fidelity_weight must be finite and in [0, 1].")
            if self._backend is not None:
                model_kwargs = self._fidelity_kwargs(self._model, self._backend, fidelity_weight)
        use_fp16 = use_fp16 and str(tensor.device).startswith("cuda") and torch.cuda.is_available()
        with torch.inference_mode():
            if use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    output = self._model(tensor, **model_kwargs)
            else:
                output = self._model(tensor, **model_kwargs)
        if isinstance(output, (tuple, list)):
            if not output:
                raise ValueError("The face model returned an empty output sequence.")
            output = output[0]
        if not isinstance(output, torch.Tensor) or output.ndim != 4 or tuple(output.shape) != (1, 3, 512, 512):
            shape = getattr(output, "shape", None)
            raise ValueError(f"The face model returned shape {shape}; expected (1, 3, 512, 512).")
        if use_fp16 and not bool(torch.isfinite(output).all()):
            with torch.inference_mode():
                output = self._model(tensor, **model_kwargs)
            if isinstance(output, (tuple, list)):
                if not output:
                    raise ValueError("The face model returned an empty output sequence.")
                output = output[0]
            if not isinstance(output, torch.Tensor) or output.ndim != 4 or tuple(output.shape) != (1, 3, 512, 512):
                shape = getattr(output, "shape", None)
                raise ValueError(f"The face model returned shape {shape}; expected (1, 3, 512, 512).")
        if not bool(torch.isfinite(output).all()):
            raise ValueError("The face model returned NaN or Inf values.")
        out_cpu = output[0].detach().to(device="cpu", dtype=torch.float32)
        if uses_signed_range:
            out_cpu = (out_cpu.clamp(-1.0, 1.0) + 1.0) * 0.5
        else:
            out_cpu = out_cpu.clamp(0.0, 1.0)
        return (
            out_cpu
            .mul(255.0)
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
            model_face = self._resize_rgb(face, 512, 512)
            restored = self._run_model(model_face, fidelity_weight=fidelity_weight, use_fp16=use_fp16)
            native = self._resize_rgb(restored, face.shape[0], face.shape[1])
            if blend_opacity < 1.0:
                native = (
                    face.astype(np.float32) * (1.0 - blend_opacity)
                    + native * blend_opacity
                )
            return np.clip(np.rint(native), 0, 255).astype(np.uint8)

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

    def restore_face_sequence(
        self,
        frames_rgb: Sequence[np.ndarray],
        boxes: Sequence[tuple[int, int, int, int]],
        *,
        block_size: tuple[int, int] | None = None,
    ) -> list[np.ndarray]:
        """Restore one detected face in each frame and composite it with a soft ellipse."""
        if len(frames_rgb) != len(boxes):
            raise ValueError("frames_rgb and boxes must have the same length.")
        frames = [self._validate_rgb(frame, name=f"frames_rgb[{index}]") for index, frame in enumerate(frames_rgb)]
        if not frames:
            return []

        restored_frames: list[np.ndarray] = []
        previous_input: np.ndarray | None = None
        previous_restored: np.ndarray | None = None
        with self._lock:
            self._ensure_open()
            for frame, raw_box in zip(frames, boxes):
                height, width = frame.shape[:2]
                face_box = self._clip_box(raw_box, width, height)
                bounds = self._expand_box_to_square(face_box, frame.shape, self.config.context_expand)
                crop = self._extract_square_crop(frame, bounds)
                model_crop = self._resize_rgb(crop, 512, 512)
                mosaic_rect = self._map_box_to_crop(face_box, bounds)
                antialiased = self._antialias_mosaic(
                    model_crop,
                    mosaic_rect,
                    block_size,
                    self.config.pre_antialias_sigma,
                    crop_scale=512.0 / max(1, crop.shape[0]),
                )
                restored = self._run_model(antialiased)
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
                native_restored = self._resize_rgb(restored, crop.shape[0], crop.shape[1])
                # Composite tightly inside the detected mosaic box (plus a soft feather
                # margin) so surrounding hair, shoulders, and background stay 100% untouched.
                bx1, by1, bx2, by2 = bounds
                fx1, fy1, fx2, fy2 = face_box
                pad_x = max(6, int(round((fx2 - fx1) * 0.12)))
                pad_y = max(6, int(round((fy2 - fy1) * 0.12)))
                local_x1 = max(0, (fx1 - bx1) - pad_x)
                local_y1 = max(0, (fy1 - by1) - pad_y)
                local_x2 = min(crop.shape[1], (fx2 - bx1) + pad_x)
                local_y2 = min(crop.shape[0], (fy2 - by1) + pad_y)
                mask = np.zeros(crop.shape[:2], dtype=np.float32)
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
            self._torch = None
            self._closed = True
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
