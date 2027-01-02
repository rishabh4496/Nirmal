"""Concrete frame adapter for verified Spandrel image-model descriptors."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from nirmal.upscale.contract import (
    AdapterCapabilities,
    EngineAdapter,
    FrameIdentity,
    FrameOutput,
    StreamGeometry,
    WindowSpec,
)
from nirmal.upscale.loader import ModelLoadError
from nirmal.upscale.registry import FAST, ModelSpec, load_verified_model


class _SpandrelFrameAdapter:
    """Run a loaded single-image Spandrel descriptor on core RGB frames.

    The adapter never invents timestamps: it returns the coordinator's exact
    ``FrameIdentity`` for each core frame. It leaves window context frames out
    of output because Spandrel image descriptors have no temporal input.
    """

    def __init__(
        self,
        spec: ModelSpec,
        descriptor: object,
        input_geometry: StreamGeometry,
        device: str | None = None,
        precision: Literal["auto", "fp16", "fp32"] = "auto",
    ) -> None:
        import torch
        from spandrel import ImageModelDescriptor

        if not isinstance(descriptor, ImageModelDescriptor):
            raise ModelLoadError("unsupported_descriptor", "Spandrel adapter requires an image descriptor.")
        if spec.family != FAST or spec.temporal_context != 0:
            raise ModelLoadError(
                "unsupported_adapter",
                "SpandrelFrameAdapter supports single-frame fast-family image models only.",
            )
        if float(descriptor.scale) not in spec.scale_factors:
            raise ModelLoadError(
                "unsupported_scale",
                f"Descriptor scale {descriptor.scale} is not present in the registry scale_factors.",
            )
        if descriptor.input_channels != 3 or descriptor.output_channels != 3:
            raise ModelLoadError(
                "unsupported_channels",
                "SpandrelFrameAdapter requires three-channel RGB input and output.",
            )
        if precision not in ("auto", "fp16", "fp32"):
            raise ModelLoadError("unsupported_precision", f"Unsupported Spandrel precision {precision!r}.")

        parameter = next(descriptor.model.parameters())
        selected_device = torch.device(device) if device is not None else descriptor.device
        descriptor_device = torch.device(descriptor.device)
        if (
            selected_device.type != descriptor_device.type
            or (
                selected_device.index is not None
                and selected_device.index != descriptor_device.index
            )
        ):
            raise ModelLoadError(
                "device_mismatch",
                f"Spandrel descriptor was loaded on {descriptor_device}, not requested device {selected_device}.",
            )
        normalized_device = descriptor_device if selected_device.index is None else selected_device
        model_dtype = parameter.dtype
        if precision == "fp32" or (normalized_device.type == "cpu" and precision in ("auto", "fp16")):
            descriptor.model.to(dtype=torch.float32)
            model_dtype = torch.float32

        self._torch = torch
        self._spec = spec
        self._descriptor = descriptor
        self._input_geometry = input_geometry
        self._device = normalized_device
        self._model_dtype = model_dtype
        self._autocast_fp16 = self._should_use_fp16(precision, normalized_device, torch)
        self._precision = "fp16" if self._autocast_fp16 else str(model_dtype).removeprefix("torch.")
        self._scale = int(descriptor.scale)

    def set_input_geometry(self, input_geometry: StreamGeometry) -> None:
        """Update per-stream metadata when a resident model serves another clip."""
        self._input_geometry = input_geometry

    @staticmethod
    def _should_use_fp16(precision: str, device: object, torch: object) -> bool:
        if getattr(device, "type", None) != "cuda" or precision == "fp32":
            return False
        if not callable(getattr(torch, "autocast", None)):
            return False
        if precision == "fp16":
            return True
        try:
            major, minor = torch.cuda.get_device_capability(device)
            return (major, minor) >= (5, 3)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return False

    def _run_descriptor(self, image: object) -> object:
        torch = self._torch
        autocast_fp16 = bool(getattr(self, "_autocast_fp16", False))
        with torch.inference_mode():
            if autocast_fp16:
                try:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        result = self._descriptor(image)
                    if not bool(torch.isfinite(result).all()):
                        self._autocast_fp16 = False
                        self._descriptor.model.to(dtype=torch.float32)
                        self._model_dtype = torch.float32
                        self._precision = "fp32"
                        result = self._descriptor(image.to(dtype=torch.float32))
                except (NotImplementedError, RuntimeError, TypeError) as exc:
                    if not self._is_dtype_error(exc):
                        raise
                    self._autocast_fp16 = False
                    self._descriptor.model.to(dtype=torch.float32)
                    self._model_dtype = torch.float32
                    self._precision = "fp32"
                    result = self._descriptor(image.to(dtype=torch.float32))
            else:
                result = self._descriptor(image)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("Spandrel descriptor returned non-finite output (NaN or Inf).")
        return result

    def _run_tiled(self, image: object, tile_size: int) -> object:
        torch = self._torch
        height, width = int(image.shape[-2]), int(image.shape[-1])
        scale = self._scale
        overlap = min(32, max(8, tile_size // 16))
        output = torch.empty(
            (int(image.shape[0]), 3, height * scale, width * scale),
            device=image.device,
            dtype=torch.float32,
        )
        for top in range(0, height, tile_size):
            core_bottom = min(height, top + tile_size)
            crop_top = max(0, top - overlap)
            crop_bottom = min(height, core_bottom + overlap)
            for left in range(0, width, tile_size):
                core_right = min(width, left + tile_size)
                crop_left = max(0, left - overlap)
                crop_right = min(width, core_right + overlap)
                predicted = self._run_descriptor(image[..., crop_top:crop_bottom, crop_left:crop_right])
                y0 = (top - crop_top) * scale
                y1 = y0 + (core_bottom - top) * scale
                x0 = (left - crop_left) * scale
                x1 = x0 + (core_right - left) * scale
                output[..., top * scale:core_bottom * scale, left * scale:core_right * scale] = predicted[..., y0:y1, x0:x1].to(dtype=torch.float32)
                del predicted
        return output

    def _run_with_oom_tiles(self, image: object) -> object:
        torch = self._torch
        try:
            return self._run_descriptor(image)
        except torch.cuda.OutOfMemoryError:
            if self._device.type != "cuda" or not torch.cuda.is_available():
                raise
            torch.cuda.empty_cache()
        last_error: BaseException | None = None
        for tile_size in (1024, 768, 512, 256):
            try:
                return self._run_tiled(image, tile_size)
            except torch.cuda.OutOfMemoryError as exc:
                last_error = exc
                torch.cuda.empty_cache()
        if last_error is not None:
            raise last_error
        raise RuntimeError("Spandrel OOM tile step-down did not run.")

    @staticmethod
    def _same_device(left: object, right: object) -> bool:
        left_type = getattr(left, "type", None)
        right_type = getattr(right, "type", None)
        if left_type != right_type:
            return False
        left_index = getattr(left, "index", None)
        right_index = getattr(right, "index", None)
        if left_type == "cuda":
            return (0 if left_index is None else left_index) == (0 if right_index is None else right_index)
        return left_index == right_index

    def restore_tensor_batch(self, images: object) -> object:
        """Restore a CUDA float RGB batch in [0, 1] without a host round-trip.

        This internal path lets GPU-aware orchestrators chain image specialists
        while the public FrameOutput API remains HWC uint8.
        """
        torch = self._torch
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must be a BCHW RGB tensor")
        if not images.is_floating_point() or not bool(torch.isfinite(images).all()):
            raise ValueError("images must contain finite floating-point RGB values")
        if not self._same_device(images.device, self._device):
            raise ValueError(f"images must already be on the adapter device {self._device}")
        if bool((images < 0.0).any()) or bool((images > 1.0).any()):
            raise ValueError("images must be normalized to [0, 1]")
        autocast_fp16 = bool(getattr(self, "_autocast_fp16", False))
        model_dtype = self._torch.float32 if autocast_fp16 else getattr(
            self, "_model_dtype", getattr(self, "_dtype", self._torch.float32)
        )
        # ``process_window`` already hands CUDA tensors to this method in
        # channels-last form. Preserve that layout instead of materializing a
        # contiguous NCHW copy and converting it back on every frame.
        value = images.to(dtype=model_dtype)
        if self._device.type == "cuda":
            value = value.contiguous(memory_format=self._torch.channels_last)
        else:
            value = value.contiguous()
        result = self._run_with_oom_tiles(value)
        return result.clamp(0.0, 1.0)

    def capabilities(self) -> AdapterCapabilities:
        """Return runtime facts from the loaded descriptor and registry record."""
        return AdapterCapabilities(
            adapter_version="1",
            scale_factors=(float(self._scale),),
            temporal_context=self._spec.temporal_context,
            tile_support=self._spec.tile_support,
            precision=self._precision,
            device=str(self._device),
            generative=self._spec.generative,
            peak_memory_bytes_measured=None,
        )

    def process_window(
        self,
        frames: Sequence[np.ndarray],
        window: WindowSpec,
        identities: Sequence[FrameIdentity],
    ) -> list[FrameOutput]:
        """Infer only the owned core frames and preserve their identities."""
        if len(frames) != len(identities):
            raise ValueError("frames and identities must have the same length.")

        core = [
            (identity, frame)
            for identity, frame in zip(identities, frames)
            if window.start <= identity.index < window.end
        ]
        expected_indices = list(range(window.start, window.end))
        if [identity.index for identity, _ in core] != expected_indices:
            raise ValueError("Window input identities must contain every core frame in order.")

        output_geometry = StreamGeometry(
            width=self._input_geometry.width * self._scale,
            height=self._input_geometry.height * self._scale,
            pix_fmt="rgb24",
            color_primaries=self._input_geometry.color_primaries,
            color_transfer=self._input_geometry.color_transfer,
            color_space=self._input_geometry.color_space,
            color_range=self._input_geometry.color_range,
            fps_num=self._input_geometry.fps_num,
            fps_den=self._input_geometry.fps_den,
            frame_count=self._input_geometry.frame_count,
            time_base_num=self._input_geometry.time_base_num,
            time_base_den=self._input_geometry.time_base_den,
        )
        outputs: list[FrameOutput] = []
        for identity, pixels in core:
            array = np.asarray(pixels)
            if array.dtype != np.uint8 or array.shape != (
                self._input_geometry.height,
                self._input_geometry.width,
                3,
            ):
                raise ValueError("SpandrelFrameAdapter expects uint8 HWC RGB frames matching input geometry.")

            autocast_fp16 = bool(getattr(self, "_autocast_fp16", False))
            model_dtype = getattr(self, "_model_dtype", getattr(self, "_dtype", self._torch.float32))
            image = self._torch.from_numpy(np.array(array, copy=True, order="C"))
            image = image.permute(2, 0, 1).unsqueeze(0).to(
                device=self._device,
                dtype=self._torch.float32 if autocast_fp16 else model_dtype,
            )
            image = image.div(255.0)
            if self._device.type == "cuda":
                image = image.contiguous(memory_format=self._torch.channels_last)
            result = self.restore_tensor_batch(image)
            result_array = (
                result[0]
                .detach()
                .clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .to(self._torch.uint8)
                .permute(1, 2, 0)
                .contiguous()
                .to(device="cpu")
                .numpy()
            )
            expected_shape = (
                output_geometry.height,
                output_geometry.width,
                3,
            )
            if result_array.shape != expected_shape:
                raise ValueError(
                    f"Spandrel descriptor returned frame shape {result_array.shape}; "
                    f"expected {expected_shape}."
                )
            outputs.append(FrameOutput(identity, result_array, output_geometry))
        return outputs

    @staticmethod
    def _is_dtype_error(error: BaseException) -> bool:
        message = str(error).casefold()
        return any(
            marker in message
            for marker in (
                "dtype",
                "half",
                "float16",
                "autocast",
                "expected scalar type",
                "not implemented for",
            )
        )


def _device_index(value: object) -> int:
    """Parse ``3`` or ``"3"`` or ``"cuda:3"`` into a non-negative CUDA ordinal."""
    text = str(value).strip().casefold()
    if text.startswith("cuda:"):
        text = text[len("cuda:"):]
    if not text.isdigit():
        raise ModelLoadError("unsupported_device", f"Unsupported CUDA device id {value!r}.")
    return int(text)


def _resolve_device(
    device: str | None,
    device_policy: object | None,
    device_ids: Sequence[object] | None,
) -> str | None:
    """Map UpscaleSettings device fields onto a torch device string.

    * ``device_policy == "cpu"`` always resolves to ``"cpu"``.
    * Otherwise a non-empty ``device_ids`` selects ``cuda:<first id>``, unless an
      explicit non-CUDA ``device`` was requested (that explicit choice wins).
    * With neither set, the caller's ``device`` is returned unchanged.

    Nothing here probes or falls back: a CUDA ordinal that is absent fails later
    in ``load_verified_model`` / the adapter, closed.
    """
    policy = str(getattr(device_policy, "value", device_policy) or "auto").strip().casefold()
    if policy == "cpu":
        return "cpu"
    ids = list(device_ids or [])
    if not ids:
        return device
    if device is not None and device.strip().casefold() != "cuda":
        return device
    return f"cuda:{_device_index(ids[0])}"


def create_spandrel_adapter(
    model_id: str,
    weights_root: str | Path | None,
    input_geometry: StreamGeometry,
    device: str | None = None,
    precision: Literal["auto", "fp16", "fp32"] = "auto",
    device_policy: str | None = None,
    device_ids: Sequence[int] | None = None,
) -> EngineAdapter:
    """Create an inference adapter only from a fully verified registry load."""
    if precision not in ("auto", "fp16", "fp32"):
        raise ModelLoadError("unsupported_precision", f"Unsupported Spandrel precision {precision!r}.")
    resolved_device = _resolve_device(device, device_policy, device_ids)
    loaded = load_verified_model(
        model_id,
        Path(weights_root) if weights_root is not None else None,
        device=resolved_device,
    )
    if not loaded.status.available or loaded.spec is None or loaded.descriptor is None:
        raise ModelLoadError(loaded.status.reason_code, loaded.status.reason)
    return _SpandrelFrameAdapter(loaded.spec, loaded.descriptor, input_geometry, resolved_device, precision)
