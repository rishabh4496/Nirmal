"""Concrete frame adapter for verified Spandrel image-model descriptors."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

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

        parameter = next(descriptor.model.parameters())
        self._torch = torch
        self._spec = spec
        self._descriptor = descriptor
        self._input_geometry = input_geometry
        self._device = descriptor.device
        self._dtype = parameter.dtype
        self._scale = int(descriptor.scale)

    def capabilities(self) -> AdapterCapabilities:
        """Return runtime facts from the loaded descriptor and registry record."""
        return AdapterCapabilities(
            adapter_version="1",
            scale_factors=(float(self._scale),),
            temporal_context=self._spec.temporal_context,
            tile_support=self._spec.tile_support,
            precision=str(self._dtype).removeprefix("torch."),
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
            color_range="jpeg",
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

            image = self._torch.from_numpy(np.array(array, copy=True, order="C"))
            image = image.permute(2, 0, 1).unsqueeze(0).to(
                device=self._device,
                dtype=self._dtype,
            )
            image = image.div(255.0)
            with self._torch.inference_mode():
                result = self._descriptor(image)
            if not bool(self._torch.isfinite(result).all()):
                raise ValueError("Spandrel descriptor returned non-finite output (NaN or Inf).")
            result_array = (
                result[0]
                .detach()
                .to(device="cpu", dtype=self._torch.float32)
                .clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .to(self._torch.uint8)
                .permute(1, 2, 0)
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


def create_spandrel_adapter(
    model_id: str,
    weights_root: str | Path | None,
    input_geometry: StreamGeometry,
) -> EngineAdapter:
    """Create an inference adapter only from a fully verified registry load."""
    loaded = load_verified_model(model_id, Path(weights_root) if weights_root is not None else None)
    if not loaded.status.available or loaded.spec is None or loaded.descriptor is None:
        raise ModelLoadError(loaded.status.reason_code, loaded.status.reason)
    return _SpandrelFrameAdapter(loaded.spec, loaded.descriptor, input_geometry)
