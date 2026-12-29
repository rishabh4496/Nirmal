"""Safe, lazy Spandrel loading for reviewed image-model artifacts."""

from __future__ import annotations

from pathlib import Path

from nirmal.upscale.registry import FAST, ModelSpec


class ModelLoadError(ValueError):
    """Raised when a model artifact is unsafe or incompatible with its spec."""

    def __init__(self, reason_code: str, detail: str) -> None:
        super().__init__(detail)
        self.reason_code = reason_code


def load_model(spec: ModelSpec, artifact_path: Path) -> object:
    """Load a fast single-frame RGB safetensors model on CUDA when available.

    PyTorch and Spandrel imports stay inside this function so importing
    ``nirmal.upscale`` does not initialize either dependency.
    """
    if artifact_path.suffix.lower() != ".safetensors":
        raise ModelLoadError(
            "unsafe_format",
            "Only .safetensors artifacts are accepted by this loader.",
        )
    if spec.family != FAST or spec.temporal_context != 0:
        raise ModelLoadError(
            "unsupported_adapter",
            "The Spandrel image loader supports fast-family single-frame models only.",
        )

    import torch
    from spandrel import ImageModelDescriptor, ModelLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    descriptor = ModelLoader(device=device).load_from_file(artifact_path)
    if not isinstance(descriptor, ImageModelDescriptor):
        raise ModelLoadError(
            "unsupported_descriptor",
            "Spandrel returned a non-image model descriptor.",
        )
    if descriptor.input_channels != 3 or descriptor.output_channels != 3:
        raise ModelLoadError(
            "unsupported_channels",
            "The Spandrel video adapter requires three-channel RGB input and output.",
        )
    if not spec.scale_factors or float(descriptor.scale) not in spec.scale_factors:
        raise ModelLoadError(
            "unsupported_scale",
            f"Descriptor scale {descriptor.scale} is not present in the registry scale_factors.",
        )
    return descriptor
