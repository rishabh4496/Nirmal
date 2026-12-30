"""Safe, lazy Spandrel loading for reviewed image-model artifacts."""

from __future__ import annotations

from pathlib import Path

from nirmal.upscale.registry import FAST, ModelSpec, _VerifiedArtifact, _is_verified_artifact


class ModelLoadError(ValueError):
    """Raised when a model artifact is unsafe or incompatible with its spec."""

    def __init__(self, reason_code: str, detail: str) -> None:
        super().__init__(detail)
        self.reason_code = reason_code


def load_model(
    artifact: object,
    artifact_path: Path | None = None,
    device: str | None = None,
) -> object:
    """Load a fast single-frame RGB safetensors model on CUDA when available.

    PyTorch and Spandrel imports stay inside this function so importing
    ``nirmal.upscale`` does not initialize either dependency. The only accepted
    input is the short-lived capability for a registry-verified private snapshot.
    """
    if artifact_path is not None or not _is_verified_artifact(artifact):
        raise ModelLoadError(
            "unverified_artifact",
            "Spandrel loading requires an artifact snapshot verified by the model registry.",
        )

    verified_artifact: _VerifiedArtifact = artifact
    spec = verified_artifact.spec
    artifact_path = verified_artifact.path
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

    requested_device = device.strip() if isinstance(device, str) else None
    if device is not None and not requested_device:
        raise ModelLoadError("unsupported_device", "The requested Spandrel device cannot be empty.")
    try:
        selected_device = torch.device(
            requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ModelLoadError("unsupported_device", f"The requested Spandrel device is invalid: {exc}") from exc
    if selected_device.type == "cuda":
        if not torch.cuda.is_available():
            raise ModelLoadError(
                "device_unavailable",
                f"The requested Spandrel device {selected_device} is unavailable because CUDA is not available.",
            )
        device_index = selected_device.index
        if device_index is not None and device_index >= torch.cuda.device_count():
            raise ModelLoadError(
                "device_unavailable",
                f"The requested Spandrel device {selected_device} is not present.",
            )

    descriptor = ModelLoader(device=selected_device).load_from_file(artifact_path)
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
