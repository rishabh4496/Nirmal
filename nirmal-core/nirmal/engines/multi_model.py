"""Unified multi-model restoration engine adapters and Windows VRAM tier profiles.

Provides a consistent adapter contract across all registered restoration models:

* ``kiyo-ltx-v1.2`` (96-frame / 12-overlap + optional custom ``.safetensors`` LoRA)
* ``kiyo-v4`` (BasicVSR++ fast restoration)
* ``open-jasna-ltx`` (121-frame / 17-overlap LTX pipeline)
* ``seedvr2-3b`` (pure-PyTorch Windows-safe diffusion, zero Linux ``apex``)
* ``flashvsr-plus`` (PyTorch SDPA ``--hardware-profile generic``, mod-128 guard, ``--decode-every 8``)
* ``ltx-2.5-ic-loras`` (quantized LTX-2.5 IC-LoRA with optional ``HF_TOKEN``)

Hardware profiles implement Nirmal's canonical VRAM tiers:

* ``TIER_12GB_RTX4070``: FP8 quantization + TeaCache acceleration
* ``TIER_6GB_RTX3060``: INT8/NF4 quantization + block offload + tiled VAE + 512x512 max crop + ``low_memory=True``

Import-time behavior: pure standard library + Nirmal contracts. Never imports
``torch``, ``kukkiri``, or ``ltx_core`` into the host process at import time.
"""

from __future__ import annotations

import gc
import hashlib
import os
import sys
import threading
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from nirmal.api.registry import BY_ID, ModelSpec
from nirmal.core.errors import NirmalError, PrerequisiteUnavailableError
from nirmal.engines.ltx_worker import LtxWorkerClient

__all__ = [
    "EngineAvailability",
    "EngineExecutionRequest",
    "EngineExecutionResult",
    "FlashVSRPlusAdapter",
    "HardwareExecutionProfile",
    "KiyoLtxAdapter",
    "KiyoV4Adapter",
    "Ltx25IcLoraAdapter",
    "MultiModelEngineAdapter",
    "MultiModelEngineError",
    "MultiModelEngineUnavailableError",
    "OpenJasnaLtxAdapter",
    "SUPPORTED_MULTI_MODEL_IDS",
    "SeedVR2Adapter",
    "VramTier",
    "create_engine_adapter",
    "crop_from_mod128",
    "hardware_profile_for_tier",
    "pad_to_mod128",
    "release_gpu_memory",
    "select_vram_tier",
]

SUPPORTED_MULTI_MODEL_IDS: tuple[str, ...] = (
    "kiyo-ltx-v1.2",
    "kiyo-v4",
    "open-jasna-ltx",
    "seedvr2-3b",
    "flashvsr-plus",
    "ltx-2.5-ic-loras",
)

QuantizationMode = Literal["fp8", "int8", "nf4", "fp16", "bf16"]


class VramTier(str, Enum):
    """Canonical Nirmal GPU memory tiers."""

    TIER_12GB_RTX4070 = "TIER_12GB_RTX4070"
    TIER_6GB_RTX3060 = "TIER_6GB_RTX3060"


class MultiModelEngineError(NirmalError):
    """Raised on invalid multi-model requests or output contract violations."""

    code = "multi_model_engine_error"


class MultiModelEngineUnavailableError(PrerequisiteUnavailableError):
    """Raised when weights, HF_TOKEN, or runtime backend are unavailable."""

    code = "multi_model_engine_unavailable"


@dataclass(frozen=True, slots=True)
class HardwareExecutionProfile:
    """Deterministic hardware/memory configuration for one execution tier."""

    vram_tier: VramTier
    vram_cap_mb: int
    quantization: QuantizationMode
    teacache_enabled: bool
    teacache_threshold: float | None
    block_offload: bool
    resident_blocks: int | None
    tiled_vae: bool
    max_crop_size: int
    low_memory: bool
    decode_every: int = 8
    attention_backend: Literal["sdpa"] = "sdpa"
    use_apex: bool = False


def select_vram_tier(vram_bytes: int | None) -> VramTier:
    """Select canonical VRAM tier from observed GPU memory bytes (conservative fallback to 6GB)."""
    if vram_bytes is not None and vram_bytes >= 10 * 1024 * 1024 * 1024:
        return VramTier.TIER_12GB_RTX4070
    return VramTier.TIER_6GB_RTX3060


def hardware_profile_for_tier(
    tier: VramTier | str,
    *,
    quantization_override: QuantizationMode | None = None,
) -> HardwareExecutionProfile:
    """Return calibrated Windows-safe execution profile for RTX 4070 12GB or RTX 3060 6GB."""
    resolved_tier = tier if isinstance(tier, VramTier) else VramTier(str(tier))
    if resolved_tier is VramTier.TIER_12GB_RTX4070:
        quant: QuantizationMode = quantization_override or "fp8"
        return HardwareExecutionProfile(
            vram_tier=VramTier.TIER_12GB_RTX4070,
            vram_cap_mb=11000,
            quantization=quant,
            teacache_enabled=True,
            teacache_threshold=0.15,
            block_offload=False,
            resident_blocks=None,
            tiled_vae=False,
            max_crop_size=1024,
            low_memory=False,
            decode_every=8,
            attention_backend="sdpa",
            use_apex=False,
        )
    quant = quantization_override or "nf4"
    if quant not in ("int8", "nf4"):
        quant = "nf4"
    return HardwareExecutionProfile(
        vram_tier=VramTier.TIER_6GB_RTX3060,
        vram_cap_mb=5400,
        quantization=quant,
        teacache_enabled=False,
        teacache_threshold=None,
        block_offload=True,
        resident_blocks=4,
        tiled_vae=True,
        max_crop_size=512,
        low_memory=True,
        decode_every=8,
        attention_backend="sdpa",
        use_apex=False,
    )


def release_gpu_memory() -> dict[str, Any]:
    """Explicitly release Python garbage and CUDA cache between model stages without importing torch."""
    collected = gc.collect()
    cuda_cleared = False
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
            empty_cache = getattr(cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
            ipc_collect = getattr(cuda, "ipc_collect", None)
            if callable(ipc_collect):
                ipc_collect()
            cuda_cleared = True
    return {"gc_collected": collected, "cuda_cache_cleared": cuda_cleared}


@dataclass(frozen=True, slots=True)
class EngineAvailability:
    """Truthful readiness report for one multi-model engine adapter."""

    available: bool
    model_id: str
    code: str | None = None
    reason: str | None = None
    missing_artifacts: tuple[str, ...] = ()
    requires_hf_token: bool = False


@dataclass(frozen=True, slots=True)
class EngineExecutionRequest:
    """Input tensor stack and runtime controls for one multi-model restoration call."""

    crops: Any  # uint8 (N, H, W, 3) RGB
    strength: float = 1.05
    lead: Any = None
    adapter_path: str | Path | None = None
    hardware_profile: HardwareExecutionProfile | None = None
    cancel_event: threading.Event | None = None
    timeout_seconds: float | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EngineExecutionResult:
    """Validated RGB uint8 restoration output from a multi-model adapter."""

    model_id: str
    request_id: str
    frames: Any  # uint8 (N, H, W, 3) RGB
    sha256: str
    runtime: dict[str, Any] = field(default_factory=dict)


BackendCallable = Callable[[Any, dict[str, Any]], Any]


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise MultiModelEngineUnavailableError(
            "numpy is required for multi-model tensor validation"
        ) from exc
    return np


def _validate_uint8_stack(frames: Any, *, label: str) -> Any:
    np = _require_numpy()
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[3] != 3 or arr.dtype != np.uint8:
        raise MultiModelEngineError(
            f"{label} must be a uint8 RGB array of shape (N, H, W, 3), got shape={arr.shape}, dtype={arr.dtype}"
        )
    if arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] <= 0:
        raise MultiModelEngineError(f"{label} dimensions must be positive, got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _validate_adapter_safetensors(adapter_path: str | Path | None) -> Path | None:
    if adapter_path is None:
        return None
    path = Path(adapter_path)
    if path.suffix.lower() != ".safetensors":
        raise MultiModelEngineError(
            f"Custom LoRA adapter must use safe .safetensors format, got {path.name!r}"
        )
    if not path.is_file():
        raise MultiModelEngineUnavailableError(
            f"Configured LoRA adapter file does not exist: {path}",
            code="adapter_weights_missing",
        )
    return path.resolve()


def pad_to_mod128(crops: Any) -> tuple[Any, tuple[int, int]]:
    """Pad an ``(N, H, W, 3)`` uint8 stack with edge-reflect padding so H and W are multiples of 128."""
    np = _require_numpy()
    arr = _validate_uint8_stack(crops, label="crops")
    _, h, w, _ = arr.shape
    pad_h = (128 - (h % 128)) % 128
    pad_w = (128 - (w % 128)) % 128
    if pad_h == 0 and pad_w == 0:
        return arr, (0, 0)
    # Use edge padding when dimension is 1 so numpy reflect never raises.
    mode = "edge" if h < 2 or w < 2 else "reflect"
    padded = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode=mode)
    return np.ascontiguousarray(padded, dtype=np.uint8), (pad_h, pad_w)


def crop_from_mod128(frames: Any, original_hw: tuple[int, int]) -> Any:
    """Crop a mod-128 padded output stack back to ``original_hw = (H, W)``."""
    np = _require_numpy()
    arr = _validate_uint8_stack(frames, label="frames")
    orig_h, orig_w = original_hw
    if arr.shape[1] < orig_h or arr.shape[2] < orig_w:
        raise MultiModelEngineError(
            f"Mod-128 output spatial shape {arr.shape[1:3]} is smaller than original {original_hw}"
        )
    return np.ascontiguousarray(arr[:, :orig_h, :orig_w, :], dtype=np.uint8)


class MultiModelEngineAdapter(ABC):
    """Unified interface for every registered Nirmal video restoration engine."""

    model_id: str
    default_window_frames: int
    default_overlap_frames: int
    default_tail_reflect_pad_frames: int

    def __init__(
        self,
        *,
        weights_root: str | Path | None = None,
        hardware_profile: HardwareExecutionProfile | None = None,
        backend: BackendCallable | None = None,
    ) -> None:
        self.weights_root = Path(weights_root) if weights_root is not None else None
        self.hardware_profile = hardware_profile or hardware_profile_for_tier(VramTier.TIER_12GB_RTX4070)
        self._backend = backend

    @property
    def spec(self) -> ModelSpec | None:
        return BY_ID.get(self.model_id)

    def _missing_weights(self, required_paths: tuple[str, ...]) -> tuple[str, ...]:
        if self.weights_root is None or not self.weights_root.is_dir():
            return required_paths
        missing = []
        for rel in required_paths:
            candidate = self.weights_root / Path(*rel.split("/"))
            if not candidate.is_file():
                missing.append(rel)
        return tuple(missing)

    def _effective_profile(self, request: EngineExecutionRequest) -> HardwareExecutionProfile:
        return request.hardware_profile or self.hardware_profile

    def _check_crop_limit(self, crops: Any, profile: HardwareExecutionProfile) -> None:
        _, h, w, _ = crops.shape
        if profile.vram_tier is VramTier.TIER_6GB_RTX3060 and (h > profile.max_crop_size or w > profile.max_crop_size):
            raise MultiModelEngineError(
                f"Crop spatial size ({w}x{h}) exceeds {profile.vram_tier.value} limit "
                f"({profile.max_crop_size}x{profile.max_crop_size}); tile or split ROI before inference."
            )

    @abstractmethod
    def build_runtime_args(
        self,
        hardware_profile: HardwareExecutionProfile,
        *,
        adapter_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Return deterministic engine-specific CLI/runtime parameters for ``hardware_profile``."""

    @abstractmethod
    def check_availability(self, *, adapter_path: str | Path | None = None) -> EngineAvailability:
        """Check local weights, credentials, and runtime backend without running inference."""

    @abstractmethod
    def restore(self, request: EngineExecutionRequest) -> EngineExecutionResult:
        """Execute restoration on ``request.crops`` and return validated RGB uint8 frames."""


class KiyoLtxAdapter(MultiModelEngineAdapter):
    """Adapter for ``kiyo-ltx-v1.2`` (96-frame / 12-overlap) with optional custom ``.safetensors`` LoRA."""

    model_id = "kiyo-ltx-v1.2"
    default_window_frames = 96
    default_overlap_frames = 12
    default_tail_reflect_pad_frames = 8

    def __init__(
        self,
        *,
        worker_client: LtxWorkerClient | None = None,
        weights_root: str | Path | None = None,
        hardware_profile: HardwareExecutionProfile | None = None,
        backend: BackendCallable | None = None,
    ) -> None:
        super().__init__(weights_root=weights_root, hardware_profile=hardware_profile, backend=backend)
        self.worker_client = worker_client

    def build_runtime_args(
        self,
        hardware_profile: HardwareExecutionProfile,
        *,
        adapter_path: str | Path | None = None,
    ) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "window_frames": self.default_window_frames,
            "overlap_frames": self.default_overlap_frames,
            "tail_reflect_pad_frames": self.default_tail_reflect_pad_frames,
            "quantization": hardware_profile.quantization,
            "teacache": hardware_profile.teacache_enabled,
            "teacache_threshold": hardware_profile.teacache_threshold,
            "low_memory": hardware_profile.low_memory,
            "resident_blocks": hardware_profile.resident_blocks,
            "map_blocks": hardware_profile.block_offload,
            "tiled_vae": hardware_profile.tiled_vae,
            "adapter_path": str(adapter_path) if adapter_path is not None else None,
        }

    def check_availability(self, *, adapter_path: str | Path | None = None) -> EngineAvailability:
        if adapter_path is not None:
            try:
                _validate_adapter_safetensors(adapter_path)
            except (MultiModelEngineError, MultiModelEngineUnavailableError) as exc:
                return EngineAvailability(False, self.model_id, exc.code, str(exc))
        if self.worker_client is not None:
            avail = self.worker_client.check_availability(adapter_path=adapter_path)
            return EngineAvailability(
                available=avail.available,
                model_id=self.model_id,
                code=avail.code,
                reason=avail.reason,
                missing_artifacts=avail.missing_weights,
            )
        if self._backend is not None:
            return EngineAvailability(True, self.model_id)
        required = (
            "shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors",
            "shared/ltx-2.5-22b-distilled/ltx-vae.safetensors",
            "shared/ltx-2.5-22b-distilled/ltx-prompt.safetensors",
            "ltx-v1.2/ltx-v1.2-lora.safetensors",
        )
        missing = self._missing_weights(required)
        if missing:
            return EngineAvailability(
                False,
                self.model_id,
                "weights_unavailable",
                f"Required Kiyo LTX v1.2 weights are missing ({len(missing)} files).",
                missing_artifacts=missing,
            )
        return EngineAvailability(
            False,
            self.model_id,
            "runtime_unavailable",
            "No isolated LtxWorkerClient or inference backend is attached for kiyo-ltx-v1.2.",
        )

    def restore(self, request: EngineExecutionRequest) -> EngineExecutionResult:
        if request.cancel_event is not None and request.cancel_event.is_set():
            raise MultiModelEngineError("Restoration cancelled before launch", code="worker_cancelled")
        crops = _validate_uint8_stack(request.crops, label="crops")
        profile = self._effective_profile(request)
        self._check_crop_limit(crops, profile)
        resolved_adapter = _validate_adapter_safetensors(request.adapter_path)
        runtime_args = self.build_runtime_args(profile, adapter_path=resolved_adapter)

        if self.worker_client is not None:
            worker_res = self.worker_client.restore(
                crops,
                crops_shape=tuple(int(d) for d in crops.shape),
                crops_dtype="uint8",
                input_color_order="RGB",
                lead=request.lead,
                lead_shape=tuple(int(d) for d in request.lead.shape) if request.lead is not None else None,
                lead_dtype="uint8" if request.lead is not None else None,
                lead_color_order="RGB" if request.lead is not None else None,
                output_color_order="RGB",
                strength=request.strength,
                adapter_path=resolved_adapter,
                resident_blocks=profile.resident_blocks,
                map_blocks=profile.block_offload,
                low_memory=profile.low_memory,
                timeout_seconds=request.timeout_seconds,
                cancel_event=request.cancel_event,
            )
            np = _require_numpy()
            out_frames = np.frombuffer(bytes(worker_res.data), dtype=np.uint8).reshape(worker_res.shape).copy()
            return EngineExecutionResult(
                model_id=self.model_id,
                request_id=worker_res.request_id,
                frames=out_frames,
                sha256=worker_res.sha256.lower(),
                runtime={**runtime_args, **dict(worker_res.runtime)},
            )

        if self._backend is None:
            avail = self.check_availability(adapter_path=resolved_adapter)
            raise MultiModelEngineUnavailableError(
                avail.reason or "kiyo-ltx-v1.2 runtime is unavailable",
                code=avail.code or "runtime_unavailable",
            )

        out = _validate_uint8_stack(
            self._backend(crops, {**runtime_args, "strength": request.strength, "lead": request.lead}),
            label="kiyo-ltx-v1.2.output",
        )
        return EngineExecutionResult(
            model_id=self.model_id,
            request_id=uuid.uuid4().hex[:16],
            frames=out,
            sha256=hashlib.sha256(out.tobytes()).hexdigest(),
            runtime=runtime_args,
        )


class KiyoV4Adapter(MultiModelEngineAdapter):
    """Adapter for ``kiyo-v4`` (BasicVSR++ fast mosaic restorer)."""

    model_id = "kiyo-v4"
    default_window_frames = 64
    default_overlap_frames = 8
    default_tail_reflect_pad_frames = 0

    def build_runtime_args(
        self,
        hardware_profile: HardwareExecutionProfile,
        *,
        adapter_path: str | Path | None = None,
    ) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "architecture": "basicvsrpp",
            "window_frames": self.default_window_frames,
            "overlap_frames": self.default_overlap_frames,
            "low_memory": hardware_profile.low_memory,
            "max_crop_size": hardware_profile.max_crop_size,
            "vram_tier": hardware_profile.vram_tier.value,
        }

    def check_availability(self, *, adapter_path: str | Path | None = None) -> EngineAvailability:
        if adapter_path is not None:
            return EngineAvailability(False, self.model_id, "unsupported_adapter", "kiyo-v4 does not accept LoRA adapters.")
        missing = self._missing_weights(("v4/restorer.safetensors",))
        if missing and self._backend is None:
            return EngineAvailability(
                False,
                self.model_id,
                "weights_unavailable",
                "Required kiyo-v4 BasicVSR++ restorer weight v4/restorer.safetensors is missing.",
                missing_artifacts=missing,
            )
        if self._backend is None:
            return EngineAvailability(
                False,
                self.model_id,
                "runtime_unavailable",
                "kiyo-v4 inference backend is not configured.",
            )
        return EngineAvailability(True, self.model_id)

    def restore(self, request: EngineExecutionRequest) -> EngineExecutionResult:
        if request.cancel_event is not None and request.cancel_event.is_set():
            raise MultiModelEngineError("Restoration cancelled before launch", code="worker_cancelled")
        avail = self.check_availability(adapter_path=request.adapter_path)
        if not avail.available or self._backend is None:
            raise MultiModelEngineUnavailableError(avail.reason or "kiyo-v4 is unavailable", code=avail.code or "runtime_unavailable")
        crops = _validate_uint8_stack(request.crops, label="crops")
        profile = self._effective_profile(request)
        self._check_crop_limit(crops, profile)
        runtime_args = self.build_runtime_args(profile)
        out = _validate_uint8_stack(self._backend(crops, runtime_args), label="kiyo-v4.output")
        return EngineExecutionResult(
            model_id=self.model_id,
            request_id=uuid.uuid4().hex[:16],
            frames=out,
            sha256=hashlib.sha256(out.tobytes()).hexdigest(),
            runtime=runtime_args,
        )


class OpenJasnaLtxAdapter(MultiModelEngineAdapter):
    """Adapter for ``open-jasna-ltx`` (121-frame window / 17-frame overlap LTX pipeline)."""

    model_id = "open-jasna-ltx"
    default_window_frames = 121
    default_overlap_frames = 17
    default_tail_reflect_pad_frames = 8

    def build_runtime_args(
        self,
        hardware_profile: HardwareExecutionProfile,
        *,
        adapter_path: str | Path | None = None,
    ) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "window_frames": self.default_window_frames,
            "overlap_frames": self.default_overlap_frames,
            "tail_reflect_pad_frames": self.default_tail_reflect_pad_frames,
            "quantization": hardware_profile.quantization,
            "teacache": hardware_profile.teacache_enabled,
            "teacache_threshold": hardware_profile.teacache_threshold,
            "block_offload": hardware_profile.block_offload,
            "tiled_vae": hardware_profile.tiled_vae,
            "low_memory": hardware_profile.low_memory,
            "adapter_path": str(adapter_path) if adapter_path is not None else None,
        }

    def check_availability(self, *, adapter_path: str | Path | None = None) -> EngineAvailability:
        if adapter_path is not None:
            try:
                _validate_adapter_safetensors(adapter_path)
            except (MultiModelEngineError, MultiModelEngineUnavailableError) as exc:
                return EngineAvailability(False, self.model_id, exc.code, str(exc))
        missing = self._missing_weights(("open-jasna-ltx/open-jasna-ltx-lora.safetensors",))
        if missing and self._backend is None:
            return EngineAvailability(
                False,
                self.model_id,
                "weights_unavailable",
                "Open Jasna LTX checkpoint is not present in weights_root.",
                missing_artifacts=missing,
            )
        if self._backend is None:
            return EngineAvailability(
                False,
                self.model_id,
                "runtime_unavailable",
                "Open Jasna LTX inference backend is not configured.",
            )
        return EngineAvailability(True, self.model_id)

    def restore(self, request: EngineExecutionRequest) -> EngineExecutionResult:
        if request.cancel_event is not None and request.cancel_event.is_set():
            raise MultiModelEngineError("Restoration cancelled before launch", code="worker_cancelled")
        avail = self.check_availability(adapter_path=request.adapter_path)
        if not avail.available or self._backend is None:
            raise MultiModelEngineUnavailableError(
                avail.reason or "open-jasna-ltx is unavailable",
                code=avail.code or "runtime_unavailable",
            )
        crops = _validate_uint8_stack(request.crops, label="crops")
        profile = self._effective_profile(request)
        self._check_crop_limit(crops, profile)
        resolved_adapter = _validate_adapter_safetensors(request.adapter_path)
        runtime_args = self.build_runtime_args(profile, adapter_path=resolved_adapter)
        out = _validate_uint8_stack(
            self._backend(crops, {**runtime_args, "strength": request.strength, "lead": request.lead}),
            label="open-jasna-ltx.output",
        )
        return EngineExecutionResult(
            model_id=self.model_id,
            request_id=uuid.uuid4().hex[:16],
            frames=out,
            sha256=hashlib.sha256(out.tobytes()).hexdigest(),
            runtime=runtime_args,
        )


class SeedVR2Adapter(MultiModelEngineAdapter):
    """Pure-PyTorch Windows-safe adapter for ``seedvr2-3b`` (zero Linux ``apex`` dependency)."""

    model_id = "seedvr2-3b"
    default_window_frames = 17
    default_overlap_frames = 4
    default_tail_reflect_pad_frames = 0

    def build_runtime_args(
        self,
        hardware_profile: HardwareExecutionProfile,
        *,
        adapter_path: str | Path | None = None,
    ) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "pure_pytorch": True,
            "use_apex": False,
            "attention_backend": "sdpa",
            "quantization": hardware_profile.quantization,
            "block_offload": hardware_profile.block_offload,
            "tiled_vae": hardware_profile.tiled_vae,
            "low_memory": hardware_profile.low_memory,
            "max_crop_size": hardware_profile.max_crop_size,
            "vram_cap_mb": hardware_profile.vram_cap_mb,
        }

    def check_availability(self, *, adapter_path: str | Path | None = None) -> EngineAvailability:
        missing = self._missing_weights(("seedvr2-3b/seedvr2_ema_3b.pth",))
        if missing and self.weights_root is not None:
            # Also accept flat placement directly under weights_root.
            if (self.weights_root / "seedvr2_ema_3b.pth").is_file():
                missing = ()
        if missing and self._backend is None:
            return EngineAvailability(
                False,
                self.model_id,
                "weights_unavailable",
                "Required SeedVR2-3B checkpoint seedvr2_ema_3b.pth is missing.",
                missing_artifacts=missing,
            )
        if self._backend is None:
            return EngineAvailability(
                False,
                self.model_id,
                "runtime_unavailable",
                "SeedVR2-3B pure-PyTorch inference backend is not configured.",
            )
        return EngineAvailability(True, self.model_id)

    def restore(self, request: EngineExecutionRequest) -> EngineExecutionResult:
        if request.cancel_event is not None and request.cancel_event.is_set():
            raise MultiModelEngineError("Restoration cancelled before launch", code="worker_cancelled")
        avail = self.check_availability(adapter_path=request.adapter_path)
        if not avail.available or self._backend is None:
            raise MultiModelEngineUnavailableError(
                avail.reason or "seedvr2-3b is unavailable",
                code=avail.code or "runtime_unavailable",
            )
        crops = _validate_uint8_stack(request.crops, label="crops")
        profile = self._effective_profile(request)
        self._check_crop_limit(crops, profile)
        runtime_args = self.build_runtime_args(profile)
        out = _validate_uint8_stack(
            self._backend(crops, {**runtime_args, "strength": request.strength}),
            label="seedvr2-3b.output",
        )
        return EngineExecutionResult(
            model_id=self.model_id,
            request_id=uuid.uuid4().hex[:16],
            frames=out,
            sha256=hashlib.sha256(out.tobytes()).hexdigest(),
            runtime=runtime_args,
        )


class FlashVSRPlusAdapter(MultiModelEngineAdapter):
    """Windows-safe PyTorch SDPA adapter for ``flashvsr-plus`` with mod-128 guard and ``--decode-every 8``."""

    model_id = "flashvsr-plus"
    default_window_frames = 32
    default_overlap_frames = 8
    default_tail_reflect_pad_frames = 0

    def build_runtime_args(
        self,
        hardware_profile: HardwareExecutionProfile,
        *,
        adapter_path: str | Path | None = None,
    ) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "hardware_profile_flag": "generic",
            "cli_flags": ("--hardware-profile", "generic", "--decode-every", str(hardware_profile.decode_every)),
            "attention_backend": "sdpa",
            "decode_every": hardware_profile.decode_every,
            "mod128_guard": True,
            "tiled_vae": hardware_profile.tiled_vae,
            "low_memory": hardware_profile.low_memory,
            "vram_cap_mb": hardware_profile.vram_cap_mb,
        }

    def check_availability(self, *, adapter_path: str | Path | None = None) -> EngineAvailability:
        missing = self._missing_weights(("flashvsr-plus/turbo/dit.safetensors",))
        if missing and self.weights_root is not None:
            if (self.weights_root / "turbo" / "dit.safetensors").is_file():
                missing = ()
        if missing and self._backend is None:
            return EngineAvailability(
                False,
                self.model_id,
                "weights_unavailable",
                "Required FlashVSR+ checkpoint turbo/dit.safetensors is missing.",
                missing_artifacts=missing,
            )
        if self._backend is None:
            return EngineAvailability(
                False,
                self.model_id,
                "runtime_unavailable",
                "FlashVSR+ PyTorch SDPA backend is not configured.",
            )
        return EngineAvailability(True, self.model_id)

    def restore(self, request: EngineExecutionRequest) -> EngineExecutionResult:
        if request.cancel_event is not None and request.cancel_event.is_set():
            raise MultiModelEngineError("Restoration cancelled before launch", code="worker_cancelled")
        avail = self.check_availability(adapter_path=request.adapter_path)
        if not avail.available or self._backend is None:
            raise MultiModelEngineUnavailableError(
                avail.reason or "flashvsr-plus is unavailable",
                code=avail.code or "runtime_unavailable",
            )
        crops = _validate_uint8_stack(request.crops, label="crops")
        profile = self._effective_profile(request)
        self._check_crop_limit(crops, profile)
        orig_h, orig_w = int(crops.shape[1]), int(crops.shape[2])
        padded_crops, (pad_h, pad_w) = pad_to_mod128(crops)

        runtime_args = self.build_runtime_args(profile)
        runtime_args["padded_hw"] = (int(padded_crops.shape[1]), int(padded_crops.shape[2]))
        runtime_args["pad_hw"] = (pad_h, pad_w)

        raw_out = _validate_uint8_stack(
            self._backend(padded_crops, {**runtime_args, "strength": request.strength}),
            label="flashvsr-plus.output",
        )
        # If backend upscaled spatially, scale target crop-back proportionally.
        scale_h = raw_out.shape[1] / float(padded_crops.shape[1])
        scale_w = raw_out.shape[2] / float(padded_crops.shape[2])
        target_h = int(round(orig_h * scale_h))
        target_w = int(round(orig_w * scale_w))
        cropped = crop_from_mod128(raw_out, (target_h, target_w))
        return EngineExecutionResult(
            model_id=self.model_id,
            request_id=uuid.uuid4().hex[:16],
            frames=cropped,
            sha256=hashlib.sha256(cropped.tobytes()).hexdigest(),
            runtime=runtime_args,
        )


class Ltx25IcLoraAdapter(MultiModelEngineAdapter):
    """Quantized adapter for ``ltx-2.5-ic-loras`` with optional gated ``HF_TOKEN`` support."""

    model_id = "ltx-2.5-ic-loras"
    default_window_frames = 96
    default_overlap_frames = 12
    default_tail_reflect_pad_frames = 8

    def __init__(
        self,
        *,
        weights_root: str | Path | None = None,
        hf_token: str | None = None,
        hardware_profile: HardwareExecutionProfile | None = None,
        backend: BackendCallable | None = None,
    ) -> None:
        super().__init__(weights_root=weights_root, hardware_profile=hardware_profile, backend=backend)
        self._hf_token = hf_token

    def _has_hf_token(self) -> bool:
        token = self._hf_token if self._hf_token is not None else os.environ.get("HF_TOKEN")
        return bool(token and token.strip())

    def build_runtime_args(
        self,
        hardware_profile: HardwareExecutionProfile,
        *,
        adapter_path: str | Path | None = None,
    ) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "quantization": hardware_profile.quantization,
            "teacache": hardware_profile.teacache_enabled,
            "teacache_threshold": hardware_profile.teacache_threshold,
            "block_offload": hardware_profile.block_offload,
            "resident_blocks": hardware_profile.resident_blocks,
            "tiled_vae": hardware_profile.tiled_vae,
            "low_memory": hardware_profile.low_memory,
            "hf_token_configured": self._has_hf_token(),
            "adapter_path": str(adapter_path) if adapter_path is not None else None,
        }

    def check_availability(self, *, adapter_path: str | Path | None = None) -> EngineAvailability:
        if adapter_path is not None:
            try:
                _validate_adapter_safetensors(adapter_path)
            except (MultiModelEngineError, MultiModelEngineUnavailableError) as exc:
                return EngineAvailability(False, self.model_id, exc.code, str(exc))
        missing = self._missing_weights(("ltx-2.5-ic-loras/ltx-2.5-ic-lora.safetensors",))
        if missing and self._backend is None:
            needs_token = not self._has_hf_token()
            return EngineAvailability(
                False,
                self.model_id,
                "hf_token_required" if needs_token else "weights_unavailable",
                (
                    "Lightricks/LTX-2.5 is a gated repository; provide HF_TOKEN to download local weights."
                    if needs_token
                    else "LTX-2.5 IC-LoRA weights are missing under weights_root."
                ),
                missing_artifacts=missing,
                requires_hf_token=needs_token,
            )
        if self._backend is None:
            return EngineAvailability(
                False,
                self.model_id,
                "runtime_unavailable",
                "LTX-2.5 IC-LoRA inference backend is not configured.",
            )
        return EngineAvailability(True, self.model_id)

    def restore(self, request: EngineExecutionRequest) -> EngineExecutionResult:
        if request.cancel_event is not None and request.cancel_event.is_set():
            raise MultiModelEngineError("Restoration cancelled before launch", code="worker_cancelled")
        avail = self.check_availability(adapter_path=request.adapter_path)
        if not avail.available or self._backend is None:
            raise MultiModelEngineUnavailableError(
                avail.reason or "ltx-2.5-ic-loras is unavailable",
                code=avail.code or "runtime_unavailable",
            )
        crops = _validate_uint8_stack(request.crops, label="crops")
        profile = self._effective_profile(request)
        self._check_crop_limit(crops, profile)
        resolved_adapter = _validate_adapter_safetensors(request.adapter_path)
        runtime_args = self.build_runtime_args(profile, adapter_path=resolved_adapter)
        out = _validate_uint8_stack(
            self._backend(crops, {**runtime_args, "strength": request.strength, "lead": request.lead}),
            label="ltx-2.5-ic-loras.output",
        )
        return EngineExecutionResult(
            model_id=self.model_id,
            request_id=uuid.uuid4().hex[:16],
            frames=out,
            sha256=hashlib.sha256(out.tobytes()).hexdigest(),
            runtime=runtime_args,
        )


def create_engine_adapter(
    model_id: str,
    *,
    weights_root: str | Path | None = None,
    worker_client: LtxWorkerClient | None = None,
    hf_token: str | None = None,
    hardware_profile: HardwareExecutionProfile | None = None,
    backend: BackendCallable | None = None,
) -> MultiModelEngineAdapter:
    """Instantiate the concrete multi-model adapter for any registered restoration model."""
    if model_id == "kiyo-ltx-v1.2":
        return KiyoLtxAdapter(
            worker_client=worker_client,
            weights_root=weights_root,
            hardware_profile=hardware_profile,
            backend=backend,
        )
    if model_id == "kiyo-v4":
        return KiyoV4Adapter(weights_root=weights_root, hardware_profile=hardware_profile, backend=backend)
    if model_id == "open-jasna-ltx":
        return OpenJasnaLtxAdapter(weights_root=weights_root, hardware_profile=hardware_profile, backend=backend)
    if model_id == "seedvr2-3b":
        return SeedVR2Adapter(weights_root=weights_root, hardware_profile=hardware_profile, backend=backend)
    if model_id == "flashvsr-plus":
        return FlashVSRPlusAdapter(weights_root=weights_root, hardware_profile=hardware_profile, backend=backend)
    if model_id == "ltx-2.5-ic-loras":
        return Ltx25IcLoraAdapter(
            weights_root=weights_root,
            hf_token=hf_token,
            hardware_profile=hardware_profile,
            backend=backend,
        )
    raise MultiModelEngineError(
        f"Unsupported restoration model_id {model_id!r}; supported: {', '.join(SUPPORTED_MULTI_MODEL_IDS)}"
    )
