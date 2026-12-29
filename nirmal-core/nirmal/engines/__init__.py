"""Isolated restoration engine boundaries.

Importing this package has no side effects and never imports torch, numpy,
kukkiri, or ltx_core into the host FastAPI process.
"""

from .ltx_env import (
    DEFAULT_FORBIDDEN_WRITE_ROOTS,
    WORKER_CACHE_ENV_VARS,
    WORKER_ENV_ALLOWLIST,
    build_worker_env,
    check_ltx_weights_present,
    is_path_within,
    resolve_kukkiri_weights_dir,
)
from .ltx_protocol import (
    ColorOrder,
    LtxBounds,
    LtxWorkerError,
    LtxWorkerErrorCode,
    LtxWorkerRequest,
    LtxWorkerResult,
    LtxWorkerUnavailableError,
    TensorDescriptor,
    TensorDType,
    convert_rgb_bgr_bytes,
    extract_buffer_info,
    read_and_validate_tensor_file,
    validate_frame_buffer,
    validate_manifest_bytes,
    write_tensor_file,
)
from .ltx_worker import (
    LtxAvailability,
    LtxRestorationResult,
    LtxWorkerClient,
    LtxWorkerConfig,
    run_ltx_restore,
)

__all__ = [
    "ColorOrder",
    "DEFAULT_FORBIDDEN_WRITE_ROOTS",
    "LtxAvailability",
    "LtxBounds",
    "LtxRestorationResult",
    "LtxWorkerClient",
    "LtxWorkerConfig",
    "LtxWorkerError",
    "LtxWorkerErrorCode",
    "LtxWorkerRequest",
    "LtxWorkerResult",
    "LtxWorkerUnavailableError",
    "TensorDType",
    "TensorDescriptor",
    "WORKER_CACHE_ENV_VARS",
    "WORKER_ENV_ALLOWLIST",
    "build_worker_env",
    "check_ltx_weights_present",
    "convert_rgb_bgr_bytes",
    "extract_buffer_info",
    "is_path_within",
    "read_and_validate_tensor_file",
    "resolve_kukkiri_weights_dir",
    "run_ltx_restore",
    "validate_frame_buffer",
    "validate_manifest_bytes",
    "write_tensor_file",
]
