"""Read-only resolver for Nirmal-owned TensorRT engine artifacts.

This module never builds or writes an engine. Cache entries are accepted only
when their model digest, GPU architecture, TensorRT major/minor, CUDA version,
precision, and shape tag match the requested runtime.
"""

from __future__ import annotations

import importlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


class SafePathError(ValueError):
    """Raised when a cache root resolves inside a protected Kukkiri tree."""


@dataclass(frozen=True, slots=True)
class EngineResolution:
    path: Path | None
    backend: Literal["tensorrt", "pytorch_fp16"]
    reason: str | None = None

    @property
    def available(self) -> bool:
        return self.path is not None


_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


def _forbidden_roots() -> tuple[Path, ...]:
    project_root = Path(__file__).resolve().parents[3]
    return (
        Path(r"F:\kukkiri"),
        project_root / "reference" / "kukkiri",
    )


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def validate_cache_dir(path: str | Path) -> Path:
    candidate = Path(path).expanduser().resolve(strict=False)
    if candidate.anchor and candidate == Path(candidate.anchor):
        raise SafePathError(f"TensorRT cache cannot use a drive root: {candidate}")
    parts = tuple(part.casefold() for part in candidate.parts)
    if any(parts[index : index + 2] == ("reference", "kukkiri") for index in range(len(parts) - 1)):
        raise SafePathError(f"TensorRT cache cannot use a reference\\kukkiri path: {candidate}")
    for root in _forbidden_roots():
        forbidden = root.expanduser().resolve(strict=False)
        if _is_within(candidate, forbidden) or _is_within(forbidden, candidate):
            raise SafePathError(f"TensorRT cache cannot use or enclose a Kukkiri path: {candidate}")
    return candidate


def get_cache_dir(cache_dir: str | Path | None = None) -> Path:
    override = cache_dir or os.environ.get("NIRMAL_TRT_CACHE_DIR")
    if override:
        return validate_cache_dir(override)
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    return validate_cache_dir(base / "Nirmal" / "cache" / "tensorrt")


def _trt_major_minor(version: str | None) -> str | None:
    if not version:
        return None
    match = re.match(r"^(\d+)\.(\d+)", str(version))
    return f"{match.group(1)}.{match.group(2)}" if match else None


def _cuda_version() -> str | None:
    try:
        torch = importlib.import_module("torch")
        value = getattr(torch.version, "cuda", None)
        return str(value) if value else None
    except Exception:
        return None


def _safe_tag(value: str, label: str) -> str:
    if not isinstance(value, str) or not _TAG.fullmatch(value):
        raise ValueError(f"{label} must be a safe non-empty path tag")
    return value


def engine_cache_dir(
    *,
    model_name: str,
    model_sha256: str,
    sm_arch: str,
    trt_version: str,
    cuda_version: str,
    precision: str,
    shape_tag: str,
    cache_dir: str | Path | None = None,
) -> Path:
    if not isinstance(model_sha256, str) or not _SHA256.fullmatch(model_sha256):
        raise ValueError("model_sha256 must be a 64-character hexadecimal digest")
    name = _safe_tag(model_name.casefold(), "model_name")
    arch = _safe_tag(sm_arch.casefold(), "sm_arch")
    trt = _trt_major_minor(trt_version)
    if trt is None:
        raise ValueError("trt_version must include major and minor numbers")
    cuda = _safe_tag(cuda_version.replace(".", "_"), "cuda_version")
    mode = _safe_tag(precision.casefold(), "precision")
    shape = _safe_tag(shape_tag.casefold(), "shape_tag")
    key = f"{model_sha256[:16].lower()}-{arch}-trt{trt}-cuda{cuda}-{mode}-{shape}"
    root = get_cache_dir(cache_dir)
    path = root / name / key
    if not _is_within(path.resolve(strict=False), root):
        raise SafePathError("TensorRT cache entry resolves outside the Nirmal cache root")
    return path


def resolve_engine(
    *,
    model_name: str,
    model_sha256: str,
    sm_arch: str,
    trt_version: str,
    cuda_version: str,
    precision: str = "fp16",
    shape_tag: str = "default",
    cache_dir: str | Path | None = None,
) -> EngineResolution:
    """Resolve a compatible existing `.engine` or `.ep`; never creates files."""
    root = get_cache_dir(cache_dir)
    runtime = probe_trt_runtime(cache_dir=root)
    requested_trt = _trt_major_minor(trt_version)
    installed_trt = _trt_major_minor(runtime["tensorrt_version"])
    if not runtime["tensorrt_installed"]:
        return EngineResolution(None, "pytorch_fp16", "TensorRT is not installed")
    if runtime["cuda_arch"] != sm_arch.casefold():
        return EngineResolution(None, "pytorch_fp16", "GPU architecture does not match the engine")
    if requested_trt is None or installed_trt != requested_trt:
        return EngineResolution(None, "pytorch_fp16", "TensorRT major/minor does not match the engine")
    runtime_cuda = _cuda_version()
    if not runtime_cuda or runtime_cuda != cuda_version:
        return EngineResolution(None, "pytorch_fp16", "CUDA version does not match the engine")
    entry = engine_cache_dir(
        model_name=model_name,
        model_sha256=model_sha256,
        sm_arch=sm_arch,
        trt_version=trt_version,
        cuda_version=cuda_version,
        precision=precision,
        shape_tag=shape_tag,
        cache_dir=root,
    )
    for suffix in (".engine", ".ep"):
        artifact = entry.parent / f"{entry.name}{suffix}"
        if artifact.is_file():
            resolved = artifact.resolve(strict=True)
            validate_cache_dir(resolved)
            if not _is_within(resolved, root):
                raise SafePathError("TensorRT artifact symlink resolves outside the Nirmal cache root")
            return EngineResolution(resolved, "tensorrt")
    return EngineResolution(None, "pytorch_fp16", "No compatible prebuilt engine exists in the Nirmal cache")


def _matching_artifact(root: Path, model_name: str, arch: str | None, trt_minor: str | None) -> bool:
    if not arch or not trt_minor:
        return False
    safe_root = validate_cache_dir(root)
    model_dir = safe_root / model_name
    if not model_dir.is_dir():
        return False
    if not _is_within(model_dir.resolve(strict=False), safe_root):
        raise SafePathError("TensorRT model directory resolves outside the Nirmal cache root")
    marker = f"-{arch.casefold()}-trt{trt_minor}-"
    for entry in model_dir.iterdir():
        if marker in entry.stem.casefold() and entry.is_file() and entry.suffix.casefold() in {".engine", ".ep"}:
            resolved = entry.resolve(strict=True)
            validate_cache_dir(resolved)
            if not _is_within(resolved, safe_root):
                raise SafePathError("TensorRT artifact symlink resolves outside the Nirmal cache root")
            return True
    return False


def probe_trt_runtime(cache_dir: str | Path | None = None) -> dict[str, object]:
    root = get_cache_dir(cache_dir)
    trt_version: str | None = None
    try:
        tensorrt = importlib.import_module("tensorrt")
        trt_version = str(getattr(tensorrt, "__version__", "unknown"))
    except Exception:
        pass
    arch: str | None = None
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            arch = f"sm{major}{minor}"
    except Exception:
        pass
    trt_minor = _trt_major_minor(trt_version)
    return {
        "tensorrt_installed": trt_version is not None,
        "tensorrt_version": trt_version,
        "cuda_arch": arch,
        "prebuilt_sm89_rfdetr_available": bool(
            arch == "sm89" and _matching_artifact(root, "rfdetr", arch, trt_minor)
        ),
        "prebuilt_sm89_basicvsr_available": bool(
            arch == "sm89" and _matching_artifact(root, "basicvsr", arch, trt_minor)
        ),
        "cache_dir": str(root),
    }
