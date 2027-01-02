"""Safe TensorRT engine resolution and TensorRT-RTX runtime-cache helpers.

Engine resolution never builds or writes an engine. Engine entries are accepted
only when their model digest, GPU architecture, TensorRT major/minor, CUDA
version, precision, and shape tag match the requested runtime. Separate runtime
cache helpers persist compiled TRT-RTX kernels, never deprecated timing caches.
"""

from __future__ import annotations

import importlib
import hashlib
import os
import re
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal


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
_SHORT_JIT_TEMP_LOCK = threading.RLock()
_SHORT_JIT_TEMP_DEPTH = 0
_SHORT_JIT_TEMP_ORIGINALS: dict[str, str | None] | None = None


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
    """Return a safe TensorRT cache root using a short Windows app-local path.

    ``cache_dir`` remains the highest-priority override for callers and tests
    that already use the legacy API.
    """
    override = cache_dir or os.environ.get("NIRMAL_TRT_CACHE_DIR")
    if override:
        return validate_cache_dir(override)
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    gpu, driver = _runtime_identity()
    digest = hashlib.sha256(f"{gpu}|{driver}".encode("utf-8")).hexdigest()[:8]
    return validate_cache_dir(base / "NirmalStudio" / "trt_cache" / f"{gpu}_{driver}_{digest}")


def _runtime_identity() -> tuple[str, str]:
    """Return path-safe GPU and driver tags without importing an inference stack."""
    gpu, driver = "unknown_gpu", "unknown_driver"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if result.returncode == 0:
            row = next((line for line in result.stdout.splitlines() if line.strip()), "")
            parts = [item.strip() for item in row.split(",", 1)]
            if parts and parts[0]:
                gpu = parts[0]
            if len(parts) > 1 and parts[1]:
                driver = parts[1]
    except (OSError, subprocess.SubprocessError):
        pass
    return _path_tag(gpu, max_length=20), _path_tag(driver, max_length=16)


def probe_wddm_mode() -> str | None:
    """Return Windows NVIDIA driver model (WDDM/TCC), when nvidia-smi reports it."""
    if os.name != "nt":
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_model.current", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    candidate = next((line.strip() for line in result.stdout.splitlines() if line.strip()), "")
    return candidate if candidate and candidate.casefold() not in {"n/a", "[n/a]"} else None


def probe_trt_runtime_details(cache_dir: str | Path | None = None) -> dict[str, object]:
    """Extended runtime facts without changing the legacy ``probe_trt_runtime`` shape."""
    details = probe_trt_runtime(cache_dir)
    gpu, driver = _runtime_identity()
    try:
        importlib.import_module("tensorrt_rtx")
        tensorrt_rtx_available = True
    except Exception:
        tensorrt_rtx_available = False
    return {
        **details,
        "gpu_tag": gpu,
        "driver_tag": driver,
        "wddm_mode": probe_wddm_mode(),
        "tensorrt_rtx_available": tensorrt_rtx_available,
    }


def _path_tag(value: str, *, max_length: int = 48) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-").casefold()
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    return cleaned[:max_length] or "unknown"


@contextmanager
def short_jit_temp(cache_dir: str | Path | None = None) -> Iterator[Path]:
    """Temporarily direct JIT temp files to a short Nirmal-owned directory."""
    global _SHORT_JIT_TEMP_DEPTH, _SHORT_JIT_TEMP_ORIGINALS
    root = get_cache_dir(cache_dir)
    default_layout = (
        root.parent.name.casefold() == "trt_cache"
        and root.parent.parent.name.casefold() == "nirmalstudio"
    )
    temp_path = root.parent.parent / "tmp" / "trt" if default_layout else root / "tmp"
    temp_dir = validate_cache_dir(temp_path)
    temp_dir.mkdir(parents=True, exist_ok=True)
    names = ("TEMP", "TMP", "TMPDIR")
    # Hold the re-entrant lock through the context so overlapping threads never
    # observe or restore one another's temporary environment.
    with _SHORT_JIT_TEMP_LOCK:
        previous_scope = {name: os.environ.get(name) for name in names}
        if _SHORT_JIT_TEMP_DEPTH == 0:
            _SHORT_JIT_TEMP_ORIGINALS = previous_scope.copy()
        _SHORT_JIT_TEMP_DEPTH += 1
        try:
            for name in names:
                os.environ[name] = str(temp_dir)
            yield temp_dir
        finally:
            _SHORT_JIT_TEMP_DEPTH -= 1
            restore = _SHORT_JIT_TEMP_ORIGINALS if _SHORT_JIT_TEMP_DEPTH == 0 else previous_scope
            for name, value in (restore or previous_scope).items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            if _SHORT_JIT_TEMP_DEPTH == 0:
                _SHORT_JIT_TEMP_ORIGINALS = None


def static_shape_bucket_key(shape: tuple[int, ...] | list[int] | int) -> str:
    """Build a stable cache tag for 256/512/768/1024 spatial shape buckets."""
    if isinstance(shape, int):
        height = width = shape
    else:
        dimensions = tuple(int(item) for item in shape)
        if len(dimensions) < 2:
            raise ValueError("shape must include height and width")
        height, width = dimensions[-2:]
    if min(height, width) <= 0:
        raise ValueError("shape dimensions must be positive")
    from nirmal.core.gpu_preflight import StaticShapeBuckets

    bucket = StaticShapeBuckets.bucket_for(max(height, width))
    return f"{bucket}x{bucket}"


@dataclass(slots=True)
class RuntimeCacheBinding:
    """TensorRT-RTX runtime configuration and its persistent runtime cache."""

    runtime_config: Any
    runtime_cache: Any
    cache_path: Path

    def save(self) -> bool:
        """Atomically persist changed TRT-RTX JIT cache bytes, preserving old data on failure."""
        changed = getattr(self.runtime_cache, "has_unserialized_changes", None)
        if callable(changed) and not changed():
            return False
        serialized = self.runtime_cache.serialize()
        if serialized is None:
            return False
        data = bytes(serialized)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=".trt-", suffix=".tmp", dir=self.cache_path.parent, delete=False
            ) as handle:
                temporary = handle.name
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.cache_path)
            return True
        finally:
            if temporary is not None:
                try:
                    Path(temporary).unlink(missing_ok=True)
                except OSError:
                    pass


def configure_builder_config(builder_config: Any, trt_module: Any | None = None) -> Any:
    """Disable layer profiling metadata for compact TensorRT-RTX engine builds."""
    if trt_module is None:
        try:
            trt_module = importlib.import_module("tensorrt_rtx")
        except Exception:
            trt_module = importlib.import_module("tensorrt")
    verbosity = getattr(getattr(trt_module, "ProfilingVerbosity", None), "NONE", None)
    if verbosity is None:
        raise RuntimeError("TensorRT runtime does not expose ProfilingVerbosity.NONE")
    builder_config.profiling_verbosity = verbosity
    return builder_config


def configure_tensorrt_rtx_builder(builder_config: Any, trt_module: Any) -> Any:
    """Configure an on-device (`kCURRENT`) TensorRT-RTX build with quiet profiling."""
    configure_builder_config(builder_config, trt_module)
    compute_capability = getattr(trt_module, "ComputeCapability", None)
    current = getattr(compute_capability, "CURRENT", None)
    if current is None:
        current = getattr(compute_capability, "K_CURRENT", None)
    set_capability = getattr(builder_config, "set_compute_capability", None)
    if current is None or not callable(set_capability):
        raise RuntimeError("TensorRT-RTX runtime does not expose ComputeCapability.CURRENT")
    builder_config.num_compute_capabilities = 1
    if set_capability(current, 0) is False:
        raise RuntimeError("TensorRT-RTX rejected the current-device build target")
    return builder_config


def create_runtime_cache(
    engine: Any,
    cache_path: str | Path,
) -> RuntimeCacheBinding:
    """Create/load a TensorRT-RTX Runtime Cache (never an ITimingCache)."""
    target = validate_cache_dir(cache_path)
    runtime_config_factory = getattr(engine, "create_runtime_config", None)
    if not callable(runtime_config_factory):
        raise RuntimeError("Engine does not expose the TensorRT-RTX runtime cache API")
    runtime_config = runtime_config_factory()
    cache_factory = getattr(runtime_config, "create_runtime_cache", None)
    set_cache = getattr(runtime_config, "set_runtime_cache", None)
    if not callable(cache_factory) or not callable(set_cache):
        raise RuntimeError("Runtime config does not expose the TensorRT-RTX Runtime Cache API")
    runtime_cache = cache_factory()
    if target.is_file():
        try:
            data = target.read_bytes()
            if data:
                runtime_cache.deserialize(data)
        except (OSError, RuntimeError, ValueError):
            # A missing or incompatible/corrupt cache is a cold-cache start.
            pass
    set_cache(runtime_cache)
    return RuntimeCacheBinding(runtime_config, runtime_cache, target)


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
    requested_cuda = cuda_version.replace(".", "_")
    if not runtime_cuda or runtime_cuda.replace(".", "_") != requested_cuda:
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


def _matching_artifact(
    root: Path,
    model_name: str,
    arch: str | None,
    trt_minor: str | None,
    cuda_version: str | None = None,
) -> bool:
    if not arch or not trt_minor:
        return False
    safe_root = validate_cache_dir(root)
    model_dir = safe_root / model_name
    if not model_dir.is_dir():
        return False
    if not _is_within(model_dir.resolve(strict=False), safe_root):
        raise SafePathError("TensorRT model directory resolves outside the Nirmal cache root")
    marker = f"-{arch.casefold()}-trt{trt_minor}-"
    if cuda_version:
        marker += f"cuda{cuda_version.replace('.', '_')}-"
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
        tensorrt = importlib.import_module("tensorrt_rtx")
        trt_version = str(getattr(tensorrt, "__version__", "unknown"))
    except Exception:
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
    cuda_version = _cuda_version()
    return {
        "tensorrt_installed": trt_version is not None,
        "tensorrt_version": trt_version,
        "cuda_arch": arch,
        "prebuilt_sm89_rfdetr_available": bool(
            arch == "sm89" and _matching_artifact(root, "rfdetr", arch, trt_minor, cuda_version)
        ),
        "prebuilt_sm89_basicvsr_available": bool(
            arch == "sm89" and _matching_artifact(root, "basicvsr", arch, trt_minor, cuda_version)
        ),
        "cache_dir": str(root),
    }
