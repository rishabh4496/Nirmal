"""Environment isolation and read-only weights helpers for the LTX worker.

All compilation, cache, home, and temporary directories are explicitly directed
to Nirmal-owned writable directories and verified to stay outside the Kukkiri
installation (defaulting to ``F:\\kukkiri`` on Windows) and outside the
configured read-only weights root.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from nirmal.api.registry import restoration_artifact_candidates

from .ltx_protocol import LtxWorkerError, LtxWorkerErrorCode

DEFAULT_FORBIDDEN_WRITE_ROOTS: tuple[str, ...] = (r"F:\kukkiri",) if os.name == "nt" else ()

# Essential OS/GPU runtime variables preserved from the parent environment.
# All home, profile, cache, temp, and compiler variables are deliberately excluded
# from this allowlist and rewritten explicitly to Nirmal-owned directories.
WORKER_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        "COMSPEC",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "LANG",
        "LC_ALL",
        "NUMBER_OF_PROCESSORS",
        "OS",
        "PATH",
        "PATHEXT",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_IDENTIFIER",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "COMMONPROGRAMFILES(X86)",
        "ROCR_VISIBLE_DEVICES",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "WINDIR",
    }
)

# Relative subdirectory under cache_root for each redirected env var.
WORKER_CACHE_ENV_VARS: dict[str, str] = {
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "TRITON_CACHE_DIR": "triton",
    "TRITON_HOME": "triton",
    "TORCH_HOME": "torch",
    "TORCH_EXTENSIONS_DIR": "torch/extensions",
    "HF_HOME": "hf",
    "HUGGINGFACE_HUB_CACHE": "hf/hub",
    "TRANSFORMERS_CACHE": "hf/transformers",
    "CUDA_CACHE_PATH": "cuda",
    "XDG_CACHE_HOME": "xdg/cache",
    "XDG_CONFIG_HOME": "xdg/config",
    "XDG_DATA_HOME": "xdg/data",
    "PYTHONPYCACHEPREFIX": "pycache",
    "MPLCONFIGDIR": "mpl",
    "HOME": "home",
    "USERPROFILE": "home",
    "LOCALAPPDATA": "home/appdata/local",
    "APPDATA": "home/appdata/roaming",
}

_LTX_RELEASE_FILES: dict[str, tuple[str, ...]] = {
    "ltx-v1.2": (
        "shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors",
        "shared/ltx-2.5-22b-distilled/ltx-vae.safetensors",
        "shared/ltx-2.5-22b-distilled/ltx-prompt.safetensors",
        "ltx-v1.2-lora.safetensors",
    ),
    "ltx-v1.1": (
        "shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors",
        "shared/ltx-2.5-22b-distilled/ltx-vae.safetensors",
        "shared/ltx-2.5-22b-distilled/ltx-prompt.safetensors",
        "ltx-v1.1-lora.safetensors",
    ),
    "ltx-v1": (
        "ltx-transformer.safetensors",
        "ltx-vae.safetensors",
        "ltx-prompt.safetensors",
    ),
}


def _canonical_path(path: str | Path) -> str:
    try:
        resolved = Path(path).resolve(strict=False)
    except OSError:
        resolved = Path(os.path.abspath(str(path)))
    return os.path.normcase(os.path.abspath(str(resolved)))


def is_path_within(candidate: str | Path, root: str | Path) -> bool:
    """Return True when ``candidate`` equals or lies inside ``root``."""
    cand = _canonical_path(candidate)
    base = _canonical_path(root)
    try:
        return os.path.commonpath([cand, base]) == base
    except ValueError:
        return False


def assert_writable_path_allowed(
    path: str | Path,
    *,
    label: str,
    weights_root: str | Path | None = None,
    forbidden_roots: Sequence[str | Path] = DEFAULT_FORBIDDEN_WRITE_ROOTS,
) -> Path:
    resolved = Path(path).resolve(strict=False)
    blocked: list[tuple[str, str | Path]] = [("forbidden root", root) for root in forbidden_roots]
    if weights_root is not None:
        blocked.append(("read-only weights root", weights_root))
    for reason, root in blocked:
        if is_path_within(resolved, root) or is_path_within(root, resolved):
            raise LtxWorkerError(
                f"{label} ({resolved}) must not reside inside or enclose {reason} ({root})",
                code=LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN,
                details={"label": label, "path": str(resolved), "blocked_root": str(root)},
            )
    return resolved


def _verify_writable_dir(directory: Path, *, label: str) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd, probe_name = tempfile.mkstemp(prefix=".nirmal_probe_", dir=str(directory))
        try:
            os.close(fd)
        finally:
            Path(probe_name).unlink(missing_ok=True)
    except OSError as exc:
        raise LtxWorkerError(
            f"{label} ({directory}) is not writable: {exc}",
            code=LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN,
            details={"label": label, "path": str(directory)},
        ) from exc


def resolve_kukkiri_weights_dir(weights_root: str | Path, version: str) -> Path:
    """Resolve the ``weights_dir`` expected by ``kukkiri.ltx.LtxRestorer``.

    Matches ``kukkiri.weights.place()`` semantics: shared component paths step
    up to ``parent`` when ``weights_dir.name == version``, while version-local
    LoRA files resolve directly under ``weights_dir``. Passing the root
    directory directly would break LoRA lookup when weights live under
    ``<weights_root>/<version>/``.
    """
    root = Path(weights_root)
    if root.name == version:
        return root
    candidates = restoration_artifact_candidates(root, version)
    return next((candidate for candidate in candidates if candidate.is_dir()), root)


def check_ltx_weights_present(
    weights_dir: str | Path,
    version: str,
    *,
    adapter_path: str | Path | None = None,
) -> tuple[bool, list[str]]:
    """Read-only check for required LTX weights matching Kukkiri's layout."""
    relatives = _LTX_RELEASE_FILES.get(version)
    if relatives is None:
        return False, [f"unsupported weights version: {version}"]
    base = resolve_kukkiri_weights_dir(weights_dir, version)
    if not base.is_dir():
        return False, [str(base)]
    missing: list[str] = []
    for rel in relatives:
        is_lora = rel.endswith("-lora.safetensors")
        if is_lora and adapter_path is not None:
            candidates = (Path(adapter_path),)
        elif rel.startswith("shared/") and base.name == version:
            candidates = restoration_artifact_candidates(base.parent, rel)
        else:
            candidates = restoration_artifact_candidates(base, rel)
        if not any(candidate.is_file() for candidate in candidates):
            missing.append(str(candidates[0]))
    return len(missing) == 0, missing


def build_worker_env(
    work_dir: str | Path,
    cache_root: str | Path,
    weights_root: str | Path,
    *,
    base_env: Mapping[str, str] | None = None,
    forbidden_roots: Sequence[str | Path] = DEFAULT_FORBIDDEN_WRITE_ROOTS,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build an isolated subprocess environment pointing caches to Nirmal dirs."""
    resolved_work = assert_writable_path_allowed(
        work_dir, label="work_dir", weights_root=weights_root, forbidden_roots=forbidden_roots
    )
    resolved_cache = assert_writable_path_allowed(
        cache_root, label="cache_root", weights_root=weights_root, forbidden_roots=forbidden_roots
    )
    _verify_writable_dir(resolved_work, label="work_dir")
    _verify_writable_dir(resolved_cache, label="cache_root")

    source_env = os.environ if base_env is None else base_env
    env: dict[str, str] = {}
    for key, value in source_env.items():
        upper = key.upper()
        if upper in WORKER_ENV_ALLOWLIST or upper.startswith("CUDA_PATH_"):
            env[key] = value

    # os.add_dll_directory is process-local, so keep the discovered runtime
    # directories in the worker's PATH as well. TEMP/TMP below remain the short,
    # request-local paths already owned by Nirmal.
    from nirmal.core.gpu_preflight import cuda_dll_directories, register_cuda_dll_directories

    register_cuda_dll_directories()
    dll_dirs = list(cuda_dll_directories())
    if dll_dirs:
        path_value = env.get("PATH", "")
        path_entries = [entry for entry in path_value.split(os.pathsep) if entry]
        known = {os.path.normcase(os.path.abspath(entry)) for entry in path_entries}
        prefix = []
        for entry in dll_dirs:
            key = os.path.normcase(os.path.abspath(entry))
            if key not in known:
                known.add(key)
                prefix.append(entry)
        if prefix:
            env["PATH"] = os.pathsep.join((*prefix, *path_entries))

    # Redirect every compilation, cache, home, and temp path to Nirmal-owned dirs.
    for var_name, subdir in WORKER_CACHE_ENV_VARS.items():
        target = resolved_cache / subdir
        assert_writable_path_allowed(
            target, label=var_name, weights_root=weights_root, forbidden_roots=forbidden_roots
        )
        target.mkdir(parents=True, exist_ok=True)
        env[var_name] = str(target)

    # Keep the per-request scratch dir distinct from persistent compile caches.
    req_tmp = resolved_work / "tmp"
    req_tmp.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = str(req_tmp)
    env["TMP"] = str(req_tmp)
    env["TMPDIR"] = str(req_tmp)

    # Disable writes into site-packages / user-site / network model hubs.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["KUKKIRI_WEIGHTS_ROOT"] = str(Path(weights_root).resolve(strict=False))

    if extra_env:
        protected = {name.upper() for name in WORKER_CACHE_ENV_VARS} | {
            "HF_HUB_OFFLINE",
            "KUKKIRI_WEIGHTS",
            "KUKKIRI_WEIGHTS_ROOT",
            "PYTHONDONTWRITEBYTECODE",
            "PYTHONNOUSERSITE",
            "PYTHONPYCACHEPREFIX",
            "PYTHONUNBUFFERED",
            "TEMP",
            "TMP",
            "TMPDIR",
            "TRANSFORMERS_OFFLINE",
        }
        for key, value in extra_env.items():
            if key.upper() in protected:
                raise LtxWorkerError(
                    f"extra_env may not override protected variable {key!r}",
                    code=LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN,
                    details={"variable": key},
                )
            env[key] = value

    return env
