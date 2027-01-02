"""Model Hub: local runtime resolution, unified catalog, pinned downloads, Kukkiri adoption, LoRAs.

Everything here is local and offline-first:

* Discovery is read-only. External trees (Kukkiri) are never written.
* A model is ``verified`` only when its bytes match a registry pin (size and
  SHA-256) through the same gates the executor uses; ``ready`` additionally
  requires the stage runtime the executor needs on this machine.
* Downloads use pinned HTTPS URLs only, stream into a private staging file,
  are SHA-256 checked, and take their final name atomically.
* External Kukkiri roots and interpreters are used for execution only after an
  explicit adoption (``POST /api/v1/models/import-kukkiri``) or environment
  configuration, so a fresh install never silently runs a foreign runtime.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import importlib
import inspect
import json
import logging
import os
import re
import shutil
import stat
import struct
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nirmal.model_paths import default_models_root
from nirmal.core.paths import is_safe_local_path
from nirmal.models.downloader import _https_only_opener, _require_https

logger = logging.getLogger(__name__)

CORE_ROOT = Path(__file__).resolve().parents[2]


DEFAULT_MODELS_ROOT = default_models_root()
MANIFEST_NAME = "model-hub.json"
DOCUMENTED_KUKKIRI_MODELS_ROOT = Path("F:/kukkiri/models")
RESTORATION_MODEL_ID = "kiyo-ltx-v1.2"
KIYO_V4_MODEL_ID = "kiyo-v4"
RESTORATION_WEIGHTS_VERSION = "ltx-v1.2"
SUBTITLE_CHECKPOINT = "faster-whisper-small"
SUBTITLE_CHECKPOINTS = (
    "faster-whisper-tiny",
    "faster-whisper-base",
    "faster-whisper-small",
    "faster-whisper-medium",
    "faster-whisper-large-v3-turbo",
)
CATEGORIES = ("restoration", "detector", "upscale", "subtitle", "lora")
DOWNLOAD_STATES = ("idle", "downloading", "verifying", "completed", "failed", "cancelled")
_REASON_CODE = re.compile(r"[a-z0-9_.-]{1,80}")
_HF_REPOSITORY = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*)$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_TRANSFER_CHUNK = 1024 * 1024
_MAX_LORA_BYTES = 32 * 1024**3
_MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024
_ABANDONED_STAGING_SECONDS = 15 * 60
_REPARSE_FLAG = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_PINNED_CATALOG_IDS = frozenset({"rfdetr-seg-medium", KIYO_V4_MODEL_ID, "flashvsr-plus", "seedvr2-3b"})
_CATALOG_PIN_CACHE: dict[tuple[Any, ...], bool] = {}
_CATALOG_PIN_CACHE_LOCK = threading.Lock()
# Subtitle engine reason codes produced before checkpoint bytes are verified.
_SUBTITLE_ARTIFACT_REASONS = frozenset({
    "model_missing",
    "artifact_directory_unreadable",
    "unmanifested_artifact",
    "revision_marker_missing",
    "revision_marker_unreadable",
    "revision_mismatch",
    "artifact_missing",
    "artifact_changed",
    "artifact_unreadable",
    "artifact_hash_mismatch",
    "invalid_model_root",
    "unknown_checkpoint",
    "unsupported_device",
    "engine_not_installed",
    "subtitle_engine_unavailable",
})


class ModelHubError(Exception):
    """Client-facing hub failure rendered in the API error envelope."""

    def __init__(self, status: int, code: str, message: str, *, details: dict[str, Any] | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = dict(details or {})
        self.retryable = retryable


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _safe_code(value: Any, default: str) -> str:
    return value if isinstance(value, str) and _REASON_CODE.fullmatch(value) else default


def autodiscovery_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether Nirmal's own ``<core>/models`` tree is used without configuration.

    Set ``NIRMAL_MODEL_AUTODISCOVERY=0`` for hermetic runs that must only see
    explicitly configured roots.
    """
    env = os.environ if environ is None else environ
    return env.get("NIRMAL_MODEL_AUTODISCOVERY", "1").strip().casefold() not in {"0", "false", "no", "off"}


def _env_paths(env: Mapping[str, str], name: str) -> list[Path]:
    return [Path(part) for part in env.get(name, "").split(os.pathsep) if part.strip()]


def _unique_dirs(paths: Sequence[Path]) -> list[Path]:
    seen: set[str] = set()
    result: list[Path] = []
    for path in paths:
        try:
            key = os.path.normcase(str(path.resolve(strict=False)))
        except OSError:
            key = os.path.normcase(str(path))
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def _is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _has_reparse_component(path: Path) -> bool:
    current = path
    while True:
        if os.path.lexists(current):
            try:
                metadata = os.lstat(current)
            except OSError:
                return True
            if stat.S_ISLNK(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & _REPARSE_FLAG:
                return True
        parent = current.parent
        if parent == current:
            return False
        current = parent


def _regular_file_size(path: Path) -> int | None:
    try:
        metadata = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(metadata.st_mode) or bool(getattr(metadata, "st_file_attributes", 0) & _REPARSE_FLAG):
        return None
    return int(metadata.st_size)


def _absolute_local(value: str) -> bool:
    return is_safe_local_path(value) and ".." not in re.split(r"[\\/]", value)


def _sha256_file(path: Path, cancel_event: threading.Event | None = None) -> str:
    digest = hashlib.sha256()
    before = os.lstat(path)
    if not stat.S_ISREG(before.st_mode) or bool(getattr(before, "st_file_attributes", 0) & _REPARSE_FLAG):
        raise OSError(f"Not a regular local file: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or not _same_file_stamp(before, opened):
            raise OSError(f"File changed while opening: {path}")
        with os.fdopen(descriptor, "rb", closefd=True) as stream:
            descriptor = -1
            for block in iter(lambda: stream.read(_TRANSFER_CHUNK), b""):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("hashing cancelled")
                digest.update(block)
            after = os.fstat(stream.fileno())
        path_after = os.lstat(path)
        if (
            not stat.S_ISREG(after.st_mode)
            or not stat.S_ISREG(path_after.st_mode)
            or bool(getattr(path_after, "st_file_attributes", 0) & _REPARSE_FLAG)
            or not _same_file_stamp(opened, after)
            or not _same_file_stamp(after, path_after)
        ):
            raise OSError(f"File changed while hashing: {path}")
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    return digest.hexdigest()


def _same_file_stamp(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_dev == right.st_dev
        and left.st_ino == right.st_ino
        and left.st_size == right.st_size
        and left.st_mtime_ns == right.st_mtime_ns
    )


def _catalog_artifacts(model: Any) -> tuple[Any, ...]:
    """Return the files that make each fast-catalog model actually usable."""
    artifacts = tuple(model.artifacts)
    if model.model_id == "rfdetr-seg-medium":
        return tuple(artifact for artifact in artifacts if artifact.name in {"detector.safetensors", "detector.json"})
    if model.model_id == KIYO_V4_MODEL_ID:
        return tuple(artifact for artifact in artifacts if artifact.name in {"restorer.safetensors", "detector.safetensors", "detector.json"})
    return artifacts


def _cached_registry_pin_matches(path: Path, artifact: Any) -> bool:
    """Check a pinned file once per path and stable file metadata.

    Large diffusion checkpoints are only rehashed when their size or timestamp
    changes, keeping subsequent Model Hub catalog reads independent of weight
    file size.
    """
    expected_bytes = getattr(artifact, "expected_bytes", None)
    expected_sha256 = str(getattr(artifact, "sha256", "") or "").lower()
    if type(expected_bytes) is not int or expected_bytes <= 0 or not _SHA256.fullmatch(expected_sha256):
        return False
    try:
        metadata = path.stat()
        if not path.is_file() or metadata.st_size != expected_bytes:
            return False
        normalized_path = os.path.normcase(str(path.resolve(strict=False)))
        key = (
            normalized_path,
            metadata.st_size,
            metadata.st_mtime_ns,
            getattr(metadata, "st_ctime_ns", None),
            getattr(metadata, "st_ino", None),
            expected_bytes,
            expected_sha256,
        )
    except OSError:
        return False
    with _CATALOG_PIN_CACHE_LOCK:
        cached = _CATALOG_PIN_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        actual_sha256 = _sha256_file(path)
    except OSError:
        return False
    matched = hmac.compare_digest(actual_sha256.lower(), expected_sha256)
    with _CATALOG_PIN_CACHE_LOCK:
        _CATALOG_PIN_CACHE[key] = matched
        if len(_CATALOG_PIN_CACHE) > 4096:
            _CATALOG_PIN_CACHE.pop(next(iter(_CATALOG_PIN_CACHE)))
    return matched


def _remove_abandoned_staging(root: Path) -> None:
    """Delete staging folders left by a core that was killed mid-download."""
    from nirmal.models.downloader import STAGING_PREFIX

    # Exactly the names the downloader creates; ".remove" is an interrupted cleanup.
    ours = re.compile(re.escape(STAGING_PREFIX) + r"[0-9a-f]{16}(\.remove)?")
    cutoff = time.time() - _ABANDONED_STAGING_SECONDS
    with contextlib.suppress(OSError):
        for folder in root.glob(f"{STAGING_PREFIX}*"):
            with contextlib.suppress(OSError):
                if not ours.fullmatch(folder.name) or not folder.is_dir() or _has_reparse_component(folder):
                    continue
                entries = list(folder.iterdir())
                if not all(
                    re.fullmatch(r"\d{3}-.+\.part", entry.name) and entry.is_file() and not _has_reparse_component(entry)
                    for entry in entries
                ):
                    continue
                timestamps: list[float] = []
                for entry in (folder, *entries):
                    try:
                        timestamps.append(entry.stat().st_mtime)
                    except OSError:
                        timestamps.clear()
                        break
                if not timestamps or max(timestamps) >= cutoff:
                    continue
                # Windows refuses to rename a folder while a writer holds a file in it.
                doomed = folder if folder.name.endswith(".remove") else folder.with_name(f"{folder.name}.remove")
                if doomed != folder:
                    os.rename(folder, doomed)
                shutil.rmtree(doomed, ignore_errors=True)


def _file_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve(strict=False)))


def _file_stamp(path: Path) -> list[int] | None:
    """What must stay unchanged for an earlier hash to still describe ``path``."""
    try:
        metadata = path.stat()
    except OSError:
        return None
    return [metadata.st_size, metadata.st_mtime_ns, metadata.st_ino]


# ---------------------------------------------------------------------------
# Durable local manifest (adopted roots, interpreter, registered LoRAs)
# ---------------------------------------------------------------------------


class LocalModelManifest:
    """Small JSON manifest stored beside the job database.

    ``path=None`` keeps the manifest in memory (used by module-level probes).
    Writes are atomic (temp file + ``os.replace``).
    """

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {
            "version": 1,
            "adopted_roots": [],
            "ltx_worker_python": None,
            "loras": [],
            "non_commercial_accepted": False,
            "verified_files": {},
            "pending_downloads": [],
        }
        self._load()

    @property
    def path(self) -> Path | None:
        return self._path

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Model hub manifest is unreadable; starting with an empty manifest.")
            return
        if not isinstance(raw, dict):
            return
        raw_roots = raw.get("adopted_roots")
        roots = [str(item) for item in raw_roots if isinstance(item, str)] if isinstance(raw_roots, list) else []
        raw_loras = raw.get("loras")
        loras = [item for item in raw_loras if isinstance(item, dict)] if isinstance(raw_loras, list) else []
        python = raw.get("ltx_worker_python")
        verified_files = raw.get("verified_files")
        pending = raw.get("pending_downloads")
        self._data = {
            "version": 1,
            "adopted_roots": roots,
            "ltx_worker_python": python if isinstance(python, str) else None,
            "loras": loras,
            "non_commercial_accepted": raw.get("non_commercial_accepted") is True,
            "verified_files": dict(verified_files) if isinstance(verified_files, dict) else {},
            "pending_downloads": [item for item in pending if isinstance(item, str)] if isinstance(pending, list) else [],
        }

    def pending_downloads(self) -> list[str]:
        with self._lock:
            return list(self._data["pending_downloads"])

    def set_pending_download(self, model_id: str, pending: bool) -> None:
        with self._lock:
            others = [item for item in self._data["pending_downloads"] if item != model_id]
            updated = [*others, model_id] if pending else others
            if updated != self._data["pending_downloads"]:
                self._data["pending_downloads"] = updated
                self._save()

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_name(f".{self._path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                json.dump(self._data, stream, indent=2, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self._path)
        finally:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)

    def adopted_roots(self) -> list[Path]:
        with self._lock:
            return [Path(item) for item in self._data["adopted_roots"]]

    def ltx_worker_python(self) -> str | None:
        with self._lock:
            return self._data["ltx_worker_python"]

    def non_commercial_accepted(self) -> bool:
        with self._lock:
            return self._data["non_commercial_accepted"] is True

    def set_non_commercial_accepted(self, accepted: bool) -> bool:
        if not isinstance(accepted, bool):
            raise ValueError("non_commercial_accepted must be a boolean")
        with self._lock:
            self._data["non_commercial_accepted"] = accepted
            self._save()
            return accepted

    def record_verified(self, files: Sequence[tuple[Path, str, list[int] | None]]) -> None:
        """Remember SHA-256 results so multi-GB files are not rehashed per catalog read.

        Each stamp is taken before the file was hashed, so a file swapped meanwhile is not recorded.
        """
        with self._lock:
            for path, sha256, stamp in files:
                if stamp is not None and stamp == _file_stamp(path):
                    self._data["verified_files"][_file_key(path)] = [*stamp, sha256.lower()]
            self._save()

    def forget_verified(self, path: Path) -> None:
        with self._lock:
            if self._data["verified_files"].pop(_file_key(path), None) is not None:
                self._save()

    def is_verified(self, path: Path, sha256: str | None) -> bool:
        """True while ``path`` is unchanged since its bytes matched ``sha256``."""
        stamp = _file_stamp(path)
        if stamp is None or not sha256:
            return False
        with self._lock:
            entry = self._data["verified_files"].get(_file_key(path))
        return entry == [*stamp, str(sha256).lower()]

    def adopt(self, root: Path, interpreter: Path | None) -> None:
        with self._lock:
            roots = [item for item in self._data["adopted_roots"] if os.path.normcase(item) != os.path.normcase(str(root))]
            self._data["adopted_roots"] = [str(root), *roots]
            if interpreter is not None:
                self._data["ltx_worker_python"] = str(interpreter)
            self._save()

    def loras(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._data["loras"]]

    def upsert_lora(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            kept = [
                item for item in self._data["loras"]
                if item.get("lora_id") != record["lora_id"]
                and os.path.normcase(str(item.get("path", ""))) != os.path.normcase(record["path"])
            ]
            self._data["loras"] = [*kept, record]
            self._save()
            return dict(record)


# ---------------------------------------------------------------------------
# Runtime readiness (shared by capabilities, admission, and the executor)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RestorationStatus:
    ready: bool
    reason_code: str | None
    weights_root: str | None = None
    python_executable: str | None = None
    ltx_ready: bool = False
    detector_ready: bool = False
    adapter_path: str | None = None
    v4_ready: bool = False
    ltx_model_ready: bool = False


@dataclass(frozen=True)
class UpscaleStatus:
    model_id: str
    state: str
    available: bool
    reason_code: str
    reason: str
    weights_root: str | None = None


@dataclass(frozen=True)
class SubtitleStatus:
    available: bool
    reason_code: str | None
    model_root: str | None


class _TtlCache:
    def __init__(self, ttl_seconds: float) -> None:
        self._ttl = ttl_seconds
        self._values: dict[Any, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: Any, compute: Callable[[], Any]) -> Any:
        now = time.monotonic()
        with self._lock:
            hit = self._values.get(key)
            if hit is not None and hit[0] > now:
                return hit[1]
        value = compute()
        with self._lock:
            self._values[key] = (time.monotonic() + self._ttl, value)
        return value

    def clear(self) -> None:
        with self._lock:
            self._values.clear()


class LocalRuntime:
    """Resolve local model roots and stage runtimes, with short TTL caches.

    Root precedence (first match wins for execution):

    * restoration/detector: ``KUKKIRI_WEIGHTS_ROOT``, ``NIRMAL_WEIGHTS_ROOTS``,
      adopted roots, then ``<core>/models/restoration`` (autodiscovery).
    * upscale: ``NIRMAL_UPSCALE_MODEL_ROOT``, the restoration roots, then
      ``<core>/models/upscale`` (autodiscovery).
    * subtitles: ``NIRMAL_SUBTITLE_MODEL_ROOT`` or the engine default
      ``<core>/models/subtitles``.
    * LTX interpreter: ``NIRMAL_LTX_WORKER_PYTHON``, then the interpreter
      recorded by an explicit Kukkiri adoption.
    """

    def __init__(
        self,
        manifest: LocalModelManifest | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        models_root: Path = DEFAULT_MODELS_ROOT,
        cache_seconds: float = 30.0,
    ) -> None:
        self.manifest = manifest or LocalModelManifest(None)
        self._environ = environ
        self.models_root = models_root
        self._cache = _TtlCache(cache_seconds)

    @property
    def env(self) -> Mapping[str, str]:
        return os.environ if self._environ is None else self._environ

    def invalidate(self) -> None:
        self._cache.clear()

    # -- roots -------------------------------------------------------------

    def configured_weight_roots(self) -> list[Path]:
        env = self.env
        roots: list[Path] = []
        if env.get("KUKKIRI_WEIGHTS_ROOT"):
            roots.append(Path(env["KUKKIRI_WEIGHTS_ROOT"]))
        roots.extend(_env_paths(env, "NIRMAL_WEIGHTS_ROOTS"))
        return roots

    def restoration_roots(self) -> list[Path]:
        configured = self.configured_weight_roots()
        roots: list[Path] = []
        for root in configured:
            roots.append(root)
            roots.append(root / "restoration")
        for adopted in self.manifest.adopted_roots():
            roots.extend((adopted, adopted / "restoration"))
        roots.extend(_env_paths(self.env, "NIRMAL_RESTORATION_MODEL_ROOT"))
        if autodiscovery_enabled(self.env):
            roots.append(self.models_root / "restoration")
        return [root for root in _unique_dirs(roots) if _is_dir(root)]

    def restoration_download_root(self) -> Path:
        configured = _env_paths(self.env, "NIRMAL_RESTORATION_MODEL_ROOT")
        return configured[0] if configured else self.models_root / "restoration"

    def upscale_roots(self) -> list[Path]:
        env = self.env
        explicit_upscale = bool(env.get("NIRMAL_UPSCALE_MODEL_ROOT", "").strip())
        roots: list[Path] = [*_env_paths(env, "NIRMAL_UPSCALE_MODEL_ROOT")]
        for root in self.configured_weight_roots():
            roots.append(root)
            roots.append(root / "upscale")
        for adopted in self.manifest.adopted_roots():
            roots.extend((adopted, adopted / "upscale"))
        for root in tuple(roots):
            if root.name.casefold() == "restoration":
                roots.append(root.parent / "upscale")
        if autodiscovery_enabled(env) and not explicit_upscale:
            roots.append(self.models_root / "upscale")
        return [root for root in _unique_dirs(roots) if _is_dir(root)]

    def upscale_download_root(self) -> Path:
        configured = _env_paths(self.env, "NIRMAL_UPSCALE_MODEL_ROOT")
        return configured[0] if configured else self.models_root / "upscale"

    def lora_roots(self) -> list[Path]:
        roots: list[Path] = []
        for root in self.configured_weight_roots():
            roots.append(root / "lora")
        for adopted in self.manifest.adopted_roots():
            roots.extend((adopted / "lora", adopted / "restoration" / "lora"))
        if autodiscovery_enabled(self.env):
            roots.append(self.models_root / "lora")
        return [root for root in _unique_dirs(roots) if _is_dir(root)]

    def subtitle_model_root(self) -> Path | None:
        configured = _env_paths(self.env, "NIRMAL_SUBTITLE_MODEL_ROOT")
        if configured:
            return configured[0]
        candidates: list[Path] = list(configured)
        for root in self.configured_weight_roots():
            candidates.append(root / "subtitles")
        for root in _env_paths(self.env, "NIRMAL_RESTORATION_MODEL_ROOT"):
            candidates.append(root / "subtitles")
        for root in self.manifest.adopted_roots():
            candidates.extend((root / "subtitles", root / "restoration" / "subtitles"))
        if autodiscovery_enabled(self.env):
            candidates.append(self.models_root / "subtitles")
        return next((root for root in _unique_dirs(candidates) if _is_dir(root)), None)

    def subtitle_model_roots(self) -> list[Path]:
        configured = _env_paths(self.env, "NIRMAL_SUBTITLE_MODEL_ROOT")
        if configured:
            return _unique_dirs(configured)
        candidates: list[Path] = []
        for root in self.configured_weight_roots():
            candidates.extend((root / "subtitles", root / "restoration" / "subtitles"))
        for root in _env_paths(self.env, "NIRMAL_RESTORATION_MODEL_ROOT"):
            candidates.append(root / "subtitles")
        for adopted in self.manifest.adopted_roots():
            candidates.extend((adopted / "subtitles", adopted / "restoration" / "subtitles"))
        if autodiscovery_enabled(self.env):
            candidates.append(self.models_root / "subtitles")
        return _unique_dirs(candidates)

    def subtitle_download_root(self) -> Path:
        configured = _env_paths(self.env, "NIRMAL_SUBTITLE_MODEL_ROOT")
        return configured[0] if configured else self.models_root / "subtitles"

    def explicit_subtitle_model_roots(self) -> list[Path]:
        return _env_paths(self.env, "NIRMAL_SUBTITLE_MODEL_ROOT")

    def ltx_python(self) -> str | None:
        configured = self.env.get("NIRMAL_LTX_WORKER_PYTHON")
        if configured and Path(configured).expanduser().is_file():
            return str(Path(configured).expanduser())
        adopted = self.manifest.ltx_worker_python()
        if adopted and Path(adopted).is_file():
            return adopted
        local_app_data = self.env.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            managed = Path(local_app_data) / "Nirmal Studio" / "ltx-worker" / "Scripts" / "python.exe"
            if managed.is_file():
                return str(managed)
        kukkiri = Path(r"F:\kukkiri\python.exe")
        if kukkiri.is_file():
            return str(kukkiri)
        return None

    def display_roots(self) -> list[Path]:
        """Every root the catalog inspects read-only, including the documented Kukkiri tree."""
        roots = [*self.restoration_roots(), *self.upscale_roots()]
        if _is_dir(DOCUMENTED_KUKKIRI_MODELS_ROOT):
            roots.append(DOCUMENTED_KUKKIRI_MODELS_ROOT)
        return [root for root in _unique_dirs(roots) if _is_dir(root)]

    # -- restoration -------------------------------------------------------

    def ltx_client(self, weights_root: str | Path, python_executable: str) -> Any:
        from nirmal.engines.ltx_worker import LtxWorkerClient, LtxWorkerConfig

        return LtxWorkerClient(
            LtxWorkerConfig(
                enabled=True,
                python_executable=python_executable,
                weights_root=str(weights_root),
                weights_version=RESTORATION_WEIGHTS_VERSION,
            )
        )

    def restoration_status(self, settings: Mapping[str, Any] | None = None) -> RestorationStatus:
        aggregate = settings is None
        settings = dict(settings or {})
        model_id = "__any_restoration__" if aggregate else settings.get("model_id", RESTORATION_MODEL_ID)
        raw_loras = settings.get("lora_paths") or []
        loras = [str(item) for item in raw_loras] if isinstance(raw_loras, list) else []
        python = self.ltx_python() if model_id in {RESTORATION_MODEL_ID, "__any_restoration__"} else None
        roots = self.restoration_roots()
        key = ("restoration", model_id, tuple(loras), python, tuple(str(root) for root in roots))
        return self._cache.get(key, lambda: self._restoration_status(model_id, loras, python, roots))

    def _restoration_status(self, model_id: Any, loras: list[str], python: str | None, roots: list[Path]) -> RestorationStatus:
        if model_id == "__any_restoration__":
            ltx = self._restoration_status(RESTORATION_MODEL_ID, loras, python, roots)
            v4 = self._restoration_status(KIYO_V4_MODEL_ID, [], None, roots)
            selected = ltx if ltx.ready else v4
            return RestorationStatus(
                ready=bool(ltx.ready or v4.ready),
                reason_code=None if ltx.ready or v4.ready else (ltx.reason_code or v4.reason_code),
                weights_root=selected.weights_root,
                python_executable=ltx.python_executable if ltx.ready else None,
                ltx_ready=ltx.ltx_ready,
                detector_ready=selected.detector_ready,
                adapter_path=ltx.adapter_path if ltx.ready else None,
                v4_ready=v4.ready,
                ltx_model_ready=ltx.ready,
            )
        if model_id == KIYO_V4_MODEL_ID:
            return self._kiyo_v4_status(loras, roots)
        if model_id != RESTORATION_MODEL_ID:
            return RestorationStatus(False, "model_unsupported")
        if len(loras) > 1:
            return RestorationStatus(False, "lora_stacking_unsupported")
        if not python:
            return RestorationStatus(False, "worker_disabled")
        if not roots:
            return RestorationStatus(False, "weights_root_unconfigured", python_executable=python)
        adapter = loras[0] if loras else None
        reasons: list[str] = []
        ltx_seen = False
        for root in roots:
            try:
                availability = self.ltx_client(root, python).check_availability(adapter_path=adapter, probe_runtime=False)
            except Exception:  # noqa: BLE001 - readiness fails closed with a safe code
                reasons.append("restoration_engine_unavailable")
                continue
            if not availability.available:
                reasons.append(_safe_code(availability.code, "restoration_engine_unavailable"))
                continue
            ltx_seen = True
            detector_reason = detector_reason_for_root(root)
            if detector_reason is not None:
                reasons.append(detector_reason)
                continue
            return RestorationStatus(True, None, str(root), python, True, True, adapter, False, True)
        return RestorationStatus(False, reasons[0] if reasons else "weights_unavailable", None, python, ltx_seen, False, adapter)

    @staticmethod
    def _kiyo_v4_status(loras: list[str], roots: list[Path]) -> RestorationStatus:
        if loras:
            return RestorationStatus(False, "lora_unsupported")
        if not roots:
            return RestorationStatus(False, "weights_root_unconfigured")
        try:
            engine = importlib.import_module("nirmal.engines.kiyo_v4_engine")
        except ImportError:
            return RestorationStatus(False, "restoration_engine_not_installed")
        checker = getattr(engine, "check_kiyo_v4_availability", None)
        if not callable(checker):
            return RestorationStatus(False, "restoration_engine_unavailable")

        reasons: list[str] = []
        for root in roots:
            detector_reason = detector_reason_for_root(root)
            if detector_reason is not None:
                reasons.append(detector_reason)
                continue
            try:
                availability = checker(root)
            except Exception:  # noqa: BLE001 - optional engine probe fails closed
                reasons.append("restoration_engine_unavailable")
                continue
            if not bool(getattr(availability, "available", False)):
                code = getattr(availability, "reason_code", None) or getattr(availability, "code", None)
                reasons.append(_safe_code(code, "restoration_engine_unavailable"))
                continue
            return RestorationStatus(True, None, str(root), None, False, True, None, True)
        return RestorationStatus(False, reasons[0] if reasons else "weights_unavailable")

    # -- upscale -----------------------------------------------------------

    def upscale_status(self, model_id: str) -> UpscaleStatus:
        roots = self.upscale_roots()
        key = ("upscale", model_id, tuple(str(root) for root in roots))
        return self._cache.get(key, lambda: self._upscale_status(model_id, roots))

    def _upscale_status(self, model_id: str, roots: list[Path]) -> UpscaleStatus:
        try:
            package = importlib.import_module("nirmal.upscale")
        except ImportError:
            return UpscaleStatus(model_id, "dependency_missing", False, "engine_not_installed", "The upscale package is unavailable.")
        statuses: list[tuple[Any, Path | None]] = []
        try:
            for root in roots:
                statuses.append((package.engine_status(model_id, weights_root=root), root))
            if not statuses:
                statuses.append((package.engine_status(model_id), None))
        except Exception:  # noqa: BLE001 - readiness fails closed
            return UpscaleStatus(model_id, "unknown", False, "engine_status_failed", "The upscale engine status probe failed.")

        def pick() -> tuple[Any, Path | None]:
            for status, root in statuses:
                if bool(getattr(status, "available", False)):
                    return status, root
            for status, root in statuses:
                if str(getattr(status, "state", "missing")) != "missing":
                    return status, root
            return statuses[0]

        status, root = pick()
        state = str(getattr(getattr(status, "state", "unknown"), "value", getattr(status, "state", "unknown")))
        available = bool(getattr(status, "available", False)) and state == "available"
        return UpscaleStatus(
            model_id,
            state,
            available,
            _safe_code(getattr(status, "reason_code", None), state if _REASON_CODE.fullmatch(state) else "unknown"),
            str(getattr(status, "reason", "")),
            str(root) if available and root is not None else (str(root) if root is not None else None),
        )

    def upscale_models(self) -> list[Any]:
        try:
            return list(importlib.import_module("nirmal.upscale").list_models())
        except Exception:  # noqa: BLE001
            return []

    def verified_upscale_models(self) -> list[str]:
        return [model.model_id for model in self.upscale_models() if self.upscale_status(model.model_id).available]

    # -- subtitles ---------------------------------------------------------

    def subtitle_status(self, checkpoint: str = SUBTITLE_CHECKPOINT, device: str = "auto") -> SubtitleStatus:
        roots = _env_paths(self.env, "NIRMAL_SUBTITLE_MODEL_ROOT")
        key = ("subtitle", checkpoint, device, tuple(str(root) for root in roots) if roots else None)
        return self._cache.get(key, lambda: self._subtitle_status(checkpoint, device, roots or None))

    @staticmethod
    def _subtitle_status(checkpoint: str, device: str, roots: Sequence[Path] | None) -> SubtitleStatus:
        try:
            engine = importlib.import_module("nirmal.subtitles.engine")
        except ImportError:
            return SubtitleStatus(False, "engine_not_installed", str(roots[0]) if roots else None)
        kwargs: dict[str, Any] = {"checkpoint": checkpoint, "device": device}
        if roots:
            kwargs["model_root"] = tuple(roots)
        try:
            if "use_cache" in inspect.signature(engine.engine_status).parameters:
                kwargs["use_cache"] = True
        except (TypeError, ValueError):
            pass
        try:
            status = engine.engine_status(**kwargs)
        except Exception:  # noqa: BLE001
            return SubtitleStatus(False, "subtitle_engine_unavailable", str(roots[0]) if roots else None)
        model_path = getattr(status, "model_path", None)
        effective_root = str(Path(model_path).parent) if model_path is not None else (str(roots[0]) if roots else str(getattr(engine, "local_model_root", "")))
        if bool(getattr(status, "available", False)):
            return SubtitleStatus(True, None, effective_root)
        return SubtitleStatus(False, _safe_code(getattr(status, "reason_code", None), "subtitle_engine_unavailable"), effective_root)

    # -- aggregate ---------------------------------------------------------

    def video_ready(self) -> bool:
        """True when at least one verified video model has its runtime on this machine."""
        try:
            return bool(self.verified_upscale_models()) or self.restoration_status().ready
        except Exception:  # noqa: BLE001 - readiness is fail-closed
            return False


def detector_reason_for_root(root: str | Path) -> str | None:
    """``None`` when the registry-licensed RF-DETR detector verifies under ``root``."""
    try:
        from nirmal.scanner.detector import DetectorGateError, inspect_rfdetr_artifact
    except ImportError:
        return "detector_runtime_missing"
    try:
        inspect_rfdetr_artifact(root)
    except DetectorGateError as exc:
        text = str(exc).casefold()
        if "license" in text:
            return "detector_license_unverified"
        if "not found" in text:
            return "detector_missing"
        return "detector_unverified"
    except (OSError, RuntimeError, ValueError):
        return "detector_unverified"
    return None


# ---------------------------------------------------------------------------
# Pinned downloads
# ---------------------------------------------------------------------------


def _default_opener(url: str, timeout: float) -> Any:
    _require_https(url, allow_redirects=False)
    import urllib.request

    request = urllib.request.Request(url, headers={"User-Agent": "nirmal-model-hub/1"})
    opener = _https_only_opener()
    return opener.open(request, timeout=timeout)


class _DownloadCancelled(Exception):
    pass


class _DownloadFailed(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class _DownloadRecord:
    model_id: str
    state: str = "idle"
    bytes_done: int = 0
    bytes_total: int | None = None
    reason_code: str | None = None
    reason: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    cancelled_by_user: bool = False

    def snapshot(self) -> dict[str, Any]:
        percent = None
        if self.bytes_total:
            percent = round(min(100.0, 100.0 * self.bytes_done / self.bytes_total), 2)
        return {
            "state": self.state,
            "bytes_done": self.bytes_done,
            "bytes_total": self.bytes_total,
            "percent": percent,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


@dataclass(frozen=True)
class DownloadTarget:
    model_id: str
    category: str
    supported: bool
    reason_code: str | None
    run: Callable[[_DownloadRecord], tuple[str, str]] | None = None


def download_pinned_file(
    url: str,
    destination: Path,
    *,
    expected_bytes: int,
    sha256: str,
    progress: Callable[[int, int | None], None] | None = None,
    cancel_event: threading.Event | None = None,
    opener: Callable[[str, float], Any] | None = None,
    timeout_seconds: float = 60.0,
) -> str:
    """Download one pinned artifact over HTTPS and publish it after SHA-256 verification.

    Returns ``"installed"`` or ``"already_installed"`` (when ``destination``
    already holds the exact pinned bytes). Never overwrites a different file.
    """
    try:
        _require_https(url, allow_redirects=False)
    except OSError as exc:
        raise _DownloadFailed("insecure_url", str(exc)) from exc
    if type(expected_bytes) is not int or expected_bytes <= 0 or not _SHA256.fullmatch(sha256 or ""):
        raise _DownloadFailed("pin_incomplete", "The artifact has no complete size and SHA-256 pin.")
    expected_digest = sha256.lower()
    if _has_reparse_component(destination):
        raise _DownloadFailed("reparse_point", "The destination path contains a symlink or reparse point.")
    if os.path.lexists(destination):
        if _regular_file_size(destination) == expected_bytes and _sha256_file(destination, cancel_event) == expected_digest:
            return "already_installed"
        raise _DownloadFailed("destination_exists", "A different file already exists at the destination.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        free_bytes = shutil.disk_usage(destination.parent).free
    except OSError as exc:
        raise _DownloadFailed("disk_space_unavailable", f"Could not check free space for the model root: {exc}") from exc
    if free_bytes < expected_bytes:
        raise _DownloadFailed(
            "insufficient_disk_space",
            f"The model download needs {expected_bytes} bytes, but the selected root has {free_bytes} bytes free.",
        )
    staging = destination.with_name(f".{destination.name}.download-{uuid.uuid4().hex}")
    response = (opener or _default_opener)(url, timeout_seconds)
    try:
        final_url = getattr(response, "geturl", lambda: url)()
        try:
            _require_https(str(final_url), allow_redirects=True)
        except OSError as exc:
            raise _DownloadFailed("insecure_redirect", str(exc)) from exc
        digest = hashlib.sha256()
        done = 0
        with staging.open("xb") as stream:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise _DownloadCancelled()
                chunk = response.read(_TRANSFER_CHUNK)
                if not chunk:
                    break
                done += len(chunk)
                if done > expected_bytes:
                    raise _DownloadFailed("size_mismatch", "The download exceeded the pinned byte count.")
                stream.write(chunk)
                digest.update(chunk)
                if progress is not None:
                    progress(done, expected_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        if done != expected_bytes:
            raise _DownloadFailed("size_mismatch", "The download does not match the pinned byte count.")
        if digest.hexdigest() != expected_digest:
            raise _DownloadFailed("hash_mismatch", "The download does not match the pinned SHA-256.")
        try:
            os.link(staging, destination)
        except FileExistsError as exc:
            raise _DownloadFailed("destination_exists", "A file appeared at the destination during download.") from exc
        return "installed"
    finally:
        with contextlib.suppress(Exception):
            response.close()
        with contextlib.suppress(OSError):
            staging.unlink(missing_ok=True)


def pinned_upscale_url(spec: Any) -> str | None:
    """Derive a pinned HTTPS URL from a fully pinned upscale registry record."""
    for attribute in ("download_url", "artifact_url"):
        explicit = getattr(spec, attribute, None)
        if isinstance(explicit, str):
            try:
                parts = urlsplit(explicit)
                port = parts.port
            except ValueError:
                continue
            if (
                parts.scheme == "https"
                and parts.hostname == "huggingface.co"
                and parts.username is None
                and parts.password is None
                and port in {None, 443}
                and not parts.query
                and not parts.fragment
            ):
                return explicit
    repository = getattr(spec, "source_repository", None)
    revision = getattr(spec, "pinned_revision", None)
    filename = getattr(spec, "artifact_filename", None)
    if not all(isinstance(value, str) and value for value in (repository, revision, filename)):
        return None
    match = _HF_REPOSITORY.match(repository.strip())
    segments = filename.replace("\\", "/").split("/")
    safe_segment = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    if (
        match is None
        or not _REVISION.fullmatch(revision)
        or not segments
        or any(not safe_segment.fullmatch(part) or part in {".", ".."} for part in segments)
        or "\\" in filename
    ):
        return None
    return f"https://huggingface.co/{match.group(1)}/resolve/{revision}/{'/'.join(segments)}"


class ModelDownloadManager:
    """Own background model downloads with progress, cancellation, and pinned verification."""

    def __init__(
        self,
        runtime: LocalRuntime,
        *,
        opener: Callable[[str, float], Any] | None = None,
        hf_token_provider: Callable[[], str | None] | None = None,
    ) -> None:
        self._runtime = runtime
        self._opener = opener
        self._hf_token_provider = hf_token_provider
        self._records: dict[str, _DownloadRecord] = {}
        self._lock = threading.Lock()
        self._closed = False

    def target(self, model_id: str) -> DownloadTarget | None:
        if model_id in SUBTITLE_CHECKPOINTS:
            return DownloadTarget(model_id, "subtitle", True, None, self._run_subtitle)
        spec = next((model for model in self._runtime.upscale_models() if model.model_id == model_id), None)
        if spec is not None:
            url = pinned_upscale_url(spec)
            expected_bytes = getattr(spec, "expected_bytes", None)
            licenses = (getattr(spec, "code_license", None), getattr(spec, "checkpoint_license", None))
            if (
                url is None
                or type(expected_bytes) is not int
                or expected_bytes <= 0
                or not _SHA256.fullmatch(str(getattr(spec, "sha256", "") or ""))
                or not all(isinstance(license_id, str) and license_id.strip() for license_id in licenses)
            ):
                return DownloadTarget(model_id, "upscale", False, "pin_incomplete")
            return DownloadTarget(model_id, "upscale", True, None, lambda record: self._run_upscale(spec, record))
        from nirmal.models.downloader import resolve_artifact_url

        from .registry import BY_ID, DETECTOR_IDS, SPECIALIST_BY_ID, artifact_license_is_verified

        model = BY_ID.get(model_id)
        if model is not None:
            has_complete_pins = bool(model.artifacts) and all(
                resolve_artifact_url(artifact) is not None
                and type(artifact.expected_bytes) is int
                and artifact.expected_bytes > 0
                and bool(_SHA256.fullmatch(artifact.sha256 or ""))
                and artifact_license_is_verified(artifact.license)
                for artifact in model.artifacts
            )
            category = "detector" if model_id in DETECTOR_IDS else "restoration"
            if not has_complete_pins:
                return DownloadTarget(model_id, category, False, "pin_incomplete")
            return DownloadTarget(model_id, category, True, None, lambda record: self._run_registry(model, record))
        specialist = SPECIALIST_BY_ID.get(model_id)
        if specialist is not None:
            has_complete_pins = bool(specialist.artifacts) and all(
                resolve_artifact_url(artifact) is not None
                and type(artifact.expected_bytes) is int
                and artifact.expected_bytes > 0
                and bool(_SHA256.fullmatch(artifact.sha256 or ""))
                and artifact_license_is_verified(artifact.license)
                for artifact in specialist.artifacts
            )
            if not has_complete_pins:
                return DownloadTarget(model_id, "specialist", False, "pin_incomplete")
            return DownloadTarget(model_id, "specialist", True, None, lambda record: self._run_specialist(specialist, record))
        return None

    def state(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._records.get(model_id)
            return record.snapshot() if record is not None else _DownloadRecord(model_id).snapshot()

    def start(self, model_id: str) -> dict[str, Any]:
        target = self.target(model_id)
        if target is None:
            raise ModelHubError(404, "not_found", "The requested model was not found.")
        if not target.supported or target.run is None:
            raise ModelHubError(
                409,
                "download_unsupported",
                "This model has no pinned HTTPS source with a verified SHA-256.",
                details={"model_id": model_id, "reason_code": target.reason_code or "download_unsupported"},
            )
        with self._lock:
            if self._closed:
                raise ModelHubError(503, "service_shutting_down", "The service is shutting down.", retryable=True)
            current = self._records.get(model_id)
            if current is not None and current.state in {"downloading", "verifying"}:
                raise ModelHubError(409, "download_in_progress", "A download for this model is already running.", details={"model_id": model_id})
            record = _DownloadRecord(model_id, state="downloading", started_at=_now())
            self._records[model_id] = record
            thread = threading.Thread(target=self._execute, args=(record, target), name=f"nirmal-model-download-{model_id}", daemon=True)
            record.thread = thread
        self._remember(model_id, True)
        with self._lock:
            if self._records.get(model_id) is not record:
                clear_pending = True
                closed_before_start = False
            elif record.cancelled_by_user:
                record.state = "cancelled"
                record.reason_code = "cancelled"
                record.reason = "The download was cancelled."
                record.finished_at = _now()
                clear_pending = True
                closed_before_start = False
            elif self._closed:
                clear_pending = False
                closed_before_start = True
            else:
                try:
                    thread.start()
                except RuntimeError as exc:
                    record.state = "failed"
                    record.reason_code = "download_failed"
                    record.reason = f"The download worker could not start ({type(exc).__name__})."
                    record.finished_at = _now()
                    clear_pending = True
                    closed_before_start = False
                else:
                    clear_pending = False
                    closed_before_start = False
        if clear_pending:
            self._remember(model_id, False)
        if closed_before_start:
            raise ModelHubError(503, "service_shutting_down", "The service is shutting down.", retryable=True)
        return {"model_id": model_id, "download_state": record.snapshot()}

    def resume_pending(self) -> None:
        """Restart downloads the user began that the last app shutdown interrupted."""
        for model_id in self._runtime.manifest.pending_downloads():
            try:
                self.start(model_id)
            except ModelHubError:
                self._remember(model_id, False)

    def _remember(self, model_id: str, pending: bool) -> None:
        try:
            self._runtime.manifest.set_pending_download(model_id, pending)
        except OSError:
            logger.warning("Could not save the pending state of download %s.", model_id)

    def cancel(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._records.get(model_id)
            if record is None:
                raise ModelHubError(404, "not_found", "No download exists for this model.", details={"model_id": model_id})
            record.cancel_event.set()
            record.cancelled_by_user = True
            thread = record.thread
        self._remember(model_id, False)
        if thread is not None and thread.ident is not None:
            thread.join(timeout=5.0)
        return {"model_id": model_id, "download_state": self.state(model_id)}

    def close(self) -> None:
        with self._lock:
            self._closed = True
            records = list(self._records.values())
        for record in records:
            record.cancel_event.keep_partial = True  # shutdown, not a user cancel: resume later
            record.cancel_event.set()
        for record in records:
            if record.thread is not None and record.thread.ident is not None:
                record.thread.join(timeout=2.0)

    def _execute(self, record: _DownloadRecord, target: DownloadTarget) -> None:
        assert target.run is not None
        logger.info(
            "Starting pinned model download: %s (%s)",
            record.model_id,
            target.category,
            extra={"source": "job", "stage": "model_download"},
        )
        try:
            state, reason = target.run(record)
            logger.info(
                "Model download %s finished: %s (%s)",
                record.model_id,
                state,
                reason,
                extra={"source": "job", "stage": "model_download"},
            )
            with self._lock:
                record.state = state
                record.reason_code = None if state == "completed" else reason
                record.reason = None if state == "completed" else reason
        except _DownloadCancelled:
            logger.info(
                "Model download %s cancelled.",
                record.model_id,
                extra={"source": "job", "stage": "model_download"},
            )
            with self._lock:
                record.state, record.reason_code, record.reason = "cancelled", "cancelled", "The download was cancelled."
        except _DownloadFailed as exc:
            logger.error(
                "Model download %s failed (%s): %s",
                record.model_id,
                exc.code,
                exc,
                extra={"source": "job", "stage": "model_download"},
            )
            with self._lock:
                record.state, record.reason_code, record.reason = "failed", exc.code, str(exc)
        except Exception as exc:  # noqa: BLE001 - background failures become a truthful failed state
            logger.error(
                "Model download %s failed unexpectedly (%s): %s",
                record.model_id,
                type(exc).__name__,
                exc,
                exc_info=exc,
                extra={"source": "job", "stage": "model_download"},
            )
            detail = str(exc).strip()[:240] or f"The download failed ({type(exc).__name__})."
            with self._lock:
                record.state, record.reason_code, record.reason = "failed", "download_failed", detail
        finally:
            with self._lock:
                record.finished_at = _now()
                interrupted = self._closed and record.state != "completed" and not record.cancelled_by_user
                # A retry may already own the marker; leave it alone then.
                clear_pending = not interrupted and self._records.get(record.model_id) is record
            if clear_pending:
                self._remember(record.model_id, False)
            self._runtime.invalidate()

    def _progress(self, record: _DownloadRecord, done: int, total: int | None, *, verifying: bool = False) -> None:
        if record.cancel_event.is_set():
            raise _DownloadCancelled()
        with self._lock:
            record.bytes_done = int(done)
            record.bytes_total = int(total) if total else record.bytes_total
            record.state = "verifying" if verifying else "downloading"

    def _whole_model_progress(self, model: Any, root: Path, record: _DownloadRecord) -> Callable[[Any], None]:
        """Turn the downloader's per-file samples into one bar for the whole model."""
        sizes = {artifact.name: artifact.expected_bytes for artifact in model.artifacts}
        # Files already in place are skipped by the downloader and never reported.
        done = {a.name: a.expected_bytes for a in model.artifacts if (root / a.relative_path).is_file()}

        def progress(sample: Any) -> None:
            name = getattr(sample, "artifact_name", None)
            current, total = sample.bytes_done, sample.bytes_total
            if name in sizes and all(sizes.values()):
                done[name] = int(current)
                current, total = sum(done.values()), sum(sizes.values())
            self._progress(record, current, total, verifying=sample.stage != "downloading")

        return progress

    def _run_subtitle(self, record: _DownloadRecord) -> tuple[str, str]:
        from nirmal.subtitles import engine
        from nirmal.subtitles.download import download_checkpoint

        root = self._runtime.subtitle_download_root()
        # Seed from the pins so the bar covers the whole checkpoint from the first file.
        totals: dict[str, int] = dict(engine._CHECKPOINT_BY_ID[record.model_id].file_sizes)
        finished: dict[str, int] = {}

        def progress(sample: Any) -> None:
            if sample.bytes_total:
                totals[sample.filename] = int(sample.bytes_total)
            finished[sample.filename] = int(sample.bytes_done)
            self._progress(record, sum(finished.values()), sum(totals.values()) or None, verifying=sample.stage != "downloading")

        kwargs: dict[str, Any] = {"checkpoint": record.model_id, "progress": progress, "cancel_event": record.cancel_event}
        if self._opener is not None:
            kwargs["opener"] = self._opener
        result = download_checkpoint(root, **kwargs)
        if result.status in {"installed", "already_installed"}:
            return "completed", result.status
        if result.status == "cancelled":
            raise _DownloadCancelled()
        raise _DownloadFailed(_safe_code(result.reason_code, "download_failed"), result.reason)

    def _run_direct(self, spec: Any, url: str, record: _DownloadRecord) -> tuple[str, str]:
        destination = self._runtime.upscale_download_root() / spec.artifact_filename
        with self._lock:
            record.bytes_total = int(spec.expected_bytes)
        outcome = download_pinned_file(
            url,
            destination,
            expected_bytes=int(spec.expected_bytes),
            sha256=str(spec.sha256),
            progress=lambda done, total: self._progress(record, done, total),
            cancel_event=record.cancel_event,
            opener=self._opener,
        )
        with self._lock:
            record.state = "verifying"
        self._runtime.invalidate()
        status = self._runtime.upscale_status(spec.model_id)
        if not status.available:
            raise _DownloadFailed(status.reason_code, "The downloaded artifact did not pass the registry load gate.")
        return "completed", outcome

    def _run_upscale(self, spec: Any, record: _DownloadRecord) -> tuple[str, str]:
        from nirmal.upscale.download import download_upscale_model

        destination = self._runtime.upscale_download_root()
        result = download_upscale_model(
            spec.model_id,
            destination,
            progress=lambda sample: self._progress(
                record,
                sample.bytes_done,
                sample.bytes_total,
                verifying=sample.stage != "downloading",
            ),
            cancel_event=record.cancel_event,
            opener=self._opener,
        )
        status_text = str(result.status)
        if status_text == "cancelled":
            raise _DownloadCancelled()
        if status_text != "installed" and status_text != "already_installed":
            raise _DownloadFailed(_safe_code(result.reason_code, "download_failed"), result.reason)
        self._runtime.invalidate()
        family = str(getattr(spec, "family", "") or "").casefold()
        if family and family != "fast":
            artifact_path = Path(result.artifact_path) if getattr(result, "artifact_path", None) else destination / spec.artifact_filename
            expected_bytes = int(spec.expected_bytes)
            expected_sha = str(spec.sha256).lower()
            if (
                _regular_file_size(artifact_path) != expected_bytes
                or _sha256_file(artifact_path, record.cancel_event) != expected_sha
            ):
                raise _DownloadFailed("verification_failed", "The downloaded artifact did not match the pinned byte size and SHA-256.")
            return "completed", status_text
        if not self._runtime.upscale_status(spec.model_id).available:
            raise _DownloadFailed("verification_failed", "The downloaded artifact did not pass the registry load gate.")
        return "completed", status_text

    def _three_arg_opener(self) -> Callable[[str, float, dict[str, str]], Any] | None:
        if self._opener is None:
            return None
        opener = self._opener
        try:
            params = list(inspect.signature(opener).parameters.values())
        except (TypeError, ValueError):
            return opener  # type: ignore[return-value]
        accepts_three = (
            any(param.kind is inspect.Parameter.VAR_POSITIONAL for param in params)
            or sum(
                1
                for param in params
                if param.kind in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
            )
            >= 3
        )
        if accepts_three:
            return opener  # type: ignore[return-value]
        return lambda url, timeout, _headers: opener(url, timeout)

    def _run_registry(self, model: Any, record: _DownloadRecord) -> tuple[str, str]:
        from nirmal.models.downloader import download_model

        if self._verify_existing_copy(model, record):
            return "completed", "already_installed"
        root = self._runtime.restoration_download_root()
        _remove_abandoned_staging(root)
        progress = self._whole_model_progress(model, root, record)
        token = self._hf_token_provider() if self._hf_token_provider is not None else None
        result = download_model(
            model.model_id,
            root,
            hf_token=token,
            progress=progress,
            cancel_event=record.cancel_event,
            opener=self._three_arg_opener(),
        )
        status_text = str(result.status)
        if status_text == "cancelled":
            raise _DownloadCancelled()
        if status_text not in {"installed", "already_installed"}:
            raise _DownloadFailed(_safe_code(result.reason_code, "download_failed"), result.reason)
        self._runtime.manifest.record_verified(
            [
                (root / artifact.relative_path, artifact.sha256, _file_stamp(root / artifact.relative_path))
                for artifact in model.artifacts
                if artifact.sha256
            ]
        )
        self._runtime.invalidate()
        return "completed", status_text

    def _verify_existing_copy(self, model: Any, record: _DownloadRecord) -> bool:
        """Hash a complete copy already on disk (e.g. an adopted tree) instead of downloading it."""
        for root in self._runtime.restoration_roots():
            paths = [(root / artifact.relative_path, artifact) for artifact in model.artifacts]
            if not paths or not all(_regular_file_size(path) == artifact.expected_bytes for path, artifact in paths):
                continue
            total = sum(artifact.expected_bytes for _, artifact in paths)
            done = 0
            stamps = [_file_stamp(path) for path, _ in paths]
            for path, artifact in paths:
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(_TRANSFER_CHUNK), b""):
                        digest.update(block)
                        done += len(block)
                        self._progress(record, done, total, verifying=True)
                if digest.hexdigest() != str(artifact.sha256).lower():
                    self._runtime.manifest.forget_verified(path)
                    break
            else:
                self._runtime.manifest.record_verified(
                    [(path, artifact.sha256, stamp) for (path, artifact), stamp in zip(paths, stamps, strict=True)]
                )
                self._runtime.invalidate()
                return True
        return False

    def _run_specialist(self, specialist: Any, record: _DownloadRecord) -> tuple[str, str]:
        from nirmal.models.downloader import download_model

        download_root = self._runtime.restoration_download_root()
        target_root = download_root.parent if download_root.name.casefold() == "restoration" else download_root
        _remove_abandoned_staging(target_root)
        progress = self._whole_model_progress(specialist, target_root, record)
        token = self._hf_token_provider() if self._hf_token_provider is not None else None
        result = download_model(
            specialist.model_id,
            target_root,
            hf_token=token,
            progress=progress,
            cancel_event=record.cancel_event,
            opener=self._three_arg_opener(),
        )
        status_text = str(result.status)
        if status_text == "cancelled":
            raise _DownloadCancelled()
        if status_text not in {"installed", "already_installed"}:
            raise _DownloadFailed(_safe_code(result.reason_code, "download_failed"), result.reason)
        self._runtime.invalidate()
        return "completed", status_text


# ---------------------------------------------------------------------------
# LoRA registry and Kukkiri adoption
# ---------------------------------------------------------------------------


def _safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        raw_length = stream.read(8)
        if len(raw_length) != 8:
            raise ValueError("file is too small to be a safetensors archive")
        (length,) = struct.unpack("<Q", raw_length)
        if length <= 1 or length > _MAX_SAFETENSORS_HEADER:
            raise ValueError("safetensors header length is out of bounds")
        raw_header = stream.read(length)
        if len(raw_header) != length:
            raise ValueError("safetensors header is truncated")
        try:
            header = json.loads(raw_header.decode("utf-8"))
        except RecursionError as exc:
            raise ValueError("safetensors header nesting is too deep") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not an object")
    return header


def validate_lora_path(raw: str) -> Path:
    """Validate a client-supplied LoRA path; raises ``ModelHubError`` on any violation."""
    if not isinstance(raw, str) or not _absolute_local(raw):
        raise ModelHubError(400, "validation_error", "path must be an absolute local path without traversal.", details={"field": "path"})
    path = Path(raw)
    if path.suffix.casefold() != ".safetensors":
        raise ModelHubError(400, "validation_error", "LoRA adapters must be .safetensors files.", details={"field": "path"})
    if _has_reparse_component(path):
        raise ModelHubError(400, "validation_error", "LoRA paths must not contain symlinks or reparse points.", details={"field": "path"})
    try:
        metadata = os.lstat(path)
    except OSError:
        raise ModelHubError(400, "validation_error", "The LoRA file does not exist.", details={"field": "path"}) from None
    if not stat.S_ISREG(metadata.st_mode):
        raise ModelHubError(400, "validation_error", "The LoRA path must be a regular file.", details={"field": "path"})
    if metadata.st_size <= 8 or metadata.st_size > _MAX_LORA_BYTES:
        raise ModelHubError(400, "validation_error", "The LoRA file size is out of bounds.", details={"field": "path"})
    try:
        header = _safetensors_header(path)
    except (OSError, ValueError, UnicodeDecodeError):
        raise ModelHubError(400, "validation_error", "The file is not a valid safetensors archive.", details={"field": "path"}) from None
    if not any(key != "__metadata__" for key in header):
        raise ModelHubError(400, "validation_error", "The safetensors file contains no tensors.", details={"field": "path"})
    return path


@dataclass
class ModelHub:
    """Per-app hub state: manifest, runtime, and download manager."""

    runtime: LocalRuntime
    downloads: ModelDownloadManager

    @classmethod
    def for_store_dir(
        cls,
        directory: Path | None,
        *,
        environ: Mapping[str, str] | None = None,
        opener: Callable[[str, float], Any] | None = None,
        hf_token_provider: Callable[[], str | None] | None = None,
        models_root: Path = DEFAULT_MODELS_ROOT,
        resume_pending: bool = True,
    ) -> ModelHub:
        manifest = LocalModelManifest(directory / MANIFEST_NAME if directory is not None else None)
        runtime = LocalRuntime(manifest, environ=environ, models_root=models_root)
        for root in (runtime.models_root, runtime.restoration_download_root()):
            _remove_abandoned_staging(root)
        downloads = ModelDownloadManager(runtime, opener=opener, hf_token_provider=hf_token_provider)
        # Keep the factory's historical default for library callers. FastAPI
        # opts out and resumes only after its startup lifecycle is ready.
        if resume_pending:
            downloads.resume_pending()
        return cls(runtime, downloads)

    @property
    def manifest(self) -> LocalModelManifest:
        return self.runtime.manifest

    def close(self) -> None:
        self.downloads.close()

    # -- LoRAs -------------------------------------------------------------

    def register_lora(self, raw_path: str, name: str | None = None) -> dict[str, Any]:
        path = validate_lora_path(raw_path)
        header = _safetensors_header(path)
        digest = _sha256_file(path)
        tensors = [key for key in header if key != "__metadata__"]
        record = {
            "lora_id": f"lora-{digest[:16]}",
            "name": (name or path.stem)[:128],
            "path": str(path.resolve(strict=True)),
            "sha256": digest,
            "size_bytes": _regular_file_size(path),
            "tensor_count": len(tensors),
            "registered_at": _now(),
        }
        stored = self.manifest.upsert_lora(record)
        return self._lora_view(stored, registered=True)

    def list_loras(self) -> list[dict[str, Any]]:
        registered = self.manifest.loras()
        views = [self._lora_view(item, registered=True) for item in registered]
        known = {os.path.normcase(str(item.get("path", ""))) for item in registered}
        for root in self.runtime.lora_roots():
            with contextlib.suppress(OSError):
                for candidate in sorted(root.glob("*.safetensors")):
                    if os.path.normcase(str(candidate.resolve(strict=False))) in known or _has_reparse_component(candidate):
                        continue
                    size_bytes = _regular_file_size(candidate)
                    if size_bytes is None:
                        continue
                    views.append({
                        "lora_id": None,
                        "name": candidate.stem,
                        "path": str(candidate),
                        "sha256": None,
                        "size_bytes": size_bytes,
                        "tensor_count": None,
                        "registered": False,
                        "present": True,
                        "verified": False,
                        "reason": "discovered_not_registered",
                    })
        return views

    @staticmethod
    def _lora_view(record: Mapping[str, Any], *, registered: bool) -> dict[str, Any]:
        path = Path(str(record.get("path", "")))
        present = False
        verified = False
        reason = "file_missing_or_changed"
        try:
            metadata = os.lstat(path)
            present = (
                stat.S_ISREG(metadata.st_mode)
                and not _has_reparse_component(path)
                and metadata.st_size == record.get("size_bytes")
            )
            if present and registered:
                verified = hmac.compare_digest(_sha256_file(path), str(record.get("sha256", "")))
                reason = None if verified else "file_hash_mismatch"
            elif present:
                reason = "discovered_not_registered"
        except OSError:
            pass
        return {
            "lora_id": record.get("lora_id"),
            "name": record.get("name"),
            "path": str(path),
            "sha256": record.get("sha256"),
            "size_bytes": record.get("size_bytes"),
            "tensor_count": record.get("tensor_count"),
            "registered": registered,
            "registered_at": record.get("registered_at"),
            "present": present,
            "verified": verified,
            "reason": reason,
        }

    # -- Kukkiri adoption --------------------------------------------------

    def import_kukkiri(self, root_path: str | None, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        raw = root_path if root_path is not None else str(DOCUMENTED_KUKKIRI_MODELS_ROOT)
        if not _absolute_local(raw):
            raise ModelHubError(400, "validation_error", "root_path must be an absolute local directory.", details={"field": "root_path"})
        raw_root = Path(raw).expanduser()
        if _has_reparse_component(raw_root):
            raise ModelHubError(400, "validation_error", "root_path must not contain symlinks or reparse points.", details={"field": "root_path"})
        try:
            root_metadata = os.lstat(raw_root)
            if not stat.S_ISDIR(root_metadata.st_mode) or bool(getattr(root_metadata, "st_file_attributes", 0) & _REPARSE_FLAG):
                raise ModelHubError(400, "validation_error", "root_path must be a regular local directory.", details={"field": "root_path"})
            root = raw_root.resolve(strict=True)
        except (OSError, RuntimeError):
            raise ModelHubError(404, "kukkiri_root_not_found", "The Kukkiri models directory does not exist.", details={"field": "root_path"}) from None
        if not root.is_dir() or str(root).startswith(("\\\\", "//")):
            raise ModelHubError(400, "validation_error", "root_path must be a local directory.", details={"field": "root_path"})

        from nirmal.models.kukkiri_weights import RECOGNIZED_SUFFIXES, classify_candidate, pins_from_registry

        pins = pins_from_registry()
        pinned_sizes = {pin.expected_bytes for pin in pins if type(pin.expected_bytes) is int}
        inventory: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        max_depth = 6

        def visit(directory: Path, depth: int) -> None:
            if depth > max_depth:
                skipped.append({"relative_path": str(directory.relative_to(root)), "reason": "max_depth_exceeded"})
                return
            try:
                entries = sorted(os.scandir(directory), key=lambda entry: entry.name.casefold())
            except OSError:
                skipped.append({"relative_path": str(directory.relative_to(root)), "reason": "unreadable"})
                return
            for entry in entries:
                if cancel_event is not None and cancel_event.is_set():
                    return
                path = Path(entry.path)
                relative = str(path.relative_to(root)).replace("\\", "/")
                try:
                    metadata = os.lstat(path)
                except OSError:
                    skipped.append({"relative_path": relative, "reason": "unreadable"})
                    continue
                if stat.S_ISLNK(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & _REPARSE_FLAG:
                    skipped.append({"relative_path": relative, "reason": "reparse_point"})
                    continue
                if stat.S_ISDIR(metadata.st_mode):
                    visit(path, depth + 1)
                    continue
                if not stat.S_ISREG(metadata.st_mode) or path.suffix.casefold() not in RECOGNIZED_SUFFIXES:
                    continue
                item: dict[str, Any] = {"relative_path": relative, "size_bytes": metadata.st_size, "sha256": None, "verification_state": "unpinned_size", "reasons": ["no_pinned_size"], "pinned": []}
                if metadata.st_size in pinned_sizes:
                    stamps[relative] = _file_stamp(path)
                    try:
                        digest = _sha256_file(path, cancel_event)
                    except (OSError, InterruptedError):
                        item["verification_state"] = "unreadable"
                        inventory.append(item)
                        continue
                    classification = classify_candidate(digest, metadata.st_size, pins)
                    item.update({
                        "sha256": digest,
                        "verification_state": classification.state,
                        "reasons": list(classification.reasons),
                        "pinned": [dict(entry) for entry in classification.pinned],
                        "license": classification.license,
                    })
                inventory.append(item)

        stamps: dict[str, list[int] | None] = {}
        visit(root, 1)
        matched = [item for item in inventory if item["verification_state"] == "hash_matched_registry_pin"]
        self.manifest.record_verified(
            [(root / item["relative_path"], item["sha256"], stamps.get(item["relative_path"])) for item in matched]
        )
        interpreter = None
        for candidate in (root.parent / "python.exe", root.parent / "python", root.parent / ".venv" / "Scripts" / "python.exe"):
            if _has_reparse_component(candidate):
                continue
            try:
                metadata = os.lstat(candidate)
                if not stat.S_ISREG(metadata.st_mode) or bool(getattr(metadata, "st_file_attributes", 0) & _REPARSE_FLAG):
                    continue
                resolved_candidate = candidate.resolve(strict=True)
                opened_metadata = os.stat(resolved_candidate)
            except (OSError, RuntimeError):
                continue
            if stat.S_ISREG(opened_metadata.st_mode) and _same_file_stamp(metadata, opened_metadata):
                interpreter = resolved_candidate
                break
        self.manifest.adopt(root, interpreter)
        self.runtime.invalidate()
        restoration = self.runtime.restoration_status()
        return {
            "root": str(root),
            "read_only": True,
            "adopted": True,
            "ltx_worker_python": str(interpreter) if interpreter is not None else None,
            "inventory": inventory,
            "skipped": skipped,
            "summary": {
                "files": len(inventory),
                "sha256_matched_registry_pins": len(matched),
                "matched_models": sorted({pin["model_id"] for item in matched for pin in item["pinned"]}),
                "restoration_ready": restoration.ready,
                "restoration_reason_code": restoration.reason_code,
            },
        }

    # -- catalog -----------------------------------------------------------

    def catalog(self, stored_artifacts: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        items.extend(self._registry_items(stored_artifacts))
        items.extend(self._specialist_items())
        items.extend(self._upscale_items())
        items.extend(self._subtitle_items())
        for lora in self.list_loras():
            items.append({
                "model_id": lora["lora_id"] or f"unregistered:{lora['name']}",
                "display_name": lora["name"],
                "category": "lora",
                "license_id": None,
                "license_label": None,
                "license_status": "unknown",
                "installed": bool(lora["present"]),
                "verified": bool(lora["registered"] and lora["verified"]),
                "ready": bool(lora["registered"] and lora["verified"]),
                "requires_hf_token": False,
                "local_path": lora["path"],
                "size_bytes": lora["size_bytes"],
                "download_supported": False,
                "download_state": _DownloadRecord("lora").snapshot(),
                "reason": lora["reason"] or ("registered_lora" if lora["registered"] else "discovered_not_registered"),
                "sha256": lora["sha256"],
            })
        return items

    def _specialist_items(self) -> list[dict[str, Any]]:
        from .registry import SPECIALIST_MODELS, specialist_artifact_candidates, verify_specialist_artifact

        roots = self.runtime.restoration_roots()
        try:
            specialist_module = importlib.import_module("nirmal.restore.multi_specialist")
            adapter_ready = callable(getattr(specialist_module, "restore_frames_to_sink", None)) or callable(
                getattr(getattr(specialist_module, "MultiSpecialistOrchestrator", None), "restore_frames_to_sink", None)
            )
        except Exception:  # noqa: BLE001 - readiness must fail closed
            adapter_ready = False
        target_fn = getattr(self.downloads, "target", None)
        result: list[dict[str, Any]] = []
        for model in SPECIALIST_MODELS:
            found_root: Path | None = None
            found_path: Path | None = None
            found_size: int | None = None
            for root in roots:
                if len(model.artifacts) != 1:
                    continue
                for candidate in specialist_artifact_candidates(root, model.artifacts[0].relative_path):
                    try:
                        metadata = candidate.stat()
                        if stat.S_ISREG(metadata.st_mode) and not _has_reparse_component(candidate):
                            found_root, found_path, found_size = root, candidate, metadata.st_size
                            break
                    except OSError:
                        continue
                if found_path is not None:
                    break
            verified = bool(found_root is not None and verify_specialist_artifact(model.model_id, found_root))
            ready = verified and adapter_ready
            target = target_fn(model.model_id) if callable(target_fn) else None
            result.append({
                "model_id": model.model_id,
                "display_name": model.display_name,
                "category": "specialist",
                "version": model.version,
                "license_id": model.license_id,
                "license_label": model.license_label,
                "license_status": model.license_status,
                "license_evidence": model.license_evidence,
                "expected_artifacts": [
                    {
                        "name": artifact.name,
                        "relative_path": artifact.relative_path,
                        "expected_bytes": artifact.expected_bytes,
                        "sha256": artifact.sha256,
                        "license": {
                            "license_id": artifact.license.license_id,
                            "license_label": artifact.license.license_label,
                            "license_status": artifact.license.status,
                            "license_evidence": artifact.license.evidence,
                        },
                        "source_repository": artifact.source_repository,
                        "pinned_revision": artifact.pinned_revision,
                        "source_path": artifact.source_path,
                        "download_url": artifact.download_url,
                    }
                    for artifact in model.artifacts
                ],
                "installed": found_path is not None,
                "verified": verified,
                "ready": ready,
                "requires_hf_token": any(artifact.gated for artifact in model.artifacts),
                "local_path": str(found_path) if found_path is not None else None,
                "size_bytes": found_size,
                "download_supported": bool(target and target.supported),
                "download_state": self.downloads.state(model.model_id),
                "reason": None if ready else "specialist_weights_unverified" if not verified else "specialist_adapter_unavailable",
            })
        return result

    def _registry_items(self, stored_artifacts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        from .registry import DETECTOR_IDS, REGISTRY

        roots = self.runtime.display_roots()
        # Ask about LTX itself: the no-argument status is true when any restorer can run.
        restoration = self.runtime.restoration_status({"model_id": RESTORATION_MODEL_ID})
        restoration_roots = self.runtime.restoration_roots()
        executable_roots = {os.path.normcase(str(root)) for root in restoration_roots}
        result: list[dict[str, Any]] = []
        for model in REGISTRY:
            category = "detector" if model.model_id in DETECTOR_IDS else "restoration"
            artifacts = _catalog_artifacts(model)
            model_roots = restoration_roots if model.model_id in _PINNED_CATALOG_IDS else roots
            complete: list[Path] = []
            full_size: list[Path] = []
            sizes_by_root: dict[Path, list[int]] = {}
            for root in model_roots:
                sizes = [_regular_file_size(root / artifact.relative_path) for artifact in artifacts]
                if artifacts and all(size is not None for size in sizes):
                    complete.append(root)
                    concrete_sizes = [int(size) for size in sizes if size is not None]
                    sizes_by_root[root] = concrete_sizes
                    if all(artifact.expected_bytes is None or size == artifact.expected_bytes for artifact, size in zip(artifacts, concrete_sizes, strict=True)):
                        full_size.append(root)
            # A verified copy beats a damaged one that merely comes first.
            found_root: Path | None = next(
                (r for r in full_size if all(self.manifest.is_verified(r / a.relative_path, a.sha256) for a in artifacts)),
                next(iter(full_size or complete), None),
            )
            sizes_match = found_root in full_size
            size = 0 if found_root is None else sum(sizes_by_root.get(found_root, ()))
            verified_paths = {
                str(record.get("artifact_path", "")).replace("\\", "/").casefold()
                for record in stored_artifacts
                if record.get("model_id") == model.model_id and record.get("verification_state") == "verified"
            }
            if model.model_id in _PINNED_CATALOG_IDS:
                verified = bool(artifacts) and model.license_status == "verified" and found_root is not None and all(
                    _cached_registry_pin_matches(found_root / artifact.relative_path, artifact) for artifact in artifacts
                )
            else:
                verified = bool(model.artifacts) and model.license_status == "verified" and (
                    all(
                        any(path.endswith("/" + artifact.relative_path.casefold()) for path in verified_paths) for artifact in model.artifacts
                    )
                    or (found_root is not None and all(
                        self.manifest.is_verified(found_root / artifact.relative_path, artifact.sha256)
                        # Adoption inventories weight files only; small sidecars are cheap to hash here.
                        or ((artifact.expected_bytes or 0) < _TRANSFER_CHUNK
                            and _cached_registry_pin_matches(found_root / artifact.relative_path, artifact))
                        for artifact in artifacts
                    ))
                )
            if category == "detector":
                detector_reason = None if verified else ("detector_missing" if found_root is None else "detector_unverified")
                ready = verified and detector_reason is None and found_root is not None and os.path.normcase(str(found_root)) in executable_roots
                reason = detector_reason or (None if ready else "root_not_adopted")
            elif model.model_id == RESTORATION_MODEL_ID:
                ltx_root_matches = bool(
                    found_root is not None
                    and restoration.weights_root is not None
                    and os.path.normcase(str(found_root)) == os.path.normcase(str(restoration.weights_root))
                )
                ready = bool(verified and sizes_match and restoration.ready and ltx_root_matches)
                reason = None if ready else (
                    "artifact_hash_mismatch"
                    if found_root is not None and sizes_match and not verified
                    else restoration.reason_code
                    or ("weights_root_unconfigured" if not ltx_root_matches else "weights_unavailable")
                )
            elif model.model_id == KIYO_V4_MODEL_ID:
                v4_status = self.runtime.restoration_status({"model_id": KIYO_V4_MODEL_ID})
                ready = bool(
                    verified
                    and v4_status.ready
                    and found_root is not None
                    and v4_status.weights_root is not None
                    and os.path.normcase(str(found_root)) == os.path.normcase(str(v4_status.weights_root))
                )
                reason = None if ready else (v4_status.reason_code or ("artifact_hash_mismatch" if found_root is not None and not verified else "weights_unavailable"))
            elif model.model_id in {"flashvsr-plus", "seedvr2-3b"}:
                ready = False
                reason = "diffusion_runtime_not_installed"
            else:
                ready = False
                reason = "no_v2_runtime_binding" if any(a.sha256 for a in model.artifacts) else "no_pinned_artifacts"
            if found_root is None and reason is None:
                reason = "not_installed"
            if found_root is not None and not sizes_match:
                reason = "size_mismatch"
            if found_root is not None and sizes_match and model.model_id in _PINNED_CATALOG_IDS and not verified:
                reason = "artifact_hash_mismatch"
            # A complete LTX tree outside the executable roots needs adopting, whatever
            # the roots that are searched had to say.
            adoptable = reason in {None, "worker_disabled", "weights_root_unconfigured"} or (
                model.model_id == RESTORATION_MODEL_ID and sizes_match and not ready
            )
            if found_root is not None and os.path.normcase(str(found_root)) not in executable_roots and adoptable:
                reason = "discovered_in_unadopted_root"
            target = self.downloads.target(model.model_id)
            result.append({
                "model_id": model.model_id,
                "display_name": model.display_name,
                "category": category,
                "license_id": model.license_id,
                "license_label": model.license_label,
                "license_status": model.license_status,
                "installed": found_root is not None and sizes_match,
                "verified": verified,
                "ready": bool(ready),
                "requires_hf_token": any(artifact.gated for artifact in model.artifacts),
                "local_path": str(found_root) if found_root is not None else None,
                "size_bytes": size if found_root is not None else None,
                "download_supported": bool(target and target.supported),
                "download_state": self.downloads.state(model.model_id),
                "reason": reason,
                "reason_code": "diffusion_runtime_not_installed" if model.model_id in {"flashvsr-plus", "seedvr2-3b"} else reason,
                "experimental": model.model_id in {"flashvsr-plus", "seedvr2-3b"},
                "runnable_default": bool(ready) and model.model_id not in {
                    "open-jasna-ltx",
                    "ltx-2.5-ic-loras",
                    "flashvsr-plus",
                    "seedvr2-3b",
                },
                "license_tier": "non_commercial_opt_in" if model.model_id == RESTORATION_MODEL_ID else None,
                "vram_tier": (
                    "TIER_12GB_RTX4070"
                    if model.model_id == "flashvsr-plus"
                    else None
                    if model.model_id == "seedvr2-3b"
                    else None
                ),
                "minimum_vram_gb": 12 if model.model_id == "flashvsr-plus" else 24 if model.model_id == "seedvr2-3b" else None,
            })
        return result

    def _upscale_items(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        roots = self.runtime.display_roots()
        for spec in self.runtime.upscale_models():
            status = self.runtime.upscale_status(spec.model_id)
            local: Path | None = None
            if spec.artifact_filename:
                local = next((root / spec.artifact_filename for root in roots if (root / spec.artifact_filename).is_file()), None)
            target = self.downloads.target(spec.model_id)
            license_label = spec.checkpoint_license or spec.code_license
            family = str(getattr(spec, "family", "") or "").casefold()
            verified = status.available
            if not verified and family and family != "fast" and local is not None:
                verified = _cached_registry_pin_matches(local, spec)
            result.append({
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "category": "upscale",
                "license_id": spec.checkpoint_license if spec.checkpoint_license and verified else None,
                "license_label": license_label,
                "license_status": "verified" if verified else ("unverified" if license_label else "unknown"),
                "installed": local is not None,
                "verified": verified,
                "ready": status.available,
                "requires_hf_token": False,
                "local_path": str(local) if local is not None else None,
                "size_bytes": _regular_file_size(local) if local is not None else None,
                "download_supported": bool(target and target.supported),
                "download_state": self.downloads.state(spec.model_id),
                "reason": None if status.available else (
                    # The pinned diffusion weights are fine; this build has nothing to run them with.
                    "diffusion_runtime_not_installed"
                    if family == "generative" and verified and status.reason_code in {"format_failed", "invalid_weights"}
                    else status.reason_code
                ),
                "status_label": "Verified (Runtime Needed)" if (verified and not status.available) else None,
            })
        return result

    def _subtitle_items(self) -> list[dict[str, Any]]:
        license_id = None
        with contextlib.suppress(ImportError):
            license_id = getattr(importlib.import_module("nirmal.subtitles.engine"), "MODEL_LICENSE", None)
        display_names = {
            "faster-whisper-tiny": "faster-whisper tiny",
            "faster-whisper-base": "faster-whisper base",
            "faster-whisper-small": "faster-whisper small",
            "faster-whisper-medium": "faster-whisper medium",
            "faster-whisper-large-v3-turbo": "faster-whisper large v3 turbo",
        }
        items: list[dict[str, Any]] = []
        for checkpoint in SUBTITLE_CHECKPOINTS:
            try:
                parameters = inspect.signature(self.runtime.subtitle_status).parameters
            except (TypeError, ValueError):
                parameters = {}
            if "checkpoint" in parameters or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
            ):
                status = self.runtime.subtitle_status(checkpoint=checkpoint)
            elif checkpoint == SUBTITLE_CHECKPOINT:
                status = self.runtime.subtitle_status()
            else:
                status = SubtitleStatus(False, "unknown_checkpoint", None)
            local = Path(status.model_root) / checkpoint if status.model_root else None
            installed = bool(local and _regular_file_size(local / "model.bin") is not None)
            size = None
            if installed and local is not None:
                sizes = [_regular_file_size(path) for path in local.iterdir()]
                size = sum(value for value in sizes if value is not None)
            items.append({
                "model_id": checkpoint,
                "display_name": display_names[checkpoint],
                "category": "subtitle",
                "license_id": license_id or "MIT",
                "license_label": license_id or "MIT",
                "license_status": "declared_upstream",
                "installed": installed,
                # A checkpoint's presence is distinct from the current runtime's support.
                "verified": status.available or (status.reason_code is not None and status.reason_code not in _SUBTITLE_ARTIFACT_REASONS),
                "ready": status.available,
                "requires_hf_token": False,
                "local_path": str(local) if installed and local is not None else None,
                "size_bytes": size,
                "download_supported": True,
                "download_state": self.downloads.state(checkpoint),
                "reason": status.reason_code,
                "reason_code": status.reason_code,
                "runnable_default": checkpoint == SUBTITLE_CHECKPOINT and status.available,
                "experimental": False,
            })
        return items

    def _subtitle_item(self) -> dict[str, Any]:
        return next(item for item in self._subtitle_items() if item["model_id"] == SUBTITLE_CHECKPOINT)


# ---------------------------------------------------------------------------
# HTTP router
# ---------------------------------------------------------------------------


class _StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class KukkiriImportBody(_StrictBody):
    root_path: str | None = Field(default=None, min_length=1, max_length=4096)


class LoraRegisterBody(_StrictBody):
    path: str = Field(min_length=1, max_length=4096)
    name: str | None = Field(default=None, min_length=1, max_length=128)


class LicenseAcceptanceBody(_StrictBody):
    non_commercial_accepted: bool


async def _optional_json(request: Request, model: type[BaseModel]) -> Any:
    raw = await request.body()
    if not raw.strip():
        return model()
    try:
        return model.model_validate_json(raw)
    except ValidationError as exc:
        errors = exc.errors()
        field_name = ".".join(str(part) for part in errors[0].get("loc", ())) if errors else None
        raise ModelHubError(400, "validation_error", str(errors[0]["msg"]).removeprefix("Value error, ") if errors else "The request is invalid.", details={"field": field_name} if field_name else {}) from None


def create_model_hub_router(*, hub: ModelHub, list_stored_artifacts: Callable[[], Sequence[Mapping[str, Any]]]) -> APIRouter:
    """Authenticated (via the app security middleware) Model Hub endpoints."""
    import asyncio

    router = APIRouter()
    import_lock = asyncio.Lock()

    @router.get("/api/v1/models/hub")
    async def model_hub_catalog() -> dict[str, Any]:
        stored = await asyncio.to_thread(list_stored_artifacts)
        items = await asyncio.to_thread(hub.catalog, stored)
        return {
            "categories": list(CATEGORIES),
            "items": items,
            "non_commercial_accepted": hub.manifest.non_commercial_accepted(),
            "roots": {
                "restoration": [str(root) for root in hub.runtime.restoration_roots()],
                "upscale": [str(root) for root in hub.runtime.upscale_roots()],
                "adopted": [str(root) for root in hub.manifest.adopted_roots()],
                "autodiscovery": autodiscovery_enabled(hub.runtime.env),
            },
        }

    @router.put("/api/v1/models/license-acceptance")
    async def update_license_acceptance(request: Request) -> dict[str, bool]:
        body = await _optional_json(request, LicenseAcceptanceBody)
        accepted = await asyncio.to_thread(hub.manifest.set_non_commercial_accepted, body.non_commercial_accepted)
        return {"non_commercial_accepted": accepted}

    @router.post("/api/v1/models/import-kukkiri")
    async def import_kukkiri(request: Request) -> dict[str, Any]:
        body = await _optional_json(request, KukkiriImportBody)
        if import_lock.locked():
            raise ModelHubError(409, "conflict", "A Kukkiri import is already running.")
        async with import_lock:
            return await asyncio.to_thread(hub.import_kukkiri, body.root_path)

    @router.get("/api/v1/models/lora")
    async def list_loras() -> dict[str, Any]:
        return {"loras": await asyncio.to_thread(hub.list_loras)}

    @router.post("/api/v1/models/lora/register", status_code=201)
    async def register_lora(request: Request) -> dict[str, Any]:
        body = await _optional_json(request, LoraRegisterBody)
        if not getattr(body, "path", None):
            raise ModelHubError(400, "validation_error", "path is required.", details={"field": "path"})
        return {"lora": await asyncio.to_thread(hub.register_lora, body.path, body.name)}

    @router.get("/api/v1/models/{model_id}/download")
    async def download_status(model_id: str) -> dict[str, Any]:
        if hub.downloads.target(model_id) is None:
            raise ModelHubError(404, "not_found", "The requested model was not found.")
        return {"model_id": model_id, "download_state": hub.downloads.state(model_id)}

    @router.post("/api/v1/models/{model_id}/download", status_code=202)
    async def start_download(model_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(hub.downloads.start, model_id)

    @router.post("/api/v1/models/{model_id}/download/cancel")
    async def cancel_download(model_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(hub.downloads.cancel, model_id)

    return router


__all__ = [
    "CATEGORIES",
    "DEFAULT_MODELS_ROOT",
    "DOCUMENTED_KUKKIRI_MODELS_ROOT",
    "LocalModelManifest",
    "LocalRuntime",
    "ModelDownloadManager",
    "ModelHub",
    "ModelHubError",
    "RestorationStatus",
    "SubtitleStatus",
    "UpscaleStatus",
    "autodiscovery_enabled",
    "create_model_hub_router",
    "detector_reason_for_root",
    "download_pinned_file",
    "pinned_upscale_url",
    "validate_lora_path",
]
