"""Hash-gated faster-whisper adapter for local timed SRT generation.

Readiness checks inspect local files and installed package/device metadata only.
They never instantiate a model or run inference.
"""

from __future__ import annotations

import gc
import hashlib
import hmac
import importlib.metadata
import json
import math
import os
import re
import stat
import threading
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Iterable, Literal, Sequence

from nirmal.model_paths import default_models_root

CHECKPOINT = "faster-whisper-small"
FASTER_WHISPER_VERSION = "1.2.1"
# The version string alone is ambiguous: the PyPI 1.2.1 release passes
# metadata_errors to av.open(), which PyAV 19 rejects. This git commit is the
# same 1.2.1 package with the PyAV 19 gate, so readiness requires it.
FASTER_WHISPER_SOURCE_REVISION = "2ce7f9d7a9fbe315a5804a33bf7224d42e101174"
_FASTER_WHISPER_ARCHIVE = (
    f"https://github.com/SYSTRAN/faster-whisper/archive/{FASTER_WHISPER_SOURCE_REVISION}.zip"
)
UPSTREAM_REPOSITORY = "Systran/faster-whisper-small"
UPSTREAM_REVISION = "536b0662742c02347bc0e980a01041f333bce120"
MODEL_LICENSE = "MIT"
MODEL_BIN_SHA256 = "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"

# Hashes were calculated from the files served by the upstream repository at
# UPSTREAM_REVISION. Keeping the support files pinned prevents a locally mixed
# tokenizer/configuration from being reported as ready.
_PINNED_FILE_SHA256: tuple[tuple[str, str], ...] = (
    (
        "README.md",
        "329373481008c7c38654aff8ecdcf0163c211557cc7ba8e2ef6f2f84b4f75ec8",
    ),
    (
        "config.json",
        "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828",
    ),
    ("model.bin", MODEL_BIN_SHA256),
    (
        "tokenizer.json",
        "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
    ),
    (
        "vocabulary.txt",
        "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
    ),
)


@dataclass(frozen=True)
class SubtitleCheckpointSpec:
    """Pinned metadata for one locally runnable faster-whisper checkpoint."""

    checkpoint_id: str
    source_repository: str
    revision: str
    license: str
    file_sha256: tuple[tuple[str, str], ...]
    file_sizes: tuple[tuple[str, int], ...]
    needs_pin_verification: bool = False


# Each revision and file size came from the Hugging Face model API; SHA-256 pins
# for non-LFS support files were calculated from the bytes at those revisions.
SUPPORTED_SUBTITLE_CHECKPOINTS: tuple[SubtitleCheckpointSpec, ...] = (
    SubtitleCheckpointSpec(
        checkpoint_id="faster-whisper-tiny",
        source_repository="Systran/faster-whisper-tiny",
        revision="d90ca5fe260221311c53c58e660288d3deb8d356",
        license="MIT",
        file_sha256=(
            ("README.md", "29fb8444a02c1f133ab7e538525aa478ff68845964f21cf42500842b0e4a7b20"),
            ("config.json", "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8"),
            ("model.bin", "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
            ("tokenizer.json", "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
            ("vocabulary.txt", "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
        ),
        file_sizes=(
            ("README.md", 1991),
            ("config.json", 2249),
            ("model.bin", 75538270),
            ("tokenizer.json", 2203239),
            ("vocabulary.txt", 459861),
        ),
    ),
    SubtitleCheckpointSpec(
        checkpoint_id="faster-whisper-base",
        source_repository="Systran/faster-whisper-base",
        revision="ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        license="MIT",
        file_sha256=(
            ("README.md", "b922acef3616e27b1d416260b63ba7114c732f0315012006781af2da69cd1ebf"),
            ("config.json", "56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a"),
            ("model.bin", "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"),
            ("tokenizer.json", "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
            ("vocabulary.txt", "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
        ),
        file_sizes=(
            ("README.md", 1991),
            ("config.json", 2309),
            ("model.bin", 145217532),
            ("tokenizer.json", 2203239),
            ("vocabulary.txt", 459861),
        ),
    ),
    SubtitleCheckpointSpec(
        checkpoint_id=CHECKPOINT,
        source_repository=UPSTREAM_REPOSITORY,
        revision=UPSTREAM_REVISION,
        license=MODEL_LICENSE,
        file_sha256=_PINNED_FILE_SHA256,
        file_sizes=(
            ("README.md", 1998),
            ("config.json", 2370),
            ("model.bin", 483546902),
            ("tokenizer.json", 2203239),
            ("vocabulary.txt", 459861),
        ),
    ),
    SubtitleCheckpointSpec(
        checkpoint_id="faster-whisper-medium",
        source_repository="Systran/faster-whisper-medium",
        revision="08e178d48790749d25932bbc082711ddcfdfbc4f",
        license="MIT",
        file_sha256=(
            ("README.md", "a30144a6232423e5e4e9e17952b5a543a506dc0cb9de02fd9d875d7ec40fef83"),
            ("config.json", "3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807"),
            ("model.bin", "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae"),
            ("tokenizer.json", "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
            ("vocabulary.txt", "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
        ),
        file_sizes=(
            ("README.md", 2005),
            ("config.json", 2257),
            ("model.bin", 1527906378),
            ("tokenizer.json", 2203239),
            ("vocabulary.txt", 459861),
        ),
    ),
    SubtitleCheckpointSpec(
        checkpoint_id="faster-whisper-large-v3-turbo",
        source_repository="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        revision="0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        license="MIT",
        file_sha256=(
            ("README.md", "b3068692728faed23580cce5cd569fc47ff76c690c032b2641ffd5554ea64d8f"),
            ("config.json", "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
            ("model.bin", "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"),
            ("preprocessor_config.json", "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
            ("tokenizer.json", "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
            ("vocabulary.json", "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
        ),
        file_sizes=(
            ("README.md", 1445),
            ("config.json", 2263),
            ("model.bin", 1617884929),
            ("preprocessor_config.json", 340),
            ("tokenizer.json", 2710337),
            ("vocabulary.json", 1068114),
        ),
    ),
)
_CHECKPOINT_BY_ID: dict[str, SubtitleCheckpointSpec] = {
    model.checkpoint_id: model for model in SUPPORTED_SUBTITLE_CHECKPOINTS
}
_VALID_DEVICES = frozenset({"auto", "cpu", "cuda"})
_PINNED_CHECKPOINT_FILES = frozenset(
    filename
    for spec in SUPPORTED_SUBTITLE_CHECKPOINTS
    for filename, _ in spec.file_sha256
)
_ALLOWED_CHECKPOINT_ENTRIES = _PINNED_CHECKPOINT_FILES | frozenset(
    {"nirmal-revision.txt", ".gitattributes"}
)

local_model_root = default_models_root() / "subtitles"


def _default_subtitles_root() -> Path:
    return _default_subtitles_roots()[0]


def _default_subtitles_roots() -> list[Path]:
    roots: list[Path] = []
    for name in (
        "NIRMAL_SUBTITLE_MODEL_ROOT",
        "NIRMAL_WEIGHTS_ROOTS",
        "KUKKIRI_WEIGHTS_ROOT",
        "NIRMAL_RESTORATION_MODEL_ROOT",
    ):
        raw = os.environ.get(name, "")
        for value in raw.split(os.pathsep):
            if not value.strip():
                continue
            root = Path(value.strip()).expanduser()
            if name == "NIRMAL_SUBTITLE_MODEL_ROOT":
                roots.append(root)
            else:
                roots.extend((root / "subtitles", root / "restoration" / "subtitles"))
    try:
        from nirmal.api.model_hub import MANIFEST_NAME, LocalModelManifest

        data_dir = os.environ.get("NIRMAL_DATA_DIR", "").strip()
        app_data = os.environ.get("LOCALAPPDATA", "").strip()
        manifest_value = os.environ.get("NIRMAL_MODEL_HUB_MANIFEST", "").strip()
        manifest_path = (
            Path(manifest_value)
            if manifest_value
            else (Path(data_dir) / MANIFEST_NAME if data_dir else (Path(app_data) / "Nirmal" / "core" / MANIFEST_NAME if app_data else None))
        )
        if manifest_path is not None and manifest_path.is_dir():
            manifest_path = manifest_path / MANIFEST_NAME
        for root in LocalModelManifest(manifest_path).adopted_roots():
            roots.extend((root / "subtitles", root / "restoration" / "subtitles"))
    except (ImportError, OSError, TypeError, ValueError):
        pass
    roots.append(default_models_root() / "subtitles")
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = os.path.normcase(str(root.expanduser().resolve(strict=False)))
        if key not in seen:
            seen.add(key)
            unique.append(root.expanduser())
    return unique
checkpoint = CHECKPOINT
device = "auto"


@dataclass(frozen=True)
class SubtitleCue:
    """One timed caption used by the pure SRT formatter."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class SubtitleJobResult:
    """Generated English subtitle content or the embedded-subtitle skip result."""

    status: Literal["generated", "skipped_existing_subtitles"]
    srt: str | None
    source_language: str | None = None
    language_probability: float | None = None
    translated_to_english: bool = False


@dataclass(frozen=True)
class SubtitleEngineStatus:
    """Preflight readiness; no model is loaded and no inference is run."""

    available: bool
    state: Literal["ready", "unavailable"]
    reason_code: str
    reason: str
    checkpoint: str
    revision: str
    device: str
    model_path: Path | None
    faster_whisper_version: str | None = None
    ctranslate2_version: str | None = None


class SubtitleEngineError(RuntimeError):
    """A fail-closed subtitle engine, input, or runtime error."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


class _ArtifactChangedError(OSError):
    """A checkpoint file changed while its digest was being calculated."""


@dataclass(frozen=True)
class _MediaStreams:
    audio_count: int
    subtitle_count: int


def _unavailable(
    reason_code: str,
    reason: str,
    *,
    checkpoint_name: str,
    requested_device: str,
    model_path: Path | None,
    faster_version: str | None = None,
    ctranslate2_version: str | None = None,
) -> SubtitleEngineStatus:
    model = _CHECKPOINT_BY_ID.get(checkpoint_name)
    return SubtitleEngineStatus(
        available=False,
        state="unavailable",
        reason_code=reason_code,
        reason=reason,
        checkpoint=checkpoint_name,
        revision=model.revision if model is not None else UPSTREAM_REVISION,
        device=requested_device,
        model_path=model_path,
        faster_whisper_version=faster_version,
        ctranslate2_version=ctranslate2_version,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise OSError(f"Pinned checkpoint artifact is not a regular file: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or not _same_open_file(before, opened):
            raise _ArtifactChangedError(f"File changed while opening: {path}")
        with os.fdopen(descriptor, "rb", closefd=True) as stream:
            descriptor = -1
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            after = os.fstat(stream.fileno())
        try:
            path_after = path.lstat()
        except OSError as exc:
            raise _ArtifactChangedError(f"File changed while hashing: {path}") from exc
        if (
            not stat.S_ISREG(after.st_mode)
            or not stat.S_ISREG(path_after.st_mode)
            or not _same_open_file(opened, after)
            or not _same_open_file(after, path_after)
        ):
            raise _ArtifactChangedError(f"File changed while hashing: {path}")
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    return digest.hexdigest()


_HASH_CACHE_LOCK = threading.RLock()
_HASH_CACHE: dict[tuple[object, ...], str] = {}


def _cached_sha256(path: Path) -> str:
    """Reuse a verified digest until the local file size or mtime changes."""
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise OSError(f"Pinned checkpoint artifact is not a regular file: {path.name}")
    key = (
        os.path.normcase(str(path.resolve(strict=False))),
        int(before.st_size),
        int(before.st_mtime_ns),
        int(before.st_dev),
        int(before.st_ino),
    )
    with _HASH_CACHE_LOCK:
        cached = _HASH_CACHE.get(key)
    if cached is not None:
        after_cache_hit = path.lstat()
        if not _same_open_file(before, after_cache_hit):
            raise _ArtifactChangedError(f"File changed while checking cached digest: {path}")
        return cached

    digest = _sha256(path)
    after = path.lstat()
    if not _same_open_file(before, after):
        raise _ArtifactChangedError(f"File changed while hashing: {path}")
    with _HASH_CACHE_LOCK:
        _HASH_CACHE[key] = digest
        if len(_HASH_CACHE) > 256:
            _HASH_CACHE.pop(next(iter(_HASH_CACHE)))
    return digest


def _same_open_file(left: os.stat_result, right: os.stat_result) -> bool:
    """Compare descriptor/path identity without Windows ctime's API mismatch."""
    return (
        stat.S_ISREG(left.st_mode)
        and stat.S_ISREG(right.st_mode)
        and int(left.st_size) == int(right.st_size)
        and int(left.st_mtime_ns) == int(right.st_mtime_ns)
        and int(left.st_dev) == int(right.st_dev)
        and int(left.st_ino) == int(right.st_ino)
    )


def _regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _path_is_link_or_junction(path: Path) -> bool:
    try:
        metadata = os.lstat(path)
    except OSError:
        return True
    return stat.S_ISLNK(metadata.st_mode) or bool(getattr(metadata, "st_file_attributes", 0) & 0x400)


def _has_reparse_component(path: Path) -> bool:
    current = path
    while True:
        if os.path.lexists(current) and _path_is_link_or_junction(current):
            return True
        parent = current.parent
        if parent == current:
            return False
        current = parent


def _validate_local_checkpoint(
    model_path: Path,
    checkpoint_spec: SubtitleCheckpointSpec | None = None,
    *,
    use_cache: bool = False,
) -> tuple[str, str] | None:
    """Return the first local artifact error, or ``None`` when all hashes match."""
    if checkpoint_spec is None:
        checkpoint_spec = _CHECKPOINT_BY_ID.get(model_path.name, _CHECKPOINT_BY_ID[CHECKPOINT])
    pins = _PINNED_FILE_SHA256 if checkpoint_spec.checkpoint_id == CHECKPOINT else checkpoint_spec.file_sha256
    allowed_entries = frozenset(filename for filename, _ in pins) | frozenset(
        {"nirmal-revision.txt", ".gitattributes"}
    )
    if _path_is_link_or_junction(model_path) or not model_path.is_dir():
        return "model_missing", f"Pinned checkpoint directory is missing: {model_path}"

    try:
        entries = {entry.name for entry in model_path.iterdir()}
    except OSError as exc:
        return "artifact_directory_unreadable", f"Could not inspect pinned checkpoint directory: {exc}"
    unmanifested = sorted(entries - allowed_entries)
    if unmanifested:
        return (
            "unmanifested_artifact",
            "Checkpoint contains unmanifested files or directories: " + ", ".join(unmanifested),
        )
    gitattributes = model_path / ".gitattributes"
    if os.path.lexists(gitattributes) and (
        _path_is_link_or_junction(gitattributes) or not _regular_file(gitattributes)
    ):
        return "unmanifested_artifact", "Optional .gitattributes entry must be a regular file."

    marker = model_path / "nirmal-revision.txt"
    if _path_is_link_or_junction(marker) or not _regular_file(marker):
        return (
            "revision_marker_missing",
            "Pinned checkpoint needs a regular nirmal-revision.txt containing "
            f"{checkpoint_spec.revision}.",
        )
    try:
        local_revision = marker.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        return "revision_marker_unreadable", f"Could not read local checkpoint revision marker: {exc}"
    if local_revision != checkpoint_spec.revision:
        return (
            "revision_mismatch",
            f"Local checkpoint revision {local_revision!r} does not match pinned revision "
            f"{checkpoint_spec.revision}.",
        )

    for filename, expected_hash in pins:
        artifact = model_path / filename
        if _path_is_link_or_junction(artifact) or not _regular_file(artifact):
            return "artifact_missing", f"Pinned checkpoint file is missing or not a regular file: {filename}"
        try:
            actual_hash = _cached_sha256(artifact) if use_cache else _sha256(artifact)
        except _ArtifactChangedError as exc:
            return "artifact_changed", f"Pinned checkpoint file changed while validating {filename}: {exc}"
        except OSError as exc:
            return "artifact_unreadable", f"Could not read pinned checkpoint file {filename}: {exc}"
        if not hmac.compare_digest(actual_hash, expected_hash):
            return "artifact_hash_mismatch", f"SHA-256 mismatch for pinned checkpoint file {filename}."

    return None


def _faster_whisper_source_revision() -> str | None:
    """Read PEP 610 provenance for the Git checkout or the exact release archive."""
    try:
        raw = importlib.metadata.distribution("faster-whisper").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    if raw is None:
        return None
    try:
        source = json.loads(raw)
        vcs_info = source.get("vcs_info")
    except (ValueError, AttributeError):
        return None
    if (
        vcs_info is None
        and source.get("url") == _FASTER_WHISPER_ARCHIVE
        and isinstance(source.get("archive_info"), dict)
        and "subdirectory" not in source
    ):
        return FASTER_WHISPER_SOURCE_REVISION
    commit = vcs_info.get("commit_id") if isinstance(vcs_info, dict) else None
    return commit if isinstance(commit, str) else None


def engine_status(
    model_root: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None = None,
    checkpoint: str = checkpoint,
    device: str = device,
    *,
    use_cache: bool = False,
) -> SubtitleEngineStatus:
    """Check local model/package/device readiness without loading or running a model."""
    requested_device = str(device).strip().lower()
    checkpoint_spec = _CHECKPOINT_BY_ID.get(checkpoint)
    if checkpoint_spec is None:
        return _unavailable(
            "unknown_checkpoint",
            "Checkpoint is not in the reviewed subtitle catalog; supported checkpoints are "
            + ", ".join(model.checkpoint_id for model in SUPPORTED_SUBTITLE_CHECKPOINTS)
            + ".",
            checkpoint_name=str(checkpoint),
            requested_device=requested_device,
            model_path=None,
        )
    if requested_device not in _VALID_DEVICES:
        return _unavailable(
            "unsupported_device",
            f"Device must be one of {', '.join(sorted(_VALID_DEVICES))}; got {device!r}.",
            checkpoint_name=checkpoint,
            requested_device=requested_device,
            model_path=None,
        )

    try:
        raw_roots: Sequence[str | os.PathLike[str]] = (
            _default_subtitles_roots()
            if model_root is None
            else [model_root]
            if isinstance(model_root, (str, os.PathLike))
            else model_root
        )
        if not raw_roots:
            raise ValueError("At least one subtitle model root is required")
        roots = []
        for raw_root in raw_roots:
            raw_path = Path(raw_root).expanduser()
            if _has_reparse_component(raw_path):
                raise ValueError("Model root contains a symlink or reparse point")
            roots.append(raw_path.resolve(strict=False))
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return _unavailable(
            "invalid_model_root",
            f"Local model root is invalid: {exc}",
            checkpoint_name=checkpoint,
            requested_device=requested_device,
            model_path=None,
        )
    model_path: Path | None = None
    artifact_error: tuple[str, str] | None = None
    for root in roots:
        candidate = root / checkpoint_spec.checkpoint_id
        candidate_error = _validate_local_checkpoint(candidate, checkpoint_spec, use_cache=use_cache)
        if candidate_error is None:
            model_path = candidate
            artifact_error = None
            break
        if artifact_error is None or artifact_error[0] == "model_missing":
            artifact_error = candidate_error
            model_path = candidate
    if artifact_error is not None or model_path is None:
        reason_code, reason = artifact_error or ("model_missing", "Pinned subtitle checkpoint directory is unavailable.")
        if reason_code == "model_missing":
            reason += (
                f" Download {checkpoint_spec.checkpoint_id} from Model Hub > Downloads, or place the pinned files under "
                f"<subtitle-root>/{checkpoint_spec.checkpoint_id} and configure NIRMAL_SUBTITLE_MODEL_ROOT."
            )
        return _unavailable(
            reason_code,
            reason,
            checkpoint_name=checkpoint,
            requested_device=requested_device,
            model_path=model_path,
        )

    try:
        faster_version = importlib.metadata.version("faster-whisper")
    except importlib.metadata.PackageNotFoundError:
        return _unavailable(
            "runtime_missing",
            "faster-whisper is not installed; install the nirmal-core subtitle extra.",
            checkpoint_name=checkpoint,
            requested_device=requested_device,
            model_path=model_path,
        )
    if faster_version != FASTER_WHISPER_VERSION:
        return _unavailable(
            "runtime_version_mismatch",
            f"Expected faster-whisper {FASTER_WHISPER_VERSION}; found {faster_version}.",
            checkpoint_name=checkpoint,
            requested_device=requested_device,
            model_path=model_path,
            faster_version=faster_version,
        )
    source_revision = _faster_whisper_source_revision()
    if source_revision != FASTER_WHISPER_SOURCE_REVISION:
        return _unavailable(
            "runtime_source_mismatch",
            "faster-whisper must come from the pinned source revision "
            f"{FASTER_WHISPER_SOURCE_REVISION}; found {source_revision or 'an unverified source'}. "
            "The PyPI 1.2.1 release is incompatible with PyAV 19.",
            checkpoint_name=checkpoint,
            requested_device=requested_device,
            model_path=model_path,
            faster_version=faster_version,
        )

    try:
        ctranslate2_version = importlib.metadata.version("ctranslate2")
        importlib.metadata.version("av")
    except importlib.metadata.PackageNotFoundError as exc:
        return _unavailable(
            "runtime_dependency_missing",
            f"Required faster-whisper runtime dependency {exc.name!r} is not installed.",
            checkpoint_name=checkpoint,
            requested_device=requested_device,
            model_path=model_path,
            faster_version=faster_version,
        )

    if requested_device == "cuda":
        try:
            import ctranslate2

            cuda_devices = int(ctranslate2.get_cuda_device_count())
        except Exception as exc:
            return _unavailable(
                "cuda_runtime_unavailable",
                f"CTranslate2 could not inspect CUDA devices: {exc}",
                checkpoint_name=checkpoint,
                requested_device=requested_device,
                model_path=model_path,
                faster_version=faster_version,
                ctranslate2_version=ctranslate2_version,
            )
        if cuda_devices < 1:
            return _unavailable(
                "cuda_unavailable",
                "CTranslate2 reports no visible CUDA device; install a compatible CUDA runtime or choose cpu/auto.",
                checkpoint_name=checkpoint,
                requested_device=requested_device,
                model_path=model_path,
                faster_version=faster_version,
                ctranslate2_version=ctranslate2_version,
            )

    return SubtitleEngineStatus(
        available=True,
        state="ready",
        reason_code="ready",
        reason="Pinned local checkpoint and faster-whisper runtime are available.",
        checkpoint=checkpoint,
        revision=checkpoint_spec.revision,
        device=requested_device,
        model_path=model_path,
        faster_whisper_version=faster_version,
        ctranslate2_version=ctranslate2_version,
    )


def list_subtitle_model_statuses(
    model_root: str | os.PathLike[str] | None = None,
    *,
    use_cache: bool = False,
) -> tuple[SubtitleEngineStatus, ...]:
    """Return local readiness for every reviewed subtitle checkpoint."""
    return tuple(
        engine_status(model_root=model_root, checkpoint=model.checkpoint_id, use_cache=use_cache)
        for model in SUPPORTED_SUBTITLE_CHECKPOINTS
    )


def _probe_media(source: Path) -> _MediaStreams:
    try:
        import av
    except (ImportError, OSError) as exc:
        raise SubtitleEngineError(
            "media_runtime_missing",
            f"PyAV/FFmpeg media probing is unavailable: {exc}",
        ) from exc

    try:
        with av.open(str(source), mode="r") as container:
            return _MediaStreams(
                audio_count=len(container.streams.audio),
                subtitle_count=len(container.streams.subtitles),
            )
    except Exception as exc:
        raise SubtitleEngineError(
            "media_probe_failed",
            f"Could not inspect local media {source}: {exc}",
        ) from exc


def _normalize_language(language: object) -> str | None:
    value = str(language or "").strip().replace("_", "-").lower()
    return value or None


def task_for_language(language: str) -> Literal["transcribe", "translate"]:
    """Choose English transcription or Whisper's English speech translation task."""
    normalized = _normalize_language(language)
    if normalized is None:
        raise ValueError("A detected source language is required.")
    base_language = normalized.split("-", maxsplit=1)[0]
    return "transcribe" if base_language == "en" else "translate"


def _timestamp(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


def format_srt(cues: Iterable[SubtitleCue]) -> str:
    """Format timed captions as UTF-8-ready SRT text, validating cue times."""
    blocks: list[str] = []
    for cue in cues:
        try:
            start = float(cue.start)
            end = float(cue.end)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("SRT cue timestamps must be numeric.") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
            raise ValueError("SRT cue timestamps must be finite, nonnegative, and ordered.")
        text = re.sub(
            r"\n{2,}",
            "\n",
            str(cue.text or "").replace("\r\n", "\n").replace("\r", "\n"),
        ).strip()
        if not text:
            continue
        start_ms = math.floor(start * 1000 + 0.5)
        end_ms = math.floor(end * 1000 + 0.5)
        blocks.append(
            f"{len(blocks) + 1}\n{_timestamp(start_ms)} --> {_timestamp(end_ms)}\n{text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _write_srt_sidecar(path: Path, content: str) -> None:
    """Write a UTF-8 SRT beside its output with an atomic same-directory replace."""
    _validate_sidecar_srt_path(path)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    except OSError as exc:
        raise SubtitleEngineError(
            "sidecar_write_failed",
            f"Could not atomically write subtitle sidecar {path}: {exc}",
        ) from exc
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def _validate_sidecar_srt_path(path: Path) -> None:
    if path.suffix.casefold() != ".srt":
        raise SubtitleEngineError("invalid_sidecar_path", "Subtitle sidecar path must end with .srt.")
    if not path.parent.is_dir():
        raise SubtitleEngineError(
            "sidecar_directory_missing",
            f"Subtitle sidecar directory does not exist: {path.parent}",
        )
    for candidate in (path, *path.parents):
        if _path_is_link_or_junction(candidate):
            raise SubtitleEngineError(
                "unsafe_sidecar_path",
                f"Subtitle sidecar path must not pass through a symlink or junction: {candidate}",
            )
    if path.exists() and not path.is_file():
        raise SubtitleEngineError(
            "invalid_sidecar_path",
            f"Subtitle sidecar destination is not a regular file: {path}",
        )


@cache
def _load_windows_cublas() -> object | None:
    """Keep CTranslate2's CUDA 12 DLL loaded alongside PyTorch's CUDA 13 DLLs."""
    if os.name != "nt":
        return None
    import ctypes

    try:
        package = importlib.metadata.distribution("nvidia-cublas-cu12")
    except importlib.metadata.PackageNotFoundError:
        # Custom runtimes can provide cuBLAS through the system CUDA toolkit.
        return None
    try:
        return ctypes.WinDLL(str(package.locate_file("nvidia/cublas/bin/cublas64_12.dll")))
    except (OSError, FileNotFoundError):
        return None


def generate_subtitles(
    source: str | os.PathLike[str],
    model_root: str | os.PathLike[str] | None = None,
    checkpoint: str = checkpoint,
    device: str = device,
    *,
    vad_filter: bool = False,
    source_language: str = "auto",
    task: Literal["auto", "transcribe", "translate"] = "auto",
    sidecar_srt_path: Path | None = None,
) -> SubtitleJobResult:
    """Generate timed English SRT locally, or skip when any subtitle stream exists.

    ``.srt`` contains SRT text rather than a path. The caller owns output and mux
    placement unless ``sidecar_srt_path`` is explicitly supplied. This adapter
    never downloads model files or writes source media.
    """
    if task not in ("auto", "transcribe", "translate"):
        raise ValueError("task must be 'auto', 'transcribe', or 'translate'.")
    sidecar_path = Path(sidecar_srt_path).expanduser() if sidecar_srt_path is not None else None
    if sidecar_path is not None:
        _validate_sidecar_srt_path(sidecar_path)
    try:
        source_path = Path(source).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise SubtitleEngineError("source_missing", f"Local source is unavailable: {exc}") from exc
    if not source_path.is_file():
        raise SubtitleEngineError("source_missing", f"Local source is not a regular file: {source_path}")

    media = _probe_media(source_path)
    if media.subtitle_count:
        return SubtitleJobResult(status="skipped_existing_subtitles", srt=None)
    if not media.audio_count:
        raise SubtitleEngineError("audio_stream_missing", "The local source contains no audio stream.")

    status = engine_status(model_root=model_root, checkpoint=checkpoint, device=device)
    if not status.available or status.model_path is None:
        raise SubtitleEngineError(status.reason_code, status.reason)

    try:
        from faster_whisper import WhisperModel
        from faster_whisper.audio import decode_audio
    except (ImportError, OSError) as exc:
        raise SubtitleEngineError(
            "runtime_import_failed",
            f"Could not import the pinned faster-whisper runtime: {exc}",
        ) from exc

    model = None
    try:
        if status.device in {"cuda", "auto"}:
            _load_windows_cublas()
        model = WhisperModel(
            str(status.model_path),
            device=status.device,
            compute_type="default",
            local_files_only=True,
        )
        audio = decode_audio(str(source_path))
        language_probability: float | None
        requested_language = _normalize_language(source_language)
        if requested_language is not None and requested_language != "auto":
            resolved_language = requested_language
            language_probability = None
        else:
            detected_language, language_probability, _language_probabilities = model.detect_language(audio=audio)
            resolved_language = _normalize_language(detected_language)
            if resolved_language is None:
                raise SubtitleEngineError(
                    "language_detection_failed",
                    "faster-whisper did not return a source-language code.",
                )
        selected_task = task_for_language(resolved_language) if task == "auto" else task
        transcribe_kwargs: dict[str, Any] = {
            "language": resolved_language,
            "task": selected_task,
        }
        if vad_filter:
            transcribe_kwargs["vad_filter"] = True
        segments, _info = model.transcribe(audio, **transcribe_kwargs)

        cues = (
            SubtitleCue(start=segment.start, end=segment.end, text=segment.text)
            for segment in segments
        )
        srt = format_srt(cues)
        if sidecar_path is not None and srt:
            _write_srt_sidecar(sidecar_path, srt)
        return SubtitleJobResult(
            status="generated",
            srt=srt,
            source_language=resolved_language,
            language_probability=language_probability,
            translated_to_english=selected_task == "translate",
        )
    except SubtitleEngineError:
        raise
    except Exception as exc:
        reason_code = "cuda_runtime_error" if str(device).strip().lower().startswith("cuda") else "inference_failed"
        raise SubtitleEngineError(
            reason_code,
            f"Local faster-whisper subtitle generation failed on device {device!r}: {exc}",
        ) from exc
    finally:
        del model
        gc.collect()
