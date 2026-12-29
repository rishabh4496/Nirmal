"""Hash-gated faster-whisper adapter for local timed SRT generation.

Readiness checks inspect local files and installed package/device metadata only.
They never instantiate a model or run inference.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.metadata
import json
import math
import os
import stat
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

CHECKPOINT = "faster-whisper-small"
FASTER_WHISPER_VERSION = "1.2.1"
# The version string alone is ambiguous: the PyPI 1.2.1 release passes
# metadata_errors to av.open(), which PyAV 19 rejects. This git commit is the
# same 1.2.1 package with the PyAV 19 gate, so readiness requires it.
FASTER_WHISPER_SOURCE_REVISION = "2ce7f9d7a9fbe315a5804a33bf7224d42e101174"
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
_VALID_DEVICES = frozenset({"auto", "cpu", "cuda"})
_CHECKPOINT_HASH_CACHE_LIMIT = 512
_CHECKPOINT_HASH_CACHE: dict[Path, tuple[tuple[Path, int, int, int | None, int, int], str]] = {}
_CHECKPOINT_HASH_CACHE_LOCK = threading.Lock()
_PINNED_CHECKPOINT_FILES = frozenset(filename for filename, _ in _PINNED_FILE_SHA256)
_ALLOWED_CHECKPOINT_ENTRIES = _PINNED_CHECKPOINT_FILES | frozenset(
    {"nirmal-revision.txt", ".gitattributes"}
)

local_model_root = Path(__file__).resolve().parents[2] / "models" / "subtitles"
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
    return SubtitleEngineStatus(
        available=False,
        state="unavailable",
        reason_code=reason_code,
        reason=reason,
        checkpoint=checkpoint_name,
        revision=UPSTREAM_REVISION,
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


def _stat_identity(path: Path, info: os.stat_result) -> tuple[Path, int, int, int | None, int, int]:
    return (
        path.absolute(),
        int(info.st_size),
        int(info.st_mtime_ns),
        int(info.st_ctime_ns) if hasattr(info, "st_ctime_ns") else None,
        int(info.st_dev),
        int(info.st_ino),
    )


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


def _file_identity(path: Path) -> tuple[Path, int, int, int | None, int, int]:
    """Return metadata used to decide whether a cached file digest is reusable.

    This detects changes visible through the path's file identity, device/inode,
    size, modification time, or (where supplied by the platform) change time.
    It cannot detect a content change that deliberately preserves all of those
    metadata values.
    """
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"Pinned checkpoint artifact is not a regular file: {path.name}")
    return _stat_identity(path, info)


def _cached_sha256(path: Path) -> str:
    """Hash once per observable file identity, rechecking identity after reads."""
    for _attempt in range(2):
        identity = _file_identity(path)
        cache_key = identity[0]
        with _CHECKPOINT_HASH_CACHE_LOCK:
            cached = _CHECKPOINT_HASH_CACHE.get(cache_key)
            if cached is not None and cached[0] == identity:
                return cached[1]

        try:
            digest = _sha256(path)
            identity_after_hash = _file_identity(path)
        except _ArtifactChangedError:
            with _CHECKPOINT_HASH_CACHE_LOCK:
                _CHECKPOINT_HASH_CACHE.pop(cache_key, None)
            continue
        except OSError:
            with _CHECKPOINT_HASH_CACHE_LOCK:
                _CHECKPOINT_HASH_CACHE.pop(cache_key, None)
            raise
        if identity_after_hash == identity:
            with _CHECKPOINT_HASH_CACHE_LOCK:
                cached = _CHECKPOINT_HASH_CACHE.get(cache_key)
                if cached is not None and cached[0] == identity:
                    return cached[1]
                if _CHECKPOINT_HASH_CACHE_LIMIT > 0:
                    if cache_key not in _CHECKPOINT_HASH_CACHE:
                        while len(_CHECKPOINT_HASH_CACHE) >= _CHECKPOINT_HASH_CACHE_LIMIT:
                            _CHECKPOINT_HASH_CACHE.pop(next(iter(_CHECKPOINT_HASH_CACHE)))
                    _CHECKPOINT_HASH_CACHE[cache_key] = (identity, digest)
            return digest

        with _CHECKPOINT_HASH_CACHE_LOCK:
            _CHECKPOINT_HASH_CACHE.pop(cache_key, None)

    raise _ArtifactChangedError(f"File changed while hashing: {path}")


def _regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _validate_local_checkpoint(model_path: Path) -> tuple[str, str] | None:
    """Return the first local artifact error, or ``None`` when all hashes match."""
    if not model_path.is_dir() or model_path.is_symlink():
        return "model_missing", f"Pinned checkpoint directory is missing: {model_path}"

    try:
        entries = {entry.name for entry in model_path.iterdir()}
    except OSError as exc:
        return "artifact_directory_unreadable", f"Could not inspect pinned checkpoint directory: {exc}"
    unmanifested = sorted(entries - _ALLOWED_CHECKPOINT_ENTRIES)
    if unmanifested:
        return (
            "unmanifested_artifact",
            "Checkpoint contains unmanifested files or directories: " + ", ".join(unmanifested),
        )
    gitattributes = model_path / ".gitattributes"
    if os.path.lexists(gitattributes) and not _regular_file(gitattributes):
        return "unmanifested_artifact", "Optional .gitattributes entry must be a regular file."

    marker = model_path / "nirmal-revision.txt"
    if not _regular_file(marker):
        return (
            "revision_marker_missing",
            f"Pinned checkpoint needs a regular nirmal-revision.txt containing {UPSTREAM_REVISION}.",
        )
    try:
        local_revision = marker.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        return "revision_marker_unreadable", f"Could not read local checkpoint revision marker: {exc}"
    if local_revision != UPSTREAM_REVISION:
        return (
            "revision_mismatch",
            f"Local checkpoint revision {local_revision!r} does not match pinned revision {UPSTREAM_REVISION}.",
        )

    for filename, expected_hash in _PINNED_FILE_SHA256:
        artifact = model_path / filename
        if not _regular_file(artifact):
            return "artifact_missing", f"Pinned checkpoint file is missing or not a regular file: {filename}"
        try:
            actual_hash = _cached_sha256(artifact)
        except _ArtifactChangedError as exc:
            return "artifact_changed", f"Pinned checkpoint file changed while validating {filename}: {exc}"
        except OSError as exc:
            return "artifact_unreadable", f"Could not read pinned checkpoint file {filename}: {exc}"
        if not hmac.compare_digest(actual_hash, expected_hash):
            return "artifact_hash_mismatch", f"SHA-256 mismatch for pinned checkpoint file {filename}."

    return None


def _faster_whisper_source_revision() -> str | None:
    """Return the installed faster-whisper git commit, or None when it is not a git install."""
    try:
        raw = importlib.metadata.distribution("faster-whisper").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    if raw is None:
        return None
    try:
        vcs_info = json.loads(raw).get("vcs_info")
    except (ValueError, AttributeError):
        return None
    commit = vcs_info.get("commit_id") if isinstance(vcs_info, dict) else None
    return commit if isinstance(commit, str) else None


def engine_status(
    model_root: str | os.PathLike[str] = local_model_root,
    checkpoint: str = checkpoint,
    device: str = device,
) -> SubtitleEngineStatus:
    """Check local model/package/device readiness without loading or running a model."""
    requested_device = str(device).strip().lower()
    if checkpoint != CHECKPOINT:
        return _unavailable(
            "unknown_checkpoint",
            f"Only the reviewed checkpoint {CHECKPOINT!r} is supported.",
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
        root = Path(model_root).expanduser().resolve(strict=False)
    except (OSError, TypeError, ValueError) as exc:
        return _unavailable(
            "invalid_model_root",
            f"Local model root is invalid: {exc}",
            checkpoint_name=checkpoint,
            requested_device=requested_device,
            model_path=None,
        )
    model_path = root / CHECKPOINT
    artifact_error = _validate_local_checkpoint(model_path)
    if artifact_error is not None:
        reason_code, reason = artifact_error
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
            f"{FASTER_WHISPER_SOURCE_REVISION}; found {source_revision or 'a non-git install'}. "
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
        revision=UPSTREAM_REVISION,
        device=requested_device,
        model_path=model_path,
        faster_whisper_version=faster_version,
        ctranslate2_version=ctranslate2_version,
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
        text = str(cue.text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            continue
        start_ms = math.floor(start * 1000 + 0.5)
        end_ms = math.floor(end * 1000 + 0.5)
        blocks.append(
            f"{len(blocks) + 1}\n{_timestamp(start_ms)} --> {_timestamp(end_ms)}\n{text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def generate_subtitles(
    source: str | os.PathLike[str],
    model_root: str | os.PathLike[str] = local_model_root,
    checkpoint: str = checkpoint,
    device: str = device,
) -> SubtitleJobResult:
    """Generate timed English SRT locally, or skip when any subtitle stream exists.

    ``.srt`` contains SRT text rather than a path. The caller owns output and mux
    placement. This adapter never downloads model files or writes source media.
    """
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

    try:
        model = WhisperModel(
            str(status.model_path),
            device=status.device,
            compute_type="default",
            local_files_only=True,
        )
        # Decode once, detect language from those samples, then choose the
        # correct Whisper task. Passing the language explicitly prevents a
        # second detection pass inside transcribe; retain the first detector's
        # confidence because faster-whisper reports 1.0 for explicit language.
        audio = decode_audio(str(source_path))
        detected_language, language_probability, _language_probabilities = model.detect_language(audio=audio)
        source_language = _normalize_language(detected_language)
        if source_language is None:
            raise SubtitleEngineError(
                "language_detection_failed",
                "faster-whisper did not return a source-language code.",
            )
        task = task_for_language(source_language)
        segments, _info = model.transcribe(
            audio,
            language=source_language,
            task=task,
        )

        cues = (
            SubtitleCue(start=segment.start, end=segment.end, text=segment.text)
            for segment in segments
        )
        return SubtitleJobResult(
            status="generated",
            srt=format_srt(cues),
            source_language=source_language,
            language_probability=language_probability,
            translated_to_english=task == "translate",
        )
    except SubtitleEngineError:
        raise
    except Exception as exc:
        reason_code = "cuda_runtime_error" if str(device).strip().lower() == "cuda" else "inference_failed"
        raise SubtitleEngineError(
            reason_code,
            f"Local faster-whisper subtitle generation failed on device {device!r}: {exc}",
        ) from exc
