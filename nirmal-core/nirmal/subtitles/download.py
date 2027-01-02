"""Pinned, HTTPS-only downloader for the subtitle checkpoint.

The source, revision, file names, sizes and SHA-256 values are pinned in
:mod:`nirmal.subtitles.engine` for each supported checkpoint.

Guarantees:

* Only HTTPS URLs are requested, including every redirect target.
* File names come only from the pinned table and must be plain file names, so a
  name cannot escape the checkpoint directory. Invalid pins fail before any
  request is sent.
* Files stay in the model root's ``.nirmal-partial`` directory across transport
  failures and shutdown. Only after every size and SHA-256 matches do we stage
  them in a private directory, retaining the partials until installation.
* The complete staged checkpoint must pass the same readiness validator that
  ``engine_status`` uses. Only then is the staging directory renamed to the
  checkpoint path in one step. An existing destination is never overwritten: a
  ready checkpoint is reported as installed, and anything else is left untouched.

Import-time behavior: only the standard library is imported, and the HTTP
transport is created lazily when a download starts. Importing this module
performs no network access and loads no ``huggingface_hub`` code.

Downloading does not establish the model license. The license stays as the
upstream model card declares it (``engine.MODEL_LICENSE``). This module does not
set, read, or change any license status.
"""

from __future__ import annotations

import inspect
import os
import re
import secrets
import shutil
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from nirmal.models.downloader import PartialDownload, _Cancelled, _content_length, _Failure

from . import engine

__all__ = [
    "CheckpointDownloadResult",
    "DownloadProgress",
    "DownloadTransportError",
    "download_checkpoint",
]

HF_ORIGIN = "https://huggingface.co"
REVISION_MARKER = "nirmal-revision.txt"
STAGING_PREFIX = ".faster-whisper-small.download-"
_TRANSFER_CHUNK_BYTES = 1024 * 1024
_MAX_FILE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety ceiling when Content-Length is absent
_RENAME_MAX_ATTEMPTS = 5
_RENAME_RETRY_DELAY_SECONDS = 0.05
_TIMEOUT_SECONDS = 60.0
_USER_AGENT = "nirmal-subtitle-checkpoint-fetch/1"
_FILENAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_REPOSITORY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_REVISION_RE = re.compile(r"[0-9a-f]{40}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_URL_QUERY_RE = re.compile(r"(https?://[^\s'\"<>?]+)\?[^\s'\"<>)]*")

Stage = Literal["downloading", "verifying", "installing"]
Status = Literal["installed", "already_installed", "cancelled", "failed"]
Opener = Callable[..., Any]  # (url, timeout), optionally with headers


class DownloadTransportError(OSError):
    """A URL is not HTTPS, so the download refuses to continue."""


@dataclass(frozen=True)
class DownloadProgress:
    """One progress sample. ``bytes_total`` is ``None`` when the size is unknown."""

    stage: Stage
    filename: str
    file_index: int
    file_count: int
    bytes_done: int
    bytes_total: int | None


ProgressCallback = Callable[[DownloadProgress], None]


@dataclass(frozen=True)
class CheckpointDownloadResult:
    """Terminal outcome. ``model_path`` is the destination whether or not it was written."""

    status: Status
    reason_code: str
    reason: str
    model_path: Path | None
    files: tuple[str, ...] = ()
    bytes_written: int = 0

    @property
    def ready(self) -> bool:
        """True when the checkpoint at ``model_path`` passed the readiness validator."""
        return self.status in ("installed", "already_installed")


def download_checkpoint(
    model_root: str | os.PathLike[str] | None = None,
    *,
    checkpoint: str = engine.CHECKPOINT,
    checkpoint_id: str | None = None,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    opener: Opener | None = None,
) -> CheckpointDownloadResult:
    """Install a cataloged pinned subtitle checkpoint under ``model_root``.

    Returns ``already_installed`` without any request when the destination is a
    ready checkpoint. Returns ``failed`` without touching an existing destination
    when it is not ready. User cancellation removes partial files. Shutdown
    sets ``cancel_event.keep_partial`` to retain them for the next launch.
    Exceptions from ``progress`` propagate after staged files are removed.

    ``opener(url, timeout_seconds)`` returns a response with ``headers``,
    ``read(size)``, ``geturl()``, and ``close()``. Openers accepting ``headers``
    can resume with Range. Legacy two-argument openers restart the file.
    """
    model_path: Path | None = None
    try:
        if checkpoint_id is not None and checkpoint != engine.CHECKPOINT and checkpoint != checkpoint_id:
            raise _Failure(
                "unknown_checkpoint",
                "Pass either checkpoint or checkpoint_id, not two different checkpoint ids.",
            )
        selected_checkpoint = checkpoint_id if checkpoint_id is not None else checkpoint
        checkpoint_spec = engine._CHECKPOINT_BY_ID.get(selected_checkpoint)
        if checkpoint_spec is None:
            raise _Failure(
                "unknown_checkpoint",
                "Checkpoint is not in the reviewed subtitle catalog; supported checkpoints are "
                + ", ".join(model.checkpoint_id for model in engine.SUPPORTED_SUBTITLE_CHECKPOINTS)
                + ".",
            )
        pins = _validated_pins(selected_checkpoint)
        root = _resolve_model_root(
            engine._default_subtitles_root() if model_root is None else model_root
        )
        model_path = root / selected_checkpoint
        if os.path.lexists(model_path):
            _raise_if_cancelled(cancel_event)
            error = engine._validate_local_checkpoint(model_path, checkpoint_spec)
            if error is None:
                return CheckpointDownloadResult(
                    status="already_installed",
                    reason_code="ready",
                    reason="Pinned checkpoint is already installed and matches every pinned hash.",
                    model_path=model_path,
                    files=_names(pins),
                )
            code, message = error
            raise _Failure(
                code,
                f"Destination {model_path} exists but is not a ready checkpoint: {message} "
                "The existing destination was left unchanged.",
            )

        staging_prefix = (
            STAGING_PREFIX
            if selected_checkpoint == engine.CHECKPOINT
            else f".{selected_checkpoint}.download-"
        )
        staging = root / f"{staging_prefix}{secrets.token_hex(8)}"
        with _stage_pinned_files(
            staging,
            pins,
            progress=progress,
            cancel_event=cancel_event,
            opener=opener or _open_https,
            checkpoint_id=selected_checkpoint,
        ) as written:
            _write_revision_marker(staging, selected_checkpoint)
            error = engine._validate_local_checkpoint(staging, checkpoint_spec)
            if error is not None:
                code, message = error
                raise _Failure(code, f"Staged checkpoint failed readiness validation: {message}")

            _raise_if_cancelled(cancel_event)
            if os.path.lexists(model_path):
                raise _Failure(
                    "destination_appeared",
                    f"{model_path} appeared during the download; the new contents were left unchanged "
                    "and the staged copy was discarded.",
                )
            _rename_staging_into_place(staging, model_path)
        return CheckpointDownloadResult(
            status="installed",
            reason_code="installed",
            reason="Pinned checkpoint downloaded, verified, and placed; readiness validation passed.",
            model_path=model_path,
            files=_names(pins),
            bytes_written=written,
        )
    except _Cancelled:
        return CheckpointDownloadResult(
            status="cancelled",
            reason_code="cancelled",
            reason="Checkpoint download was cancelled.",
            model_path=model_path,
        )
    except _Failure as failure:
        return CheckpointDownloadResult(
            status="failed",
            reason_code=failure.reason_code,
            reason=failure.reason,
            model_path=model_path,
        )
    except OSError as exc:
        return CheckpointDownloadResult(
            status="failed",
            reason_code="io_error",
            reason=f"Checkpoint download failed: {exc}",
            model_path=model_path,
        )


def _validated_pins(checkpoint_id: str = engine.CHECKPOINT) -> tuple[tuple[str, str], ...]:
    checkpoint_spec = engine._CHECKPOINT_BY_ID.get(checkpoint_id)
    if checkpoint_spec is None:
        raise _Failure("unknown_checkpoint", f"Unknown subtitle checkpoint {checkpoint_id!r}.")
    if not _REPOSITORY_RE.fullmatch(checkpoint_spec.source_repository):
        raise _Failure("invalid_pin", "Pinned repository identifier is malformed.")
    if not _REVISION_RE.fullmatch(checkpoint_spec.revision):
        raise _Failure("invalid_pin", "Pinned revision must be a 40-character lowercase commit hash.")
    pins = (
        tuple(engine._PINNED_FILE_SHA256)
        if checkpoint_spec.checkpoint_id == engine.CHECKPOINT
        else tuple(checkpoint_spec.file_sha256)
    )
    if not pins:
        raise _Failure("invalid_pin", "No pinned checkpoint files are declared.")
    sizes = dict(checkpoint_spec.file_sizes)
    if len(sizes) != len(checkpoint_spec.file_sizes):
        raise _Failure("invalid_pin", "Duplicate file size pin.")
    seen: set[str] = set()
    for filename, digest in pins:
        if (
            not _FILENAME_RE.fullmatch(filename)
            or Path(filename).name != filename
            or filename == REVISION_MARKER
            or filename in seen
        ):
            raise _Failure("invalid_pin", f"Pinned file name is not an allowed plain file name: {filename!r}")
        if not _SHA256_RE.fullmatch(digest):
            raise _Failure("invalid_pin", f"Pinned SHA-256 for {filename} is malformed.")
        size = sizes.get(filename)
        if type(size) is not int or size <= 0:
            raise _Failure("invalid_pin", f"Missing or invalid pinned size for {filename}.")
        seen.add(filename)
    return pins


def _resolve_model_root(model_root: str | os.PathLike[str]) -> Path:
    try:
        root = Path(model_root).expanduser().resolve(strict=False)
        root.mkdir(parents=True, exist_ok=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise _Failure("model_root_unavailable", f"Local model root is unavailable: {exc}") from exc
    return root


def _names(pins: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    return tuple(filename for filename, _ in pins)


def _pinned_url(filename: str, checkpoint_id: str = engine.CHECKPOINT) -> str:
    checkpoint_spec = engine._CHECKPOINT_BY_ID[checkpoint_id]
    return (
        f"{HF_ORIGIN}/{checkpoint_spec.source_repository}/resolve/"
        f"{checkpoint_spec.revision}/{filename}"
    )


def _describe(url: str) -> str:
    """Return scheme and host only, so signed query strings never reach messages."""
    parts = urlsplit(url)
    return f"{parts.scheme or '<no scheme>'}://{parts.hostname or '<no host>'}"


def _redact_query_strings(text: str) -> str:
    """Strip query strings from any URLs appearing in error text."""
    return _URL_QUERY_RE.sub(r"\1", text)


def _close_quietly(fp: Any) -> None:
    if fp is not None:
        close = getattr(fp, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


def _rename_staging_into_place(staging: Path, destination: Path) -> None:
    """Move ``staging`` to ``destination`` with bounded Windows PermissionError retries."""
    attempts = max(1, int(_RENAME_MAX_ATTEMPTS))
    for attempt in range(attempts):
        try:
            os.rename(staging, destination)
            return
        except FileExistsError as exc:
            raise _Failure(
                "destination_appeared",
                f"{destination} appeared during the download; the new contents were left unchanged "
                "and the staged copy was discarded.",
            ) from exc
        except PermissionError as exc:
            if os.path.lexists(destination):
                raise _Failure(
                    "destination_appeared",
                    f"{destination} appeared during the download; the new contents were left unchanged "
                    "and the staged copy was discarded.",
                ) from exc
            if attempt + 1 < attempts:
                if _RENAME_RETRY_DELAY_SECONDS > 0:
                    time.sleep(_RENAME_RETRY_DELAY_SECONDS * (attempt + 1))
                continue
            raise _Failure(
                "placement_failed",
                f"Could not move the verified checkpoint into place: {exc}",
            ) from exc
        except OSError as exc:
            raise _Failure(
                "placement_failed",
                f"Could not move the verified checkpoint into place: {exc}",
            ) from exc


def _require_https(url: str) -> None:
    try:
        parts = urlsplit(url)
        hostname = parts.hostname
        username = parts.username
        password = parts.password
        port = parts.port
    except ValueError as exc:
        raise DownloadTransportError("Refusing a malformed HTTPS URL.") from exc
    if parts.scheme != "https" or not hostname:
        raise DownloadTransportError(f"Refusing non-HTTPS URL {_describe(url)}")
    if (
        username is not None
        or password is not None
        or parts.fragment
        or "#" in url
        or port not in (None, 443)
    ):
        raise DownloadTransportError(f"Refusing unsafe HTTPS URL {_describe(url)}")


def _https_only_opener() -> Any:
    """Build a urllib opener whose redirects must also stay on HTTPS.

    urllib is imported here, not at module import, so importing this module never
    loads the network stack.
    """
    import urllib.error
    import urllib.request

    class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
            try:
                _require_https(newurl)
                return super().redirect_request(req, fp, code, msg, headers, newurl)
            except urllib.error.HTTPError:
                _close_quietly(fp)
                raise DownloadTransportError(
                    f"Refusing redirect ({code}) to {_describe(newurl)}"
                ) from None
            except BaseException:
                _close_quietly(fp)
                raise

        def http_error_302(self, req, fp, code, msg, headers):  # type: ignore[no-untyped-def]
            try:
                return super().http_error_302(req, fp, code, msg, headers)
            except DownloadTransportError:
                _close_quietly(fp)
                raise
            except urllib.error.HTTPError as exc:
                _close_quietly(fp)
                # The CDN can reject Range or be temporarily unavailable. Preserve
                # its status for PartialDownload, including across redirect chains.
                if exc.code >= 400:
                    raise
                location = headers.get("location") or headers.get("uri") if headers else None
                target = _describe(str(location)) if location else _describe(getattr(req, "full_url", ""))
                raise DownloadTransportError(
                    f"Refusing redirect ({code}) to {target}: {_redact_query_strings(str(exc))}"
                ) from None
            except BaseException:
                _close_quietly(fp)
                raise

        http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    return urllib.request.build_opener(_HttpsOnlyRedirects)


def _open_https(url: str, timeout: float, headers: dict[str, str] | None = None) -> Any:
    import urllib.request

    _require_https(url)
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, **(headers or {})}, method="GET")
    return _https_only_opener().open(request, timeout=timeout)


def _open_response(opener: Opener, url: str, headers: dict[str, str] | None = None) -> Any:
    try:
        _require_https(url)
    except DownloadTransportError as exc:
        raise _Failure("download_failed", str(exc)) from exc
    try:
        accepts_headers = "headers" in inspect.signature(opener).parameters
    except (TypeError, ValueError):
        accepts_headers = False
    response = opener(url, _TIMEOUT_SECONDS, **({"headers": headers or {}} if accepts_headers else {}))
    try:
        _require_https(response.geturl())
        # Some injected openers return error responses instead of raising like urllib.
        status = getattr(response, "status", None)
        if isinstance(status, int) and status >= 400:
            from urllib.error import HTTPError

            raise HTTPError(url, status, "Checkpoint request failed", response.headers, None)
        return _CheckpointResponse(response)
    except DownloadTransportError as exc:
        _close_quietly(response)
        raise _Failure("download_failed", str(exc)) from exc
    except BaseException:
        _close_quietly(response)
        raise


class _CheckpointResponse:
    """Keep the checkpoint transport's size ceiling and clean-EOF requirement."""

    def __init__(self, response: Any) -> None:
        self._response = response
        self.status = getattr(response, "status", None)
        self.headers = getattr(response, "headers", None)
        self._length = _content_length(response)
        if self._length is not None and self._length > _MAX_FILE_BYTES:
            raise _Failure("size_mismatch", "Checkpoint response exceeds the download safety limit.")
        self._received = 0

    def read(self, size: int) -> bytes:
        if self._received == self._length:
            return b""
        chunk = self._response.read(size)
        self._received += len(chunk)
        if self._received > _MAX_FILE_BYTES:
            raise _Failure("size_mismatch", "Checkpoint response exceeds the download safety limit.")
        # Withhold the last chunk until EOF. Otherwise a reset on the final read
        # leaves a full-length partial that the next retry treats as complete.
        if self._received == self._length and self._response.read(1):
            raise _Failure("size_mismatch", "Checkpoint response exceeded its declared length.")
        return chunk

    def close(self) -> None:
        _close_quietly(self._response)


@contextmanager
def _stage_pinned_files(
    staging: Path,
    pins: Sequence[tuple[str, str]],
    *,
    progress: ProgressCallback | None,
    cancel_event: threading.Event | None,
    opener: Opener,
    checkpoint_id: str = engine.CHECKPOINT,
) -> Iterator[int]:
    sizes = dict(engine._CHECKPOINT_BY_ID[checkpoint_id].file_sizes)
    partials: list[PartialDownload] = []
    keep = False
    try:
        # Own all files until the checkpoint is complete. A user cancel also
        # clears partials for files we haven't reached on this attempt.
        for filename, sha256 in pins:
            partial = PartialDownload(staging.parent, f"{checkpoint_id}/{filename}", sizes[filename], sha256)
            partial.lock()
            partials.append(partial)

        for index, ((filename, _), partial) in enumerate(zip(pins, partials), start=1):
            url = _pinned_url(filename, checkpoint_id)
            partial.fetch(
                lambda headers, url=url: _open_response(opener, url, headers),
                name=filename,
                label="checkpoint",
                chunk_bytes=_TRANSFER_CHUNK_BYTES,
                cancel_event=cancel_event,
                emit=lambda stage, done, name=filename, index=index: _emit(
                    progress, stage, name, index, len(pins), done, sizes[name]
                ),
            )

        _raise_if_cancelled(cancel_event)
        _emit(progress, "installing", REVISION_MARKER, len(pins), len(pins), 0, None)
        _raise_if_cancelled(cancel_event)
        # Keep the verified files and their locks through validation and the
        # directory rename. A killed process can resume even during validation.
        staging.mkdir()
        try:
            for (filename, _), partial in zip(pins, partials):
                _raise_if_cancelled(cancel_event)
                try:
                    os.link(partial.path, staging / filename)
                except OSError:
                    # Removable drives (e.g. exFAT) may not support hard links.
                    with partial.path.open("rb") as source, (staging / filename).open("xb") as target:
                        shutil.copyfileobj(source, target, _TRANSFER_CHUNK_BYTES)
                        target.flush()
                        os.fsync(target.fileno())
            yield sum(sizes[name] for name, _ in pins)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    except _Failure as failure:
        keep = failure.reason_code in ("download_failed", "download_in_progress")
        raise
    except BaseException:
        # The hub can raise from progress on shutdown rather than returning
        # control to fetch. Let close() distinguish shutdown from user cancel.
        keep = cancel_event is not None and cancel_event.is_set()
        raise
    finally:
        for partial in partials:
            if not keep:
                partial.discard()
            partial.close(cancel_event)


def _write_revision_marker(staging: Path, checkpoint_id: str = engine.CHECKPOINT) -> None:
    checkpoint_spec = engine._CHECKPOINT_BY_ID[checkpoint_id]
    with open(staging / REVISION_MARKER, "x", encoding="utf-8", newline="\n") as marker:
        marker.write(f"{checkpoint_spec.revision}\n")
        marker.flush()
        os.fsync(marker.fileno())


def _emit(
    progress: ProgressCallback | None,
    stage: Stage,
    filename: str,
    file_index: int,
    file_count: int,
    bytes_done: int,
    bytes_total: int | None,
) -> None:
    if progress is not None:
        progress(
            DownloadProgress(
                stage=stage,
                filename=filename,
                file_index=file_index,
                file_count=file_count,
                bytes_done=bytes_done,
                bytes_total=bytes_total,
            )
        )


def _raise_if_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise _Cancelled()
