"""Pinned, HTTPS-only downloader for the subtitle checkpoint.

The source is the checkpoint pinned in :mod:`nirmal.subtitles.engine`: the
``Systran/faster-whisper-small`` repository at ``UPSTREAM_REVISION``, with the
allowlisted file names and SHA-256 values in ``_PINNED_FILE_SHA256``.

Guarantees:

* Only HTTPS URLs are requested, including every redirect target.
* File names come only from the pinned table and must be plain file names, so a
  name cannot escape the checkpoint directory. Invalid pins fail before any
  request is sent.
* Bytes stream into a private staging directory under the model root. Each file
  is hashed as it arrives and must match its pin before it takes its final name.
* The complete staged checkpoint must pass the same readiness validator that
  ``engine_status`` uses. Only then is the staging directory renamed to the
  checkpoint path in one step. An existing destination is never overwritten: a
  ready checkpoint is reported as installed, and anything else is left untouched.
* No byte sizes are pinned in ``engine.py``, so size checking is limited to
  matching the server's ``Content-Length`` when one is sent without content
  encoding.

Import-time behavior: only the standard library is imported, and the HTTP
transport is created lazily when a download starts. Importing this module
performs no network access and loads no ``huggingface_hub`` code.

Downloading does not establish the model license. The license stays as the
upstream model card declares it (``engine.MODEL_LICENSE``). This module does not
set, read, or change any license status.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import shutil
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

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
Opener = Callable[[str, float], Any]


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


class _Failure(Exception):
    def __init__(self, reason_code: str, reason: str) -> None:
        super().__init__(reason)
        self.reason_code = reason_code
        self.reason = reason


class _Cancelled(Exception):
    pass


def download_checkpoint(
    model_root: str | os.PathLike[str] = engine.local_model_root,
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
    when it is not ready. ``cancelled`` removes all partial files. A callback
    exception from ``progress`` propagates after staged files are removed.

    ``opener(url, timeout_seconds)`` returns a response with ``headers``,
    ``read(size)``, ``geturl()``, and ``close()``. Production code omits it; tests
    inject one so they never touch the network.
    """
    model_path: Path | None = None
    staging: Path | None = None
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
        root = _resolve_model_root(model_root)
        model_path = root / selected_checkpoint
        _raise_if_cancelled(cancel_event)

        if os.path.lexists(model_path):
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
        candidate_staging = root / f"{staging_prefix}{secrets.token_hex(8)}"
        candidate_staging.mkdir()
        staging = candidate_staging
        written = _stage_pinned_files(
            staging,
            pins,
            progress=progress,
            cancel_event=cancel_event,
            opener=opener or _open_https,
            checkpoint_id=selected_checkpoint,
        )
        _raise_if_cancelled(cancel_event)
        _write_revision_marker(staging, selected_checkpoint)
        _emit(progress, "installing", REVISION_MARKER, len(pins), len(pins), 0, None)
        error = engine._validate_local_checkpoint(staging, checkpoint_spec)
        if error is not None:
            code, message = error
            raise _Failure(code, f"Staged checkpoint failed readiness validation: {message}")

        if os.path.lexists(model_path):
            raise _Failure(
                "destination_appeared",
                f"{model_path} appeared during the download; the new contents were left unchanged "
                "and the staged copy was discarded.",
            )
        _rename_staging_into_place(staging, model_path)
        staging = None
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
            reason="Checkpoint download was cancelled; partial files were removed.",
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
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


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
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise DownloadTransportError(f"Refusing non-HTTPS URL {_describe(url)}")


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


def _open_https(url: str, timeout: float) -> Any:
    import urllib.request

    _require_https(url)
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT}, method="GET")
    return _https_only_opener().open(request, timeout=timeout)


def _open_response(opener: Opener, url: str) -> Any:
    try:
        _require_https(url)
        response = opener(url, _TIMEOUT_SECONDS)
    except (OSError, ValueError) as exc:
        raise _Failure(
            "download_failed",
            f"Could not open pinned checkpoint URL: {_redact_query_strings(str(exc))}",
        ) from exc
    try:
        _require_https(response.geturl())
    except DownloadTransportError as exc:
        response.close()
        raise _Failure("download_failed", str(exc)) from exc
    return response


def _content_length(response: Any) -> int | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    encoding = str(headers.get("Content-Encoding") or "identity").strip().lower()
    if encoding not in ("", "identity"):
        return None
    raw = headers.get("Content-Length")
    if raw is None:
        return None
    text = str(raw).strip()
    return int(text) if text.isascii() and text.isdigit() else None


def _stage_pinned_files(
    staging: Path,
    pins: Sequence[tuple[str, str]],
    *,
    progress: ProgressCallback | None,
    cancel_event: threading.Event | None,
    opener: Opener,
    checkpoint_id: str = engine.CHECKPOINT,
) -> int:
    file_count = len(pins)
    written = 0
    for index, (filename, expected_sha256) in enumerate(pins, start=1):
        _raise_if_cancelled(cancel_event)
        response = _open_response(opener, _pinned_url(filename, checkpoint_id))
        try:
            total = _content_length(response)
            if total is not None and total > _MAX_FILE_BYTES:
                raise _Failure(
                    "size_mismatch",
                    f"{filename} declared Content-Length {total} exceeds safety cap {_MAX_FILE_BYTES}.",
                )
            digest = hashlib.sha256()
            received = 0
            part = staging / f"{filename}.part"
            try:
                with open(part, "xb") as output:
                    while True:
                        _raise_if_cancelled(cancel_event)
                        try:
                            chunk = response.read(_TRANSFER_CHUNK_BYTES)
                        except OSError as exc:
                            raise _Failure(
                                "download_failed",
                                f"Transfer of {filename} failed: {exc}",
                            ) from exc
                        if not chunk:
                            break
                        next_received = received + len(chunk)
                        if total is not None and next_received > total:
                            raise _Failure(
                                "size_mismatch",
                                f"{filename} exceeded declared Content-Length of {total} bytes.",
                            )
                        if total is None and next_received > _MAX_FILE_BYTES:
                            raise _Failure(
                                "size_mismatch",
                                f"{filename} exceeded maximum allowed download size of {_MAX_FILE_BYTES} bytes.",
                            )
                        output.write(chunk)
                        digest.update(chunk)
                        received = next_received
                        _emit(progress, "downloading", filename, index, file_count, received, total)
            except OSError as exc:
                raise _Failure("io_error", f"Could not write staged {filename}: {exc}") from exc
            if total is not None and received != total:
                raise _Failure(
                    "size_mismatch",
                    f"{filename} ended after {received} bytes; the server declared {total}.",
                )
            _emit(progress, "verifying", filename, index, file_count, received, total)
            if not hmac.compare_digest(digest.hexdigest(), expected_sha256):
                raise _Failure(
                    "artifact_hash_mismatch",
                    f"SHA-256 mismatch for downloaded {filename}; nothing was installed.",
                )
            os.replace(part, staging / filename)
            written += received
        finally:
            response.close()
    return written


def _write_revision_marker(staging: Path, checkpoint_id: str = engine.CHECKPOINT) -> None:
    checkpoint_spec = engine._CHECKPOINT_BY_ID[checkpoint_id]
    with open(staging / REVISION_MARKER, "x", encoding="utf-8", newline="\n") as marker:
        marker.write(f"{checkpoint_spec.revision}\n")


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
