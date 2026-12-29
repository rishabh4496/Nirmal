"""Pinned, HTTPS-only downloader for verified upscaler model artifacts.

Downloads only models whose provenance in :mod:`nirmal.upscale.registry` is
complete: a pinned Hugging Face repository, 40-character lowercase commit hash,
safe relative artifact filename, exact byte length, 64-character SHA-256, and
complete code/checkpoint licenses.

Guarantees:

* Only HTTPS URLs are requested, including every redirect target. Rejected
  redirects close their underlying response stream and redact query strings.
* Bytes stream into a private staging directory under ``weights_root`` and are
  hashed as they arrive. Transfers abort immediately if streamed bytes exceed
  the pinned ``expected_bytes`` or declared ``Content-Length``.
* Existing valid files matching exact size and SHA-256 return
  ``already_installed`` without any network request. Existing mismatched files
  are never overwritten.
* Verified artifacts are placed atomically via ``os.rename`` with bounded
  Windows ``PermissionError`` retries, returning ``destination_appeared`` on
  ``FileExistsError``.

Import-time behavior: only the Python standard library is imported; ``urllib``
is imported lazily when a download opens a connection.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import shutil
import stat
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from . import registry

__all__ = [
    "UpscaleDownloadProgress",
    "UpscaleDownloadResult",
    "UpscaleDownloadTransportError",
    "download_upscale_model",
]

HF_ORIGIN = "https://huggingface.co"
STAGING_PREFIX = ".nirmal-upscale-download-"
_TRANSFER_CHUNK_BYTES = 1024 * 1024
_TIMEOUT_SECONDS = 60.0
_RENAME_MAX_ATTEMPTS = 5
_RENAME_RETRY_DELAY_SECONDS = 0.05
_USER_AGENT = "nirmal-upscale-model-fetch/1"
_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_URL_QUERY_RE = re.compile(r"(https?://[^\s'\"<>?]+)\?[^\s'\"<>)]*")

Stage = Literal["downloading", "verifying", "installing"]
Status = Literal["installed", "already_installed", "cancelled", "failed"]
Opener = Callable[[str, float], Any]


class UpscaleDownloadTransportError(OSError):
    """Raised when a download URL or redirect target violates HTTPS-only policy."""


@dataclass(frozen=True)
class UpscaleDownloadProgress:
    """Progress sample emitted during download, verification, and installation."""

    stage: Stage
    model_id: str
    filename: str
    bytes_done: int
    bytes_total: int | None


ProgressCallback = Callable[[UpscaleDownloadProgress], None]


@dataclass(frozen=True)
class UpscaleDownloadResult:
    """Terminal outcome of an upscaler model download."""

    status: Status
    reason_code: str
    reason: str
    model_id: str
    artifact_path: Path | None
    sha256: str | None = None
    bytes_written: int = 0

    @property
    def ready(self) -> bool:
        """True when the verified artifact is present at ``artifact_path``."""
        return self.status in ("installed", "already_installed")


class _Failure(Exception):
    def __init__(self, reason_code: str, reason: str) -> None:
        super().__init__(reason)
        self.reason_code = reason_code
        self.reason = reason


class _Cancelled(Exception):
    pass


def _describe(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme or '<no scheme>'}://{parts.hostname or '<no host>'}"


def _redact_query_strings(text: str) -> str:
    return _URL_QUERY_RE.sub(r"\1", text)


def _close_quietly(fp: Any) -> None:
    if fp is not None:
        close = getattr(fp, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


def _require_https(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise UpscaleDownloadTransportError(f"Refusing non-HTTPS URL {_describe(url)}")


def _https_only_opener() -> Any:
    import urllib.error
    import urllib.request

    class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
            try:
                _require_https(newurl)
                return super().redirect_request(req, fp, code, msg, headers, newurl)
            except urllib.error.HTTPError:
                _close_quietly(fp)
                raise UpscaleDownloadTransportError(
                    f"Refusing redirect ({code}) to {_describe(newurl)}"
                ) from None
            except BaseException:
                _close_quietly(fp)
                raise

        def http_error_302(self, req, fp, code, msg, headers):  # type: ignore[no-untyped-def]
            try:
                return super().http_error_302(req, fp, code, msg, headers)
            except UpscaleDownloadTransportError:
                _close_quietly(fp)
                raise
            except urllib.error.HTTPError as exc:
                _close_quietly(fp)
                location = headers.get("location") or headers.get("uri") if headers else None
                target = _describe(str(location)) if location else _describe(getattr(req, "full_url", ""))
                raise UpscaleDownloadTransportError(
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
            f"Could not open pinned upscaler URL: {_redact_query_strings(str(exc))}",
        ) from exc
    try:
        _require_https(response.geturl())
    except UpscaleDownloadTransportError as exc:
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


def _raise_if_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise _Cancelled()


def _emit(
    progress: ProgressCallback | None,
    stage: Stage,
    model_id: str,
    filename: str,
    bytes_done: int,
    bytes_total: int | None,
) -> None:
    if progress is not None:
        progress(
            UpscaleDownloadProgress(
                stage=stage,
                model_id=model_id,
                filename=filename,
                bytes_done=bytes_done,
                bytes_total=bytes_total,
            )
        )


def _validate_spec(
    model_id: str,
    *,
    allow_non_safetensors: bool,
) -> tuple[registry.ModelSpec, str, str, int, str]:
    spec = registry.get_model(model_id)
    if spec is None:
        raise _Failure("unknown_model", f"Upscale model {model_id!r} is not registered.")

    required_fields = (
        "source_repository",
        "pinned_revision",
        "artifact_filename",
        "expected_bytes",
        "sha256",
        "code_license",
        "checkpoint_license",
    )
    missing = [
        field
        for field in required_fields
        if getattr(spec, field) is None
        or (isinstance(getattr(spec, field), str) and not getattr(spec, field).strip())
    ]
    if missing:
        raise _Failure(
            "unverified",
            f"Model {model_id!r} metadata is incomplete; missing: {', '.join(missing)}.",
        )

    assert spec.source_repository is not None
    assert spec.pinned_revision is not None
    assert spec.artifact_filename is not None
    assert spec.expected_bytes is not None
    assert spec.sha256 is not None

    if not _REPOSITORY_RE.fullmatch(spec.source_repository):
        raise _Failure("invalid_pin", f"Pinned repository for {model_id!r} is malformed.")
    if not _REVISION_RE.fullmatch(spec.pinned_revision):
        raise _Failure("invalid_pin", f"Pinned revision for {model_id!r} must be a 40-char commit hash.")
    if not registry._is_safe_artifact_filename(spec.artifact_filename):
        raise _Failure(
            "invalid_pin",
            f"Pinned artifact filename for {model_id!r} is not a safe relative path: {spec.artifact_filename!r}",
        )
    if type(spec.expected_bytes) is not int or spec.expected_bytes <= 0:
        raise _Failure("invalid_pin", f"Pinned expected_bytes for {model_id!r} must be a positive integer.")
    sha_lower = spec.sha256.lower()
    if not _SHA256_RE.fullmatch(sha_lower):
        raise _Failure("invalid_pin", f"Pinned SHA-256 for {model_id!r} is malformed.")
    if not allow_non_safetensors and spec.family == registry.FAST:
        if Path(spec.artifact_filename).suffix.lower() != ".safetensors":
            raise _Failure(
                "unsafe_format",
                f"Fast-family upscaler {model_id!r} must pin a .safetensors artifact.",
            )

    url = f"{HF_ORIGIN}/{spec.source_repository}/resolve/{spec.pinned_revision}/{spec.artifact_filename}"
    return spec, url, spec.artifact_filename, spec.expected_bytes, sha_lower


def _resolve_weights_root(weights_root: str | os.PathLike[str]) -> Path:
    try:
        root = Path(weights_root).expanduser().resolve(strict=False)
        root.mkdir(parents=True, exist_ok=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise _Failure("weights_root_unavailable", f"Weights root is unavailable: {exc}") from exc
    return root


def _hash_existing_file(path: Path) -> tuple[str, int] | None:
    try:
        st = path.lstat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_TRANSFER_CHUNK_BYTES):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _rename_into_place(src: Path, dst: Path) -> None:
    attempts = max(1, int(_RENAME_MAX_ATTEMPTS))
    for attempt in range(attempts):
        try:
            os.rename(src, dst)
            return
        except FileExistsError as exc:
            raise _Failure(
                "destination_appeared",
                f"{dst} appeared during the download; existing contents were left unchanged.",
            ) from exc
        except PermissionError as exc:
            if os.path.lexists(dst):
                raise _Failure(
                    "destination_appeared",
                    f"{dst} appeared during the download; existing contents were left unchanged.",
                ) from exc
            if attempt + 1 < attempts:
                if _RENAME_RETRY_DELAY_SECONDS > 0:
                    time.sleep(_RENAME_RETRY_DELAY_SECONDS * (attempt + 1))
                continue
            raise _Failure(
                "placement_failed",
                f"Could not move verified upscaler artifact into place: {exc}",
            ) from exc
        except OSError as exc:
            raise _Failure(
                "placement_failed",
                f"Could not move verified upscaler artifact into place: {exc}",
            ) from exc


def download_upscale_model(
    model_id: str,
    weights_root: str | os.PathLike[str],
    *,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    opener: Opener | None = None,
    allow_non_safetensors: bool = False,
) -> UpscaleDownloadResult:
    """Download, verify, and atomically place a pinned upscaler artifact under ``weights_root``."""
    artifact_path: Path | None = None
    staging: Path | None = None
    try:
        spec, url, rel_filename, expected_bytes, expected_sha = _validate_spec(
            model_id,
            allow_non_safetensors=allow_non_safetensors,
        )
        root = _resolve_weights_root(weights_root)
        artifact_path = root / Path(*rel_filename.split("/"))
        _raise_if_cancelled(cancel_event)

        if os.path.lexists(artifact_path):
            existing = _hash_existing_file(artifact_path)
            if existing is not None:
                existing_sha, existing_bytes = existing
                if existing_bytes == expected_bytes and hmac.compare_digest(existing_sha, expected_sha):
                    return UpscaleDownloadResult(
                        status="already_installed",
                        reason_code="ready",
                        reason="Pinned upscaler artifact is already installed and matches exact size and SHA-256.",
                        model_id=model_id,
                        artifact_path=artifact_path,
                        sha256=expected_sha,
                        bytes_written=0,
                    )
            raise _Failure(
                "existing_artifact_mismatch",
                f"Destination {artifact_path} already exists but does not match the pinned size/SHA-256. "
                "The existing file was left unchanged.",
            )

        candidate_staging = root / f"{STAGING_PREFIX}{secrets.token_hex(8)}"
        candidate_staging.mkdir()
        staging = candidate_staging

        staged_file = staging / Path(rel_filename).name
        response = _open_response(opener or _open_https, url)
        try:
            declared_total = _content_length(response)
            if declared_total is not None and declared_total != expected_bytes:
                raise _Failure(
                    "size_mismatch",
                    f"{rel_filename} declared Content-Length {declared_total} != pinned expected_bytes {expected_bytes}.",
                )
            digest = hashlib.sha256()
            received = 0
            try:
                with open(staged_file, "xb") as output:
                    while True:
                        _raise_if_cancelled(cancel_event)
                        try:
                            chunk = response.read(_TRANSFER_CHUNK_BYTES)
                        except OSError as exc:
                            raise _Failure(
                                "download_failed",
                                f"Transfer of {rel_filename} failed: {exc}",
                            ) from exc
                        if not chunk:
                            break
                        next_received = received + len(chunk)
                        if next_received > expected_bytes:
                            raise _Failure(
                                "size_mismatch",
                                f"{rel_filename} exceeded pinned expected_bytes ({expected_bytes}).",
                            )
                        output.write(chunk)
                        digest.update(chunk)
                        received = next_received
                        _emit(progress, "downloading", model_id, rel_filename, received, expected_bytes)
            except OSError as exc:
                raise _Failure("io_error", f"Could not write staged {rel_filename}: {exc}") from exc

            if received != expected_bytes:
                raise _Failure(
                    "size_mismatch",
                    f"{rel_filename} ended after {received} bytes; expected {expected_bytes}.",
                )
            _emit(progress, "verifying", model_id, rel_filename, received, expected_bytes)
            observed_sha = digest.hexdigest()
            if not hmac.compare_digest(observed_sha, expected_sha):
                raise _Failure(
                    "artifact_hash_mismatch",
                    f"SHA-256 mismatch for downloaded {rel_filename}; nothing was installed.",
                )
        finally:
            response.close()

        _raise_if_cancelled(cancel_event)
        _emit(progress, "installing", model_id, rel_filename, received, expected_bytes)
        if os.path.lexists(artifact_path):
            raise _Failure(
                "destination_appeared",
                f"{artifact_path} appeared during the download; existing contents were left unchanged.",
            )
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        _rename_into_place(staged_file, artifact_path)
        shutil.rmtree(staging, ignore_errors=True)
        staging = None

        return UpscaleDownloadResult(
            status="installed",
            reason_code="installed",
            reason=f"Pinned upscaler {spec.display_name} downloaded, verified, and installed.",
            model_id=model_id,
            artifact_path=artifact_path,
            sha256=expected_sha,
            bytes_written=received,
        )
    except _Cancelled:
        return UpscaleDownloadResult(
            status="cancelled",
            reason_code="cancelled",
            reason="Upscaler download was cancelled; partial files were removed.",
            model_id=model_id,
            artifact_path=artifact_path,
        )
    except _Failure as failure:
        return UpscaleDownloadResult(
            status="failed",
            reason_code=failure.reason_code,
            reason=failure.reason,
            model_id=model_id,
            artifact_path=artifact_path,
        )
    except OSError as exc:
        return UpscaleDownloadResult(
            status="failed",
            reason_code="io_error",
            reason=f"Upscaler download failed: {exc}",
            model_id=model_id,
            artifact_path=artifact_path,
        )
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
