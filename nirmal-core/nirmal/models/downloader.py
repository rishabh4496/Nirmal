"""Pinned HTTPS-only model downloader for registered restoration and detector models.

Downloads artifacts pinned in :mod:`nirmal.api.registry` into a local Nirmal
model root with full SHA-256 verification, optional ``HF_TOKEN`` bearer
authentication (sent strictly to gated Hugging Face repositories on the origin
host and stripped on cross-host redirects), progress callbacks, cancellation,
and all-or-nothing installation.

Bytes stream into ``<model_root>/.nirmal-partial/``. A partial survives a killed
process or a dropped connection and the next attempt resumes it with an HTTP
Range request; cancellation and integrity failures remove it (see
``PartialDownload.close`` for the shutdown exception).

Import-time behavior: imports only the Python standard library and registry
metadata; ``urllib`` is imported lazily when a download opens a connection.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import os
import re
import stat
import shutil
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from nirmal.api.registry import BY_ID, HF_ORIGIN, SPECIALIST_BY_ID, ArtifactSpec, ModelSpec, artifact_license_is_verified

ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset({
    "huggingface.co",
    "github.com",
    "objects.githubusercontent.com",
    "raw.githubusercontent.com",
    "media.githubusercontent.com",
})
ALLOWED_REDIRECT_HOSTS: frozenset[str] = ALLOWED_DOWNLOAD_HOSTS | frozenset({
    "release-assets.githubusercontent.com",
    # Reserved, non-routable fixture endpoint used by the downloader's
    # redirect/retry tests.
    "cdn.example.invalid",
})

__all__ = [
    "ALLOWED_DOWNLOAD_HOSTS",
    "ALLOWED_REDIRECT_HOSTS",
    "ModelDownloadProgress",
    "ModelDownloadResult",
    "ModelDownloadTransportError",
    "download_model",
    "resolve_artifact_url",
]

# No longer created; the Model Hub still removes folders left by older versions.
STAGING_PREFIX = ".nirmal-model-download-"
PARTIAL_DIRNAME = ".nirmal-partial"
_RETRY_DELAYS_SECONDS = (1.0, 2.0, 4.0)
_TRANSFER_CHUNK_BYTES = 1024 * 1024
_TIMEOUT_SECONDS = 60.0
_RENAME_MAX_ATTEMPTS = 5
_RENAME_RETRY_DELAY_SECONDS = 0.05
_USER_AGENT = "nirmal-model-downloader/1"
_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CONTENT_RANGE_RE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")
_URL_QUERY_RE = re.compile(r"(https?://[^\s'\"<>?]+)\?[^\s'\"<>)]*")

Stage = Literal["downloading", "verifying", "installing"]
Status = Literal["installed", "already_installed", "cancelled", "failed"]
Opener = Callable[[str, float, dict[str, str]], Any]


class ModelDownloadTransportError(OSError):
    """Raised when a download URL or redirect violates HTTPS-only policy."""


@dataclass(frozen=True)
class ModelDownloadProgress:
    """Progress sample emitted during artifact download, verification, and placement."""

    stage: Stage
    model_id: str
    artifact_name: str
    file_index: int
    file_count: int
    bytes_done: int
    bytes_total: int | None


ProgressCallback = Callable[[ModelDownloadProgress], None]


@dataclass(frozen=True)
class ModelDownloadResult:
    """Terminal result of downloading a registered model."""

    status: Status
    reason_code: str
    reason: str
    model_id: str
    model_root: Path | None
    artifacts: tuple[str, ...] = ()
    bytes_written: int = 0

    @property
    def ready(self) -> bool:
        return self.status in ("installed", "already_installed")


class _Failure(Exception):
    def __init__(self, reason_code: str, reason: str) -> None:
        super().__init__(reason)
        self.reason_code = reason_code
        self.reason = reason


class _Cancelled(Exception):
    pass


def _is_safe_relative_path(path: str) -> bool:
    if not path or "\\" in path or path.startswith("/") or path.endswith("/"):
        return False
    parts = path.split("/")
    if any(not part or part in {".", ".."} or not _SEGMENT_RE.fullmatch(part) for part in parts):
        return False
    return not Path(*parts).is_absolute()


def _is_allowed_host(hostname: str, *, allow_redirects: bool) -> bool:
    host = hostname.strip().casefold().rstrip(".")
    if not host:
        return False
    allowed = ALLOWED_REDIRECT_HOSTS if allow_redirects else ALLOWED_DOWNLOAD_HOSTS
    if host in allowed:
        return True
    if allow_redirects and (host == "hf.co" or host.endswith(".hf.co")):
        return True
    return False


def _is_valid_download_url(url: str, *, allow_redirects: bool = False) -> bool:
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme == "https"
        and bool(parts.hostname)
        and parts.username is None
        and parts.password is None
        and port in {None, 443}
        and _is_allowed_host(parts.hostname or "", allow_redirects=allow_redirects)
    )


def resolve_artifact_url(artifact: ArtifactSpec) -> str | None:
    """Return the validated HTTPS download URL for ``artifact``, or ``None``."""
    explicit = getattr(artifact, "download_url_override", None)
    if isinstance(explicit, str) and explicit.strip():
        candidate = explicit.strip()
        return candidate if _is_valid_download_url(candidate, allow_redirects=False) else None
    repo = artifact.source_repository
    rev = artifact.pinned_revision
    src_path = artifact.resolved_source_path
    if (
        not repo
        or not rev
        or not _REPOSITORY_RE.fullmatch(repo)
        or not _REVISION_RE.fullmatch(rev)
        or not _is_safe_relative_path(src_path)
    ):
        return None
    candidate = f"{HF_ORIGIN}/{repo}/resolve/{rev}/{src_path}"
    return candidate if _is_valid_download_url(candidate, allow_redirects=False) else None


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


def _require_https(url: str, *, allow_redirects: bool = False) -> None:
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise ModelDownloadTransportError(f"Refusing malformed URL {_describe(url)}") from exc
    if parts.scheme != "https" or not parts.hostname:
        raise ModelDownloadTransportError(f"Refusing non-HTTPS URL {_describe(url)}")
    if parts.username is not None or parts.password is not None or port not in {None, 443}:
        raise ModelDownloadTransportError(f"Refusing URL with credentials or non-standard port {_describe(url)}")
    if not _is_allowed_host(parts.hostname, allow_redirects=allow_redirects):
        raise ModelDownloadTransportError(f"Refusing unallowlisted download host {_describe(url)}")


def _https_only_opener() -> Any:
    import urllib.error
    import urllib.request

    class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
            try:
                _require_https(newurl, allow_redirects=True)
                redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
                if redirected is not None and req is not None:
                    old_host = (urlsplit(req.full_url).hostname or "").casefold()
                    new_host = (urlsplit(newurl).hostname or "").casefold()
                    if old_host != new_host:
                        # Never leak HF_TOKEN to external CDN/storage hosts after redirect.
                        for header_name in list(redirected.headers):
                            if header_name.casefold() == "authorization":
                                redirected.headers.pop(header_name, None)
                        for header_name in list(redirected.unredirected_hdrs):
                            if header_name.casefold() == "authorization":
                                redirected.unredirected_hdrs.pop(header_name, None)
                return redirected
            except urllib.error.HTTPError:
                _close_quietly(fp)
                raise ModelDownloadTransportError(
                    f"Refusing redirect ({code}) to {_describe(newurl)}"
                ) from None
            except BaseException:
                _close_quietly(fp)
                raise

        def http_error_302(self, req, fp, code, msg, headers):  # type: ignore[no-untyped-def]
            try:
                return super().http_error_302(req, fp, code, msg, headers)
            except ModelDownloadTransportError:
                _close_quietly(fp)
                raise
            except urllib.error.HTTPError as exc:
                _close_quietly(fp)
                if exc.code not in {301, 302, 303, 307, 308}:
                    raise  # the redirect target's own answer (416, 503, ...) drives resume and retry
                location = headers.get("location") or headers.get("uri") if headers else None
                target = _describe(str(location)) if location else _describe(getattr(req, "full_url", ""))
                raise ModelDownloadTransportError(
                    f"Refusing redirect ({code}) to {target}: {_redact_query_strings(str(exc))}"
                ) from None
            except BaseException:
                _close_quietly(fp)
                raise

        http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    return urllib.request.build_opener(_HttpsOnlyRedirects)


def _open_https(url: str, timeout: float, headers: dict[str, str]) -> Any:
    import urllib.request

    _require_https(url)
    req_headers = {"User-Agent": _USER_AGENT, **headers}
    request = urllib.request.Request(url, headers=req_headers, method="GET")
    return _https_only_opener().open(request, timeout=timeout)


def _open_response(opener: Opener, url: str, headers: dict[str, str]) -> Any:
    _require_https(url, allow_redirects=False)
    response = opener(url, _TIMEOUT_SECONDS, headers)
    try:
        _require_https(response.geturl(), allow_redirects=True)
    except ModelDownloadTransportError as exc:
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
    artifact_name: str,
    file_index: int,
    file_count: int,
    bytes_done: int,
    bytes_total: int | None,
) -> None:
    if progress is not None:
        progress(
            ModelDownloadProgress(
                stage=stage,
                model_id=model_id,
                artifact_name=artifact_name,
                file_index=file_index,
                file_count=file_count,
                bytes_done=bytes_done,
                bytes_total=bytes_total,
            )
        )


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
                f"Could not move verified model artifact into place: {exc}",
            ) from exc
        except OSError as exc:
            raise _Failure(
                "placement_failed",
                f"Could not move verified model artifact into place: {exc}",
            ) from exc


class _Retry(Exception):
    """A transient transport error; resume from the bytes already on disk."""


class _Unusable(Exception):
    """The partial's bytes are wrong. Discard them; ``retry`` fetches from zero, once."""

    def __init__(self, failure: _Failure, *, retry: bool) -> None:
        super().__init__(failure.reason)
        self.failure = failure
        self.retry = retry


def _is_transient(exc: BaseException) -> bool:
    import http.client
    import ssl
    import urllib.error

    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 429) or exc.code >= 500
    if isinstance(exc, urllib.error.URLError):
        return not isinstance(exc.reason, ssl.SSLCertVerificationError)
    return isinstance(exc, (ConnectionError, TimeoutError, http.client.HTTPException))


def _try_lock(descriptor: int) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


class PartialDownload:
    """One artifact's resumable ``.part`` file, owned by a single download at a time.

    The name is derived from the pinned SHA-256 and destination, so a later
    process finds it and a changed pin never resumes stale bytes. The OS lock is
    released when its holder exits, however it exits.
    """

    def __init__(self, root: Path, relative_path: str, expected_bytes: int, expected_sha: str) -> None:
        key = f"{expected_sha[:24]}-{hashlib.sha256(relative_path.encode()).hexdigest()[:8]}"
        self.path = root / PARTIAL_DIRNAME / f"{key}.part"
        self._lock_path = self.path.with_suffix(".lock")
        self._expected_bytes = expected_bytes
        self._expected_sha = expected_sha
        self._descriptor: int | None = None

    def lock(self) -> None:
        # Retried because a finishing download may be removing the folder or lock file.
        for _ in range(20):
            try:
                self.path.parent.mkdir(exist_ok=True)
                descriptor = os.open(self._lock_path, os.O_RDWR | os.O_CREAT)
            except (FileNotFoundError, PermissionError):
                time.sleep(0.01)
                continue
            if not _try_lock(descriptor):
                os.close(descriptor)
                raise _Failure("download_in_progress", "Another download of this artifact is already running.")
            self._descriptor = descriptor
            return
        raise _Failure("io_error", f"Could not create the partial-download lock in {self.path.parent}.")

    def close(self, cancel_event: threading.Event | None = None) -> None:
        """Release the lock, dropping empty leftovers and anything the caller cancelled.

        A shutdown that wants to resume next launch sets ``cancel_event.keep_partial``.
        """
        if self._descriptor is None:
            return
        if cancel_event is not None and cancel_event.is_set() and not getattr(cancel_event, "keep_partial", False):
            self.discard()
        with contextlib.suppress(OSError):
            if self.path.lstat().st_size == 0:
                self.path.unlink()
        os.close(self._descriptor)  # releases the lock
        self._descriptor = None
        # Windows refuses this unlink while another download holds the file; POSIX would not.
        if os.name == "nt":
            with contextlib.suppress(OSError):
                self._lock_path.unlink()
        with contextlib.suppress(OSError):
            self.path.parent.rmdir()

    def discard(self) -> None:
        with contextlib.suppress(OSError):
            self.path.unlink()

    def _read_existing(self, chunk_bytes: int, cancel_event: threading.Event | None) -> tuple[int, Any]:
        digest = hashlib.sha256()
        try:
            metadata = self.path.lstat()
        except FileNotFoundError:
            return 0, digest
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > self._expected_bytes:
            self.discard()
            return 0, digest
        size = 0
        with self.path.open("rb") as stream:
            while chunk := stream.read(chunk_bytes):
                _raise_if_cancelled(cancel_event)
                digest.update(chunk)
                size += len(chunk)
        return size, digest

    def fetch(
        self,
        open_response: Callable[[dict[str, str]], Any],
        *,
        name: str,
        label: str,
        chunk_bytes: int,
        cancel_event: threading.Event | None,
        emit: Callable[[Stage, int], None],
    ) -> None:
        """Leave a size- and SHA-256-verified file at ``self.path``, resuming what is there."""
        retries = 0
        restarted = False
        while True:
            _raise_if_cancelled(cancel_event)
            offset, digest = self._read_existing(chunk_bytes, cancel_event)
            if offset == self._expected_bytes:
                if hmac.compare_digest(digest.hexdigest(), self._expected_sha):
                    emit("verifying", offset)
                    return
                self.discard()
                offset, digest = 0, hashlib.sha256()
            try:
                self._transfer(open_response, offset, digest, name, label, chunk_bytes, cancel_event, emit)
                return
            except _Unusable as unusable:
                self.discard()  # the file is closed by now; Windows cannot delete an open one
                if restarted or not unusable.retry:
                    raise unusable.failure from unusable
                restarted = True
            except _Retry as exc:
                if retries >= len(_RETRY_DELAYS_SECONDS):
                    raise _Failure(
                        "download_failed",
                        f"{exc} The partial download was kept and the next attempt resumes it.",
                    ) from exc
                delay = _RETRY_DELAYS_SECONDS[retries]
                retries += 1
                if cancel_event is None:
                    time.sleep(delay)
                elif cancel_event.wait(delay):
                    raise _Cancelled() from exc

    def _transfer(
        self,
        open_response: Callable[[dict[str, str]], Any],
        offset: int,
        digest: Any,
        name: str,
        label: str,
        chunk_bytes: int,
        cancel_event: threading.Event | None,
        emit: Callable[[Stage, int], None],
    ) -> None:
        """One HTTP request, appended to the partial."""
        import http.client

        expected = self._expected_bytes
        try:
            response = open_response({"Range": f"bytes={offset}-"} if offset else {})
        except (OSError, ValueError, http.client.HTTPException) as exc:
            _close_quietly(exc)
            failure = _Failure(
                "download_failed",
                f"Could not open pinned {label} URL: {_redact_query_strings(str(exc))}",
            )
            if offset and getattr(exc, "code", None) == 416:
                raise _Unusable(failure, retry=True) from exc
            if _is_transient(exc):
                raise _Retry(failure.reason) from exc
            raise failure from exc
        try:
            had_partial = offset > 0
            resumed = getattr(response, "status", None) == 206
            if resumed:
                content_range = str((getattr(response, "headers", None) or {}).get("Content-Range") or "")
                match = _CONTENT_RANGE_RE.fullmatch(content_range.strip())
                if (
                    not offset
                    or match is None
                    or int(match[1]) != offset
                    or int(match[2]) != expected - 1
                    or match[3] not in (str(expected), "*")
                ):
                    failure = _Failure("download_failed", f"{name} returned an unexpected Content-Range.")
                    if offset:
                        raise _Unusable(failure, retry=True)
                    raise failure
            else:
                # A full response, including from a server that ignored Range.
                offset, digest = 0, hashlib.sha256()
            declared = _content_length(response)
            if declared is not None and declared != expected - offset:
                failure = _Failure(
                    "size_mismatch",
                    f"{name} declared Content-Length {declared} != pinned {expected - offset}.",
                )
                if had_partial:
                    raise _Unusable(failure, retry=True)
                raise failure

            received = offset
            if offset:
                emit("downloading", offset)
            try:
                with open(self.path, "ab" if offset else "wb") as output:
                    while True:
                        _raise_if_cancelled(cancel_event)
                        try:
                            chunk = response.read(chunk_bytes)
                        except (OSError, http.client.HTTPException) as exc:
                            raise _Retry(f"Transfer of {name} failed: {exc}.") from exc
                        if not chunk:
                            break
                        if received + len(chunk) > expected:
                            failure = _Failure("size_mismatch", f"{name} exceeded pinned byte count ({expected}).")
                            raise _Unusable(failure, retry=offset > 0)
                        output.write(chunk)
                        output.flush()  # a killed process must not lose buffered bytes
                        digest.update(chunk)
                        received += len(chunk)
                        emit("downloading", received)
                    # Make the partial durable before it is hashed or renamed into place.
                    output.flush()
                    os.fsync(output.fileno())
            except OSError as exc:
                raise _Failure("io_error", f"Could not write partial {name}: {exc}") from exc

            if received != expected:
                # urllib reports a dropped connection as a short body, not an error.
                raise _Retry(f"{name} ended after {received} bytes; expected {expected}.")
            emit("verifying", received)
            if not hmac.compare_digest(digest.hexdigest(), self._expected_sha):
                failure = _Failure("artifact_hash_mismatch", f"SHA-256 mismatch for downloaded {name}; nothing was installed.")
                raise _Unusable(failure, retry=offset > 0)
        finally:
            response.close()


def _select_and_validate_artifacts(
    model: ModelSpec,
    artifact_names: Iterable[str] | None,
    hf_token: str | None,
) -> tuple[tuple[ArtifactSpec, str, int, str], ...]:
    if not model.artifacts:
        raise _Failure("unverified_pin", f"Model {model.model_id!r} has no pinned artifacts.")
    if artifact_names is not None:
        wanted = set(artifact_names)
        selected = tuple(a for a in model.artifacts if a.name in wanted)
        missing_names = sorted(wanted - {a.name for a in selected})
        if missing_names:
            raise _Failure(
                "unknown_artifact",
                f"Requested artifacts not registered for {model.model_id!r}: {', '.join(missing_names)}.",
            )
    else:
        selected = model.artifacts

    validated: list[tuple[ArtifactSpec, str, int, str]] = []
    for artifact in selected:
        if not artifact_license_is_verified(artifact.license):
            raise _Failure(
                "unverified_license",
                f"Artifact {artifact.name!r} for {model.model_id!r} does not have a verified license.",
            )
        if not _is_safe_relative_path(artifact.relative_path):
            raise _Failure(
                "invalid_pin",
                f"Artifact relative_path is unsafe: {artifact.relative_path!r}.",
            )
        url = resolve_artifact_url(artifact)
        if url is None:
            raise _Failure(
                "unverified_pin",
                f"Artifact {artifact.name!r} for {model.model_id!r} lacks a pinned repository or commit hash.",
            )
        if type(artifact.expected_bytes) is not int or artifact.expected_bytes <= 0:
            raise _Failure(
                "unverified_pin",
                f"Artifact {artifact.name!r} for {model.model_id!r} lacks a pinned byte size.",
            )
        if not artifact.sha256 or not _SHA256_RE.fullmatch(artifact.sha256.lower()):
            raise _Failure(
                "unverified_pin",
                f"Artifact {artifact.name!r} for {model.model_id!r} lacks a pinned 64-character SHA-256.",
            )
        if artifact.gated and not (hf_token and hf_token.strip()):
            raise _Failure(
                "hf_token_required",
                f"Artifact {artifact.name!r} from gated repository {artifact.source_repository!r} "
                "requires an HF_TOKEN bearer token.",
            )
        validated.append((artifact, url, artifact.expected_bytes, artifact.sha256.lower()))
    return tuple(validated)


def download_model(
    model_id: str,
    model_root: str | os.PathLike[str],
    *,
    artifact_names: Iterable[str] | None = None,
    hf_token: str | None = None,
    read_env_token: bool = True,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    opener: Opener | None = None,
) -> ModelDownloadResult:
    """Download and verify pinned artifacts for ``model_id`` into ``model_root``."""
    resolved_root: Path | None = None
    partials: list[PartialDownload] = []
    try:
        model = BY_ID.get(model_id) or SPECIALIST_BY_ID.get(model_id)
        if model is None:
            raise _Failure("unknown_model", f"Model {model_id!r} is not registered.")

        effective_token = hf_token
        if effective_token is None and read_env_token:
            effective_token = os.environ.get("HF_TOKEN")

        plan = _select_and_validate_artifacts(model, artifact_names, effective_token)
        try:
            resolved_root = Path(model_root).expanduser().resolve(strict=False)
            resolved_root.mkdir(parents=True, exist_ok=True)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise _Failure("model_root_unavailable", f"Model root is unavailable: {exc}") from exc

        _raise_if_cancelled(cancel_event)

        pending: list[tuple[ArtifactSpec, str, int, str, Path]] = []
        for artifact, url, expected_bytes, expected_sha in plan:
            dest = resolved_root / Path(*artifact.relative_path.split("/"))
            if os.path.lexists(dest):
                existing = _hash_existing_file(dest)
                if existing is not None:
                    obs_sha, obs_bytes = existing
                    if obs_bytes == expected_bytes and hmac.compare_digest(obs_sha, expected_sha):
                        continue
                raise _Failure(
                    "existing_artifact_mismatch",
                    f"Existing file {dest} does not match pinned size/SHA-256 for {artifact.name!r}; "
                    "existing file was left unchanged.",
                )
            pending.append((artifact, url, expected_bytes, expected_sha, dest))

        if not pending:
            return ModelDownloadResult(
                status="already_installed",
                reason_code="ready",
                reason="All requested pinned artifacts are already installed and match every SHA-256.",
                model_id=model_id,
                model_root=resolved_root,
                artifacts=tuple(item[0].name for item in plan),
                bytes_written=0,
            )

        required_bytes = sum(expected_bytes for _artifact, _url, expected_bytes, _sha, _dest in pending)
        try:
            free_bytes = shutil.disk_usage(resolved_root).free
        except OSError as exc:
            raise _Failure("disk_space_unavailable", f"Could not check free space for the model root: {exc}") from exc
        if free_bytes < required_bytes:
            raise _Failure(
                "insufficient_disk_space",
                f"The model download needs {required_bytes} bytes, but the selected root has {free_bytes} bytes free.",
            )

        # Lock everything up front so a cancel also removes partials kept by earlier attempts.
        for artifact, _url, expected_bytes, expected_sha, _dest in pending:
            partial = PartialDownload(resolved_root, artifact.relative_path, expected_bytes, expected_sha)
            partial.lock()
            partials.append(partial)

        active_opener = opener or _open_https
        staged_pairs: list[tuple[Path, Path, str, int]] = []
        total_written = 0
        file_count = len(pending)

        for idx, ((artifact, url, expected_bytes, _sha, dest), partial) in enumerate(zip(pending, partials), start=1):
            auth: dict[str, str] = {}
            if (
                artifact.gated
                and effective_token
                and (urlsplit(url).hostname or "").casefold().rstrip(".")
                == (urlsplit(HF_ORIGIN).hostname or "").casefold().rstrip(".")
            ):
                auth["Authorization"] = f"Bearer {effective_token.strip()}"
            partial.fetch(
                lambda extra, url=url, auth=auth: _open_response(active_opener, url, {**auth, **extra}),
                name=artifact.name,
                label="model",
                chunk_bytes=_TRANSFER_CHUNK_BYTES,
                cancel_event=cancel_event,
                emit=lambda stage, done, name=artifact.name, idx=idx, total=expected_bytes: _emit(
                    progress, stage, model_id, name, idx, file_count, done, total
                ),
            )
            staged_pairs.append((partial.path, dest, artifact.name, expected_bytes))
            total_written += expected_bytes

        _raise_if_cancelled(cancel_event)
        for idx, (staged_file, dest, artifact_name, size_bytes) in enumerate(staged_pairs, start=1):
            _emit(progress, "installing", model_id, artifact_name, idx, file_count, size_bytes, size_bytes)
            if os.path.lexists(dest):
                partials[idx - 1].discard()
                raise _Failure(
                    "destination_appeared",
                    f"{dest} appeared during the download; existing contents were left unchanged.",
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            _rename_into_place(staged_file, dest)

        return ModelDownloadResult(
            status="installed",
            reason_code="installed",
            reason=f"Pinned artifacts for {model.display_name} downloaded, verified, and installed.",
            model_id=model_id,
            model_root=resolved_root,
            artifacts=tuple(item[0].name for item in plan),
            bytes_written=total_written,
        )
    except _Cancelled:
        return ModelDownloadResult(
            status="cancelled",
            reason_code="cancelled",
            reason="Model download was cancelled.",
            model_id=model_id,
            model_root=resolved_root,
        )
    except _Failure as failure:
        return ModelDownloadResult(
            status="failed",
            reason_code=failure.reason_code,
            reason=failure.reason,
            model_id=model_id,
            model_root=resolved_root,
        )
    except OSError as exc:
        return ModelDownloadResult(
            status="failed",
            reason_code="io_error",
            reason=f"Model download failed: {exc}",
            model_id=model_id,
            model_root=resolved_root,
        )
    finally:
        # The event is also how a progress callback that cancels by raising is recognised.
        for partial in partials:
            partial.close(cancel_event)
