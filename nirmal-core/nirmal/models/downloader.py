"""Pinned HTTPS-only model downloader for registered restoration and detector models.

Downloads artifacts pinned in :mod:`nirmal.api.registry` into a local Nirmal
model root with full SHA-256 verification, optional ``HF_TOKEN`` bearer
authentication (sent strictly to gated Hugging Face repositories on the origin
host and stripped on cross-host redirects), progress callbacks, cancellation,
and atomic staging.

Import-time behavior: imports only the Python standard library and registry
metadata; ``urllib`` is imported lazily when a download opens a connection.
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

STAGING_PREFIX = ".nirmal-model-download-"
_TRANSFER_CHUNK_BYTES = 1024 * 1024
_TIMEOUT_SECONDS = 60.0
_RENAME_MAX_ATTEMPTS = 5
_RENAME_RETRY_DELAY_SECONDS = 0.05
_USER_AGENT = "nirmal-model-downloader/1"
_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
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
    try:
        _require_https(url, allow_redirects=False)
        response = opener(url, _TIMEOUT_SECONDS, headers)
    except (OSError, ValueError) as exc:
        raise _Failure(
            "download_failed",
            f"Could not open pinned model URL: {_redact_query_strings(str(exc))}",
        ) from exc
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
    staging: Path | None = None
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

        candidate_staging = resolved_root / f"{STAGING_PREFIX}{secrets.token_hex(8)}"
        candidate_staging.mkdir()
        staging = candidate_staging

        active_opener = opener or _open_https
        staged_pairs: list[tuple[Path, Path, str, int]] = []
        total_written = 0
        file_count = len(pending)

        for idx, (artifact, url, expected_bytes, expected_sha, dest) in enumerate(pending, start=1):
            _raise_if_cancelled(cancel_event)
            headers: dict[str, str] = {}
            if artifact.gated and effective_token:
                headers["Authorization"] = f"Bearer {effective_token.strip()}"
            response = _open_response(active_opener, url, headers)
            try:
                declared_total = _content_length(response)
                if declared_total is not None and declared_total != expected_bytes:
                    raise _Failure(
                        "size_mismatch",
                        f"{artifact.name} declared Content-Length {declared_total} != pinned {expected_bytes}.",
                    )
                staged_file = staging / f"{idx:03d}-{Path(artifact.relative_path).name}.part"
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
                                    f"Transfer of {artifact.name} failed: {exc}",
                                ) from exc
                            if not chunk:
                                break
                            next_received = received + len(chunk)
                            if next_received > expected_bytes:
                                raise _Failure(
                                    "size_mismatch",
                                    f"{artifact.name} exceeded pinned byte count ({expected_bytes}).",
                                )
                            output.write(chunk)
                            digest.update(chunk)
                            received = next_received
                            _emit(progress, "downloading", model_id, artifact.name, idx, file_count, received, expected_bytes)
                except OSError as exc:
                    raise _Failure("io_error", f"Could not write staged {artifact.name}: {exc}") from exc

                if received != expected_bytes:
                    raise _Failure(
                        "size_mismatch",
                        f"{artifact.name} ended after {received} bytes; expected {expected_bytes}.",
                    )
                _emit(progress, "verifying", model_id, artifact.name, idx, file_count, received, expected_bytes)
                if not hmac.compare_digest(digest.hexdigest(), expected_sha):
                    raise _Failure(
                        "artifact_hash_mismatch",
                        f"SHA-256 mismatch for downloaded {artifact.name}; nothing was installed.",
                    )
                staged_pairs.append((staged_file, dest, artifact.name, received))
                total_written += received
            finally:
                response.close()

        _raise_if_cancelled(cancel_event)
        for idx, (staged_file, dest, artifact_name, size_bytes) in enumerate(staged_pairs, start=1):
            _emit(progress, "installing", model_id, artifact_name, idx, file_count, size_bytes, size_bytes)
            if os.path.lexists(dest):
                raise _Failure(
                    "destination_appeared",
                    f"{dest} appeared during the download; existing contents were left unchanged.",
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            _rename_into_place(staged_file, dest)

        shutil.rmtree(staging, ignore_errors=True)
        staging = None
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
            reason="Model download was cancelled; partial files were removed.",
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
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
