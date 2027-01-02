"""Authenticated local HTTP and WebSocket API."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import logging
import os
import re
import secrets
import shutil
import stat
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from urllib.parse import parse_qsl

from fastapi import Depends, FastAPI, Header, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from nirmal import __version__
from nirmal.core import (
    CapacityError,
    ConflictError,
    EventEnvelope,
    JobCreateRequest,
    JobStore,
    ModelArtifactRecord,
    NirmalError,
    NotFoundError,
    PrerequisiteUnavailableError,
    RevisionConflictError,
    SpanPatch,
    ValidationFailure,
)
from nirmal.core.gpu_preflight import probe_gpu_preflight
from nirmal.core.paths import is_safe_local_path
from nirmal.core.models_v2 import (
    CONVERT_MODES,
    RESTORATION_MODES,
    SUBTITLE_MODES,
    UNSUPPORTED_V2_MODES,
    VIDEO_REQUIRED_MODES,
    BatchCreateRequest,
    DiscardRequest,
    JobCreateV2Request,
    RestorationSettings,
    SegmentationSettings,
    SubtitleSettings,
    UpscaleSettings,
    mode_validation_field,
    validate_upscale_against_model,
)
from nirmal.muxer.subtitles import resolve_subtitle_container

from .capabilities import SUBTITLE_CHECKPOINTS, CapabilityCache
from .jobs import GpuWorkGate, ScanJobDispatcher, _restore_worker
from .lora import create_lora_router
from .model_hub import LocalRuntime, ModelHub, ModelHubError, create_model_hub_router, detector_reason_for_root
from .preview import (
    STAGE_UPLOAD_MAX_BYTES,
    StageUploadTooLarge,
    create_preview_router,
    shutdown_preview_resources,
    start_preview_resources,
)
from .registry import (
    BY_ID,
    REGISTRY,
    RESTORATION_MODEL_IDS,
    ArtifactSpec,
    ModelSpec,
    artifact_license_is_verified,
    model_descriptor,
    verify_specialist_artifact,
)
from .v2_dispatch import V2Executor, V2JobDispatcher, V2SubmissionFailed, V2WorkerUnavailable
from .v2_executor import ProductionV2Executor
from nirmal.core.log_buffer import get_process_log_buffer, install_asyncio_exception_handler

logger = logging.getLogger(__name__)

DEFAULT_BODY_LIMIT = 1024 * 1024
WS_AUTH_TIMEOUT_SECONDS = 3.0
WS_QUEUE_SIZE = 256
UUID4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
# Keep candidate suffixes aligned with the Studio picker filter in
# nirmal-studio/src-tauri/src/upscale_picker.rs; probe and color checks decide validity.
VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".m2ts", ".wmv")
REFERENCE_FACE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
REFERENCE_FACE_MAX_BYTES = 25 * 1024 * 1024
IDENTITY_SPECIALIST_IDS = ("yunet-2023mar", "arcface-w600k-r50", "hyperswap-1a-256", "xseg-3")


class StillImageRestoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    input_path: str = Field(min_length=1, max_length=4096)
    output_path: str = Field(min_length=1, max_length=4096)
    performance_mode: Literal["turbo_trt", "balanced", "cinema"] = "turbo_trt"
    restore_general_enabled: bool = True
    face_enhancement_enabled: bool = True
    face_backend: Literal["auto", "codeformer", "gfpgan", "off"] = "auto"
    face_identity_lock_enabled: bool = False
    allow_non_commercial_identity_models: bool = False
    output_format: Literal["lossless", "match_input"] = "lossless"
    face_fidelity: float = Field(default=0.7, ge=0.0, le=1.0)
    reference_face_path: str | None = Field(default=None, min_length=1, max_length=4096)
    detect_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    restoration_model_id: str | None = None
    blur_rescue_enabled: bool = True
    blur_backend: Literal["auto", "restormer_defocus", "restormer_motion", "off"] = "auto"
    upscale_enabled: bool = False
    upscale_model_id: str | None = None
    scale_factor: float = Field(default=2.0, gt=0.0, le=4.0)
    roi_box: tuple[float, float, float, float] | None = None
    lora_modules: list[dict[str, Any]] = Field(default_factory=list)


def _validate_reference_face_file(value: str) -> str:
    """Resolve a bounded local image and reject reparse-point traversal."""
    if len(value) > 4096 or not is_safe_local_path(value):
        raise ValueError("reference_face_path must be an absolute local path no longer than 4096 characters")
    path = Path(value)
    if path.suffix.casefold() not in REFERENCE_FACE_EXTENSIONS:
        raise ValueError("reference_face_path must point to a PNG, JPEG, or WebP image")
    try:
        if _has_reparse_component(path):
            raise ValueError("reference_face_path must not traverse symbolic links or reparse points")
        resolved = path.resolve(strict=True)
        metadata = resolved.stat()
    except ValueError:
        raise
    except (OSError, RuntimeError):
        raise ValueError("reference_face_path must resolve to an existing local image file") from None
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("reference_face_path must resolve to a regular image file")
    if metadata.st_size > REFERENCE_FACE_MAX_BYTES:
        raise ValueError("reference_face_path image must be no larger than 25 MiB")
    return str(resolved)


def _validate_still_image_paths(input_value: str, output_value: str) -> tuple[str, str]:
    """Validate local still-image paths before invoking the image restorer."""
    from nirmal.restore.image_restorer import SUPPORTED_IMAGE_EXTENSIONS

    for label, value in (("input_path", input_value), ("output_path", output_value)):
        if not value or not value.strip() or not is_safe_local_path(value):
            raise ValueError(f"{label} must be a local filesystem path")

    source_candidate = Path(input_value).expanduser()
    destination_candidate = Path(output_value).expanduser()
    if source_candidate.suffix.casefold() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError("input_path must use a supported still-image extension")
    if destination_candidate.suffix.casefold() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError("output_path must use a supported still-image extension")
    if _has_reparse_component(source_candidate):
        raise ValueError("input_path must not traverse symbolic links or reparse points")
    if _has_reparse_component(destination_candidate):
        raise ValueError("output_path must not traverse symbolic links or reparse points")
    try:
        source_metadata = os.lstat(source_candidate)
        if not stat.S_ISREG(source_metadata.st_mode):
            raise ValueError("input_path must resolve to a regular image file")
        source = source_candidate.resolve(strict=True)
        destination = destination_candidate.resolve(strict=False)
    except ValueError:
        raise
    except (OSError, RuntimeError):
        raise ValueError("input_path must resolve to an existing local image file") from None
    if source == destination:
        raise ValueError("input_path and output_path must be different files")
    return str(source), str(destination)


def _unverified_identity_specialists(roots: list[Path]) -> list[str]:
    return [
        model_id
        for model_id in IDENTITY_SPECIALIST_IDS
        if not any(
            verify_specialist_artifact(registered_id, root)
            for root in roots
            for registered_id in (
                ("yunet-2023mar", "yunet-face-router")
                if model_id == "yunet-2023mar"
                else (model_id,)
            )
        )
    ]


def _redact_reference_face_paths(value: Any) -> Any:
    """Copy public API payloads while replacing private reference paths with presence only."""
    if isinstance(value, dict):
        result = {
            key: _redact_reference_face_paths(item)
            for key, item in value.items()
            if key != "reference_face_path"
        }
        if "reference_face_path" in value:
            result["has_reference_face"] = bool(value.get("reference_face_path"))
        return result
    if isinstance(value, list):
        return [_redact_reference_face_paths(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_reference_face_paths(item) for item in value]
    return value


class _ApiFault(Exception):
    def __init__(self, status: int, code: str, message: str, retryable: bool = False, details: dict[str, Any] | None = None):
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details or {}


class _StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _ImportBody(_StrictBody):
    root_path: str = Field(min_length=1, max_length=4096)


class _CredentialBody(_StrictBody):
    token: str = Field(min_length=1, max_length=8192)


def _error_content(code: str, message: str, retryable: bool = False, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "retryable": retryable, "details": details or {}}}


def _websocket_error_content(
    protocol_version: int,
    code: str,
    message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "protocol_version": protocol_version,
        "type": "error",
        "error": _error_content(code, message, retryable, details)["error"],
    }


def _header_values(scope: dict[str, Any], name: bytes) -> list[bytes]:
    return [value for key, value in scope.get("headers", []) if key.lower() == name]


_ORIGIN_RE = re.compile(r"^(https?)://(tauri\.localhost|localhost|127\.0\.0\.1)(:[0-9]{1,5})?$")
CORS_ALLOWED_METHODS = ("GET", "HEAD", "POST")
CORS_V1_ALLOWED_METHODS = ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE")
CORS_LEGACY_RESPONSE_METHODS = ("GET", "POST")
CORS_ALLOWED_REQUEST_HEADERS = ("authorization", "content-type")
CORS_EXTENDED_REQUEST_HEADERS = ("accept", "x-nirmal-token", "range", "x-nirmal-filename")
CORS_EXPOSE_HEADERS = b"Accept-Ranges, Content-Range, Content-Length"
CORS_MAX_AGE_SECONDS = 600


def _validated_allowed_origin(value: str | None) -> str | None:
    """Accept exactly one webview origin: Tauri production or dev, never a wildcard.

    Accepted shapes are ``http(s)://tauri.localhost``, ``http(s)://localhost`` and an
    optional decimal port. Anything else, including ``*``, paths, or userinfo, fails
    closed at startup so a misconfigured launch cannot widen the CORS boundary.
    """
    if value is None or value == "":
        return None
    match = _ORIGIN_RE.fullmatch(value)
    if match is None:
        raise ValueError("NIRMAL_ALLOWED_ORIGIN must be one exact http(s) Tauri or localhost origin.")
    port = match.group(3)
    if port is not None and not 1 <= int(port[1:]) <= 65535:
        raise ValueError("NIRMAL_ALLOWED_ORIGIN has an invalid port.")
    return value


def _cors_headers(origin: str) -> list[tuple[bytes, bytes]]:
    return [(b"access-control-allow-origin", origin.encode("ascii")), (b"vary", b"Origin")]


def _error_response(
    send: Callable[..., Any],
    status: int,
    code: str,
    message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> Any:
    body = json.dumps(_error_content(code, message, retryable, details), separators=(",", ":")).encode("utf-8")

    async def respond() -> None:
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(body)).encode("ascii")),
                *(extra_headers or []),
            ],
        })
        await send({"type": "http.response.body", "body": body})

    return respond()


class _SecurityMiddleware:
    """ASGI boundary: authentication and peer checks precede routing and body parsing."""

    def __init__(
        self,
        app: Any,
        *,
        session_token: str,
        bound_port: int,
        allowed_origins: tuple[str, ...] | None,
        max_body_bytes: int,
    ) -> None:
        self.app = app
        self._token = session_token.encode("utf-8")
        self._hosts = (
            f"127.0.0.1:{bound_port}".encode("ascii"),
            f"localhost:{bound_port}".encode("ascii"),
        )
        self._origins = tuple(origin.encode("utf-8") for origin in allowed_origins) if allowed_origins is not None else None
        self._max_body_bytes = max_body_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        kind = scope["type"]
        if kind not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        host_headers = _header_values(scope, b"host")
        origins = _header_values(scope, b"origin")
        host_ok = len(host_headers) == 1 and any(
            secrets.compare_digest(host_headers[0].lower(), allowed_host) for allowed_host in self._hosts
        )
        origin_ok = not origins or (
            len(origins) == 1
            and self._origins is not None
            and any(secrets.compare_digest(origins[0], allowed) for allowed in self._origins)
        )

        if kind == "websocket":
            query = scope.get("query_string", b"")
            try:
                has_query_token = any(key.casefold() == "token" for key, _ in parse_qsl(query.decode("ascii", errors="strict"), keep_blank_values=True))
            except (UnicodeDecodeError, ValueError):
                has_query_token = True
            if not host_ok or not origin_ok or has_query_token:
                await send({"type": "websocket.close", "code": 1008})
                return
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        is_stage_upload = (
            scope.get("method", "").upper() == "POST"
            and path == "/api/v1/preview/stage-upload"
        )
        body_limit = STAGE_UPLOAD_MAX_BYTES if is_stage_upload else self._max_body_bytes
        is_v1_path = path.startswith("/api/v1/")
        is_v2_path = path.startswith("/api/v2/")
        allowed_origin_header = origins[0] if (is_v1_path or is_v2_path) and origin_ok and len(origins) == 1 else None

        async def send_cors(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (key, b"application/json; charset=utf-8") if key.lower() == b"content-type" and value == b"application/json"
                    else (key, value)
                    for key, value in message.get("headers", [])
                ]
                if allowed_origin_header is not None:
                    if not any(key.lower() == b"access-control-allow-origin" for key, _ in headers):
                        headers.append((b"access-control-allow-origin", allowed_origin_header))
                    if not any(key.lower() == b"access-control-expose-headers" for key, _ in headers):
                        headers.append((b"access-control-expose-headers", CORS_EXPOSE_HEADERS))
                    vary = next((value for key, value in headers if key.lower() == b"vary"), b"")
                    vary_tokens = {token.strip().lower() for token in vary.split(b",")}
                    if b"origin" not in vary_tokens:
                        headers.append((b"vary", vary + (b", " if vary else b"") + b"Origin"))
                message = {**message, "headers": headers}
            await send(message)

        if not host_ok:
            await _error_response(send_cors, 400, "host_rejected", "The Host header is not the bound loopback endpoint.")
            return
        if not origin_ok:
            await _error_response(send_cors, 403, "origin_rejected", "The Origin header is not allowed.")
            return

        if (is_v1_path or is_v2_path) and scope.get("method", "").upper() == "OPTIONS":
            requested_method = _header_values(scope, b"access-control-request-method")
            requested_headers = _header_values(scope, b"access-control-request-headers")
            requested_header_names = {
                item.strip().lower()
                for value in requested_headers
                for item in value.decode("ascii", "replace").split(",")
                if item.strip()
            }
            allowed_methods = CORS_ALLOWED_METHODS if is_v2_path else CORS_V1_ALLOWED_METHODS
            base_headers = (
                CORS_ALLOWED_REQUEST_HEADERS
                if is_v2_path
                else ("authorization", "content-type", "accept", "last-event-id")
            )
            allowed_headers = tuple(dict.fromkeys((*base_headers, *CORS_EXTENDED_REQUEST_HEADERS)))
            method_ok = len(requested_method) == 1 and requested_method[0].decode("ascii", "replace").upper() in allowed_methods
            headers_ok = requested_header_names <= set(allowed_headers)
            if not method_ok or not headers_ok:
                await _error_response(send_cors, 403, "cors_rejected", "The requested method or header is not allowed.")
                return
            response_allow_headers = list(base_headers) + [
                header for header in CORS_EXTENDED_REQUEST_HEADERS if header in requested_header_names and header not in base_headers
            ]
            # Keep the long-standing GET preflight response stable while returning
            # every method needed by clients that explicitly request another method.
            response_methods = (
                CORS_LEGACY_RESPONSE_METHODS
                if requested_method and requested_method[0].decode("ascii", "replace").upper() in CORS_LEGACY_RESPONSE_METHODS
                else allowed_methods
            )
            await send_cors({
                "type": "http.response.start",
                "status": 204,
                "headers": [
                    (b"vary", b"Origin, Access-Control-Request-Method, Access-Control-Request-Headers"),
                    (b"access-control-allow-methods", ", ".join(response_methods).encode("ascii")),
                    (b"access-control-allow-headers", ", ".join(name.title() for name in response_allow_headers).encode("ascii")),
                    (b"access-control-max-age", str(CORS_MAX_AGE_SECONDS).encode("ascii")),
                    (b"content-length", b"0"),
                ],
            })
            await send_cors({"type": "http.response.body", "body": b""})
            return

        is_preview_media_stream = (
            scope.get("method", "").upper() in {"GET", "HEAD"}
            and path.startswith("/api/v1/preview/stream/")
            and len(path) >= len("/api/v1/preview/stream/") + 32
        )
        authorization = _header_values(scope, b"authorization")
        presented: bytes | None = None
        if len(authorization) == 1 and authorization[0].startswith(b"Bearer "):
            presented = authorization[0][7:]
        if not is_preview_media_stream and (presented is None or not secrets.compare_digest(presented, self._token)):
            await _error_response(send_cors, 401, "unauthorized", "A valid bearer token is required.")
            return

        for key, value in scope.get("headers", []):
            if key.lower() == b"content-length":
                try:
                    if int(value) > body_limit:
                        code = "payload_too_large" if is_stage_upload else "request_too_large"
                        message = "Staged uploads are limited to 512 MiB." if is_stage_upload else "The request body is too large."
                        await _error_response(send_cors, 413, code, message)
                        return
                except ValueError:
                    await _error_response(send_cors, 400, "validation_error", "The Content-Length header is malformed.")
                    return

        if is_stage_upload:
            byte_count = 0

            async def counted_receive() -> dict[str, Any]:
                nonlocal byte_count
                message = await receive()
                if message["type"] == "http.request":
                    byte_count += len(message.get("body", b""))
                    if byte_count > body_limit:
                        raise StageUploadTooLarge()
                return message

            await self.app(scope, counted_receive, send_cors)
            return

        chunks: list[bytes] = []
        byte_count = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            byte_count += len(chunk)
            if byte_count > self._max_body_bytes:
                await _error_response(send_cors, 413, "request_too_large", "The request body is too large.")
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break

        body = b"".join(chunks)
        delivered = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send_cors)


def _json_body(model: type[BaseModel]) -> Any:
    """Validate the raw JSON body.

    FastAPI validates already decoded Python objects, where strict models reject the
    strings and arrays that JSON uses for enums and tuples.
    """

    async def parse(request: Request) -> Any:
        try:
            return model.model_validate_json(await request.body())
        except ValidationError as exc:
            errors = [dict(error) for error in exc.errors(include_url=False, include_context=False, include_input=False)]
            raise RequestValidationError(errors) from None

    return Depends(parse)


def _v2_json_body(model: type[BaseModel]) -> Any:
    """Parse strict v2 JSON and keep its documented 422 validation status."""
    async def parse(request: Request) -> Any:
        raw_body = await request.body()
        try:
            return model.model_validate_json(raw_body)
        except ValidationError as exc:
            errors = [dict(error) for error in exc.errors(include_url=False, include_context=False, include_input=False)]
            field = _error_field(errors)
            messages = [str(error.get("msg", "")).removeprefix("Value error, ") for error in errors]
            message = messages[0] if messages else "The request is invalid."
            if any(
                "face_identity_lock_enabled requires allow_non_commercial_identity_models=true" in item
                for item in messages
            ):
                raise _ApiFault(
                    409,
                    "identity_model_license_acceptance_required",
                    "Face identity lock requires acknowledgement of the non-commercial identity model terms.",
                    details={"reason_code": "identity_model_license_acceptance_required"},
                ) from None
            if field is None and (" requires " in message or "only valid for subtitle modes" in message):
                try:
                    parsed = json.loads(raw_body)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    field = mode_validation_field(
                        parsed.get("mode"),
                        restoration_settings=parsed.get("restoration_settings"),
                        upscale=parsed.get("upscale"),
                        subtitle=parsed.get("subtitle"),
                        profile_id=parsed.get("profile_id"),
                    )
            if field is None:
                for name, path in (
                    ("profile_id", "profile_id"),
                    ("segmentation", "segmentation"),
                    ("device_policy", "upscale.device_policy"),
                    ("device_ids", "upscale.device_ids"),
                    ("tile_size", "upscale.tile_size"),
                    ("subtitle", "subtitle"),
                    ("restoration_settings", "restoration_settings"),
                    ("restoration toggle", "restoration_settings"),
                    ("upscale", "upscale"),
                ):
                    if name in message:
                        field = path
                        break
            raise _ApiFault(422, "validation_error", message, details={"field": field} if field else {}) from None
    return Depends(parse)


_V1_IMPORT_BODY = _json_body(_ImportBody)
_V1_CREDENTIAL_BODY = _json_body(_CredentialBody)
_V1_JOB_BODY = _json_body(JobCreateRequest)
_V1_SPAN_PATCH_BODY = _json_body(SpanPatch)
_V2_BATCH_BODY = _v2_json_body(BatchCreateRequest)
_V2_JOB_BODY = _v2_json_body(JobCreateV2Request)
_V2_IMAGE_RESTORE_BODY = _v2_json_body(StillImageRestoreRequest)
_V2_DISCARD_BODY = _v2_json_body(DiscardRequest)


def _pydantic_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return jsonable_encoder(value)


def _error_field(errors: list[dict[str, Any]]) -> str | None:
    if not errors:
        return None
    if errors[0].get("type") == "json_invalid":  # its location is a byte offset
        return None
    loc = list(errors[0].get("loc", ()))
    # Pydantic inserts the union tag; the wire path is selection.end, not selection.range.end.
    if len(loc) > 1 and loc[0] == "selection" and loc[1] in {"whole", "range", "start_duration"}:
        loc.pop(1)
    return ".".join(str(part) for part in loc) or None


def _safe_core_details(details: Any) -> dict[str, Any]:
    if not isinstance(details, dict):
        return {}
    result: dict[str, Any] = {}
    field = details.get("field")
    if isinstance(field, str) and re.fullmatch(r"[A-Za-z0-9_.\[\]-]{1,256}", field):
        result["field"] = field
    for key in ("revision", "current_revision", "latest_revision"):
        value = details.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            result[key] = value
    return result


def _core_error_status(exc: NirmalError) -> int:
    if isinstance(exc, ValidationFailure):
        return 400
    if isinstance(exc, NotFoundError):
        return 404
    if isinstance(exc, (RevisionConflictError, ConflictError)):
        return 409
    if isinstance(exc, PrerequisiteUnavailableError):
        return 409
    if isinstance(exc, CapacityError):
        return 503
    return 500


def _core_error_code(exc: NirmalError, status: int) -> str:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and re.fullmatch(r"[a-z0-9_.-]{1,80}", code):
        return code
    return {400: "validation_error", 404: "not_found", 409: "conflict", 503: "capacity_error"}.get(status, "internal_error")


def _canonical_uuid4(value: Any) -> bool:
    if not isinstance(value, str) or UUID4_RE.fullmatch(value) is None:
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _at_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_allowed_origins(value: str | None) -> tuple[str, ...] | None:
    """Parse exact Tauri webview and localhost origins only."""
    if value is None:
        return None
    entries = tuple(part.strip() for part in value.split(","))
    if not entries or any(not entry for entry in entries):
        raise ValueError("NIRMAL_ALLOWED_ORIGIN must contain comma-separated exact origins")
    if len(set(entries)) != len(entries):
        raise ValueError("NIRMAL_ALLOWED_ORIGIN contains a duplicate origin")
    for entry in entries:
        _validated_allowed_origin(entry)
    return entries


def _artifact_record_dump(record: Any) -> dict[str, Any]:
    if hasattr(record, "model_dump"):
        return record.model_dump(mode="json")
    return jsonable_encoder(record)


def _path_in_root(root: Path, relative_path: str) -> Path | None:
    candidate = (root / relative_path).resolve(strict=False)
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate


def _hash_file(path: Path, stop_event: threading.Event) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while True:
                if stop_event.is_set():
                    return None
                block = stream.read(1024 * 1024)
                if not block:
                    return digest.hexdigest()
                digest.update(block)
    except OSError:
        return None


def _make_record(model: ModelSpec, artifact: ArtifactSpec, path: Path, observed: int | None, digest: str | None, state: str) -> ModelArtifactRecord:
    return ModelArtifactRecord(
        model_id=model.model_id,
        artifact_path=str(path),
        expected_bytes=artifact.expected_bytes,
        observed_bytes=observed,
        sha256=digest,
        # A local record can claim the registry license only after this exact
        # file matched its pinned size/hash. The expected-artifact descriptor
        # remains the place to expose license terms before local verification.
        license_id=(
            artifact.license.license_id
            if state == "verified" and artifact_license_is_verified(artifact.license)
            else None
        ),
        verification_state=cast(Literal["verified", "unverified", "mismatch", "missing"], state),
        verified_at=_at_now() if state == "verified" else None,
    )


def _scan_root_for_import(root: Path, stop_event: threading.Event) -> list[ModelArtifactRecord]:
    records: list[ModelArtifactRecord] = []
    for model in REGISTRY:
        for artifact in model.artifacts:
            if stop_event.is_set():
                return records
            path = _path_in_root(root, artifact.relative_path)
            if path is None:
                continue
            try:
                if not path.is_file():
                    records.append(_make_record(model, artifact, path, None, None, "missing"))
                    continue
                observed = path.stat().st_size
            except OSError:
                records.append(_make_record(model, artifact, path, None, None, "missing"))
                continue
            if artifact.expected_bytes is not None and observed != artifact.expected_bytes:
                records.append(_make_record(model, artifact, path, observed, None, "mismatch"))
                continue
            digest = _hash_file(path, stop_event)
            if digest is None:
                if stop_event.is_set():
                    return records
                records.append(_make_record(model, artifact, path, observed, None, "unverified"))
            elif artifact.expected_bytes is None or artifact.sha256 is None:
                # A local hash without both registry identity fields is not a verified artifact.
                records.append(_make_record(model, artifact, path, observed, digest, "unverified"))
            elif not secrets.compare_digest(digest, artifact.sha256):
                records.append(_make_record(model, artifact, path, observed, digest, "mismatch"))
            elif artifact_license_is_verified(artifact.license):
                records.append(_make_record(model, artifact, path, observed, digest, "verified"))
            else:
                records.append(_make_record(model, artifact, path, observed, digest, "unverified"))
    return records


def _scan_root_sizes(root: Path) -> list[ModelArtifactRecord]:
    records: list[ModelArtifactRecord] = []
    for model in REGISTRY:
        for artifact in model.artifacts:
            path = _path_in_root(root, artifact.relative_path)
            if path is None:
                continue
            try:
                if not path.is_file():
                    state, observed = "missing", None
                else:
                    observed = path.stat().st_size
                    state = "mismatch" if artifact.expected_bytes is not None and observed != artifact.expected_bytes else "unverified"
            except OSError:
                state, observed = "missing", None
            records.append(_make_record(model, artifact, path, observed, None, state))
    return records


def _model_verification(model: ModelSpec, records: list[dict[str, Any]]) -> tuple[str, bool]:
    """Summarize a model from its best local copy of each expected artifact."""
    if not model.artifacts:
        return "unverified", False
    found: dict[str, set[str]] = {}
    for record in records:
        if record.get("model_id") == model.model_id:
            path = str(record.get("artifact_path", "")).replace("\\", "/").casefold()
            found.setdefault(path, set()).add(str(record.get("verification_state")))

    best: list[str] = []
    for artifact in model.artifacts:
        suffix = "/" + artifact.relative_path.casefold()
        states = {state for path, values in found.items() if path.endswith(suffix) for state in values}
        best.append(next((s for s in ("verified", "unverified", "mismatch") if s in states), "missing"))
    if "mismatch" in best:
        return "mismatch", False
    if "missing" in best:
        return "missing", False
    if model.license_status == "verified" and all(state == "verified" for state in best):
        return "verified", True
    return "unverified", True


def _load_upscale_api() -> Any:
    try:
        return importlib.import_module("nirmal.upscale")
    except ImportError as exc:
        raise _ApiFault(503, "engine_not_available", "The upscale registry is not available in this build.") from exc


def _weight_root_candidates() -> list[str]:
    """Configured read-only weight roots (KUKKIRI_WEIGHTS_ROOT, NIRMAL_WEIGHTS_ROOTS, and bound adopted roots)."""
    roots: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = raw.strip()
        if not cleaned:
            return
        key = os.path.normcase(os.path.normpath(cleaned))
        if key not in seen:
            seen.add(key)
            roots.append(cleaned)

    kukkiri = os.environ.get("KUKKIRI_WEIGHTS_ROOT", "")
    if kukkiri:
        _add(kukkiri)
    multi = os.environ.get("NIRMAL_WEIGHTS_ROOTS", "")
    if multi:
        for entry in multi.split(os.pathsep):
            _add(entry)
    if _ROOT_RUNTIME is not None:
        restoration_fn = getattr(_ROOT_RUNTIME, "restoration_roots", None)
        if callable(restoration_fn):
            for root in restoration_fn():
                _add(str(root))
        else:
            manifest = getattr(_ROOT_RUNTIME, "manifest", None)
            adopted_fn = getattr(manifest, "adopted_roots", None)
            if callable(adopted_fn):
                for adopted in adopted_fn():
                    _add(str(adopted))
    return roots


# The hub's LocalRuntime, bound by create_app so module-level probes see the same
# adopted roots (manifest) as the hub. Unbound, probes fall back to env-only roots.
_ROOT_RUNTIME: LocalRuntime | None = None


def _root_runtime() -> LocalRuntime:
    return _ROOT_RUNTIME if _ROOT_RUNTIME is not None else LocalRuntime()


def _upscale_root_candidates() -> list[Path]:
    """Read-only upscaler roots, with the same precedence as ``LocalRuntime.upscale_roots()``.

    Explicit upscale root, then ``<weights_root>/upscale`` for each configured weight
    root plus the adopted roots, then ``<core>/models/upscale`` (autodiscovery, unless
    an explicit upscale root is set). Setting ``NIRMAL_WEIGHTS_ROOTS`` does not
    disable the core models tree.
    """
    return _root_runtime().upscale_roots()


def _upscale_engine_status(package: Any, model_id: str) -> Any:
    """Best registry status across configured roots; an ``available`` result wins.

    Discovery is read-only: the registry only looks for the pinned artifact filename under
    each root and hashes it. A matching file never makes an unverified entry available,
    because the registry requires a pinned SHA-256 and license evidence first.
    """
    roots = _upscale_root_candidates()
    if not roots:
        return package.engine_status(model_id)
    statuses = [package.engine_status(model_id, weights_root=root) for root in roots]
    for status in statuses:
        if bool(getattr(status, "available", False)):
            return status
    for status in statuses:
        if _status_state(status) != "missing":
            return status
    return package.engine_status(model_id)


def _available_engine_count() -> int:
    """Count registry engines whose status is ``available``; fail closed to zero."""
    try:
        package = _load_upscale_api()
        return sum(1 for model in package.list_models() if bool(getattr(_upscale_engine_status(package, model.model_id), "available", False)))
    except Exception:  # noqa: BLE001 - health must never fail or leak detail; unknown means zero
        return 0


def _status_state(status: Any) -> str:
    state = getattr(status, "state", "unknown_model")
    return str(getattr(state, "value", state))


def _validate_upscale_engine(settings: UpscaleSettings, provider: Callable[[str], Any] | None) -> Any:
    package = _load_upscale_api()
    model = package.get_model(settings.model_id)
    if model is None:
        raise _ApiFault(422, "validation_error", "model_id is not registered.", details={"field": "upscale.model_id"})
    status = provider(settings.model_id) if provider is not None else _upscale_engine_status(package, settings.model_id)
    state = _status_state(status)
    if state == "unknown_model":
        raise _ApiFault(422, "validation_error", "model_id is not registered.", details={"field": "upscale.model_id"})
    if state == "unverified":
        raise _ApiFault(409, "model_unverified", "The selected model is not verified for execution.", details={"model_id": settings.model_id})
    if state != "available" or not bool(getattr(status, "available", False)):
        details = {"model_id": settings.model_id}
        reason_code = getattr(status, "reason_code", None)
        if isinstance(reason_code, str) and re.fullmatch(r"[a-z0-9_.-]{1,80}", reason_code):
            details["reason_code"] = reason_code
        raise _ApiFault(409, "engine_not_available", "The selected engine is not available.", details=details)
    try:
        validate_upscale_against_model(settings, model)
    except ValueError as exc:
        raise _ApiFault(422, "model_incompatible", str(exc), details={"field": "upscale"}) from None
    return package


def _resolve_auto_upscale(settings: UpscaleSettings, provider: Callable[[str], Any] | None) -> UpscaleSettings:
    """Resolve the stable v2 `auto` choice to the first ready fast model."""
    if settings.model_id != "auto":
        return settings
    package = _load_upscale_api()
    for model_id in ("fast.span", "fast.realplksr", "fast.realesrgan-x4plus"):
        model = package.get_model(model_id)
        if model is None or getattr(model, "family", None) != "fast":
            continue
        status = provider(model_id) if provider is not None else _upscale_engine_status(package, model_id)
        if _status_state(status) == "available" and bool(getattr(status, "available", False)):
            return settings.model_copy(update={"model_id": model_id})
    raise _ApiFault(
        409,
        "engine_not_available",
        "No verified fast upscaler is ready for the automatic selection.",
        details={"model_id": "auto", "reason_code": "fast_upscale_unavailable"},
    )


def _restoration_engine_reason(settings: RestorationSettings) -> str | None:
    """``None`` when the isolated LTX restoration worker is configured and its weights are present.

    Read-only: it checks the worker interpreter, weights, and cache paths through the
    same availability contract restore jobs use, and never runs inference. Any failure
    fails closed with a safe reason code.
    """
    try:
        adapter = settings.lora_paths[0] if len(settings.lora_paths) == 1 else None
        reasons: list[str] = []
        for root in _weight_root_candidates() or [None]:
            worker = _restore_worker({"model_id": settings.model_id, "weights_root": root, "lora_paths": settings.lora_paths})
            status = worker.check_availability(adapter_path=adapter)
            if status.available:
                # Stage 1 and Stage 3 also need the registry-licensed RF-DETR detector.
                detector_reason = detector_reason_for_root(root) if root is not None else "detector_missing"
                if detector_reason is None:
                    return None
                reasons.append(detector_reason)
                continue
            code = status.code if isinstance(status.code, str) and re.fullmatch(r"[a-z0-9_.-]{1,80}", status.code) else None
            reasons.append(code or "restoration_engine_unavailable")
        return reasons[0] if reasons else "restoration_engine_unavailable"
    except Exception:  # noqa: BLE001 - readiness must not leak engine detail
        return "restoration_engine_unavailable"


def _subtitle_engine_status(settings: SubtitleSettings | None) -> Any | None:
    """Read the optional NIR-013 engine's offline checkpoint status.

    Returns ``None`` when the engine package is absent. This API never provides a
    substitute engine and never runs ASR from a readiness check; it only calls
    ``engine_status``.
    """
    try:
        engine = importlib.import_module("nirmal.subtitles.engine")
    except ImportError:
        return None
    # An explicit subtitle root is authoritative; otherwise let the engine
    # inspect every configured and adopted root in its normal search order.
    model_roots = _root_runtime().explicit_subtitle_model_roots()
    kwargs: dict[str, Any] = {
        "checkpoint": settings.checkpoint if settings is not None else engine.CHECKPOINT,
        "device": settings.device if settings is not None else "auto",
    }
    if model_roots:
        kwargs["model_root"] = tuple(model_roots)
    try:
        if "use_cache" in inspect.signature(engine.engine_status).parameters:
            kwargs["use_cache"] = True
    except (TypeError, ValueError):
        pass
    return engine.engine_status(**kwargs)


def _subtitle_engine_reason(settings: SubtitleSettings | None) -> str | None:
    """``None`` when the selected subtitle engine is available, else a safe reason code.

    Every failure (absent package, raised status, unexpected shape) fails closed.
    """
    try:
        status = _subtitle_engine_status(settings)
    except Exception:  # noqa: BLE001 - readiness must not leak engine detail
        return "subtitle_engine_unavailable"
    if status is None:
        return "engine_not_installed"
    if bool(getattr(status, "available", False)):
        return None
    reason = getattr(status, "reason_code", None)
    if isinstance(reason, str) and re.fullmatch(r"[a-z0-9_.-]{1,80}", reason):
        return reason
    return "subtitle_engine_unavailable"


def _subtitle_worker_reason(settings: SubtitleSettings | None) -> str | None:
    """Require both the pinned inference engine and its real mux runtime."""
    from nirmal.core.media_tools import resolve_media_tool

    reason = _subtitle_engine_reason(settings)
    if reason is not None:
        return reason
    ffmpeg = resolve_media_tool("ffmpeg") or shutil.which("ffmpeg")
    ffprobe = resolve_media_tool("ffprobe") or shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        return "subtitle_mux_runtime_unavailable"
    return None


def _probe_subtitle_input(path: Path) -> Any:
    """Build the small probe shape used by subtitle-only v2 preflight.

    Subtitle-only intake does not depend on the optional upscale package or its
    color classifier. It uses the core ffprobe/PyAV media probe to freeze stream
    counts and the input timeline.
    """
    from nirmal.scanner.probe import MediaProbeError, probe_media

    try:
        media = probe_media(path)
    except (MediaProbeError, OSError, ValueError) as exc:
        raise ValueError("Input could not be probed.") from exc
    video = media.video_stream
    rate = media.frame_rate or Fraction(0, 1)
    return SimpleNamespace(
        path=str(path),
        container=media.format_name or "unknown",
        video_codec=video.codec_name or "unknown",
        width=video.width,
        height=video.height,
        fps_num=int(rate.numerator),
        fps_den=int(rate.denominator),
        duration_seconds=float(media.duration) if media.duration is not None else None,
        frame_count=media.frame_count,
        pix_fmt=video.pixel_format,
        bit_depth=None,
        color_primaries=None,
        color_transfer=None,
        color_space=None,
        color_range=None,
        audio_stream_count=sum(stream.codec_type == "audio" for stream in media.streams),
        subtitle_stream_count=sum(stream.codec_type == "subtitle" for stream in media.streams),
    )


def _probe_json(probe: Any) -> dict[str, Any]:
    fields = (
        "path", "container", "video_codec", "width", "height", "fps_num", "fps_den", "duration_seconds",
        "frame_count", "pix_fmt", "bit_depth", "color_primaries", "color_transfer", "color_space", "color_range",
        "audio_stream_count", "subtitle_stream_count",
    )
    return {name: getattr(probe, name, None) for name in fields}


def _existing_subtitle_codecs(path: Path) -> list[str | None]:
    """Codec names of the source's existing subtitle streams, from the core media probe."""
    from nirmal.scanner.probe import MediaProbeError, probe_media

    try:
        media = probe_media(path)
    except (MediaProbeError, OSError, ValueError) as exc:
        raise ValueError("Input could not be probed.") from exc
    return [stream.codec_name for stream in media.streams if stream.codec_type == "subtitle"]


def _safe_codec_names(codecs: list[str | None]) -> list[str]:
    """Codec names safe to echo to a client; anything unexpected is reported as ``unknown``."""
    return sorted({codec if isinstance(codec, str) and re.fullmatch(r"[a-z0-9_]{1,40}", codec) else "unknown" for codec in codecs})


def _is_reparse_or_symlink(path: Path, metadata: os.stat_result | None = None) -> bool:
    try:
        metadata = metadata or os.lstat(path)
    except OSError:
        return True
    return stat.S_ISLNK(metadata.st_mode) or bool(getattr(metadata, "st_file_attributes", 0) & 0x400)


def _has_reparse_component(path: Path) -> bool:
    """Return True when the path or any existing parent component is a symlink/reparse point."""
    current = path
    while True:
        if os.path.lexists(current) and _is_reparse_or_symlink(current):
            return True
        parent = current.parent
        if parent == current:
            return False
        current = parent


def _normalized_path_key(path: Path) -> str:
    try:
        value = str(path.resolve(strict=False))
    except OSError:
        value = os.path.abspath(str(path))
    value = os.path.normcase(value)
    return value.casefold() if os.name == "nt" else value


def _expand_directory(path: Path, recursive: bool) -> tuple[list[Path], list[dict[str, str]]]:
    supported: list[Path] = []
    excluded: list[dict[str, str]] = []

    def visit(directory: Path) -> None:
        try:
            with os.scandir(directory) as scan:
                entries = sorted(scan, key=lambda entry: _normalized_path_key(Path(entry.path)))
        except OSError:
            excluded.append({"input": str(directory), "reason": "path_error"})
            return
        for entry in entries:
            candidate = Path(entry.path)
            try:
                metadata = os.lstat(candidate)
            except OSError:
                excluded.append({"input": str(candidate), "reason": "path_error"})
                continue
            if _is_reparse_or_symlink(candidate, metadata):
                excluded.append({"input": str(candidate), "reason": "reparse_point"})
                continue
            if stat.S_ISDIR(metadata.st_mode):
                if recursive:
                    visit(candidate)
                continue
            if not stat.S_ISREG(metadata.st_mode):
                excluded.append({"input": str(candidate), "reason": "not_regular_file"})
                continue
            if candidate.suffix.casefold() in VIDEO_EXTENSIONS:
                supported.append(candidate)
            else:
                excluded.append({"input": str(candidate), "reason": "unsupported_extension"})

    visit(path)
    supported.sort(key=_normalized_path_key)
    excluded.sort(key=lambda item: _normalized_path_key(Path(item["input"])))
    return supported, excluded


def _build_v2_manifest(body: BatchCreateRequest, package: Any) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Build the immutable, preflighted v2 input manifest without dispatching it."""
    candidates: list[tuple[Path, int]] = []
    excluded: list[dict[str, str]] = []
    for index, source in enumerate(body.sources):
        path = Path(source.path)
        if source.kind == "directory":
            try:
                root_stat = os.lstat(path)
            except OSError:
                raise _ApiFault(422, "validation_error", "Directory source must exist and be readable.", details={"field": f"sources.{index}.path"}) from None
            if not stat.S_ISDIR(root_stat.st_mode) or _is_reparse_or_symlink(path, root_stat) or _has_reparse_component(path.parent):
                raise _ApiFault(422, "validation_error", "Directory source must be a regular local directory.", details={"field": f"sources.{index}.path"})
            found, skipped = _expand_directory(path, body.recursive)
            if not found:
                raise _ApiFault(422, "validation_error", "Directory has no supported video files.", details={"field": f"sources.{index}.path"})
            candidates.extend((candidate, index) for candidate in found)
            excluded.extend(skipped)
        else:
            candidates.append((path, index))
    candidates.sort(key=lambda pair: _normalized_path_key(pair[0]))

    manifest: list[dict[str, Any]] = []
    seen_inputs: set[str] = set()
    seen_outputs: set[str] = set()
    output_root = Path(body.output.output_root)

    def rejected(path: Path, message: str, *, details: dict[str, Any] | None = None, metadata: os.stat_result | None = None) -> None:
        manifest.append({
            "input": str(path),
            "size_bytes": metadata.st_size if metadata is not None else None,
            "mtime_ns": metadata.st_mtime_ns if metadata is not None else None,
            "state": "rejected",
            "job_id": None,
            "error": {"code": "validation_error", "message": message, "details": details or {}},
        })

    for path, source_index in candidates:
        key = _normalized_path_key(path)
        try:
            metadata = os.lstat(path)
        except OSError:
            rejected(path, "Input file is missing.", details={"field": f"sources.{source_index}.path"})
            continue
        if key in seen_inputs:
            rejected(path, "Duplicate input path.", details={"field": f"sources.{source_index}.path"}, metadata=metadata)
            continue
        seen_inputs.add(key)
        if _is_reparse_or_symlink(path, metadata) or _has_reparse_component(path.parent):
            rejected(path, "Input must not be a symlink or reparse point.", details={"field": f"sources.{source_index}.path"}, metadata=metadata)
            continue
        if not stat.S_ISREG(metadata.st_mode):
            rejected(path, "Input must be a regular file.", details={"field": f"sources.{source_index}.path"}, metadata=metadata)
            continue
        if path.suffix.casefold() not in VIDEO_EXTENSIONS:
            rejected(path, "Input extension is not supported.", details={"field": f"sources.{source_index}.path"}, metadata=metadata)
            continue
        try:
            probe = _probe_subtitle_input(path) if body.mode == "subtitle_only" else package.probe_video(str(path))
        except (ValueError, OSError):
            rejected(path, "Input could not be probed.", metadata=metadata)
            continue
        if body.mode != "subtitle_only" and body.output.color_policy == "sdr_bt709_only":
            try:
                verdict = package.classify_color(probe)
            except (ValueError, OSError):
                rejected(path, "Input could not be probed.", metadata=metadata)
                continue
            if not bool(getattr(verdict, "accepted", False)):
                reason_code = getattr(verdict, "reason_code", "unknown")
                rejected(path, "Input color profile is not supported.", details={"reason_code": str(reason_code)}, metadata=metadata)
                manifest[-1]["error"]["code"] = "unsupported_color_profile"
                continue
        subtitle_count = int(getattr(probe, "subtitle_stream_count", 0) or 0)
        audio_count = int(getattr(probe, "audio_stream_count", 0) or 0)
        subtitle_action: str | None = None
        convert_audio_mode = (
            body.convert.audio_mode
            if body.convert is not None
            else None
        )
        requested_container = body.output.container
        if requested_container == "auto" and convert_audio_mode == "opus_128k":
            requested_container = "mkv"
        if body.mode in SUBTITLE_MODES:
            if body.mode == "subtitle_only" and subtitle_count > 0:
                # subtitle_only generates nothing; a source that already has subtitles is an explicit no-op.
                manifest.append({
                    "input": str(path.resolve(strict=False)),
                    "size_bytes": metadata.st_size,
                    "mtime_ns": metadata.st_mtime_ns,
                    "state": "skipped",
                    "job_id": None,
                    "error": None,
                    "reason": "subtitle_stream_present",
                })
                continue
            if subtitle_count == 0 and audio_count == 0:
                # Generation needs audio.
                rejected(path, "Subtitle generation requires an audio stream.", details={"reason_code": "audio_stream_missing"}, metadata=metadata)
                manifest[-1]["error"]["code"] = "subtitle_audio_missing"
                continue
            existing_codecs: list[str | None] = []
            if subtitle_count > 0:
                # Combined modes keep the source's subtitle tracks and skip generation.
                subtitle_action = "preserve_existing"
                try:
                    existing_codecs = _existing_subtitle_codecs(path)
                except (ValueError, OSError):
                    rejected(path, "Input could not be probed.", metadata=metadata)
                    continue
            else:
                subtitle_action = "generate"
            container = resolve_subtitle_container(requested_container, existing_codecs)
            if container is None:
                # No allowed container can stream-copy the existing tracks: reject before dispatch.
                rejected(
                    path,
                    "Existing subtitle tracks cannot be kept in the requested container.",
                    details={"reason_code": "subtitle_container_incompatible", "codecs": _safe_codec_names(existing_codecs), "container": requested_container},
                    metadata=metadata,
                )
                manifest[-1]["error"]["code"] = "subtitle_container_incompatible"
                continue
        elif body.mode in CONVERT_MODES and subtitle_count > 0:
            try:
                existing_codecs = _existing_subtitle_codecs(path)
            except (ValueError, OSError):
                rejected(path, "Input could not be probed.", metadata=metadata)
                continue
            container = resolve_subtitle_container(requested_container, existing_codecs)
            if container is None:
                rejected(
                    path,
                    "Existing subtitle tracks cannot be kept in the requested container.",
                    details={
                        "reason_code": "subtitle_container_incompatible",
                        "codecs": _safe_codec_names(existing_codecs),
                        "container": requested_container,
                    },
                    metadata=metadata,
                )
                manifest[-1]["error"]["code"] = "subtitle_container_incompatible"
                continue
        else:
            container = requested_container
            if container == "auto":
                if subtitle_count > 0:
                    try:
                        existing_codecs = _existing_subtitle_codecs(path)
                        container = resolve_subtitle_container("auto", existing_codecs) or "mkv"
                    except (ValueError, OSError):
                        container = "mkv"
                else:
                    container = "mp4"
        if convert_audio_mode == "opus_128k" and container != "mkv":
            rejected(
                path,
                "The opus_128k audio mode requires an MKV output container.",
                details={
                    "reason_code": "audio_container_incompatible",
                    "audio_mode": convert_audio_mode,
                    "container": container,
                },
                metadata=metadata,
            )
            manifest[-1]["error"]["code"] = "audio_container_incompatible"
            continue
        extension = ".mkv" if container == "mkv" else ".mp4"
        output_label = {
            "restore_only": "restored",
            "upscale_only": "upscaled",
            "restore_then_upscale": "restored-upscaled",
            "subtitle_only": "subtitled",
            "convert_only": "converted",
            "convert_and_subtitle": "converted-subtitled",
            "restore_only_and_subtitle": "restored-subtitled",
            "upscale_only_and_subtitle": "upscaled-subtitled",
            "restore_then_upscale_and_subtitle": "restored-upscaled-subtitled",
        }[body.mode]
        output_path = output_root / f"{path.stem}.{output_label}{extension}"
        output_key = _normalized_path_key(output_path)
        if output_key in seen_outputs:
            rejected(path, "Another input maps to the same output name.", details={"code": "output_collision"}, metadata=metadata)
            manifest[-1]["error"]["code"] = "output_collision"
            continue
        seen_outputs.add(output_key)
        exists = output_path.exists()
        if exists and body.output.overwrite == "reject":
            rejected(path, "Output file already exists.", details={"code": "output_collision"}, metadata=metadata)
            manifest[-1]["error"]["code"] = "output_collision"
            continue
        manifest.append({
            "input": str(path.resolve(strict=False)),
            "size_bytes": metadata.st_size,
            "mtime_ns": metadata.st_mtime_ns,
            "state": "queued",
            "job_id": str(uuid.uuid4()),
            "error": None,
            "output_path": str(output_path),
            "probe": _probe_json(probe),
            "overwrite_existing": exists,
            "subtitle_action": subtitle_action,
        })
    manifest.sort(key=lambda item: (_normalized_path_key(Path(item["input"])), 1 if item["state"] == "rejected" else 0))
    return manifest, excluded


def create_app(
    *,
    store: JobStore,
    session_token: str,
    bound_port: int,
    session_id: str,
    on_shutdown: Callable[[], None],
    max_body_bytes: int = DEFAULT_BODY_LIMIT,
    engine_status_provider: Callable[[str], Any] | None = None,
    v2_executor: V2Executor | None = None,
    v2_model_is_selectable: Callable[[], bool] | None = None,
) -> FastAPI:
    """Build an isolated API instance around injected runtime dependencies.

    ``engine_status_provider`` is a test seam for v2 preflight branching only; it
    is never used for inference, checkpoint validation, or output publication.
    """
    log_buffer = get_process_log_buffer()
    log_buffer.add_secret(session_token)
    allowed_origins = _parse_allowed_origins(os.environ.get("NIRMAL_ALLOWED_ORIGIN"))
    credentials: dict[str, str | None] = {"huggingface": None}
    model_hub = ModelHub.for_store_dir(
        store.db_path.parent,
        hf_token_provider=lambda: credentials["huggingface"],
        resume_pending=False,
    )
    runtime = model_hub.runtime
    global _ROOT_RUNTIME
    _ROOT_RUNTIME = runtime
    import_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nirmal-model-import")
    import_stop = threading.Event()
    import_lock = asyncio.Lock()
    import_busy = False
    import_tasks: set[asyncio.Task[None]] = set()
    gpu_work_gate = GpuWorkGate()
    scan_dispatcher = ScanJobDispatcher(
        store,
        journal_root=store.db_path.parent / "scan-journals",
        gpu_gate=gpu_work_gate,
    )
    owned_v2_executor = v2_executor is None
    production_v2_executor = (
        v2_executor
        if v2_executor is not None
        else ProductionV2Executor(store, runtime=runtime, gpu_gate=gpu_work_gate)
    )
    production_executor_bound = isinstance(production_v2_executor, ProductionV2Executor)
    capability_cache = CapabilityCache(runtime=runtime, executor_bound=production_executor_bound)

    def default_model_is_selectable() -> bool:
        # AI video modes need a verified model; conversion modes use muxer readiness.
        modes = getattr(production_v2_executor, "supported_modes", None)
        if not modes or not set(modes) & VIDEO_REQUIRED_MODES:
            return False
        return runtime.video_ready()

    def restoration_reason(settings: RestorationSettings) -> str | None:
        reason = _restoration_engine_reason(settings)
        if reason is None:
            return None
        # Kukkiri weights and interpreter adopted through the Model Hub also count.
        status = runtime.restoration_status(settings.model_dump(mode="json"))
        return None if status.ready else reason

    v2_dispatcher = V2JobDispatcher(
        store,
        executor=production_v2_executor,
        model_is_selectable=v2_model_is_selectable or default_model_is_selectable,
        subtitle_engine_is_ready=lambda subtitle: _subtitle_worker_reason(SubtitleSettings.model_validate(subtitle)) is None,
    )
    def has_active_video_work() -> bool:
        return store.has_active_video_work()

    lora_router, nemo_run_manager = create_lora_router(
        has_active_video_work=has_active_video_work,
        gpu_gate=gpu_work_gate,
    )
    closing = False

    async def startup() -> None:
        start_preview_resources()
        install_asyncio_exception_handler(asyncio.get_running_loop(), log_buffer)
        await asyncio.to_thread(store.initialize)
        await asyncio.to_thread(store.recover_interrupted)
        await asyncio.to_thread(model_hub.downloads.resume_pending)
        await v2_dispatcher.startup()
        for configured in _weight_root_candidates():
            try:
                root = Path(configured).resolve(strict=True)
                if root.is_dir():
                    records = await asyncio.to_thread(_scan_root_sizes, root)
                    for record in records:
                        await asyncio.to_thread(store.upsert_model_artifact, record)
            except (OSError, RuntimeError):
                continue
        queued_jobs = await asyncio.to_thread(store.queued_job_ids)
        for job_id in queued_jobs:
            await scan_dispatcher.submit(job_id)

    async def shutdown() -> None:
        nonlocal closing
        closing = True
        await asyncio.to_thread(shutdown_preview_resources)
        import_stop.set()
        pending_imports = list(import_tasks)
        if pending_imports:
            try:
                await asyncio.wait_for(asyncio.gather(*pending_imports, return_exceptions=True), timeout=5.0)
            except TimeoutError:
                for task in pending_imports:
                    task.cancel()
                await asyncio.gather(*pending_imports, return_exceptions=True)
        import_executor.shutdown(wait=False, cancel_futures=True)
        await v2_dispatcher.close()
        if owned_v2_executor:
            close_v2_executor = getattr(production_v2_executor, "close", None)
            if callable(close_v2_executor):
                await close_v2_executor()
        await scan_dispatcher.close()
        await asyncio.to_thread(model_hub.close)
        await asyncio.to_thread(nemo_run_manager.close)
        await asyncio.to_thread(store.close)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await startup()
        try:
            yield
        finally:
            await shutdown()

    app = FastAPI(title="Nirmal Core API", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(
        _SecurityMiddleware,
        session_token=session_token,
        bound_port=bound_port,
        allowed_origins=allowed_origins,
        max_body_bytes=max_body_bytes,
    )
    app.include_router(lora_router)
    app.include_router(create_preview_router(manifest_path=model_hub.manifest.path))
    app.include_router(
        create_model_hub_router(
            hub=model_hub,
            list_stored_artifacts=lambda: [_artifact_record_dump(record) for record in store.list_model_artifacts()],
        )
    )

    @app.exception_handler(ModelHubError)
    async def model_hub_error(_: Request, exc: ModelHubError) -> JSONResponse:
        if exc.status >= 500:
            logger.error("Model Hub request failed.", exc_info=exc, extra={"source": "http"})
        return JSONResponse(status_code=exc.status, content=_error_content(exc.code, exc.message, exc.retryable, exc.details))

    @app.exception_handler(RequestValidationError)
    async def request_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details: dict[str, Any] = {}
        errors = list(exc.errors())
        field = _error_field(errors)
        if field:
            details["field"] = field
        # Pydantic messages describe the rule; the submitted value was stripped above.
        message = str(errors[0]["msg"]).removeprefix("Value error, ") if errors else "The request is invalid."
        return JSONResponse(status_code=400, content=_error_content("validation_error", message, details=details))

    @app.exception_handler(NirmalError)
    async def nirmal_error(_: Request, exc: NirmalError) -> JSONResponse:
        status = _core_error_status(exc)
        if status >= 500:
            logger.error("Core API request failed.", exc_info=exc, extra={"source": "http"})
        # Core messages are written for clients, and 409s must carry their reason.
        message = exc.message if status != 500 else "An internal error occurred."
        retryable = bool(getattr(exc, "retryable", status == 503))
        return JSONResponse(status_code=status, content=_error_content(_core_error_code(exc, status), message, retryable, _safe_core_details(getattr(exc, "details", None))))

    @app.exception_handler(_ApiFault)
    async def api_fault(_: Request, exc: _ApiFault) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content=_error_content(exc.code, exc.message, exc.retryable, exc.details))

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        status = exc.status_code
        if status == 404:
            code, message = "not_found", "The requested resource was not found."
        elif status == 405:
            code, message = "method_not_allowed", "The request method is not allowed for this resource."
        else:
            code, message = "request_error", "The request could not be completed."
        return JSONResponse(status_code=status, content=_error_content(code, message))

    @app.exception_handler(Exception)
    async def internal_error(_: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled HTTP request failure.", exc_info=exc, extra={"source": "http"})
        return JSONResponse(status_code=500, content=_error_content("internal_error", "An internal error occurred."))

    async def describe_models() -> list[dict[str, Any]]:
        stored = await asyncio.to_thread(store.list_model_artifacts)
        records = [_artifact_record_dump(record) for record in stored]
        result: list[dict[str, Any]] = []
        for model in REGISTRY:
            verification, available = _model_verification(model, records)
            descriptor = model_descriptor(model)
            descriptor.update({
                "local_available": available,
                "verification_state": verification,
                "local_artifacts": [record for record in records if record.get("model_id") == model.model_id],
            })
            result.append(descriptor)
        return result

    def _v2_segmentation(body: BatchCreateRequest | JobCreateV2Request) -> dict[str, Any]:
        selected = body.segmentation or (body.upscale.segmentation if body.upscale is not None else SegmentationSettings())
        return selected.model_dump(mode="json")

    async def accept_v2_batch(body: BatchCreateRequest, *, persist_no_work: bool = True) -> dict[str, Any]:
        if body.mode in UNSUPPORTED_V2_MODES:
            raise _ApiFault(
                422,
                "unsupported_mode",
                f"{body.mode} is not implemented in this slice.",
                details={"field": "mode"},
            )
        if body.upscale is not None and body.upscale.model_id == "auto":
            body = body.model_copy(update={"upscale": _resolve_auto_upscale(body.upscale, engine_status_provider)})
        restoration_settings = body.restoration_settings
        if restoration_settings is not None:
            if restoration_settings.reference_face_path is not None:
                try:
                    resolved_reference = await asyncio.to_thread(
                        _validate_reference_face_file,
                        restoration_settings.reference_face_path,
                    )
                except ValueError as exc:
                    raise _ApiFault(
                        422,
                        "validation_error",
                        str(exc),
                        details={"field": "restoration_settings.reference_face_path"},
                    ) from None
                restoration_settings = restoration_settings.model_copy(update={"reference_face_path": resolved_reference})
            if restoration_settings.face_identity_lock_enabled:
                if not restoration_settings.allow_non_commercial_identity_models:
                    raise _ApiFault(
                        409,
                        "identity_model_license_acceptance_required",
                        "Face identity lock requires acknowledgement of the non-commercial identity model terms.",
                        details={"reason_code": "identity_model_license_acceptance_required"},
                    )
                try:
                    roots = model_hub.runtime.restoration_roots()
                except Exception:  # noqa: BLE001 - specialist readiness must fail closed
                    roots = []
                unverified = await asyncio.to_thread(_unverified_identity_specialists, roots)
                if unverified:
                    raise _ApiFault(
                        409,
                        "identity_models_not_ready",
                        "Face identity lock requires verified local specialist model weights.",
                        details={"reason_code": "specialist_weights_unverified", "model_ids": unverified},
                    )
            if restoration_settings is not body.restoration_settings:
                body = body.model_copy(update={"restoration_settings": restoration_settings})
        if body.upscale is not None:
            package = _validate_upscale_engine(body.upscale, engine_status_provider)
        elif body.mode == "subtitle_only":
            package = None
        else:
            package = _load_upscale_api()
        manifest, excluded = await asyncio.to_thread(_build_v2_manifest, body, package)
        # Probe and classify first: existing subtitle tracks are preserved in
        # combined modes, and subtitle-only inputs that already have tracks are
        # no-ops. Neither path needs an ASR engine. Check readiness only if this
        # manifest contains queued work that will actually generate subtitles.
        subtitle_generation_needed = any(
            item.get("state") == "queued" and item.get("subtitle_action") == "generate"
            for item in manifest
        )
        if body.subtitle is not None and subtitle_generation_needed:
            reason = await asyncio.to_thread(_subtitle_worker_reason, body.subtitle)
            if reason is not None:
                raise _ApiFault(
                    409,
                    "subtitle_engine_not_available",
                    "The selected local subtitle engine is not available.",
                    details={"reason_code": reason},
                )
        if body.mode == "subtitle_only" and subtitle_generation_needed:
            subtitle_data = body.subtitle.model_dump(mode="json") if body.subtitle is not None else None
            if not v2_dispatcher.subtitle_workers_ready_for(subtitle_data):
                raise _ApiFault(
                    503,
                    "workers_not_ready",
                    "This build has no connected subtitle processing worker, so the batch cannot be queued.",
                    retryable=True,
                )
        elif body.mode in CONVERT_MODES:
            for item in manifest:
                if item.get("state") != "queued":
                    continue
                ready, reason = v2_dispatcher.mode_ready_for(
                    {
                        "request": {
                            "mode": body.mode,
                            "subtitle": body.subtitle.model_dump(mode="json") if body.subtitle is not None else None,
                            "subtitle_action": item.get("subtitle_action"),
                        }
                    }
                )
                if not ready:
                    if (
                        body.mode == "convert_and_subtitle"
                        and item.get("subtitle_action") != "preserve_existing"
                        and "subtitle engine" in reason.casefold()
                    ):
                        raise _ApiFault(
                            409,
                            "subtitle_engine_not_available",
                            "The selected local subtitle engine is not available.",
                            details={"reason_code": "subtitle_engine_unavailable"},
                        )
                    raise _ApiFault(503, "workers_not_ready", reason, retryable=True)
        elif body.mode != "subtitle_only" and not v2_dispatcher.processing_workers_ready:
            raise _ApiFault(
                503,
                "workers_not_ready",
                "This build has no connected video processing worker, so the batch cannot be queued.",
                retryable=True,
            )
        if (
            body.mode in RESTORATION_MODES
            and (production_executor_bound or body.mode == "restore_only_and_subtitle")
            and body.restoration_settings is not None
        ):
            if (
                production_executor_bound
                and body.performance_mode != "turbo_trt"
                and body.restoration_settings.model_id == "kiyo-ltx-v1.2"
                and not body.restoration_settings.non_commercial_accepted
                and not model_hub.manifest.non_commercial_accepted()
            ):
                raise _ApiFault(
                    409,
                    "non_commercial_acceptance_required",
                    "Kiyo LTX v1.2 requires acceptance of its non-commercial license terms before use.",
                    details={"model_id": "kiyo-ltx-v1.2", "reason_code": "non_commercial_acceptance_required"},
                )
            # The production executor runs restoration on this machine's local
            # stack, so a restoration mode is only accepted when that stack is ready.
            status_settings = body.restoration_settings
            if body.performance_mode == "turbo_trt" and status_settings.model_id != "kiyo-v4":
                status_settings = status_settings.model_copy(update={"model_id": "kiyo-v4"})
            restoration_reason_code = await asyncio.to_thread(restoration_reason, status_settings)
            if restoration_reason_code is not None:
                raise _ApiFault(
                    409,
                    "engine_not_available",
                    "The selected engine is not available.",
                    details={"model_id": status_settings.model_id, "reason_code": restoration_reason_code},
                )
        if not persist_no_work and not any(item.get("state") == "queued" for item in manifest):
            # Single-job callers get an error without persisting an orphan v2_batches row.
            item = manifest[0]
            return {
                "batch_id": None,
                "state": "no_work",
                "accepted_count": 0,
                "rejected_count": sum(1 for entry in manifest if entry.get("state") == "rejected"),
                "skipped_count": sum(1 for entry in manifest if entry.get("state") == "skipped"),
                "items": [{key: item.get(key) for key in ("input", "job_id", "state", "error", "reason")}],
            }
        request_data = body.model_dump(mode="json")
        request_data["segmentation"] = _v2_segmentation(body)
        request_data["performance_mode"] = body.performance_mode
        result = await asyncio.to_thread(store.create_v2_batch, str(uuid.uuid4()), request_data, manifest, excluded=excluded)
        for item in result["manifest"]:
            job_id = item.get("job_id")
            if item.get("state") == "queued" and isinstance(job_id, str):
                set_performance_mode = getattr(production_v2_executor, "set_performance_mode_metadata", None)
                if callable(set_performance_mode):
                    set_performance_mode(job_id, body.performance_mode)
                try:
                    await v2_dispatcher.submit(job_id)
                except V2SubmissionFailed:
                    # The dispatcher has atomically marked the job failed and
                    # updated its batch manifest and events. Other siblings can
                    # still be accepted by the executor.
                    clear_performance_mode = getattr(production_v2_executor, "clear_performance_mode_metadata", None)
                    if callable(clear_performance_mode):
                        clear_performance_mode(job_id)
                    continue
                except V2WorkerUnavailable:
                    # Readiness may change between the batch check and handoff.
                    # Keep the job durably queued so startup or resume can
                    # dispatch it once the required worker or engine is ready.
                    continue
        result = await asyncio.to_thread(store.get_v2_batch, result["batch_id"])
        items = [{key: item.get(key) for key in ("input", "job_id", "state", "error", "reason")} for item in result["manifest"]]
        return {
            "batch_id": result["batch_id"],
            "state": result["state"],
            "accepted_count": result["counts"]["queued"] + result["counts"]["active"] + result["counts"]["completed"],
            "rejected_count": result["counts"]["rejected"],
            "skipped_count": result["counts"]["skipped"],
            "items": items,
        }

    @app.get("/api/v2/health")
    async def health_v2(
        allow_diagnostic_cpu_fallback: bool | None = Query(default=None),
    ) -> dict[str, Any]:
        # ``state`` means the HTTP/WebSocket service is up. It does not imply that
        # video processing workers or models are ready. ``processing_workers_ready``
        # is true only when the bound executor implements video modes and at least
        # one verified video model has its runtime on this machine.
        health = {
            "protocol_version": 2,
            "session_id": session_id,
            "state": "ready",
            "http_ready": True,
            "processing_workers_ready": v2_dispatcher.processing_workers_ready,
            "available_engine_count": await asyncio.to_thread(_available_engine_count),
            "core_version": __version__,
        }
        # Keep the legacy health object stable for clients that compare its exact
        # keys. Passing the GPU preference query opts into the additive preflight
        # field and can explicitly enable diagnostic CPU reporting.
        if allow_diagnostic_cpu_fallback is not None:
            health["gpu_preflight"] = await asyncio.to_thread(
                probe_gpu_preflight,
                allow_diagnostic_cpu_fallback=allow_diagnostic_cpu_fallback,
            )
        return health

    @app.post("/api/v2/restore/image")
    async def restore_v2_image(
        body: StillImageRestoreRequest = _V2_IMAGE_RESTORE_BODY,
    ) -> JSONResponse:
        from nirmal.restore.image_restorer import (
            ImageRestoreConfig,
            build_identity_locked_orchestrator,
            restore_image,
        )

        try:
            input_path, output_path = _validate_still_image_paths(
                body.input_path,
                body.output_path,
            )
            reference_face_path = (
                _validate_reference_face_file(body.reference_face_path)
                if body.reference_face_path is not None
                else None
            )
            config = ImageRestoreConfig(
                performance_mode=body.performance_mode,
                restore_general_enabled=body.restore_general_enabled,
                face_enhancement_enabled=body.face_enhancement_enabled,
                face_backend=body.face_backend,
                face_fidelity=body.face_fidelity,
                face_identity_lock_enabled=body.face_identity_lock_enabled,
                reference_face_path=reference_face_path,
                allow_non_commercial_identity_models=body.allow_non_commercial_identity_models,
                detect_threshold=body.detect_threshold,
                output_format=body.output_format,
                restoration_model_id=body.restoration_model_id,
                blur_rescue_enabled=body.blur_rescue_enabled,
                blur_backend=body.blur_backend,
                upscale_enabled=body.upscale_enabled,
                upscale_model_id=body.upscale_model_id,
                scale_factor=body.scale_factor,
                roi_box=body.roi_box,
                lora_modules=tuple(body.lora_modules),
            )
        except ValueError as exc:
            raise _ApiFault(422, "validation_error", str(exc)) from None

        def _run_image_restore() -> Any:
            if not config.face_identity_lock_enabled:
                return restore_image(input_path, output_path, config=config)
            orchestrator, identity_locker = build_identity_locked_orchestrator(config)
            try:
                return restore_image(
                    input_path,
                    output_path,
                    config=config,
                    orchestrator=orchestrator,
                )
            finally:
                if identity_locker is not None:
                    identity_locker.close()

        reservation_owner = f"still-image:{uuid.uuid4()}"
        if not gpu_work_gate.try_acquire(reservation_owner):
            raise _ApiFault(409, "conflict", "The GPU is reserved by an active video or NeMo workload.", retryable=True)
        try:
            try:
                result = await asyncio.to_thread(_run_image_restore)
            except FileExistsError as exc:
                raise _ApiFault(409, "output_exists", str(exc)) from None
            except ValueError as exc:
                raise _ApiFault(422, "validation_error", str(exc)) from None
            except OSError as exc:
                raise _ApiFault(422, "validation_error", str(exc)) from None
        finally:
            gpu_work_gate.release(reservation_owner)
        return JSONResponse(content=jsonable_encoder(result))

    @app.get("/api/v2/capabilities")
    async def capabilities_v2(
        allow_diagnostic_cpu_fallback: bool | None = Query(default=None),
    ) -> dict[str, Any]:
        """Return observed host/media-tool facts for the Studio workflow plan.

        These are tool-presence and advertised encoder observations only. They do
        not certify model inference or an end-to-end mux path.
        """
        observed = await capability_cache.get(credentials["huggingface"] is not None)
        gpu_preflight = observed.get("gpu_preflight")
        if allow_diagnostic_cpu_fallback is not None:
            gpu_preflight = await asyncio.to_thread(
                probe_gpu_preflight,
                allow_diagnostic_cpu_fallback=allow_diagnostic_cpu_fallback,
            )
        return {
            "protocol_version": 2,
            "host": observed["host"],
            "gpu_probe": observed["gpu_probe"],
            "gpu_preflight": gpu_preflight,
            "gpus": observed["gpus"],
            "media_tools": observed["media_tools"],
            "pipeline": observed["pipeline"],
            "face_enhancement": observed["face_enhancement"],
            "face_identity_lock": observed["face_identity_lock"],
            "onnx_cuda_ep": observed["onnx_cuda_ep"],
            "performance_modes": observed["performance_modes"],
            # Missing observations fail closed (not available / unknown) rather than erroring.
            "nvenc_available": bool(observed.get("nvenc_available", False)),
            "subtitle_checkpoints": list(observed.get("subtitle_checkpoints", SUBTITLE_CHECKPOINTS)),
            "subtitle_checkpoint_availability": observed.get("subtitle_checkpoint_availability", {}),
            "optional_backends": observed.get("optional_backends", {}),
        }

    @app.get("/api/v2/models")
    async def models_v2() -> dict[str, Any]:
        package = _load_upscale_api()
        result: list[dict[str, Any]] = []
        for model in package.list_models():
            status = _upscale_engine_status(package, model.model_id)
            result.append({
                "model_id": model.model_id,
                "display_name": model.display_name,
                "family": model.family,
                "supported_scales": list(model.supported_scales),
                "temporal_stability_modes": list(model.temporal_stability_modes),
                "detail_levels": list(model.detail_levels),
                "tile_support": model.tile_support,
                "precision_options": list(model.precision_options),
                "temporal_context": model.temporal_context,
                "generative": model.generative,
                "source_repository": model.source_repository,
                "pinned_revision": model.pinned_revision,
                "artifact_filename": model.artifact_filename,
                "expected_bytes": model.expected_bytes,
                "sha256": model.sha256,
                "code_license": model.code_license,
                "checkpoint_license": model.checkpoint_license,
                "notes": model.notes,
                "verification_state": _status_state(status),
                "selectable": v2_dispatcher.processing_workers_ready and _status_state(status) == "available" and bool(getattr(status, "available", False)),
            })
        return {"models": result}

    @app.post("/api/v2/batches", status_code=202)
    async def create_v2_batch(body: BatchCreateRequest = _V2_BATCH_BODY) -> JSONResponse:
        accepted = await accept_v2_batch(body)
        return JSONResponse(status_code=202, content=accepted)

    @app.get("/api/v2/batches/{batch_id}")
    async def get_v2_batch(batch_id: str) -> Any:
        return _redact_reference_face_paths(await asyncio.to_thread(store.get_v2_batch, batch_id))

    async def control_v2_batch(action: str, batch_id: str) -> JSONResponse:
        try:
            result = await v2_dispatcher.control_batch(batch_id, action)
        except V2WorkerUnavailable as exc:
            raise _ApiFault(503, "workers_not_ready", str(exc), retryable=True) from None
        return JSONResponse(status_code=202 if result["changed"] else 200, content=_redact_reference_face_paths(result["snapshot"]))

    @app.post("/api/v2/batches/{batch_id}/pause")
    async def pause_v2_batch(batch_id: str) -> JSONResponse:
        return await control_v2_batch("pause", batch_id)

    @app.post("/api/v2/batches/{batch_id}/resume")
    async def resume_v2_batch(batch_id: str) -> JSONResponse:
        return await control_v2_batch("resume", batch_id)

    @app.post("/api/v2/batches/{batch_id}/stop")
    async def stop_v2_batch(batch_id: str) -> JSONResponse:
        return await control_v2_batch("stop", batch_id)

    @app.post("/api/v2/batches/{batch_id}/cancel")
    async def cancel_v2_batch(batch_id: str) -> JSONResponse:
        return await control_v2_batch("cancel", batch_id)

    @app.post("/api/v2/jobs", status_code=202)
    async def create_v2_job(body: JobCreateV2Request = _V2_JOB_BODY) -> JSONResponse:
        batch_body = BatchCreateRequest.model_validate_json(json.dumps({
            "sources": [body.source.model_dump(mode="json")],
            "recursive": False,
            "on_error": "continue",
            "mode": body.mode,
            "performance_mode": body.performance_mode,
            "profile_id": None,
            "restoration_settings": body.restoration_settings.model_dump(mode="json", exclude_unset=True) if body.restoration_settings else None,
            "upscale": body.upscale.model_dump(mode="json") if body.upscale else None,
            "subtitle": body.subtitle.model_dump(mode="json") if body.subtitle else None,
            "convert": body.convert.model_dump(mode="json") if body.convert else None,
            "segmentation": body.segmentation.model_dump(mode="json") if body.segmentation else None,
            "output": body.output.model_dump(mode="json"),
        }))
        result = await accept_v2_batch(batch_body, persist_no_work=False)
        item = result["items"][0]
        if item["state"] == "skipped":
            # Explicit no-op: no job row and no output exist for this request.
            raise _ApiFault(
                422,
                "subtitle_already_present",
                "The source already has subtitle streams, so subtitle generation is skipped and no job was created.",
                details={"reason_code": item.get("reason") or "subtitle_stream_present"},
            )
        if item["job_id"] is None:
            error = item["error"] or {}
            code = error.get("code", "validation_error")
            status_code = 409 if code == "output_collision" else 422
            raise _ApiFault(status_code, code, error.get("message", "The input was rejected."), details=error.get("details", {}))
        snapshot = await asyncio.to_thread(store.get_v2_job, item["job_id"])
        return JSONResponse(status_code=202, content={"job_id": item["job_id"], "batch_id": result["batch_id"], "state": snapshot["state"], "created_at": snapshot["created_at"], "event_cursor": snapshot["event_cursor"]})

    @app.get("/api/v2/jobs/{job_id}")
    async def get_v2_job(job_id: str) -> Any:
        return _redact_reference_face_paths(await asyncio.to_thread(store.get_v2_job, job_id))

    async def control_v2_job(action: str, job_id: str) -> dict[str, Any]:
        try:
            result = await v2_dispatcher.control_job(job_id, action)
            return _redact_reference_face_paths(result)
        except V2WorkerUnavailable as exc:
            raise _ApiFault(503, "workers_not_ready", str(exc), retryable=True) from None

    @app.post("/api/v2/jobs/{job_id}/pause")
    async def pause_v2_job(job_id: str) -> JSONResponse:
        result = await control_v2_job("pause", job_id)
        return JSONResponse(status_code=202 if result["changed"] else 200, content=result["snapshot"])

    @app.post("/api/v2/jobs/{job_id}/resume")
    async def resume_v2_job(job_id: str) -> JSONResponse:
        result = await control_v2_job("resume", job_id)
        return JSONResponse(status_code=202 if result["changed"] else 200, content=result["snapshot"])

    @app.post("/api/v2/jobs/{job_id}/stop")
    async def stop_v2_job(job_id: str) -> JSONResponse:
        result = await control_v2_job("stop", job_id)
        return JSONResponse(status_code=202 if result["changed"] else 200, content=result["snapshot"])

    @app.post("/api/v2/jobs/{job_id}/cancel")
    async def cancel_v2_job(job_id: str) -> JSONResponse:
        result = await control_v2_job("cancel", job_id)
        return JSONResponse(status_code=202 if result["changed"] else 200, content=result["snapshot"])

    @app.post("/api/v2/jobs/{job_id}/discard")
    async def discard_v2_job(job_id: str, body: DiscardRequest = _V2_DISCARD_BODY) -> dict[str, Any]:
        snapshot = await asyncio.to_thread(store.get_v2_job, job_id)
        parts_by_id = {part["part_id"]: part for part in snapshot["parts"]}
        if any(artifact_id not in parts_by_id for artifact_id in body.artifact_ids):
            raise _ApiFault(422, "validation_error", "artifact_ids must be returned by this job snapshot.", details={"field": "artifact_ids"})
        source_path = Path(snapshot["request"]["source"]["path"]).resolve(strict=False)
        output_path = Path(snapshot["output_path"]).resolve(strict=False)
        output = snapshot["request"]["output"]
        root_text = output.get("temp_root") or output.get("output_root")
        if not root_text:
            raise _ApiFault(409, "conflict", "No configured root is available for part cleanup.")
        root = Path(root_text).resolve(strict=False)
        candidates: list[tuple[str, Path]] = []
        for artifact_id in body.artifact_ids:
            part = parts_by_id[artifact_id]
            relative_text = part["output_relpath"]
            relpath = Path(relative_text)
            relative_parts = re.split(r"[\\/]", relative_text) if isinstance(relative_text, str) else []
            if not relative_parts or any(part in {"", ".."} for part in relative_parts) or relpath.drive or relpath.root or relpath.is_absolute():
                raise _ApiFault(409, "conflict", "The part path is outside the configured job root.")
            lexical = root / relpath
            try:
                lexical.relative_to(root)
            except ValueError:
                raise _ApiFault(409, "conflict", "The part path is outside the configured job root.") from None
            cursor = lexical
            while True:
                if os.path.lexists(cursor) and _is_reparse_or_symlink(cursor):
                    raise _ApiFault(409, "conflict", "A reparse point cannot be discarded as a part artifact.")
                if cursor == root or cursor.parent == cursor:
                    break
                cursor = cursor.parent
            candidate = lexical.resolve(strict=False)
            try:
                candidate.relative_to(root)
            except ValueError:
                raise _ApiFault(409, "conflict", "The part path is outside the configured job root.") from None
            if candidate == source_path or candidate == output_path:
                raise _ApiFault(409, "conflict", "The source and final output cannot be discarded.")

            candidates.append((artifact_id, candidate))

        discarded: list[str] = []
        staged_paths: list[tuple[Path, Path]] = []

        def restore_staged_paths() -> None:
            for original, staged in reversed(staged_paths):
                if os.path.lexists(staged) and not os.path.lexists(original):
                    try:
                        os.rename(staged, original)
                    except OSError:
                        logger.exception("Could not restore a staged part artifact after discard rollback.")

        def stage_selected_parts() -> None:
            try:
                for artifact_id, candidate in candidates:
                    if os.path.lexists(candidate):
                        if _has_reparse_component(candidate):
                            raise _ApiFault(409, "conflict", "A reparse point cannot be discarded as a part artifact.")
                        staged = candidate.with_name(f".{candidate.name}.discard-{uuid.uuid4().hex}")
                        if os.path.lexists(staged):
                            raise _ApiFault(409, "conflict", "The selected part artifact could not be staged for discard.")
                        os.rename(candidate, staged)
                        staged_paths.append((candidate, staged))
                    discarded.append(artifact_id)
            except BaseException:
                restore_staged_paths()
                raise

        # The store rechecks job and part state inside the same transaction that
        # removes their records, and runs this callback only after validation.
        try:
            await asyncio.to_thread(
                store.discard_job_parts,
                job_id,
                body.artifact_ids,
                before_delete=stage_selected_parts,
            )
        except BaseException:
            restore_staged_paths()
            raise
        for _original, staged in staged_paths:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                logger.warning("A discarded part artifact remains in its staging name: %s", staged.name)
        return {"job_id": job_id, "discarded_artifact_ids": discarded}

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return {"protocol_version": 1, "session_id": session_id, "state": "ready", "core_version": __version__}

    @app.get("/api/v1/logs")
    async def terminal_logs(
        after_seq: int = Query(0, ge=0), limit: int = Query(200), level: str | None = None,
        source: str | None = None, job_id: str | None = None,
    ) -> dict[str, Any]:
        return log_buffer.snapshot(after_seq=after_seq, limit=max(1, min(limit, 1000)), level=level, source=source, job_id=job_id)

    @app.get("/api/v1/logs/stream")
    async def terminal_log_stream(
        request: Request, after_seq: int = Query(0, ge=0), level: str | None = None,
        source: str | None = None, job_id: str | None = None,
        last_event_id: str | None = Header(None, alias="Last-Event-ID"),
    ) -> StreamingResponse:
        if last_event_id:
            try:
                after_seq = max(after_seq, int(last_event_id))
            except ValueError:
                pass
        queue = log_buffer.subscribe()

        async def events() -> Any:
            cursor = after_seq
            try:
                while True:
                    replay = log_buffer.snapshot(after_seq=cursor, limit=1000, level=level, source=source, job_id=job_id)
                    for entry in replay["entries"]:
                        cursor = entry["seq"]
                        yield f"id: {cursor}\nevent: log\ndata: {json.dumps(entry, separators=(',', ':'))}\n\n"
                    if not replay["truncated"] or not replay["entries"]:
                        break
                while not await request.is_disconnected():
                    try:
                        entry = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if entry["seq"] <= cursor:
                        continue
                    if level is not None and entry["level"] != level.upper():
                        continue
                    if source is not None and entry["source"] != source:
                        continue
                    if job_id is not None and entry["job_id"] != job_id:
                        continue
                    cursor = entry["seq"]
                    yield f"id: {cursor}\nevent: log\ndata: {json.dumps(entry, separators=(',', ':'))}\n\n"
            finally:
                log_buffer.unsubscribe(queue)

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/v1/logs/clear")
    async def clear_terminal_logs() -> dict[str, Any]:
        return {"cleared": True, "next_seq": log_buffer.clear()}

    @app.get("/api/v1/capabilities")
    async def capabilities() -> dict[str, Any]:
        observed = await capability_cache.get(credentials["huggingface"] is not None)
        observed["models"] = [
            {
                "model_id": model["model_id"],
                "license_id": model["license_id"],
                "local_available": model["local_available"],
                "verification_state": model["verification_state"],
                "verified_artifacts": [
                    {"artifact_path": record["artifact_path"], "sha256": record["sha256"]}
                    for record in model["local_artifacts"] if record["verification_state"] == "verified"
                ],
            }
            for model in await describe_models()
        ]
        return observed

    @app.get("/api/v1/models")
    async def models() -> dict[str, Any]:
        return {"models": await describe_models()}

    @app.post("/api/v1/models/import", status_code=202)
    async def import_models(body: _ImportBody = _V1_IMPORT_BODY) -> JSONResponse:
        nonlocal import_busy
        if closing:
            raise _ApiFault(503, "service_shutting_down", "The service is shutting down.", True)
        raw_root = body.root_path
        if "\x00" in raw_root:
            raise _ApiFault(400, "validation_error", "root_path must be an absolute local directory.", details={"field": "root_path"})
        root_candidate = Path(raw_root)
        if not root_candidate.is_absolute() or raw_root.startswith(("\\\\", "//")):
            raise _ApiFault(400, "validation_error", "root_path must be an absolute local directory.", details={"field": "root_path"})
        try:
            root = root_candidate.resolve(strict=True)
            if not root.is_dir() or str(root).startswith(("\\\\", "//")):
                raise OSError
        except (OSError, RuntimeError):
            raise _ApiFault(400, "validation_error", "root_path must be an existing absolute local directory.", details={"field": "root_path"})
        async with import_lock:
            if import_busy:
                raise _ApiFault(409, "conflict", "A model import is already running.")
            import_busy = True
        operation_id = str(uuid.uuid4())

        async def run_import() -> None:
            nonlocal import_busy
            try:
                records = await asyncio.get_running_loop().run_in_executor(import_executor, _scan_root_for_import, root, import_stop)
                for record in records:
                    if closing or import_stop.is_set():
                        break
                    await asyncio.to_thread(store.upsert_model_artifact, record)
            except Exception as exc:  # noqa: BLE001 — model import must log and clear its busy flag for all failures.
                logger.error("Model import %s failed (%s).", operation_id, type(exc).__name__)
            finally:
                async with import_lock:
                    import_busy = False

        # The event loop keeps only weak task references.
        task = asyncio.create_task(run_import(), name=f"nirmal-model-import-{operation_id}")
        import_tasks.add(task)
        task.add_done_callback(import_tasks.discard)
        return JSONResponse(status_code=202, content={"operation_id": operation_id})

    @app.get("/api/v1/model-downloads/{download_id}")
    async def get_download(download_id: str) -> None:
        raise _ApiFault(404, "not_found", "The requested model download was not found.")

    @app.delete("/api/v1/model-downloads/{download_id}")
    async def delete_download(download_id: str) -> None:
        raise _ApiFault(404, "not_found", "The requested model download was not found.")

    @app.put("/api/v1/credentials/huggingface")
    async def put_huggingface_credential(body: _CredentialBody = _V1_CREDENTIAL_BODY) -> dict[str, bool]:
        credentials["huggingface"] = body.token
        log_buffer.add_secret(body.token)
        return {"configured": True}

    @app.delete("/api/v1/credentials/huggingface")
    async def delete_huggingface_credential() -> dict[str, bool]:
        credentials["huggingface"] = None
        return {"configured": False}

    @app.post("/api/v1/jobs", status_code=202)
    async def create_job(body: JobCreateRequest = _V1_JOB_BODY) -> JSONResponse:
        # A profile can supply model_id/device_policy/device_ids. Resolve the
        # capability snapshot before entering the store, then validate the final
        # merged settings inside JobStore's profile-merge transaction. This keeps
        # validation and the stored request tied to one profile revision.
        observed_device_ids: set[str] | None = None
        if body.settings.device_policy == "explicit" or body.profile_id is not None:
            observed = await capability_cache.get(credentials["huggingface"] is not None)
            observed_device_ids = {gpu["capability_id"] for gpu in observed["gpus"]}

        def validate_effective_settings(settings: Any) -> None:
            if settings.model_id not in RESTORATION_MODEL_IDS:
                raise _ApiFault(
                    400,
                    "validation_error",
                    "model_id is not a registered restoration model.",
                    details={"field": "settings.model_id"},
                )
            if settings.device_policy == "explicit":
                allowed_ids = observed_device_ids or set()
                if not set(settings.device_ids) <= allowed_ids:
                    raise _ApiFault(
                        409,
                        "prerequisite_unavailable",
                        "A requested device is not in this host's capabilities.",
                        details={"field": "settings.device_ids"},
                    )

        snapshot = await asyncio.to_thread(
            store.create_job,
            body,
            effective_settings_validator=validate_effective_settings,
        )
        await scan_dispatcher.submit(snapshot.job_id)
        return JSONResponse(status_code=202, content={
            "job_id": snapshot.job_id,
            "state": getattr(snapshot.state, "value", snapshot.state),
            "created_at": snapshot.created_at,
            "event_cursor": snapshot.event_cursor,
        })

    @app.get("/api/v1/jobs/{job_id}")
    async def get_job(job_id: str) -> Any:
        return _pydantic_dump(await asyncio.to_thread(store.get_job, job_id))

    async def control(method_name: str, job_id: str) -> JSONResponse:
        result = await asyncio.to_thread(getattr(store, method_name), job_id)
        snapshot = _pydantic_dump(result.snapshot)
        return JSONResponse(status_code=202 if result.changed else 200, content=snapshot)

    @app.post("/api/v1/jobs/{job_id}/pause")
    async def pause_job(job_id: str) -> JSONResponse:
        return await control("request_pause", job_id)

    @app.post("/api/v1/jobs/{job_id}/resume")
    async def resume_job(job_id: str) -> JSONResponse:
        before = await asyncio.to_thread(store.get_job, job_id)
        before_state = getattr(before.state, "value", before.state)
        if before_state == "paused":
            # A paused scan worker may still be unwinding its durable checkpoint.
            # Wait for its dispatcher slot to clear before request_resume and
            # submit, otherwise submit can see the old task and silently no-op.
            await scan_dispatcher.wait_idle(job_id)
        result = await asyncio.to_thread(store.request_resume, job_id)
        if result.changed and getattr(result.snapshot.state, "value", result.snapshot.state) in {
            "probing",
            "scanning",
            "restoring",
            "verifying",
            "assembling",
        }:
            await scan_dispatcher.submit(job_id)
        snapshot = _pydantic_dump(result.snapshot)
        return JSONResponse(status_code=202 if result.changed else 200, content=snapshot)

    @app.post("/api/v1/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> JSONResponse:
        return await control("request_cancel", job_id)

    @app.get("/api/v1/jobs/{job_id}/spans")
    async def get_spans(job_id: str) -> Any:
        try:
            return _pydantic_dump(await asyncio.to_thread(store.get_spans, job_id))
        except NotFoundError:
            await asyncio.to_thread(store.get_v2_job, job_id)
            return {"job_id": job_id, "revision": 0, "spans": []}

    @app.patch("/api/v1/jobs/{job_id}/spans/{span_id}")
    async def patch_span(job_id: str, span_id: str, body: SpanPatch = _V1_SPAN_PATCH_BODY) -> Any:
        return _pydantic_dump(await asyncio.to_thread(store.patch_span, job_id, span_id, body))

    @app.post("/api/v1/shutdown", status_code=202)
    async def request_shutdown() -> JSONResponse:
        if not closing:
            loop = asyncio.get_running_loop()
            loop.call_later(0.05, on_shutdown)
        return JSONResponse(status_code=202, content={"state": "shutting_down"})

    @app.websocket("/api/v2/events")
    async def events_v2(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            frame = await asyncio.wait_for(websocket.receive_json(), timeout=WS_AUTH_TIMEOUT_SECONDS)
        except (TimeoutError, KeyError, TypeError, ValueError, RuntimeError, WebSocketDisconnect):
            await websocket.close(code=1008)
            return
        if (
            not isinstance(frame, dict)
            or set(frame) != {"type", "protocol_version", "token"}
            or frame.get("type") != "auth"
            or type(frame.get("protocol_version")) is not int
            or frame.get("protocol_version") != 2
            or not isinstance(frame.get("token"), str)
        ):
            await websocket.close(code=1008)
            return
        try:
            presented = frame["token"].encode("utf-8")
        except UnicodeEncodeError:
            await websocket.close(code=1008)
            return
        if not secrets.compare_digest(presented, session_token.encode("utf-8")):
            await websocket.close(code=1008)
            return
        cursors: dict[str, int] = {}

        async def drain(batch_id: str) -> None:
            while True:
                cursor = cursors.get(batch_id, 0)
                rows = await asyncio.to_thread(store.v2_events_after, batch_id, cursor, 500)
                for event in rows:
                    try:
                        await websocket.send_json(_redact_reference_face_paths(event))
                    except (RuntimeError, WebSocketDisconnect):
                        return
                    cursors[batch_id] = int(event["batch_seq"])
                if len(rows) < 500:
                    return

        try:
            await websocket.send_json({"type": "auth.ok", "session_id": session_id})
            while True:
                try:
                    incoming = await asyncio.wait_for(websocket.receive_json(), timeout=0.25)
                except TimeoutError:
                    for batch_id in tuple(cursors):
                        await drain(batch_id)
                    continue
                except (KeyError, TypeError, ValueError):
                    await websocket.close(code=1008)
                    break
                except (RuntimeError, WebSocketDisconnect):
                    break
                if not isinstance(incoming, dict) or incoming.get("type") != "subscribe":
                    await websocket.close(code=1008)
                    break
                after_seq = incoming.get("after_seq")
                batch_ids = incoming.get("batch_ids")
                job_ids = incoming.get("job_ids")
                if (
                    isinstance(after_seq, bool)
                    or not isinstance(after_seq, int)
                    or after_seq < 0
                    or (batch_ids is None) == (job_ids is None)
                ):
                    await websocket.close(code=1008)
                    break
                if batch_ids is not None:
                    if set(incoming) != {"type", "batch_ids", "after_seq"} or not isinstance(batch_ids, list) or not batch_ids or len(batch_ids) > 128 or any(not _canonical_uuid4(value) for value in batch_ids):
                        await websocket.close(code=1008)
                        break
                    selected_batches = list(dict.fromkeys(batch_ids))
                else:
                    if set(incoming) != {"type", "job_ids", "after_seq"} or not isinstance(job_ids, list) or not job_ids or len(job_ids) > 128 or any(not _canonical_uuid4(value) for value in job_ids):
                        await websocket.close(code=1008)
                        break
                    try:
                        selected_batches = list(dict.fromkeys([
                            (await asyncio.to_thread(store.get_v2_job, job_id))["batch_id"] for job_id in job_ids
                        ]))
                    except NirmalError as exc:
                        status = _core_error_status(exc)
                        await websocket.send_json(_websocket_error_content(2, _core_error_code(exc, status), "The subscription could not be completed."))
                        continue
                try:
                    highwaters = {
                        batch_id: await asyncio.to_thread(store.v2_event_cursor, batch_id)
                        for batch_id in selected_batches
                    }
                except NirmalError as exc:
                    status = _core_error_status(exc)
                    await websocket.send_json(_websocket_error_content(2, _core_error_code(exc, status), "The subscription could not be completed."))
                    continue
                if any(after_seq > highwater for highwater in highwaters.values()):
                    await websocket.close(code=1008)
                    return
                for batch_id in selected_batches:
                    cursors[batch_id] = max(cursors.get(batch_id, after_seq), after_seq)
                for batch_id in selected_batches:
                    await drain(batch_id)
        except WebSocketDisconnect:
            # The peer dropped while an auth.ok or event frame was being sent.
            # There is no transport left to report on, so end the endpoint quietly.
            pass
        finally:
            try:
                await websocket.close()
            except (RuntimeError, WebSocketDisconnect):
                pass

    @app.websocket("/api/v1/events")
    async def events(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            frame = await asyncio.wait_for(websocket.receive_json(), timeout=WS_AUTH_TIMEOUT_SECONDS)
        except (TimeoutError, KeyError, TypeError, ValueError, RuntimeError, WebSocketDisconnect):
            await websocket.close(code=1008)
            return
        if (
            not isinstance(frame, dict)
            or set(frame) != {"type", "protocol_version", "token"}
            or frame.get("type") != "auth"
            or type(frame.get("protocol_version")) is not int
            or frame.get("protocol_version") != 1
            or not isinstance(frame.get("token"), str)
        ):
            await websocket.close(code=1008)
            return
        try:
            presented = frame["token"].encode("utf-8")
        except UnicodeEncodeError:
            await websocket.close(code=1008)
            return
        if not secrets.compare_digest(presented, session_token.encode("utf-8")):
            await websocket.close(code=1008)
            return

        await websocket.send_json({"type": "auth.ok", "session_id": session_id})
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[EventEnvelope | None] = asyncio.Queue(maxsize=WS_QUEUE_SIZE)
        overflow = asyncio.Event()
        cursors: dict[str, int] = {}
        subscribed: set[str] = set()

        def listener(event: EventEnvelope) -> None:
            def push() -> None:
                if event.job_id not in subscribed:
                    return
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    overflow.set()
            try:
                loop.call_soon_threadsafe(push)
            except RuntimeError:
                return

        unsubscribe = await asyncio.to_thread(store.add_listener, listener)

        async def emit_snapshot(job_id: str, snapshot: Any, cursor: int) -> None:
            payload = {
                "protocol_version": 1,
                "job_id": job_id,
                "seq": cursor,
                "at": _at_now(),
                "type": "job.snapshot",
                "data": _pydantic_dump(snapshot),
            }
            await websocket.send_json(payload)

        async def replay(job_id: str, after_seq: int, highwater: int) -> int:
            """Replay contiguous retained events after ``after_seq`` through highwater."""
            cursor = after_seq
            while cursor < highwater:
                rows = await asyncio.to_thread(store.events_after, job_id, cursor, 500)
                if not rows:
                    break
                advanced = False
                for event in rows:
                    seq = int(event.seq)
                    if seq <= cursor:
                        continue
                    if seq > highwater:
                        break
                    if seq != cursor + 1:
                        return cursor
                    await websocket.send_json(_pydantic_dump(event))
                    cursor = seq
                    advanced = True
                if not advanced or len(rows) < 500:
                    break
            return cursor

        async def drain(job_id: str) -> None:
            if job_id not in cursors:
                return
            cursor = cursors[job_id]
            while True:
                oldest, newest = await asyncio.to_thread(store.event_bounds, job_id)
                if oldest and cursor < oldest - 1:
                    snapshot = await asyncio.to_thread(store.get_job, job_id)
                    cursor = int(snapshot.event_cursor)
                    await emit_snapshot(job_id, snapshot, cursor)
                    cursors[job_id] = cursor
                    return
                rows = await asyncio.to_thread(store.events_after, job_id, cursor, 500)
                if not rows:
                    break
                advanced = False
                for event in rows:
                    seq = int(event.seq)
                    if seq <= cursor:
                        continue
                    if seq != cursor + 1:
                        latest = await asyncio.to_thread(store.get_job, job_id)
                        cursor = int(latest.event_cursor)
                        await emit_snapshot(job_id, latest, cursor)
                        cursors[job_id] = cursor
                        return
                    await websocket.send_json(_pydantic_dump(event))
                    cursor = seq
                    advanced = True
                cursors[job_id] = cursor
                if not advanced or cursor >= newest or len(rows) < 500:
                    break

        async def subscribe(message: dict[str, Any]) -> None:
            job_ids = message.get("job_ids")
            after_seq = message.get("after_seq")
            if (
                set(message) != {"type", "job_ids", "after_seq"}
                or
                not isinstance(job_ids, list)
                or not job_ids
                or len(job_ids) > 128
                or any(not _canonical_uuid4(job_id) for job_id in job_ids)
                or isinstance(after_seq, bool)
                or not isinstance(after_seq, int)
                or after_seq < 0
            ):
                raise _ApiFault(1008, "invalid_subscription", "The subscription is malformed.")

            # Prepare and validate every requested job before adding any
            # subscriptions or writing replay/snapshot frames to the socket.
            prepared: list[tuple[str, int]] = []
            for job_id in dict.fromkeys(job_ids):
                snapshot = await asyncio.to_thread(store.get_job, job_id)
                highwater = int(snapshot.event_cursor)
                if after_seq > highwater:
                    raise _ApiFault(1008, "invalid_subscription", "after_seq cannot be newer than the current job cursor.")
                if cursors.get(job_id, after_seq) > highwater:
                    raise _ApiFault(1008, "invalid_subscription", "The subscription cursor is newer than the current job cursor.")
                prepared.append((job_id, highwater))

            # Register all IDs together after validation. The second snapshot
            # read below closes the window between validation and registration:
            # events committed in that window are either queued or included in
            # the fresh cursor we replay against.
            subscribed.update(job_id for job_id, _ in prepared)
            for job_id, _validated_highwater in prepared:
                snapshot = await asyncio.to_thread(store.get_job, job_id)
                highwater = int(snapshot.event_cursor)
                start_cursor = max(after_seq, cursors.get(job_id, after_seq))
                oldest, _ = await asyncio.to_thread(store.event_bounds, job_id)
                if oldest and start_cursor < oldest - 1:
                    await emit_snapshot(job_id, snapshot, highwater)
                    cursors[job_id] = highwater
                elif start_cursor < highwater:
                    replay_cursor = await replay(job_id, start_cursor, highwater)
                    if replay_cursor < highwater:
                        # Retention may have advanced during replay. Replace the
                        # incomplete tail with a state snapshot at the fresh cursor.
                        latest = await asyncio.to_thread(store.get_job, job_id)
                        latest_cursor = int(latest.event_cursor)
                        await emit_snapshot(job_id, latest, latest_cursor)
                        cursors[job_id] = latest_cursor
                    else:
                        cursors[job_id] = highwater
                elif highwater == 0:
                    # A newly-created job has no event sequence yet, so seq 0 is
                    # a unique initial state frame and does not collide with replay.
                    await emit_snapshot(job_id, snapshot, 0)
                    cursors[job_id] = 0
                else:
                    cursors[job_id] = highwater

        receive_task: asyncio.Task[Any] | None = asyncio.create_task(websocket.receive_json())
        queue_task: asyncio.Task[Any] | None = None
        overflow_task: asyncio.Task[Any] | None = None
        try:
            while True:
                queue_task = asyncio.create_task(queue.get())
                overflow_task = asyncio.create_task(overflow.wait())
                watched = {receive_task, queue_task, overflow_task}
                done, _ = await asyncio.wait(
                    watched,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if receive_task in done:
                    try:
                        incoming = receive_task.result()
                    except (KeyError, TypeError, ValueError):  # binary or malformed frame
                        await websocket.close(code=1008)
                        break
                    except (RuntimeError, WebSocketDisconnect):
                        break
                    receive_task = asyncio.create_task(websocket.receive_json())
                    if not isinstance(incoming, dict) or incoming.get("type") != "subscribe":
                        await websocket.close(code=1008)
                        break
                    try:
                        await subscribe(incoming)
                    except _ApiFault:
                        await websocket.close(code=1008)
                        break
                    except NotFoundError:
                        await websocket.send_json(_websocket_error_content(1, "not_found", "A subscribed job was not found."))
                    except NirmalError as exc:
                        status = _core_error_status(exc)
                        await websocket.send_json(_websocket_error_content(
                            1,
                            _core_error_code(exc, status),
                            "The subscription could not be completed.",
                            bool(getattr(exc, "retryable", False)),
                            _safe_core_details(getattr(exc, "details", None)),
                        ))
                if queue_task is not None and queue_task.done():
                    event = queue_task.result()
                    queue_task = None
                    if event is not None and event.job_id in subscribed:
                        await drain(event.job_id)
                if overflow_task is not None and overflow_task.done():
                    overflow.clear()
                    overflow_task = None
                    while True:
                        try:
                            queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    for job_id in tuple(subscribed):
                        await drain(job_id)
                # A pending queue.get() may complete while the overflow replay
                # awaits SQLite/socket I/O. Consume that result before replacing
                # the waiter, so its notification cannot be lost.
                if queue_task is not None and queue_task.done():
                    event = queue_task.result()
                    queue_task = None
                    if event is not None and event.job_id in subscribed:
                        await drain(event.job_id)
                transient = [task for task in (queue_task, overflow_task) if task is not None]
                for task in transient:
                    if not task.done():
                        task.cancel()
                if transient:
                    await asyncio.gather(*transient, return_exceptions=True)
                queue_task = None
                overflow_task = None
        finally:
            pending_tasks = [task for task in (receive_task, queue_task, overflow_task) if task is not None]
            for task in pending_tasks:
                if not task.done():
                    task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            unsubscribe()

    return app
