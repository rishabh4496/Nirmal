"""Authenticated local HTTP and WebSocket API."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qsl, urlsplit
from concurrent.futures import ThreadPoolExecutor

from fastapi import Depends, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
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
    NotFoundError,
    NirmalError,
    PrerequisiteUnavailableError,
    RevisionConflictError,
    SpanPatch,
    ValidationFailure,
)

from .capabilities import CapabilityCache
from .jobs import GpuWorkGate, ScanJobDispatcher
from .lora import create_lora_router
from .registry import BY_ID, REGISTRY, RESTORATION_MODEL_IDS, ArtifactSpec, ModelSpec, model_descriptor


logger = logging.getLogger(__name__)

DEFAULT_BODY_LIMIT = 1024 * 1024
WS_AUTH_TIMEOUT_SECONDS = 3.0
WS_QUEUE_SIZE = 256
UUID4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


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


def _header_values(scope: dict[str, Any], name: bytes) -> list[bytes]:
    return [value for key, value in scope.get("headers", []) if key.lower() == name]


def _error_response(send: Callable[..., Any], status: int, code: str, message: str, retryable: bool = False, details: dict[str, Any] | None = None) -> Any:
    body = json.dumps(_error_content(code, message, retryable, details), separators=(",", ":")).encode("utf-8")

    async def respond() -> None:
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json; charset=utf-8"), (b"content-length", str(len(body)).encode("ascii"))],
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
        self._host = f"127.0.0.1:{bound_port}".encode("ascii")
        self._origins = tuple(origin.encode("utf-8") for origin in allowed_origins) if allowed_origins is not None else None
        self._max_body_bytes = max_body_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        kind = scope["type"]
        if kind not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        host_headers = _header_values(scope, b"host")
        origins = _header_values(scope, b"origin")
        host_ok = len(host_headers) == 1 and secrets.compare_digest(host_headers[0].lower(), self._host)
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

        allowed_origin_header = origins[0] if origin_ok and len(origins) == 1 else None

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

        if scope.get("method", "").upper() == "OPTIONS":
            requested_method = next(
                (value.upper() for key, value in scope.get("headers", []) if key.lower() == b"access-control-request-method"),
                b"",
            )
            requested_headers = next(
                (value.lower() for key, value in scope.get("headers", []) if key.lower() == b"access-control-request-headers"),
                b"",
            )
            allowed_methods = {b"GET", b"POST", b"PUT", b"PATCH", b"DELETE"}
            allowed_headers = {b"authorization", b"content-type", b"accept"}
            requested_header_names = {item.strip() for item in requested_headers.split(b",") if item.strip()}
            if requested_method not in allowed_methods or not requested_header_names <= allowed_headers:
                await _error_response(send_cors, 400, "cors_preflight_rejected", "The requested cross-origin operation is not allowed.")
                return
            await send_cors({
                "type": "http.response.start",
                "status": 204,
                "headers": [
                    (b"access-control-allow-methods", b"GET, POST, PUT, PATCH, DELETE, OPTIONS"),
                    (b"access-control-allow-headers", b"Authorization, Content-Type, Accept"),
                    (b"access-control-max-age", b"600"),
                ],
            })
            await send_cors({"type": "http.response.body", "body": b""})
            return

        authorization = _header_values(scope, b"authorization")
        presented: bytes | None = None
        if len(authorization) == 1 and authorization[0].startswith(b"Bearer "):
            presented = authorization[0][7:]
        if presented is None or not secrets.compare_digest(presented, self._token):
            await _error_response(send_cors, 401, "unauthorized", "A valid bearer token is required.")
            return

        for key, value in scope.get("headers", []):
            if key.lower() == b"content-length":
                try:
                    if int(value) > self._max_body_bytes:
                        await _error_response(send_cors, 413, "request_too_large", "The request body is too large.")
                        return
                except ValueError:
                    await _error_response(send_cors, 400, "validation_error", "The Content-Length header is malformed.")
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
            return {"type": "http.disconnect"}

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
            errors = exc.errors(include_url=False, include_context=False, include_input=False)
            raise RequestValidationError(errors) from None

    return Depends(parse)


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
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_allowed_origins(value: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated list of exact browser origins (no wildcard forms)."""
    if value is None:
        return None
    entries = tuple(part.strip() for part in value.split(","))
    if not entries or any(not entry for entry in entries):
        raise ValueError("NIRMAL_ALLOWED_ORIGIN must contain comma-separated exact origins")
    if len(set(entries)) != len(entries):
        raise ValueError("NIRMAL_ALLOWED_ORIGIN contains a duplicate origin")
    for entry in entries:
        parsed = urlsplit(entry)
        if (
            parsed.scheme not in {"http", "https", "tauri"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or "*" in entry
        ):
            raise ValueError("NIRMAL_ALLOWED_ORIGIN entries must be exact origins without paths or wildcards")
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
        license_id=model.license_id,
        verification_state=state,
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
            elif artifact.sha256 is not None and not secrets.compare_digest(digest, artifact.sha256):
                records.append(_make_record(model, artifact, path, observed, digest, "mismatch"))
            elif model.license_status == "verified":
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


def create_app(
    *,
    store: JobStore,
    session_token: str,
    bound_port: int,
    session_id: str,
    on_shutdown: Callable[[], None],
    max_body_bytes: int = DEFAULT_BODY_LIMIT,
) -> FastAPI:
    """Build an isolated API instance around injected runtime dependencies."""
    allowed_origins = _parse_allowed_origins(os.environ.get("NIRMAL_ALLOWED_ORIGIN"))
    capability_cache = CapabilityCache()
    credentials: dict[str, str | None] = {"huggingface": None}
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
    def has_active_video_work() -> bool:
        return store.has_active_video_work()

    lora_router, nemo_run_manager = create_lora_router(
        has_active_video_work=has_active_video_work,
        gpu_gate=gpu_work_gate,
    )
    closing = False

    async def startup() -> None:
        await asyncio.to_thread(store.initialize)
        await asyncio.to_thread(store.recover_interrupted)
        roots: list[str] = []
        if os.environ.get("KUKKIRI_WEIGHTS_ROOT"):
            roots.append(os.environ["KUKKIRI_WEIGHTS_ROOT"])
        roots.extend(part for part in os.environ.get("NIRMAL_WEIGHTS_ROOTS", "").split(os.pathsep) if part)
        for configured in dict.fromkeys(roots):
            try:
                root = Path(configured).resolve(strict=True)
                if root.is_dir():
                    records = await asyncio.to_thread(_scan_root_sizes, root)
                    for record in records:
                        await asyncio.to_thread(store.upsert_model_artifact, record)
            except (OSError, RuntimeError):
                continue

    async def shutdown() -> None:
        nonlocal closing
        closing = True
        import_stop.set()
        import_executor.shutdown(wait=False, cancel_futures=True)
        await scan_dispatcher.close()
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
    async def internal_error(_: Request, __: Exception) -> JSONResponse:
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

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return {"protocol_version": 1, "session_id": session_id, "state": "ready", "core_version": __version__}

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
    async def import_models(body: _ImportBody = _json_body(_ImportBody)) -> JSONResponse:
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
            except Exception as exc:
                logger.error("Model import %s failed (%s).", operation_id, type(exc).__name__)
            finally:
                async with import_lock:
                    import_busy = False

        # The event loop keeps only weak task references.
        task = asyncio.create_task(run_import(), name=f"nirmal-model-import-{operation_id}")
        import_tasks.add(task)
        task.add_done_callback(import_tasks.discard)
        return JSONResponse(status_code=202, content={"operation_id": operation_id})

    @app.post("/api/v1/models/{model_id}/download", status_code=409)
    async def download_model(model_id: str) -> JSONResponse:
        if model_id not in BY_ID:
            raise _ApiFault(404, "not_found", "The requested model was not found.")
        raise _ApiFault(409, "prerequisite_unavailable", "Model downloads are unavailable because this build has no downloader.")

    @app.get("/api/v1/model-downloads/{download_id}")
    async def get_download(download_id: str) -> None:
        raise _ApiFault(404, "not_found", "The requested model download was not found.")

    @app.delete("/api/v1/model-downloads/{download_id}")
    async def delete_download(download_id: str) -> None:
        raise _ApiFault(404, "not_found", "The requested model download was not found.")

    @app.put("/api/v1/credentials/huggingface")
    async def put_huggingface_credential(body: _CredentialBody = _json_body(_CredentialBody)) -> dict[str, bool]:
        credentials["huggingface"] = body.token
        return {"configured": True}

    @app.delete("/api/v1/credentials/huggingface")
    async def delete_huggingface_credential() -> dict[str, bool]:
        credentials["huggingface"] = None
        return {"configured": False}

    @app.post("/api/v1/jobs", status_code=202)
    async def create_job(body: JobCreateRequest = _json_body(JobCreateRequest)) -> JSONResponse:
        # A profile can supply model_id/device_policy/device_ids. Resolve the
        # capability snapshot before entering the store, then validate the final
        # merged settings inside JobStore's profile-merge transaction. This keeps
        # validation and the stored request tied to one profile revision.
        observed_device_ids: set[str] | None = None
        if body.profile_id is not None or body.settings.device_policy == "explicit":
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
        if result.changed and getattr(result.snapshot.state, "value", result.snapshot.state) in {"probing", "scanning"}:
            await scan_dispatcher.submit(job_id)
        snapshot = _pydantic_dump(result.snapshot)
        return JSONResponse(status_code=202 if result.changed else 200, content=snapshot)

    @app.post("/api/v1/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> JSONResponse:
        return await control("request_cancel", job_id)

    @app.get("/api/v1/jobs/{job_id}/spans")
    async def get_spans(job_id: str) -> Any:
        return _pydantic_dump(await asyncio.to_thread(store.get_spans, job_id))

    @app.patch("/api/v1/jobs/{job_id}/spans/{span_id}")
    async def patch_span(job_id: str, span_id: str, body: SpanPatch = _json_body(SpanPatch)) -> Any:
        return _pydantic_dump(await asyncio.to_thread(store.patch_span, job_id, span_id, body))

    @app.post("/api/v1/shutdown", status_code=202)
    async def request_shutdown() -> JSONResponse:
        if not closing:
            loop = asyncio.get_running_loop()
            loop.call_later(0.05, on_shutdown)
        return JSONResponse(status_code=202, content={"state": "shutting_down"})

    @app.websocket("/api/v1/events")
    async def events(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            frame = await asyncio.wait_for(websocket.receive_json(), timeout=WS_AUTH_TIMEOUT_SECONDS)
        except (asyncio.TimeoutError, KeyError, TypeError, ValueError, RuntimeError, WebSocketDisconnect):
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
                        await websocket.send_json(_error_content("not_found", "A subscribed job was not found."))
                    except NirmalError as exc:
                        status = _core_error_status(exc)
                        await websocket.send_json(_error_content(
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
