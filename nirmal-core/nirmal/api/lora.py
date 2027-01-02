"""Authenticated API routes for the optional, separate LoRA modules."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
from typing import Any, Callable
from uuid import uuid4

from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nirmal.adapters.video import (
    ADAPTER_MANIFEST_VERSION,
    LOCAL_TRAINING_UNAVAILABLE_REASON,
    RUNTIME_NOT_LOADED_REASON,
    load_and_verify_adapter_stack,
)
from nirmal.core.errors import ConflictError, NotFoundError, PrerequisiteUnavailableError, ValidationFailure
from nirmal.api.jobs import GpuWorkGate
from nirmal.nemo_lora import (
    NEMO_ADAPTER_FAMILY,
    LORA_CONFIG_PREFIX_BY_BACKEND,
    NeMoRunRequest,
    WORKFLOW_SPECS,
    build_nemo_rl_plan,
    describe_qlora_status,
    probe_nemo_prerequisites,
    run_nemo_rl_plan,
)
from nirmal.nemo_lora.models import NeMoExecutionResult, NeMoPrerequisiteReport

_DEFAULT_NEMO_PROBE = probe_nemo_prerequisites


class _StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class VideoAdapterVerifyRequest(_StrictBody):
    manifest_path: str = Field(min_length=1, max_length=4096)
    allowed_root: str = Field(min_length=1, max_length=4096)


def _json_body(model: type[BaseModel]) -> Any:
    async def parse(request: Request) -> Any:
        try:
            return model.model_validate_json(await request.body())
        except ValidationError as exc:
            errors = exc.errors(include_url=False, include_context=False, include_input=False)
            raise RequestValidationError(errors) from None

    return Depends(parse)


def _resolved_local_directory(raw: str, *, field: str) -> Path:
    if "\x00" in raw or raw.startswith(("\\\\", "//")):
        raise ValidationFailure(f"{field} must be an absolute local directory", details={"field": field})
    candidate = Path(raw)
    if not candidate.is_absolute():
        raise ValidationFailure(f"{field} must be an absolute local directory", details={"field": field})
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValidationFailure(f"{field} must be an existing local directory", details={"field": field}) from exc
    if not resolved.is_dir() or str(resolved).startswith(("\\\\", "//")):
        raise ValidationFailure(f"{field} must be an existing local directory", details={"field": field})
    return resolved


def verify_video_adapter_manifest(
    manifest_path: str,
    allowed_root: str,
) -> dict[str, Any]:
    """Verify a local manifest and all adapter weights read-only under one root."""

    root = _resolved_local_directory(allowed_root, field="allowed_root")
    if "\x00" in manifest_path or manifest_path.startswith(("\\\\", "//")):
        raise ValidationFailure("manifest_path must be an absolute local file", details={"field": "manifest_path"})
    manifest = Path(manifest_path)
    if not manifest.is_absolute():
        raise ValidationFailure("manifest_path must be an absolute local file", details={"field": "manifest_path"})
    try:
        resolved_manifest = manifest.resolve(strict=True)
        common = os.path.commonpath((os.path.normcase(str(root)), os.path.normcase(str(resolved_manifest))))
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValidationFailure("manifest_path must resolve inside allowed_root", details={"field": "manifest_path"}) from exc
    if common != os.path.normcase(str(root)) or not resolved_manifest.is_file():
        raise ValidationFailure("manifest_path must name a file inside allowed_root", details={"field": "manifest_path"})

    descriptor = load_and_verify_adapter_stack(manifest, allowed_roots=(root,))
    return {
        "descriptor": descriptor.to_dict(),
        "inference_available": False,
        "reason": RUNTIME_NOT_LOADED_REASON,
    }


def describe_lora_modules(report: NeMoPrerequisiteReport) -> dict[str, Any]:
    """Build the truthful API status response from observed prerequisites."""

    image_available = report.nemo_rl_image.available and report.nemo_rl_image.state == "available"
    execution_available = report.container_ready and image_available
    if not report.container_ready:
        nemo_reason = "; ".join(report.blockers) or "The isolated NeMo RL container prerequisites are unavailable."
    elif not image_available:
        nemo_reason = report.nemo_rl_image.reason or "The NeMo RL image is not available locally."
    else:
        nemo_reason = (
            "Container prerequisites are present. Training still requires an explicit NeMo RL run request; "
            "live training has not been verified by this build."
        )
    qlora = describe_qlora_status().model_dump(mode="json")
    return {
        "video": {
            "adapter_family": "ltx_video_lora",
            "manifest_format": f"nirmal.video-adapter-stack.v{ADAPTER_MANIFEST_VERSION}",
            "verifier_available": True,
            "inference_available": False,
            "training_available": False,
            "reason": f"{RUNTIME_NOT_LOADED_REASON} {LOCAL_TRAINING_UNAVAILABLE_REASON}",
        },
        "nemo_rl": {
            "adapter_family": NEMO_ADAPTER_FAMILY,
            "workflow_support": list(WORKFLOW_SPECS),
            "backends": dict(LORA_CONFIG_PREFIX_BY_BACKEND),
            "prerequisites": report.model_dump(mode="json"),
            "container_plan_available": True,
            "execution_available": execution_available,
            "reason": nemo_reason,
        },
        "nemo_framework_qlora": {
            "available": False,
            "distinct_from_nemo_rl": True,
            "reason": qlora["reason"],
        },
    }


class _NemoRun:
    def __init__(self, run_id: str, plan_sha256: str, cancel_event: threading.Event) -> None:
        self.run_id = run_id
        self.plan_sha256 = plan_sha256
        self.cancel_event = cancel_event
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.state = "running"
        self.result: NeMoExecutionResult | None = None
        self.failure: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "state": self.state,
            "created_at": self.created_at,
            "plan_sha256": self.plan_sha256,
            "local_training_verified": False,
        }
        if self.result is not None:
            payload.update({
                "execution_status": self.result.status.value,
                "exit_code": self.result.exit_code,
                "duration_seconds": self.result.duration_seconds,
                "reason": self.result.reason,
                "live_execution_verified_in_repo": False,
            })
        if self.failure is not None:
            payload["reason"] = self.failure
        return payload


class NemoRunManager:
    """One-at-a-time NeMo run controller with cancellable background execution."""

    def __init__(
        self,
        *,
        has_active_video_work: Callable[[], bool] | None = None,
        gpu_gate: GpuWorkGate | None = None,
        probe: Callable[..., NeMoPrerequisiteReport] = probe_nemo_prerequisites,
    ) -> None:
        self._lock = threading.RLock()
        self._runs: dict[str, _NemoRun] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nirmal-nemo-rl")
        self._closed = False
        self._has_active_video_work = has_active_video_work
        self._gpu_gate = gpu_gate or GpuWorkGate()
        # Keep module-level monkeypatches used by existing callers and tests
        # effective when they rely on the default argument.
        self._probe = probe_nemo_prerequisites if probe is _DEFAULT_NEMO_PROBE else probe

    def submit(self, request: NeMoRunRequest) -> dict[str, Any]:
        if self._has_active_video_work is not None and self._has_active_video_work():
            raise ConflictError("Pause or finish the active video job before starting NeMo RL training.")
        reservation_owner = f"nemo:{uuid4()}"
        if not self._gpu_gate.try_acquire(reservation_owner):
            raise ConflictError("The GPU is reserved by an active video or NeMo workload.")
        submitted = False
        try:
            report = self._probe(container_image=request.container_image)
            blockers = list(report.blockers)
            if report.container_ready and not report.nemo_rl_image.available:
                blockers.append(report.nemo_rl_image.reason or "NeMo RL image is not available locally.")
            if blockers or not report.container_ready or not report.nemo_rl_image.available:
                detail = "; ".join(blockers) or "NeMo RL container prerequisites are unavailable."
                raise PrerequisiteUnavailableError(
                    f"Cannot start NeMo RL training: {detail}",
                    details={"blockers": blockers, "qlora_available": False},
                )

            plan = build_nemo_rl_plan(
                request,
                prerequisites=report,
                docker_executable=report.docker_cli.path or "docker",
            )
            if not plan.can_execute_locally:
                raise PrerequisiteUnavailableError(
                    "Cannot start NeMo RL training because the runtime probe is not ready.",
                    details={"blockers": list(plan.execution_blockers), "qlora_available": False},
                )

            with self._lock:
                if self._closed:
                    raise PrerequisiteUnavailableError("NeMo RL runner is shutting down.")
                if any(run.state in {"running", "starting"} for run in self._runs.values()):
                    raise ConflictError("A NeMo RL training run is already active.")
                run_id = str(uuid4())
                cancel_event = threading.Event()
                record = _NemoRun(run_id, plan.plan_sha256, cancel_event)
                self._runs[run_id] = record
                try:
                    self._executor.submit(self._execute, record, plan, report, reservation_owner)
                except BaseException:
                    self._runs.pop(run_id, None)
                    raise
                submitted = True
                return record.to_dict()
        finally:
            if not submitted:
                self._gpu_gate.release(reservation_owner)

    def _execute(self, record: _NemoRun, plan: Any, report: NeMoPrerequisiteReport, reservation_owner: str) -> None:
        try:
            result = run_nemo_rl_plan(
                plan,
                prerequisites=report,
                cancel_event=record.cancel_event,
                require_local_image=True,
            )
            with self._lock:
                record.result = result
                record.state = result.status.value
        except Exception as exc:
            with self._lock:
                record.failure = f"NeMo RL run failed ({type(exc).__name__})."
                record.state = "failed"
        finally:
            self._gpu_gate.release(reservation_owner)

    def get(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._runs.get(run_id)
            if record is None:
                raise NotFoundError("NeMo RL run was not found.")
            return record.to_dict()

    def cancel(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._runs.get(run_id)
            if record is None:
                raise NotFoundError("NeMo RL run was not found.")
            if record.state not in {"running", "starting"}:
                return record.to_dict()
            record.cancel_event.set()
            return record.to_dict()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for record in self._runs.values():
                if record.state in {"running", "starting"}:
                    record.cancel_event.set()
        # Keep queued work runnable so it can observe its cancellation event and
        # release its GPU reservation in _execute's finally block.
        self._executor.shutdown(wait=False, cancel_futures=False)


def create_lora_router(
    *,
    manager: NemoRunManager | None = None,
    probe: Callable[..., NeMoPrerequisiteReport] = probe_nemo_prerequisites,
    has_active_video_work: Callable[[], bool] | None = None,
    gpu_gate: GpuWorkGate | None = None,
) -> tuple[APIRouter, NemoRunManager]:
    router = APIRouter()
    run_manager = manager or NemoRunManager(
        has_active_video_work=has_active_video_work,
        gpu_gate=gpu_gate,
        probe=probe,
    )

    @router.get("/api/v1/lora/modules")
    async def lora_modules() -> dict[str, Any]:
        report = await asyncio.to_thread(probe)
        return describe_lora_modules(report)

    @router.post("/api/v1/video-adapters/verify")
    async def verify_video_adapter(body: VideoAdapterVerifyRequest = _json_body(VideoAdapterVerifyRequest)) -> dict[str, Any]:
        return await asyncio.to_thread(verify_video_adapter_manifest, body.manifest_path, body.allowed_root)

    @router.post("/api/v1/nemo-lora/plan")
    async def plan_nemo_rl(request: NeMoRunRequest = _json_body(NeMoRunRequest)) -> dict[str, Any]:
        report = await asyncio.to_thread(probe, container_image=request.container_image)
        plan = build_nemo_rl_plan(request, prerequisites=report, docker_executable=report.docker_cli.path or "docker")
        return plan.model_dump(mode="json")

    @router.post("/api/v1/nemo-lora/runs", status_code=202)
    async def start_nemo_rl(request: NeMoRunRequest = _json_body(NeMoRunRequest)) -> dict[str, Any]:
        return await asyncio.to_thread(run_manager.submit, request)

    @router.get("/api/v1/nemo-lora/runs/{run_id}")
    async def get_nemo_rl_run(run_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(run_manager.get, run_id)

    @router.post("/api/v1/nemo-lora/runs/{run_id}/cancel")
    async def cancel_nemo_rl_run(run_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(run_manager.cancel, run_id)

    return router, run_manager
