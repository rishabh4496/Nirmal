"""Safe, shell-free argv plan builder for isolated NeMo RL LoRA containers."""

from __future__ import annotations

import hashlib
import json
from pathlib import PureWindowsPath
from typing import Sequence

from nirmal.core.errors import PrerequisiteUnavailableError

from .constants import (
    DEFAULT_CONTAINER_WORKDIR,
    LORA_CONFIG_PREFIX_BY_BACKEND,
    WORKFLOW_SPECS,
)
from .models import (
    NeMoBackend,
    NeMoLoraConfig,
    NeMoMountSpec,
    NeMoPrerequisiteReport,
    NeMoQLoRAStatus,
    NeMoRLRunPlan,
    NeMoRunRequest,
)
from .probe import probe_nemo_prerequisites
from .validation import assert_safe_argv, check_megatron_family_note


def describe_qlora_status() -> NeMoQLoRAStatus:
    """Return the explicit unavailable contract for NeMo Framework QLoRA."""

    return NeMoQLoRAStatus()


def _format_hydra_list(items: Sequence[str]) -> str:
    if not items:
        return "[]"
    formatted: list[str] = []
    for item in items:
        if "*" in item:
            # Hydra YAML list syntax; safe because argv is never passed to a shell.
            formatted.append(f'"{item}"')
        else:
            formatted.append(item)
    return "[" + ",".join(formatted) + "]"


def _build_lora_overrides(
    *,
    backend: NeMoBackend,
    lora: NeMoLoraConfig,
    tensor_parallel_size: int,
    requires_rollout_refit: bool,
) -> list[str]:
    prefix = LORA_CONFIG_PREFIX_BY_BACKEND[backend.value]
    if not lora.enabled:
        return [f"{prefix}.enabled=false"]

    overrides = [
        f"{prefix}.enabled=true",
        f"{prefix}.dim={lora.dim}",
        f"{prefix}.alpha={lora.alpha}",
        f"{prefix}.dropout={lora.dropout}",
        f"{prefix}.dropout_position={lora.dropout_position.value}",
        f"{prefix}.target_modules={_format_hydra_list(lora.target_modules)}",
        f"{prefix}.exclude_modules={_format_hydra_list(lora.exclude_modules)}",
    ]
    if backend is NeMoBackend.AUTOMODEL:
        overrides.append(
            f"{prefix}.match_all_linear={'true' if lora.match_all_linear else 'false'}"
        )
        effective_triton = lora.use_triton and tensor_parallel_size == 1
        overrides.append(f"{prefix}.use_triton={'true' if effective_triton else 'false'}")
    if lora.lora_A_init is not None:
        overrides.append(f"{prefix}.lora_A_init={lora.lora_A_init.value}")
    if lora.restore_from is not None:
        overrides.append(f"{prefix}.restore_from={lora.restore_from}")
    if backend is NeMoBackend.MEGATRON and requires_rollout_refit:
        # Documented requirement for Megatron LoRA rollout algorithms (e.g. GRPO).
        overrides.append("policy.generation.lora_refit_mode=merged")
    return overrides


def _docker_mount_source(source: str) -> str:
    """Format a validated host path for Docker Desktop/Engine ``--mount``."""

    win = PureWindowsPath(source)
    if win.drive:
        return win.as_posix()
    return source


def _format_mount_arg(mount: NeMoMountSpec) -> str:
    spec = f"type=bind,source={_docker_mount_source(mount.source)},target={mount.target}"
    if mount.readonly:
        spec += ",readonly"
    return spec


def _plan_digest(payload: dict[str, object]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def compute_plan_sha256(plan: NeMoRLRunPlan) -> str:
    """Recompute the canonical SHA-256 digest for a ``NeMoRLRunPlan``."""

    digest_payload: dict[str, object] = {
        "workflow": plan.workflow.value,
        "backend": plan.backend.value,
        "model_id": plan.model_id,
        "config_path": plan.config_path,
        "entrypoint": plan.entrypoint,
        "lora_config_prefix": plan.lora_config_prefix,
        "container_image": plan.container_image,
        "mounts": [mount.model_dump(mode="json") for mount in plan.mounts],
        "env_vars": list(plan.env_vars),
        "inner_argv": list(plan.inner_argv),
        "docker_argv": list(plan.docker_argv),
    }
    return _plan_digest(digest_payload)


def build_nemo_rl_plan(
    request: NeMoRunRequest,
    *,
    prerequisites: NeMoPrerequisiteReport | None = None,
    docker_executable: str = "docker",
) -> NeMoRLRunPlan:
    """Construct a deterministic, shell-free Docker + NeMo RL argv plan."""

    spec = WORKFLOW_SPECS[request.workflow.value]
    backend_key = request.backend.value
    config_path = request.config_path or spec.default_configs[backend_key]
    lora_prefix = LORA_CONFIG_PREFIX_BY_BACKEND[backend_key]

    report = prerequisites if prerequisites is not None else probe_nemo_prerequisites(
        container_image=request.container_image
    )

    warnings: list[str] = []
    if request.backend is NeMoBackend.MEGATRON:
        note = check_megatron_family_note(request.model_id)
        if note:
            warnings.append(note)
    if request.container_image.endswith(":latest"):
        warnings.append(
            "Container image uses mutable tag ':latest'; pin an explicit version tag or @sha256 digest for reproducible runs."
        )

    overrides: list[str] = [
        f"policy.model_name={request.model_id}",
        f"policy.automodel_cfg.enabled={'true' if request.backend is NeMoBackend.AUTOMODEL else 'false'}",
        f"policy.megatron_cfg.enabled={'true' if request.backend is NeMoBackend.MEGATRON else 'false'}",
    ]
    if request.backend is NeMoBackend.AUTOMODEL and request.tensor_parallel_size > 1:
        overrides.append(
            f"policy.automodel_cfg.tensor_parallel_size={request.tensor_parallel_size}"
        )
    elif request.backend is NeMoBackend.MEGATRON and request.tensor_parallel_size > 1:
        overrides.append(
            f"policy.megatron_cfg.tensor_model_parallel_size={request.tensor_parallel_size}"
        )

    overrides.extend(
        _build_lora_overrides(
            backend=request.backend,
            lora=request.lora,
            tensor_parallel_size=request.tensor_parallel_size,
            requires_rollout_refit=spec.requires_rollout_refit,
        )
    )
    overrides.extend(request.extra_overrides)

    inner_argv = assert_safe_argv(
        [
            "uv",
            "run",
            "python",
            spec.entrypoint,
            "--config",
            config_path,
            *overrides,
        ]
    )

    docker_parts: list[str] = [
        docker_executable,
        "run",
        "--rm",
        "--runtime=nvidia",
        "--gpus",
        "all",
        f"--shm-size={request.shm_size}",
        "--ulimit",
        "memlock=-1",
        "--workdir",
        DEFAULT_CONTAINER_WORKDIR,
    ]
    for mount in request.mounts:
        docker_parts.extend(["--mount", _format_mount_arg(mount)])
    for env_name in request.env_vars:
        # Forward by name only so secret values never appear in argv or serialized plans.
        docker_parts.extend(["-e", env_name])
    docker_parts.append(request.container_image)
    docker_parts.extend(inner_argv)
    docker_argv = assert_safe_argv(docker_parts)

    # A plan is executable only when the Docker/WSL/NVIDIA runtime AND the exact
    # requested image are present. The probe deliberately keeps ``container_ready``
    # (runtime-only) separate from image presence, so the image must be gated here;
    # otherwise a plan would report can_execute_locally=True for an image that is
    # not cached and no blocker would explain why.
    blockers = list(report.blockers)
    image_ready = report.nemo_rl_image.available
    if report.container_ready and not image_ready:
        blockers.append(
            report.nemo_rl_image.reason
            or f"Container image '{request.container_image}' is not present locally; pull it before running."
        )
    can_execute = report.container_ready and image_ready

    digest_payload: dict[str, object] = {
        "workflow": request.workflow.value,
        "backend": backend_key,
        "model_id": request.model_id,
        "config_path": config_path,
        "entrypoint": spec.entrypoint,
        "lora_config_prefix": lora_prefix,
        "container_image": request.container_image,
        "mounts": [mount.model_dump(mode="json") for mount in request.mounts],
        "env_vars": list(request.env_vars),
        "inner_argv": list(inner_argv),
        "docker_argv": list(docker_argv),
    }

    return NeMoRLRunPlan(
        workflow=request.workflow,
        backend=request.backend,
        model_id=request.model_id,
        config_path=config_path,
        entrypoint=spec.entrypoint,
        lora_config_prefix=lora_prefix,
        container_image=request.container_image,
        mounts=request.mounts,
        env_vars=request.env_vars,
        overrides=tuple(overrides),
        inner_argv=inner_argv,
        docker_argv=docker_argv,
        can_execute_locally=can_execute,
        execution_blockers=tuple(blockers),
        warnings=tuple(warnings),
        plan_sha256=_plan_digest(digest_payload),
    )


def prepare_nemo_rl_run(
    request: NeMoRunRequest,
    *,
    prerequisites: NeMoPrerequisiteReport | None = None,
    require_ready: bool = False,
) -> NeMoRLRunPlan:
    """Build a plan and optionally fail truthfully if host prerequisites are missing."""

    report = prerequisites if prerequisites is not None else probe_nemo_prerequisites(
        container_image=request.container_image
    )
    docker_exe = report.docker_cli.path or "docker"
    plan = build_nemo_rl_plan(
        request,
        prerequisites=report,
        docker_executable=docker_exe,
    )
    if require_ready and not plan.can_execute_locally:
        detail = "; ".join(plan.execution_blockers) or "NeMo RL Linux container runtime is unavailable."
        raise PrerequisiteUnavailableError(
            f"NeMo RL container runtime is unavailable: {detail}",
            details={
                "blockers": list(plan.execution_blockers),
                "workflow": plan.workflow.value,
                "backend": plan.backend.value,
                "qlora_available": False,
                "plan_sha256": plan.plan_sha256,
            },
        )
    return plan
