"""Strict Pydantic v2 contracts for the optional NeMo RL LoRA module."""

from __future__ import annotations

import ntpath
import posixpath
from enum import Enum
from pathlib import PureWindowsPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .constants import (
    DEFAULT_CONTAINER_IMAGE,
    DEFAULT_SHM_SIZE,
    NEMO_ADAPTER_FAMILY,
    NEMO_FRAMEWORK_QLORA_GUIDE_URL,
)
from .validation import (
    reject_qlora_request,
    validate_config_path,
    validate_container_image,
    validate_container_path,
    validate_env_var_name,
    validate_host_path,
    validate_hydra_override,
    validate_model_id,
    validate_module_list,
    validate_sha256,
    validate_shm_size,
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class NeMoWorkflow(str, Enum):
    SFT = "sft"
    DPO = "dpo"
    GRPO = "grpo"


class NeMoBackend(str, Enum):
    AUTOMODEL = "automodel"
    MEGATRON = "megatron"


class DropoutPosition(str, Enum):
    PRE = "pre"
    POST = "post"


class LoraAInit(str, Enum):
    XAVIER = "xavier"
    UNIFORM = "uniform"


class NeMoQLoRAStatus(_StrictModel):
    """Explicit unavailable status separating NeMo Framework QLoRA from NeMo RL LoRA."""

    available: Literal[False] = False
    workflow: Literal["qlora"] = "qlora"
    runtime_family: Literal["nemo_framework"] = "nemo_framework"
    distinct_from_nemo_rl: Literal[True] = True
    documentation_url: str = NEMO_FRAMEWORK_QLORA_GUIDE_URL
    reason: str = (
        "NeMo Framework QLoRA is a separate workflow from the NeMo RL LoRA guide and "
        "is unavailable in this module until an exact supported runtime, configuration, "
        "and end-to-end test are established."
    )


class NeMoLoraConfig(_StrictModel):
    """Typed LoRA parameters mapped to AutoModel or Megatron config schemas."""

    enabled: bool = True
    dim: Annotated[int, Field(strict=True, ge=1, le=512)] = 8
    alpha: Annotated[int, Field(strict=True, ge=1, le=2048)] = 32
    dropout: Annotated[float, Field(strict=True, ge=0.0, lt=1.0, allow_inf_nan=False)] = 0.0
    dropout_position: DropoutPosition = DropoutPosition.POST
    target_modules: tuple[str, ...] = ()
    exclude_modules: tuple[str, ...] = ()
    match_all_linear: bool = True
    use_triton: bool = True
    lora_A_init: LoraAInit | None = None
    restore_from: str | None = None

    @field_validator("target_modules")
    @classmethod
    def _validate_targets(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return validate_module_list(value, label="target_modules", allow_glob=False)

    @field_validator("exclude_modules")
    @classmethod
    def _validate_excludes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return validate_module_list(value, label="exclude_modules", allow_glob=True)

    @field_validator("restore_from")
    @classmethod
    def _validate_restore_from(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_container_path(value, label="restore_from")

    @model_validator(mode="after")
    def _check_targeting(self) -> "NeMoLoraConfig":
        if self.enabled and not self.match_all_linear and not self.target_modules:
            raise ValueError(
                "specify at least one target_modules entry when match_all_linear is false"
            )
        return self


class NeMoMountRole(str, Enum):
    DATASET = "dataset"
    MODEL = "model"
    CONFIG = "config"
    ADAPTER_IN = "adapter_in"
    CACHE = "cache"
    OUTPUT = "output"
    CHECKPOINTS = "checkpoints"


_READONLY_MOUNT_ROLES: frozenset[NeMoMountRole] = frozenset(
    {
        NeMoMountRole.DATASET,
        NeMoMountRole.MODEL,
        NeMoMountRole.CONFIG,
        NeMoMountRole.ADAPTER_IN,
    }
)
_WRITABLE_MOUNT_ROLES: frozenset[NeMoMountRole] = frozenset(
    {
        NeMoMountRole.OUTPUT,
        NeMoMountRole.CHECKPOINTS,
    }
)
_ROLE_CONTAINER_ROOTS: dict[NeMoMountRole, tuple[str, ...]] = {
    NeMoMountRole.DATASET: ("/data",),
    NeMoMountRole.MODEL: ("/data", "/hf_home"),
    NeMoMountRole.CONFIG: ("/opt/nemo-rl/examples/configs",),
    NeMoMountRole.ADAPTER_IN: ("/adapters",),
    NeMoMountRole.CACHE: ("/hf_home", "/hf_datasets_cache"),
    NeMoMountRole.OUTPUT: ("/output",),
    NeMoMountRole.CHECKPOINTS: ("/checkpoints",),
}


def _host_paths_overlap(left: str, right: str) -> bool:
    """Return whether two normalized local mount paths overlap by ancestry."""
    left_is_windows = bool(PureWindowsPath(left).drive)
    right_is_windows = bool(PureWindowsPath(right).drive)
    if left_is_windows != right_is_windows:
        return False
    path_module = ntpath if left_is_windows else posixpath
    try:
        common = path_module.commonpath((left, right))
    except ValueError:
        # Different Windows drives cannot have a common local mount ancestor.
        return False
    normalized_common = path_module.normcase(common)
    return normalized_common in {
        path_module.normcase(left),
        path_module.normcase(right),
    }


def _host_paths_equal(left: str, right: str) -> bool:
    path_module = ntpath if PureWindowsPath(left).drive else posixpath
    return path_module.normcase(path_module.normpath(left)) == path_module.normcase(
        path_module.normpath(right)
    )


def _readonly_writable_mount_overlap(
    mounts: tuple[tuple[str, bool], ...] | list[tuple[str, bool]],
) -> tuple[str, str] | None:
    """Return mixed-mode host mount paths that overlap by equality or ancestry."""
    prior: list[tuple[str, bool]] = []
    for mount_source, readonly in mounts:
        source = validate_host_path(mount_source, label="mount.source")
        for other_source, other_readonly in prior:
            if other_readonly != readonly and _host_paths_overlap(other_source, source):
                return other_source, source
        prior.append((source, readonly))
    return None


class NeMoMountSpec(_StrictModel):
    """Validated bind mount mapping a local host path to an allowed container path.

    Dataset, model, config, and input-adapter mounts are enforced read-only;
    only dedicated output/checkpoint mounts (and optional cache mounts) may be writable.
    """

    source: str
    target: str
    role: NeMoMountRole = NeMoMountRole.DATASET
    readonly: bool = True

    @field_validator("source")
    @classmethod
    def _validate_source(cls, value: str) -> str:
        return validate_host_path(value, label="mount.source")

    @field_validator("target")
    @classmethod
    def _validate_target(cls, value: str) -> str:
        return validate_container_path(value, label="mount.target")

    @model_validator(mode="after")
    def _enforce_role_policy(self) -> "NeMoMountSpec":
        allowed_roots = _ROLE_CONTAINER_ROOTS[self.role]
        if not any(
            self.target == root or self.target.startswith(root + "/")
            for root in allowed_roots
        ):
            roots_display = ", ".join(allowed_roots)
            raise ValueError(
                f"mount role {self.role.value!r} target must be under {roots_display}"
            )
        if self.role in _READONLY_MOUNT_ROLES and not self.readonly:
            raise ValueError(
                f"mount role {self.role.value!r} must be read-only (readonly=True)"
            )
        if self.role in _WRITABLE_MOUNT_ROLES and self.readonly:
            raise ValueError(
                f"mount role {self.role.value!r} requires a dedicated writable mount (readonly=False)"
            )
        return self


class NeMoRunRequest(_StrictModel):
    """Validated request used to build a safe external Linux container plan."""

    workflow: NeMoWorkflow
    backend: NeMoBackend
    model_id: str
    config_path: str | None = None
    container_image: str = DEFAULT_CONTAINER_IMAGE
    shm_size: str = DEFAULT_SHM_SIZE
    tensor_parallel_size: Annotated[int, Field(strict=True, ge=1, le=64)] = 1
    lora: NeMoLoraConfig = Field(default_factory=NeMoLoraConfig)
    mounts: tuple[NeMoMountSpec, ...] = ()
    env_vars: tuple[str, ...] = ("HF_HOME", "HF_DATASETS_CACHE")
    extra_overrides: tuple[str, ...] = ()
    quantization: str | None = None

    @field_validator("container_image")
    @classmethod
    def _validate_image(cls, value: str) -> str:
        return validate_container_image(value)

    @field_validator("shm_size")
    @classmethod
    def _validate_shm(cls, value: str) -> str:
        return validate_shm_size(value)

    @field_validator("env_vars")
    @classmethod
    def _validate_envs(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: list[str] = []
        for name in value:
            validated = validate_env_var_name(name)
            if validated not in seen:
                seen.append(validated)
        return tuple(seen)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "NeMoRunRequest":
        if self.quantization is not None:
            reject_qlora_request(self.quantization, context="quantization")
            raise ValueError(
                "quantization overrides (including QLoRA) are not supported in NeMo RL LoRA plans"
            )
        validated_model = validate_model_id(self.model_id, backend=self.backend.value)
        object.__setattr__(self, "model_id", validated_model)

        if self.config_path is not None:
            validated_cfg = validate_config_path(self.config_path)
            object.__setattr__(self, "config_path", validated_cfg)

        if (
            self.backend is NeMoBackend.AUTOMODEL
            and self.lora.enabled
            and self.tensor_parallel_size > 1
            and self.lora.use_triton
        ):
            raise ValueError(
                "AutoModel LoRA does not support Triton kernels when tensor_parallel_size > 1; "
                "set lora.use_triton=False"
            )

        targets = [mount.target for mount in self.mounts]
        if len(set(targets)) != len(targets):
            raise ValueError("mount targets must be unique")

        overlap = _readonly_writable_mount_overlap(
            [(mount.source, mount.readonly) for mount in self.mounts]
        )
        if overlap is not None:
            left, right = overlap
            if _host_paths_equal(left, right):
                raise ValueError(
                    f"host path {left!r} cannot be mounted both read-only and writable"
                )
            raise ValueError(
                f"host mount sources overlap across read-only and writable mounts: {left!r} and {right!r}"
            )

        validated_overrides = tuple(
            validate_hydra_override(
                item,
                workflow=self.workflow.value,
                backend=self.backend.value,
            )
            for item in self.extra_overrides
        )
        object.__setattr__(self, "extra_overrides", validated_overrides)
        return self


class NeMoAdapterRecord(_StrictModel):
    """Metadata record for an external NeMo RL LLM/VLM LoRA adapter.

    Strictly separated from video restoration adapters: never compatible with
    ``JobSettings.lora_paths`` or LTX/VSR pipelines.
    """

    adapter_family: Literal["nemo_rl_llm_vlm_lora"] = NEMO_ADAPTER_FAMILY
    is_video_adapter: Literal[False] = False
    base_model_id: str
    base_model_revision: str | None = None
    workflow: NeMoWorkflow
    backend: NeMoBackend
    lora_config_prefix: str
    adapter_path: str
    sha256: str
    license_id: str

    @field_validator("base_model_id")
    @classmethod
    def _validate_base_model(cls, value: str) -> str:
        return validate_model_id(value)

    @field_validator("adapter_path")
    @classmethod
    def _validate_adapter_path(cls, value: str) -> str:
        # Host-side metadata path: must be an absolute local path with no UNC/share,
        # traversal, or shell metacharacters, matching the mount-source policy.
        return validate_host_path(value, label="adapter_path")

    @field_validator("sha256")
    @classmethod
    def _validate_digest(cls, value: str) -> str:
        return validate_sha256(value)

    @field_validator("license_id")
    @classmethod
    def _validate_license(cls, value: str) -> str:
        if not value or not value.strip() or any(ord(ch) < 32 for ch in value):
            raise ValueError("license_id must be a non-empty single-line string")
        return value.strip()

    @model_validator(mode="after")
    def _check_prefix(self) -> "NeMoAdapterRecord":
        expected = (
            "policy.automodel_cfg.lora_cfg"
            if self.backend is NeMoBackend.AUTOMODEL
            else "policy.megatron_cfg.peft"
        )
        if self.lora_config_prefix != expected:
            raise ValueError(f"backend {self.backend.value!r} requires lora_config_prefix={expected!r}")
        return self


class NeMoComponentStatus(_StrictModel):
    """Truthful probe result for a single runtime prerequisite."""

    state: Literal["available", "unavailable", "not_applicable", "unprobed"]
    available: bool
    path: str | None = None
    detail: str | None = None
    reason: str | None = None


class NeMoGpuInfo(_StrictModel):
    uuid: str
    name: str
    vram_total_bytes: int | None = None
    vram_free_bytes: int | None = None


class NeMoPrerequisiteReport(_StrictModel):
    """Observed host/runtime readiness for isolated NeMo RL Linux containers."""

    host_os: str
    host_platform: str
    docker_cli: NeMoComponentStatus
    docker_daemon: NeMoComponentStatus
    nvidia_container_runtime: NeMoComponentStatus
    wsl: NeMoComponentStatus
    nvidia_smi: NeMoComponentStatus
    nemo_rl_image: NeMoComponentStatus
    gpus: tuple[NeMoGpuInfo, ...] = ()
    container_ready: bool
    local_training_verified: Literal[False] = False
    qlora: NeMoQLoRAStatus = Field(default_factory=NeMoQLoRAStatus)
    blockers: tuple[str, ...] = ()


class NeMoExecutionStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class NeMoExecutionResult(_StrictModel):
    """Outcome of running a validated NeMo RL Docker plan without a shell."""

    status: NeMoExecutionStatus
    exit_code: int | None
    container_name: str
    docker_argv: tuple[str, ...]
    plan_sha256: str
    duration_seconds: float
    stdout_tail: str
    stderr_tail: str
    reason: str | None = None
    live_execution_verified_in_repo: Literal[False] = False


class NeMoRLRunPlan(_StrictModel):
    """Immutable, shell-free plan for launching NeMo RL in an external Linux container."""

    workflow: NeMoWorkflow
    backend: NeMoBackend
    model_id: str
    config_path: str
    entrypoint: str
    lora_config_prefix: str
    container_image: str
    mounts: tuple[NeMoMountSpec, ...]
    env_vars: tuple[str, ...]
    overrides: tuple[str, ...]
    inner_argv: tuple[str, ...]
    docker_argv: tuple[str, ...]
    shell_free: Literal[True] = True
    can_execute_locally: bool
    local_training_verified: Literal[False] = False
    qlora_available: Literal[False] = False
    execution_blockers: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    plan_sha256: str
