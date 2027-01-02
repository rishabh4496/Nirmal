"""Input, model, path, mount, Hydra override, and argv validation helpers."""

from __future__ import annotations

import math
import ntpath
import posixpath
import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import Sequence

from nirmal.core.errors import ValidationFailure
from nirmal.core.paths import is_safe_local_path

from .constants import (
    ALLOWED_BACKEND_OVERRIDE_KEYS,
    ALLOWED_CLUSTER_KEYS,
    ALLOWED_CONTAINER_MOUNT_ROOTS,
    ALLOWED_DATA_KEYS,
    ALLOWED_ENV_VARS,
    ALLOWED_LOGGER_KEYS,
    ALLOWED_POLICY_OVERRIDE_KEYS,
    ALLOWED_PRECISION_VALUES,
    ALLOWED_WORKFLOW_OVERRIDE_KEYS,
    DISALLOWED_QLORA_MARKERS,
    DISALLOWED_VIDEO_MODEL_IDS,
    DISALLOWED_VIDEO_MODEL_MARKERS,
    MEGATRON_LLM_FAMILY_PREFIXES,
    MEGATRON_VLM_FAMILY_PREFIXES,
    NEMO_FRAMEWORK_QLORA_GUIDE_URL,
    SHELL_EXECUTABLES,
)


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_SHELL_META_RE = re.compile(r"[;&|`$(){}<>\\'\"!?*~#]")
_HOST_PATH_META_RE = re.compile(r"[;&|`$(){}<>'\"!?*~#]")
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_HF_REPO_ID_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
)
_CONFIG_PATH_RE = re.compile(r"^examples/configs/[A-Za-z0-9][A-Za-z0-9._/-]{0,191}\.ya?ml$")
_MODULE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
_EXCLUDE_MODULE_GLOB_RE = re.compile(r"^[A-Za-z0-9_*.-]{1,128}$")
_CONTAINER_IMAGE_RE = re.compile(
    r"^(?:[A-Za-z0-9][A-Za-z0-9._-]*(?::[0-9]{1,5})?/)?"
    r"[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)*"
    r"(?::[A-Za-z0-9_][A-Za-z0-9._-]{0,127}|@sha256:[0-9a-f]{64})$"
)
_SHM_SIZE_RE = re.compile(r"^[1-9][0-9]{0,4}[mgkMGK]$")
_HYDRA_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*$")
_SAFE_SCALAR_STR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@:-]{0,191}$")
_SAFE_INT_RE = re.compile(r"^[0-9]+$")
_SAFE_FLOAT_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_WINDOWS_DRIVE_ROOT_RE = re.compile(r"^[A-Za-z]:\\?$")
_DISALLOWED_HOST_DIRS = frozenset(
    {
        "/",
        "/bin",
        "/boot",
        "/dev",
        "/etc",
        "/lib",
        "/lib64",
        "/proc",
        "/root",
        "/sbin",
        "/sys",
        "/usr",
        "/var",
        "c:\\windows",
        "c:\\program files",
        "c:\\program files (x86)",
        "c:\\system32",
    }
)


def _reject_control_chars(value: str, label: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValidationFailure(f"{label} must be a non-empty string")
    if _CONTROL_CHARS_RE.search(value):
        raise ValidationFailure(f"{label} must not contain control characters or newlines")


def reject_qlora_request(text: str, *, context: str = "configuration") -> None:
    """Reject NeMo Framework QLoRA requests explicitly as a distinct unavailable workflow."""

    lowered = text.casefold()
    if any(marker in lowered for marker in DISALLOWED_QLORA_MARKERS):
        raise ValidationFailure(
            f"NeMo Framework QLoRA is unavailable in the NeMo RL LoRA module ({context}). "
            f"See {NEMO_FRAMEWORK_QLORA_GUIDE_URL} for the separate workflow.",
            code="qlora_unavailable",
            details={
                "workflow": "qlora",
                "separate_guide_url": NEMO_FRAMEWORK_QLORA_GUIDE_URL,
            },
        )


def validate_model_id(model_id: str, *, backend: str = "automodel") -> str:
    """Validate a Hugging Face LLM/VLM identifier and block Nirmal video models."""

    _reject_control_chars(model_id, "model_id")
    if model_id.startswith("-"):
        raise ValidationFailure("model_id must not start with '-'")
    if _URL_SCHEME_RE.match(model_id):
        raise ValidationFailure("model_id must not be a URL")
    if _SHELL_META_RE.search(model_id) or any(ch.isspace() for ch in model_id):
        raise ValidationFailure("model_id contains forbidden characters")
    if ".." in model_id:
        raise ValidationFailure("model_id must not contain path traversal segments")

    lowered = model_id.casefold()
    if lowered in DISALLOWED_VIDEO_MODEL_IDS or any(
        marker in lowered for marker in DISALLOWED_VIDEO_MODEL_MARKERS
    ):
        raise ValidationFailure(
            f"'{model_id}' is a video/vision-restoration model, not a NeMo RL LLM/VLM model. "
            "NeMo RL adapters must never be targeted at Nirmal LTX/VSR video pipelines.",
            code="incompatible_model_family",
        )
    if not _HF_REPO_ID_RE.fullmatch(model_id):
        raise ValidationFailure(
            "model_id must be a Hugging Face 'org/model' repository identifier "
            "(alphanumeric, '.', '_', '-' only)"
        )
    if backend not in {"automodel", "megatron"}:
        raise ValidationFailure(f"unsupported backend: {backend!r}")
    return model_id


def check_megatron_family_note(model_id: str) -> str | None:
    """Return a warning if a model is outside NeMo RL's curated Megatron-Bridge list."""

    _, _, repo_name = model_id.partition("/")
    lowered = repo_name.casefold()
    all_prefixes = MEGATRON_LLM_FAMILY_PREFIXES + MEGATRON_VLM_FAMILY_PREFIXES
    if any(lowered.startswith(prefix) for prefix in all_prefixes):
        return None
    return (
        f"'{model_id}' is not in the curated NeMo RL Megatron-Bridge model family list; "
        "verify checkpoint bridge support before running on a Linux GPU host."
    )


def validate_config_path(config_path: str) -> str:
    """Validate a repo-relative NeMo RL YAML config path under ``examples/configs/``."""

    _reject_control_chars(config_path, "config_path")
    if config_path.startswith(("-", "/", "\\")) or _URL_SCHEME_RE.match(config_path):
        raise ValidationFailure("config_path must be a relative path under examples/configs/")
    if _SHELL_META_RE.search(config_path) or any(ch.isspace() for ch in config_path):
        raise ValidationFailure("config_path contains forbidden characters")
    if ".." in PurePosixPath(config_path).parts or "//" in config_path or "\\" in config_path:
        raise ValidationFailure("config_path must not contain traversal segments or backslashes")
    normalized = posixpath.normpath(config_path)
    if not _CONFIG_PATH_RE.fullmatch(normalized):
        raise ValidationFailure(
            "config_path must match 'examples/configs/<name>.yaml' (or .yml)"
        )
    reject_qlora_request(normalized, context="config_path")
    return normalized


def validate_container_image(image: str) -> str:
    """Validate a pinned Docker/OCI image reference without shell metacharacters."""

    _reject_control_chars(image, "container_image")
    if image.startswith("-") or any(ch.isspace() for ch in image) or _SHELL_META_RE.search(image):
        raise ValidationFailure("container_image contains forbidden characters")
    if not _CONTAINER_IMAGE_RE.fullmatch(image):
        raise ValidationFailure(
            "container_image must be an explicit tagged or sha256-digested OCI reference "
            "(for example 'nvcr.io/nvidia/nemo-rl:latest')"
        )
    return image


def validate_shm_size(shm_size: str) -> str:
    _reject_control_chars(shm_size, "shm_size")
    if not _SHM_SIZE_RE.fullmatch(shm_size):
        raise ValidationFailure("shm_size must be a positive integer followed by k, m, or g")
    return shm_size.lower()


def validate_container_path(path: str, *, label: str = "container path", allow_root_only: bool = False) -> str:
    """Validate an absolute POSIX path inside the isolated Linux container."""

    _reject_control_chars(path, label)
    if "\\" in path or _URL_SCHEME_RE.match(path):
        raise ValidationFailure(f"{label} must be an absolute POSIX container path")
    if _SHELL_META_RE.search(path) or any(ch.isspace() for ch in path) or "," in path or ":" in path:
        raise ValidationFailure(f"{label} contains forbidden characters")
    if not path.startswith("/"):
        raise ValidationFailure(f"{label} must start with '/'")
    parts = PurePosixPath(path).parts
    if ".." in parts:
        raise ValidationFailure(f"{label} must not contain '..' traversal segments")
    normalized = posixpath.normpath(path)
    if normalized == "/":
        raise ValidationFailure(f"{label} must not be '/'")
    if not any(
        normalized == root or normalized.startswith(root + "/")
        for root in ALLOWED_CONTAINER_MOUNT_ROOTS
    ):
        allowed = ", ".join(ALLOWED_CONTAINER_MOUNT_ROOTS)
        raise ValidationFailure(f"{label} must reside under an allowed container root: {allowed}")
    if allow_root_only and normalized not in ALLOWED_CONTAINER_MOUNT_ROOTS:
        allowed = ", ".join(ALLOWED_CONTAINER_MOUNT_ROOTS)
        raise ValidationFailure(f"{label} must be one of: {allowed}")
    return normalized


def validate_host_path(path: str, *, label: str = "host_path") -> str:
    """Validate an absolute local host directory path (Windows or POSIX) for bind mounting."""

    _reject_control_chars(path, label)
    if not is_safe_local_path(path):
        raise ValidationFailure(f"{label} must be an absolute local filesystem path")
    if path.startswith("-") or _URL_SCHEME_RE.match(path):
        raise ValidationFailure(f"{label} must be an absolute local filesystem path")
    if path.startswith(("\\\\", "//")):
        raise ValidationFailure(f"{label} must not be a UNC or network share path")
    if "," in path or _HOST_PATH_META_RE.search(path):
        raise ValidationFailure(f"{label} contains forbidden characters for Docker --mount")
    if "\t" in path or "\r" in path or "\n" in path:
        raise ValidationFailure(f"{label} must not contain tabs or newlines")

    is_win = bool(PureWindowsPath(path).drive)
    is_posix = path.startswith("/")
    if not is_win and "\\" in path:
        raise ValidationFailure(f"{label} must not contain backslashes in a POSIX path")
    if not (is_win or is_posix):
        raise ValidationFailure(f"{label} must be an absolute local path")

    if is_win:
        win = PureWindowsPath(path)
        if not win.is_absolute():
            raise ValidationFailure(f"{label} must be an absolute Windows path")
        if ".." in win.parts:
            raise ValidationFailure(f"{label} must not contain '..' traversal segments")
        normalized = ntpath.normpath(str(win))
        if _WINDOWS_DRIVE_ROOT_RE.fullmatch(normalized):
            raise ValidationFailure(f"{label} must not mount an entire drive root")
        if normalized.casefold() in _DISALLOWED_HOST_DIRS:
            raise ValidationFailure(f"{label} must not mount a system directory")
        return normalized

    posix = PurePosixPath(path)
    if ".." in posix.parts:
        raise ValidationFailure(f"{label} must not contain '..' traversal segments")
    normalized = posixpath.normpath(path)
    if normalized in _DISALLOWED_HOST_DIRS:
        raise ValidationFailure(f"{label} must not mount a system directory")
    return normalized


def validate_module_list(
    modules: Sequence[str],
    *,
    label: str,
    allow_glob: bool,
) -> tuple[str, ...]:
    pattern = _EXCLUDE_MODULE_GLOB_RE if allow_glob else _MODULE_NAME_RE
    cleaned: list[str] = []
    for item in modules:
        _reject_control_chars(item, label)
        if item.startswith("-") or ".." in item or not pattern.fullmatch(item):
            raise ValidationFailure(f"{label} contains an invalid module pattern: {item!r}")
        if item not in cleaned:
            cleaned.append(item)
    return tuple(cleaned)


def validate_env_var_name(name: str) -> str:
    _reject_control_chars(name, "env var name")
    if name not in ALLOWED_ENV_VARS:
        allowed = ", ".join(sorted(ALLOWED_ENV_VARS))
        raise ValidationFailure(
            f"environment variable {name!r} is not allowlisted for NeMo RL containers; allowed: {allowed}"
        )
    return name


def validate_sha256(value: str, *, label: str = "sha256") -> str:
    _reject_control_chars(value, label)
    if not _SHA256_RE.fullmatch(value):
        raise ValidationFailure(f"{label} must be a 64-character hexadecimal digest")
    return value.lower()


def validate_hydra_override(
    override: str,
    *,
    workflow: str,
    backend: str,
) -> str:
    """Validate one caller-supplied Hydra override against strict allowlist and injection checks."""

    _reject_control_chars(override, "hydra override")
    if override.startswith(("-", "+", "~")):
        raise ValidationFailure(
            f"hydra override must not start with '-', '+', or '~': {override!r}"
        )
    if "=" not in override:
        raise ValidationFailure(f"hydra override must use key=value form: {override!r}")
    if any(ch.isspace() for ch in override):
        raise ValidationFailure(f"hydra override must not contain whitespace: {override!r}")
    if "${" in override or "$(" in override or "`" in override:
        raise ValidationFailure(
            f"hydra override must not contain interpolation or command substitution: {override!r}"
        )
    if _SHELL_META_RE.search(override):
        raise ValidationFailure(
            f"hydra override contains forbidden shell metacharacters: {override!r}"
        )

    key, value = override.split("=", 1)
    if not _HYDRA_KEY_RE.fullmatch(key):
        raise ValidationFailure(f"hydra override key is invalid: {key!r}")
    if not value:
        raise ValidationFailure(f"hydra override value must not be empty for key {key!r}")
    reject_qlora_request(f"{key}={value}", context=f"override '{key}'")

    # Managed keys must be set through typed request fields, never smuggled via raw overrides.
    if key == "policy.model_name" or key.startswith("policy.tokenizer"):
        raise ValidationFailure(f"use the typed model_id field instead of overriding {key!r}")
    if key in {"policy.automodel_cfg.enabled", "policy.megatron_cfg.enabled"}:
        raise ValidationFailure(f"use the typed backend field instead of overriding {key!r}")
    if key.startswith(("policy.automodel_cfg.lora_cfg", "policy.megatron_cfg.peft")):
        raise ValidationFailure(f"use the typed lora field instead of overriding {key!r}")
    if key == "policy.generation.lora_refit_mode":
        raise ValidationFailure(
            "policy.generation.lora_refit_mode is managed by the planner "
            "(Megatron rollout workflows require 'merged')"
        )

    allowed_keys = (
        ALLOWED_CLUSTER_KEYS
        | ALLOWED_POLICY_OVERRIDE_KEYS
        | ALLOWED_LOGGER_KEYS
        | ALLOWED_DATA_KEYS
        | ALLOWED_WORKFLOW_OVERRIDE_KEYS.get(workflow, frozenset())
        | ALLOWED_BACKEND_OVERRIDE_KEYS.get(backend, frozenset())
    )
    if key not in allowed_keys:
        raise ValidationFailure(
            f"hydra override key {key!r} is not allowlisted for workflow={workflow!r}, backend={backend!r}"
        )

    if key == "policy.precision":
        if value not in ALLOWED_PRECISION_VALUES:
            raise ValidationFailure(
                f"policy.precision must be one of {sorted(ALLOWED_PRECISION_VALUES)}"
            )
        return f"{key}={value}"

    if key in {
        "logger.wandb_enabled",
        "logger.tensorboard_enabled",
        "policy.megatron_cfg.activation_checkpointing",
        "policy.megatron_cfg.use_fused_linear_logprobs",
    }:
        if value.casefold() not in {"true", "false"}:
            raise ValidationFailure(f"{key} must be 'true' or 'false'")
        return f"{key}={value.casefold()}"

    if key in {
        "cluster.gpus_per_node",
        "cluster.num_nodes",
        "policy.train_global_batch_size",
        "policy.train_micro_batch_size",
        "policy.max_total_sequence_length",
        "policy.automodel_cfg.tensor_parallel_size",
        "policy.megatron_cfg.tensor_model_parallel_size",
        "policy.megatron_cfg.pipeline_model_parallel_size",
        "policy.megatron_cfg.fused_linear_logprobs_chunk_size",
        "sft.max_num_epochs",
        "sft.max_num_steps",
        "dpo.max_num_steps",
        "grpo.num_prompts_per_step",
        "grpo.num_generations_per_prompt",
        "grpo.max_num_steps",
        "data.max_input_seq_length",
    }:
        if not _SAFE_INT_RE.fullmatch(value) or int(value) <= 0:
            raise ValidationFailure(f"{key} must be a positive integer")
        return f"{key}={int(value)}"

    if key in {"sft.lr", "dpo.beta", "dpo.sft_loss_weight", "grpo.temperature"}:
        if not _SAFE_FLOAT_RE.fullmatch(value):
            raise ValidationFailure(f"{key} must be a non-negative finite number")
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValidationFailure(f"{key} must be finite")
        if key == "sft.lr" and parsed <= 0.0:
            raise ValidationFailure("sft.lr must be positive")
        return f"{key}={value}"

    if key in {"data.train_data_path", "data.val_data_path", "logger.log_dir"}:
        validated = validate_container_path(value, label=key)
        return f"{key}={validated}"

    if key == "data.dataset_name":
        if value.startswith("/"):
            return f"{key}={validate_container_path(value, label=key)}"
        if not _HF_REPO_ID_RE.fullmatch(value) and not _SAFE_SCALAR_STR_RE.fullmatch(value):
            raise ValidationFailure(f"invalid dataset identifier for {key}: {value!r}")
        if ".." in value or _URL_SCHEME_RE.match(value):
            raise ValidationFailure(f"invalid dataset identifier for {key}: {value!r}")
        return f"{key}={value}"

    # logger.wandb.name / logger.wandb.project
    if not _SAFE_SCALAR_STR_RE.fullmatch(value) or ".." in value or "/" in value:
        raise ValidationFailure(f"invalid value for {key}: {value!r}")
    return f"{key}={value}"


def assert_safe_argv(argv: Sequence[str]) -> tuple[str, ...]:
    """Final defense-in-depth check that an argv vector invokes no shell and has no control bytes."""

    if not argv:
        raise ValidationFailure("command argv must not be empty")
    normalized: list[str] = []
    for index, token in enumerate(argv):
        if not isinstance(token, str) or not token:
            raise ValidationFailure(f"command argv[{index}] must be a non-empty string")
        if _CONTROL_CHARS_RE.search(token):
            raise ValidationFailure(f"command argv[{index}] contains control characters or newlines")
        normalized.append(token)
    exe_name = posixpath.basename(normalized[0].replace("\\", "/")).casefold()
    if exe_name in SHELL_EXECUTABLES:
        raise ValidationFailure(f"command argv must not invoke a shell executable ({exe_name!r})")
    return tuple(normalized)
