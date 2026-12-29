"""Optional external Linux-container orchestration for NVIDIA NeMo RL LoRA.

Importing this package has no side effects and adds no NeMo/CUDA dependencies to
Nirmal's Windows core environment. NeMo RL targets LLM/VLM models and is kept
strictly separate from Nirmal's video-restoration LTX adapters and from the
unavailable NeMo Framework QLoRA workflow.
"""

from .constants import (
    ALLOWED_CONTAINER_MOUNT_ROOTS,
    ALLOWED_ENV_VARS,
    AUTOMODEL_SUPPORTED_CLASSES,
    DEFAULT_CONTAINER_IMAGE,
    LORA_CONFIG_PREFIX_BY_BACKEND,
    MEGATRON_LLM_FAMILY_PREFIXES,
    MEGATRON_VLM_FAMILY_PREFIXES,
    NEMO_ADAPTER_FAMILY,
    NEMO_FRAMEWORK_QLORA_GUIDE_URL,
    NEMO_RL_INSTALLATION_URL,
    NEMO_RL_LORA_GUIDE_URL,
    NEMO_RL_MODEL_SUPPORT_URL,
    WORKFLOW_SPECS,
)
from .models import (
    DropoutPosition,
    LoraAInit,
    NeMoAdapterRecord,
    NeMoBackend,
    NeMoComponentStatus,
    NeMoExecutionResult,
    NeMoExecutionStatus,
    NeMoGpuInfo,
    NeMoLoraConfig,
    NeMoMountRole,
    NeMoMountSpec,
    NeMoPrerequisiteReport,
    NeMoQLoRAStatus,
    NeMoRLRunPlan,
    NeMoRunRequest,
    NeMoWorkflow,
)
from .planner import build_nemo_rl_plan, describe_qlora_status, prepare_nemo_rl_run
from .probe import ProbeCommandResult, probe_nemo_prerequisites
from .runner import run_nemo_rl_plan
from .validation import assert_safe_argv, validate_config_path, validate_hydra_override, validate_model_id

__all__ = [
    "ALLOWED_CONTAINER_MOUNT_ROOTS",
    "ALLOWED_ENV_VARS",
    "AUTOMODEL_SUPPORTED_CLASSES",
    "DEFAULT_CONTAINER_IMAGE",
    "DropoutPosition",
    "LORA_CONFIG_PREFIX_BY_BACKEND",
    "LoraAInit",
    "MEGATRON_LLM_FAMILY_PREFIXES",
    "MEGATRON_VLM_FAMILY_PREFIXES",
    "NEMO_ADAPTER_FAMILY",
    "NEMO_FRAMEWORK_QLORA_GUIDE_URL",
    "NEMO_RL_INSTALLATION_URL",
    "NEMO_RL_LORA_GUIDE_URL",
    "NEMO_RL_MODEL_SUPPORT_URL",
    "NeMoAdapterRecord",
    "NeMoBackend",
    "NeMoComponentStatus",
    "NeMoExecutionResult",
    "NeMoExecutionStatus",
    "NeMoGpuInfo",
    "NeMoLoraConfig",
    "NeMoMountRole",
    "NeMoMountSpec",
    "NeMoPrerequisiteReport",
    "NeMoQLoRAStatus",
    "NeMoRLRunPlan",
    "NeMoRunRequest",
    "NeMoWorkflow",
    "ProbeCommandResult",
    "WORKFLOW_SPECS",
    "assert_safe_argv",
    "build_nemo_rl_plan",
    "describe_qlora_status",
    "prepare_nemo_rl_run",
    "probe_nemo_prerequisites",
    "run_nemo_rl_plan",
    "validate_config_path",
    "validate_hydra_override",
    "validate_model_id",
]
