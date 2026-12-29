"""Documented NVIDIA NeMo RL constants and separation metadata.

These values mirror NVIDIA's public NeMo RL documentation (see
``docs/nemo_lora.md`` for the verification boundary). No NeMo RL package or
container is installed in this repository's environment, so entrypoints, config
paths, and Hydra keys are NOT verified against an installed package. Only the
``nvidia-smi`` and ``uv run`` invocations are checked against installed ``--help``.

Documentation sources (mirroring ``docs/lora_optional_modules.md``):
- LoRA guide: https://docs.nvidia.com/nemo/rl/guides/lora
- Model support: https://docs.nvidia.com/nemo/rl/about/model-support
- Installation prerequisites: https://docs.nvidia.com/nemo/rl/about/installation
- Separate NeMo Framework QLoRA guide (unavailable in this module):
  https://docs.nvidia.com/nemo-framework/user-guide/24.12/sft_peft/qlora.html
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType


NEMO_RL_LORA_GUIDE_URL = "https://docs.nvidia.com/nemo/rl/guides/lora"
NEMO_RL_MODEL_SUPPORT_URL = "https://docs.nvidia.com/nemo/rl/about/model-support"
NEMO_RL_INSTALLATION_URL = "https://docs.nvidia.com/nemo/rl/about/installation"
NEMO_FRAMEWORK_QLORA_GUIDE_URL = (
    "https://docs.nvidia.com/nemo-framework/user-guide/24.12/sft_peft/qlora.html"
)

# Explicit separation tag: NeMo RL adapters must never be mixed with Nirmal's
# video-restoration LTX/VSR adapters or passed through ``JobSettings.lora_paths``.
NEMO_ADAPTER_FAMILY = "nemo_rl_llm_vlm_lora"
DEFAULT_CONTAINER_IMAGE = "nvcr.io/nvidia/nemo-rl:latest"
DEFAULT_CONTAINER_WORKDIR = "/opt/nemo-rl"
DEFAULT_SHM_SIZE = "64g"

# Exact documented LoRA configuration prefixes per NeMo RL backend.
LORA_CONFIG_PREFIX_BY_BACKEND: MappingProxyType[str, str] = MappingProxyType(
    {
        "automodel": "policy.automodel_cfg.lora_cfg",
        "megatron": "policy.megatron_cfg.peft",
    }
)


@dataclass(frozen=True, slots=True)
class WorkflowSpec:
    """Documented NeMo RL entrypoint and default YAML recipe paths."""

    workflow: str
    entrypoint: str
    default_configs: MappingProxyType[str, str]
    requires_rollout_refit: bool = False


WORKFLOW_SPECS: MappingProxyType[str, WorkflowSpec] = MappingProxyType(
    {
        "sft": WorkflowSpec(
            workflow="sft",
            entrypoint="examples/run_sft.py",
            default_configs=MappingProxyType(
                {
                    "automodel": "examples/configs/sft.yaml",
                    "megatron": "examples/configs/sft.yaml",
                }
            ),
            requires_rollout_refit=False,
        ),
        "dpo": WorkflowSpec(
            workflow="dpo",
            entrypoint="examples/run_dpo.py",
            default_configs=MappingProxyType(
                {
                    "automodel": "examples/configs/dpo.yaml",
                    "megatron": "examples/configs/dpo.yaml",
                }
            ),
            requires_rollout_refit=False,
        ),
        "grpo": WorkflowSpec(
            workflow="grpo",
            entrypoint="examples/run_grpo.py",
            default_configs=MappingProxyType(
                {
                    "automodel": "examples/configs/grpo_math_1B.yaml",
                    "megatron": "examples/configs/grpo_math_1B_megatron.yaml",
                }
            ),
            requires_rollout_refit=True,
        ),
    }
)

# Documented AutoModel broad Hugging Face model classes (<70B, up to 32k seq len).
AUTOMODEL_SUPPORTED_CLASSES: tuple[str, ...] = (
    "AutoModelForCausalLM",
    "AutoModelForImageTextToText",
)

# Documented Megatron-Bridge accelerated families from NeMo RL model support docs.
MEGATRON_LLM_FAMILY_PREFIXES: tuple[str, ...] = (
    "qwen",
    "glm",
    "llama",
    "deepseek",
    "mistral",
    "moonlight",
    "gemma",
    "gpt-oss",
    "nemotron",
)
MEGATRON_VLM_FAMILY_PREFIXES: tuple[str, ...] = (
    "qwen2.5-vl",
    "qwen2.5vl",
    "qwen3.5",
)

# Nirmal video/diffusion/detection models explicitly NOT supported by NeMo RL.
DISALLOWED_VIDEO_MODEL_IDS: frozenset[str] = frozenset(
    {
        "kiyo-ltx-v1.2",
        "open-jasna-ltx",
        "ltx-2.5-ic-loras",
        "seedvr2-3b",
        "rfdetr-seg-medium",
    }
)
DISALLOWED_VIDEO_MODEL_MARKERS: tuple[str, ...] = (
    "ltx",
    "seedvr",
    "rfdetr",
    "vsr",
    "diffusion",
    "ic-lora",
)

# Environment variables allowed to be forwarded by NAME ONLY into Docker.
# Secrets (HF_TOKEN, WANDB_API_KEY) must never be embedded as literal values.
ALLOWED_ENV_VARS: frozenset[str] = frozenset(
    {
        "HF_HOME",
        "HF_DATASETS_CACHE",
        "HF_TOKEN",
        "WANDB_API_KEY",
    }
)
SECRET_ENV_VARS: frozenset[str] = frozenset({"HF_TOKEN", "WANDB_API_KEY"})

# Allowed POSIX container mount roots inside the isolated Linux container.
ALLOWED_CONTAINER_MOUNT_ROOTS: tuple[str, ...] = (
    "/opt/nemo-rl",
    "/hf_home",
    "/hf_datasets_cache",
    "/data",
    "/checkpoints",
    "/output",
    "/adapters",
)

# Hydra override allowlist (non-managed keys only; LoRA & backend switches are
# controlled through typed model fields rather than raw override strings).
ALLOWED_PRECISION_VALUES: frozenset[str] = frozenset({"bfloat16", "float16", "float32"})
ALLOWED_CLUSTER_KEYS: frozenset[str] = frozenset(
    {
        "cluster.gpus_per_node",
        "cluster.num_nodes",
    }
)
ALLOWED_POLICY_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "policy.train_global_batch_size",
        "policy.train_micro_batch_size",
        "policy.max_total_sequence_length",
        "policy.precision",
    }
)
ALLOWED_LOGGER_KEYS: frozenset[str] = frozenset(
    {
        "logger.wandb_enabled",
        "logger.wandb.name",
        "logger.wandb.project",
        "logger.tensorboard_enabled",
        "logger.log_dir",
    }
)
ALLOWED_WORKFLOW_OVERRIDE_KEYS: MappingProxyType[str, frozenset[str]] = MappingProxyType(
    {
        "sft": frozenset({"sft.max_num_epochs", "sft.max_num_steps", "sft.lr"}),
        "dpo": frozenset({"dpo.beta", "dpo.sft_loss_weight", "dpo.max_num_steps"}),
        "grpo": frozenset(
            {
                "grpo.num_prompts_per_step",
                "grpo.num_generations_per_prompt",
                "grpo.temperature",
                "grpo.max_num_steps",
            }
        ),
    }
)
ALLOWED_BACKEND_OVERRIDE_KEYS: MappingProxyType[str, frozenset[str]] = MappingProxyType(
    {
        "automodel": frozenset({"policy.automodel_cfg.tensor_parallel_size"}),
        "megatron": frozenset(
            {
                "policy.megatron_cfg.tensor_model_parallel_size",
                "policy.megatron_cfg.pipeline_model_parallel_size",
                "policy.megatron_cfg.activation_checkpointing",
                "policy.megatron_cfg.use_fused_linear_logprobs",
                "policy.megatron_cfg.fused_linear_logprobs_chunk_size",
            }
        ),
    }
)
ALLOWED_DATA_KEYS: frozenset[str] = frozenset(
    {
        "data.dataset_name",
        "data.train_data_path",
        "data.val_data_path",
        "data.max_input_seq_length",
    }
)
DISALLOWED_QLORA_MARKERS: tuple[str, ...] = (
    "qlora",
    "quantization",
    "bitsandbytes",
    "bnb_",
    "load_in_4bit",
    "load_in_8bit",
    "nf4",
    "4bit",
)

# Forbidden executable basenames when sanity-checking generated argv vectors.
SHELL_EXECUTABLES: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
    }
)
