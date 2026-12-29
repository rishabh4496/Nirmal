# NeMo RL LoRA Module (`nirmal.nemo_lora`)

`nirmal.nemo_lora` is an optional, isolated orchestration package for running
[NVIDIA NeMo RL](https://docs.nvidia.com/nemo/rl/guides/lora) LoRA fine-tuning
inside an external Linux GPU container. Importing it has no side effects and
adds no NeMo, CUDA, or Triton dependencies to Nirmal's Windows core environment.

See [`docs/lora_optional_modules.md`](lora_optional_modules.md) for the
repository-wide separation rules between video restoration adapters and language
adapters.

## Separation & Explicit Limitations

- **Not a video-restoration trainer:** NeMo RL targets LLM (`AutoModelForCausalLM`)
  and VLM (`AutoModelForImageTextToText`) classes. Nirmal video/diffusion/detection
  models (`kiyo-ltx-v1.2`, `open-jasna-ltx`, `ltx-2.5-ic-loras`, `seedvr2-3b`,
  `rfdetr-seg-medium`, and identifiers containing `ltx`, `seedvr`, `rfdetr`,
  `vsr`, `diffusion`, or `ic-lora`) are rejected. Never pass NeMo adapters
  through `JobSettings.lora_paths`.
- **Adapter metadata tag:** `NeMoAdapterRecord` sets
  `adapter_family="nemo_rl_llm_vlm_lora"` and `is_video_adapter=False`, requires
  a 64-hex SHA-256 digest and license ID, requires `adapter_path` to be an
  absolute local host path (no UNC, traversal, or shell metacharacters), and
  enforces the backend-matching LoRA config prefix.
- **NeMo Framework QLoRA is distinct and unavailable:**
  `describe_qlora_status()` returns `available=False` and points to the separate
  [NeMo Framework QLoRA guide](https://docs.nvidia.com/nemo-framework/user-guide/24.12/sft_peft/qlora.html).
  Any request or override referencing `qlora`, `quantization`, `bitsandbytes`,
  `bnb_`, `load_in_4bit`, `load_in_8bit`, `nf4`, or `4bit` is rejected.
- **No live run verified on this Windows host:** Observed 2026-12-29 on the
  development host: `docker` is missing from `PATH`, `wsl.exe --status` reports
  that WSL is not installed, and `nvidia-smi` detects one NVIDIA GeForce RTX 4070
  (12 GB). `probe_nemo_prerequisites()` truthfully reports `container_ready=False`
  with actionable blockers, and `run_nemo_rl_plan()` raises
  `PrerequisiteUnavailableError` instead of fabricating a training run.
  `local_training_verified` and `live_execution_verified_in_repo` remain `False`.
- **Execution gate (runtime and image):** `container_ready` reports only the
  Docker/WSL/NVIDIA runtime. A plan's `can_execute_locally` is `True` only when
  that runtime is ready *and* the exact requested image is present locally. When
  the image is absent, the plan lists `execution_blockers` naming it (for example
  "... is not present locally; pull it before running"), and
  `prepare_nemo_rl_run(require_ready=True)` raises.
- **Verification boundary (what is and is not checked):**

  | Item | Status | Evidence |
  | --- | --- | --- |
  | `nvidia-smi --query-gpu=uuid,name,memory.total,memory.free` and `--format=csv,noheader,nounits` | Verified against installed `nvidia-smi --help` / `--help-query-gpu` output | Host help text lists these fields and format options |
  | `uv run [COMMAND]` (inner argv prefix `uv run python <entrypoint>`) | Verified against installed `uv run --help` | `uv 0.14.0` help shows `run [OPTIONS] [COMMAND]` |
  | `wsl.exe --status` "not installed" detection | Observed | Live probe output on this host |
  | `docker run` flags (`--runtime=nvidia`, `--gpus all`, `--mount`, `--shm-size`, `--ulimit`, `--name`, `-e NAME`), `docker version/info/image inspect` output formats | **Not verified** | Docker is not installed on the host; no `docker --help` available |
  | NeMo RL entrypoints (`examples/run_sft.py`, `run_dpo.py`, `run_grpo.py`), YAML config paths, and `policy.*_cfg` Hydra keys | **Not verified** | No NeMo RL package or container is installed here; values follow NVIDIA's public NeMo RL documentation and are not checked against an installed package |
  | NeMo Framework QLoRA | Out of scope (unavailable) | Separate workflow; rejected by validation |

  Until a Linux GPU host with Docker, the NVIDIA runtime, and a pinned NeMo RL
  image is available and these rows are checked there, the module must be treated
  as a plan/preflight boundary only.
- **API / Studio status and execution routes:** The authenticated core API exposes
  `GET /api/v1/lora/modules`, `POST /api/v1/nemo-lora/plan`,
  `POST /api/v1/nemo-lora/runs`, `GET /api/v1/nemo-lora/runs/{run_id}`, and
  `POST /api/v1/nemo-lora/runs/{run_id}/cancel`. The Studio panel shows observed
  prerequisites and blockers. Run requests are rejected unless Docker, the
  NVIDIA runtime, a GPU, and the requested local NeMo image are present. Video
  work and NeMo runs are prevented from using the GPU concurrently.
- **No live run verified on this host:** Docker and WSL are absent, so the run
  endpoint currently returns a prerequisite error here. Its execution route is
  real and invokes the shell-free container runner only after successful probes;
  no training result is fabricated.

## Documented NeMo RL Config Paths

| Workflow | Entrypoint | AutoModel Default Config | Megatron Default Config |
| --- | --- | --- | --- |
| `sft` | `examples/run_sft.py` | `examples/configs/sft.yaml` | `examples/configs/sft.yaml` |
| `dpo` | `examples/run_dpo.py` | `examples/configs/dpo.yaml` | `examples/configs/dpo.yaml` |
| `grpo` | `examples/run_grpo.py` | `examples/configs/grpo_math_1B.yaml` | `examples/configs/grpo_math_1B_megatron.yaml` |

LoRA schema prefixes:

- **AutoModel:** `policy.automodel_cfg.lora_cfg` (enforces `use_triton=false`
  when `tensor_parallel_size > 1`; rejects `use_triton=True` with TP > 1).
- **Megatron:** `policy.megatron_cfg.peft` (automatically sets
  `policy.generation.lora_refit_mode=merged` for rollout workflow `grpo`, and
  warns when a model ID is outside the curated Megatron-Bridge family list).

## Safety Invariants

- **Shell-free argv only:** Both `inner_argv` and `docker_argv` are constructed
  as argument lists and checked with `assert_safe_argv()` (no control bytes, no
  newlines, no shell executable).
- **Strict Hydra override validation:** Only allowlisted keys matching the
  selected workflow/backend are accepted. Option prefixes (`-`, `+`, `~`),
  interpolation (`${...}`), command substitution, shell metacharacters, traversal
  segments, and overrides for managed keys (`policy.model_name`, backend toggles,
  LoRA blocks, `policy.generation.lora_refit_mode`) are rejected.
- **Mount role policy:** Bind mounts use `--mount type=bind,...` with validated
  host paths (no UNC shares, system roots, drive roots, `..`, commas, or shell
  metacharacters) and allowed container roots:
  - `dataset`, `model`, `config`, `adapter_in`: enforced `readonly=True`.
  - `output`, `checkpoints`: dedicated writable directories (`readonly=False`).
  - `cache`: `/hf_home` or `/hf_datasets_cache`.
  - A host path cannot be mounted both read-only and writable in the same plan.
- **Secrets by name only:** Only `HF_HOME`, `HF_DATASETS_CACHE`, `HF_TOKEN`, and
  `WANDB_API_KEY` are allowlisted for `-e NAME` forwarding (never `KEY=VALUE`).
- **Plan integrity + timeout/cancel:** `run_nemo_rl_plan()` verifies
  `plan_sha256` before launch, validates mount existence on the host, injects a
  unique `--name nirmal-nemo-<hex>`, enforces `timeout_seconds` and
  `cancel_event`, and sends a best-effort `docker stop --time 5 <name>` plus
  process termination on timeout or cancellation.

## Usage Sketch

```python
from nirmal.nemo_lora import (
    NeMoBackend,
    NeMoLoraConfig,
    NeMoMountRole,
    NeMoMountSpec,
    NeMoRunRequest,
    NeMoWorkflow,
    prepare_nemo_rl_run,
    run_nemo_rl_plan,
)

request = NeMoRunRequest(
    workflow=NeMoWorkflow.GRPO,
    backend=NeMoBackend.MEGATRON,
    model_id="Qwen/Qwen2.5-1.5B",
    lora=NeMoLoraConfig(dim=16, alpha=32, exclude_modules=("*out_proj*",)),
    mounts=(
        NeMoMountSpec(source="/srv/data", target="/data/train", role=NeMoMountRole.DATASET),
        NeMoMountSpec(source="/srv/out", target="/output/grpo", role=NeMoMountRole.OUTPUT, readonly=False),
    ),
)

# Returns a plan with execution_blockers when the Docker/WSL/NVIDIA runtime or the
# requested image is absent (can_execute_locally is True only when both are present).
plan = prepare_nemo_rl_run(request, require_ready=False)

# On a configured Linux GPU Docker host with the image pulled locally:
# result = run_nemo_rl_plan(plan, timeout_seconds=3600.0)
```

## Official Sources

- [NeMo RL LoRA guide](https://docs.nvidia.com/nemo/rl/guides/lora)
- [NeMo RL model support](https://docs.nvidia.com/nemo/rl/about/model-support)
- [NeMo RL installation prerequisites](https://docs.nvidia.com/nemo/rl/about/installation)
- [NeMo Framework QLoRA guide](https://docs.nvidia.com/nemo-framework/user-guide/24.12/sft_peft/qlora.html)
