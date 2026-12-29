# Optional LoRA Modules

This note defines two separate LoRA workflows. The first adapts Nirmal's video
restoration models. The second fine-tunes language or vision-language models with
NVIDIA NeMo. An adapter from one workflow must never be presented as compatible
with the other.

## Video-model adapters

Nirmal's job request already accepts ordered `lora_paths`, but the current Stage 1
scanner does not load those files. The video workflow needs to associate each
adapter with an exact base model and revision, verify its file hash, record the
adapter format and license, and apply the ordered stack only in a compatible LTX
inference pipeline. A matching filename alone is not sufficient evidence of
compatibility.

The official LTX-2 repository provides `ltx-trainer` for LoRA and in-context
video-to-video training. Its documented low-VRAM recipe targets roughly 32 GB of
GPU memory; its standard recipe recommends 80 GB. The trainer requires Linux with
CUDA and Triton. The target RTX 4070 (12 GB) and RTX 3060 (6 GB) do not meet the
documented low-VRAM target, so Nirmal must allow users to import compatible
pretrained adapters while marking local training unavailable on these profiles.
An external, supported Linux training host can be considered later.

Official sources:

- [LTX trainer quick start](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-trainer/docs/quick-start.md)
- [LTX training modes and IC-LoRA](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-trainer/docs/training-modes.md)
- [LTX trainer inference notes](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-trainer/README.md)

## NVIDIA NeMo language adapters

NeMo RL is a separate optional training workspace. Its current LoRA guide covers
SFT, DPO, and GRPO with two configuration schemas:

- AutoModel: `policy.automodel_cfg.lora_cfg`
- Megatron: `policy.megatron_cfg.peft`

NeMo RL's documented model support is for LLM and VLM classes. It is not the
trainer for Nirmal's LTX/VSR video diffusion models. NeMo RL must therefore run as
an isolated external Linux container/runtime and must not enter Nirmal's Windows
core dependency environment. The authenticated API provides status, plan, run,
poll, and cancel routes. Run requests are blocked unless Docker, the NVIDIA
runtime, a GPU, and a local NeMo image are present; active video work also blocks
NeMo training. At the time of this check, Docker and WSL are absent on the
Windows host, so an actual NeMo training run cannot be verified here.

NeMo Framework QLoRA is a distinct workflow from the current NeMo RL LoRA guide.
Nirmal must not show a QLoRA option for NeMo RL until an exact supported runtime,
configuration, and test are established.

Official sources:

- [NeMo RL LoRA guide](https://docs.nvidia.com/nemo/rl/guides/lora)
- [NeMo RL model support](https://docs.nvidia.com/nemo/rl/about/model-support)
- [NeMo RL installation prerequisites](https://docs.nvidia.com/nemo/rl/about/installation)
- [NeMo Framework QLoRA guide](https://docs.nvidia.com/nemo-framework/user-guide/24.12/sft_peft/qlora.html)

## Separation rules

1. Store video adapters and NeMo adapters in separate registries with explicit
   model-family tags and independent license records.
2. Never pass a NeMo adapter path through the video `lora_paths` field.
3. Never claim that a configured adapter is active until the selected real
   inference backend reports that it loaded and matched the base model.
4. Report training-runtime and hardware availability before creating a job.
5. Keep model weights and user datasets outside the repository and verify hashes
   before using or exporting adapters.
