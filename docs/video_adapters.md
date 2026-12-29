# Video Adapter Manifest and Stack Module

`nirmal.adapters.video` implements safe, read-only manifest validation,
`.safetensors` header inspection, SHA-256 verification, and ordered stack
descriptors for Nirmal's LTX video restoration adapters.

It is strictly separate from NVIDIA NeMo LLM/VLM LoRA workflows (see
[`lora_optional_modules.md`](lora_optional_modules.md)).

## Scope and Current Stage Limits

- **No weight loading or application:** Stage 2 LTX inference is not implemented.
  Verified stack descriptors always report `weights_loaded=False`,
  `active=False`, `inference_backend_available=False`, and
  `runtime_state="validated_not_loaded"`.
- **No local training claim:** Verified stack descriptors always report
  `local_training_available=False` because `ltx-trainer` requires Linux with
  CUDA/Triton and ~32 GB+ VRAM.
- **No pickle or PyTorch deserialization:** The module uses only Python's
  standard library. It parses only the bounded JSON `.safetensors` header and
  streams the file descriptor once for SHA-256 verification.

## Validation Rules

- **Workflow & family allowlist:** `workflow` must be `"video_restoration"`.
  `model_family` must be one of `ltx-2`, `ltx-2.5`, or `ltx-video`. Any NeMo,
  LLM/VLM, Megatron, AutoModel, or unknown family is rejected.
- **Explicit base model and pinned revision:** Both the stack manifest and each
  adapter entry must specify a supported LTX `base_model.model_id`
  (`kiyo-ltx-v1.2`, `open-jasna-ltx`, or `ltx-2.5-ic-loras`), a matching
  `model_family`, and an explicit pinned `revision` (mutable placeholders such
  as `latest`, `main`, `master`, `auto`, `head`, or `unknown` are rejected).
- **Independent per-adapter license metadata:** Each adapter carries its own
  `license` object (`license_id`, `status`, optional `evidence`, optional
  `source_url`). A `verified` status requires a concrete `license_id` and
  non-empty `evidence`.
- **Safe read-only local paths:** Paths must be absolute local `.safetensors`
  paths (no UNC, URI schemes, relative paths, `.pt`/`.pth`/`.bin`/`.ckpt`/`.pkl`/`.nemo`,
  or symlinks by default). Optional `allowed_roots` restricts resolved paths to
  approved directories.
- **Header & digest integrity:** Rejects duplicate JSON keys, non-standard JSON
  constants (`NaN`/`Infinity`), oversized headers, malformed/overlapping/trailing
  tensor offsets, NeMo metadata/tensor markers, and byte-size or SHA-256
  mismatches.

## Future LTX Engine Handoff

`VideoAdapterStackDescriptor.lora_bindings()` returns an ordered tuple of
`LtxLoraBinding` records for **enabled** verified adapters (and
`path_strengths()` returns the corresponding `(path, strength)` pairs).

Each `LtxLoraBinding` exposes:

- `adapter_id` and original `order_index`
- verified read-only `path` and exact `strength`
- observed `sha256`
- `adapter_format` (`lora` or `ic_lora`), `model_family`, `base_model_id`, and
  pinned `base_model_revision`
- `license_id` and `license_status`
- `sd_ops_key` (always `None` here; reserved for the future verified LTX
  runtime when constructing entries such as
  `LoraPathStrengthAndSDOps(path=binding.path, strength=binding.strength, sd_ops=...)`)

Returning bindings does not load or apply adapter weights, and `local_training_available`
remains `False` because consumer RTX GPUs (6–12 GB) do not meet the official
`ltx-trainer` VRAM guidance (~32 GB+ low-VRAM, 80 GB recommended).

## Public API

- `parse_adapter_manifest(data)` / `load_adapter_manifest(path, ...)`
- `inspect_safetensors_header(stream, file_bytes=..., expected_model_family=...)`
- `verify_adapter_file(spec, ...)`
- `verify_adapter_stack(manifest, ...)`
- `load_and_verify_adapter_stack(manifest_path, ...)`
- `reject_nemo_or_unknown_family(value, field=...)`
- `LtxLoraBinding`, `VideoAdapterStackDescriptor.lora_bindings()`, `VideoAdapterStackDescriptor.path_strengths()`

The authenticated core endpoint `POST /api/v1/video-adapters/verify` accepts a
manifest path and an explicitly selected local allowed root. It verifies the
manifest and each adapter hash inside that root and returns the same
`validated_not_loaded` descriptor used by the Python module. Studio displays
the ordered stack, license metadata, and the unavailable Stage 2 inference
status. The verified stack is not yet consumed by a video inference engine.
