# Nirmal API v2 Upscaler Contract

**Protocol version:** 2 (additive to, and independently versioned from, locked API v1)
**Status:** Implementation contract for the upscaler feature
**Owner:** Main orchestrator

## 1. Compatibility rules

- API v1 routes, models, SQLite rows, event envelopes, and behavior remain unchanged.
- API v2 uses `/api/v2` HTTP routes and `/api/v2/events`; a v2 client authenticates with `protocol_version: 2`.
- Request models are strict and reject unknown fields. API v2 must not change v1 schema definitions to accept new fields.
- All frame ranges remain zero-based and inclusive. Preserve exact PTS and rational time base.
- Persist job/batch state before emitting WebSocket events.

## 2. Shared upscaler settings

```json
{
  "family": "temporal",
  "model_id": "registered-model-id",
  "quality_preset": "balanced",
  "scale": {"kind":"factor","value":2.0},
  "target_policy": "preserve_aspect",
  "temporal_stability": "native",
  "detail_synthesis": "balanced",
  "device_policy": "auto",
  "device_ids": [],
  "tile_size": null,
  "tile_overlap": null
}
```

Rules:

- `family`: `fast`, `temporal`, or `generative`.
- `quality_preset`: `fast`, `balanced`, or `detail`. The default for full-length video is `balanced`. `auto` selects only among registered, verified, benchmarked models in the requested family/preset and returns its choice and reason; it cannot silently switch families.
- `scale`: exactly one discriminated form: `{"kind":"factor","value":1.5|2.0|4.0}` or `{"kind":"target","width":positive_integer,"height":positive_integer}`.
- `target_policy`: `preserve_aspect`, `crop`, or `pad`; default `preserve_aspect`. Crop and pad are explicit user choices.
- `temporal_stability`: `native`, `off`, or `flow_confidence`. `flow_confidence` is accepted only for engines that have a tested adapter for it.
- `detail_synthesis`: `conservative`, `balanced`, or `high`; engines may reject unsupported values.
- `device_policy`: `auto` or `explicit`. Explicit selection requires non-empty valid capability IDs in `device_ids`.
- `tile_size` and `tile_overlap` are both `null` for engine defaults or both positive integers accepted by the selected model. The server never silently changes unsupported geometry.
- Scale, precision, tiling, and temporal settings are validated against the verified model descriptor before a job is created.

## 3. Batch and job creation

`POST /api/v2/batches` creates durable per-input jobs from a folder selection or explicit file list. Example:

```json
{
  "sources": [
    {"kind":"directory","path":"F:\\media\\to-upscale"},
    {"kind":"file","path":"F:\\media\\extra.mkv"}
  ],
  "recursive": false,
  "on_error": "continue",
  "mode": "upscale_only",
  "profile_id": null,
  "restoration_settings": null,
  "upscale": {
    "family":"temporal",
    "model_id":"registered-model-id",
    "quality_preset":"balanced",
    "scale":{"kind":"factor","value":2.0},
    "target_policy":"preserve_aspect",
    "temporal_stability":"native",
    "detail_synthesis":"balanced",
    "device_policy":"auto",
    "device_ids":[],
    "tile_size":null,
    "tile_overlap":null
  },
  "output": {
    "output_root":"F:\\Restored\\Upscaled",
    "temp_root":null,
    "container":"auto",
    "codec":"h264",
    "quality":"same_as_source",
    "overwrite":"reject",
    "color_policy":"sdr_bt709_only"
  }
}
```

Contract:

- `mode`: `upscale_only` or `restore_then_upscale`.
- `restoration_settings` is `null` for standalone upscale. For combined work, it is the strict restoration-only subset of v1 `JobSettings`, including `detector_id`, `model_id`, detector sensitivities, area/gap/context/cut/face controls, rescue mode, LTX settings, LoRA paths, quantization/TeaCache, verification, device policy/IDs, and hardware caps. V2 `output` is authoritative for final output and temp paths. The complete restoration settings/profile values are snapshotted when the batch is created.
- `sources` contains absolute local file paths and/or directory roots. `recursive` is a boolean. Directory expansion occurs once at batch acceptance and is persisted as the concrete ordered file manifest. Do not follow Windows reparse points/junctions during recursion. Newly added files do not join an existing batch.
- `on_error` is initially `continue`; a bad input creates a per-item error and does not discard valid siblings.
- `output.overwrite`: `reject` or `replace`; initial default is `reject`. Output-name collisions are resolved before any job starts. Use the configured output root by default.
- `output.container`: `auto`, `mp4`, or `mkv`; `auto` selects MKV when needed to preserve supported subtitle/attachment streams.
- `output.codec`: `h264`, `hevc`, or `av1`; quality values follow the existing v1 output contract.
- `output.color_policy`: first supported policy is `sdr_bt709_only`. HDR/wide-gamut inputs fail preflight with a typed reason unless a later registered engine explicitly supports a tested color-managed policy.
- The batch stores one shared settings snapshot, exact expanded inputs, per-item validation errors, and the input revision/identity. Each valid item gets one durable job ID and independent checkpoint/retry/output.
- A folder whose supported-file expansion is empty returns a validation error. Unsupported files and path errors are reported per item.

Response:

```json
{
  "batch_id":"uuid",
  "state":"queued",
  "accepted_count":1,
  "rejected_count":1,
  "items":[
    {"input":"F:\\media\\clip.mkv","job_id":"uuid","state":"queued","error":null},
    {"input":"F:\\media\\bad.mkv","job_id":null,"state":"rejected","error":{"code":"validation_error","message":"Input could not be probed."}}
  ]
}
```

`POST /api/v2/jobs` accepts one explicit file and the same settings, returning a one-item job. It is convenience syntax for a batch of one.

## 4. Batch and job endpoints

- `GET /api/v2/batches/{batch_id}` returns the frozen manifest, item states, counts, and settings revision.
- `POST /api/v2/batches/{batch_id}/pause` stops queued jobs and asks active jobs to pause at an engine-safe checkpoint.
- `POST /api/v2/batches/{batch_id}/resume` resumes paused jobs from their durable checkpoints.
- `POST /api/v2/batches/{batch_id}/cancel` cancels queued jobs immediately and asks active jobs to cancel at a safe checkpoint. Completed items remain completed.
- `GET /api/v2/jobs/{job_id}` returns the full snapshot, stage, progress, effective engine settings, outputs, metrics, and error details.
- `POST /api/v2/jobs/{job_id}/pause|resume|cancel` uses the v1 idempotent job-control semantics.
- `GET /api/v2/models` returns model family, exact code/checkpoint/dependency license evidence, revision and hashes, OS compatibility, scale constraints, temporal/tiling support, required hardware, and verification state. Unknown-license or unverified artifacts cannot be selected for a verified job.

## 5. Persisted stages

API v2 stage order:

```text
scan → restore → verify → upscale → output_verify → assemble
```

- `upscale_only` records `scan`, `restore`, and restoration `verify` as skipped with a reason, then runs `upscale`, `output_verify`, and `assemble`.
- `restore_then_upscale` runs restoration stages first. A failed restored span cannot enter upscale. Clean spans contribute source frames to the combined frame sequence.
- `output_verify` checks output dimensions/frame identity, timestamps/duration, color policy, and temporal stability after upscaling. It cannot prove semantic truth or guarantee no hallucination.
- V2 job states add `upscaling` and `output_verifying`; v1 states remain unchanged.
- Migration adds v2 tables/columns without dropping or rewriting existing v1 records. Existing v1 jobs remain readable and controllable via v1 endpoints.

## 6. Checkpoint identity

Every resumable engine checkpoint binds to:

- input path identity and content hash (or a documented streaming identity strategy for large sources);
- model ID, pinned revision, artifact SHA-256 values, and adapter version;
- output geometry, temporal policy, precision/device, tile/window settings, and relevant source color metadata;
- window/chunk start and end frame plus exact PTS/time base;
- per-window seed/RNG state when the engine supports it.

A mismatch invalidates the checkpoint. The engine must document whether resumed output is bit-deterministic; if not, resume must not combine pre-crash and post-crash chunks in a way that can create visible seams without re-verification.

## 7. WebSocket v2 events

Endpoint: `/api/v2/events`. The first client frame is `{"type":"auth","protocol_version":2,"token":"..."}`. Event envelope fields and cursor semantics match v1 with `protocol_version:2`.

Add event types:

- `batch.snapshot`: frozen manifest, item IDs/states, and counts.
- `batch.item`: per-item acceptance, state, and terminal error/output update.
- `upscale.progress`: job ID, model ID, current frame/window, completed/total windows, effective resolution and device.
- `upscale.profile`: measured VRAM/RAM/time and selected-device rationale; unavailable fields are `null`.
- `output_verification.result`: named checks, measured values, and pass/borderline/fail verdict.

State and verification events are durable and never coalesced. Telemetry may be coalesced.

## 8. Error codes

V2 errors retain the v1 envelope and add stable codes as needed, including `unsupported_color_profile`, `model_unverified`, `model_incompatible`, `output_collision`, `checkpoint_identity_mismatch`, `engine_not_available`, and `batch_item_rejected`. Error details contain field names or item IDs, never credentials or unrestricted environment data.

## 9. Implementation and acceptance gates

- Add v2 tests for strict validation, mixed-validity batch expansion, immutable manifests, no-reparse-point recursion, collision handling, independent job durability, pause/resume/cancel semantics, and v1 compatibility.
- Test all media and engine paths with actual FFmpeg and real installed weights. No mock inference can count as an engine pass.
- Mark a model supported only after Windows execution, real inference, frame/timestamp integrity, temporal inspection, hardware measurement, and license/hash evidence are recorded for that exact artifact revision.
