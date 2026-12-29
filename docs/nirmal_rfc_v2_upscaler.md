# Nirmal API v2 Upscaler Contract

**Protocol version:** 2 (additive to, and independently versioned from, locked API v1)
**Status:** Implementation contract for the upscaler feature
**Owner:** Main orchestrator

## 1. Compatibility rules

- API v1 routes, models, SQLite rows, event envelopes, and behavior remain unchanged.
- API v2 uses `/api/v2` HTTP routes and `/api/v2/events`; a v2 client authenticates with `protocol_version: 2`.
- Request models are strict and reject unknown fields. API v2 must not change v1 schema definitions to accept new fields.
- One local server process may expose both `/api/v1/*` and `/api/v2/*`. Its startup-ready handshake identifies the negotiated v2 session and ephemeral loopback port; it does not disable v1 routes. The Tauri shell supplies a fresh bearer token through `NIRMAL_SESSION_TOKEN`, keeps it in memory, and binds the core process to a Windows Job Object configured to terminate child processes when the shell closes. Every `/api/v2/*` HTTP request requires `Authorization: Bearer <session-token>`; `/api/v2/events` requires that token in its first auth frame and never in the URL. The unauthenticated process-ready line is private child stdout and is not an HTTP endpoint.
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
  "tile_overlap": null,
  "segmentation": {
    "enabled": "auto",
    "target_part_duration_seconds": 300,
    "hard_cut_snap_tolerance_seconds": 30,
    "keep_parts": true
  }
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
- `segmentation.enabled` is `auto`, `true`, or `false`. `auto` segments inputs longer than 300 seconds and keeps inputs of exactly 300 seconds or less as one part. `target_part_duration_seconds` is an integer from 60 through 1800; the default is 300. `hard_cut_snap_tolerance_seconds` is an integer from 0 through 60; the default is 30. A split may snap to the nearest detected hard cut only within that tolerance. Parts cover the source timeline without gaps or duplicate output frames. `keep_parts` defaults to `true`; Stop always retains committed parts regardless of this value.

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
    "tile_overlap":null,
    "segmentation": {
      "enabled":"auto",
      "target_part_duration_seconds":300,
      "hard_cut_snap_tolerance_seconds":30,
      "keep_parts":true
    }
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

- `mode`: `restore_only`, `upscale_only`, `restore_then_upscale`, `subtitle_only`, `restore_only_and_subtitle`, `upscale_only_and_subtitle`, or `restore_then_upscale_and_subtitle`. Combined modes `restore_then_upscale` and `restore_then_upscale_and_subtitle` are currently unavailable in this build: submission returns `422 unsupported_mode` (`field: "mode"`), `V2JobDispatcher.mode_ready_for` refuses them even when video and subtitle readiness callbacks report ready, and Studio must not advertise them as runnable until a v2 executor implements them.
- For `restore_only` and `restore_then_upscale`, exactly one of `profile_id` or `restoration_settings` must be non-null. `profile_id` references a profile accepted by the locked v1 `/profiles` contract; the server resolves it at batch creation, validates the resolved settings, and snapshots the complete effective restoration settings so later profile edits cannot change queued work. Inline `restoration_settings` is the strict restoration-only subset of v1 `JobSettings`, including `detector_id`, `model_id`, detector sensitivities, area/gap/context/cut/face controls, rescue mode, LTX settings, LoRA paths, quantization/TeaCache, verification, device policy/IDs, and hardware caps. For `upscale_only`, both fields must be `null`. V2 `output` is authoritative for final output and temp paths.
- `upscale` is `null` for `restore_only` and required for the other two modes. Restore-only keeps source spatial dimensions and uses the restoration output codec/container settings in `output`.
- One batch has one immutable mode/settings snapshot shared by its inputs. The Studio queue can contain multiple independent batches, so users can run one demosaic-only batch, one upscale-only batch, and one combined batch concurrently or sequentially without rebuilding the queue. A file/folder selection added to a batch inherits that batch's mode; per-file modes are not mixed inside one batch.
- `sources` contains absolute local file paths and/or directory roots. `recursive` is a boolean. Directory expansion occurs once at batch acceptance and is persisted as the concrete ordered file manifest. Do not follow Windows reparse points/junctions during recursion. Newly added files do not join an existing batch.
- `on_error` is initially `continue`; a bad input creates a per-item error and does not discard valid siblings.
- `output.overwrite`: `reject` or `replace`; initial default is `reject`. Output-name collisions are resolved before any job starts. Use the configured output root by default.
- `output.container`: `auto`, `mp4`, or `mkv`; `auto` selects MKV when needed to preserve supported subtitle/attachment streams.
- `output.codec`: `h264`, `hevc`, or `av1`; quality values follow the existing v1 output contract.
- `output.color_policy`: first supported policy is `sdr_bt709_only`. HDR/wide-gamut inputs fail preflight with a typed reason unless a later registered engine explicitly supports a tested color-managed policy.
- Segmentation options are stored in the immutable batch/job settings snapshot. Part boundaries use exact source frame identities and PTS/time base. Engine context may overlap across boundaries, but only globally assigned frames are written to each part.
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
- `POST /api/v2/batches/{batch_id}/stop` stops queued jobs without starting them and requests graceful Stop for active jobs. Active jobs drain to a safe frame/window boundary, finalize usable work, retain ready parts, and attempt a playable partial assembly. Completed items remain completed.
- `POST /api/v2/batches/{batch_id}/cancel` is a compatibility alias for the same non-destructive graceful Stop semantics. It must not delete completed parts or checkpoints.
- `GET /api/v2/jobs/{job_id}` returns the full snapshot, stage, progress, effective engine settings, outputs, metrics, and error details.
- `POST /api/v2/jobs/{job_id}/pause|resume` uses the idempotent checkpoint semantics. `POST /api/v2/jobs/{job_id}/stop` is an idempotent graceful terminal request. `POST /api/v2/jobs/{job_id}/cancel` is a compatibility alias for Stop and never means delete/discard.
- `POST /api/v2/jobs/{job_id}/discard` is a separate explicit destructive operation. It accepts only enumerated artifact IDs returned by the job snapshot; it cannot remove the source or final successful output. Stop never calls it.
- Job and batch snapshots include segment plan, per-part state and progress, ready part paths, partial output path, and resume eligibility. An active part becomes visible/openable only after atomic finalization and media verification.
- `GET /api/v2/models` returns model family, exact code/checkpoint/dependency license evidence, revision and hashes, OS compatibility, scale constraints, temporal/tiling support, required hardware, and verification state. Unknown-license or unverified artifacts cannot be selected for a verified job.
- `GET /api/v2/capabilities` returns an observed host/media-tool snapshot, including FFmpeg and FFprobe presence/version, FFmpeg-advertised video encoders, NVENC encoder names, GPU probe results, and the pipeline availability reason (which explicitly notes that `restore_then_upscale` and `restore_then_upscale_and_subtitle` are unavailable until a v2 executor implements them). An encoder listed by FFmpeg is a capability observation only; it does not establish that a registered Nirmal worker can use it for the requested job.

Studio workflow templates are device-local configuration conveniences. They save processing mode, upscaler settings, segmentation settings, and output/mux settings; source paths are excluded. Loading a template only updates the editable draft. Normal client and server validation still apply, and the accepted batch snapshot remains authoritative and immutable.

Studio's proposed execution plan shows stage inclusion/skips, selected draft settings, segmentation policy, and observed media-tool capabilities. Part counts and scene-cut positions remain unknown until source probing. The current stage history display uses persisted stage state, attempts, timestamps, reasons, and errors from job snapshots; it is not a raw process log. A future durable command-log contract must redact secrets and identify the executable and argument vector separately before command output is exposed.

## 5. Persisted stages

API v2 stage order:

```text
scan → restore → verify → upscale → assemble → output_verify
```

- `restore_only` runs `scan`, `restore`, and restoration `verify`; it records `upscale` as skipped with a reason, then runs `assemble` and `output_verify`.
- `upscale_only` records `scan`, `restore`, and restoration `verify` as skipped with a reason, then runs `upscale`, `assemble`, and `output_verify`.
- `restore_then_upscale` (and `restore_then_upscale_and_subtitle`) remain explicitly unavailable until the v2 executor implements combined restoration and upscaling (with optional subtitle generation/preservation). When implemented, `restore_then_upscale` runs restoration stages first; a failed restored span cannot enter upscale, and clean spans contribute source frames to the combined frame sequence.
- `output_verify` runs after `assemble` and checks the final merged output's dimensions/frame identity, timestamps/duration, color policy, and temporal stability where applicable. It cannot prove semantic truth or guarantee no hallucination. Each part must separately pass media integrity checks before the part is published as openable; this is not a substitute for verifying the assembled final or partial output.
- V2 job states include `stopping` and `stopped`, plus `upscaling` and `output_verifying`; v1 states remain unchanged. A stopped job is terminal for that run but may be resumed as a new run from its durable checkpoint.
- Segmentation is a persisted job execution plan applied across all active stages in all three modes; `restore_only` therefore receives the same visible parts and Stop behavior as upscale jobs. It does not add or reorder the v2 stage names. Per-part state values are `queued`, `processing`, `finalizing`, `ready`, `partial_ready`, or `failed`.
- A successful run verifies every part, assembles one final output, and runs `output_verify` over that assembled file. It retains part files according to `keep_parts`. If retention is disabled, ready parts may be removed only after the final output passes verification. A Stop request always retains all ready/partial-ready parts.
- Stop first prevents new parts from starting. The active adapter drains to its next safe boundary and reports the last complete global frame/PTS. The coordinator finalizes that usable range as a `partial_ready` part if it contains output. It then attempts a partial assembly from the longest contiguous source prefix starting at global frame 0, including every `ready` part and the active `partial_ready` part through the last safe frame. It never fills missing frames with fabricated content. A partial output uses the deterministic `<stem>.partial.<container>` name and is published only after `output_verify` confirms its frame count, timestamps, and A/V bounds. If there is no contiguous prefix or final verification fails, the partial output path is null; all committed parts remain available and the job reports the assembly/verification error rather than claiming a playable partial.
- Pause followed by Stop follows the same procedure. A Stop sent during a pause does not wait for a resume action.
- Part manifests persist part ID/index, inclusive global frame bounds, exact first/last PTS and time base, engine context bounds, state, output path, content hash, frame count, verification result, and failure details. Part writes use a temporary name and atomic rename before `ready`/`partial_ready` publication. Disk estimates account for retained parts plus a final/partial assembly.
- Migration adds v2 tables/columns without dropping or rewriting existing v1 records. Existing v1 jobs remain readable and controllable via v1 endpoints.

### 5.1 Durable executor and engine adapter contract

This section distinguishes current store/dispatcher behavior from requirements for a future production executor. It adds no HTTP request fields or response fields. The current build has no production v2 video executor and does not claim inference readiness.

Implemented behavior: SQLite persists v2 job/batch state, stage runs, part manifests, checkpoints, and the event log. The dispatcher fences submission against concurrent controls, resumes paused or checkpoint-resumable stopped jobs by queueing them, and forwards Stop to an executor that owns a job. A Stop for an unclaimed queued job ends immediately. A paused job enters `stopping`; without an owning executor, Stop completion runs immediately and preserves any durable checkpoint. Repeated Resume does not rewrite a job that is already queued; the dispatcher may retry handing off work that remains queued. Startup recovery pauses interrupted active jobs, marks their uncommitted parts interrupted, and completes persisted Stop requests. Stop retains committed parts; it does not create a partial assembly.

The `V2Executor` hook currently exposes only `submit` and idempotent `request_stop`. Pause delivery to an executor, safe-boundary draining, partial A/V assembly, and device reservation/release are not wired. The store verifies a part before publishing it as `ready` or `partial_ready`; its optional Stop-completion argument can validate a supplied partial output path but does not assemble that output.

Events currently written by the store are `batch.snapshot`, `batch.item`, `job.state`, `job.stopping`, `job.stopped`, and `part.ready`. `output.partial_ready` is written only when a verified partial path is supplied to Stop completion. The schema admits `upscale.progress`, `upscale.profile`, `part.progress`, `output_verification.result`, and `job.snapshot`, but the current v2 code has no writers for them. Event payloads listed below for these types are future contract requirements.

**Future production-executor contract (not implemented or guaranteed by the current build):** A synchronous frame-processing engine may be used behind an adapter, but its frame API alone is not a durable job executor.

- The durable coordinator owns job and stage state, immutable settings, checkpoint commits, part publication, output assembly, and device reservations. The engine adapter owns model loading and frame/window inference. The adapter returns outputs with their assigned global frame identities and exact source PTS/time base; it cannot publish a final or partial output itself.
- The coordinator provides idempotent `start(job_id)`, `pause(job_id)`, `resume(job_id)`, and `stop(job_id)` operations, plus startup `recover()` and orderly `shutdown(deadline)` operations. A control request is committed before its acknowledgement/event. The adapter boundary provides capability description, open/close, synchronous window processing, checkpoint-at-safe-boundary, and drain-to-safe-boundary behavior. An adapter can implement these around a synchronous engine call; it must not claim native engine pause or cancellation when only the wrapper can stop between calls.
- `start` claims a queued job durably and runs preflight before reserving a device or writing output. Normal execution follows the persisted stage order. Pause reaches the next complete engine window/frame boundary, commits its checkpoint, and enters `paused`; resume revalidates checkpoint identity and continues that stage. A queued Stop enters `stopped` without starting work. Stop on an active or paused job enters `stopping`, cancels any pending pause, and prevents later parts from starting. An active engine call, if one is still running, may finish to its next safe boundary; a paused job continues the coordinator's stop/drain cleanup from its committed checkpoint and never waits for a user resume. then the coordinator commits usable output, attempts the required partial assembly and verification, and enters `stopped`. A failed assembly does not create a claimed partial output. A stopped run can resume only as a new run after identity validation.
- Internal checkpoint identity includes the existing §6 bindings plus `job_id`, a digest of the immutable batch/job settings, stage and attempt, part ID/index, assigned inclusive global frame range, and the adapter/worker contract version. Include runtime, precision, and device/backend identity when engine state depends on them. Persist the checkpoint and output progress atomically enough that recovery never advances past output that was not committed and verified. A synchronous stateless frame engine may checkpoint between frames only when that boundary and the resulting resume behavior have been tested; otherwise pause/resume is unavailable for that engine configuration.
- Persist progress and evidence before publication. Use the existing `upscale.progress`, `upscale.profile`, `part.progress`, `part.ready`, `output_verification.result`, and job state/terminal event types. Telemetry progress may be coalesced as already specified; state, part-ready, verification, and terminal evidence may not be dropped or coalesced. Report measured values and explicit unknowns as `null`; do not infer readiness or success from advertised hardware, a process exit code, or an unverified output file.
- The coordinator, not the frame engine, performs final and partial A/V assembly. It combines verified video parts with source audio and supported subtitle/attachment streams under the accepted container policy, preserving source frame identities and timestamp relationships. If a required stream cannot be preserved, fail rather than silently omit it. Publish only after atomic finalization and `output_verify` checks the decoded video frame count/identity and timestamps, stream inventory, duration, and audio/video bounds against the source and registered policy. A format with no defined and tested timing tolerance or stream policy fails verification; it must not silently drop or fabricate media to pass.
- Capability reporting distinguishes observed host facts from a usable pipeline. A pipeline/model combination is ready only when the exact registered model revision and adapter, runtime/dependencies, device path, required codec/container path, checkpoint and stop-drain behavior, and final assembly/verification path are all available and verified. If an adapter cannot reach a safe drain boundary or cannot satisfy a required lifecycle operation, the combination is unavailable and job preflight fails closed with a typed reason. Advertising an FFmpeg encoder or exposing synchronous Spandrel inference does not make a job ready.
- Startup recovery treats durable storage as authoritative. Reconcile unfinished jobs, stage attempts, checkpoints, parts, output-verification records, and device reservations before dispatching new work. Resume only from the last committed checkpoint whose full identity matches; validate any finalized-but-not-yet-recorded artifact before adopting it. Incomplete temporary output is never promoted. A persisted `stopping` request resumes cleanup/partial assembly from the last safe committed boundary. Invalid identity or unverifiable artifacts fail with the applicable typed error and remain unopenable. Reclaim a device reservation only after confirming its worker is no longer active. Do not emit a v2 terminal event until the worker is joined, output/cleanup decisions are durable, and the reservation is released; if release cannot be confirmed, retain a recoverable nonterminal state and report the cleanup failure through durable job state.

## 6. Checkpoint identity

Every resumable engine checkpoint binds to:

- input path identity and content hash (or a documented streaming identity strategy for large sources);
- model ID, pinned revision, artifact SHA-256 values, and adapter version;
- output geometry, temporal policy, precision/device, tile/window settings, and relevant source color metadata;
- window/chunk start and end frame plus exact PTS/time base;
- per-window seed/RNG state when the engine supports it.

A mismatch invalidates the checkpoint. The engine must document whether resumed output is bit-deterministic; if not, resume must not combine pre-crash and post-crash chunks in a way that can create visible seams without re-verification.

## 7. WebSocket v2 events

Endpoint: `/api/v2/events`. The first client frame is `{"type":"auth","protocol_version":2,"token":"..."}`. `auth.ok` is `{ "type":"auth.ok", "session_id":"..." }`. The first subscribe frame selects exactly one of `batch_ids` or `job_ids` (1–128 canonical UUIDv4 values) and includes a non-negative `after_seq` cursor.

Each persisted event has `protocol_version:2`, required `batch_id`, nullable `job_id`, `seq`, `batch_seq`, nullable `job_seq`, `at`, `type`, and `data`. `seq` is a compatibility alias of `batch_seq` and must equal it. `batch_seq` is positive and batch-scoped; `job_seq` is positive when present and job-scoped. Batch-level events use `job_id:null` and `job_seq:null`. This envelope and its cursors differ from API v1. The exact event envelope is frozen in `contracts/ipc_schema.json` and `contracts/pipeline_types.py`.

Add event types:

- `batch.snapshot`: frozen manifest, item IDs/states, and counts.
- `batch.item`: per-item acceptance, state, and terminal error/output update.
- `upscale.progress`: job ID, model ID, current frame/window, completed/total windows, effective resolution and device.
- `upscale.profile`: measured VRAM/RAM/time and selected-device rationale; unavailable fields are `null`.
- `output_verification.result`: named checks, measured values, and pass/borderline/fail verdict.
- `part.progress`: part ID/index, global frame bounds, current frame, state, and per-part progress.
- `part.ready`: committed part manifest with output path, hash, frame count, PTS/time-base bounds, and verification summary.
- `output.partial_ready`: partial output path, included part IDs, contiguous global frame/PTS range, frame count, and verification summary.
- `job.stopping`: Stop accepted, whether the engine is draining, and the last committed frame/PTS.
- `job.stopped`: terminal state, completed percentage, ready/partial-ready part IDs, partial output path or null, resume eligibility, and any assembly error.

State and verification events are durable and never coalesced. Telemetry may be coalesced.

## 8. Error codes

V2 errors retain the v1 envelope and add stable codes as needed, including `unsupported_color_profile`, `model_unverified`, `model_incompatible`, `output_collision`, `checkpoint_identity_mismatch`, `engine_not_available`, and `batch_item_rejected`. Error details contain field names or item IDs, never credentials or unrestricted environment data.

## 9. Implementation and acceptance gates

- Add v2 tests for strict validation of all three modes, mixed-validity batch expansion, immutable manifests, no-reparse-point recursion, collision handling, independent job durability, pause/resume/stop semantics, and v1 compatibility.
- Add explicit batch-isolation tests proving separate batches can hold different modes/settings, later draft edits cannot change an accepted snapshot, and a failure/Stop/event in one batch does not mutate a sibling batch.
- Add segmentation tests for exactly 300 seconds versus more than 300 seconds, exact timeline coverage/no duplicates, cut snapping within tolerance, temporal context trimming, visible atomic parts, Stop while processing and while paused, crash recovery, full successful merge, and a verified playable partial assembly containing the active `partial_ready` range through the last safe global frame.
- For each model/adapter capability marked ready, verify the §5.1 executor lifecycle, control persistence, stop drain, checkpoint identity and restart recovery, device release before terminal events, durable progress/evidence ordering, and successful and partial A/V assembly/verification with the real worker and media tools.
- Add local runtime security tests for 127.0.0.1-only binding, ephemeral-port readiness handshake, bearer-token rejection/acceptance on v2 HTTP endpoints, WebSocket auth, secret redaction, Python version resolution, and Windows Job Object child-tree termination.
- Test all media and engine paths with actual FFmpeg and real installed weights. No mock inference can count as an engine pass.
- Mark a model supported only after Windows execution, real inference, frame/timestamp integrity, temporal inspection, hardware measurement, and license/hash evidence are recorded for that exact artifact revision.
