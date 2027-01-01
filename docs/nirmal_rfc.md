# Nirmal Runtime, API, WebSocket, and IPC RFC

**Protocol version:** 1
**Status:** Locked for the Stage 1 implementation. A wire-compatible change may add optional fields; a breaking change requires a new `/api/v2` namespace and `protocol_version`. The server also exposes `/api/v2/*` HTTP routes and `WS /api/v2/events`; see [nirmal_rfc_v2_upscaler.md](nirmal_rfc_v2_upscaler.md).
**Scope:** Rust/Tauri lifecycle, local HTTP API, WebSocket events, job state, span manifest, and durable checkpoints.

## 1. Contract rules

- The Python core listens only on `127.0.0.1` and an OS-assigned port. It never binds `0.0.0.0`.
- Every HTTP request carries `Authorization: Bearer <session-token>`. The WebSocket authenticates in its first message; tokens never appear in a URL, persisted database row, telemetry event, or log line.
- JSON is UTF-8. Unknown request fields and validation errors are rejected with `400` on `/api/v1/*` (`nirmal-core/nirmal/api/app.py:813`) and `422` on `/api/v2/*` (`nirmal-core/nirmal/api/app.py:358`); event consumers ignore unknown optional response fields.
- IDs are lowercase UUIDv4 strings. Timestamps are RFC 3339 UTC strings. Counters and frame indices are integers.
- Frame ranges are zero-based and inclusive at both ends. Media timing retains exact integer PTS and rational time base alongside derived display time.
- All API errors use the shape in Section 3.4. A failed request never changes durable state.
- Job and span state changes are committed to SQLite before the corresponding WebSocket event is emitted.

## 2. Tauri-to-core process IPC

### 2.1 Launch

The Rust shell starts the isolated Python runtime as a child process with the equivalent of:

```text
python -m nirmal.api.server --host 127.0.0.1 --port 0 --protocol-version 1
```

The exact executable is selected from Nirmal's own runtime directory. The shell creates a random 256-bit session token and supplies it to the child through the private process environment entry `NIRMAL_SESSION_TOKEN`. It is held in Rust memory and is not passed as a command-line argument.

The child binds the loopback listener and writes exactly one bootstrap line to stdout:

```text
NIRMAL_READY {"type":"nirmal.server.ready","protocol_version":1,"protocol_versions":[1,2],"port":43127,"session_id":"uuid"}
```

The port in the example is illustrative. The core chooses the actual ephemeral port. As emitted by `nirmal-core/nirmal/api/server.py`, `protocol_version` echoes the requested `--protocol-version` (`1` or `2`), and `protocol_versions: [1, 2]` advertises that the server exposes both `/api/v1/*` and `/api/v2/*` (including `WS /api/v2/events`; see [nirmal_rfc_v2_upscaler.md](nirmal_rfc_v2_upscaler.md)). The ready object contains no token. Rust accepts a port only in `1..65535`, checks the protocol version, and then probes `GET /api/v1/health` with the bearer token. Runtime logs go to stderr after the bootstrap line. Invalid JSON, duplicate ready lines, an incompatible version, or a failed authenticated health probe stops startup and closes the child Job Object.

The child belongs to a Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. Closing Nirmal closes the Job Object and terminates the core and its descendants. Rust does not detach the server.

### 2.2 Shutdown and failure

Rust sends `POST /api/v1/shutdown` with the bearer token and waits up to 5 seconds for a clean exit. If the child remains alive or the connection is broken, Rust closes the Job Object. The shutdown endpoint is process-local and returns `202` before cleanup begins.

The shell treats any child exit before a valid ready line as startup failure. Target requirement: report the exit code and the last bounded stderr lines, redacting environment values and the token. **Current implementation status (pending):** `nirmal-studio/src-tauri/src/core_runtime.rs` currently drains child `stderr` to `io::sink()` and does not capture or surface bounded, redacted stderr lines on startup failure.

## 3. HTTP API

Base path: `/api/v1`. Content type: `application/json; charset=utf-8`.

### 3.1 `GET /health`

Returns `200` only after the authenticated service is ready.

```json
{
  "protocol_version": 1,
  "session_id": "uuid",
  "state": "ready",
  "core_version": "0.1.0"
}
```

### 3.2 `GET /capabilities`

Returns observed runtime facts, not assumed hardware. GPU records include stable adapter identity, name, compute capability when available, total/free VRAM, and supported decode/encode paths. Model records include local status, SHA-256 when verified, and the license identifier from the registry. Missing optional backends are returned as unavailable with a reason.

### 3.2.1 Model Hub and weight import

`GET /models` returns registry-owned descriptors with `model_id`, display name, version, license fields, required hardware, expected artifact names/sizes/hashes, local availability, and verification state. License values come from the checked-in registry, not client input. `license_id` is populated only when the model has one established license identity; it is `null` for mixed-license or unresolved composites. `license_label` is the human-readable summary, and `licenses[]` lists the distinct license records represented by its artifacts, with their evidence and status. Every `expected_artifacts[]` entry retains its `expected_bytes` and `sha256` byte-pin identity and has its own `license` record, so a composite model does not hide which artifact has which evidence.

`license_status` describes license proof. `verification_state` describes local availability and byte-pin matching: `hash_matched_registry_pin` means only that a local file's SHA-256 matches a checked-in pin; it does not prove a license or upstream revision. A model's license status is not `verified` if any required artifact license is unverified. The same fail-closed rule applies when the registry has an exact hash and size but no checked-in artifact-specific license proof.

For example, a mixed-license descriptor uses `license_id: null`, a joined `license_label`, one record per license in `licenses[]`, and the matching license record under each `expected_artifacts[].license`. When a license is unresolved, that artifact's license record has `license_id: null` and `license_status: "unverified"`; its byte pins remain present.

The NIR-019 review found that `detector.safetensors` is the same pinned byte identity in Kiyo v4 and Kiyo LTX v1.2: SHA-256 `43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327` (141,176,868 bytes). Other shared hashes are `c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429` (detector JSON), `c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766` (restorer), `a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0` (detector ONNX), `7b312f555dbe758cd97dfb7ee2ca3dc13b3c4017aa3138509ab944eb5c3e2ee4` (restore detector), `8243d669afe2c1930f6f78347c1071aefe81cdf7c4196c229ffbfd3d991029a8` (restore detector JSON), and `72aa2d0c42accca5a5fa16b1e2e4a237b1dccd654c139aec10af92628681b51a` (restore detector ONNX). Kukkiri's release tables bind those paths to exact sizes and hashes, while its docs make model-level license statements; they do not attach a license grant or provenance record to each hash. The referenced LTX LICENSE and NOTICE files are absent from `reference/kukkiri`, and no checked-in artifact manifest supplies that mapping. The registry therefore retains byte pins and exposes these Kiyo v4, Kiyo LTX, and RF-DETR artifact licenses as unverified. The missing evidence is an artifact-scoped source/revision and license grant or notice tied to each exact hash.

Any TensorRT `.engine` or `.ep` file found by local inventory has no `ArtifactSpec` content pin or build manifest. Until an expected size and SHA-256 plus a build record binding the engine to its input artifact hashes and TensorRT build/runtime identity are checked in, those caches stay unverified with `license_id: null`. This is the NIR-020 fail-closed rule in practice: a byte match alone does not establish license or readiness, and no model is promoted from these artifacts.

`POST /models/import` accepts `{"root_path":"F:\\kukkiri\\models"}` and returns `202` with an import operation ID. The service checks known candidate paths, declared sizes, and SHA-256 values against its registry. It stores canonical read-only path references and verification results; it never moves, renames, copies, or rewrites the source weights. A folder can yield multiple discovered records. Unsupported or mismatched files are reported per artifact and are not marked verified.

At startup, the registry scans configured read-only weight roots from `KUKKIRI_WEIGHTS_ROOT` and `NIRMAL_WEIGHTS_ROOTS` (`os.pathsep`-delimited) via `_weight_root_candidates()` in `nirmal-core/nirmal/api/app.py`. A host without an `F:` drive uses its own configured roots; no hardcoded `F:` path is assumed by default (the `F:\...` paths in RFC examples are illustrative only).

Downloads are explicit and use the backend's checked-in source, revision, byte-size, and SHA-256 pins. The download manager streams into a private staging path, verifies bytes and license metadata, then atomically installs the artifact. The current API is `POST /api/v1/models/{model_id}/download` to start, `GET /api/v1/models/{model_id}/download` to read progress/state, and `POST /api/v1/models/{model_id}/download/cancel` to cancel. Unsupported/unpinned catalog entries fail closed with `409 download_unsupported`; they must not be downloaded through an unverified URL. In-progress user-started downloads are remembered and resumed by the model hub after core restart. Job creation never starts model downloads as a side effect. After the managed core is ready, first-run Model Setup lets the user choose verified downloads or a read-only Kukkiri scan; selected Nirmal downloads run in a sequential queue. The UI shows per-model and aggregate byte progress, active/selected counts, measured transfer rate, and ETA when there are enough samples and known totals; SHA-256 verification is shown as a separate stage. It does not perform a separate ISP speed test. Gated Hugging Face downloads require a token supplied through the credential endpoint below; non-gated local use does not.

### 3.2.2 Model credentials

- `PUT /credentials/huggingface` accepts `{"token":"..."}` and returns only `{"configured":true}`. The token is held only in the running core's memory, is never returned, and is excluded from logs, events, SQLite, crash reports, and process arguments.
- `DELETE /credentials/huggingface` clears the in-memory token and returns `{"configured":false}`.
- `GET /capabilities` exposes only a boolean token-configured state. Closing the core clears credentials.

### 3.3 `POST /jobs`

Creates a durable job, dispatches its Stage 1 verified RF-DETR scan, and returns `202` with the job ID and event cursor. The scan dispatcher is the only active processing stage in the current implementation; Stage 2 restoration, Stage 3 verification, and Stage 4 assembly are not run by this endpoint yet.

```json
{
  "input": "F:\\media\\source.mkv",
  "output": "F:\\media\\restored.mkv",
  "selection": {"kind":"range","start":"00:36:00.000","end":"00:38:00.000"},
  "profile_id": null,
  "settings": {
    "detector_id": "rfdetr-seg-medium",
    "model_id": "kiyo-ltx-v1.2",
    "sensitivity": "normal",
    "prior_demosaic_sensitivity": "normal",
    "minimum_area_percent": 2.0,
    "gap_bridge_frames": 18,
    "context_padding_frames": 12,
    "respect_hard_cuts": true,
    "protect_faces": true,
    "restore_even_if_uncensored": false,
    "rescue_mode": "auto_guided",
    "ltx_strength": 1.05,
    "ltx_window_frames": 96,
    "ltx_overlap_frames": 12,
    "tail_reflect_pad_frames": 8,
    "full_frame": false,
    "lora_paths": [],
    "quantization": "auto",
    "tea_cache": {"mode":"auto","threshold":null},
    "verification": {"residual_block_threshold":0.15,"minimum_sharpness_gain":0.10,"max_retries":2},
    "device_policy": "auto",
    "device_ids": [],
    "gpu_memory_cap_percent": 90,
    "ram_cap_bytes": null,
    "gpu_time_cap_seconds": null,
    "output_codec": "h264",
    "quality": "same_as_source",
    "limit_1080p": false,
    "keep_full_frame_rate": false,
    "vr_video": false,
    "export_patch": false,
    "weights_root": "F:\\NirmalWeights",
    "output_root": "F:\\Restored",
    "temp_root": null,
    "post_job_action": "none"
  }
}
```

`selection` is exactly one of:

```json
{"kind":"whole"}
{"kind":"range","start":"HH:MM:SS.mmm","end":"HH:MM:SS.mmm"}
{"kind":"start_duration","start":"HH:MM:SS.mmm","duration":"HH:MM:SS.mmm"}
```

The UI keeps start/end and start/duration synchronized; the submitted selection has only one canonical form. The core resolves it after probing the input and returns the exact inclusive frame range and source time base. One `POST /jobs` request creates one queue item for one input; batch submission sends one request per input.

The settings object is strict and accepts only these values and constraints:

| Field | Contract |
| --- | --- |
| `detector_id` | `rfdetr-seg-medium` for the initial registry. |
| `model_id` | `kiyo-ltx-v1.2`, `open-jasna-ltx`, `seedvr2-3b`, `flashvsr-plus`, `ltx-2.5-ic-loras`, `kiyo-v4`, or a registered custom ID. |
| `sensitivity`, `prior_demosaic_sensitivity` | `normal` or `high`. Stage 1 maps detector sensitivity to confidence thresholds `0.35` (`normal`) and `0.25` (`high`). |
| `minimum_area_percent` | Number in `0..100`; default `2.0`. |
| `gap_bridge_frames`, `context_padding_frames` | Non-negative integers; defaults `18` and `12`. Padding is clamped at a hard cut when `respect_hard_cuts` is true. |
| `respect_hard_cuts`, `protect_faces`, `restore_even_if_uncensored`, `full_frame`, `limit_1080p`, `keep_full_frame_rate`, `vr_video`, `export_patch` | Booleans. Defaults are `true`, `true`, `false`, `false`, `false`, `false`, `false`, and `false`, respectively. |
| `rescue_mode` | `auto_guided`, `direct_diffusion`, or `two_stage`. |
| `ltx_strength` | Number in `0.50..1.40`; default `1.05`. The active model may impose a narrower validated range. |
| `ltx_window_frames`, `ltx_overlap_frames` | Positive frame counts. The registry requires `96/12` for `kiyo-ltx-v1.2` and `121/17` for `open-jasna-ltx`; other model IDs reject LTX-only window fields. |
| `tail_reflect_pad_frames` | Exactly `8` when the selected pipeline uses LTX; otherwise omitted. The core reflect-pads the final window and trims the padding after inference. |
| `lora_paths` | Ordered array of local paths. Paths are validated as readable files and treated read-only. |
| `quantization` | `auto`, `fp8`, `int8`, `nf4`, or `none`. Unsupported device/model pairs return `409` with a reason. |
| `tea_cache` | `{ "mode":"auto|enabled|disabled", "threshold":number|null }`; threshold is in `0..1`, and `null` delegates to the selected engine's default. |
| `verification` | `residual_block_threshold` in `0..1`, non-negative `minimum_sharpness_gain`, and `max_retries` in `0..2`. |
| `device_policy` | `auto` or `explicit`; explicit selection uses `device_ids`, a list of capability IDs returned by `/capabilities`. |
| `gpu_memory_cap_percent` | Integer in `1..90`; this is the driver-safe upper cap. |
| `ram_cap_bytes`, `gpu_time_cap_seconds` | Positive integer or `null` (no user cap). |
| `output_codec` | `h264`, `hevc`, or `av1`. |
| `quality` | `same_as_source` or `higher`. |
| `weights_root`, `output_root` | Absolute local directories. Defaults in `nirmal-core/nirmal/core/models.py` are `None` for `weights_root`, `output_root`, and `temp_root` (no hardcoded `F:` default exists in core; example `F:\...` paths above are illustrative). `validate_job_paths()` (`nirmal-core/nirmal/core/paths.py`) rejects missing `weights_root`/`output_root`. `temp_root` is an absolute local directory or `null`; when `null`, `resolve_temp_root()` (`nirmal-core/nirmal/core/paths.py`) on Windows selects the non-system fixed drive (`DRIVE_FIXED`) with the most free space and appends `NirmalTemp`, raising `PrerequisiteUnavailableError` (HTTP `409`) if drive inspection fails or no non-system fixed volume is available (such as on single-drive Windows machines). On non-Windows hosts, it returns `<resolved tempdir>/nirmal-temp`. The resolved value is returned in the job snapshot. |
| `post_job_action` | `none`, `sleep`, or `shutdown`. |

Defaults are applied by the server when a field is omitted. The effective settings are snapshotted into `request_json`; later profile or preference edits do not mutate a queued job. If a quality control is unsupported, the request fails validation instead of silently changing it.

Response:

```json
{"job_id":"uuid","state":"queued","created_at":"2026-12-28T00:00:00Z","event_cursor":0}
```

Validation rejects missing local inputs, invalid time strings, inverted ranges, unsupported enum values, and output paths that collide with inputs. The API never downloads weights as a side effect of job creation.

`profile_id` is `null` or a profile returned by `GET /profiles` (note: `/profiles` is not yet implemented; see Section 3.7). When a profile is supplied, its stored settings provide the base and explicit `settings` fields override that base. The complete effective settings are validated and snapshotted before the job is queued.

### 3.4 `GET /jobs/{job_id}` and error shape

`GET /jobs/{job_id}` returns the durable snapshot, current stage, progress counters, resolved frame range when known, retry counts, output paths, and the newest event sequence. Unknown IDs return `404`.

All errors:

```json
{
  "error": {
    "code": "validation_error",
    "message": "The end time must follow the start time.",
    "retryable": false,
    "details": {"field":"selection.end"}
  }
}
```

Bearer failures return `401`; malformed JSON and schema violations return `400` on `/api/v1/*` (`nirmal-core/nirmal/api/app.py:813`, `request_validation_error`) and `422` on `/api/v2/*` (`nirmal-core/nirmal/api/app.py:358`, `_v2_json_body`); unavailable hardware/model prerequisites return `409`; capacity or temporary storage pressure returns `503` with `retryable:true` where a retry can succeed.

### 3.5 Job controls

- `POST /jobs/{job_id}/pause` requests a safe pause at the next stage/window boundary and returns `202`.
- `POST /jobs/{job_id}/resume` resumes from the last durable checkpoint and returns `202`.
- `POST /jobs/{job_id}/cancel` requests cancellation, flushes checkpoint metadata, removes partial output only when it is known incomplete, and returns `202`.
- Repeating a control request for the same resulting state is idempotent and returns `200` with the current snapshot.
- `POST /shutdown` is reserved for the authenticated Tauri owner.

### 3.6 Span and manual ROI API

- `GET /jobs/{job_id}/spans` returns the current span manifest and its revision.
- `PATCH /jobs/{job_id}/spans/{span_id}` accepts only `enabled` and `manual_rois` updates while Stage 2 has not started for that span. The body carries `expected_revision`; a stale edit returns `409` and the latest revision. `manual_rois` replaces the previous manual ROI list for that span.
- Manual ROI coordinates use source-frame pixels, origin at the upper-left, and half-open rectangles `[x0,y0,x1,y1]`. Each coordinate must be within the probed frame bounds.
- Each manual ROI is `{ "roi_id":"uuid", "start_frame":integer, "end_frame":integer, "forced_kind":"mosaic_ltx|prior_demosaic_rescue", "enabled":true, "shape":... }`. `shape` is `{ "kind":"rect", "rect":[x0,y0,x1,y1] }` or `{ "kind":"polygon", "points":[[x,y],...] }`. Frame bounds are inclusive. Polygon points are integer source-frame pixels inside frame bounds and are rasterized by the core.
- Editing a span after Stage 2 starts requires canceling that stage and creating a new span revision; existing verified output is never silently reused across a changed ROI.

### 3.7 Preferences and settings profiles (NOT implemented)

> **Implementation status:** None of the `/api/v1/preferences` or `/api/v1/profiles` routes below are currently implemented in `nirmal-core/nirmal/api/app.py`.

- `GET /preferences` returns `weights_root`, `output_root`, `temp_root`, `post_job_action`, and a revision.
- `PUT /preferences` accepts those same fields plus `expected_revision`; a stale revision returns `409` with the current revision. Preferences never contain credentials.
- `GET /profiles` returns system presets and user profiles. The system presets are `standard-mosaic`, `prior-demosaic-rescue`, `long-video-fast-skip`, `max-quality-two-stage`, `rtx-3060-safe`, and `custom-pipeline`.
- `POST /profiles` creates a user profile from `{ "name": string, "settings": object }` and returns `201` with `profile_id` and revision.
- `PUT /profiles/{profile_id}` updates a user profile with `{ "name": string, "settings": object, "expected_revision": integer }`; stale writes return `409`.
- `DELETE /profiles/{profile_id}` deletes only a user profile and returns `204`. System presets are read-only; users clone one through `POST /profiles` before editing it.

Profile names are unique under Unicode case-folding. Existing jobs retain their snapshotted settings when a profile changes or is deleted.

### 3.8 LoRA and NeMo RL routes (implemented)

The following authenticated routes are mounted via `create_lora_router()` in `nirmal-core/nirmal/api/lora.py`:

- `GET /api/v1/lora/modules` probes NeMo RL container prerequisites and returns observed status for video LoRA (`verifier_available: true`, `inference_available: false`, `training_available: false`), NeMo RL (`container_plan_available: true`, `execution_available` derived from prerequisites), and NeMo Framework QLoRA (`available: false`).
- `POST /api/v1/video-adapters/verify` accepts `{ "manifest_path": string, "allowed_root": string }`, performs read-only verification of a local adapter manifest and weights inside `allowed_root`, and returns the descriptor with `inference_available: false`.
- `POST /api/v1/nemo-lora/plan` accepts a `NeMoRunRequest` body, probes prerequisites for the requested `container_image`, and returns the generated NeMo RL container plan.
- `POST /api/v1/nemo-lora/runs` (`202`) accepts a `NeMoRunRequest` body, acquires the shared GPU work gate (returning `409` if video work or another NeMo run is active, or when prerequisites/local image are unavailable), and submits a cancellable background NeMo RL run.
- `GET /api/v1/nemo-lora/runs/{run_id}` returns the current NeMo RL run record (`404` if unknown).
- `POST /api/v1/nemo-lora/runs/{run_id}/cancel` requests cancellation for an active NeMo RL run (`404` if unknown).

## 4. WebSocket event stream

Endpoint: `GET /api/v1/events`. No bearer token is accepted in the URL.

The first client frame must be:

```json
{"type":"auth","protocol_version":1,"token":"<session-token>"}
```

The server answers `{"type":"auth.ok","session_id":"uuid"}` or closes with policy code `1008`. After auth, the client may send `{"type":"subscribe","job_ids":["uuid"],"after_seq":123}`. The server replays durable events after that cursor, then streams live events. Reconnect uses the greatest observed `seq`; the UI de-duplicates by `(job_id, seq)`.

If an authenticated subscription cannot be resolved, the server sends an unsequenced error frame before any job-specific event: `{"protocol_version":1,"type":"error","error":{"code":"not_found","message":"A subscribed job was not found.","retryable":false,"details":{}}}`. The client handles this envelope before applying job ID or sequence checks. Protocol v2 uses the same envelope with `protocol_version: 2`.

Every event has this envelope:

```json
{"protocol_version":1,"job_id":"uuid","seq":124,"at":"2026-12-28T00:00:01Z","type":"stage.changed","data":{}}
```

Locked event types:

- `job.snapshot`: full current job state after subscription or reconnect.
- `job.state`: state transition and reason.
- `stage.changed`: stage number, stage name, and `running|paused|completed|failed|skipped` state.
- `probe.completed`: source stream metadata and resolved frame/timebase range.
- `scan.progress`: decoded frame and total source frames, phase-scoped progress, elapsed time, scanner throughput, detector FPS, phase ETA, positive count, skipped-frame count, and the last sampled frame. Measurements that cannot yet be known are `null`.
- `span.updated`: span ID, inclusive frame bounds, kind, revision, ROI summary, and state.
- `restore.progress`: span ID, window bounds, model ID, completed windows, and total windows.
- `verification.result`: span ID, attempt, named metrics, pass/borderline/fail verdict, and retry decision.
- `assembly.progress`: current span, output frame, passthrough/restored counts, and mux progress.
- `telemetry.sample`: timestamped GPU/VRAM/RAM, temperature/load, frame rate, and storage pressure; unavailable fields are `null`.
- `log`: level, stage, message, and optional redacted structured fields. Secrets and environment values are forbidden.
- `job.completed`, `job.failed`, `job.cancelled`: terminal snapshot and output/error details.

Sequence numbers are strictly increasing per job and persisted. Telemetry may be coalesced; state, span, verification, and terminal events are never dropped. A reconnect older than retained event history receives a new `job.snapshot` and the current event cursor.

`scan.progress.data` uses these fields:

- `phase`: `coarse`, `fine`, or `complete`. `fine` is emitted only when the fine pass has samples.
- `progress_scope`: `phase` for coarse/fine work, `stage` for the final completed scan. The percentage is never presented as whole-job progress.
- `processed_samples`, `total_samples`, and `progress_percent`: counts and percentage for the active phase; `null` when that phase has no samples.
- `elapsed_seconds`: measured scanner stage time, accumulated across pause/resume of the same stage attempt.
- `samples_per_second`: measured wall-clock scanner throughput for the active phase. It is `null` before a rate can be measured and on the completion event.
- `phase_eta_seconds`: an estimate for the active phase only, derived from its measured scanner throughput; it is `null` before a rate can be measured or when no work is present.
- `decoded_frame` and `total_frames`: latest decoded source frame (nullable before decoding) and full source frame count.
- `detector_fps`: detector calls per second of detector-call time for the active phase; `null` if no new detector work was measured or on completion.
- `positive_count`: unique source frames with detector-positive results observed so far.
- `skipped_frame_count`: `null` while detection/grouping is incomplete; at completion, the number of frames classified as clean passthrough.
- `last_processed_frame`: latest sampled detector frame, or `null` before any sample is processed.

`job.snapshot.data.progress` carries the most recent safe progress checkpoint so a reconnect can redraw the panel even if earlier progress events were pruned. It excludes local journal paths, source hashes, and detector identity details.

## 5. Durable job and span state

SQLite is the source of truth. WAL mode is enabled. Every stage transition and verification result commits before publication.

Minimum tables:

- `jobs(job_id, created_at, updated_at, state, stage, request_json, resolved_media_json, progress_json, output_path, error_json, event_seq)`
- `stage_runs(job_id, stage, attempt, state, started_at, finished_at, checkpoint_json, error_json)`
- `spans(job_id, span_id, revision, start_frame, end_frame, kind, state, roi_json, metrics_json, retry_count, output_ref)`
- `events(job_id, seq, at, type, payload_json)`
- `settings_profiles(profile_id, name, profile_kind, revision, settings_json, created_at, updated_at)`
- `model_artifacts(model_id, artifact_path, expected_bytes, observed_bytes, sha256, license_id, verification_state, verified_at)`
- `model_downloads(download_id, model_id, state, downloaded_bytes, total_bytes, created_at, finished_at, error_json)`

The Hugging Face token has no SQLite representation. A model's license ID is taken from the application registry and is not accepted from the import request.

The four persisted stages are `scan`, `restore`, `verify`, and `assemble`, in that order. Each stage-run is idempotent by `(job_id, stage, attempt)`. `clean_passthrough` spans persist a Stage 2 `skipped` result with reason `clean_passthrough`; they receive no generative inference. Every restored span has Stage 3 verification state before Stage 4 may consume it. A failed verification either schedules the next bounded retry or marks the span `flagged` after the configured retry limit.

Span kinds are `clean_passthrough`, `mosaic_ltx`, and `prior_demosaic_rescue`. Span states are `detected`, `restoring`, `verifying`, `verified`, `retry_pending`, `flagged`, `disabled`, and `failed`.

## 6. Span manifest JSON

The saved `span_manifest.json` is an export of the corresponding SQLite revision, not an independent source of truth.

```json
{
  "manifest_version": 1,
  "job_id": "uuid",
  "source": {"path":"F:\\media\\source.mkv","sha256":"hex","width":1920,"height":1080,"fps_num":30000,"fps_den":1001,"time_base_num":1,"time_base_den":90000},
  "revision": 3,
  "spans": [
    {"span_id":"uuid","start_frame":0,"end_frame":100,"kind":"mosaic_ltx","state":"detected","shot_id":0,"confidence":0.97,"rois":[{"frame":0,"x0":240,"y0":180,"x1":460,"y1":420}],"context_start_frame":0,"context_end_frame":112,"retry_count":0}
  ]
}
```

The `sha256` is the source media identity used for resume checks. If it does not match, no output/checkpoint from that job may be resumed against the new file.

## 7. State machine and stage boundary

Job states: `queued`, `probing`, `scanning`, `restoring`, `verifying`, `assembling`, `paused`, `cancelling`, `completed`, `failed`, `cancelled`.

The valid forward path is `queued → probing → scanning → restoring → verifying → assembling → completed`. A job can pause from any active stage, resume to that same stage, or cancel to a terminal state. A no-restore job moves from scanning to assembling with all spans marked `clean_passthrough`; stages are still recorded, with restore and verification marked `skipped` and reasoned. A stage cannot be marked complete until its durable checkpoint is committed.

## 8. Security and logging

- Bind loopback only; reject Host values not resolving to the bound local endpoint.
- Generate a fresh random session token for each Tauri launch. Never persist it.
- Do not expose `HF_TOKEN`, session tokens, full environment maps, or credential-bearing URLs in logs/events.
- Model files remain outside Git and are opened read-only during import verification. Import records path, size, model/version identity, license tag, and SHA-256; it does not move or rewrite user files.
- The server has no unauthenticated CORS allowance and accepts only the Tauri origin used by the current session.

## 9. Compatibility and implementation gate

This RFC fixes the wire names, enum values, frame convention, authentication shape, event cursor behavior, and stage order for the first implementation. Before Stage 1 is unlocked, the server and Rust client must share generated/validated request and event types from this document. No passing build or runtime gate is claimed by this RFC.

**Verification scripts:** `scripts/smoke_core.py` is deprecated. Active smoke checks are `scripts/smoke_core_bootstrap.py` (isolated core bootstrap, readiness handshake, auth, and secret hygiene) and `scripts/smoke_api_v2.py` (API v2 HTTP/WebSocket contract checks; inference remains gated).
