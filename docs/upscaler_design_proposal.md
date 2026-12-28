# Nirmal Upscaler Design Proposal

**Status:** Authorized for implementation as a staged feature; API v2 and per-engine support gates are required.
**Prepared:** 2026-12-29
**Scope:** Standalone AI video upscaling and optional upscaling after Nirmal restoration.

## 1. Summary

Add a pluggable video-upscaling capability with three workflows:

1. **Demosaic video** — run Nirmal's existing detection/restoration/verification path and assemble a same-resolution restored output.
2. **Upscale video** — process ordinary videos without mosaic detection or restoration.
3. **Restore, then upscale** — run Nirmal's detection/restoration/verification path, then upscale the verified result before final assembly.

The engine registry groups choices by behavior:

- **Fast:** single-frame super-resolution models loaded through Spandrel, with optional temporal stabilization.
- **Temporal:** video-native restoration/upscaling models designed to use neighboring frames.
- **Generative detail:** video diffusion/restoration models that can synthesize plausible fine texture and may change source detail.

For sources longer than five minutes, both restoration and upscale jobs process and publish verified, playable parts with a default target duration of five minutes. Successful completion merges them to one final output. A graceful Stop preserves all published parts and creates a playable partial output through the last safe completed frame/window. Pause followed by Stop has the same preservation behavior. Shorter inputs remain one part.

The UI should offer quality/speed presets while keeping the exact model selectable in Advanced Settings. Use **Balanced/Temporal** as the default for full-length videos. Fast and Generative Detail are explicit alternatives. Auto selects the fastest validated model within the chosen tier and explains the choice. “Faithful” means lower generative alteration risk; no learned upscaler can guarantee that it will never change or invent detail.

## 2. User workflows

### 2.1 Standalone queue

The user selects one mode for each batch: **Demosaic only**, **Upscale only**, or **Demosaic + Upscale**. The selected mode and settings are snapshotted for every file in that batch. Users can queue several batches with different modes and settings; a folder or multi-file selection produces one durable job per input within its selected batch. Recursion is opt-in. Folder intake snapshots the deterministic list of discovered supported files when the batch is created; files added later are not silently included. Each job gets an independent status, retry, Stop, output path, parts list, and checkpoint. A batch/group ID links queue items for shared controls and progress summaries. The default is continue-on-error, with failed items shown individually. Batch pause/Stop applies to queued jobs immediately and active jobs at their next safe checkpoint. Output names are deterministic, and collisions require an explicit overwrite/rename decision before processing.

For inputs longer than five minutes, the default target part length is five minutes (configurable in Advanced Settings). Exactly 300 seconds remains one part; automatic segmentation begins only above 300 seconds. The UI lists each part as `queued`, `processing`, `finalizing`, `ready`, `partial_ready`, or `failed`; `ready` and `partial_ready` parts are openable only after atomic finalization and media verification. Parts are written below a per-job `parts` directory and retained by default. Disk estimates include retained parts plus final merged output. A user may turn off retention after a verified final merge, but Stop always retains committed parts.

Before starting, show:

- source resolution, frame rate, duration, codec, and audio/subtitle streams;
- selected engine and model, its verified license state, and any hardware limitation;
- scale (`1.5×`, `2×`, `4×`) or exact target dimensions;
- output container/codec, output directory, estimated disk requirement, and overwrite policy;
- whether the model is local or needs an explicit download.

Do not start model downloads implicitly when a queue is created.

### 2.2 Demosaic only

The existing detection/restoration workflow remains available as a standalone mode. For inputs over five minutes, it uses the same exact-timeline part plan as upscaling, publishes verified playable parts, and merges ready parts into one final same-resolution output on success. Stop drains at a safe frame/window boundary and preserves the playable completed prefix as described in the segmented Stop contract. API v1 remains unchanged; new Studio controls use the strict v2 `restore_only` mode.

### 2.3 Restore + upscale

The existing restoration stages run first. Every restored span must pass Stage 3 before its output is accepted; clean spans contribute their original frames. The combined frame sequence then enters the upscaler, since clean spans also need the requested spatial-resolution change. For inputs over five minutes, the coordinator partitions by exact source timeline near the five-minute target, preferring a nearby hard cut when available. Temporal engines receive required context around boundaries; context frames are removed by global frame identity before part finalization so the parts have no gap or duplicate. Each part is encoded as a complete playable file with correct timestamps and compatible audio/subtitle streams where possible. On success, parts are merged into one final output. The target is one final lossy encode per completed part and no intermediate lossy encode between restoration and upscaling; a full-file single encode is not promised for segmented work.

Stop is graceful. It transitions the job to `stopping`, asks the active engine to drain to its next safe window/frame boundary, closes and verifies the current partial part when it has usable output, then assembles the longest contiguous source prefix starting at global frame 0 from `ready` parts and the active `partial_ready` part through the last safe global frame. It publishes a playable `<name>.partial.<container>` only after assembled-output verification passes. Previously finalized parts are never removed by Stop. If no contiguous prefix is available or final verification fails, no partial output is claimed and the individual committed parts remain openable. The job ends in `stopped` with progress, ready/partial-ready part paths, partial output path if present, and resume eligibility recorded. Pause preserves checkpoints; Pause followed by Stop runs the same finalization. An explicit user discard action is separate and must never be invoked by Stop.

Proposed flow:

```text
probe → scan → restore → restoration verify → upscale → assemble → output verify
```

For upscale-only jobs, `scan`, `restore`, and restoration verify are explicitly skipped. For demosaic-only jobs, `upscale` is skipped. In all modes, output verification checks the assembled output after merge. Each individual part also receives media verification before it becomes openable. Temporary intermediates must be lossless or frame/chunk based; do not create an intermediate lossy encode between restoration and upscaling.

### 2.4 Resolution and frame policy

- Keep the source frame rate and frame count by default. Frame interpolation is a separate feature and is out of scope.
- Preserve aspect ratio. For exact target sizes, scale to a supported model factor and use a documented high-quality final resize where needed.
- Preserve timestamps and audio synchronization. Preserve chapters, subtitles, and attachments where the output container supports them; choose MKV when required by bitmap subtitles.
- Preserve source color metadata only when the engine's conversion path preserves it. The initial supported profile is SDR BT.709. Reject HDR/wide-gamut input unless a specific engine has a tested color-managed path; never attach source HDR metadata to an SDR model result.

## 3. Engine families and initial candidates

This is a candidate list, not an assertion that each engine works on Windows or fits either GPU. Hardware fit and throughput require real tests on the target machines.

| Family | Initial candidates | Product role | Review status |
| --- | --- | --- | --- |
| Fast image-model route | Spandrel with individually reviewed SPAN, RealPLKSR, Real-ESRGAN, or other supported weights | Short jobs, 2×/4× and rapid previews | Good first integration surface; temporal shimmer and each weight's license need per-model handling |
| Temporal video-native | RealBasicVSR; RealViformer | Longer videos and lower generative alteration risk | Candidate baselines; confirm exact checkpoint terms, Windows dependency support, and speed |
| Generative detail | VOVR-Fast; SeedVR2-3B; FlashVSR v1.1; InfVSR | Higher-detail restoration/upscale when time and VRAM allow | Evaluate independently; keep model-specific hardware profiles and caveats |
| Generative experimental | FlashVSR+; DOVE | Optional later engines | Do not make part of a Windows default until the exact inference path is validated |

### Research checks as of 2026-12-29

- VOVR's official repository recommends VOVR-Fast, describes directory batch input, and says the `fc` decoder gives finer detail at roughly half the inference speed. The repository says its code and VOVR-authored weights are MIT licensed; third-party components retain their own terms. This makes it a high-priority candidate, not a proven RTX 3060/4070 fit. [VOVR](https://github.com/PolyU-VCLab/VOVR)
- InfVSR's official inference path uses BF16, lists a roughly 2.63 GiB primary checkpoint, and downloads three more model dependencies. PyTorch SDPA is available when FlashAttention is not used. Checkpoint size alone is not a runtime memory estimate. [InfVSR](https://github.com/Kai-Liu001/InfVSR), [InfVSR model card](https://huggingface.co/zzqingz/InfVSR)
- The current FlashVSR+ repository lists Linux as a requirement. Its `generic` profile forces PyTorch SDPA and its output dimensions must be divisible by 128, but that does not establish Windows compatibility. Keep it experimental until the complete pipeline runs on Windows. [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus)
- Spandrel loads supported PyTorch image models and documents that it does not yet provide an easy inference layer. It is not a video-temporal engine or automatic TensorRT exporter. TensorRT conversion should be a separate, per-architecture optimization with parity checks. [Spandrel](https://github.com/chaiNNer-org/spandrel)
- The SeedVR2 GGUF route found during research is a community quantization using a custom patch. Treat it as a separate integration with separate provenance and validation, not as the official SeedVR2 runtime. [Community GGUF model card](https://huggingface.co/cmeka/SeedVR2-GGUF)
- OpenModelDB reports terms for individual model artifacts. A license on Spandrel or a model architecture does not automatically license a checkpoint. Display the exact weight license and attribution requirements on each Model Hub card. [OpenModelDB license notes](https://openmodeldb.info/docs/licenses)

### 3.1 Model registry requirements

Each model entry should record:

- stable ID, display name, model family, source repository/model card, pinned revision, exact artifact names, expected byte count, and SHA-256;
- separate code, checkpoint, and dependency license identifiers plus license evidence links;
- scale factors, input constraints, tile/overlap support, temporal window/context, precision/quantization, and required dependencies;
- verified OS/runtime combinations and measured peak VRAM/RAM per resolution profile;
- quality notes, known color/texture shifts, and whether output is generative;
- local, missing, download-in-progress, hash-failed, or unverified state.

Do not bundle weights in Git or the installer by default. Permit explicit downloads and read-only registration of existing local weights. Do not mark a model “verified” when the checkpoint license or artifact identity is unknown.

Prefer `safetensors` where the upstream model supports it. A `.pth`/`.pt` artifact must be pinned to a reviewed publisher/revision and loaded through the model adapter's safe state-dict path. Do not load arbitrary pickled modules or execute repository code from an unpinned branch. PyTorch documents that `torch.load` uses an unpickler and warns against loading untrusted data. [PyTorch `torch.load` security warning](https://docs.pytorch.org/docs/stable/generated/torch.load.html)

## 4. Hardware routing

Route from measured capabilities and a successful memory preflight, not the GPU model name alone. The RTX 4070 12 GB and RTX 3060 6 GB are target profiles, not guarantees for every resolution or model.

- Query free VRAM, system RAM, model precision, target dimensions, tile support, and requested concurrency before launch.
- Run a small warm-up/profile pass when the engine supports it; save observed peak memory for later recommendations.
- On 6 GB, prefer verified tiled/streamed models and conservative output limits. Never assume a community GGUF file fits just because its weight file is small; VAE, activations, caches, and workspace also consume memory.
- On 12 GB, enable higher precision or generative candidates only when their measured peak plus safety margin fits.
- On dual GPU, schedule independent files or compatible workloads across devices. Split one temporal video only at shot boundaries with model-required context on both sides; discard context frames before assembly. Do not split arbitrary chunks and blend without testing temporal joins.
- Keep a user override for device/model selection, with a clear preflight error when the requested combination cannot fit.

## 5. Temporal stability and detail controls

Single-frame models can shimmer because neighboring frames are inferred independently. The Fast family should provide:

- a default conservative setting with no optical-flow blend;
- an optional motion-compensated stability pass that is enabled only for tested model/video combinations;
- confidence and occlusion handling so blending does not smear motion boundaries;
- a short before/after clip preview with frame stepping.

Expose a clear **Detail synthesis** control for generative engines, with descriptions for conservative, balanced, and high-detail behavior. Warn in the UI that high-detail synthesis may alter faces, texture, text, or small objects. Do not imply that “premium” means pixel-faithful.

## 5.1 Engine adapter contract

Each engine adapter accepts ordered frame/chunk data plus exact source PTS/time base, dimensions, pixel format, color range/space/primaries/transfer, and audio-independent stream metadata. It returns the same frame identity and ordering with output pixels and an explicit output geometry/color description. Adapters report supported scale/target constraints, temporal context, tile/overlap, precision, device, actual peak memory, and whether output is generative. The coordinator, not the model, owns timestamp preservation and final audio/subtitle muxing.

An adapter must prove frame-count and temporal-window behavior on an input clip. A model that changes frame rate, loses frames, or cannot export lossless frames/chunks is not eligible for the combined one-encode path.

## 6. Proposed API and persistence changes

The current API RFC v1 is marked locked, rejects unknown request fields, and fixes the persisted stage list as `scan`, `restore`, `verify`, and `assemble`. This feature must use an explicit API v2 contract rather than silently adding incompatible fields or stages to v1.

Proposed v2 concepts (the versioned RFC is binding):

```json
{
  "mode": "upscale_only",
  "restoration_settings": null,
  "upscale": {
    "family": "temporal",
    "model_id": "registered-model-id",
    "quality_preset": "balanced",
    "scale": {"kind": "factor", "value": 2.0},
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
}
```

- Keep one input per durable job. Add a batch endpoint or explicit batch group object to create multiple jobs with one shared settings snapshot. Folder expansion must be deterministic and return per-file validation errors.
- For restoration modes, accept either an existing v1 profile ID or an inline strict restoration settings subset, never both; resolve and snapshot the effective profile settings at batch creation. Upscale-only requests carry neither restoration field.
- Batch creation stores the discovered input manifest, expansion options, and shared settings revision. Per-file failures do not invalidate successful sibling jobs. Batch operations expose queued/active/completed/failed/cancelled counts.
- Add persisted `upscale` and `output_verify` stages. Standalone mode records scan, restore, and restoration verify as skipped with a reason; combined mode records the full path.
- Store model ID/revision/hash, effective precision/device, target geometry, temporal policy, and actual runtime metrics in the job snapshot.
- Store resumable checkpoints at engine window/chunk boundaries, including source and model hashes, adapter version, effective settings, and per-window seed/RNG state where supported. Reject stale checkpoints after source/model/settings identity changes.
- Persist each part's source frame/PTS bounds, engine context bounds, output path/hash, frame count, timestamps, verification result, and state. Publish the part only after media verification and atomic rename. Retain parts by default; do not delete ready parts on Stop or crash recovery.
- Add `stop` controls separate from pause. Stop is an idempotent graceful terminal request that drains/finalizes/merges available work; it is not destructive cancel. V2 `cancel` maps to the same preservation semantics. Any destructive discard action must be explicit, separate, and scoped to a listed partial artifact.
- Add WebSocket events for `upscale.progress`, `upscale.profile`, and `output_verification.result`, with durable state committed before publication as in RFC v1.
- Add durable `part.progress`, `part.ready`, `output.partial_ready`, and `job.stopped` events. UI consumers can reopen the latest partial output and individual ready parts after reconnect or process restart.
- Preserve existing v1 behavior and clients. The concrete versioned endpoint/types and migration contract are in [nirmal_rfc_v2_upscaler.md](nirmal_rfc_v2_upscaler.md); implementation should follow that contract.
- Nirmal Studio launches the core on an ephemeral loopback port with a fresh per-session token, confirms the server-ready handshake, and kills the process tree when the desktop shell closes through a Windows Job Object. API v1 and v2 routes remain available from the same core process.

## 7. Verification and acceptance gates

Before any engine is labeled supported, run it on real Windows hardware with real upstream weights. No mocked inference or synthetic “pass” should count.

1. **Media integrity:** output frame count, frame rate, timestamps/duration, aspect ratio, target dimensions, audio start/end sync, and subtitle/chapter handling.
2. **Image quality:** side-by-side selected frames and short clips across live action, animation, text/graphics, grain, compression, low-light, and high-motion footage. Use reference metrics only where a true high-resolution reference exists; record sharpness/detail metrics elsewhere as diagnostics, not proof of better perceived quality.
3. **Temporal stability:** measure motion-compensated frame differences and inspect high-motion edges, cuts, fine text, and faces for flicker, ghosting, or drift.
4. **Resource use:** peak VRAM, system RAM, GPU time, throughput, temporary disk footprint, and behavior when the safety cap is reached.
5. **Resume, Stop, and batch:** finish and verify multiple parts; Stop during a model window and after Pause; verify ready parts remain playable, partial merge has correct A/V timing through the last safe frame, progress is not lost, and resume uses exact part/model/settings identity. Process mixed resolutions and ensure one failed item does not corrupt sibling jobs.
6. **License and integrity:** verify source revision, artifact hash, code/checkpoint/dependency licenses, and required notices before a card is marked available.

Initial benchmarks should compare at least one Fast, one Temporal, and one Generative candidate on the same licensed clip set at 480p→1080p, 720p→1440p, and 1080p→4K where the tested model supports those sizes. Include a multi-minute run, not only a crop, to expose memory growth, thermal throttling, and temporary-storage cost. Record results separately for RTX 4070 and RTX 3060; do not infer 4K or long-video fit from a small crop.

## 8. Remaining product choices

- Use Nirmal's configured output root by default; let the user choose “next to source” per batch.
- Keep model/checkpoint terms visible and block unknown-license artifacts from the verified registry. Add a separately labeled non-commercial category only after its usage and redistribution boundaries are reviewed.
- Exact target dimensions use aspect-preserving resize by default. Offer crop and fit-with-padding as explicit options; never silently crop.
- Initial engine support should be one model per family. Treat VOVR-Fast as a high-priority generative candidate, benchmark it against the existing SeedVR2 path, and only then select a user-facing default. Keep FlashVSR+ experimental until Windows passes the full runtime gate.

## 9. Implementation boundary

Implementation is authorized as a staged Nirmal feature. It must preserve API v1 behavior, introduce versioned API v2 types/stages, and report engine support only after the real Windows/GPU gates pass. Candidate model entries remain unverified until artifact, license, compatibility, and benchmark evidence is recorded.
