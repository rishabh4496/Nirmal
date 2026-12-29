# Kukkiri 0.19.8 architecture audit

Nirmal Stage 0 reference audit, against Kukkiri tag `v0.19.8` at
`8de1e03af4b005162c5c0f008a30e6b18962df8f`.

## Scope and Nirmal master contract

Nirmal `main` is scaffold commit `81737ba`. Its only checked-in product contract is
[`README.md`](../README.md): local-first Windows desktop project, GPU-assisted video
restoration, temporal reconstruction, and lossless passthrough of clean spans
(lines 3-4). Stage 0 is establishing the architecture contract and auditing
Kukkiri; the application is not implemented (lines 6-7). Runtime, desktop studio,
tests, benchmarks, and Windows packaging are planned for later stages; weights,
videos, temporary outputs, secrets, and reference checkouts stay out of version
control (lines 9-10). There is no separate master architecture requirements file.

Read-only sources inspected:

- `reference/kukkiri`, exactly at the tag commit above.
- `F:\kukkiri\Lib\site-packages\kukkiri` (installed `__version__` is `0.19.8`).
  The selected core modules cited below match the tag after line-ending
  normalization; `__init__.py` differs in its version string (`0.19.8` installed,
  `0.0.0.dev0` in the source checkout).
- `F:\kukkiri\models`, metadata only. No model was opened, loaded, hashed, copied,
  or changed. No inference or tests were run.

REA tools became available in T3 after the client restart. Read-only installed
artifact inspections are recorded below; they did not launch Kukkiri or inspect
model payloads.

## Verified Kukkiri architecture

| Area | Finding | Source locations |
| --- | --- | --- |
| CLI / GUI boundary | Packaging defines `kukkiri` as `kukkiri.cli:main` and `kukkiri-gui` as `kukkiri.gui:main`. The Qt GUI constructs `python -m kukkiri restore ...` and starts it with `QProcess`; it parses child stdout for progress, suspends/resumes the process tree, and terminates/kills on cancel. The GUI and restore worker are separate processes. | `reference/kukkiri/pyproject.toml:35-39`; `kukkiri/__main__.py:1-3`; `kukkiri/gui.py:1950-2043,2044-2111,2113-2155,2259-2276` |
| Processing pipeline | CLI validates the model/device and weights, then builds `RemasterConfig`, probes input, selects frame storage, loads detector/restorer, detects/tracks spans, restores clip canvases, blends results, and writes every output frame through a video encoder before muxing. The common path overlaps producer/detection with restore/refine/blend/encode stages. | `kukkiri/cli.py:318-503,689-810`; `kukkiri/remaster.py:941-1030,1078-1123,1146-1255,1281-1324`; `kukkiri/streaming.py:378-540,556-675` |
| Detector and tracker | `CensorDetector` constructs an RF-DETR model from a checkpoint and yields boxes, score, class, and optional masks; batched fast inference and TensorRT are selectable. `_detect_loop` retains mosaic and face classes. `GappedTracker` merges regions, matches by IoU against predicted and last boxes, interpolates missed boxes, allows a default six-frame gap, and discards tracks shorter than two frames (except its confident single-frame case). Face tracks are recorded but not sent to the restoration span emitter. | `kukkiri/detector.py:51-135,247-343`; `kukkiri/remaster.py:440-502,588-690`; `kukkiri/tracker.py:134-180,183-267` |
| LTX routing and windows | In one-pass mode, a tracked span goes to LTX when its largest box side reaches `ltx_min_size × frame height`; smaller spans go to the primary `VideoRestorer`. Geometry uses 96-frame clips with a 12-frame seam; per-frame crop windows follow recent track boxes and are fitted to the model canvas. LTX uses a 512-pixel canvas. Memory-dependent staged mode runs detection, LTX, then primary restoration as separate passes; LTX clip outputs are temporary compressed files and then replayed during the primary pass. | `kukkiri/streaming.py:37-65,342-344,556-600`; `kukkiri/geometry.py:14-18,37-73`; `kukkiri/ltx.py:675-711,785-806`; `kukkiri/remaster.py:206-231,1157-1220`; `kukkiri/staged.py:42-138,141-177` |
| Probe, decode, encode, mux | `ffprobe` supplies stream dimensions, frame rate/count, durations, bitrate, sample aspect ratio, and rotation. Input is checked for GPU-readable container/codecs/pixel format; unsupported input can be normalized into a work-directory MP4. Decode uses NVDEC/PyNvVideoCodec when available or FFmpeg raw-frame pipes. NVENC is attempted first and FFmpeg CPU encoding is the fallback. `LiveMuxer` combines the newly encoded video with source audio and subtitles and finalizes MP4. The remaster sink writes each frame (including clean frames) to the encoder; mux `-c copy` copies that encoded intermediate video track. This path does not preserve clean source video packets as lossless passthrough spans. | `kukkiri/video_io.py:100-135,314-371,388-490,589-661`; `kukkiri/video_io_gpu.py:106-155,206-260,378-500`; `kukkiri/video_io_sw.py:41-80`; `kukkiri/remaster.py:986-1000,1078-1123`; `kukkiri/mux.py:126-165,229-250,312-355,400-456` |
| Multi-GPU split and resume | Explicit or automatic splitting creates scene-cut-aligned time ranges; split restore is NVIDIA-only and requires NVIDIA video libraries. A coordinator starts one child CLI `_parts` process per assigned GPU and joins completed encoded parts in order. A job lock prevents concurrent coordinators. Resume identity records source path, size, mtime, config, threshold, weights directory, Kukkiri version, and detector identity; completed parts are accepted when their JSON record exists and output byte size matches. Source identity is not a content hash. | `kukkiri/cli.py:826-859,1159-1162`; `kukkiri/split.py:13-67,149-195,240-287,328-376,379-460,469-560,592-696` |
| Weight layout and import | Default weights resolve under the user's cache or `KUKKIRI_WEIGHTS` / `KUKKIRI_WEIGHTS_ROOT`. Release tables describe detector, restorer, ONNX, optional restore detector, and LTX files; LTX v1.2 transformer/VAE/prompt are shared under `shared/ltx-2.5-22b-distilled`. `adopt` locates candidate assets, checks declared size and SHA-256, then moves or copies them. A safetensors detector can be converted to `.pth` alongside metadata; stale derived checkpoints/exports can be deleted when the source detector fingerprint changes. Custom folders accept one detector and at most one LoRA. | `kukkiri/weights.py:19-65,103-153,211-239,250-277,308-333,483-511,562-629`; `kukkiri/custom.py:21-39,151-190`; `kukkiri/detector.py:87-92,107-135`; `kukkiri/restorer.py:19-47` |
| Memory and temporary data | Limits are exposed as GPU memory, system RAM, and GPU-time caps. Frame stores bound resident frames by a byte budget/window and release consumed frames. LTX staging checks free disk and writes `.npz` clip artifacts, then removes them during replay. Normal work uses a locked `kukkiri_*` temp directory and removes it on success; startup sweeps abandoned work. Split parts and job metadata live next to the output and are retained on interruption for resume. | `kukkiri/limits.py:8-16,25-47,57-85,116-150`; `kukkiri/video_io_sw.py:41-62`; `kukkiri/video_io_gpu.py:278-350`; `kukkiri/staged.py:42-75,78-138,152-156`; `kukkiri/remaster.py:886-930,986-1000,1275-1308`; `kukkiri/split.py:70-132,328-376,469-483,654-677` |

### Installed model-directory metadata

`F:\kukkiri\models` has top-level `detectors`, `ltx-v1.2`, and `shared` folders.
The inspected model artifacts are:

| Relative path | Bytes |
| --- | ---: |
| `detectors/detector-v2/detector.pth` | 141,300,884 |
| `detectors/detector-v2/detector.safetensors` | 141,176,868 |
| `detectors/detector-v2/export_b32_fp16/det_b32_h16_trt11_sm89.engine` | 128,465,436 |
| `detectors/detector-v2/export_b32_fp16/rfdetr-seg-medium.h16.onnx` | 65,103,632 |
| `ltx-v1.2/detector.safetensors` | 141,176,868 |
| `ltx-v1.2/restorer.safetensors` | 39,085,084 |
| `ltx-v1.2/ltx-v1.2-lora.safetensors` | 1,308,756,368 |
| `shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors` | 13,364,075,432 |
| `shared/ltx-2.5-22b-distilled/ltx-vae.safetensors` | 1,452,269,922 |
| `shared/ltx-2.5-22b-distilled/ltx-prompt.safetensors` | 8,388,704 |

The two inspected detector JSON files identify `RFDETRSegMedium`, RF-DETR
`1.9.4`, resolution `384`. The LTX v1.2 folder also contains its detector JSON,
detector export, and SHA sidecar. `ltx-v1.2/inductor` contains generated compiler
cache artifacts. `weights.py` calls `select_detector()` at import and defaults to
detector `v2`; this rewrites the restore-detector artifacts to the shared
`detectors/detector-v2` folder. The three installed files there have sizes and
SHA-256 values matching the Kukkiri `RESTORE_DETECTORS["v2"]` table. No weight or
binary payload was decoded or otherwise inspected.

### License evidence for reusable Kukkiri models

The checked-out `v0.19.8` source contains conflicting model-level statements for
the detector bytes shared by Kiyo v4 and Kiyo LTX: `docs/weights.md` says Kiyo
weights use GPL-3.0-only with the NVIDIA exception, while `README.md` and
`docs/kiyo-ltx.md` say Kiyo LTX weights use the LTX-2.x Community License. The
SHA-256 pins show these models use identical detector bytes. `LICENSE-EXCEPTION.md`
grants broad additional permission to combine Kukkiri-owned model weights with
listed NVIDIA libraries, but that permission cannot resolve the conflicting
base-license statements. `NOTICE.md` separately identifies the upstream RF-DETR
library as Apache-2.0; this does not establish a license for Kukkiri's fine-tuned
detector artifacts. The local release tables in `kukkiri/weights.py` provide
artifact sizes and SHA-256 values used by Nirmal's read-only import checks, not
artifact-specific license provenance. Nirmal therefore keeps Kiyo v4, Kiyo LTX,
and fine-tuned RF-DETR artifact licenses unverified until artifact-scoped license
and provenance evidence is checked in.

Sources: `reference/kukkiri/docs/weights.md`,
`reference/kukkiri/docs/kiyo-ltx.md`,
`reference/kukkiri/LICENSE-EXCEPTION.md`,
`reference/kukkiri/NOTICE.md`, and
`reference/kukkiri/kukkiri/weights.py` at tag `v0.19.8`.

## Concrete gaps against Nirmal `main`

The master README states the product outcomes but leaves the architecture contract
open. Kukkiri findings are references, not Nirmal implementation evidence.

| Nirmal requirement / status | Verified gap to close in Nirmal Stage 0 |
| --- | --- |
| Local-first Windows desktop restoration is required; Nirmal itself is not implemented. | Define UI-to-worker process ownership, IPC/progress schema, pause/cancel/exit behavior, and worker environment. Kukkiri's Qt `QProcess` boundary is one existing design, not a Nirmal decision. |
| Temporal reconstruction is named, with no algorithm or data contract. | Specify detector outputs, tracking/gap policy, span generation, temporal windows/overlap, blend behavior, and how reconstruction errors map to output frames. |
| Lossless passthrough of clean spans is explicit. | Define packet/time-base/keyframe boundaries and audio/subtitle synchronization for passthrough. Kukkiri's audited path re-encodes all emitted frames, so its mux does not meet this Nirmal requirement. |
| GPU-assisted processing is explicit; GPU vendors, multi-GPU use, fallback, and resume are unspecified. | Set the supported backend matrix, device selection and concurrency policy, memory fallback, and durable resume/invalidation guarantees. Kukkiri splitting is NVIDIA-only and uses metadata identity rather than source-content identity. |
| Weights and temporary outputs must stay out of version control. | Specify model version/layout, accepted formats, import/adoption rules, integrity checks, derived cache ownership, and how updates avoid unexpected mutation. Also specify temp placement, disk budgeting, cleanup, and resumability. |
| Runtime, desktop studio, tests, benchmarks, and packaging are planned. | No implementation or test/benchmark evidence exists in the master scaffold; Stage 0 should turn the above open points into explicit contracts before later build stages. |

## REA installed-artifact inspection

REA was available in T3 after the client restart. The following were static inspections of `F:\kukkiri`; the app was not launched and no target files were changed.

| Operation | Target | Observed result | REA evidence |
| --- | --- | --- | --- |
| `inspect_desktop_application` | `F:\kukkiri` | Examined 24,410 entries, probed 72 files / 3,722,612 bytes, and reported one inferred native candidate based on Python executables plus one inferred Microsoft Visual C++ runtime marker. Coverage is still `partial` with `max_entries=100000`; unknown areas remain unknown. Snapshot identity covers examined metadata and read ranges, not every file byte. | `ev_fead205e6f8077e79bdefa01c571023336cc94bfc40de3e7f263df659805df28` |
| `inspect_pe_imports` | `F:\kukkiri\python.exe` | Complete PE import-directory coverage: PE32+ AMD64, 8 DLLs and 44 imports, including `python312.dll`, `VCRUNTIME140.dll`, UCRT API sets, and `KERNEL32.dll`; no delay-load imports. Static imports do not establish what is loaded or reachable at runtime. | `ev_1242b68ceee7554ecdda176fe1434ba8c728d430d6e7a2b8f240b583d2fc478d` |
| `inspect_pe_resources` | `F:\kukkiri\python.exe` | Complete resource-directory coverage: 15 resources, 4 resource types, English (1033), and one icon-group candidate. Icon relationships do not establish what the shell or app loads. | `ev_274a30aadda0bec151359b547cc0e14a2aa69216d07df38c4a13d70aeb8ad6ce` |
| `inspect_artifact` | `F:\kukkiri\Lib\site-packages\kukkiri` | Complete package-directory inventory: 88 occurrences (86 files, 2 directories), no integrity contradictions. The inventory includes installed `.py` and Python 3.12 `.pyc` files; it establishes file layout and content hashes, not execution. | `ev_5053bd20104d7c9196201a5753a53c2463172d092b566ea7ae6cb3959501279c` |
| `inspect_python_pyc` | Installed `__main__`, `cli`, `staged`, `restorer`, `mux`, `ltx`, `video_io_gpu`, and `gui` bytecode under `F:\kukkiri\Lib\site-packages\kukkiri\__pycache__` | All eight headers report CPython 3.12 magic `3531` and complete nested-code-object coverage. Object counts: 1, 68, 24, 15, 43, 81, 38, and 193 respectively. REA retains bytecode only as lengths and SHA-256; it does not disassemble or recover source. | `ev_85d0fb6ea5053c423a2edc6ea6b885b424556652b91f748d79316c505f59f518`, `ev_7146d444e3299b54e5df314b1cd3365a62fdcf55791a1a0788f627554b3e3909`, `ev_54c9b4e132c0dfa0e536a9ec706a807fe4c1d28c56e164754592bc3b6bcaee9a`, `ev_afda84b851652abbb29e865e62fc9c2ffaea2e7acce7b1326f4aeabaa4b6cbee`, `ev_b225fc08aec7d32df63b2e9876e9984c8a8d11aa0c051951dd97beb265d5dd4f`, `ev_5510cee926984774c849b539129ceeb974e766fbc8bb27f99c15ebca134e2ac2`, `ev_82f6ba770f6a679590439a1d1930f17e4e3a90c19d5d08fff54ab4760989ea33`, `ev_969313190dbe90d22b1029628490dda22a6f35807697ac32022c715be6b67` |

The REA observations corroborate that the installed package is a Python 3.12 layout and identify its native launcher/runtime artifacts. The architecture and IPC findings above remain based on the inspected Python source, because these REA operations did not capture a running app or its process activity. The installed Python package source matches the tagged source after line-ending normalization, except for the `__version__` marker noted above.
