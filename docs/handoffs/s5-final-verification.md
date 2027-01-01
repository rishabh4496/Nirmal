# Stage 5 Final Verification Handoff (`s5-gpu-and-perceptual-proof`)

- **Sub-Agent:** `SA-12-AG2B`
- **Branch:** `t3/sa-12-ag2b-stage-5-gpu-residency-instant` (base `4ad0a63de0ae07779bdf85e07652ad827ae9cdb4`)
- **Missing Weights Policy:** `SYNTHETIC_TENSOR_CONTRACT_PASS_AND_FLAG` (per `docs/GATE_THRESHOLDS.json`)
- **Owned Files:**
  - `nirmal-core/tests/test_stage5_gpu_and_perceptual_proof.py`
  - `docs/handoffs/s5-final-verification.md`
- **GPU Lock:** `docs/.gpu_bench.lock` acquired prior to GPU/VRAM runs and deleted before commit.
- **External Temp Scratch:** `$env:TEMP\nirmal-stage5-proof-20d96eee1fe0` deleted after all runs.

> **Truthfulness Notice:** Multi-GB production checkpoints (`Kukkiri/LTX-2`, `Kiyo v4`, `Restormer`, `CodeFormer`, `FlashVSR+`, `SeedVR2`, `YuNet` ONNX) are not downloaded in this checkout. No fake production weights were claimed. Restoration/preview specialist passes in Test 2 and Test 3 used explicitly labeled **real CUDA PyTorch synthetic tensor contract operators** (`SYNTHETIC_TENSOR_CONTRACT_PASS_AND_FLAG`) executing on `cuda:0`.

---

## 1. Host Environment

- **OS:** `Windows-11-10.0.26300-SP0`
- **Python CUDA venv:** `F:\Nirmal\.venv\Scripts\python.exe` (`Python 3.12.16`, `torch 2.14.0+cu130`, `av 19.1.0`, `numpy 2.5.5`, `pytest 9.2.0`)
- **GPU:** `NVIDIA GeForce RTX 4070` (`12282.0 MiB` VRAM, driver `621.47`, `WDDM`, `vram_tier: TIER_12GB_RTX4070`)
- **Acceleration Ladder Active Rung:** `RUNG_2_TORCH_COMPILE_OR_ORT_CUDA` (`pynv_codec_available: true`, `ort_cuda_available: false`, `trt_rtx_available: false`)
- **FFmpeg / FFprobe:** `D:\ffmpeg\bin\ffmpeg.exe`, `D:\ffmpeg\bin\ffprobe.exe` (`2026-05-13-git-a327bc0561-full_build-www.gyan.dev`)

---

## 2. Deliverable 1 — Headless Core & Media Plumbing (`scripts/verify_nirmal.py`)

Command:
```powershell
F:\Nirmal\.venv\Scripts\python.exe scripts/verify_nirmal.py `
  --core-python F:\Nirmal\.venv\Scripts\python.exe `
  --ffmpeg D:\ffmpeg\bin\ffmpeg.exe `
  --ffprobe D:\ffmpeg\bin\ffprobe.exe `
  --output-dir C:\Users\rishr\AppData\Local\Temp\nirmal-stage5-proof-20d96eee1fe0\verify `
  --json
```

- **Exit Code:** `3` (`overall: "BLOCKED"`, expected while multi-GB production weights are absent)
- **Gate Results:**
  - `media_fixture_plumbing`: **`PASS`** — synthetic 240-frame, 10.0 s, 24 fps, 32x24 BT.709 `yuv420p` + mono 48 kHz AAC fixture; frame count, A/V durations (`10.0s` / `10.0s`), and color tags accepted by core.
  - `media_passthrough_output`: **`PASS`** — stream-copy MKV matches source across frames, durations, A/V sync, and color metadata.
  - `backend_http`: **`PASS`** — real loopback server (`port: 4857`, `session_id: 887a45cd-cce2-422f-8553-c959c1b66668`, `core_version: 1.6.0`), `v1_health` & `v2_health` (`http_ready: true`, `processing_workers_ready: false`), bearer auth enforced, clean shutdown (`shutdown_http_status: 202`, `exit_code: 0`, `forced_kill: false`, `children_before_shutdown: [38872]`, `children_alive_after_shutdown: []`).
  - `processing_readiness`: **`BLOCKED`** — health honestly reports `processing_workers_ready: false`, `verified_local_model_ids: []`, `v2_available_engine_count: 0`, submit probe refused with HTTP `503` `workers_not_ready`.
  - `production_e2e`: **`NOT_RUN`** — no real production model inference ran.

---

## 3. Deliverable 2 — Benchmark CLI Contract (`benchmarks/run_benchmark.py`)

Commands:
```powershell
F:\Nirmal\.venv\Scripts\python.exe benchmarks/run_benchmark.py plan --dry-run --out <tmp>\benchmark-plan.json --force
F:\Nirmal\.venv\Scripts\python.exe benchmarks/run_benchmark.py validate <tmp>\benchmark-plan.json
```

- `plan --dry-run`: **Exit Code `0`** — emitted `document_type: "nirmal-benchmark-plan"`, `records: 11`, `statuses: ["not_run"]`.
- `validate`: **Exit Code `0`** — `valid: true`, `validation: "strict-python-schema"`, `records: 11`.

---

## 4. Deliverable 3 — RTX 4070 CUDA Residency, Instant Frame WS, Smart GOP & Perceptual Proof Suite

Command:
```powershell
$env:PATH = "D:\ffmpeg\bin;$env:PATH"
$env:PYTHONPATH = "$PWD\nirmal-core;$PWD"
$env:NIRMAL_PROOF_FFMPEG = "D:\ffmpeg\bin\ffmpeg.exe"
$env:NIRMAL_PROOF_FFPROBE = "D:\ffmpeg\bin\ffprobe.exe"
F:\Nirmal\.venv\Scripts\python.exe -m pytest nirmal-core/tests/test_stage5_gpu_and_perceptual_proof.py -s -v --basetemp="<tmp>\pytest-tmp-3"
```

- **Exit Code:** `0` (`3 passed, 1 warning in 12.16s`)

### Test 1 — `test_stage5_gpu_ladder_vram_residency_and_tier_constraints` (`PASSED`)
- `active_rung`: `RUNG_2_TORCH_COMPILE_OR_ORT_CUDA` (at/above `RUNG_3_PYTORCH_CUDA_FP16`, `diagnostic_cpu_active: false`)
- `enforce_gpu_rung_or_raise("RUNG_4_DIAGNOSTIC_CPU", allow_diagnostic_cpu_fallback=False)`: raised `GpuRungError` (zero silent CPU fallback)
- `vram_tier`: `TIER_12GB_RTX4070` (`12282.0 MiB` total, `6978.0 MiB` free during run)
- `baseline_cuda_bytes`: `0`
- `peak_cuda_bytes`: **`49,532,416`** (~47.24 MiB) during CUDA mosaic scanner (`mosaic_candidates_gpu: 6`) + FFT + `composite_crop_into_frame_torch` 2D raised-cosine feather
- `after_cleanup_cuda_bytes`: **`0`** (explicit inter-stage cleanup released 100% of temporary allocations)
- `TIER_6GB_RTX3060` profile (`scheduler/resources.py`): `cap_bytes = 5,798,205,849` (5.40 GiB <= 6 GiB), `usable_bytes = 4,939,212,389`, `low_vram = true`, `resident_model_limit = 1`

### Test 2 — `test_stage5_ground_truth_scanner_coverage_and_instant_frame_ws` (`PASSED`)
- Ground truth: 24-frame `640x360` @ 24 fps BT.601 MP4 + stereo 48 kHz AAC audio (`scripts.proof.make_ground_truth.generate`) + `640x360` degraded still `.png`.
- `scan_video()` coverage modes (CUDA `MultiPatternScanner(use_gpu=True, require_gpu=True)` with no-op face router skipping absent YuNet ONNX):
  - `auto_spans`: `2` spans (`["localized_blur", "mosaic_ltx"]`)
  - `manual_brush` (`bbox_track`): span range `[4, 11]`
  - `full_frame`: `24` full-frame ROIs
- `/api/v2/preview/ws` binary transport (`[uint32_be json_len][JSON header][image bytes]`):
  - Unauthenticated WS closed with `1008`
  - Monotonic `request_seq` cancellation: stale `request_seq=1` returned `preview.cancelled` (`cancelled: true`)
  - Video clip (native ring buffer): Tier 1 **`819.89 ms`** (`wall: 927.20 ms`, `window: 3`), Tier 2 **`563.40 ms`** (`wall: 1490.80 ms` cumulative, `window: 9`), `gpu_rung: RUNG_2_TORCH_COMPILE_OR_ORT_CUDA`
  - Still `.png`: Tier 1 **`587.11 ms`** (`window: 1`), Tier 2 **`652.13 ms`** (`window: 1`)

### Test 3 — `test_stage5_perceptual_metrics_smart_gop_and_non_destructive_verified_mux` (`PASSED`)
- Synthetic CUDA tensor restoration (`SYNTHETIC_TENSOR_CONTRACT_PASS_AND_FLAG`) blended via `pad_and_snap_crop_rect` + `composite_crop_into_frame_torch` (2D raised-cosine feather on `cuda:0`) across GOP 0 (`frames 0..11`):
  - **Mosaic Lattice Energy (`measure_block_lattice_energy`):** `94.65` -> **`1.9338`** (**`97.96%` reduction**)
  - **Blur Sharpness (`measure_blur_sharpness`):** `0.7269` -> **`40.4852`** (**`55.70x` gain**)
  - **Outside Padded ROI Fidelity (`check_non_roi_exact`):** **`exact: true`** (0 max abs diff)
- **Smart GOP Splice (`muxer/smart_splice.py`):**
  - On closed-GOP MKV with unprimed stereo 48 kHz `pcm_s16le` audio: `eligible: true`, `ok: true`, `packet_copied_frame_count: 12`, `reencoded_frame_count: 12`, `clean_passthrough_packet_copied: true`, audio duration **`1.002s`** (vs source `1.0s`, drift `0.002s < 0.05s`).
  - On closed-GOP MP4 with FFmpeg AAC audio: `eligible: true`, `ok: false`, rejected safely with `['audio_timeline_mismatch']` (see Open Adjustments below).
- **Non-Destructive Verification Gate (`muxer/verified.py`):**
  - Conservative failing Stage 3 verifier (`VerificationStatus.FAIL`, `residual_fraction=0.95`) passed to `assemble_verified_output(..., strict_auto_revert=False)`:
  - `ok: true`, `verification_policy: "telemetry_only"`, `strict_auto_revert: false`, `replaced_frame_count: 12`
  - Output frame 0 mosaic lattice energy: `100.0` (source) -> **`1.765`** (output — **NOT silently reverted**)
  - `ffprobe` verified: `24` frames (`source: 24`), `24/1` FPS, audio duration `1.0s` (`source: 1.0s`), color tags preserved (`color_space=smpte170m`, `color_primaries=smpte170m`, `color_transfer=smpte170m`, `color_range=tv`).

---

## 5. Open Adjustments / Follow-Ups Flagged Transparently

1. **Missing Local Production Weights (`SYNTHETIC_TENSOR_CONTRACT_PASS_AND_FLAG`):** Production neural checkpoints (`Kukkiri/LTX-2`, `Kiyo v4`, `Restormer`, `CodeFormer`, `FlashVSR+`, `SeedVR2`, `YuNet` ONNX) are absent in this checkout. `verify_nirmal.py` `processing_readiness` remains `BLOCKED` and `production_e2e` remains `NOT_RUN` until real weights are provisioned.
2. **Optional GPU Runtimes in Venv:** `F:\Nirmal\.venv` has `torch 2.14.0+cu130` and `PyNvVideoCodec 3.0.0` (`RUNG_2_TORCH_COMPILE_OR_ORT_CUDA`), while `onnxruntime-gpu` and `tensorrt_rtx` are not installed (`ort_cuda_available: false`, `trt_rtx_available: false`). Installing them is required to reach `RUNG_1_TENSORRT_RTX` and activate `YuNetFaceRouter` on CUDA.
3. **Instant Frame Tier 1 Cold Latency vs. `GATE_THRESHOLDS.json` Target (`220 ms`):** Cold Tier 1 execution in Test 2 measured `819.89 ms` (video) and `587.11 ms` (still) including PyAV decode, uncompiled eager CUDA FFT/conv2d operators, and WebP encode. Compiled/warmed specialist models on `RUNG_1_TENSORRT_RTX` are required to benchmark the `220 ms` steady-state interactive target.
4. **`smart_splice.py` AAC Priming Edit-List Handling:** FFmpeg-encoded MP4 AAC emits a standard negative priming packet (`pts=-1024, dts=-1024, duration=1024` at `1/48000` timebase). `execute_smart_gop_splice` currently fails its strict `source_audio_timing != output_audio_timing` check with `('audio_timeline_mismatch',)` on such MP4s (even when `-avoid_negative_ts make_zero` is supplied) and safely falls back to `frame_mux`. Adjusting `smart_splice.py` to preserve MP4 edit-list (`elst`) priming offsets or normalize matching AAC priming packets is outside this task's owned file boundary and recommended as a targeted follow-up.
5. **Pre-existing Deprecation Warning:** `fastapi.testclient` emitted `StarletteDeprecationWarning` recommending `httpx2`.
