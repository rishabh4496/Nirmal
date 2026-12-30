# Nirmal v1.0.0 — Hardware Benchmark & Verification Report

Date: 2026-12-30  
Host: Windows 11 x64 · NVIDIA GeForce RTX 4070 (12,282 MiB VRAM, driver `621.47`) · Python `3.12.10` · PyTorch `2.14.0+cu130` (CUDA 13.0) · TensorRT `11.5.0.63` · Spandrel `0.4.2` · `faster-whisper 1.2.1` (`2ce7f9d7`) + `ctranslate2 4.9.5` · PyAV `19.1.0` · FFmpeg `2026-05-13`

---

## 1. Real Measured RTX 4070 GPU & Media Runs

All measurements below were executed live on this RTX 4070 Windows 11 workstation with real verified model checkpoints (zero mocked inference).

### A. Stage 1 — `RF-DETR Seg Medium` CUDA + MPEG-TS `.ts` 0-Frame Safety
- **Weights:** `F:\kukkiri\models\ltx-v1.2\detector.safetensors` (141,176,868 B, SHA-256 `43a37ca6...` verified read-only)
- **Model Load Time (CUDA):** `2.313 s` (`384×384`, classes `['mosaic', 'genital', 'face_mosaic']`)
- **Input:** 3-second H.264 + AAC MPEG-TS (`.ts`, `320×180`, 24 fps)
- **Timeline Probe:** `pyav` packet-timestamp fallback (`frame_count=72`, zero frame drift)
- **Scan Throughput:** `1.745 s` wall time -> **41.26 FPS** (`coarse_stride=6`)

### B. Stage 1 — 70%-Clean Sparse Video Smart-Skip Speedup (120 frames, `640×360` @ 24 fps)
- **Every-Frame Scan (`coarse_stride=1`, RF-DETR CUDA):** `4.494 s`
- **Coarse-to-Fine Scout (`coarse_stride=6`, RF-DETR CUDA):** `0.836 s`
- **Measured Scan Time Reduction:** **81.4% faster** (`5.38×` speedup)
- **Continuous Span Grouping:** 1 unbroken active span `mosaic_ltx [0..32]` (33 frames) + 1 zero-AI skip span `clean_passthrough [33..119]` (87 frames = **72.5% clean passthrough**)

### C. Stage 2 — Verified 4× Spandrel CUDA Upscaling (`128×96 → 512×384`, 12 RGB frames)

| Model ID | Artifact (`.safetensors`, SHA-256 Verified) | Architecture | Elapsed | Measured FPS | Peak Allocated VRAM |
| --- | --- | --- | --- | --- | --- |
| `fast.span` | `4xNomosUni_span_multijpg.safetensors` (`CC-BY-4.0`) | `SPAN` | `0.766 s` | **15.66 FPS** | **65.7 MB** |
| `fast.realplksr` | `4x_webphoto_realplksr.safetensors` (`Apache-2.0`) | `PLKSR` | `0.839 s` | **14.30 FPS** | **64.6 MB** |
| `fast.realesrgan-x4plus` | `RealESRGAN_x4plus.safetensors` (`BSD-3-Clause`) | `ESRGAN` | `1.354 s` | **8.86 FPS** | **170.7 MB** |

*(All 3 models fit well within the RTX 3060 6 GB VRAM budget and release CUDA allocations cleanly via `torch.cuda.empty_cache()` between stages.)*

### D. Stage 2 — Local Subtitles (`faster-whisper-small`, MIT) + Lossless MKV Mux
- **Checkpoint:** `nirmal-core/models/subtitles/faster-whisper-small` (all 5 files SHA-256 verified against `Systran/faster-whisper-small@536b0662`)
- **Input:** 5-second H.264 + AAC English speech clip (`speech_clip.mp4`)
- **Result:** `status="generated"`, detected language `en` (`probability=0.996`), `translated_to_english=False`, valid timed SRT (`00:00:00,000 --> 00:00:04,960`)
- **Subtitle Mux:** `speech_clip_subbed.mkv` (`source_video_codec=h264`, `generated_subtitle_codec=subrip`, **`video_reencoded=False`**)

### E. Stage 2 — Generative LTX-2.5 Restoration (`kiyo-ltx-v1.2`, Isolated Worker)
- **Weights:** Read-only `F:\kukkiri\models\ltx-v1.2` + `shared\ltx-2.5-22b-distilled` (11/11 SHA-256 pins verified)
- **Input Tensor:** `(9, 128, 128, 3)` `uint8` RGB via isolated `LtxWorkerClient` subprocess boundary
- **Output:** Validated `(9, 128, 128, 3)` `uint8` RGB, `mean_abs_diff=53.66`, `elapsed_seconds=177.875 s` (uncompiled cold load + full 22B transformer diffusion), clean subprocess teardown and temp directory cleanup.

### F. Live End-to-End Verification Runner (`scripts/verify_e2e_v1.py`, integrated `v1.0.0`)
- **Command:** `F:\Nirmal\.venv\Scripts\python.exe scripts/verify_e2e_v1.py --output-json temp/verify_e2e_v1_final.json` (exit `0`)
- **Result:** `overall=PASSED`, **4/4 active checks PASSED**, `0 failed`, `1 skipped` (opt-in `--include-ltx`), `elapsed=12.115 s`, `peak_vram_mb=183.29`:
  - `subtitles_mkv_mux`: **PASSED** (`3.054 s`, `peak_vram_mb=0.0`, `video_reencoded=False`)
  - `spandrel_cuda_upscale`: **PASSED** (`3.265 s`, avg `29.15 FPS`, `peak_vram_mb=162.6`, released to `0.0 MB` between models)
  - `rfdetr_mpegts_smart_skip`: **PASSED** (`4.743 s`, `73.19 FPS`, `pyav` `.ts` timeline + smart-skip speedup)
  - `prior_demosaic_escalation`: **PASSED** (`0.013 s`, `0` outside-ROI pixels modified, exact Stage 3 escalation chain)

### G. Live Authenticated HTTP API v2 Combined Job (`upscale_only_and_subtitle`, `v1.0.0`)
- **Server:** `python -m nirmal.api.server --host 127.0.0.1 --port 0 --protocol-version 2` (`core_version="1.0.0"`)
- **Health latency (zero-VRAM cached readiness probe):** `137.27 ms` cold, **`3.71 ms` cached** (`processing_workers_ready=true`, `available_engine_count=3`)
- **Model Hub (`/api/v1/models/hub`):** `19` catalog entries; `4` immediately ready (`fast.span`, `fast.realplksr`, `fast.realesrgan-x4plus`, `faster-whisper-small`)
- **Live Job (`POST /api/v2/batches`, `mode="upscale_only_and_subtitle"`):** completed cleanly on RTX 4070 -> `ffprobe` verified `512×384 (h264)` + `aac` audio + `subrip` subtitle stream; clean server shutdown (`exit_code=0`).

---

## 2. Automated Verification Suites (`v1.0.0` Final Release Gate)

| Suite | Exact Command | Exit | Result |
| --- | --- | ---: | --- |
| Full Python (`nirmal-core` + `tests` + `benchmarks/tests`) | `F:\Nirmal\.venv\Scripts\python.exe -m pytest nirmal-core/tests tests benchmarks/tests -q` | `0` | **1,116 passed, 0 failed**, 8 skipped (`70.00 s`) |
| `nirmal-studio` TypeScript + Tests + Vite Build (`1.0.0`) | `npm run typecheck; npm test; npm run build` | `0` | **93 passed, 0 failed** (19 suites), `499` modules built in `186–218 ms` |
| `nirmal-studio/src-tauri` Rust (`1.0.0`) | `cargo test --locked --lib; cargo check --locked` | `0` | **23 passed, 0 failed** (`3.29 s`, zero PowerShell calls) |
| Windows Packaged-Core Bootstrap Smoke (`1.0.0`) | `powershell -NoProfile -ExecutionPolicy Bypass -File packaging\test_windows_packaged_core.ps1` | `0` | **15/15 passed**, `87` staged files validated, `nirmal-core 1.0.0` |
| Windows Release Packaging (`1.0.0`) | `powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build_windows_check.ps1 -CreateCoreZip -TauriMode installers -Bundles nsis,msi -AllowBundlerDownload` | `0` | NSIS `.exe` (`2.59 MiB`), MSI `.msi` (`3.69 MiB`), portable `.zip` (`551 KiB`) — all asset-validated |

---

## 3. Verified Windows `v1.0.0` Release Assets (Unsigned `--no-sign`)

| Artifact | Size (Bytes) | SHA-256 |
| --- | ---: | --- |
| `Nirmal Studio_1.0.0_x64-setup.exe` | `2,718,896` | `08d410a6824a6a9b04d4e4fab9c7ae577402e44d7398191b0850cda92e1fd45e` |
| `Nirmal Studio_1.0.0_x64_en-US.msi` | `3,866,624` | `5c536a276e5a0fde92f52da4d2c930302f31522faf1f975cd17e380eb8c6eb28` |
| `nirmal-core-portable-1.0.0.zip` | `564,556` | `64d8433b52e026d138b095c36f759b4b7025d814104dea9648b6650b4f2323d0` |
| `scripts/bootstrap_cuda_env.ps1` | — | `a72b7be2ced44d2f5bdca98bc30789541a34906bdc1c177b66b9dd16596405c9` |

---

## 3. Scope Notes & Remaining Host-Specific Measurements

- **RTX 3060 6 GB hardware profile:** Memory caps, INT8 block-streaming offload, tiled VAE, and `low_ram` paths are implemented and unit-tested; direct physical measurement on an RTX 3060 6 GB GPU and dual-GPU workstation requires that physical hardware.
- **Head-to-head Kukkiri 0.19.8 full-clip comparison:** Individual Nirmal stages (RF-DETR CUDA scan, sparse-skip speedup, Spandrel 4× upscalers, Whisper subtitles, and LTX-2.5 restoration) are measured above; a paired full-length annotated user-media comparison against Kukkiri GUI remains user-runnable via `benchmarks/run_benchmark.py`.
