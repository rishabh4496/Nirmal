# Nirmal — Local GPU Video Restoration, 4× Upscaling & Temporal Reconstruction Suite

**Nirmal** is a self-hosted, 100% offline-capable Windows 11 desktop workstation combining **Nirmal Studio** (Tauri v2 Rust + React 19 + TypeScript + Three.js + Framer Motion, styled with **Material Design 3 Expressive** Light & Dark themes) and **Nirmal Core** (FastAPI + WebSocket + SQLite durable job engine + PyTorch CUDA 13 / TensorRT / Spandrel / Faster-Whisper).

> See [INSTALL.md](INSTALL.md) for the complete Windows 11 installer, portable, and CUDA 13 bootstrap walkthrough.

---

## Key Capabilities

### 1. Four-Stage Deterministic, Crash-Resumable Video Pipeline
- **Stage 1 — Continuous Mosaic & Prior-Demosaic Span Finder:** `ffprobe` + PyAV lossless timestamp indexing (safe for `.ts` MPEG-TS streams reporting `0 frames` and VFR), `RF-DETR Seg Medium` CUDA/TensorRT block-mosaic detection, zero-training Laplacian/FFT high-frequency collapse detection for already-demosaiced blurry regions, shot-boundary clamping, continuous gap-bridging (`18` frames default), and Kalman/EMA ROI smoothing persisted to SQLite.
- **Stage 2 — Multi-Model Generative Reconstruction, Rescue & 4× Upscaling:**
  - **Zero-AI Clean Skip:** `CLEAN_PASSTHROUGH` spans bypass AI inference completely (`0%` compute).
  - **Generative LTX-2.5 Restoration (`kiyo-ltx-v1.2`, `open-jasna-ltx`, `ltx-2.5-ic-loras`):** Overlapping temporal windows with cosine-feathered blending, **8-frame tail reflect-padding & trimming**, feathered seam compositing, custom `.safetensors` LoRA stacking, RTX 4070 12 GB FP8 + TeaCache, and RTX 3060 6 GB INT8 block-streaming + tiled VAE profiles.
  - **Photorealistic Prior-Demosaic Rescue:** Three selectable modes (`Auto-Guided Re-Anchor + LTX`, `Direct Diffusion Refine` via `SeedVR2-3B` / IC-LoRAs, and `Max-Photorealism 2-Stage`).
  - **Verified 4× GPU Upscaling (Spandrel CUDA):** `Real-ESRGAN x4plus`, `4xNomosUni SPAN`, and `4x WebPhoto RealPLKSR` (all cryptographically pinned `.safetensors`), plus `FlashVSR+` (Windows PyTorch SDPA generic profile, mod-128 tiles).
  - **Local Multilingual Subtitles (`faster-whisper-small`):** Automatic language detection, English transcription/translation, skip-if-embedded-subtitles-exist, and lossless subtitle muxing without video re-encoding.
- **Stage 3 — Calibrated Verification Gate & Auto-Escalation Loop:** Residual RF-DETR block check, anti-repeat sharpness gain ratio (Laplacian/Sobel), temporal seam continuity check, and bounded automatic retry escalation (`max_retries=2`).
- **Stage 4 — Lossless GOP Stream-Copy & Resilient Muxing:** Exact PTS verification, bit-exact audio/chapter preservation, automatic `.ts`/VFR safe assembly fallback, and atomic candidate publication.

### 2. All 7 Unified API v2 Processing Modes
1. `restore_only`
2. `upscale_only`
3. `subtitle_only`
4. `restore_only_and_subtitle`
5. `upscale_only_and_subtitle`
6. `restore_then_upscale`
7. `restore_then_upscale_and_subtitle`

### 3. Material Design 3 Expressive 2027 3D Desktop Workstation (`Nirmal Studio`)
- **Material 3 Navigation Rail + Expressive Animations:** Floating glassmorphic rail with spring-morphed active pill (`layoutId`), Framer Motion tab transitions, Android expanding-ripple buttons (`MaterialRippleButton`), and cursor-tracking 3D depth-tilt cards with specular spotlight & neon border sheen (`FxSurface3D`).
- **Instant `☀ Light` / `🌙 Dark` Mode + 4 Accessibility Themes:** Material You Daylight (`paper`), Material 3 Obsidian Dark (`mineral`), Stealth Slate (`slate`), and High Contrast (`high-contrast`) with 85%–135% display scaling.
- **Zero-GPU Overhead Controls (`3D Hover FX`, `Lite Mode`, & `Auto GPU Saver`):** One-click **Lite Mode** strips all WebGL, glass blur, and animations into a crisp flat basic UI. **Auto GPU Saver** automatically disposes Three.js WebGL contexts (including the 3D Pipeline Visualizer's 54 energy particles and dual emissive rings) the instant CUDA processing begins.
- **Pro NLE Tools:** Quick Processing Deck, 4-mode Before/After Preview (`Split Wipe`, `Side-by-Side`, `Original Only`, `Restored Only`) with manual ROI box painting, Continuous Span Heatmap Timeline, Dual-Sync Start/End/Duration Time Picker + 5-second preview, 6-Category Advanced Settings Studio, and searchable 11-Model Hub with 1-click read-only Kukkiri import and Custom LoRA Stacker.
- **First-Run Model Setup:** After the managed runtime is installed, choose model weights to download from pinned official sources or import from an existing Kukkiri folder. The installer shows per-model and overall progress bars, active/queued counts, bytes, observed transfer rate, and ETA when calculable. Downloads support cancellation/resume and verify file size and SHA-256 before activation. Catalog entries without complete pins remain disabled and link to their upstream page.
- **Zero-PowerShell Native Rust Shell:** Uses native `rfd` file/folder dialogs, native Rust staged-core bootstrap via `uv` directly, and a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) for guaranteed child-tree cleanup and VRAM release on exit.

---

## Integrated Open-Weight Models (All Free for Local Non-Commercial Use)

| Model ID | Category | License | Status / Notes |
| --- | --- | --- | --- |
| `kiyo-ltx-v1.2` | Generative LTX Restore | `LTX-2.x Community (Non-Commercial)` + `GPL-3.0-only` | Default; pinned in-app download or read-only Kukkiri import; requires non-commercial terms acknowledgement |
| `rfdetr-seg-medium` | Mosaic Detector / Verifier | `GPL-3.0-only` (+ NVIDIA Exception) / `Apache-2.0` base | Pinned in-app download; Stage 1 CUDA/TRT block detector & Stage 3 residual verifier |
| `kiyo-v4` | Fast Classic Restore | `GPL-3.0-only` (+ NVIDIA Exception) / `Apache-2.0` base | Pinned in-app download; BasicVSR++ fast restoration |
| `fast.realesrgan-x4plus` | 4× AI Upscaler | `BSD-3-Clause` | Pinned `.safetensors` (`Comfy-Org/Real-ESRGAN`), CUDA verified |
| `fast.span` | 4× Ultra-Fast Upscaler | `CC-BY-4.0` / `Apache-2.0` | Pinned `.safetensors` (`Phips/4xNomosUni_span_multijpg`), 4.3 MB, 6 GB safe |
| `fast.realplksr` | 4× Texture Upscaler | `Apache-2.0` | Pinned `.safetensors` (`xocialize/4x_webphoto_realplksr`), CUDA verified |
| `faster-whisper-small` | Subtitles & Translation | `MIT` | Pinned CTranslate2 (`Systran/faster-whisper-small`), lossless MKV mux verified |
| `open-jasna-ltx` | Alternate Generative LTX | `LTX-2.x Community (Non-Commercial)` | Official source linked; download disabled until exact checkpoint size and SHA-256 are verified |
| `seedvr2-3b` | One-Step Diffusion Rescue | `Apache-2.0` | Pinned weight download; Windows runtime is still marked unavailable |
| `flashvsr-plus` | Streaming Diffusion VSR | `Apache-2.0` | Pinned weight download; Windows runtime is still marked unavailable |
| `ltx-2.5-ic-loras` | Official IC-LoRAs | `LTX-2.x Community (Non-Commercial)` | Official gated source linked; download requires a verified artifact pin and Hugging Face access token |

---

## Verified RTX 4070 Measurements

See [docs/benchmark_report.md](docs/benchmark_report.md) for exact commands, hardware details, and scope notes:
- **Stage 1 `RF-DETR Seg Medium` CUDA + MPEG-TS `.ts` scan:** Loaded in `2.313s`; 72-frame `.ts` scanned via PyAV fallback at **41.26 FPS**.
- **Stage 1 Sparse 70%-Clean Smart-Skip Scan (120 frames, 640×360):** Stride-1 `4.494s` vs Stride-6 `0.836s` (**81.4% scan time reduction**, **72.5% zero-AI clean passthrough**).
- **Stage 2 Spandrel 4× CUDA Upscaling (`128×96 → 512×384`):** `fast.span` **15.66 FPS** (`65.7 MB` peak VRAM), `fast.realplksr` **14.30 FPS** (`64.6 MB` peak VRAM), `fast.realesrgan-x4plus` **8.86 FPS** (`170.7 MB` peak VRAM).
- **Stage 2 Subtitles (`faster-whisper-small`):** Real English speech transcribed (`en`, `0.996` confidence) and losslessly muxed into `.mkv` (`reencoded=False`).
- **Stage 2 Generative LTX (`kiyo-ltx-v1.2`):** Real isolated-worker RTX 4070 CUDA restoration `(9, 128, 128, 3)` RGB (`177.875s`, `mean_abs_diff=53.66`).

---

## Repository Layout

- `nirmal-core/` — Python 3.12 FastAPI/WebSocket service, multi-model engines, scanner, verifier, muxer, scheduler, and pytest suite.
- `nirmal-studio/` — Tauri v2 Rust desktop shell + React 19 / TypeScript / Three.js / Framer Motion Material 3 Studio frontend.
- `packaging/` — Windows NSIS/MSI/portable staging, asset validation, and packaged-core regression tests.
- `scripts/` — `bootstrap_cuda_env.ps1`, `setup_core.ps1`, smoke checks, and real-app verification runner.
- `benchmarks/` — Repeatable benchmark harness and schema validation.
- `docs/` — RFC, Kukkiri audit, license review, benchmark report, and swarm telemetry.

## Legal & Documentation

- [Installation & Setup Guide](INSTALL.md)
- [Project License (GPL-3.0-only)](LICENSE)
- [Third-Party & Model Notices](NOTICE.md)
- [Hardware Benchmark Report](docs/benchmark_report.md)
- [Windows Packaging Details](packaging/README.md)
