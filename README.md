# Nirmal Studio (`v2.0.6`) — Local GPU Video & Image Restoration Workstation

**Nirmal Studio** is a 100% local, offline-capable Windows 11 desktop workstation for **De-Mosaic**, **Deblur**, **Face Identity**, **4× AI Upscaling** (video & still images), **Perceptual Video Conversion**, and **Local Subtitles**.

Built with **Tauri v2 (Rust)** + **React 19 / TypeScript / Three.js** (**Optical Prism Darkroom** 5-theme UI) and **Nirmal Core** (Python 3.12 FastAPI/WebSocket + SQLite crash-resumable job engine + PyTorch CUDA 13 / TensorRT-RTX / Spandrel / Faster-Whisper / LGPL FFmpeg 9.1).

> **New to Nirmal Studio?** Read the **[User Guide](USER_GUIDE.md)** for installation, multi-stage chaining, Instant Frame, and troubleshooting.
> See **[CHANGELOG.md](CHANGELOG.md)** for complete point-wise release notes (`v1.0.0` → `v2.0.6`) and **[INSTALL.md](INSTALL.md)** for developer/offline setup details.

---

## Download (Windows 11 x64)

- **Latest Installer (`v2.0.6`):** [Download `Nirmal-Studio_2.0.6_x64-setup.exe`](https://github.com/rishabh4496/Nirmal-releases/releases/download/v2.0.6/Nirmal-Studio_2.0.6_x64-setup.exe)
- **All Releases & Checksums:** [GitHub Releases](https://github.com/rishabh4496/Nirmal/releases/latest)
- **In-App 1-Click Auto-Update:** Already installed? Go to **Preferences → Software Updates → Check for Updates → Download & Update Now** for a SHA-256 verified silent in-place upgrade with automatic relaunch.

---

## Highlights in `v2.0.6`

### 1. Multi-Stage GPU Restoration, Upscaling, Convert & Subtitles
- **Multi-Select Pipeline Stage Chaining:** Combine **De-Mosaic**, **Deblur**, **Upscale**, **Convert**, and **Subtitles** in one run via `+` / `Ctrl+Click` on TopBar pills or the Deck's Active Pipeline bar — including post-assembly FFmpeg conversion chaining preserving audio & subtitle streams.
- **GPU RF-DETR Mosaic Detection (`32.1 ms` warm):** Persistent shared-memory GPU worker detects mosaic regions with exact `(96×96)` segmentation masks and zero background smudging, while clean frames bypass AI inference via lossless `skip_bypass`.
- **Multiple Restoration Specialists:**
  - **De-Mosaic:** `Kiyo v4` (fast classic temporal) and `Kiyo LTX v1.2` (generative temporal with multi-LoRA `.safetensors` stacking).
  - **Deblur:** Real CUDA **Restormer** (`restormer_defocus` & `restormer_motion`) with GPU cosine-feathered tile accumulation.
  - **Face Identity:** `GFPGAN` / `GPEN` / `YuNet` / `SCRFD` with optional reference-face guidance.
  - **4× Neural Upscaling (Video & Still Images):** `4xNomosUni SPAN`, `4x WebPhoto RealPLKSR`, and `Real-ESRGAN x4plus` via Spandrel CUDA (`uint8` GPU quantization before D2H).
  - **Perceptual Convert:** Hardware NVENC (`H.264`/`HEVC`/`AV1`) and LGPL CPU (`libopenh264`, `libkvazaar`, `libsvtav1`) with VMAF/XPSNR floors, Target Size, or Manual CRF.
  - **Offline Subtitles:** `faster-whisper-small` multilingual transcription/translation with lossless MKV muxing.
- **Lossless Smart GOP Splice & Crash-Resumable Queue:** Preserves untouched GOPs, exact PTS/color/audio metadata, graceful non-destructive **Stop** (`STOPPING`), and SQLite checkpoint resume.

### 2. Optical Prism Darkroom Desktop UI (`Nirmal Studio`)
- **Interactive 2-Tier Instant Frame & Compare:** Clickable **`Source`** / **`Tier 1 Fast`** / **`Tier 2 Temporal`** controls, A/B split wipe, **Pin Snapshot A / B** run-vs-run comparison, Loupe magnifier, and manual Brush ROI painting.
- **Built-In `(i)` InfoTips Everywhere:** Clear **What It Does / What It Does To Your Clip / Recommended** guidance on every tier, preset, model card, layout, theme, and tuning control.
- **Dedicated TopBar `Terminal` Tab:** Full-canvas live structured log workspace with pulsing inference status, error badge, category/level filters, search stepping, expandable tracebacks/JSON, Copy All, and redacted `.log` export.
- **5 Themes & Zero-GPU Idle Mode:** `Reference Obsidian`, `Prism Caustics`, `Anamorphic Bokeh`, `Pixel Dissolve Lattice`, and WCAG AA light theme `Frosted Silica`, plus automatic WebGL pause and 1-click **Lite Mode**.
- **Hardened Windows Desktop Shell:** ReCast-grade dark-glass WPF bootstrapper + Dark Inno Setup 6.4.1, Win32 Job Object child-tree cleanup, graceful `/api/v1/shutdown` on exit, Win32 single-instance mutex, and offline/existing-weights SHA-256 adoption.

---

## Verified RTX 4070 Performance Measurements

| Operation | Before | After (`v2.0.6`) | Gain |
| --- | --- | --- | --- |
| **1080p Sequential Forward Scrub (`g=240`)** | `450.0 ms/f` | `5.2 ms/f` | **86.5× faster** |
| **1080p Backward Scrub (lookback window)** | `436.0 ms/f` | `4.4 ms/f` | **99.1× faster** |
| **1080p Tier 2 Lossless WebP Encode** | `1,169.7 ms` | `89.6 ms` (`max_diff=0`) | **13.1× faster** |
| **Mosaic Detection (720p, RF-DETR GPU)** | `5,468 ms` (CPU) | `32.1 ms` (GPU + 96×96 masks) | **170.3× faster** |
| **Kiyo v4 Instant Frame Tier 1 (warm)** | `8,782.6 ms` | `221.1 ms` | **39.7× faster** |
| **Kiyo LTX v1.2 Instant Frame Tier 2 (warm, 9f)** | `66,057.9 ms` | `7,913.0 ms` | **8.3× faster** |
| **SPAN 4× GPU Upscale (720p → 5120×2880)** | `132.0 ms` (`177 MB` D2H) | `91.7 ms` (`44 MB` D2H) | **1.43× faster** |
| **Convert Preview (H.264 / AV1, LGPL FFmpeg 9.1)** | `52.4 s` / crash | `1.04 s` / `1.07 s` | **50.4× faster** |
| **Multi-Part / Multi-Span Keyframe Seek Preroll** | `180` frames decoded | `13` frames decoded (bit-exact) | **13.8× fewer decodes** |
| **Scanner Fine-Pass RGB Conversion** | `180 / 180` frames | `3 / 180` frames | **60.0× fewer converts** |

---

## Verification Status (`v2.0.6`)

- **Studio UI (`npm run typecheck` + `npm test`):** `908 / 908` passed
- **Live 5-Theme + Splash Edge CDP Visual QA:** `163 / 163` checks passed (`15/15` viewport/theme combos + Splash)
- **Rust Tauri Desktop Shell (`cargo test`):** `86 / 86` passed
- **WPF Bootstrapper Self-Tests:** `102 / 102` assertions passed
- **Core Wave 8+9 & Packaging Pytest (`uv lock --check`):** `116 / 116` passed

---

## Repository Layout

- `nirmal-core/` — Python 3.12 FastAPI/WebSocket core, multi-specialist GPU engines, scanner, verifier, muxer, convert, subtitles, SQLite store, and pytest suite.
- `nirmal-studio/` — Tauri v2 Rust desktop shell + React 19 / TypeScript / Three.js Optical Prism Studio UI.
- `packaging/` — Frameless WPF bootstrapper, Dark Inno Setup script, staged core bundler, asset validator, and update manifest generator.
- `contracts/` — Shared frozen IPC, state machine, pipeline, and telemetry contracts.
- `scripts/` — Setup, verification, and automated 5-theme Visual QA runners.
- `docs/` — Architecture, benchmark reports, and wave handoff records.

## Documentation & Legal

- **[User Guide](USER_GUIDE.md)** — Setup, pipeline modes, Instant Frame, InfoTips, updates, and troubleshooting
- **[Changelog](CHANGELOG.md)** — Full version-by-version history (`v1.0.0` → `v2.0.6`)
- **[Installation & Developer Setup](INSTALL.md)** — Windows installer, portable, and CUDA 13 bootstrap guide
- **[Hardware Benchmark Report](docs/benchmark_report.md)**
- **[Project License (GPL-3.0-only)](LICENSE)** & **[Third-Party Model Notices](NOTICE.md)**
