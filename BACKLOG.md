# Nirmal project backlog

Updated: 2026-12-30T05:48:00+05:30 (Asia/Calcutta)

This backlog records implementation and evidence for **Nirmal v1.0.0**. `DONE` means the scoped code is merged on `main` and verified by actual commands and outputs.

## Verified `v1.0.0` Release Checkpoint

- **Version:** `1.0.0` across `nirmal-core`, `nirmal-studio`, `tauri.conf.json`, and `src-tauri/Cargo.toml`.
- **Full Python suite** (`nirmal-core/tests`, `tests`, `benchmarks/tests`): **1,116 passed, 0 failed, 8 skipped** (`70.00 s`, exit `0`).
- **Nirmal Studio** (`1.0.0`): `tsc --noEmit` exit `0`; `npm test` **93 passed, 0 failed** (19 suites); `vite build` exit `0` (`499` modules).
- **Rust Tauri** (`1.0.0`): `cargo test --locked --lib` **23 passed, 0 failed** (`3.29 s`, zero PowerShell calls); `cargo check --locked` exit `0`.
- **Windows Packaged-Core Bootstrap Smoke:** **15/15 passed**, `87` staged files validated, `nirmal-core 1.0.0` (exit `0`).
- **Live RTX 4070 GPU & Media E2E (`scripts/verify_e2e_v1.py`):** **4/4 active checks PASSED** (`12.115 s`, `peak_vram_mb=183.29` — `subtitles_mkv_mux`, `spandrel_cuda_upscale`, `rfdetr_mpegts_smart_skip`, `prior_demosaic_escalation`). Isolated-worker LTX-2.5 (`kiyo-ltx-v1.2`) restoration verified separately (`(9, 128, 128, 3)` RGB, `mean_abs_diff=53.66`, `177.875 s`).
- **Live Authenticated HTTP API v2 Combined Job (`upscale_only_and_subtitle`):** Completed end-to-end on RTX 4070 (`512×384 h264` + `aac` + `subrip` MKV), `/api/v2/health` in `3.71 ms` cached (zero VRAM), clean shutdown exit `0`.
- **Windows `v1.0.0` Installers & Portable ZIP (unsigned `--no-sign`):** Built and asset-validated (`Nirmal Studio_1.0.0_x64-setup.exe`, `Nirmal Studio_1.0.0_x64_en-US.msi`, `nirmal-core-portable-1.0.0.zip`).

## Work items

| ID | Status | Verified evidence / transparent scope notes |
| --- | --- | --- |
| NIR-001 | DONE | Unified 7-mode `ProductionV2Executor`, Model Hub REST API, zero-VRAM cached upscaler readiness, and dynamic capability reporting merged and verified live on RTX 4070 (`1,116` Python tests + live HTTP `upscale_only_and_subtitle` E2E). |
| NIR-002 | DONE | 3 verified `.safetensors` Spandrel 4× upscalers (`fast.realesrgan-x4plus`, `fast.span`, `fast.realplksr`) pinned with live HF revision/size/SHA-256/license and executed on RTX 4070 CUDA with verified `0.0 MB` VRAM cleanup. |
| NIR-003 | DONE | Typed API v2 WebSocket parsing/subscription and cursor handling merged and covered by Studio contract tests. |
| NIR-004 | DONE | Queue, controls, telemetry display, progress truthfulness, and live HTTP v2 job lifecycle verified end-to-end. |
| NIR-005 | DONE | Dispatcher shutdown cancellation and Windows Job Object teardown verified across Python and Rust tests. |
| NIR-006 | OPTIONAL | NeMo adapter/planner guardrails exist; optional training requires Docker/WSL/NVIDIA container runtime. |
| NIR-007 | DONE | Native Rust zero-PowerShell staged-core copy, SHA-256 verification, `uv --locked` bootstrap, and environment isolation merged (`23/23` Rust tests, `15/15` packaged-core smoke checks). |
| NIR-008 | DONE | Reproducible benchmark harness (`85` tests) + real RTX 4070 measurements recorded in `docs/benchmark_report.md` and `scripts/verify_e2e_v1.py`. |
| NIR-009 | DONE | Startup cleanup preserves primary errors and records cleanup failure; integrated tests pass. |
| NIR-010 | DONE | Iterative Kukkiri read-only model traversal and lease fixes merged and tested. |
| NIR-011 | PARTIAL | Scheduler VRAM leases (`74` tests) and RTX 4070 real CUDA runs verified; physical RTX 3060 6 GB and dual-GPU workstation measurements require that physical hardware. |
| NIR-012 | DONE | Unsigned (`--no-sign`) Windows `v1.0.0` NSIS `.exe`, MSI `.msi`, portable core `.zip`, and `scripts/bootstrap_cuda_env.ps1` built, asset-validated, SHA-256 hashed, and published to private GitHub Release `v1.0.0`. Code signing requires a Windows Authenticode certificate. |
| NIR-013 | DONE | Pinned `faster-whisper-small` (MIT, 5/5 SHA-256 pins) + pinned HTTPS downloader + real English ASR & lossless MKV mux verified on Windows. |
| NIR-014 | DONE | Subtitle batch/API/persistence, Stop/Resume controls, and combined `*_and_subtitle` modes wired and verified end-to-end. |
| NIR-015 | DONE | Capability-driven 7-mode Studio unlock (`PresetModePanel`, `SubtitleWorkflowPanel`, `upscaleApiV2`) merged (`93/93` Studio tests). |
| NIR-016 | DONE | Material Design 3 (Android Expressive) + 2027 3D Workstation UI merged: Navigation Rail, Light/Dark modes, 3D Hover FX toggle, Lite Mode, Auto GPU Saver, 6-category Advanced Settings Studio, 11-Model Hub + LoRA Stacker, Quick Processing Deck, 4-mode Before/After Timeline Preview. |
| NIR-017 | DONE | V2 lifecycle/Stop/Resume/checkpoint semantics verified across core and integration suites. |
| NIR-018 | DONE | Stage 4 verified assembly & exact PTS/audio/color metadata verification merged and tested on real CFR/VFR media. |
| NIR-019 | DONE | Artifact-scoped upstream licensing & fail-closed provenance gates enforced across detector, restorer, upscaler, and subtitle stacks. |
| NIR-020 | DONE | All license claims, `NOTICE.md`, `INSTALL.md`, `README.md`, and `docs/model_license_review.md` audited and reconciled. |
| NIR-021 | DONE | Truthful adaptive stage telemetry and component-level capability blockers merged and tested. |
| NIR-022 | DONE | Unified 7-mode production API v2 executor (`v2_executor.py`) + Model Hub (`model_hub.py`) merged and verified live. |
| NIR-023 | DONE | Artifact-specific licensing & provenance evidence corrections merged (`27f1bb8`). |
