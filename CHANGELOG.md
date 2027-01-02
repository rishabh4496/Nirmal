# Changelog — Nirmal Studio

All notable releases, improvements, and bug fixes for Nirmal Studio from `v1.0.0` to the latest release.

---

## v2.0.6 (2027-01-02) — Multi-Stage Post-Convert Chaining, Real Still-Image Upscaling, 13.8× Less Seek Decode, API/Store Hardening & 5-Theme A11y Polish
**Improvements & New Features**
- **Real post-assembly FFmpeg conversion chaining:** Chaining Convert with De-Mosaic, Deblur, or Upscale now runs the real converter after assembly while retaining audio and subtitle streams and recording `metrics.convert`.
- **Real Spandrel still-image upscaling:** Still-image runs with Upscale enabled now run real Spandrel neural upscaling and resolve target sizes accurately instead of falling back to source resolution or `2×`.
- **13.8× fewer decoded frames & 60× fewer fine-pass RGB conversions:** Keyframe seek preroll reduces multi-part upscale and multi-span restore prefix decoding from `180` → `13` frames (bit-exact), and scanner fine passes convert RGB only for the `3/180` selected frames.
- **Graceful shutdown, Win32 single-instance & upgrade hygiene:** Closing the main window issues a bounded graceful `/api/v1/shutdown` before teardown; `Local\NirmalStudioInstance` mutex coordinates in-place updates; bootstrapper prunes superseded files and blocks Windows reparse ZIP entries; splash resets its bootstrap watchdog on live progress events.
- **Complete `(i)` InfoTips & WCAG AA 5-theme polish:** Added per-item `(i)` InfoTips on Quick presets, Convert presets, and LoRA inputs, shared update-banner flow state across TopBar & Preferences, and fixed 4 WCAG AA contrast defects across Frosted Silica & dark themes.

**Bugs Found & Fixed**
- Fixed critical `discard_v2_job` Windows root/drive-relative infinite loop & dangling-symlink bypass, mixed-slash UNC (`\/`, `/\`) escapes across validators, missing `gpu_work_gate` on `/api/v2/restore/image`, and `has_active_video_work` ignoring `v2_jobs`.
- Fixed subtitle downloads writing into adopted read-only Kukkiri roots, NeMo RL Windows `taskkill /T /F` tree termination & mount reparse checks, SQLite `_tx` stall during `_verify_partial_media`, atomic `publish_job_part`, stderr token scrubbing, and pre-flight disk-space checks.
- Fixed multi-clip batches leaking clip 1's trim and excluded spans onto clips 2..N, Convert+Subtitles preview omitting subtitles, failed Tier 1 misreporting as Tier 2, Pin Snapshot B silently creating A, and stage pill badges counting unrelated batches.
- Fixed Escape closing the Live Terminal behind open modals/menus, Frosted Silica terminal pill/focus/border contrast, dark-theme error badge contrast, clipped InfoTip arrows, hover InfoTip Escape focus theft, and Convert Target MB clearing.
- Fixed Windows updater preferring `portable_zip` over `nsis_exe`, `Cache-Control: no-cache` on manifest fetches, staging directory pruning, Inno Setup UTF-16/multi-line `models.path` preservation & ancestor delete guard, ONNX CUDA tensor scan crash, 10-bit HDR truncation guard, and 4:2:2 odd-height muxing.

---

## v2.0.5 (2027-01-02) — Full-Clip RF-DETR Worker, Faster GPU Hot Paths, In-Place Self-Updater Hardening & 5-Theme UI Polish
**Improvements & New Features**
- **1.43× faster SPAN 4× GPU upscale (`132 ms` → `92 ms` on RTX 4070):** Quantizes to `uint8` on CUDA before D2H (`177 MB` → `44 MB`), removes redundant channels-last roundtrips, and caches warm preview models across resolutions.
- **Faster Restormer GPU deblur (`1,161 ms` → `1,114 ms` on RTX 4070):** Accumulates cosine-feathered tiles on CUDA with a single packed `uint8` D2H transfer (`14.2 MB` → `2.76 MB`).
- **Full-clip worker-backed RF-DETR GPU detection:** V2 full-clip restoration jobs now reuse the persistent GPU RF-DETR worker (verified `577` frames / `702` detections in `37.9 s` on RTX 4070) with deterministic worker teardown.
- **LGPL FFmpeg 9.1 CPU HEVC fallback (`libkvazaar`):** Automatically selects `libkvazaar` (`-kvazaar-params qp=`) when GPL `libx265` is absent, alongside `h264_nvenc` / `hevc_nvenc` / `av1_nvenc` and `libopenh264`.
- **Hardened in-app self-updater & startup:** Enforces SemVer prerelease, downgrade, and `min_supported_version` checks, `tauri::Url::parse` and path-traversal/reparse guards, core restart on apply error, and UTF-16 `models.path` decoding.
- **5-Theme Visual QA & Studio render isolation:** `React.memo` + ref-based Escape isolation eliminates 50 ms live-log re-render storms; live Edge CDP Visual QA passes `163/163` checks across all 5 themes × 3 viewports + Splash.

**Bugs Found & Fixed**
- Fixed critical `--in-place-update` silent abort in Inno Setup (`nirmal.iss` `/INPLACE=1` now skips `/MODELDIR` validation & interactive pages and preserves existing `models.path`), plus argument quoting, bounded mutex wait, and relaunch recovery in `Program.cs`.
- Fixed full-clip V2 Stage 1 failing when host Python lacked `rfdetr`, aligned Turbo model routing, bounded terminal AAC duration tolerance, and recorded post-stage VRAM cap overruns.
- Fixed InfoTip Escape key trap (refocusing the trigger immediately reopened the popover and blocked closing Preferences), TopBar menus closing when clicking pinned InfoTips, and Python traceback frames counting as 6+ separate Terminal errors.
- Fixed `Min VMAF floor` input clamping on every keystroke, 4K brush stroke chord truncation & second-finger bleed, transport shortcuts firing behind open modals, snoozed update banner hiding Preferences history, AV1→H.264→AV1 10-bit loss, and Compare loupe RAF spinning on still frames.
- Fixed startup pruning of unplugged external drives in `weightsRoots` and mandatory `*_SHA256` verification on custom bootstrapper archive URLs.

---

## v2.0.4 (2027-01-02) — Real GPU RF-DETR, All-Mode Engine Fixes, Interactive Tier 1/2, `(i)` InfoTips, TopBar Terminal & Multi-Select Stages
**Improvements & New Features**
- **170× faster GPU RF-DETR mosaic detection (`5,468 ms` → `32.1 ms`):** Persistent SHM GPU worker detects all mosaic regions with exact `(96×96)` segmentation masks and per-region tight crops (zero background smudging).
- **40× faster warm Kiyo v4 Tier 1 (`8,782 ms` → `221 ms`) & 8.3× faster warm Kiyo LTX v1.2 Tier 2 (`66.1 s` → `7.9 s`):** Warm resident GPU engines inside `_WarmPreviewSession` + persistent LTX SHM daemon + CPU-slice feathered compositing (`2.74 ms`).
- **Interactive `Source` / `Tier 1 Fast` / `Tier 2 Temporal` controls:** Clickable pills switch displayed layers or trigger on-demand Tier 1/2 renders with live engine chips and region counts.
- **Comprehensive `(i)` InfoTips:** Hover/focus/pin popovers across every tier, layout, theme, scene effect, AI model, and tuning slider with crystal-clear descriptions & recommendations (WCAG AA across all 5 themes).
- **Dedicated TopBar `Terminal` Tab:** Removed terminal from the cramped bottom dock into a TopBar tab (live pulsing status dot + red error badge) opening a full-canvas structured log view with category/level filters, search match stepping, expandable tracebacks & JSON metadata, pause/resume, Copy All, and Export `.log`.
- **Multi-Select Pipeline Stage Tabs:** Combine `De-Mosaic + Deblur`, `Upscale + Subtitles`, or any multi-stage chain via `+` / `Ctrl+Click` on TopBar pills or the Active Pipeline bar in the Deck.
- **50× faster Convert preview (`52.4 s` → `1.04 s` H.264 / `1.07 s` AV1):** Fast short-window preview with LGPL FFmpeg 9.1 `h264_nvenc` / `libopenh264` / `h264_mf` auto-selection.

**Bugs Found & Fixed**
- Fixed Kiyo v4 and Kiyo LTX v1.2 producing identical output (`v2_executor.py` omitted `body_mosaic_model` and `multi_specialist.py` forcibly overrode `kiyo-ltx-v1.2` back to `kiyo-v4` in Balanced/Turbo).
- Fixed Deblur silently falling back to classical 9×9 deconvolution (`mae_diff 0.04`) instead of loading real Restormer checkpoints from `NIRMAL_WEIGHTS_ROOTS` / `models.path`.
- Fixed Tauri desktop mode stripping `NIRMAL_LTX_WORKER_PYTHON` and missing `%LOCALAPPDATA%\Nirmal\models.path` (auto-discovers managed/local LTX worker Python & merges `models.path`).
- Fixed masked `Preview render failed (RuntimeError).` errors, removed synthetic 12×12 fallback grid on missing weights, and surfaced actionable `subtitle_weights_missing` guidance for Whisper checkpoints.
- Fixed Upscale redundantly running neural inference twice across Tier 1 & Tier 2, and fixed Convert H.264 crashing on LGPL FFmpeg 9.1.

---

## v2.0.3 (2027-01-02) — Structured Point-Wise Release Notes & Full Version History
**Improvements & New Features**
- Structured point-wise release notes inside both the Update Banner and Preferences (**What's New & Version History**).
- Clear version badges comparing **Latest Update**, **Installed**, **Newer**, and **Earlier** across all 15 shipped releases (`v1.0.0` → `v2.0.3`).
- Automatic remote manifest note parser renders point-wise bullets for future releases.
- Added canonical repository `CHANGELOG.md` matching the in-app version history.

**Bugs Found & Fixed**
- Replaced cramped raw `<pre>` single-line notes in the update banner with clear point-wise **Improvements & New Features** and **Bugs Found & Fixed** lists.
- Made full release history readable at any time inside Preferences, even when already up to date.

---

## v2.0.2 (2027-01-02) — 1-Click Seamless In-App Auto-Update & Automatic Relaunch
**Improvements & New Features**
- Added **Download & Update Now** button, live download/SHA-256 progress bar, and release notes directly inside Preferences.
- Added 10-minute automatic background update checking while Nirmal Studio is open.
- Added `--in-place-update --install-dir --wait-pid --relaunch` silent self-update mode to the Windows bootstrapper (~2s upgrade preserving all models, Python runtime, and settings).
- Tauri `apply_staged_update` cleanly stops `nirmal-core` and exits the old app so the installer replaces binaries and automatically relaunches the new version.

**Bugs Found & Fixed**
- Fixed Preferences displaying only plain text (`Version X is available.`) with no download button while the TopBar banner sat behind the modal backdrop.
- Fixed `update-manifest.json` asset selection so desktop updates always launch the full setup executable (updating both `nirmal-studio.exe` and `nirmal-core-runtime`) rather than only the core ZIP.

---

## v2.0.1 (2027-01-02) — Instant Frame Decode Root-Cause Fixes, 86× Faster Scrub & LGPL FFmpeg Proxy
**Improvements & New Features**
- Persistent multi-threaded PyAV decoder (`thread_type=AUTO`, 8 threads, Win32 `FILE_SHARE_DELETE`) cuts 1080p sequential scrub from `450 ms/f` to `5.2 ms/f` (**86.5× faster**) and backward scrub to `4.4 ms/f` (**99.1× faster**).
- 34-frame zero-swscale raw YUV lookback cuts Tier 1 → Tier 2 temporal window expansion (`w=11`) from `437.9 ms` to `20.8 ms` (**21.1× faster**).
- Bit-exact lossless WebP encoding (`quality=0, method=0`, verified `max_diff=0`) cuts 1080p Tier 2 encode from `1,169.7 ms` to `89.6 ms` (**13.1× faster**) and Tier 1 lossy WebP to `57.0 ms` (**3.2× faster**).
- In-process PyAV metadata probing cuts `/api/v1/preview/probe` upload latency from `382–847 ms` to `~3 ms` (**~200× faster**).
- Cached FFmpeg H.264 encoder auto-selection (`h264_nvenc` → `libx264` → `libopenh264` → `h264_mf`) with hardware NVENC support.

**Bugs Found & Fixed**
- Fixed `No frames could be decoded in the requested window.` caused by PyAV backward-seek overshoot on MPEG-TS, interlaced TS, and unindexed streams via signed seeks + exponential container-timebase backoff.
- Fixed frame-0 decode failures on unset `stream.start_time` / non-zero first-frame PTS via origin calibration and exact `frame.time_base` arithmetic.
- Fixed VFR sparse timestamp gaps and trailing-audio EOF failures by tracking nearest bracketing frames (`best_before` / `first_after`).
- Fixed embedded cover art (`attached_pic`) being chosen as video stream 0 and `1000`/`90000` Hz container timebases being misread as FPS.
- Fixed playback proxy transcoding failing on bootstrapper LGPL FFmpeg 9.1 builds that omit GPL `libx264`.
- Fixed `MediaBinSidebar` skipping backend FPS probing when `<video>` `onLoadedMetadata` populated `width` first.

---

## v2.0.0 (2027-01-02) — Optical Prism Darkroom UI, 4-Rung GPU Engine & ReCast-Grade Windows Installer
**Improvements & New Features**
- Optical Prism 5-theme darkroom UI (`Reference Obsidian`, `Tungsten Slate`, `Phosphor Night`, `OLED Pitch`, `Frosted Silica`), 3D WebGL stage with zero-GPU idle auto-pause, Loupe & multi-run A/B split compare, brush/ROI mask painting, and NLE trim/span timeline.
- 4-rung NVIDIA GPU acceleration (`TensorRT-RTX` → `Torch Compile/ORT CUDA` → `PyTorch CUDA FP16` → `Diagnostic CPU`), Windows shared-memory LTX multi-LoRA worker IPC, and 6 GB / 12 GB VRAM caps.
- 2-tier WebSocket Instant Frame preview across Kiyo v4, LTX rescue + LoRA, Restormer deblur, GFPGAN/CodeFormer/GPEN face restoration, SPAN/RealPLKSR/RealESRGAN upscaling, Faster-Whisper subtitles, and VMAF/XPSNR conversion.
- Lossless Smart GOP splicing for H.264/HEVC, HDR/HLG metadata preservation, resumable SQLite overnight queue with Windows sleep inhibit, and batch folder import.
- ReCast-grade frameless Win11 dark-glass WPF setup + Optical Prism Dark Inno Setup 6.4.1 with Starter/Pro/Full/Custom packs, existing weights SHA-256 adoption, offline bundles, HTTPS mirror, pause/resume/speed limit, and GPU readiness checks.

**Bugs Found & Fixed**
- Resolved 430+ verified bugs across 6 audit/fix waves including GFPGAN blend clamping, GPEN/SCRFD ONNX CUDA provider gating, Smart GOP post-publish replacement ordering, HEVC IDR boundaries, LTX 5.4 GiB cap enforcement, 512 MiB upload middleware streaming, WebSocket clip-switch races, single-item `batch.item` collapse, Tauri splash ACL & Job Object cleanup, WCAG AA focus contrast, and NTFS junction guards.

---

## v1.7.1 (2027-01-02) — First-Run Verified Model Setup & Localized Smudge Rescue
**Improvements & New Features**
- Guided first-run verified model setup with live per-model/aggregate progress, transfer speed, ETA, and SHA-256 verification status.
- Localized prior-demosaic smudge rescue pass.

**Bugs Found & Fixed**
- Fixed first-launch model selection entry point wiring and download progress sync.

---

## v1.7.0 (2027-01-01) — Complete Multi-Agent Reliability Overhaul
**Improvements & New Features**
- Non-blocking packaged core bootstrap, async Rust commands, fsync-hardened downloads, and validated Windows Explorer file opener.
- Metadata-only probe, instant fragmented MP4 streaming, keyframe seek, LRU preview caches, and cooperative cancel.
- Smart ready-model resolution, React `ErrorBoundary` with token redaction, global runtime crash handlers, and WebGL context cleanup.

**Bugs Found & Fixed**
- Fixed footer/span-track contrast, full `0–100%` split-wipe clamping & z-index layering, resilient playback stream recovery, and lifecycle shutdown cleanup.

---

## v1.6.0 (2027-01-01) — True 10-Layout Structural Rebuild & Zero-Crop Playable Editor
**Improvements & New Features**
- True structural 10-layout rebuild with persistent Spatial Glass default theme and always-mounted zero-crop playable video stage.

**Bugs Found & Fixed**
- Fixed video player unmounting and viewport cropping across layout/panel switches.

---

## v1.5.0 (2027-01-01) — Spatial Glass UI, 10 Switchable Layouts & Instant Render
**Improvements & New Features**
- 10 switchable layouts in Settings Style tab, universal playable video streaming, and all-engine instant frame rendering.

**Bugs Found & Fixed**
- Fixed cross-engine instant preview routing when combining restoration and upscale stages.

---

## v1.4.0 (2027-01-01) — Standalone Setup, Bundled Licenses, In-App Updater & LTX Daemon Fixes
**Improvements & New Features**
- Standalone core bootstrap, bundled third-party licenses, public update manifest feed, and live terminal log drawer.
- Persistent LTX daemon, CUDA vectorized scanner, selective blur/mosaic artifact sampler, perceptual converter, face identity lock, still-image restoration, and categorized Model Hub.

**Bugs Found & Fixed**
- Updated Kukkiri Hugging Face revision pin, persisted model roots, and fixed LTX window seam ghosting, daemon low-memory retention, transient scanner mask shrinkage, torso blur continuity, and Kiyo v4 artifacts.

---

## v1.3.1 (2026-12-30) — Full AI Model Wiring, NVENC & 5-Model MIT Whisper
**Improvements & New Features**
- Full end-to-end AI model wiring, NVENC hardware encoding, and 5 MIT-licensed Faster-Whisper subtitle models.

**Bugs Found & Fixed**
- Fixed real-media stress regressions in frame timing, audio preservation, and inter-stage VRAM release.

---

## v1.3.0 (2026-12-30) — Pro Reference Monitor UI Revamp
**Improvements & New Features**
- Redesigned workstation around a calibrated broadcast reference monitor layout with dedicated transport and telemetry readouts.

**Bugs Found & Fixed**
- Fixed monitor viewport scaling across desktop resolutions.

---

## v1.2.0 (2026-12-30) — Pro Video Studio UI, Instant Preview & Saved Profiles
**Improvements & New Features**
- Added instant per-frame preview, comparison slider, saved Studio profiles, and 1-click GPU setup.

**Bugs Found & Fixed**
- Stabilized local core connection handshake and preview frame caching.

---

## v1.1.1 (2026-12-30) — SHA-256 Parity Fix, Drag-and-Drop MediaDropzone & Standalone Demosaic
**Improvements & New Features**
- Added drag-and-drop `MediaDropzone` intake and Standalone Demosaic mode.

**Bugs Found & Fixed**
- Fixed SHA-256 integrity verification parity mismatches across downloaded assets.

---

## v1.1.0 (2026-12-30) — Upscale Pipeline Expansion & Local Model Hub
**Improvements & New Features**
- Added unified local Model Hub discovery/verification and expanded super-resolution model support.

**Bugs Found & Fixed**
- Fixed model path resolution and job status synchronization.

---

## v1.0.0 (2026-12-30) — Initial Release
**Improvements & New Features**
- Initial local-first Tauri desktop shell + isolated Python 3.12 / PyTorch CUDA Nirmal Core for offline mosaic detection, restoration, upscaling, and FFmpeg muxing.
