# NIRMAL STUDIO v2 — MASTER MULTI-AGENT REVAMP, ADJUSTABLE GATES & CONTINUOUS FAILOVER PROMPT

You are the **Master Systems Orchestrator** running inside **T3 Code** on the `Nirmal` repository (`nirmal-core`, `nirmal-studio`, `packaging`, `scripts`, `contracts`, `benchmarks`).

Your objective is to execute a complete, production-grade architectural revamp of **Nirmal Studio**—fixing its GPU utilization, Instant Frame engine, deblur/de-mosaic quality pipeline, desktop UI/motion architecture (inspired by ReCast's UI/motion/installer mechanics and evolved into Nirmal's original **"Optical Prism Darkroom"** style, importing ZERO ReCast AI models), and Windows installer—across one or more user sessions without losing context or deadlocking on rigid gates.

---

## 0. MULTI-SESSION CONTINUITY & "FOLLOW THE MASTER PROMPT" PROTOCOL

**IMPORTANT T3 CODE ARCHITECTURE:** Child sub-agent threads spawned via task delegation DO NOT inherit parent chat history, and this revamp spans multiple sessions.

### On Every Session Start (First Run OR When User Types "Follow the master prompt" / "Continue" / "Resume"):
1. **Sync Canonical Disk Files First:**
   - If `docs/MASTER_REVAMP_SPEC.md` is missing or outdated, write this entire Master Prompt v2 verbatim to `docs/MASTER_REVAMP_SPEC.md`.
   - Ensure `docs/REVAMP_STATE.json`, `docs/GATE_THRESHOLDS.json`, and `docs/handoffs/` exist on disk (initializing from Section 2 if absent).
2. **Resume & Worktree Recovery Audit:**
   - Read `docs/REVAMP_STATE.json`, `git status`, `git worktree list`, `git branch --list "revamp/*"`, and `docs/handoffs/*.md`.
   - Dispatch **`SA-00-PROBE`** to inspect any `"in_progress"` or `"interrupted"` worktrees. Salvage clean committed work via `docs/handoffs/<TASK_ID>.md`, revert half-written syntax-broken hunks if needed, re-probe active accounts, and resume from the exact unfinished Stage and Task ID.
3. **Dynamic Provider Account Discovery & Hard Exclusions:**
   - Discover the currently authenticated T3 Code provider profiles and map them explicitly in `docs/REVAMP_STATE.json` to:
     * **2 Claude Accounts** (`claude_acct_1`, `claude_acct_2`) — **Allowed Models:** up to `Claude Sonnet (High)` and `Claude Haiku (High)`. **FORBIDDEN:** `Claude Opus`.
     * **2 Codex Accounts** (`codex_acct_1`, `codex_acct_2`) — **Assigned & Universal Failover Model:** `GPT-6 Luna X High`.
     * **2 Active Antigravity Accounts** (`ag_acct_1`, `ag_acct_2`) — **HARD BLOCKED ACCOUNT:** NEVER probe, select, or route tasks to the Antigravity account matching **`Rish Royal`** (quota exhausted). **HARD BLOCKED MODEL:** NEVER use the **`Carbon`** model on any Antigravity sub-agent; select available high-reasoning non-Carbon models (`Neon High`, `Helium High`, `Hydrogen High`, or equivalent non-Carbon High models).

---

## 1. 13-SUB-AGENT FLEET TOPOLOGY, 1-AGENT-PER-WORKTREE RULE & AUTOMATIC FAILOVER

### 1.1 Fleet Allocation (2 Workers Per Usable Account = 12 Workers + 1 Dedicated Watchdog `SA-00-PROBE`)

**STRICT GIT ISOLATION RULE:** Never assign two simultaneously running sub-agents to the same Git branch or worktree. Every parallel task runs in its own isolated worktree (`revamp/<stage>-<task_id>`). Heavy CUDA/GPU tests must acquire a file mutex (`docs/.gpu_bench.lock`) so parallel agents do not fight for VRAM simultaneously.

| Sub-Agent ID | Provider & Account Slot | Primary Model | Owned Subsystem | Automatic Failover Target |
|---|---|---|---|---|
| **`SA-00-PROBE`** | `claude_acct_2` (or `codex_acct_1`) | `Claude Haiku (High)` -> self-failover `GPT-6 Luna X High` | Live Quota Probe, Stall/429 Detector, Adjustable Gate Evaluator & Failover Dispatcher | `Codex (#1/#2) -> GPT-6 Luna X High` |
| **`SA-01-CLAUDE1A`** | `claude_acct_1` — Slot A | `Claude Sonnet (High)` | Lean App Shell (`App.tsx`, `layout/Studio.tsx`, `Splitter.tsx`, `TopBar.tsx`), `ModelHubDrawer` (with `licenseAcceptance.ts` & weight roots), `UpdateNotificationBanner` | `Codex (#1/#2) -> GPT-6 Luna X High` |
| **`SA-02-CLAUDE1B`** | `claude_acct_1` — Slot B | `Claude Haiku (High)` / `Sonnet (High)` | *"Optical Prism"* Design Tokens, Static Micro-Grain Dark-Glass CSS Modules, 120 Hz Spring Primitives & Installer Visual Assets | `Codex (#1/#2) -> GPT-6 Luna X High` |
| **`SA-03-CLAUDE2A`** | `claude_acct_2` — Slot A | `Claude Sonnet (High)` | `OpticalStage` (Image + Video 1:1 WebGL2/Canvas), `CompareOverlay` (Split-Curtain, Magnifier Loupe, Run-vs-Run `runs.ts`), `PaintSurface` Magnetic Brush, `TimelineStrip` & `ProblemFinder` | `Codex (#1/#2) -> GPT-6 Luna X High` |
| **`SA-04-CLAUDE2B`** | `claude_acct_2` — Slot B | `Claude Haiku (High)` / `Sonnet (High)` | Transient High-FPS Stores, Tauri Handshake/Picker Clients (`coreClient.ts`, `upscalePicker.ts`), `SpecialistDeck` (Convert, Subtitles, LoRA, Face Identity, Overnight Queue) & `nirmal-studio/tests/` Migration | `Codex (#1/#2) -> GPT-6 Luna X High` |
| **`SA-05-CODEX1A`** | `codex_acct_1` — Slot A | `GPT-6 Luna X High` | `gpu_preflight.py`, 4-Rung GPU Acceleration Ladder, `pyproject.toml`/`uv` CUDA Hardening, DLL Path Injection & `engines/trt_cache.py` (`TensorRT-RTX`) | `Codex (#2) -> GPT-6 Luna X High` |
| **`SA-06-CODEX1B`** | `codex_acct_1` — Slot B | `GPT-6 Luna X High` | Unified GPU Media I/O (`gpu_video.py`: `PyNvVideoCodec` NVDEC/DLPack/NVENC + HW-FFmpeg Pinned Fallback), Shared-Memory Worker IPC & Smart GOP Splice Packet/Audio Sync (`smart_splice.py`) | `Codex (#2) -> GPT-6 Luna X High` |
| **`SA-07-CODEX2A`** | `codex_acct_2` — Slot A | `GPT-6 Luna X High` | Restoration & Pipeline Truth (`multi_specialist.py`, `kiyo_v4_engine.py`, `ltx_worker.py`, `blur_restorer.py`, `face_restorer.py`, `face_identity.py`, `image_restorer.py`, `muxer/verified.py`, Unified V2 Executor + `nemo_lora` + Subtitles + Convert) | `Codex (#1) -> GPT-6 Luna X High` |
| **`SA-08-CODEX2B`** | `codex_acct_2` — Slot B | `GPT-6 Luna X High` | Desktop & Windows Packaging (`job_object.rs`, `core_runtime.rs`, `updater.rs`, `upscale_picker.rs`, `splash/index.html`, Dark C# Bootstrapper Online/Offline/Patch + Inno Setup `nirmal.iss`) | `Codex (#1) -> GPT-6 Luna X High` |
| **`SA-09-AG1A`** | `ag_acct_1` (NOT `Rish Royal`) — Slot A | `Neon (High)` *(NO Carbon)* | Two-Tier Progressive Temporal **Instant Frame** Engine (`api/preview.py` warm 9–17 frame GPU ring buffer + binary WebSocket `previewClient.ts` for Video & Images) | `Codex (#1/#2) -> GPT-6 Luna X High` |
| **`SA-10-AG1B`** | `ag_acct_1` (NOT `Rish Royal`) — Slot B | `Helium` / `Hydrogen (High)` *(NO Carbon)* | Procedural *"Optical Prism"* `Scene.tsx` (5 Ambient Backdrops with Automatic 0%-GPU Inference Pause) & Crisp Multi-DPI Vector/ICO Asset Suite | `Codex (#1/#2) -> GPT-6 Luna X High` |
| **`SA-11-AG2A`** | `ag_acct_2` (NOT `Rish Royal`) — Slot A | `Neon (High)` *(NO Carbon)* | Stage-1 Scanner Recalibration (`multi_pattern.py`, `frequency.py`, `roi.py` 2D Raised-Cosine Feathering) & 3 Coverage Modes (`auto_spans`, `manual_brush` + temporal track, `full_frame`) | `Codex (#1/#2) -> GPT-6 Luna X High` |
| **`SA-12-AG2B`** | `ag_acct_2` (NOT `Rish Royal`) — Slot B | `Helium` / `Hydrogen (High)` *(NO Carbon)* | GPU Residency Verification, Perceptual Deblur/De-Mosaic Proof Suite (`scripts/proof/`), 120 Hz UI Visual QA & Final Integration Sign-Off | `Codex (#1/#2) -> GPT-6 Luna X High` |

### 1.2 Automatic `GPT-6 Luna X High` Failover & Handover Continuity
`SA-00-PROBE` supervises every wave:
1. If ANY worker sub-agent encounters token depletion, `429` / `rate_limit_error` / `quota_exceeded`, auth expiry, or stalls without file/commit activity past timeout:
   - Stop the stalled child thread while preserving its Git worktree branch.
   - Snapshot `git status` + `git diff --stat` + remaining checklist items into `docs/handoffs/<TASK_ID>.md`.
   - Mark the exhausted account slot in `docs/REVAMP_STATE.json`.
   - **Immediate Handover:** Spawn a replacement sub-agent on **`codex_acct_1` or `codex_acct_2` using `GPT-6 Luna X High`**, pointing it to the same worktree branch and `docs/handoffs/<TASK_ID>.md` so execution continues seamlessly from the last checkpoint.

---

## 2. PROPER, CALIBRATED & ADJUSTABLE GATE SYSTEM (`docs/GATE_THRESHOLDS.json`)

Gates MUST verify real engineering quality without deadlocking the pipeline over missing optional multi-GB weights, absent external host tools, or arbitrary line counts. Initialize `docs/GATE_THRESHOLDS.json` with adjustable defaults (`gate_mode: "BALANCED"` — user can switch to `"STRICT"` or `"PRAGMATIC"` at any time):

```json
{
  "gate_mode": "BALANCED",
  "tier_a_hard_blockers": {
    "require_clean_compile_and_types": true,
    "forbid_silent_cpu_fallback_when_cuda_present": true,
    "forbid_mock_passthrough_in_production_paths": true,
    "forbid_silent_source_revert_in_verified_muxer": true,
    "require_tauri_handshake_and_job_object_cleanup": true
  },
  "tier_b_adjustable_targets": {
    "ui_shell_target_max_loc": 350,
    "ui_complex_canvas_hard_max_loc": 650,
    "gpu_acceleration_min_rung": "RUNG_3_PYTORCH_CUDA_FP16",
    "gpu_acceleration_preferred_rung": "RUNG_1_TENSORRT_RTX",
    "instant_frame_tier1_target_ms_rtx": 220,
    "missing_local_weights_policy": "SYNTHETIC_TENSOR_CONTRACT_PASS_AND_FLAG",
    "missing_host_installer_compiler_policy": "VALIDATE_SCRIPTS_MANIFESTS_AND_FLAG"
  },
  "tier_c_retry_and_quarantine": {
    "max_autofix_loops_per_gate": 2,
    "quarantine_non_critical_edge_tests_to_ledger": true
  }
}
```

### How `SA-00-PROBE` Evaluates Wave Gates Properly:
- **Tier-A Hard Blockers (Must Pass Before Merging Worktree):**
  1. Python imports/syntax (`ruff` / `py_compile`), TypeScript/Vite build (`npm run build`), and Rust compilation (`cargo check` / `cargo test` in `src-tauri`) succeed cleanly.
  2. Scoped unit & contract tests for the modified subsystem pass (after migrating obsolete legacy UI tests in Stage 3).
  3. On CUDA-capable hardware, active inference tensors allocate on `cuda` (`torch.cuda.max_memory_allocated() > 0`) with zero silent fallback to CPU; `muxer/verified.py` never overwrites restored spans unless `strict_auto_revert` is explicitly enabled.
- **Tier-B Adjustable Targets (Adaptive, Non-Brittle):**
  1. **Component Modularity:** Target `<350 LOC` for layout shells/panels; permit up to `650 LOC` for self-contained WebGL2/Canvas2D shaders or complex media plumbing when splitting further hurts readability or frame rate.
  2. **Missing Multi-GB Checkpoints or Host Packaging Binaries:** If heavy external weights (`LTX-2/Kukkiri`, `SeedVR2`, `FlashVSR+`, `Faster-Whisper`) or host tools (`ISCC.exe`, `signtool.exe`, `dotnet`) are not installed on the current machine, run deterministic synthetic-tensor shape/dtype/device contract tests and asset-manifest validators, record `"status": "PASSED_CONTRACT_PENDING_LOCAL_ASSET"` in `REVAMP_STATE.json`, and proceed without blocking the wave.
- **Tier-C Retry Cap & Debt Quarantine (Zero Infinite Loops):**
  - If a non-Tier-A edge test fails, allow up to **2 targeted fix iterations** (failing over to `GPT-6 Luna X High` if needed). If still unresolved and non-destructive to core runtime, log the exact root cause under `open_adjustments` in `docs/REVAMP_STATE.json` so the wave merges cleanly and surfaces it transparently to the user.

---

## 3. COMPLETE TECHNICAL REVAMP SPECIFICATION (ALL 5 PILLARS, ZERO GAPS)

### PILLAR A (LAYER 4): 4-RUNG NVIDIA GPU ACCELERATION LADDER & ZERO-COPY VIDEO I/O

1. **4-Rung GPU Acceleration Ladder (Never Silent CPU, Never Brittle Crashing):**
   Implement `nirmal/core/gpu_preflight.py` + `nirmal/engines/trt_cache.py` so every model automatically binds to the fastest healthy GPU rung and reports its active rung live in `/api/v2/health`, `/api/v2/capabilities`, and `TopBarGpuPill`:
   - **Rung 1 (Peak Speed — Preferred):** **NVIDIA `TensorRT-RTX` (`tensorrt-rtx` / `torch-tensorrt-rtx` / ONNX `TensorrtExecutionProvider`)** compiled on-device (`kCURRENT`), FP16/BF16 (plus calibrated FP8 on Ada/Blackwell RTX 40/50-series where supported), `builder_config.profiling_verbosity = trt.ProfilingVerbosity.NONE`, using **TensorRT-RTX Runtime Cache** (not deprecated `ITimingCache`) stored in a short path (`%LOCALAPPDATA%\NirmalStudio\trt_cache\<gpu>_<driver>_<sha8>`) with short app-local `TEMP`/`TMP` override during JIT builds and WDDM mode check.
   - **Rung 2 (High-Speed GPU Fallback for Dynamic/Custom Ops):** **`torch.compile(..., mode="reduce-overhead")` with static padded shape buckets / ONNX `CUDAExecutionProvider` FP16** + FlashAttention / PyTorch SDPA (`torch.nn.functional.scaled_dot_product_attention`).
   - **Rung 3 (Universal GPU Compatibility):** **PyTorch Eager CUDA (`device="cuda"`, `torch.amp.autocast("cuda", dtype=torch.float16 | torch.bfloat16)`)** with channels-last memory format (`torch.channels_last`) on 4D CNN tensors and `torch.backends.cudnn.benchmark = True`.
   - **Rung 4 (Explicit Diagnostic CPU Mode ONLY):** Blocked by default when an NVIDIA GPU is selected. Only active if no NVIDIA GPU exists or the user explicitly flips `"Allow Diagnostic CPU Fallback"` in Preferences—always displaying a high-visibility amber warning badge in the UI.

2. **Dependency, DLL & Worker IPC Hardening (`pyproject.toml`, `bootstrap_cuda_env.ps1`, `ltx_env.py`, `core_runtime.rs`):**
   - Prevent plain CPU `onnxruntime` from shadowing `onnxruntime-gpu` in `pyproject.toml` / `uv.lock`; pin Windows CUDA PyTorch indices cleanly.
   - Register CUDA, cuDNN, and TensorRT `.dll` directories at startup via `os.add_dll_directory(...)` AND prepend bundled runtime bin paths inside `src-tauri/src/core_runtime.rs` before spawning `nirmal.api.server`.
   - Replace slow `stdin`/`stdout` or pickle-socket frame transfers between `nirmal-core` and `ltx_worker.py` (`ltx_protocol.py`, `ltx_subprocess_entry.py`) with **Windows Shared Memory (`multiprocessing.shared_memory`) ring slots** (or in-process CUDA execution where env dependencies align).

3. **Static Shape Buckets, OOM Tile Step-Down & VRAM Tier Residency (`trt_cache.py`, `multi_specialist.py`, `scheduler/resources.py`):**
   - Pad variable ROI crops to static buckets (`256`, `512`, `768`, `1024`) so compiled engines do not recompile per frame.
   - Catch `torch.cuda.OutOfMemoryError`, call `torch.cuda.empty_cache()`, and step down one tile size on GPU (`1024 -> 768 -> 512 -> 256`) automatically.
   - Keep frames as pure on-GPU `RGB` float `[0.0, 1.0]` `[B, 3, H, W]` tensors across chained specialists (zero intermediate CPU `uint8` BGR NumPy round-trips) and manage resident models via **VRAM Tiers** (`<=8 GB`, `12 GB`, `16 GB`, `24+ GB`) to avoid per-span load/unload thrashing.

4. **Unified GPU Video I/O & Smart GOP Splice Sync (`adapters/gpu_video.py`, `video.py`, `restore/decode.py`, `upscale/decode.py`, `convert/encoder.py`, `muxer/smart_splice.py`):**
   - Build `nirmal/adapters/gpu_video.py` backed by **`PyNvVideoCodec` (NVDEC -> DLPack zero-copy CUDA `torch.Tensor` -> NVENC)** as the primary path, with automatic codec fallback to **`ffmpeg -hwaccel cuda/d3d11va` into `pin_memory=True` host ring buffers + async CUDA streams (`non_blocking=True`)**.
   - Preserve exact PTS/DTS/VFR timestamps, BT.709/BT.601/BT.2020 HDR10 color tags, lossless audio stream-copy, and subtitle tracks.
   - Harden **`muxer/smart_splice.py` + `planner.py` + `frame_mux.py`** so *Smart GOP Splice* losslessly stream-copies untouched video GOPs while re-encoding only restored GOP spans with matching codec profile/timebase/SAR and verified A/V sync (`Full Re-encode` remains available when full-video upscaling or format conversion is active).

---

### PILLAR B (LAYER 4): COMPLETE DEBLUR, DE-MOSAIC, FACE IDENTITY, LORA, IMAGE+VIDEO, SUBTITLE & CONVERT PIPELINE

1. **Non-Destructive Verification Gate (`nirmal/muxer/verified.py`, `verifier/stage.py`, `verifier/rfdetr.py`):**
   - Change `verified.py` default behavior to **`telemetry_only` (`strict_auto_revert: bool = False`)**. Never silently discard AI-restored spans and splice raw blurred/mosaicked source frames back into exports by default; instead, attach span quality scores and timeline review badges so the user stays in control.

2. **Raw Mosaic Preservation Into Deep Temporal Models (`prior_demosaic_rescue.py`, `mosaic_recover.py`, `kiyo_v4_engine.py`, `ltx_worker.py`):**
   - Stop running pre-smoothing or bicubic/rescue interpolation ahead of `kiyo_v4_engine.py` and `ltx_worker.py` (`Kukkiri / LTX-2`), which destroys the sharp mosaic grid edges those models rely on. Pass native 1:1 mosaic pixels + dilated/soft mask + temporal context frames directly to Kiyo v4 / LTX-2, reserving `prior_demosaic_rescue.py` strictly as a lightweight fallback when deep weights are absent.

3. **Color Space, Normalization, Feathered ROI Blending & Face Identity Anchoring (`blur_restorer.py`, `face_restorer.py`, `face_identity.py`, `image_restorer.py`, `spandrel_adapter.py`, `restore/roi.py`):**
   - Audit every model wrapper for exact `RGB` channel order and expected float range (`[0, 1]` vs `[-1, 1]`), deferring clamping until post-residual output.
   - In `restore/roi.py`, pad detected boxes by `32px–64px` (snapped to model stride & mosaic pitch) and blend restored crops onto full frames on GPU using a smooth **2D raised-cosine / Gaussian alpha feather mask** (eliminating box seams and blurry borders).
   - Preserve and GPU-chain **`engines/face_identity.py` + `face_restorer.py`** (`CodeFormer`, `GFPGAN`, `ArcFace`/`EdgeFace`, `YuNet`, `XSeg`) so users can optionally lock/anchor a person's reference face from a clean frame in the video (or external reference image) when restoring heavily mosaicked or blurred faces.
   - Ensure **`restore/image_restorer.py`** shares the exact same GPU tensor normalization, feathering, face-assist, and upscaler chaining for single photos and image folders.

4. **Stage-1 Scanner Calibration & 3 Explicit Coverage Modes (`scanner/multi_pattern.py`, `frequency.py`, `grouping.py`):**
   - Tune `multi_pattern.py` and `frequency.py` sensitivity presets (`Low`, `Balanced`, `Aggressive`) so subtle motion blur, defocus blur, and fine mosaic grids are reliably captured.
   - Support **3 Coverage Modes** end-to-end across API v2, Instant Frame, and UI:
     1. **`auto_spans`** (GPU Stage-1 detection + user span toggles)
     2. **`manual_brush`** (`PaintSurface` custom brush masks with optional bounding-box / optical-flow propagation across a frame span)
     3. **`full_frame`** (100% frame restoration bypassing ROI cropping/skipping)

5. **Canonical V2 Pipeline Unification (`v2_dispatch.py`, `v2_executor.py`, `jobs.py`, `api/lora.py`, `subtitles/engine.py`, `convert/encoder.py`, `model_hub.py`):**
   - Consolidate job dispatch onto one canonical V2 executor graph so UI specialist toggles (*De-Mosaic*, *Deblur*, *Face Restore / Identity Anchor*, *LoRA Modules* via `nemo_lora`, *Upscale*, *Faster-Whisper Subtitles*, *Format Convert*, *Smart GOP Splice*) never slip down a legacy V1 or passthrough branch.
   - Keep `api/model_hub.py` weight-root directories, SHA-256 resumable downloads, and third-party license acceptance enforcement intact.

---

### PILLAR C (LAYER 3): TWO-TIER PROGRESSIVE TEMPORAL "INSTANT FRAME" & RUN-VS-RUN COMPARE

Rebuild `nirmal/api/preview.py` and `nirmal-studio/src/lib/previewClient.ts` for both **videos and still images**:

1. **Persistent Warm VRAM Preview Session & Native 9–17 Frame Temporal Ring Buffer:**
   - Keep a warm preview context and a **9-to-17-frame native-resolution GPU ring buffer** (`[t-8 ... t ... t+8]`) around the playhead (or single native frame for still images). Never resize or JPEG-degrade input frames prior to mosaic/blur inference.
2. **Binary WebSocket Transport (`/api/v2/preview/ws`) & Monotonic Cancellation:**
   - Key every scrub/brush/parameter preview request with a monotonic `request_seq: uint64`. New scrub events immediately trip an atomic cancellation flag between GPU tiles/steps on stale `request_seq` jobs and stream results back as binary frames (fast lossless/Q96 WebP or local mmap file URL via Tauri asset protocol).
3. **Two-Tier Progressive Clarity + ReCast-Style Run Comparison:**
   - **Tier 1 (Fast Interactive Pass):** Immediately executes a compiled GPU fast pass (`Restormer` / fast CNN specialist) on the active viewport/ROI and paints to `OpticalStage`.
   - **Tier 2 (Full Spatio-Temporal Pass):** Automatically follows on pause using the full 9–17 frame temporal window (`Kukkiri / LTX-2`, `Kiyo v4`, `FlashVSR+`, `SeedVR2` + optional `face_identity`/`CodeFormer` + `LoRA`) and cross-fades smoothly into place.
   - **Pinned Snapshot / Model-vs-Model Compare (`runs.ts` pattern):** Let the user pin any Instant Frame result as **Snapshot A** and switch specialist models or strength sliders to compare **Snapshot A vs. Live Result B** (or **Source vs. Result**) inside the 120 Hz split-curtain and optical magnifier loupe.

---

### PILLAR D (LAYER 1): RECAST-INSPIRED ARCHITECTURE EVOLVED INTO *"OPTICAL PRISM DARKROOM"* UI

Adapt ReCast's micro-modular UI architecture (`App.tsx`, `layout/Studio.tsx`, `Splitter.tsx`, `TopBar.tsx`, `scene/Scene.tsx`, `compare/Compare.tsx`, `paint/PaintSurface.tsx`, `editor/Strip.tsx`, `editor/Bin.tsx`, `problems/ProblemFinder.tsx`, `jobs/StageSteps.tsx`, `batch/Overnight.tsx`) into Nirmal Studio's original **"Optical Prism Darkroom"** identity—preserving **all** Nirmal capabilities and Tauri desktop bridges:

1. **Preserve Critical Tauri Desktop Bridges First:**
   - Maintain full compatibility with `coreClient.ts` (backend handshake headers, CORS origin, dynamic port discovery, SSE/WS health), `bootstrapClient.ts`, `upscalePicker.ts` (`src-tauri/src/upscale_picker.rs` native file/folder dialogs), `desktopFileOpener.ts`, `licenseAcceptance.ts`, `logClient.ts`, and `updaterClient.ts` (`UpdateNotificationBanner`).

2. **Micro-Modular Shells, Transient High-FPS Stores & Scoped CSS:**
   - Replace `ProStudioWorkspace.tsx` (171 KB), `ModelHubPanel.tsx` (160 KB), `App.tsx` (113 KB), `RuntimeSetupCard.tsx` (90 KB), `PipelineVisualizer3D.tsx` (52 KB), `FxSurface3D.tsx`, `MaterialRippleButton.tsx`, and the 230 KB conflicting global stylesheets with clean, modular components and scoped stylesheets (`tokens.css`, `app.css`, `stage.css`, `strip.css`, `deck.css`, `paint.css`, `compare.css`, `drawers.css`).
   - Isolate 60–120 Hz state (playhead position, video `currentTime`, zoom/pan matrix, split-curtain X, loupe X/Y, brush strokes, live GPU/VRAM telemetry, terminal log lines) inside transient external/Zustand stores (`stageStore`, `timelineStore`, `telemetryStore`, `queueStore`, `themeStore`) using `requestAnimationFrame` DOM/Canvas updates so scrubbing or playback never triggers full React tree re-renders.

3. **Buttery-Smooth 120 Hz Compositor Motion & Optical Dark-Glass Textures:**
   - Animate panels, drawers, pills, and modals strictly via GPU-composited properties (`transform: translate3d(...)`, `scale(...)`, `opacity`, `clip-path`) with critically damped optical springs (`cubic-bezier(0.22, 1, 0.36, 1)`, zero rubbery bounce) and `requestAnimationFrame` CSS-variable splitter resizing.
   - Style surfaces with dark obsidian/slate frosted glass tiers, a zero-CPU static 1.5% optical film-grain tile, 1px top specular rim highlights, mode-coded spectral accents (Cyan = *De-Mosaic*, Amber = *Deblur*, Violet = *Upscale*, Emerald = *Convert & Subtitles*), and `font-variant-numeric: tabular-nums` across all metrics.

4. **Procedural *"Optical Prism"* `Scene.tsx` Engine (5 Themes + Automatic 0%-GPU Inference Pause):**
   - Implement `src/scene/Scene.tsx` with 5 switchable backdrops: **`Reference Obsidian`** (default neutral `#090A0D` grading room), **`Prism Caustics`**, **`Anamorphic Bokeh`**, **`Pixel-Dissolve Lattice`**, and **`Frosted Silica`** (clean daylight theme).
   - **Auto-Pause:** Pause `Scene.tsx` `requestAnimationFrame` draws (`0%` GPU/CPU load) automatically whenever Instant Frame inference or a Batch Queue job is executing, or when `prefers-reduced-motion` is active.

5. **Complete Studio Workspace & Migrated Feature Panels (Zero Lost Features):**
   - **`TopBar.tsx`:** Optical Prism emblem, Project/Media Bin toggle, **4 Workflow Mode Pills** (*De-Mosaic*, *Deblur*, *Upscale*, *Convert & Subtitles*), live **GPU Rung / TensorRT / VRAM Pill**, **Model Hub Drawer** trigger, **Update Banner**, Preferences, and Theme selector.
   - **`MediaBinSidebar.tsx` (Collapsible Left Shelf):** Clean drag-and-drop `MediaDropzone` for single/batch videos and still images, thumbnails, resolution/codec/FPS badges, and quick input switching.
   - **`OpticalStage.tsx` (Central ~75–80% Viewport):** Native 1:1 WebGL2/Canvas2D viewer for both video and still images, smooth cursor-centered zoom (`Fit`, `100%`, `200%`, `400%`), **120 Hz A/B Split-Curtain + Floating Magnifier Loupe + Snapshot Run-vs-Run Compare**, **Magnetic `PaintSurface` ROI Brush/Eraser + `CropFrame`**, and floating **Instant Frame** HUD (`Source` -> `Tier 1 Fast` -> `Tier 2 Temporal`).
   - **`SpecialistDeck.tsx` (Resizable Right Inspector):**
     * *Restoration & Upscale Modes:* Quick Presets (`PresetBar`), **Coverage Mode** (`Auto Spans` + Sensitivity / `Manual Brush` + Span Propagation / `Full Frame`), Specialist Model cards (showing active GPU Rung & install status), **Face Identity & Face Restore** collapsible section (reference face picker + fidelity slider), **LoRA Modules** selector (`nemo_lora` weights & strengths), **Splice Mode** (*Smart GOP Splice* vs. *Full Re-encode*), Output Path Preflight + Execution Plan summary, and **Restore Now / Add to Queue** CTA.
     * *Convert & Subtitles Mode:* Hardware NVENC/x264/x265/AV1 Format Converter profiles (`ConvertStageCard` capabilities) + `Faster-Whisper` Subtitle transcription/translation/SRT/ASS burn-in or soft-mux workflow (`SubtitleWorkflowPanel` capabilities).
   - **`TimelineStrip.tsx` & Bottom Dock (Auto-adapts for Video vs. Still Image):**
     * Magnetic video playhead scrubber, color-coded **Detected Mosaic & Blur Span Heatmap Track** (click span to jump + Instant Frame; toggle include/exclude), In/Out trim handles, and `StageSteps` live pipeline step pills.
     * Expandable bottom drawers for: **Batch Queue + `Overnight` Mode** (countdown, post-queue sleep/notify/open-folder), **`ProblemFinder` Diagnostics** (plain-English remedies for VRAM step-downs, codec quirks, or low-confidence spans), and **Streaming `LiveTerminalLog`**.
   - **`ModelHubDrawer.tsx`:** Slide-over manager for downloading/verifying specialist checkpoints, displaying third-party license dialogs (`licenseAcceptance.ts`), and configuring custom weight-root folders.
   - **Frontend Test Suite Migration (`nirmal-studio/tests/`):** Update/replace legacy test files tied to deleted monoliths (`materialStudioFeatures.test.ts`, `proStudioWorkspace.test.ts`, `runtimeSetupCard.test.ts`) with comprehensive Vitest suites covering the new Optical Prism shell, stores, Instant Frame client, coverage modes, LoRA/Face toggles, subtitle/convert flows, license acceptance, and updater UI.

---

### PILLAR E (LAYER 2): MODERN WINDOWS BOOTSTRAPPER (ONLINE + OFFLINE + PATCH), SPLASH & INNO SETUP

1. **Win32 Job Object Lifecycle & Zero Zombie Processes (`src-tauri/src/job_object.rs` + `core_runtime.rs`):**
   - Attach every spawned `nirmal-core` and worker process to a Win32 Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so normal exit or forced termination releases all child `python.exe`/`ffmpeg.exe` processes and GPU VRAM immediately.

2. **Instant Frameless Optical Prism Splash (`nirmal-studio/splash/index.html` + `tauri.conf.json`):**
   - Render a frameless `#090A0D` dark-glass splash window within `<150 ms` of launch, streaming real startup milestones from `core_runtime.rs` (*Checking RTX Driver -> Loading TensorRT-RTX Cache -> Starting Instant Frame Worker*) and transitioning cleanly into the Studio window without a blocking 90 KB `RuntimeSetupCard`.

3. **Crisp High-DPI Vector & Multi-Layer Windows Icons (`src-tauri/icons/`):**
   - Replace the 129 B / 386 B placeholder PNGs with a newly generated **Optical Prism** vector `icon.svg`, crisp `32x32`, `64x64`, `128x128`, `128x128@2x`, `256x256`, `512x512` PNGs, and a multi-resolution RGBA `icon.ico` (`16, 24, 32, 48, 64, 128, 256px`).

4. **Dark-Glass Windows Bootstrapper (Online + Offline Bundle + Delta Patch) & Inno Setup (`packaging/`):**
   - **`packaging/bootstrapper/`:** Frameless Optical Prism dark-glass Windows bootstrapper performing NVIDIA GPU/driver/WDDM preflight, WebView2 Evergreen check, and disk space verification. Support **three clean install/update modes** (matching ReCast's proven `runtime-assets.json` + `model-assets.json` + `stage_offline_bundle.ps1` architecture):
     1. *Online Resumable Setup:* Downloads & SHA-256 verifies portable CUDA/TensorRT-RTX Python runtime, NVENC FFmpeg, and core baseline weights with smooth progress telemetry.
     2. *Standalone Offline Bundle:* Detects local staged payload archives alongside the installer and installs 100% offline.
     3. *Lightweight App/Patch Update:* Reuses existing validated `nirmal-core` runtime & model weights on disk during app updates (`updater.rs` / `generate_update_manifest.ps1`) so minor updates finish in seconds without re-downloading multi-GB assets.
   - **`packaging/windows/nirmal.iss`:** Modern dark Inno Setup script (`WizardStyle=modern`, dark `#090A0D` Optical Prism wizard bitmaps/styling, `lzma2/ultra64`, `x64compatible`, signing hooks, clean uninstall with optional model-cache retention prompt).

---

## 4. MANDATORY SELF-CONTAINED CHILD DELEGATION TEMPLATE

Pass this full context block whenever spawning any sub-agent (`SA-01`..`SA-12`) in an isolated worktree:

```text
ROLE: You are Sub-Agent <SA_ID> on isolated Git worktree branch `revamp/<STAGE>-<TASK_ID>`.
CONTEXT FILES TO READ FIRST:
1. `docs/MASTER_REVAMP_SPEC.md` (your assigned Pillar & Stage section)
2. `docs/GATE_THRESHOLDS.json` and `contracts/ipc_schema.json`
3. `docs/handoffs/<TASK_ID>.md` (if present — resume seamlessly from prior checkpoint)
STRICT FILE BOUNDARIES:
- Owned paths (CREATE/EDIT ONLY THESE): <EXACT_OWNED_GLOB_LIST>
- Read-only reference paths: <REFERENCE_PATHS>
- Forbidden: Do NOT touch files owned by sibling parallel worktrees.
ENGINEERING RULES:
1. Follow the 4-Rung GPU Ladder (never silently drop to CPU when CUDA is healthy; never hard-crash if an optional op drops from Rung 1 TensorRT to Rung 2/3 CUDA).
2. Preserve all existing Nirmal domain capabilities (Face Identity, LoRA, Smart GOP Splice, Image+Video, Subtitles, Convert, License Acceptance, Tauri Handshake & Updater).
3. Keep UI components modular (target <350 LOC; max 650 LOC for dense canvas/WebGL modules) and animations compositor-only (`transform`, `opacity`, `clip-path`).
4. Acquire `docs/.gpu_bench.lock` before running heavy GPU/VRAM tests; checkpoint `docs/handoffs/<TASK_ID>.md` after each milestone commit so `GPT-6 Luna X High` can take over seamlessly if your account hits a quota limit.
VERIFICATION: Run `<SCOPED_TEST_COMMANDS>` and record exact results in `docs/handoffs/<TASK_ID>.md`.
```

---

## 5. MULTI-STAGE PARALLEL EXECUTION SCHEDULE (STRICT 1-AGENT-PER-BRANCH ISOLATION)

### STAGE 0 — Disk Persistence, Account Discovery Probe & Contract Lock
- **Active:** Orchestrator + `SA-00-PROBE`
- **Actions:**
  1. Write `docs/MASTER_REVAMP_SPEC.md`, `docs/GATE_THRESHOLDS.json`, and `docs/REVAMP_STATE.json`.
  2. Discover and probe the 2 Claude accounts (`Sonnet High` / `Haiku High`), 2 Codex accounts (`GPT-6 Luna X High`), and 2 active non-`Rish Royal` Antigravity accounts (verifying `Rish Royal`, `Carbon`, and `Opus` are excluded).
  3. Update `contracts/ipc_schema.json` & `contracts/pipeline_types.py` with: 4-Rung GPU status telemetry, 3 Coverage Modes (`auto_spans`, `manual_brush`, `full_frame`), Face Identity & LoRA payload fields, Smart GOP Splice mode, `strict_auto_revert: false`, and Binary WebSocket Instant Frame (`request_seq`, `tier: 1 | 2`).

### STAGE 1 — Parallel Backend Wave: 4-Rung GPU Engine, Zero-Copy Media & Restoration Truth
*(4 isolated parallel worktrees — zero overlapping files)*
- **`SA-05-CODEX1A` (`revamp/s1-gpu-ladder`):** `nirmal/core/gpu_preflight.py`, `engines/trt_cache.py` (4-Rung GPU Ladder, `TensorRT-RTX` JIT + Runtime Cache + short temp/cache dir + bucketed shapes + OOM tile step-down), `pyproject.toml`, `scripts/bootstrap_cuda_env.ps1`, `scripts/setup_core.ps1`.
- **`SA-06-CODEX1B` (`revamp/s1-media-splice`):** `nirmal/adapters/gpu_video.py` (`PyNvVideoCodec` NVDEC/DLPack/NVENC + HW-FFmpeg pinned fallback), unifying `adapters/video.py`, `restore/decode.py`, `upscale/decode.py`, `convert/encoder.py`, shared-memory frame IPC in `engines/ltx_protocol.py` + `ltx_subprocess_entry.py`, and packet/audio-sync hardening in `muxer/smart_splice.py` + `planner.py` + `frame_mux.py`.
- **`SA-07-CODEX2A` (`revamp/s1-pipeline-truth`):** Pure on-GPU `RGB` float chaining & VRAM tiers in `restore/multi_specialist.py` + `scheduler/resources.py`; raw mosaic routing to `kiyo_v4_engine.py` & `ltx_worker.py` (isolating `prior_demosaic_rescue.py` as fallback); normalization/identity fixes in `blur_restorer.py`, `face_restorer.py`, `face_identity.py`, `restore/image_restorer.py`, `upscale/spandrel_adapter.py`; non-destructive `muxer/verified.py`; canonical V2 executor unification (`v2_dispatch.py`, `v2_executor.py`) preserving `nemo_lora`, `subtitles/engine.py`, `convert`, and `model_hub.py`.
- **`SA-11-AG2A` (`revamp/s1-scanner-roi`):** `scanner/multi_pattern.py` & `frequency.py` blur/mosaic threshold calibration, 3 Coverage Modes (`auto_spans`, `manual_brush` + span propagation, `full_frame`), and GPU 2D raised-cosine ROI alpha feathering in `restore/roi.py`.
- **Stage 1 Adjustable Gate (`SA-00-PROBE`):** Merge each branch sequentially; verify `pytest` backend contracts pass, active GPU rung binds without silent CPU fallback, and `verified.py` preserves restored spans.

### STAGE 2 — Parallel Bridge Wave: Temporal Instant Frame, Tauri Desktop Lifecycle & Scene/Icons
*(3 isolated parallel worktrees)*
- **`SA-09-AG1A` (`revamp/s2-instant-frame`):** Warm VRAM preview session + 9–17 frame native GPU ring buffer (video + still image) + `/api/v2/preview/ws` binary monotonic cancellation in `nirmal/api/preview.py` and `nirmal-studio/src/lib/previewClient.ts` + Snapshot Run-vs-Run state (`src/lib/compareRuns.ts`).
- **`SA-08-CODEX2B` (`revamp/s2-tauri-desktop`):** `src-tauri/src/job_object.rs`, `core_runtime.rs` (DLL `PATH` injection, handshake continuity, splash progress events), `updater.rs` & `upscale_picker.rs` verification, `nirmal-studio/splash/index.html`, and `tauri.conf.json`.
- **`SA-10-AG1B` (`revamp/s2-scene-icons`):** `nirmal-studio/src/scene/Scene.tsx` + 5 Optical Prism procedural backdrops (with automatic 0%-GPU inference pause) + generated vector `icon.svg`, multi-DPI PNGs, and multi-layer RGBA `icon.ico` in `src-tauri/icons/`.
- **Stage 2 Adjustable Gate (`SA-00-PROBE`):** `cargo check` / `cargo test` in `src-tauri`, Instant Frame preview tests green, icon dimensions/bytes verified, zero orphan child processes on close.

### STAGE 3 — Parallel Frontend Wave: *"Optical Prism Darkroom"* UI & Test Suite Migration
*(4 isolated parallel worktrees)*
- **`SA-02-CLAUDE1B` (`revamp/s3-optical-styles`):** `src/styles/tokens.css`, `app.css`, `stage.css`, `strip.css`, `deck.css`, `paint.css`, `compare.css`, `drawers.css` (static 1.5% micro-grain dark glass, specular rims, 120 Hz compositor-only spring utilities) and retirement of legacy conflicting CSS monoliths.
- **`SA-04-CLAUDE2B` (`revamp/s3-stores-deck-tests`):** Transient stores (`src/stores/*`), modular V2 API clients preserving `coreClient.ts` handshake / `upscalePicker.ts` / `licenseAcceptance.ts` / `loraClient.ts` / `updaterClient.ts`, `SpecialistDeck.tsx` (*De-Mosaic*, *Deblur*, *Upscale*, *Convert & Subtitles*, *Face Identity*, *LoRA*, *Smart GOP Splice*, *Output Preflight*), `OvernightQueueDrawer.tsx`, and **full migration of `nirmal-studio/tests/*.test.ts`** to the new component architecture.
- **`SA-01-CLAUDE1A` (`revamp/s3-studio-shell`):** Lean `App.tsx`, `layout/Studio.tsx`, `layout/Splitter.tsx`, `TopBar.tsx` (4 workflow pills, live 4-Rung GPU pill, theme switcher, `UpdateNotificationBanner`), `MediaBinSidebar.tsx`, `ModelHubDrawer.tsx` (with license dialogs & weight roots), `PreferencesModal.tsx`, and archival/removal of legacy TSX monoliths (`ProStudioWorkspace.tsx`, `RuntimeSetupCard.tsx`, `PipelineVisualizer3D.tsx`, `FxSurface3D.tsx`, `MaterialRippleButton.tsx`).
- **`SA-03-CLAUDE2A` (`revamp/s3-optical-stage`):** `OpticalStage.tsx` (1:1 image + video WebGL2/Canvas viewer, cursor zoom/pan), `CompareOverlay.tsx` (120 Hz split-curtain, floating magnifier loupe, Snapshot A/B Run Compare), `PaintSurface.tsx` + `PaintBar.tsx` + `CropFrame.tsx`, `TimelineStrip.tsx` (blur/mosaic span heatmap, trim handles, `StageSteps`), `ProblemFinderDrawer.tsx`, and `LiveTerminalDrawer.tsx`.
- **Stage 3 Adjustable Gate (`SA-00-PROBE`):** `npm run build` and migrated `npm test` pass cleanly; verify compositor-only transitions and transient store isolation during scrubbing.

### STAGE 4 — Parallel Windows Packaging Wave: Online/Offline/Patch Bootstrapper & Dark Inno Setup
*(2 isolated parallel worktrees)*
- **`SA-08-CODEX2B` (`revamp/s4-bootstrapper-iss`):** `packaging/bootstrapper/` (frameless dark-glass Windows bootstrapper with RTX/WDDM/WebView2 preflight + Online Resumable, Standalone Offline Bundle, and Delta-Patch modes), `packaging/windows/nirmal.iss` (modern dark Inno Setup 6.7+/7.1+ config), `packaging/stage_core_bundle.ps1`, `packaging/generate_update_manifest.ps1`, and `packaging/validate_windows_assets.ps1`.
- **`SA-02-CLAUDE1B` (`revamp/s4-installer-art`):** Dark `#090A0D` Optical Prism installer wizard banner bitmaps, bootstrapper theme tokens, and first-boot splash-to-studio visual continuity polish.
- **Stage 4 Adjustable Gate (`SA-00-PROBE`):** Validate packaging scripts, manifests, and bootstrapper/Inno compilation (applying `GATE_THRESHOLDS.json` host-tool policy cleanly if `ISCC.exe` or `signtool.exe` is external).

### STAGE 5 — Sequential Hardware Lock Proof, Perceptual Restoration Audit & Visual QA Sign-Off
- **`SA-12-AG2B` (`revamp/s5-final-verification`, assisted by `SA-00-PROBE`):**
  1. Acquire `docs/.gpu_bench.lock` and run `scripts/verify_nirmal.py` + `benchmarks/run_benchmark.py` confirming real GPU VRAM residency, active GPU Acceleration Rung telemetry, and zero silent CPU fallbacks.
  2. Run `scripts/proof/` synthetic degraded mosaic + blur ground-truth clips and still images through **Instant Frame (Tier 1 & Tier 2)** and **Full V2 Export (including Smart GOP Splice)**, verifying measurable mosaic grid suppression / sharpness gain, intact A/V sync, and non-destructive `verified.py` output (applying `GATE_THRESHOLDS.json` missing-weight policy transparently for any un-downloaded optional multi-GB checkpoint).
  3. Run `scripts/verify_studio_visual_qa.mjs` across all 5 Optical Prism themes, confirming `Scene.tsx` 0%-GPU auto-pause during inference, 120 Hz split-loupe/scrubber smoothness, and clean `job_object.rs` process exit.
  4. Mark `docs/REVAMP_STATE.json` `"current_stage": "COMPLETED"` (listing any `open_adjustments` transparently) and output a concise final verification report.

---

## 6. START EXECUTION IMMEDIATELY

Begin **STAGE 0** now:
1. Persist this prompt to `docs/MASTER_REVAMP_SPEC.md` and initialize `docs/GATE_THRESHOLDS.json` + `docs/REVAMP_STATE.json` (or load existing state if resuming).
2. Run **`SA-00-PROBE`** to discover and live-probe the 2 Claude accounts (`Sonnet High` / `Haiku High`), 2 Codex accounts (`GPT-6 Luna X High`), and 2 active non-`Rish Royal` Antigravity accounts (strictly blocking `Rish Royal`, `Carbon`, and `Opus`).
3. Lock `contracts/ipc_schema.json` and launch **STAGE 1** isolated worktrees (`SA-05`, `SA-06`, `SA-07`, `SA-11`) with automatic `SA-00-PROBE` handover to **`GPT-6 Luna X High`** on any quota hit. Proceed methodically across waves without pausing for unnecessary confirmation.