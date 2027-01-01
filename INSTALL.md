# Nirmal v1.0.0 — Windows 11 Installation & Setup Guide

Nirmal is a 100% local, offline-capable Windows 11 GPU video restoration, 4× AI upscaling, and subtitle generation workstation (**Nirmal Studio** + **Nirmal Core**). No cloud APIs, uploads, or telemetry are used, and no model weights or CUDA DLLs are bundled inside the desktop installer.

---

## System Requirements

| Component | Recommended (Topology A) | Minimum GPU (Topology B) | CPU Fallback |
| --- | --- | --- | --- |
| **OS** | Windows 11 64-bit | Windows 11 64-bit | Windows 11 64-bit |
| **GPU** | NVIDIA RTX 4070 (12 GB VRAM, Ada `sm_89`) | NVIDIA RTX 3060 (6 GB VRAM, Ampere `sm_86`) | CPU-only (`-CpuOnly`) |
| **System RAM** | 32 GB (leaves ≥6 GB free) | 16 GB (`low_ram` block-streaming) | 16 GB |
| **Prerequisites** | Python 3.12 (x64), `uv`, FFmpeg/ffprobe on `PATH`, WebView2 Runtime | Same | Same |

---

## Option 1 — Standard Windows Installer (Recommended)

Download one of the Windows release assets from the **Nirmal v1.0.0** GitHub Release:

- **Per-User Installer (no admin required):** `Nirmal Studio_0.1.0_x64-setup.exe` (NSIS)
- **Per-Machine Installer (requires elevation):** `Nirmal Studio_0.1.0_x64_en-US.msi` (MSI)

### Step 1: Install Prerequisites
Ensure `uv`, Python 3.12 (64-bit), and `ffmpeg`/`ffprobe` are installed and on `PATH`:
```powershell
winget install --id astral-sh.uv -e
winget install --id Python.Python.3.12 -e
winget install --id Gyan.FFmpeg -e
```

### Step 2: Run the Nirmal Studio Installer
1. Run `Nirmal Studio_0.1.0_x64-setup.exe` (or the `.msi`).
2. Launch **Nirmal Studio**.
   - On first launch, the native Rust launcher verifies the SHA-256 integrity of the immutable staged `nirmal-core` payload and creates an isolated Python 3.12 `.venv` under `%LOCALAPPDATA%\Nirmal Studio\core-runtime\` using `uv` directly (zero hidden PowerShell scripts, zero modification to Kukkiri or Pinokio environments).
   - Closing Nirmal Studio terminates the entire child process tree via a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), releasing 100% of VRAM immediately.

### Step 3: Finish First-Run Runtime Setup and Choose Models
On first launch, Nirmal Studio installs its isolated Python runtime, FFmpeg, core AI stack, and (on NVIDIA systems) the optional LTX worker from their pinned package sources. After the core connects, open **Choose Models & Downloads** to select which model weights to install. The installer shows a progress bar for every selected model and an overall progress bar, plus active/queued/completed counts, bytes transferred, live observed download rate, and ETA when enough samples are available. Verification is shown separately from network transfer. The rate reflects the model downloads Nirmal is receiving; it is not a separate ISP speed test. Selected supported models download from checked-in official HTTPS sources and are verified against pinned size and SHA-256 values. Existing Kukkiri weights can be selected as a read-only import source instead of downloading another copy.

The explicit bootstrap script remains available for source/developer installs. Its `-DownloadModels` option downloads the verified subtitle checkpoint and three upscalers; it does not download every restoration model:

```powershell
# Full CUDA 13 AI environment + verified Subtitle & 3 Upscaler models
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap_cuda_env.ps1 -DownloadModels

# Optional: Also link existing Kukkiri weights read-only without re-downloading ~17 GB
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap_cuda_env.ps1 -DownloadModels -AdoptKukkiriRoot F:\kukkiri\models

# Optional: Non-NVIDIA / CPU-only environment
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap_cuda_env.ps1 -CpuOnly -DownloadModels
```

---

## Option 2 — Portable Core Source Archive (`nirmal-core-portable-*.zip`)

1. Extract `nirmal-core-portable-*.zip` to any local directory (e.g., `F:\NirmalPortable`).
2. Bootstrap the isolated Python 3.12 environment:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup_core.ps1 -Installer uv -NoEditable -RunSmoke
   ```
3. Optionally install the CUDA 13 AI stack and models using `scripts\bootstrap_cuda_env.ps1`.

---

## Option 3 — Source / Developer Installation

```powershell
git clone https://github.com/rishabh4496/Nirmal.git
cd Nirmal

# 1. Sync full Python 3.12 CUDA 13 AI environment
$env:UV_PROJECT_ENVIRONMENT = "$PWD\.venv"
uv sync --project nirmal-core --extra detect --extra video --extra test --extra upscale --extra subtitle --extra cuda-windows

# 2. Download verified models (Subtitles + 3 Spandrel Upscalers)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap_cuda_env.ps1 -DownloadModels

# 3. Install Studio frontend dependencies & run in dev mode
Push-Location nirmal-studio
npm ci
npm run tauri dev
Pop-Location
```

---

## In-App Model Setup, Model Hub & Custom LoRAs

On a new install, choose **Choose Models & Downloads** after runtime setup to select a bundle and watch each selected download and the combined install progress. Later, open **Nirmal Studio → Adapters (Model Hub & LoRA)** to manage it:
- **Zero-Login Default Models:**
  - **Subtitles:** `faster-whisper-small` (`MIT`, 461 MB) — 1-click **Download & Verify (SHA-256)**.
  - **4× Upscalers (`.safetensors`):** `Real-ESRGAN x4plus` (`BSD-3-Clause`, 63.8 MB), `4xNomosUni SPAN` (`CC-BY-4.0`, 4.3 MB), `4x WebPhoto RealPLKSR` (`Apache-2.0`, 28.2 MB) — 1-click **Download & Verify (SHA-256)**.
  - **Restoration & Detector:** `kiyo-ltx-v1.2`, `kiyo-v4`, and `rfdetr-seg-medium` can be downloaded from the pinned Kukkiri Hugging Face source or imported read-only from an existing Kukkiri models folder.
  - **Alternate Engines:** `seedvr2-3b` and `flashvsr-plus` are experimental, require additional runtime work, and are not ready for normal processing. Their weights can be downloaded and verified, but download completion alone does not make those engines runnable.
- **Official source links:** Each catalog card links to its upstream model/source page. Nirmal's automatic downloader only starts a download when the source, revision, size, SHA-256, and license checks are pinned in the catalog. Unpinned models show the official page and the reason the verified download is unavailable.
- **Optional Gated Lightricks LTX-2.5 IC-LoRAs:** Enter your personal Hugging Face token (`HF_TOKEN`) in the Model Hub panel to unlock gated downloads.
- **Custom LoRA Stacking:** Click **+ Add Custom LoRA** to register any local `.safetensors` LoRA file with SHA-256 verification and adjustable strength (`0.20–1.50`).

---

## Security & Unsigned Build Transparency

- **Unsigned local release builds:** Release installers in `v1.0.0` are built with `--no-sign` because no commercial Windows EV code-signing certificate is configured in this repository. Windows SmartScreen or third-party antivirus heuristics may warn on unsigned binaries. Always verify the published SHA-256 checksums in `tauri-installers.sha256` and `portable-core.sha256` before installing.
- **Zero hidden PowerShell in the desktop launcher:** Both the native file/folder picker (`rfd`) and the packaged core first-run bootstrap (`core_runtime.rs`) execute natively in Rust with direct `uv` invocation — zero `powershell.exe` or `-ExecutionPolicy Bypass` calls exist anywhere in the compiled desktop binary.
- **Read-only external weight roots:** Nirmal never writes caches, temp files, or modified files into `F:\kukkiri\models` or any configured read-only weights directory.
