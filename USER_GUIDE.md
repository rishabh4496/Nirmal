# Nirmal Studio — User Guide (`v2.0.6`)

Welcome to **Nirmal Studio**, a 100% local, offline-capable Windows 11 GPU workstation for video & image restoration (**De-Mosaic**, **Deblur**, **Face Identity**, **4× AI Upscaling**, **Perceptual Video Conversion**, and **Local Subtitles**).

All processing runs locally on your NVIDIA GPU — no cloud uploads, no accounts, and no telemetry.

---

## 1. Installing & Upgrading on Windows 11

### First-Time Installation
1. Download **`Nirmal-Studio_2.0.6_x64-setup.exe`** from the [Latest GitHub Release](https://github.com/rishabh4496/Nirmal-releases/releases/latest).
2. Run the setup wizard (**Optical Prism Dark Setup**):
   - Choose your **Install folder** and **Models folder** (any drive with enough space, e.g., `D:\NirmalModels` or `F:\nirmal installed models`).
   - If you already have model weights on disk, point the Models folder to them — the installer verifies SHA-256 hashes and adopts them without re-downloading.
   - Choose a model pack (**Starter**, **Pro**, **Full**, or **Custom**) or install models later from **Model Hub** inside the app.
3. Launch **Nirmal Studio**. First launch validates your local Python/CUDA/FFmpeg runtime automatically while showing live progress on the splash screen.

### 1-Click In-App Updates (`v2.0.6+`)
- Nirmal Studio automatically checks for updates every 10 minutes (toggleable in **Preferences → Software Updates**).
- When a newer version is available, click **Download & Update Now** in either the TopBar banner or **Preferences → Software Updates**.
- Nirmal Studio verifies the installer's SHA-256 checksum, cleanly shuts down the local core server, swaps the app & core binaries silently in-place (`/INPLACE=1`), preserves all models, runtime environments, and settings, and automatically relaunches the new version.
- Every release's point-wise **Improvements & New Features** and **Bugs Found & Fixed** can be browsed anytime in **Preferences → What's New & Version History** or [CHANGELOG.md](CHANGELOG.md).

---

## 2. Understanding the 5 Pipeline Stages & Multi-Stage Chaining

Nirmal Studio organizes work into **5 specialist stages** in the TopBar:

| Stage | What It Does | Recommended Models |
| --- | --- | --- |
| **De-Mosaic** | Detects pixelated/mosaic regions with GPU **RF-DETR Seg Medium** (`~32 ms/frame`) and reconstructs only masked regions (leaving clean frames and backgrounds untouched via zero-AI `skip_bypass`). | **Kiyo v4** (fast classic temporal restoration) or **Kiyo LTX v1.2** (highest-detail generative temporal restoration, supports `.safetensors` LoRAs) |
| **Deblur** | Removes optical defocus blur or camera/subject motion blur using real neural **Restormer** checkpoints on CUDA. | `restormer_defocus` (soft/out-of-focus footage) or `restormer_motion` (shutter/movement smear) |
| **Upscale** | Neural 2×–4× super-resolution for **both videos and still images** (PNG/JPEG/WebP), supporting scale factors (`2×`/`4×`) or target resolutions (`1080p`/`4K`). | **4xNomosUni SPAN** (fastest, 6 GB VRAM friendly), **4x WebPhoto RealPLKSR** (sharp textures), **Real-ESRGAN x4plus** (general purpose) |
| **Convert** | Hardware NVENC (`H.264`, `HEVC`, `AV1`) and LGPL CPU (`libopenh264`, `libkvazaar`, `libsvtav1`) encoding with perceptual **VMAF / XPSNR** floor checks, Target Size (% or MB), or Manual CRF. | **Visually Lossless**, **Archival**, **Web Share**, or **Custom** presets |
| **Subtitles** | Offline multilingual speech-to-text & English translation via **Faster-Whisper**, losslessly muxed into `.mkv` (or `.srt` sidecar) without re-encoding video. | `faster-whisper-small` (installed via Model Hub) |

### How to Combine Multiple Stages in One Run
You do **not** have to run one stage at a time:
- **Click** any stage pill in the TopBar to focus its controls in the right-hand Deck.
- Click the **`+` / `✓` toggle** on any other stage pill (or hold **`Ctrl+Click`** / **`Shift+Click`**) — or toggle chips in the **Active Pipeline** bar at the top of the Deck — to chain stages together!
- **Examples of supported multi-stage chains:**
  - **De-Mosaic + Deblur** (reconstructs mosaics and removes blur in one restoration pass)
  - **De-Mosaic + Upscale + Subtitles** (restores, upscales to 4K, and generates subtitles)
  - **De-Mosaic / Deblur / Upscale + Convert** (runs post-assembly perceptual encoding at the end while retaining audio & subtitle streams)
  - **Upscale + Subtitles** or **Convert + Subtitles**

---

## 3. Instant Frame Preview (`Source` / `Tier 1` / `Tier 2`) & Compare Tools

Pause playback on any frame to inspect your settings before committing to a full-clip render:

- **`Source`:** Displays the original unprocessed frame.
- **`Tier 1 Fast`:** Fast low-latency GPU preview (`~220 ms` warm for Kiyo v4, `~92 ms` for SPAN 4×) so you can tune settings interactively.
- **`Tier 2 Temporal`:** Full multi-frame temporal window & lossless preview (exact match to final export quality, including Kiyo LTX v1.2 temporal reconstruction).
- **Click any pill** (`Source`, `Tier 1 Fast`, `Tier 2 Temporal`) in the stage HUD to switch layers or trigger an on-demand render for that tier.
- **A/B Split Compare & Snapshot Pinning:**
  - Drag the split divider across the canvas to compare **Before vs After**.
  - Click **Pin Snapshot A** on one model/setting (e.g., `Kiyo v4`), switch settings (e.g., `Kiyo LTX v1.2`), and click **Pin Snapshot B** to compare two different restoration runs side-by-side!
  - Toggle the **Loupe** magnifier for pixel-level inspection, or use the **Brush / ROI Paint** tool to manually include or exclude regions.

---

## 4. Built-In `(i)` InfoTips & TopBar Terminal

- **`(i)` InfoTips Everywhere:** Hover, focus, or click any **`(i)`** badge next to a tier, preset, model card, layout, theme, or tuning slider to see **What It Does**, **What It Does To Your Clip**, and **Recommended** guidance. Press `Esc` to close a pinned tooltip without closing the underlying panel.
- **Dedicated TopBar `Terminal` Tab:** Click **`Terminal`** in the TopBar to open a full-canvas structured log workspace showing real-time Core & Tauri events:
  - Live pulsing indicator while GPU inference is active + error count badge.
  - Filter by category (**All**, **Inference**, **GPU/VRAM**, **Queue**, **Media/FFmpeg**, **Errors**) or severity, step through search matches, expand tracebacks/JSON payloads, pause auto-scroll, **Copy All**, or **Export `.log`**.

---

## 5. Themes, Layouts & GPU Performance Controls

- **5 Optical Prism Themes** (switchable in TopBar / Preferences):
  1. **Reference Obsidian** *(default neutral darkroom, zero-GPU idle)*
  2. **Prism Caustics** *(subtle animated prism shader)*
  3. **Anamorphic Bokeh** *(cinematic optical bokeh backdrop)*
  4. **Pixel Dissolve Lattice** *(geometric optical lattice)*
  5. **Frosted Silica** *(WCAG AA high-contrast daylight light theme)*
- **Zero-GPU Idle & Lite Mode:** WebGL shaders automatically pause when idle or whenever GPU video processing runs. Enable **Lite Mode** in Preferences for a completely flat zero-WebGL interface.
- **VRAM Profiles:** Configure **RTX 4070 (12 GB)** or **RTX 3060 (6 GB)** memory caps in Preferences; Nirmal explicitly releases model allocations between pipeline stages.

---

## 6. Overnight Queue, Trim & Batch Processing

- **Single Clip Trim & Spans:** Set In/Out trim markers or exclude specific detected spans on the Timeline Strip to process only the frames you want.
- **Multi-Clip Batch Queue:** Drop a folder or multiple videos into the **Media Bin** and click **Add to Queue**. Multi-clip batches automatically ignore clip-1-only trim bounds so every video in the batch processes completely.
- **Crash-Resumable & Graceful Stop:** Clicking **Stop** performs a non-destructive graceful stop (`STOPPING`) that preserves committed parts and checkpoints so you can **Resume** later. Overnight Queue supports optional Windows sleep-inhibit while running.

---

## 7. Troubleshooting & File Locations

| Issue | Fix |
| --- | --- |
| **Model shows "Missing weights" / Subtitles unavailable** | Open **Model Hub** (TopBar) to download the pinned checkpoint directly or click **Add Folder** to point to an existing local weights directory. |
| **Instant Frame says "Pause to render"** | Instant Frame renders on paused frames so playback stays smooth. Pause playback (`Space` or `K`), then click `Tier 1 Fast` or `Tier 2 Temporal`. |
| **Where are my settings, models & logs stored?** | Models path config: `%LOCALAPPDATA%\Nirmal\models.path` · App config & runtime settings: `%APPDATA%\app.nirmal.studio\runtime_config.json` · Managed FFmpeg & runtimes: `%LOCALAPPDATA%\Nirmal Studio\tools\`. |
| **Need to share diagnostic logs** | Click **Terminal** in the TopBar → **Export `.log`** (session tokens and bearer headers are automatically redacted). |
| **Still stuck?** | Open an issue on [GitHub Issues](https://github.com/rishabh4496/Nirmal/issues) with your exported `.log` and GPU model. |
