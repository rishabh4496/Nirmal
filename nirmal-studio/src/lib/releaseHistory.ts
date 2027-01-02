/**
 * Complete, structured point-wise release history for Nirmal Studio (v1.0.0 -> latest).
 *
 * Used by UpdateNotificationBanner and PreferencesModal so users always see:
 * - Installed version vs. newer available version
 * - Point-wise Improvements & New Features and Bugs Found & Fixed for the latest release
 * - Every older release that ever shipped, in descending SemVer order
 */

export interface ReleaseHistoryEntry {
  version: string
  date: string
  title: string
  summary: string
  improvements: readonly string[]
  bugFixes: readonly string[]
}

export type ReleaseRelation = 'latest_update' | 'installed' | 'newer' | 'earlier'

export interface ResolvedReleaseEntry extends ReleaseHistoryEntry {
  relation: ReleaseRelation
  isRemoteOnly?: boolean
}

export const RELEASE_HISTORY: readonly ReleaseHistoryEntry[] = [
  {
    version: '2.0.6',
    date: '2027-01-02',
    title: 'Multi-Stage Post-Convert Chaining, Real Still-Image Upscaling, 13.8× Less Video Seek Decode, API/Store Hardening & 5-Theme A11y Polish',
    summary: 'Delivers real multi-stage post-conversion and Spandrel still-image upscaling, eliminates O(N²) prefix video decoding and fine-pass RGB waste, hardens Windows path/UNC security, graceful shutdown, and bootstrapper upgrades, and resolves 80+ verified Wave 9 bugs.',
    improvements: [
      'Real post-assembly FFmpeg conversion chaining (De-Mosaic/Deblur/Upscale + Convert) preserving audio and subtitle streams end-to-end.',
      'Real Spandrel neural upscaling for still images (PNG/JPEG/WebP) with exact target-size factor resolution instead of silent 2× fallback.',
      '13.8× fewer decoded frames on multi-part upscale and multi-span restoration via keyframe seek preroll (180 -> 13 frames, bit-exact) and 60× fewer RGB conversions on scanner fine passes (180 -> 3 frames).',
      'Graceful bounded /api/v1/shutdown on main window exit, Win32 single-instance mutex guarding in-place updates, stale-file pruning on runtime/FFmpeg upgrades, and resettable splash bootstrap watchdog.',
      'Per-preset (i) InfoTips on Quick Presets, Convert Presets, and LoRA inputs, shared update-banner flow state across TopBar and Preferences, and WCAG AA contrast fixes across all 5 themes.',
    ],
    bugFixes: [
      'Fixed critical discard_v2_job Windows root/drive-relative infinite loop & dangling-symlink bypass, mixed-slash UNC (\\/, /\\) escapes across validators, missing gpu_work_gate on /api/v2/restore/image, and has_active_video_work ignoring v2_jobs.',
      'Fixed subtitle downloads writing into adopted read-only Kukkiri roots, NeMo RL Windows process-tree cleanup & mount reparse checks, SQLite _tx locking during full-file _verify_partial_media, atomic publish_job_part, stderr token scrubbing, and pre-flight disk-space checks.',
      'Fixed multi-clip batches leaking clip 1 trim/excluded spans onto clips 2..N, Convert+Subtitles preview omitting subtitles, Tier 1 failures misreporting as Tier 2, Pin Snapshot B creating A, and TopBar pill badges counting all batches.',
      'Fixed Escape closing the Live Terminal behind Preferences/Model Hub/menus, Frosted Silica terminal pill/focus/border contrast, dark-theme error badge contrast, clipped InfoTip arrows, and Convert Target MB backspace clearing.',
      'Fixed Windows updater preferring portable_zip over nsis_exe, Inno Setup multi-line/UTF-16 models.path truncation and ancestor cache-delete protection, ONNX CUDA tensor scan crash, 10-bit HDR truncation guard, and 4:2:2 odd-height muxing.',
    ],
  },
  {
    version: '2.0.5',
    date: '2027-01-02',
    title: 'Full-Clip RF-DETR Worker, Faster GPU Hot Paths, In-Place Self-Updater Hardening & 5-Theme UI Polish',
    summary: 'Fixes silent in-place self-updates, extends persistent GPU RF-DETR detection to full-clip V2 jobs, accelerates SPAN 4× and Restormer GPU hot paths, adds LGPL FFmpeg HEVC (libkvazaar) support, and eliminates 57+ verified UI, updater, and pipeline bugs.',
    improvements: [
      '1.43× faster SPAN 4× GPU upscale (132 ms -> 92 ms on RTX 4070) via GPU uint8 quantization before D2H (177 MB -> 44 MB), zero channels-last roundtrip, and resolution-independent preview model caching.',
      'Faster Restormer GPU deblur (1,161 ms -> 1,114 ms on RTX 4070) with CUDA tile overlap accumulation and single packed uint8 D2H transfer (14.2 MB -> 2.76 MB).',
      'Persistent worker-backed RF-DETR GPU detection for full-clip V2 jobs (577 frames / 702 detections verified in 37.9 s on RTX 4070) with guaranteed worker cleanup on job exit.',
      'LGPL FFmpeg 9.1 CPU HEVC fallback via libkvazaar (-kvazaar-params qp=) alongside NVENC and OpenH264.',
      'Hardened 1-click self-updater with SemVer prerelease/downgrade/min_supported_version enforcement, URL/path-traversal guards, automatic core restart on apply failure, and UTF-16 models.path decoding.',
      'Zero-re-render Studio canvas isolation during 50 ms live log bursts, light-theme (Frosted Silica) Terminal contrast, and full 5-theme + Splash automated Visual QA coverage (163/163 checks).',
    ],
    bugFixes: [
      'Fixed critical --in-place-update silent abort in Inno Setup (added explicit /INPLACE=1 mode preserving existing models.path and skipping interactive pages) plus ProcessRunner quoting and single-instance wait bounds.',
      'Fixed full-clip V2 jobs failing when host Python lacked rfdetr, aligned Turbo model routing, bounded terminal AAC audio tolerance, and logged post-stage VRAM cap overruns.',
      'Fixed InfoTip Escape key trap (refocusing the trigger immediately reopened the popover and blocked Preferences Escape), TopBar menus closing on pinned InfoTip clicks, and traceback frames inflating Terminal error counts.',
      'Fixed Min VMAF floor input rejecting typed digits, 4K brush stroke truncation & multi-touch bleed, transport hotkeys acting behind open modals, snoozed update banner hiding Preferences history, AV1->H.264->AV1 10-bit loss, and idle Compare loupe RAF spin.',
      'Fixed startup pruning of unplugged external drives in weightsRoots and strict mandatory SHA-256 verification on custom bootstrapper archive URLs.',
    ],
  },
  {
    version: '2.0.4',
    date: '2027-01-02',
    title: 'Real GPU RF-DETR, All-Mode Engine Fixes, Interactive Tier 1/2, (i) InfoTips, TopBar Terminal & Multi-Select Stages',
    summary: 'Fixes real demosaic, deblur, upscale, convert, and subtitle execution end-to-end on RTX GPUs while adding interactive Tier 1/2 switching, (i) info tooltips, a TopBar Terminal tab, and multi-select pipeline stage chaining.',
    improvements: [
      '170× faster GPU RF-DETR mosaic detection (5,468 ms CPU heuristic -> 32.1 ms warm GPU worker) returning exact per-region (96×96) segmentation masks with zero background smudging.',
      '40× faster warm Kiyo v4 Instant Frame Tier 1 (8,782 ms -> 221 ms) and 8.3× faster warm Kiyo LTX v1.2 Tier 2 (66.1 s -> 7.9 s) via warm resident GPU engines and persistent SHM daemon.',
      'Interactive Source / Tier 1 Fast / Tier 2 Temporal buttons in the Instant Frame HUD with live engine chips, detected-region counts, and on-demand tier switching.',
      'Comprehensive (i) InfoTip guidance popovers across every tier, layout, theme, scene effect, AI model, and tuning control with What It Does, What It Does To Your Clip, and Recommended guidance.',
      'Moved Live Terminal out of the bottom dock into a dedicated TopBar Terminal tab with pulsing status dot, error count badge, category/severity filters, search stepping, expandable tracebacks/JSON, pause/resume, Copy All, and Export .log.',
      'Multi-Select Pipeline Stage Tabs (+ / Ctrl+Click in TopBar and Active Pipeline bar in Deck) to combine De-Mosaic + Deblur, Upscale + Subtitles, or any multi-stage chain in one run.',
      '50× faster Convert preview (52.4 s -> 1.04 s H.264 / 1.07 s AV1) with LGPL FFmpeg 9.1 NVENC/OpenH264 auto-selection.',
    ],
    bugFixes: [
      'Fixed Kiyo v4 and Kiyo LTX v1.2 producing identical output in V2 jobs (v2_executor.py omitted body_mosaic_model and multi_specialist.py forced kiyo-v4 in Balanced/Turbo).',
      'Fixed Deblur silently falling back to classical 9×9 deconvolution (mae_diff 0.04) instead of loading real Restormer weights from NIRMAL_WEIGHTS_ROOTS / models.path.',
      'Fixed Tauri packaged desktop mode stripping NIRMAL_LTX_WORKER_PYTHON and missing %LOCALAPPDATA%\\Nirmal\\models.path, which caused runtime errors on Instant Frame LTX.',
      'Fixed Instant Frame hiding real errors behind generic "Preview render failed (RuntimeError).", painting a synthetic 12×12 fallback grid on missing weights, and silently returning untouched frames on missing Whisper checkpoints.',
      'Fixed Upscale running single-frame neural inference redundantly on both Tier 1 and Tier 2, and fixed Convert H.264 crashing on LGPL FFmpeg 9.1 builds without libx264.',
    ],
  },
  {
    version: '2.0.3',
    date: '2027-01-02',
    title: 'Structured Point-Wise Release Notes & Full Version History',
    summary: 'Adds an in-app Version History & Changelog browser showing the installed version, newer updates, and every previous release point-wise.',
    improvements: [
      'Structured point-wise release notes inside both the Update Banner and Preferences (What’s New & Version History).',
      'Clear version status badges comparing Installed, Latest Update, Newer, and Earlier releases across all 15 shipped versions (v1.0.0 to v2.0.3).',
      'Live remote manifest note parser automatically formats bulleted points for future updates before a client upgrade.',
      'Published root CHANGELOG.md mirroring the complete version-by-version history on GitHub.',
    ],
    bugFixes: [
      'Replaced cramped raw single-line <pre> release notes in the update banner with structured, readable point-wise Improvements and Bug Fixes lists.',
      'Made version history accessible at any time inside Preferences even when Nirmal Studio is already up to date.',
    ],
  },
  {
    version: '2.0.2',
    date: '2027-01-02',
    title: '1-Click Seamless In-App Auto-Update & Automatic Relaunch',
    summary: 'Turns desktop updates into a one-click Download -> Silent In-Place Install -> Automatic Relaunch workflow.',
    improvements: [
      'Added Download & Update Now button, live download/SHA-256 progress bar, and release notes directly inside Preferences.',
      'Added 10-minute automatic background update checking while Nirmal Studio is open.',
      'Added --in-place-update --install-dir --wait-pid --relaunch silent self-update mode to the Windows bootstrapper (~2s in-place upgrade preserving all models, Python runtime, and preferences).',
      'Tauri apply_staged_update now cleanly shuts down nirmal-core and exits the old app so the installer swaps binaries and relaunches the new version automatically.',
    ],
    bugFixes: [
      'Fixed Preferences showing only plain text ("Version X is available") with no download/install button while the TopBar banner sat hidden behind the modal backdrop.',
      'Fixed update-manifest.json asset selection so desktop updates always launch the full setup executable (updating both nirmal-studio.exe and nirmal-core-runtime) instead of only the core ZIP.',
    ],
  },
  {
    version: '2.0.1',
    date: '2027-01-02',
    title: 'Instant Frame Decode Root-Cause Fixes, 86× Faster Scrub & LGPL FFmpeg Proxy',
    summary: 'Eliminates "No frames could be decoded in the requested window." across real containers and massively accelerates 1080p scrubbing, encoding, and probing.',
    improvements: [
      'Persistent multi-threaded PyAV video decoder (thread_type=AUTO, 8 threads, Win32 FILE_SHARE_DELETE) cuts 1080p sequential scrub from 450 ms/frame to 5.2 ms/frame (86.5× faster) and backward scrub to 4.4 ms/frame (99× faster).',
      '34-frame zero-swscale raw YUV lookback cuts Tier 1 -> Tier 2 temporal window expansion (w=11) from 437.9 ms to 20.8 ms (21.1× faster).',
      'Bit-exact lossless WebP encoding (quality=0, method=0, max_diff=0) accelerates 1080p Tier 2 output from 1,169.7 ms to 89.6 ms (13.1× faster) and Tier 1 lossy WebP to 57.0 ms (3.2× faster).',
      'In-process PyAV metadata probing cuts /api/v1/preview/probe upload latency from 382–847 ms down to ~3 ms (~200× faster).',
      'Added cached FFmpeg H.264 encoder auto-selection (h264_nvenc -> libx264 -> libopenh264 -> h264_mf) with hardware NVENC support.',
    ],
    bugFixes: [
      'Fixed PyAV backward seek overshooting past target window on MPEG-TS, interlaced TS, and unindexed streams with signed seeks + exponential container-timebase backoff.',
      'Fixed frame-0 decode failures on files with unset stream.start_time or non-zero first-frame PTS via origin calibration and exact frame.time_base arithmetic.',
      'Fixed VFR sparse timestamp gaps and trailing-audio EOF failures by tracking nearest bracketing frames (best_before / first_after).',
      'Fixed embedded cover art (attached_pic) being selected as video stream 0 and 1000/90000 Hz timebases being misread as FPS.',
      'Fixed non-native playback proxy transcoding failing on bootstrapper LGPL FFmpeg 9.1 builds that omit GPL libx264.',
      'Fixed MediaBinSidebar skipping backend FPS probing when <video> onLoadedMetadata populated width first.',
    ],
  },
  {
    version: '2.0.0',
    date: '2027-01-02',
    title: 'Optical Prism Darkroom UI, 4-Rung GPU Engine & ReCast-Grade Windows Installer',
    summary: 'Complete 5-pillar architecture revamp and 6-wave hardening sweep (430+ bugs fixed) across Studio, Core, Tauri, and Windows packaging.',
    improvements: [
      'Optical Prism 5-theme darkroom workstation (Reference Obsidian, Tungsten Slate, Phosphor Night, OLED Pitch, Frosted Silica) with 3D WebGL stage, zero-GPU idle auto-pause, interactive Loupe & multi-run A/B split compare, brush/ROI painting, and NLE trim/span timeline.',
      '4-rung NVIDIA GPU acceleration (TensorRT-RTX -> Torch Compile/ORT CUDA -> PyTorch CUDA FP16 -> Diagnostic CPU) with Windows shared-memory LTX multi-LoRA worker IPC and 6 GB / 12 GB VRAM caps.',
      '2-tier progressive WebSocket Instant Frame preview (<100 ms Tier 1, <900 ms Tier 2) across Kiyo v4, LTX rescue + LoRA, Restormer deblur, GFPGAN/CodeFormer/GPEN face restoration, SPAN/RealPLKSR/RealESRGAN upscaling, Faster-Whisper subtitles, and VMAF/XPSNR conversion.',
      'Lossless Smart GOP splicing for H.264/HEVC, HDR/HLG metadata preservation, resumable SQLite overnight batch queue with Windows sleep inhibit, and folder batch import (up to 512 files).',
      'ReCast-grade frameless Win11 dark-glass WPF setup + Optical Prism Dark Inno Setup 6.4.1 with Starter/Pro/Full/Custom model packs, SHA-256 existing-weights adoption, offline bundles, HTTPS mirror, pause/resume/speed limit, and GPU readiness checks.',
    ],
    bugFixes: [
      'Resolved 430+ verified bugs across 6 audit/fix waves including GFPGAN [-1,1]/[0,1] blend clamping, GPEN/SCRFD ONNX CUDA provider gating, Smart GOP post-publish replacement ordering, HEVC IDR_W_RADL/IDR_N_LP boundaries, and LTX 5.4 GiB cap enforcement.',
      'Fixed 512 MiB streaming upload security middleware bypass, WebSocket clip-switch stale request error races, single-item batch.item collapse, and camelCase Tauri runtime_config IPC serialization.',
      'Fixed Tauri v2 splash window capabilities, Job Object child-process tree cleanup, WCAG AA light/dark focus contrast, and ancestor NTFS junction guards in packaging scripts.',
    ],
  },
  {
    version: '1.7.1',
    date: '2027-01-02',
    title: 'First-Run Verified Model Setup & Localized Smudge Rescue',
    summary: 'Added guided first-run model download dashboard with live progress and localized prior-demosaic smudge rescue.',
    improvements: [
      'First-run verified model setup wizard with live per-model and aggregate progress, transfer rate, ETA, and SHA-256 verification status.',
      'Added localized prior-demosaic smudge rescue pass for stubborn degraded regions.',
    ],
    bugFixes: [
      'Fixed first-launch model selection entry point wiring and download progress synchronization.',
    ],
  },
  {
    version: '1.7.0',
    date: '2027-01-01',
    title: 'Multi-Agent Reliability Overhaul (Instant Playback, Non-Blocking Bootstrap & Error Boundaries)',
    summary: 'Major reliability release introducing non-blocking desktop startup, crash-safe error boundaries, and resilient media playback.',
    improvements: [
      'Non-blocking packaged core bootstrap with async Rust Tauri commands, fsync-hardened downloads, and validated Windows Explorer file opener.',
      'Metadata-only probing, instant fragmented MP4 streaming, keyframe seek, LRU preview caches, and cooperative request cancellation.',
      'Smart ready-model resolution, React ErrorBoundary with token redaction, global runtime crash handlers, and WebGL context cleanup.',
    ],
    bugFixes: [
      'Fixed footer and span-track contrast, split-wipe 0–100% clamping and z-index layering, and playback stream recovery on transient errors.',
      'Fixed pytest PYTHONPATH resolution and lifecycle shutdown cleanup.',
    ],
  },
  {
    version: '1.6.0',
    date: '2027-01-01',
    title: 'True 10-Layout Structural Rebuild & Zero-Crop Playable Editor',
    summary: 'Rebuilt all 10 Studio layouts with an always-mounted zero-crop playable video stage.',
    improvements: [
      'True structural 10-layout rebuild with persistent Spatial Glass default theme.',
      'Always-mounted zero-crop playable video editor preventing aspect distortion during layout switches.',
    ],
    bugFixes: [
      'Fixed video player unmounting and viewport cropping when toggling workspace panels or layouts.',
    ],
  },
  {
    version: '1.5.0',
    date: '2027-01-01',
    title: 'Spatial Glass UI, 10 Switchable Layouts & All-Engine Instant Render',
    summary: 'Introduced Spatial Glass visual polish, 10 selectable workspace layouts, and universal playable media streaming.',
    improvements: [
      'Added 10 switchable workspace layouts in Settings Style tab with Spatial Glass as default.',
      'Added universal playable video streaming and all-engine instant frame rendering across restoration, face, upscale, convert, and subtitle passes.',
    ],
    bugFixes: [
      'Fixed cross-engine instant preview routing when combining restoration and upscaling stages.',
    ],
  },
  {
    version: '1.4.0',
    date: '2027-01-01',
    title: 'Standalone Setup, Bundled Licenses, In-App Updater & LTX Daemon Fixes',
    summary: 'Shipped standalone Windows setup with bundled third-party licenses, public updater feed, live terminal logs, and persistent LTX daemon.',
    improvements: [
      'Added standalone core bootstrap, bundled GPL/third-party license notices, public update manifest feed, and live terminal log drawer.',
      'Added persistent LTX restoration daemon, CUDA vectorized scanner, selective blur/mosaic artifact sampler, perceptual VMAF/XPSNR converter, and face identity lock.',
      'Organized Model Hub into collapsible categories with variation families and still-image restoration support.',
    ],
    bugFixes: [
      'Updated Kukkiri Hugging Face revision pin, persisted installed model roots, and surfaced Model Hub card errors.',
      'Fixed LTX window seam ghosting, persistent daemon low-memory retention, transient scanner mask shrinkage, torso blur continuity, and Kiyo v4 restoration artifacts.',
    ],
  },
  {
    version: '1.3.1',
    date: '2026-12-30',
    title: 'Full AI Model Wiring, NVENC, 5-Model MIT Whisper & Real-Media Hardening',
    summary: 'Connected every restoration, upscale, and subtitle engine end-to-end with NVENC hardware encoding and real-media stress fixes.',
    improvements: [
      'Wired full AI model roster including NVENC hardware encoding and 5 MIT-licensed Faster-Whisper subtitle models.',
      'Hardened media decoding, muxing, and VRAM cleanup under long real-media stress tests.',
    ],
    bugFixes: [
      'Fixed real-media stress regressions in frame timing, audio preservation, and GPU memory release between stages.',
    ],
  },
  {
    version: '1.3.0',
    date: '2026-12-30',
    title: 'Pro Reference Monitor UI Revamp',
    summary: 'Redesigned the workstation around a calibrated broadcast reference monitor layout.',
    improvements: [
      'Introduced Pro Reference Monitor workspace layout with dedicated preview transport and telemetry readouts.',
    ],
    bugFixes: [
      'Improved layout responsiveness and monitor viewport scaling across desktop resolutions.',
    ],
  },
  {
    version: '1.2.0',
    date: '2026-12-30',
    title: 'Pro Video Studio UI, Instant Per-Frame Preview & Saved Profiles',
    summary: 'Added real instant per-frame preview, reusable preset profiles, and 1-click local GPU setup.',
    improvements: [
      'Added real instant per-frame preview endpoint and comparison slider.',
      'Added saved Studio profiles and 1-click local GPU environment setup.',
    ],
    bugFixes: [
      'Stabilized local core connection handshake and preview frame caching.',
    ],
  },
  {
    version: '1.1.1',
    date: '2026-12-30',
    title: 'SHA-256 Integrity Parity, Drag-and-Drop MediaDropzone & Standalone Demosaic',
    summary: 'Hardened asset checksum parity and introduced drag-and-drop media intake with standalone demosaic mode.',
    improvements: [
      'Added drag-and-drop MediaDropzone video/image intake and Standalone Demosaic workflow.',
      'Upgraded UI styling for clearer workflow controls.',
    ],
    bugFixes: [
      'Fixed SHA-256 verification parity mismatches across downloaded assets.',
    ],
  },
  {
    version: '1.1.0',
    date: '2026-12-30',
    title: 'Upscale Pipeline Expansion & Local Model Hub',
    summary: 'Expanded local super-resolution pipelines and introduced unified model management.',
    improvements: [
      'Added local Model Hub discovery and verification alongside expanded super-resolution model support.',
    ],
    bugFixes: [
      'Fixed model path resolution and job status synchronization.',
    ],
  },
  {
    version: '1.0.0',
    date: '2026-12-30',
    title: 'Initial Local-First Video Restoration & Upscaling Release',
    summary: 'First public release of Nirmal Studio desktop shell and isolated local Python/CUDA Nirmal Core.',
    improvements: [
      'Offline local-first Tauri desktop shell paired with an isolated Python 3.12 + PyTorch CUDA core service.',
      'Foundational mosaic detection, video restoration, upscaling, and FFmpeg muxing pipeline.',
    ],
    bugFixes: [
      'Initial baseline release establishing Windows process isolation and local-only execution.',
    ],
  },
]

function parseSemver(version: string | null | undefined): [number, number, number] | null {
  if (!version) return null
  const clean = version.trim().replace(/^v/i, '')
  const match = /^(\d+)\.(\d+)\.(\d+)$/.exec(clean)
  if (!match) return null
  return [Number(match[1]), Number(match[2]), Number(match[3])]
}

export function compareVersions(a: string, b: string): number {
  const pa = parseSemver(a)
  const pb = parseSemver(b)
  if (!pa || !pb) return a.localeCompare(b)
  for (let i = 0; i < 3; i += 1) {
    if (pa[i]! !== pb[i]!) return pa[i]! - pb[i]!
  }
  return 0
}

/**
 * Turns a remote manifest `release_notes` string (multiline bullets, Markdown lines, or semicolon-
 * separated sentences) into clean, point-wise strings for rendering.
 */
export function parseReleaseNotesPoints(notes: string | null | undefined): string[] {
  if (!notes) return []
  const trimmed = notes.trim()
  if (!trimmed) return []
  const lines = trimmed
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith('#'))
  if (lines.length > 1) {
    return lines
      .map((line) => line.replace(/^[-*•]\s+/, '').trim())
      .filter((line) => line.length > 0)
  }
  // Single-line summary (e.g. "Nirmal Studio v2.0.2: A; B; C.")
  const withoutPrefix = trimmed.replace(/^Nirmal(?:\s+Studio)?\s+v?\d+\.\d+\.\d+\s*[:—-]\s*/i, '')
  const parts = withoutPrefix
    .split(/\s*;\s+/)
    .map((part) => part.trim())
    .filter((part) => part.length > 0)
  return parts.length > 0 ? parts : [trimmed]
}

export function formatShortDate(isoOrDate: string | null | undefined): string {
  if (!isoOrDate) return ''
  const match = /^(\d{4}-\d{2}-\d{2})/.exec(isoOrDate.trim())
  return match ? match[1]! : isoOrDate.trim()
}

/**
 * Merges the bundled full release history with an optional live remote update check so:
 * - A newer remote version not yet in the bundled list appears first as "Latest Update" with its parsed bullet points.
 * - Every version is labeled accurately relative to `currentVersion` and `targetVersion`.
 */
export function mergeReleaseHistoryWithRemote(options: {
  currentVersion: string
  targetVersion?: string | null
  remoteNotes?: string | null
  remotePublishedAt?: string | null
  history?: readonly ReleaseHistoryEntry[]
}): ResolvedReleaseEntry[] {
  const { currentVersion, targetVersion = null, remoteNotes = null, remotePublishedAt = null } = options
  const base = [...(options.history ?? RELEASE_HISTORY)]
  const cleanTarget = targetVersion?.trim().replace(/^v/i, '') || null
  const cleanCurrent = currentVersion.trim().replace(/^v/i, '')

  const remotePoints = parseReleaseNotesPoints(remoteNotes)
  const hasTargetInBase = cleanTarget ? base.some((entry) => compareVersions(entry.version, cleanTarget) === 0) : false

  const combined: Array<ReleaseHistoryEntry & { isRemoteOnly?: boolean }> = [...base]
  if (cleanTarget && !hasTargetInBase) {
    combined.unshift({
      version: cleanTarget,
      date: formatShortDate(remotePublishedAt) || 'Latest',
      title: `Nirmal Studio v${cleanTarget}`,
      summary: remotePoints[0] ?? 'New update available from the official Nirmal release feed.',
      improvements: remotePoints.length > 0 ? remotePoints : ['New desktop release available for download.'],
      bugFixes: [],
      isRemoteOnly: true,
    })
  } else if (cleanTarget && hasTargetInBase && remotePoints.length > 0) {
    const idx = combined.findIndex((entry) => compareVersions(entry.version, cleanTarget) === 0)
    if (idx >= 0 && combined[idx]!.improvements.length === 0) {
      combined[idx] = { ...combined[idx]!, improvements: remotePoints }
    }
  }

  combined.sort((a, b) => compareVersions(b.version, a.version))

  return combined.map((entry) => {
    let relation: ReleaseRelation
    if (cleanTarget && compareVersions(entry.version, cleanTarget) === 0 && compareVersions(entry.version, cleanCurrent) > 0) {
      relation = 'latest_update'
    } else if (compareVersions(entry.version, cleanCurrent) === 0) {
      relation = 'installed'
    } else if (compareVersions(entry.version, cleanCurrent) > 0) {
      relation = 'newer'
    } else {
      relation = 'earlier'
    }
    return { ...entry, relation }
  })
}
