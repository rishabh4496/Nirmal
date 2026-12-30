import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { FxSurface3D } from './FxSurface3D'

export type ModelCategory = 'all' | 'restoration' | 'detector' | 'upscale' | 'subtitle' | 'lora'

export interface BackendDownloadState {
  state?: string | null
  bytes_done?: number | null
  bytes_total?: number | null
  percent?: number | null
  reason_code?: string | null
  reason?: string | null
  started_at?: string | null
  finished_at?: string | null
}

export interface RawHubModelItem {
  model_id: string
  display_name?: string | null
  category?: string | null
  license_id?: string | null
  license_label?: string | null
  license_status?: string | null
  installed?: boolean | null
  verified?: boolean | null
  ready?: boolean | null
  requires_hf_token?: boolean | null
  size_label?: string | null
  size_bytes?: number | null
  vram_badge?: HubModelEntry['vram_badge'] | null
  sha256_badge?: string | null
  sha256?: string | null
  local_path?: string | null
  download_supported?: boolean | null
  download?: BackendDownloadState | null
  download_state?: string | BackendDownloadState | null
  download_percent?: number | null
  download_id?: string | null
  description?: string | null
  reason_code?: string | null
  reason?: string | null
}

export interface HubModelEntry {
  model_id: string
  display_name: string
  category: Exclude<ModelCategory, 'all'>
  license_id: string | null
  license_label: string
  license_status: string
  installed: boolean
  verified: boolean
  ready: boolean
  requires_hf_token: boolean
  size_label: string
  vram_badge: '6 GB Safe' | '12 GB FP8'
  sha256_badge: string
  local_path: string | null
  download_supported: boolean
  download_state: string
  download_percent: number
  download_bytes_done?: number | null
  download_bytes_total?: number | null
  download_id?: string | null
  description: string
  reason_code?: string | null
  reason?: string | null
}

const VALID_CATEGORIES = new Set<Exclude<ModelCategory, 'all'>>([
  'restoration',
  'detector',
  'upscale',
  'subtitle',
  'lora',
])

function normalizeCategory(
  rawCategory: string | null | undefined,
  fallback: Exclude<ModelCategory, 'all'>,
): Exclude<ModelCategory, 'all'> {
  const normalized = (rawCategory ?? '').trim().toLowerCase()
  switch (normalized) {
    case 'restoration':
    case 'restore':
    case 'demosaic':
    case 'de-mosaic':
      return 'restoration'
    case 'detector':
    case 'detectors':
      return 'detector'
    case 'upscale':
    case 'upscaler':
    case 'upscalers':
      return 'upscale'
    case 'subtitle':
    case 'subtitles':
      return 'subtitle'
    case 'lora':
    case 'loras':
      return 'lora'
    default:
      return VALID_CATEGORIES.has(fallback) ? fallback : 'restoration'
  }
}

export function formatByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let value = bytes
  let unitIndex = 0
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024
    unitIndex += 1
  }
  const rounded = unitIndex === 0 ? Math.round(value).toString() : value.toFixed(value >= 100 ? 0 : 1)
  return `${rounded} ${units[unitIndex]}`
}

function clampPercent(value: number): number {
  if (!Number.isFinite(value)) return 0
  return Math.round(Math.min(100, Math.max(0, value)) * 100) / 100
}

function extractDownloadSnapshot(
  incoming: RawHubModelItem,
  existing?: HubModelEntry,
): {
  state: string
  percent: number
  bytesDone: number | null
  bytesTotal: number | null
  reasonCode: string | null
  reason: string | null
} {
  const nested =
    incoming.download && typeof incoming.download === 'object'
      ? incoming.download
      : incoming.download_state && typeof incoming.download_state === 'object'
        ? incoming.download_state
        : null

  if (nested) {
    const state =
      typeof nested.state === 'string' && nested.state.trim()
        ? nested.state.trim().toLowerCase()
        : existing?.download_state ?? 'idle'
    const bytesDone = typeof nested.bytes_done === 'number' && Number.isFinite(nested.bytes_done)
      ? nested.bytes_done
      : null
    const bytesTotal = typeof nested.bytes_total === 'number' && Number.isFinite(nested.bytes_total)
      ? nested.bytes_total
      : null
    let percent = 0
    if (typeof nested.percent === 'number' && Number.isFinite(nested.percent)) {
      percent = clampPercent(nested.percent)
    } else if (bytesTotal !== null && bytesTotal > 0 && bytesDone !== null) {
      percent = clampPercent((bytesDone / bytesTotal) * 100)
    } else if (typeof incoming.download_percent === 'number' && Number.isFinite(incoming.download_percent)) {
      percent = clampPercent(incoming.download_percent)
    } else if (state === 'completed') {
      percent = 100
    }
    return {
      state,
      percent,
      bytesDone,
      bytesTotal,
      reasonCode: typeof nested.reason_code === 'string' ? nested.reason_code : null,
      reason: typeof nested.reason === 'string' ? nested.reason : null,
    }
  }

  const state =
    typeof incoming.download_state === 'string' && incoming.download_state.trim()
      ? incoming.download_state.trim().toLowerCase()
      : existing?.download_state ?? 'idle'
  const percent =
    typeof incoming.download_percent === 'number' && Number.isFinite(incoming.download_percent)
      ? clampPercent(incoming.download_percent)
      : state === 'completed'
        ? 100
        : existing?.download_percent ?? 0

  return {
    state,
    percent,
    bytesDone: existing?.download_bytes_done ?? null,
    bytesTotal: existing?.download_bytes_total ?? null,
    reasonCode: null,
    reason: null,
  }
}

export function normalizeHubItem(
  incoming: RawHubModelItem,
  existing?: HubModelEntry,
): HubModelEntry {
  const category = normalizeCategory(incoming.category, existing?.category ?? 'restoration')
  const download = extractDownloadSnapshot(incoming, existing)
  const displayName =
    typeof incoming.display_name === 'string' && incoming.display_name.trim()
      ? incoming.display_name
      : existing?.display_name ?? incoming.model_id
  const licenseLabel =
    typeof incoming.license_label === 'string' && incoming.license_label.trim()
      ? incoming.license_label
      : existing?.license_label ?? 'Unverified'
  const sizeLabel =
    typeof incoming.size_label === 'string' && incoming.size_label.trim()
      ? incoming.size_label
      : existing?.size_label ??
        (typeof incoming.size_bytes === 'number' && incoming.size_bytes > 0
          ? formatByteSize(incoming.size_bytes)
          : 'Verified Artifact')
  const sha256Badge =
    typeof incoming.sha256_badge === 'string' && incoming.sha256_badge.trim()
      ? incoming.sha256_badge
      : existing?.sha256_badge ??
        (typeof incoming.sha256 === 'string' && incoming.sha256.trim().length >= 12
          ? `SHA-256 ${incoming.sha256.slice(0, 8)}…${incoming.sha256.slice(-4)}`
          : 'Pending verification')

  return {
    model_id: incoming.model_id,
    display_name: displayName,
    category,
    license_id:
      incoming.license_id !== undefined ? incoming.license_id : (existing?.license_id ?? null),
    license_label: licenseLabel,
    license_status:
      typeof incoming.license_status === 'string' && incoming.license_status.trim()
        ? incoming.license_status
        : existing?.license_status ?? 'unverified',
    installed:
      typeof incoming.installed === 'boolean' ? incoming.installed : (existing?.installed ?? false),
    verified:
      typeof incoming.verified === 'boolean' ? incoming.verified : (existing?.verified ?? false),
    ready: typeof incoming.ready === 'boolean' ? incoming.ready : (existing?.ready ?? false),
    requires_hf_token:
      typeof incoming.requires_hf_token === 'boolean'
        ? incoming.requires_hf_token
        : (existing?.requires_hf_token ?? false),
    size_label: sizeLabel,
    vram_badge: incoming.vram_badge ?? existing?.vram_badge ?? '6 GB Safe',
    sha256_badge: sha256Badge,
    local_path:
      incoming.local_path !== undefined ? incoming.local_path : (existing?.local_path ?? null),
    download_supported:
      typeof incoming.download_supported === 'boolean'
        ? incoming.download_supported
        : (existing?.download_supported ?? true),
    download_state: download.state,
    download_percent: download.percent,
    download_bytes_done: download.bytesDone,
    download_bytes_total: download.bytesTotal,
    download_id:
      incoming.download_id !== undefined ? incoming.download_id : (existing?.download_id ?? null),
    description:
      typeof incoming.description === 'string' && incoming.description.trim()
        ? incoming.description
        : existing?.description ?? '',
    reason_code:
      incoming.reason_code !== undefined
        ? incoming.reason_code
        : (download.reasonCode ?? existing?.reason_code ?? null),
    reason:
      incoming.reason !== undefined
        ? incoming.reason
        : (download.reason ?? existing?.reason ?? null),
  }
}

export function getModelStatusBadge(
  model: Pick<HubModelEntry, 'installed' | 'verified' | 'ready' | 'download_state'>,
): { label: string; tone: 'ready' | 'primary' | 'warning' | 'neutral' } {
  if (model.download_state === 'downloading') {
    return { label: 'Downloading…', tone: 'primary' }
  }
  if (model.download_state === 'verifying') {
    return { label: 'Verifying SHA-256…', tone: 'primary' }
  }
  if (model.ready) {
    return { label: '● Ready', tone: 'ready' }
  }
  if (model.verified) {
    return { label: '◐ Verified (Runtime Needed)', tone: 'warning' }
  }
  if (model.installed) {
    return { label: '◐ Downloaded', tone: 'primary' }
  }
  return { label: '○ Not Installed', tone: 'neutral' }
}

export interface CustomLoraItem {
  name: string
  path: string
  weight: number
  enabled: boolean
  sha256: string | null
}

export const MODEL_HUB_CATEGORIES: ReadonlyArray<{ id: ModelCategory; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'restoration', label: 'De-Mosaic / LTX' },
  { id: 'detector', label: 'Detectors' },
  { id: 'upscale', label: 'Upscalers' },
  { id: 'subtitle', label: 'Subtitles' },
  { id: 'lora', label: 'LoRA' },
]

export const BUILTIN_MODEL_CATALOG: HubModelEntry[] = [
  {
    model_id: 'kiyo-ltx-v1.2',
    display_name: 'Kiyo LTX v1.2 (Default Generative)',
    category: 'restoration',
    license_id: 'LTX-2.x-Community',
    license_label: 'LTX-2.x Community — Non-Commercial',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '~17.0 GB (Auto-import from Kukkiri)',
    vram_badge: '12 GB FP8',
    sha256_badge: 'SHA-256 43e7d04b…bfb09',
    local_path: 'F:\\kukkiri\\models\\ltx-v1.2',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Merged video-only LTX-2.5 22B distilled + 128-rank temporal de-pixelation LoRA with 8-frame tail reflect padding.',
  },
  {
    model_id: 'rfdetr-seg-medium',
    display_name: 'RF-DETR Seg Medium v2',
    category: 'detector',
    license_id: 'GPL-3.0-only',
    license_label: 'GPL-3.0-only + NVIDIA Exception / Apache-2.0 base',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '141 MB + FP16 ONNX/TRT',
    vram_badge: '6 GB Safe',
    sha256_badge: 'SHA-256 43a37ca6…1327',
    local_path: 'F:\\kukkiri\\models\\ltx-v1.2\\detector.safetensors',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Stage 1 mosaic block detector + Stage 3 residual verifier paired with zero-training FFT/Laplacian prior-demosaic detector.',
  },
  {
    model_id: 'fast.realesrgan-x4plus',
    display_name: 'Real-ESRGAN x4plus (Safetensors)',
    category: 'upscale',
    license_id: 'BSD-3-Clause',
    license_label: 'BSD-3-Clause',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '63.8 MB',
    vram_badge: '6 GB Safe',
    sha256_badge: 'SHA-256 Pinned (Comfy-Org)',
    local_path: 'nirmal-core/models/upscale/RealESRGAN_x4plus.safetensors',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Pinned Comfy-Org/Real-ESRGAN RRDBNet 4× safetensors weights running on Spandrel CUDA.',
  },
  {
    model_id: 'fast.span',
    display_name: '4xNomosUni SPAN (Ultra-Fast)',
    category: 'upscale',
    license_id: 'CC-BY-4.0',
    license_label: 'CC-BY-4.0 / Apache-2.0',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '4.3 MB',
    vram_badge: '6 GB Safe',
    sha256_badge: 'SHA-256 Pinned',
    local_path: 'nirmal-core/models/upscale/4xNomosUni_span_multijpg.safetensors',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Ultra-fast 4× SPAN architecture optimized for compressed video and low-VRAM RTX 3060 6 GB workflows.',
  },
  {
    model_id: 'fast.realplksr',
    display_name: '4x WebPhoto RealPLKSR',
    category: 'upscale',
    license_id: 'Apache-2.0',
    license_label: 'Apache-2.0',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '28.2 MB',
    vram_badge: '6 GB Safe',
    sha256_badge: 'SHA-256 Pinned',
    local_path: 'nirmal-core/models/upscale/4x_webphoto_realplksr.safetensors',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Clean-provenance Apache-2.0 PLKSR super-resolution model for sharp texture & compression recovery.',
  },
  {
    model_id: 'faster-whisper-small',
    display_name: 'Faster-Whisper Small (English + Translation)',
    category: 'subtitle',
    license_id: 'MIT',
    license_label: 'MIT',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '461 MB',
    vram_badge: '6 GB Safe',
    sha256_badge: 'SHA-256 Pinned (Systran)',
    local_path: 'nirmal-core/models/subtitles/faster-whisper-small',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Pinned Systran CTranslate2 checkpoint with automatic language detection, English translation, and lossless subtitle muxing.',
  },
  {
    model_id: 'open-jasna-ltx',
    display_name: 'Open-Jasna LTX / PH-SR Studio',
    category: 'restoration',
    license_id: 'LTX-2.x-Community',
    license_label: 'LTX-2.x Community — Non-Commercial',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
    requires_hf_token: false,
    size_label: '~15.7 GB',
    vram_badge: '12 GB FP8',
    sha256_badge: 'Repo fe7b38bc (Pin on fetch)',
    local_path: null,
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Alternate all-region generative LTX model with 121-frame / 17-frame temporal overlap for long continuous scenes.',
  },
  {
    model_id: 'seedvr2-3b',
    display_name: 'SeedVR2-3B (One-Step Diffusion Rescue)',
    category: 'restoration',
    license_id: 'Apache-2.0',
    license_label: 'Apache-2.0',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
    requires_hf_token: false,
    size_label: '~14.5 GB',
    vram_badge: '12 GB FP8',
    sha256_badge: 'SHA-256 6bcc5ac5…604b',
    local_path: null,
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Single-step adversarial diffusion video restoration using Windows pure-PyTorch normalization (zero Linux apex).',
  },
  {
    model_id: 'flashvsr-plus',
    display_name: 'FlashVSR+ (Streaming Diffusion VSR)',
    category: 'upscale',
    license_id: 'Apache-2.0',
    license_label: 'Apache-2.0',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
    requires_hf_token: false,
    size_label: '~7.3 GB',
    vram_badge: '6 GB Safe',
    sha256_badge: 'SHA-256 7862b921…ec8b',
    local_path: null,
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Windows-safe PyTorch SDPA (--hardware-profile generic) streaming VSR with mod-128 tiling and --decode-every 8.',
  },
  {
    model_id: 'ltx-2.5-ic-loras',
    display_name: 'Official Lightricks LTX-2.5 IC-LoRAs',
    category: 'lora',
    license_id: 'LTX-2.x-Community',
    license_label: 'LTX-2.x Community — Gated HF Token',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
    requires_hf_token: true,
    size_label: 'Quantized FP8/INT8 IC-LoRAs',
    vram_badge: '12 GB FP8',
    sha256_badge: 'Auth SHA-256 on fetch',
    local_path: null,
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Deblur, Restore, Decompression, and Refine-Details IC-LoRAs with stage-1 reference anchoring (requires HF_TOKEN).',
  },
  {
    model_id: 'kiyo-v4',
    display_name: 'Kiyo v4 (BasicVSR++ TensorRT Fast)',
    category: 'restoration',
    license_id: 'GPL-3.0-only',
    license_label: 'GPL-3.0-only + NVIDIA Exception / Apache-2.0',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '39 MB',
    vram_badge: '6 GB Safe',
    sha256_badge: 'SHA-256 c7480977…f766',
    local_path: 'F:\\kukkiri\\models\\ltx-v1.2\\restorer.safetensors',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Fast classic BasicVSR++ TensorRT restorer for rapid preview passes and lightweight GPU restoration.',
  },
]

const M3_HUB_CSS = `
.m3-hub-scope {
  --m3-surface-container: rgba(18, 27, 46, 0.88);
  --m3-surface-container-high: rgba(26, 38, 64, 0.92);
  --m3-on-surface: #eef4ff;
  --m3-on-surface-variant: #a8b8d4;
  --m3-outline: rgba(148, 185, 255, 0.22);
  --m3-outline-strong: rgba(56, 217, 255, 0.56);
  --m3-primary: #38d9ff;
  --m3-on-primary: #04212b;
  --m3-primary-container: rgba(34, 211, 238, 0.18);
  --m3-on-primary-container: #b7f5ff;
  --m3-secondary-container: rgba(139, 92, 246, 0.2);
  --m3-on-secondary-container: #e4dcff;
  --m3-tertiary-container: rgba(16, 185, 129, 0.18);
  --m3-on-tertiary-container: #a7f3d0;
  --m3-warning-container: rgba(245, 158, 11, 0.18);
  --m3-on-warning-container: #fde68a;
  --m3-error-container: rgba(244, 63, 94, 0.18);
  --m3-on-error-container: #fecdd3;
  --m3-input-bg: rgba(7, 12, 24, 0.78);
  --m3-switch-track: #2e3e5c;
  display: flex;
  flex-direction: column;
  gap: 18px;
  color: var(--m3-on-surface);
}

html[data-nirmal-theme="paper"] .m3-hub-scope {
  --m3-surface-container: #ffffff;
  --m3-surface-container-high: #edf2f8;
  --m3-on-surface: #0f172a;
  --m3-on-surface-variant: #3b4b63;
  --m3-outline: rgba(15, 23, 42, 0.15);
  --m3-outline-strong: rgba(8, 127, 155, 0.52);
  --m3-primary: #087f9b;
  --m3-on-primary: #ffffff;
  --m3-primary-container: #d8f3fa;
  --m3-on-primary-container: #064152;
  --m3-secondary-container: #ece6ff;
  --m3-on-secondary-container: #2e1576;
  --m3-tertiary-container: #d7f6ea;
  --m3-on-tertiary-container: #064e3b;
  --m3-warning-container: #fef3c7;
  --m3-on-warning-container: #78350f;
  --m3-error-container: #ffe4e6;
  --m3-on-error-container: #881337;
  --m3-input-bg: #f8fafc;
  --m3-switch-track: #cbd5e1;
}

.m3-hub-filter-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border-radius: 22px;
  background: var(--m3-surface-container-high);
  border: 1px solid var(--m3-outline);
}

.m3-hub-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.m3-hub-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 8px 14px;
  border-radius: 999px;
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container);
  color: var(--m3-on-surface-variant);
  font-size: 0.8rem;
  font-weight: 700;
  cursor: pointer;
  transition: transform 200ms cubic-bezier(0.2, 0.9, 0.25, 1.2), background 180ms ease, border-color 180ms ease, color 180ms ease;
}

.m3-hub-chip:hover {
  transform: translateY(-1px);
  color: var(--m3-on-surface);
  border-color: var(--m3-outline-strong);
}

.m3-hub-chip-active {
  background: var(--m3-primary);
  border-color: var(--m3-primary);
  color: var(--m3-on-primary);
}

.m3-hub-filter-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  flex: 1 1 280px;
  justify-content: flex-end;
}

.m3-hub-search {
  flex: 1 1 220px;
  max-width: 320px;
  padding: 9px 14px;
  border-radius: 999px;
  border: 1px solid var(--m3-outline);
  background: var(--m3-input-bg);
  color: var(--m3-on-surface);
  font-size: 0.84rem;
}

.m3-model-reason {
  margin: 0 0 8px;
  font-size: 0.74rem;
  color: var(--m3-on-warning-container);
  background: var(--m3-warning-container);
  padding: 4px 10px;
  border-radius: 10px;
}

.m3-progress-meta {
  display: flex;
  justify-content: space-between;
  font-size: 0.72rem;
  color: var(--m3-on-surface-variant);
  margin-bottom: 4px;
}

.m3-hub-search:focus {
  outline: none;
  border-color: var(--m3-primary);
  box-shadow: 0 0 0 3px var(--m3-primary-container);
}

.m3-hub-card-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 10px;
}

.m3-tonal-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.01em;
}

.m3-tonal-ready {
  background: var(--m3-tertiary-container);
  color: var(--m3-on-tertiary-container);
}

.m3-tonal-primary {
  background: var(--m3-primary-container);
  color: var(--m3-on-primary-container);
}

.m3-tonal-secondary {
  background: var(--m3-secondary-container);
  color: var(--m3-on-secondary-container);
}

.m3-tonal-warning {
  background: var(--m3-warning-container);
  color: var(--m3-on-warning-container);
}

.m3-tonal-neutral {
  background: var(--m3-surface-container-high);
  color: var(--m3-on-surface-variant);
  border: 1px solid var(--m3-outline);
}

.m3-hub-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 8px 14px;
  border-radius: 999px;
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container-high);
  color: var(--m3-on-surface);
  font-size: 0.8rem;
  font-weight: 700;
  cursor: pointer;
  transition: transform 200ms cubic-bezier(0.2, 0.9, 0.25, 1.2), border-color 180ms ease;
}

.m3-hub-btn:hover:not(:disabled) {
  transform: translateY(-1px);
  border-color: var(--m3-outline-strong);
}

.m3-hub-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.m3-hub-btn-primary {
  background: var(--m3-primary);
  border-color: var(--m3-primary);
  color: var(--m3-on-primary);
}

.m3-hub-btn-danger {
  background: var(--m3-error-container);
  border-color: transparent;
  color: var(--m3-on-error-container);
}

.m3-hub-input {
  padding: 9px 13px;
  border-radius: 14px;
  border: 1px solid var(--m3-outline);
  background: var(--m3-input-bg);
  color: var(--m3-on-surface);
  font-size: 0.84rem;
}

.m3-hub-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.m3-lora-row-m3 {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 14px;
  border-radius: 18px;
  background: var(--m3-surface-container);
  border: 1px solid var(--m3-outline);
}

.m3-lora-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}

.m3-lora-icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 30px;
  height: 30px;
  border-radius: 999px;
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container-high);
  color: var(--m3-on-surface);
  font-size: 0.82rem;
  font-weight: 800;
  cursor: pointer;
}

.m3-lora-icon-btn:hover:not(:disabled) {
  border-color: var(--m3-outline-strong);
}

.m3-lora-icon-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.m3-lora-icon-btn-remove {
  background: var(--m3-error-container);
  color: var(--m3-on-error-container);
  border-color: transparent;
}

.m3-lora-slider-wrap {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 0.78rem;
  color: var(--m3-on-surface-variant);
}

.m3-lora-slider-wrap input[type="range"] {
  accent-color: var(--m3-primary);
}

.m3-hub-empty {
  padding: 26px;
  border-radius: 20px;
  border: 1px dashed var(--m3-outline);
  background: var(--m3-surface-container);
  text-align: center;
  color: var(--m3-on-surface-variant);
}

.m3-hub-scope .nle-model-title,
.m3-hub-scope h4 {
  color: var(--m3-on-surface);
}

.m3-hub-scope .nle-model-desc,
.m3-hub-scope .nle-muted-text,
.m3-hub-scope .nle-model-meta,
.m3-hub-scope .nle-check-inline small {
  color: var(--m3-on-surface-variant);
}

@media (prefers-reduced-motion: reduce) {
  .m3-hub-scope * {
    transition: none !important;
  }
}

html[data-nirmal-lite="on"] .m3-hub-scope *,
html[data-nirmal-gpu-saver="active"] .m3-hub-scope * {
  transition: none !important;
  box-shadow: none !important;
}
`

export interface ModelHubPanelProps {
  coreBaseUrl: string | null
  sessionToken: string | null
  coreConnected: boolean
  initialCategory?: ModelCategory
  initialSearch?: string
}

export function ModelHubPanel({
  coreBaseUrl,
  sessionToken,
  coreConnected,
  initialCategory = 'all',
  initialSearch = '',
}: ModelHubPanelProps) {
  const [category, setCategory] = useState<ModelCategory>(initialCategory)
  const [searchQuery, setSearchQuery] = useState(initialSearch)
  const [models, setModels] = useState<HubModelEntry[]>(BUILTIN_MODEL_CATALOG)
  const [kukkiriRoot, setKukkiriRoot] = useState('F:\\kukkiri\\models')
  const [hfTokenInput, setHfTokenInput] = useState('')
  const [hfTokenSaved, setHfTokenSaved] = useState(false)
  const [statusMessage, setStatusMessage] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [busyModelId, setBusyModelId] = useState<string | null>(null)
  const modelsRef = useRef<HubModelEntry[]>(models)
  modelsRef.current = models
  const abortControllersRef = useRef<Record<string, AbortController>>({})
  const [loraPathInput, setLoraPathInput] = useState('')
  const [customLoras, setCustomLoras] = useState<CustomLoraItem[]>([
    {
      name: 'ltx-v1.2-lora.safetensors (Default 128-Rank)',
      path: 'F:\\kukkiri\\models\\ltx-v1.2\\ltx-v1.2-lora.safetensors',
      weight: 1.05,
      enabled: true,
      sha256: '78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4',
    },
  ])

  useEffect(() => {
    const controllers = abortControllersRef.current
    return () => {
      for (const controller of Object.values(controllers)) {
        controller.abort()
      }
    }
  }, [])

  const authHeaders = useMemo(
    () =>
      sessionToken
        ? {
            Authorization: `Bearer ${sessionToken}`,
            'Content-Type': 'application/json',
          }
        : null,
    [sessionToken],
  )

  const refreshHub = useCallback(async (options?: { announce?: boolean }) => {
    if (!coreConnected || !coreBaseUrl || !authHeaders) {
      if (options?.announce) {
        setStatusMessage('Core runtime is not connected. Showing built-in catalog metadata.')
      }
      return
    }
    setRefreshing(true)
    try {
      const response = await fetch(`${coreBaseUrl}/api/v1/models/hub`, { headers: authHeaders })
      if (response.ok) {
        const payload = (await response.json()) as {
          items?: RawHubModelItem[]
          models?: RawHubModelItem[]
        }
        const incomingModels = Array.isArray(payload.items)
          ? payload.items
          : Array.isArray(payload.models)
            ? payload.models
            : []
        if (incomingModels.length > 0) {
          let readyCount = 0
          let syncedCount = 0
          setModels((prev) => {
            const byId = new Map(prev.map((m) => [m.model_id, m]))
            const merged = new Map<string, HubModelEntry>()
            for (const base of prev) {
              merged.set(base.model_id, base)
            }
            for (const incoming of incomingModels) {
              if (!incoming?.model_id) continue
              const normalized = normalizeHubItem(incoming, byId.get(incoming.model_id))
              merged.set(normalized.model_id, normalized)
              syncedCount += 1
              if (normalized.ready) readyCount += 1
            }
            return [...merged.values()]
          })
          if (options?.announce) {
            setStatusMessage(`Synced ${syncedCount} model(s) from Nirmal Core (${readyCount} ready).`)
          }
        } else if (options?.announce) {
          setStatusMessage('Nirmal Core returned an empty model hub catalog.')
        }
      } else if (options?.announce) {
        setStatusMessage(`Failed to refresh model hub (HTTP ${response.status}).`)
      }
    } catch {
      if (options?.announce) {
        setStatusMessage('Could not reach Nirmal Core to refresh the model hub.')
      }
    }

    try {
      const loraRes = await fetch(`${coreBaseUrl}/api/v1/models/lora`, { headers: authHeaders })
      if (loraRes.ok) {
        type RawLoraItem = Partial<CustomLoraItem> & { registered?: boolean; verified?: boolean }
        const loraPayload = (await loraRes.json()) as {
          loras?: RawLoraItem[]
        }
        if (Array.isArray(loraPayload.loras) && loraPayload.loras.length > 0) {
          setCustomLoras((prev) => {
            const existingByPath = new Map(prev.map((item) => [item.path.toLowerCase(), item]))
            return loraPayload.loras!
              .filter(
                (item): item is RawLoraItem & { path: string } =>
                  typeof item.path === 'string' && item.path.length > 0,
              )
              .map((item) => {
                const prior = existingByPath.get(item.path.toLowerCase())
                return {
                  name: item.name ?? prior?.name ?? item.path.split(/[\\/]/).pop() ?? item.path,
                  path: item.path,
                  weight: typeof item.weight === 'number' ? item.weight : (prior?.weight ?? 1.0),
                  enabled:
                    typeof item.enabled === 'boolean'
                      ? item.enabled
                      : (prior?.enabled ?? Boolean(item.registered && item.verified)),
                  sha256: item.sha256 ?? prior?.sha256 ?? null,
                }
              })
          })
        }
      }
    } catch {
      // Keep local LoRA stack when endpoint is unavailable
    } finally {
      setRefreshing(false)
    }
  }, [authHeaders, coreBaseUrl, coreConnected])

  useEffect(() => {
    void refreshHub()
  }, [refreshHub])

  const activePollingIds = useMemo(
    () =>
      models
        .filter((m) => m.download_state === 'downloading' || m.download_state === 'verifying')
        .map((m) => m.model_id),
    [models],
  )
  const activePollingKey = activePollingIds.join('|')

  useEffect(() => {
    if (!coreConnected || !coreBaseUrl || !authHeaders || activePollingIds.length === 0) return
    let cancelled = false

    const pollOnce = async () => {
      let needsHubRefresh = false
      for (const modelId of activePollingIds) {
        try {
          const res = await fetch(
            `${coreBaseUrl}/api/v1/models/${encodeURIComponent(modelId)}/download`,
            { headers: authHeaders },
          )
          if (!res.ok || cancelled) continue
          const data = (await res.json().catch(() => ({}))) as {
            model_id?: string
            download?: BackendDownloadState
            download_state?: string | BackendDownloadState
          }
          const incomingState = data.download ?? data.download_state
          if (!incomingState) continue
          const current = modelsRef.current.find((m) => m.model_id === modelId)
          const updated = normalizeHubItem(
            {
              model_id: modelId,
              download: typeof incomingState === 'object' ? incomingState : undefined,
              download_state: incomingState,
            },
            current,
          )
          setModels((prev) =>
            prev.map((m) => (m.model_id === modelId ? updated : m)),
          )
          if (updated.download_state !== 'downloading' && updated.download_state !== 'verifying') {
            needsHubRefresh = true
            const terminalReason = updated.reason ?? updated.reason_code ?? null
            setStatusMessage(
              updated.download_state === 'completed'
                ? `Completed download & SHA-256 verification for ${modelId}.`
                : `Download for ${modelId} ended with status: ${updated.download_state}${terminalReason ? ` (${terminalReason})` : ''}.`,
            )
          }
        } catch {
          // Retry on next poll interval
        }
      }
      if (needsHubRefresh && !cancelled) {
        await refreshHub()
      }
    }

    const timer = setInterval(() => {
      void pollOnce()
    }, 1200)

    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [activePollingIds, activePollingKey, authHeaders, coreBaseUrl, coreConnected, refreshHub])

  const handleDownloadModel = useCallback(
    async (modelId: string) => {
      if (!coreConnected || !coreBaseUrl || !authHeaders) {
        setStatusMessage(
          `Core runtime is not connected in browser preview. Launch Nirmal Studio desktop or run scripts/bootstrap_cuda_env.ps1 -DownloadModels to fetch ${modelId}.`,
        )
        return
      }
      const controller = new AbortController()
      abortControllersRef.current[modelId] = controller
      setBusyModelId(modelId)
      setModels((prev) =>
        prev.map((m) =>
          m.model_id === modelId
            ? { ...m, download_state: 'downloading', download_percent: Math.max(m.download_percent, 0) }
            : m,
        ),
      )
      setStatusMessage(`Starting pinned SHA-256 download for ${modelId}…`)
      try {
        const res = await fetch(`${coreBaseUrl}/api/v1/models/${encodeURIComponent(modelId)}/download`, {
          method: 'POST',
          headers: authHeaders,
          body: JSON.stringify({}),
          signal: controller.signal,
        })
        const data = (await res.json().catch(() => ({}))) as {
          message?: string
          status?: string
          download?: BackendDownloadState
          download_state?: string | BackendDownloadState
          error?: { message?: string }
        }
        if (!res.ok) {
          setModels((prev) =>
            prev.map((m) =>
              m.model_id === modelId ? { ...m, download_state: 'idle', download_percent: 0 } : m,
            ),
          )
          setStatusMessage(data.error?.message ?? `Download request failed (${res.status}) for ${modelId}.`)
        } else {
          const snapshot = data.download ?? data.download_state
          if (snapshot) {
            setModels((prev) =>
              prev.map((m) =>
                m.model_id === modelId
                  ? normalizeHubItem(
                      {
                        model_id: modelId,
                        download: typeof snapshot === 'object' ? snapshot : undefined,
                        download_state: snapshot,
                      },
                      m,
                    )
                  : m,
              ),
            )
          }
          setStatusMessage(data.message ?? `Download ${data.status ?? 'started'} for ${modelId}.`)
          await refreshHub()
        }
      } catch (err) {
        if ((err as Error)?.name === 'AbortError') {
          setStatusMessage(`Cancelled download request for ${modelId}.`)
        } else {
          setStatusMessage(`Network error starting download for ${modelId}: ${String(err)}`)
        }
        setModels((prev) =>
          prev.map((m) =>
            m.model_id === modelId ? { ...m, download_state: 'idle', download_percent: 0 } : m,
          ),
        )
      } finally {
        delete abortControllersRef.current[modelId]
        setBusyModelId((cur) => (cur === modelId ? null : cur))
      }
    },
    [authHeaders, coreBaseUrl, coreConnected, refreshHub],
  )

  const handleCancelDownload = useCallback(
    async (modelId: string) => {
      const controller = abortControllersRef.current[modelId]
      if (controller) {
        controller.abort()
        delete abortControllersRef.current[modelId]
      }
      if (coreConnected && coreBaseUrl && authHeaders) {
        try {
          await fetch(
            `${coreBaseUrl}/api/v1/models/${encodeURIComponent(modelId)}/download/cancel`,
            {
              method: 'POST',
              headers: authHeaders,
            },
          )
        } catch {
          // Best-effort cancellation
        }
      }
      setBusyModelId((cur) => (cur === modelId ? null : cur))
      setModels((prev) =>
        prev.map((m) =>
          m.model_id === modelId ? { ...m, download_state: 'cancelled', download_percent: 0 } : m,
        ),
      )
      setStatusMessage(`Cancelled active download for ${modelId}.`)
      if (coreConnected && coreBaseUrl && authHeaders) {
        await refreshHub()
      }
    },
    [authHeaders, coreBaseUrl, coreConnected, refreshHub],
  )

  const handleImportKukkiri = useCallback(async () => {
    if (!coreConnected || !coreBaseUrl || !authHeaders) {
      setStatusMessage(`Read-only Kukkiri root configured: ${kukkiriRoot}. Connect to Nirmal Core to run live SHA-256 adoption.`)
      return
    }
    setStatusMessage(`Scanning ${kukkiriRoot} read-only and verifying SHA-256 pins…`)
    try {
      const res = await fetch(`${coreBaseUrl}/api/v1/models/import-kukkiri`, {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({ root_path: kukkiriRoot }),
      })
      const data = (await res.json().catch(() => ({}))) as {
        matched_count?: number
        summary?: {
          files?: number
          sha256_matched_registry_pins?: number
          restoration_ready?: boolean
          restoration_reason_code?: string | null
        }
        error?: { message?: string }
      }
      if (!res.ok) {
        setStatusMessage(data.error?.message ?? `Kukkiri import failed (${res.status}).`)
      } else {
        const matchedPins = data.summary?.sha256_matched_registry_pins ?? data.matched_count ?? 0
        const readyNote = data.summary
          ? data.summary.restoration_ready
            ? ' Restoration runtime ready.'
            : data.summary.restoration_reason_code
              ? ` Runtime needed: ${data.summary.restoration_reason_code}.`
              : ''
          : ''
        setStatusMessage(
          `Adopted Kukkiri weights read-only from ${kukkiriRoot} (${matchedPins} SHA-256 pin(s) verified).${readyNote}`,
        )
        await refreshHub()
      }
    } catch (err) {
      setStatusMessage(`Kukkiri import error: ${String(err)}`)
    }
  }, [authHeaders, coreBaseUrl, coreConnected, kukkiriRoot, refreshHub])

  const handleSaveHfToken = useCallback(async () => {
    const trimmed = hfTokenInput.trim()
    if (!trimmed) return
    if (coreConnected && coreBaseUrl && authHeaders) {
      try {
        const res = await fetch(`${coreBaseUrl}/api/v1/credentials/huggingface`, {
          method: 'PUT',
          headers: authHeaders,
          body: JSON.stringify({ token: trimmed }),
        })
        if (res.ok) {
          setHfTokenSaved(true)
          setHfTokenInput('')
          setStatusMessage('Hugging Face token stored securely in session for gated LTX-2.5 IC-LoRAs.')
          return
        }
      } catch {
        // fall through
      }
    }
    setHfTokenSaved(true)
    setHfTokenInput('')
    setStatusMessage('HF_TOKEN staged locally; connect core to authenticate gated Lightricks LTX-2.5 IC-LoRA downloads.')
  }, [authHeaders, coreBaseUrl, coreConnected, hfTokenInput])

  const handleAddCustomLora = useCallback(async () => {
    const trimmed = loraPathInput.trim()
    if (!trimmed) return
    if (!trimmed.toLowerCase().endsWith('.safetensors')) {
      setStatusMessage('Custom LoRA adapters must be local .safetensors files.')
      return
    }
    const name = trimmed.split(/[\\/]/).pop() || trimmed
    if (coreConnected && coreBaseUrl && authHeaders) {
      try {
        const res = await fetch(`${coreBaseUrl}/api/v1/models/lora/register`, {
          method: 'POST',
          headers: authHeaders,
          body: JSON.stringify({ path: trimmed }),
        })
        if (res.ok) {
          const data = (await res.json()) as { sha256?: string; lora?: { sha256?: string } }
          setCustomLoras((prev) => [
            ...prev,
            {
              name,
              path: trimmed,
              weight: 1.0,
              enabled: true,
              sha256: data.lora?.sha256 ?? data.sha256 ?? null,
            },
          ])
          setLoraPathInput('')
          setStatusMessage(`Registered custom LoRA ${name} with SHA-256 verification.`)
          return
        }
      } catch {
        // fall back to draft registration
      }
    }
    setCustomLoras((prev) => [
      ...prev,
      { name, path: trimmed, weight: 1.0, enabled: true, sha256: null },
    ])
    setLoraPathInput('')
    setStatusMessage(`Added ${name} to active custom LoRA stack.`)
  }, [authHeaders, coreBaseUrl, coreConnected, loraPathInput])

  const moveLora = useCallback((idx: number, direction: -1 | 1) => {
    setCustomLoras((prev) => {
      const target = idx + direction
      if (target < 0 || target >= prev.length) return prev
      const next = [...prev]
      const current = next[idx]!
      next[idx] = next[target]!
      next[target] = current
      return next
    })
  }, [])

  const removeLora = useCallback((idx: number) => {
    setCustomLoras((prev) => prev.filter((_, i) => i !== idx))
  }, [])

  const categoryCounts = useMemo(() => {
    const counts: Record<ModelCategory, number> = {
      all: models.length,
      restoration: 0,
      detector: 0,
      upscale: 0,
      subtitle: 0,
      lora: 0,
    }
    for (const model of models) {
      counts[model.category] += 1
    }
    return counts
  }, [models])

  const filteredModels = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    return models.filter((model) => {
      if (category !== 'all' && model.category !== category) return false
      if (!q) return true
      return (
        model.model_id.toLowerCase().includes(q) ||
        model.display_name.toLowerCase().includes(q) ||
        model.description.toLowerCase().includes(q) ||
        model.license_label.toLowerCase().includes(q) ||
        model.vram_badge.toLowerCase().includes(q)
      )
    })
  }, [category, models, searchQuery])

  return (
    <div className="m3-hub-scope nle-model-hub">
      <style>{M3_HUB_CSS}</style>

      {/* Top Action Bar: Import Kukkiri + Optional HF Token */}
      <div className="nle-hub-top-grid">
        <FxSurface3D accent="emerald" intensity="subtle" className="nle-hub-utility-card">
          <p className="nle-eyebrow">Zero-Redownload Weight Adoption</p>
          <h4>1-Click Import from Kukkiri (F:\kukkiri\models)</h4>
          <p className="nle-muted-text">
            Reads existing Kiyo LTX v1.2, RF-DETR v2, and BasicVSR++ weights read-only without copying 17+ GB.
          </p>
          <div className="nle-inline-form">
            <input
              type="text"
              className="m3-hub-input"
              value={kukkiriRoot}
              onChange={(e) => setKukkiriRoot(e.target.value)}
              aria-label="Kukkiri weights folder"
            />
            <button type="button" className="m3-hub-btn m3-hub-btn-primary" onClick={handleImportKukkiri}>
              Import from Kukkiri
            </button>
          </div>
        </FxSurface3D>

        <FxSurface3D accent="violet" intensity="subtle" className="nle-hub-utility-card">
          <p className="nle-eyebrow">Optional Gated Lightricks LTX-2.5</p>
          <h4>HF_TOKEN Unlock Bar (Gated IC-LoRAs)</h4>
          <p className="nle-muted-text">
            Only needed for optional gated official Lightricks LTX-2.5 IC-LoRAs. All default models require zero login.
          </p>
          <div className="nle-inline-form">
            <input
              type="password"
              className="m3-hub-input"
              value={hfTokenInput}
              onChange={(e) => setHfTokenInput(e.target.value)}
              placeholder={hfTokenSaved ? 'HF_TOKEN configured (enter to replace)' : 'hf_••••••••••••••••'}
              aria-label="Hugging Face token"
            />
            <button type="button" className="m3-hub-btn" onClick={handleSaveHfToken}>
              {hfTokenSaved ? 'Update HF_TOKEN' : 'Save HF_TOKEN'}
            </button>
          </div>
        </FxSurface3D>
      </div>

      {statusMessage ? <p className="nle-inline-note" role="status">{statusMessage}</p> : null}

      {/* Material 3 Category Filter Chips + Live Search */}
      <div className="m3-hub-filter-bar">
        <div className="m3-hub-chips" role="tablist" aria-label="Model categories">
          {MODEL_HUB_CATEGORIES.map((cat) => {
            const active = category === cat.id
            return (
              <button
                key={cat.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={`m3-hub-chip${active ? ' m3-hub-chip-active' : ''}`}
                onClick={() => setCategory(cat.id)}
              >
                {cat.label} ({categoryCounts[cat.id]})
              </button>
            )
          })}
        </div>
        <div className="m3-hub-filter-controls">
          <input
            type="search"
            className="m3-hub-search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search models, VRAM, license…"
            aria-label="Search AI models"
          />
          <button
            type="button"
            className="m3-hub-btn"
            disabled={refreshing}
            onClick={() => void refreshHub({ announce: true })}
          >
            {refreshing ? 'Refreshing…' : 'Refresh Hub'}
          </button>
        </div>
      </div>

      {/* Model Cards Grid */}
      {filteredModels.length === 0 ? (
        <div className="m3-hub-empty">
          No models match “{searchQuery}” in the selected category.
        </div>
      ) : (
        <div className="nle-model-grid">
          {filteredModels.map((model) => {
            const isDownloading =
              model.download_state === 'downloading' ||
              model.download_state === 'verifying' ||
              busyModelId === model.model_id
            const statusBadge = getModelStatusBadge(model)
            const statusToneClass =
              statusBadge.tone === 'ready'
                ? 'm3-tonal-ready'
                : statusBadge.tone === 'warning'
                  ? 'm3-tonal-warning'
                  : statusBadge.tone === 'primary'
                    ? 'm3-tonal-primary'
                    : 'm3-tonal-neutral'
            const accent =
              model.category === 'restoration'
                ? 'cyan'
                : model.category === 'upscale'
                  ? 'emerald'
                  : model.category === 'subtitle'
                    ? 'amber'
                    : 'violet'
            return (
              <FxSurface3D
                key={model.model_id}
                accent={accent}
                intensity="medium"
                className="nle-model-card"
                data-model-id={model.model_id}
              >
                <div className="m3-hub-card-badges">
                  <span className={`m3-tonal-pill ${statusToneClass}`}>
                    {statusBadge.label}
                  </span>
                  <span
                    className={`m3-tonal-pill ${
                      model.vram_badge === '6 GB Safe' ? 'm3-tonal-primary' : 'm3-tonal-warning'
                    }`}
                  >
                    {model.vram_badge}
                  </span>
                  <span className="m3-tonal-pill m3-tonal-secondary">{model.license_label}</span>
                  <span className="m3-tonal-pill m3-tonal-neutral">{model.sha256_badge}</span>
                </div>

                <h4 className="nle-model-title">{model.display_name}</h4>
                <p className="nle-model-desc">{model.description}</p>

                {!model.ready && (model.reason || model.reason_code) ? (
                  <p className="m3-model-reason">
                    Status note: {model.reason ?? model.reason_code}
                  </p>
                ) : null}

                <div className="nle-model-meta">
                  <span>Size: <strong>{model.size_label}</strong></span>
                  <span>ID: <code>{model.model_id}</code></span>
                </div>

                {model.download_state === 'downloading' || model.download_state === 'verifying' ? (
                  <div>
                    <div className="m3-progress-meta">
                      <span>{model.download_state === 'verifying' ? 'Verifying SHA-256…' : 'Downloading…'}</span>
                      <span>
                        {model.download_percent.toFixed(0)}%
                        {model.download_bytes_total
                          ? ` (${formatByteSize(model.download_bytes_done ?? 0)} / ${formatByteSize(model.download_bytes_total)})`
                          : ''}
                      </span>
                    </div>
                    <div
                      className="nle-progress-track"
                      role="progressbar"
                      aria-valuenow={model.download_percent}
                      aria-valuemin={0}
                      aria-valuemax={100}
                    >
                      <div className="nle-progress-fill" style={{ width: `${model.download_percent}%` }} />
                    </div>
                  </div>
                ) : null}

                <div className="nle-model-actions">
                  <div className="m3-hub-actions">
                    <button
                      type="button"
                      className={`m3-hub-btn${model.ready ? '' : ' m3-hub-btn-primary'}`}
                      disabled={isDownloading || (!model.download_supported && !model.ready)}
                      onClick={() => handleDownloadModel(model.model_id)}
                    >
                      {isDownloading
                        ? model.download_state === 'verifying'
                          ? 'Verifying…'
                          : 'Downloading…'
                        : model.ready
                          ? 'Re-Verify SHA-256'
                          : !model.download_supported
                            ? 'Download Unavailable'
                            : model.requires_hf_token && !hfTokenSaved
                              ? 'Download & Verify (HF_TOKEN)'
                              : 'Download & Verify (SHA-256)'}
                    </button>
                    {isDownloading ? (
                      <button
                        type="button"
                        className="m3-hub-btn m3-hub-btn-danger"
                        onClick={() => handleCancelDownload(model.model_id)}
                      >
                        Cancel
                      </button>
                    ) : null}
                  </div>
                  {model.local_path ? (
                    <span
                      className={`m3-tonal-pill ${model.verified ? 'm3-tonal-ready' : 'm3-tonal-primary'}`}
                      title={model.local_path}
                    >
                      {model.verified ? 'Local PIN OK' : 'Local File'}
                    </span>
                  ) : null}
                </div>
              </FxSurface3D>
            )
          })}
        </div>
      )}

      {/* Custom .safetensors LoRA Stacker */}
      <FxSurface3D accent="magenta" intensity="subtle" className="nle-lora-stack-card">
        <div className="nle-card-header">
          <div>
            <p className="nle-eyebrow">Custom LoRA Stacking</p>
            <h4>LTX-2.5 LoRA Adapter Stack (.safetensors)</h4>
          </div>
          <span className="m3-tonal-pill m3-tonal-primary">
            {customLoras.filter((l) => l.enabled).length} / {customLoras.length} Active
          </span>
        </div>
        <div className="nle-inline-form">
          <input
            type="text"
            className="m3-hub-input"
            value={loraPathInput}
            onChange={(e) => setLoraPathInput(e.target.value)}
            placeholder="F:\models\loras\custom-detail-v2.safetensors"
            aria-label="Custom LoRA safetensors path"
          />
          <button type="button" className="m3-hub-btn m3-hub-btn-primary" onClick={handleAddCustomLora}>
            + Add Custom LoRA
          </button>
        </div>
        <ul className="nle-lora-list" aria-label="Custom LoRA stack">
          {customLoras.map((lora, idx) => (
            <li key={`${lora.path}-${idx}`} className="m3-lora-row-m3">
              <label className="nle-check-inline">
                <input
                  type="checkbox"
                  checked={lora.enabled}
                  onChange={() =>
                    setCustomLoras((prev) =>
                      prev.map((item, i) => (i === idx ? { ...item, enabled: !item.enabled } : item)),
                    )
                  }
                />
                <span>
                  <strong>{lora.name}</strong>
                  <small>
                    {lora.path}
                    {lora.sha256 ? ` · sha256:${lora.sha256.slice(0, 10)}…` : ''}
                  </small>
                </span>
              </label>

              <div className="m3-lora-controls">
                <label className="m3-lora-slider-wrap">
                  <span>Strength</span>
                  <span className="m3-tonal-pill m3-tonal-primary">{lora.weight.toFixed(2)}</span>
                  <input
                    type="range"
                    min={0.2}
                    max={1.5}
                    step={0.05}
                    value={lora.weight}
                    aria-label={`Strength for ${lora.name}`}
                    onChange={(e) => {
                      const val = Number(e.target.value)
                      setCustomLoras((prev) =>
                        prev.map((item, i) => (i === idx ? { ...item, weight: val } : item)),
                      )
                    }}
                  />
                </label>

                <button
                  type="button"
                  className="m3-lora-icon-btn"
                  disabled={idx === 0}
                  aria-label={`Move ${lora.name} up`}
                  title="Move up"
                  onClick={() => moveLora(idx, -1)}
                >
                  ↑
                </button>
                <button
                  type="button"
                  className="m3-lora-icon-btn"
                  disabled={idx === customLoras.length - 1}
                  aria-label={`Move ${lora.name} down`}
                  title="Move down"
                  onClick={() => moveLora(idx, 1)}
                >
                  ↓
                </button>
                <button
                  type="button"
                  className="m3-lora-icon-btn m3-lora-icon-btn-remove"
                  aria-label={`Remove ${lora.name}`}
                  title="Remove LoRA"
                  onClick={() => removeLora(idx)}
                >
                  ×
                </button>
              </div>
            </li>
          ))}
        </ul>
      </FxSurface3D>
    </div>
  )
}
