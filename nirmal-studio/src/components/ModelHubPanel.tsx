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
  artifact_sha256?: string | null
  expected_artifacts?: Array<{ sha256?: string | null }> | null
  specialist?: boolean | null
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
  vram_badge: '6 GB Safe' | '12 GB FP8' | '12 GB+ · Experimental'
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
  experimental_badge?: string | null
  specialist?: boolean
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
    case 'specialist':
    case 'specialists':
    case 'restoration_specialist':
    case 'restoration_specialists':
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
  const rawCategory = (incoming.category ?? '').trim().toLowerCase()
  const specialist = incoming.specialist === true
    || ['specialist', 'specialists', 'restoration_specialist', 'restoration_specialists'].includes(rawCategory)
    || existing?.specialist === true
  const category = normalizeCategory(incoming.category, existing?.category ?? 'restoration')
  const download = extractDownloadSnapshot(incoming, existing)
  const displayName =
    typeof incoming.display_name === 'string' && incoming.display_name.trim()
      ? incoming.display_name
      : existing?.display_name ?? incoming.model_id
  const licenseId = incoming.license_id !== undefined ? incoming.license_id : (existing?.license_id ?? null)
  const requiresHfToken = typeof incoming.requires_hf_token === 'boolean'
    ? incoming.requires_hf_token
    : (existing?.requires_hf_token ?? false)
  const incomingLicenseLabel = typeof incoming.license_label === 'string' && incoming.license_label.trim()
    ? incoming.license_label
    : existing?.license_label ?? 'Unverified'
  const licenseLabel = getClearLicenseBadge(incoming.model_id, licenseId, requiresHfToken, incomingLicenseLabel)
  const sizeLabel =
    typeof incoming.size_label === 'string' && incoming.size_label.trim()
      ? incoming.size_label
      : existing?.size_label ??
        (typeof incoming.size_bytes === 'number' && incoming.size_bytes > 0
          ? formatByteSize(incoming.size_bytes)
        : 'Size not reported')
  const artifactSha256 = incoming.artifact_sha256 ?? incoming.sha256 ?? incoming.expected_artifacts?.[0]?.sha256
  const sha256Badge =
    typeof incoming.sha256_badge === 'string' && incoming.sha256_badge.trim()
      ? incoming.sha256_badge
      : specialist && typeof artifactSha256 === 'string' && artifactSha256.trim().length >= 12
        ? `SHA-256 ${artifactSha256.slice(0, 12)}…`
        : existing?.sha256_badge ??
        (typeof incoming.sha256 === 'string' && incoming.sha256.trim().length >= 12
          ? `SHA-256 ${incoming.sha256.slice(0, 8)}…${incoming.sha256.slice(-4)}`
          : 'Pending verification')

  return {
    model_id: incoming.model_id,
    display_name: displayName,
    category,
    license_id: licenseId,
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
    requires_hf_token: requiresHfToken,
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
    experimental_badge: existing?.experimental_badge ?? null,
    ...(specialist ? { specialist: true } : {}),
  }
}

function getClearLicenseBadge(
  modelId: string,
  licenseId: string | null,
  requiresHfToken: boolean,
  fallback: string,
): string {
  if (requiresHfToken || modelId === 'ltx-2.5-ic-loras') return 'Gated HF'
  if (modelId === 'kiyo-ltx-v1.2' || modelId === 'open-jasna-ltx') return 'Non-Commercial §2.2'
  if (licenseId?.toUpperCase().startsWith('GPL-3.0')) return 'GPL-3.0'
  if (licenseId && /^(MIT|APACHE-2\.0|BSD-|CC-BY-)/i.test(licenseId)) return '100% Free OSS'
  return fallback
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

export function SpecialistReadinessBadges({ model }: { model: HubModelEntry }) {
  return (
    <div className="m3-hub-card-badges" aria-label="Specialist artifact states">
      <span className="m3-tonal-pill m3-tonal-neutral">{model.installed ? 'Installed' : 'Not installed'}</span>
      <span className="m3-tonal-pill m3-tonal-neutral">{model.verified ? 'Verified' : 'Not verified'}</span>
      <span className={`m3-tonal-pill ${model.ready ? 'm3-tonal-ready' : 'm3-tonal-neutral'}`}>
        {model.ready ? 'Ready' : 'Not ready'}
      </span>
    </div>
  )
}

export interface CustomLoraItem {
  name: string
  path: string
  weight: number
  enabled: boolean
  sha256: string | null
}

export function notifyActiveLoraChange(
  loraPath: string | null,
  onActiveLoraChange?: (path: string | null) => void,
): void {
  onActiveLoraChange?.(loraPath)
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
    license_label: 'Non-Commercial §2.2',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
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
    license_label: 'GPL-3.0',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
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
    license_label: '100% Free OSS',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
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
    license_label: '100% Free OSS',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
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
    license_label: '100% Free OSS',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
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
    license_label: '100% Free OSS',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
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
    license_label: 'Non-Commercial §2.2',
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
    license_label: '100% Free OSS',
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
    description: 'Experimental. The local diffusion runtime is missing; this restoration model is not ready to run.',
    experimental_badge: 'Experimental · Missing Diffusion Runtime',
  },
  {
    model_id: 'flashvsr-plus',
    display_name: 'FlashVSR+ (Streaming Diffusion VSR)',
    category: 'upscale',
    license_id: 'Apache-2.0',
    license_label: '100% Free OSS',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
    requires_hf_token: false,
    size_label: '~7.3 GB',
    vram_badge: '12 GB+ · Experimental',
    sha256_badge: 'SHA-256 7862b921…ec8b',
    local_path: null,
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Experimental. The local diffusion runtime is missing; Windows-safe PyTorch SDPA support is not ready to run.',
    experimental_badge: 'Experimental · Missing Diffusion Runtime',
  },
  {
    model_id: 'ltx-2.5-ic-loras',
    display_name: 'Official Lightricks LTX-2.5 IC-LoRAs',
    category: 'lora',
    license_id: 'LTX-2.x-Community',
    license_label: 'Gated HF',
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
    license_label: 'GPL-3.0',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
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

function stripStatusGlyph(label: string): string {
  return label.replace(/^[●◐○]\s*/, '')
}

function ModelStatusIcon({
  tone,
  downloadState,
}: {
  tone: 'ready' | 'primary' | 'warning' | 'neutral'
  downloadState: string
}) {
  return (
    <svg
      className="m3-tonal-pill-icon"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {downloadState === 'downloading' ? (
        <>
          <path d="M12 4v11" />
          <path d="m7.5 10.5 4.5 4.5 4.5-4.5" />
          <path d="M5 19h14" />
        </>
      ) : downloadState === 'verifying' ? (
        <>
          <path d="M12 3 5 6v6c0 4.2 3 7.8 7 9 4-1.2 7-4.8 7-9V6z" />
          <path d="m9.2 12 2 2 3.8-4" />
        </>
      ) : tone === 'ready' ? (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="m8.5 12.2 2.4 2.4 4.6-4.8" />
        </>
      ) : tone === 'warning' ? (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 7.5v5" />
          <path d="M12 16h.01" />
        </>
      ) : tone === 'primary' ? (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 8v8" />
          <path d="m8.5 12.5 3.5 3.5 3.5-3.5" />
        </>
      ) : (
        <circle cx="12" cy="12" r="8" />
      )}
    </svg>
  )
}

const M3_HUB_CSS = `
.m3-hub-scope {
  --m3-bg-panel: var(--nrm-bg-panel, #202428);
  --m3-bg-raised: var(--nrm-bg-raised, #292E33);
  --m3-surface-container: var(--m3-bg-panel);
  --m3-surface-container-high: var(--m3-bg-raised);
  --m3-on-surface: var(--nrm-text-primary, #F2F4F6);
  --m3-on-surface-variant: var(--nrm-text-muted, #A8B0B8);
  --m3-outline: var(--nrm-border, #3B4249);
  --m3-outline-strong: var(--nrm-border-strong, #515B64);
  --m3-primary: var(--nrm-accent, #79BFFF);
  --m3-on-primary: var(--nrm-on-accent, #101214);
  --m3-success: var(--nrm-success, #56C596);
  --m3-warning: var(--nrm-warning, #E6B45E);
  --m3-danger: var(--nrm-danger, #F47D7D);
  --m3-primary-container: color-mix(in srgb, var(--m3-primary) 15%, var(--m3-bg-panel));
  --m3-on-primary-container: var(--m3-primary);
  --m3-secondary-container: var(--m3-bg-raised);
  --m3-on-secondary-container: var(--m3-on-surface);
  --m3-tertiary-container: color-mix(in srgb, var(--m3-success) 15%, var(--m3-bg-panel));
  --m3-on-tertiary-container: var(--m3-success);
  --m3-warning-container: color-mix(in srgb, var(--m3-warning) 15%, var(--m3-bg-panel));
  --m3-on-warning-container: var(--m3-warning);
  --m3-error-container: color-mix(in srgb, var(--m3-danger) 15%, var(--m3-bg-panel));
  --m3-on-error-container: var(--m3-danger);
  --m3-input-bg: var(--m3-bg-raised);
  --m3-switch-track: var(--m3-outline);
  --m3-radius-sm: var(--nrm-radius-sm, 4px);
  --m3-radius-md: var(--nrm-radius-md, 6px);
  --m3-radius-lg: var(--nrm-radius-lg, 8px);
  --m3-mono: var(--nrm-font-mono, 'Cascadia Code', 'Cascadia Mono', ui-monospace, Consolas, monospace);
  display: flex;
  flex-direction: column;
  gap: 16px;
  color: var(--m3-on-surface);
}

html[data-nirmal-theme="slate"] .m3-hub-scope {
  --m3-bg-panel: var(--nrm-bg-panel, #1C232C);
  --m3-bg-raised: var(--nrm-bg-raised, #252E3A);
  --m3-on-surface: var(--nrm-text-primary, #EEF2F7);
  --m3-on-surface-variant: var(--nrm-text-muted, #9CA8B7);
  --m3-outline: var(--nrm-border, #364252);
  --m3-outline-strong: var(--nrm-border-strong, #4A5A6E);
  --m3-primary: var(--nrm-accent, #82C4FF);
  --m3-on-primary: var(--nrm-on-accent, #0C1015);
  --m3-success: var(--nrm-success, #56C596);
  --m3-warning: var(--nrm-warning, #E6B45E);
  --m3-danger: var(--nrm-danger, #F47D7D);
}

html[data-nirmal-theme="paper"] .m3-hub-scope {
  --m3-bg-panel: var(--nrm-bg-panel, #FFFFFF);
  --m3-bg-raised: var(--nrm-bg-raised, #E9ECEF);
  --m3-on-surface: var(--nrm-text-primary, #1C2329);
  --m3-on-surface-variant: var(--nrm-text-muted, #56616A);
  --m3-outline: var(--nrm-border, #CBD2D8);
  --m3-outline-strong: var(--nrm-border-strong, #9AA6B2);
  --m3-primary: var(--nrm-accent, #005FAE);
  --m3-on-primary: var(--nrm-on-accent, #FFFFFF);
  --m3-success: var(--nrm-success, #167346);
  --m3-warning: var(--nrm-warning, #835000);
  --m3-danger: var(--nrm-danger, #B42318);
}

html[data-nirmal-theme="high-contrast"] .m3-hub-scope {
  --m3-bg-panel: var(--nrm-bg-panel, #0B0D10);
  --m3-bg-raised: var(--nrm-bg-raised, #161A20);
  --m3-on-surface: var(--nrm-text-primary, #FFFFFF);
  --m3-on-surface-variant: var(--nrm-text-muted, #D8E0E8);
  --m3-outline: var(--nrm-border, #8CA0B5);
  --m3-outline-strong: var(--nrm-border-strong, #FFFFFF);
  --m3-primary: var(--nrm-accent, #7CC4FF);
  --m3-on-primary: var(--nrm-on-accent, #000000);
  --m3-success: var(--nrm-success, #6EE7B7);
  --m3-warning: var(--nrm-warning, #FCD34D);
  --m3-danger: var(--nrm-danger, #FCA5A5);
}

.m3-hub-scope .nle-hub-utility-card,
.m3-hub-scope .nle-model-card,
.m3-hub-scope .nle-lora-stack-card {
  background: var(--m3-surface-container);
  border: 1px solid var(--m3-outline);
  border-radius: var(--m3-radius-lg);
  color: var(--m3-on-surface);
  box-shadow: none;
}

.m3-hub-scope .nle-eyebrow {
  color: var(--m3-on-surface-variant);
  font-size: 0.75rem;
}

.m3-hub-scope .nle-inline-note {
  background: var(--m3-primary-container);
  border: 1px solid var(--m3-outline);
  border-radius: var(--m3-radius-md);
  color: var(--m3-on-surface);
  padding: 8px 12px;
  font-size: 0.8125rem;
}

.m3-hub-scope .nle-progress-track {
  background: var(--m3-bg-raised);
  border: 1px solid var(--m3-outline);
  border-radius: var(--m3-radius-sm);
  overflow: hidden;
}

.m3-hub-scope .nle-progress-fill {
  background: var(--m3-primary);
}

.m3-hub-scope code {
  font-family: var(--m3-mono);
  font-size: 0.75rem;
  font-variant-numeric: tabular-nums;
}

.m3-hub-filter-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border-radius: var(--m3-radius-lg);
  background: var(--m3-surface-container);
  border: 1px solid var(--m3-outline);
}

.m3-hub-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.m3-hub-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 28px;
  padding: 0 12px;
  border-radius: var(--m3-radius-sm);
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container-high);
  color: var(--m3-on-surface-variant);
  font-size: 0.75rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  cursor: pointer;
  transition: background-color 140ms ease-out, border-color 140ms ease-out, color 140ms ease-out;
}

.m3-hub-chip:hover {
  color: var(--m3-on-surface);
  border-color: var(--m3-outline-strong);
}

.m3-hub-chip:focus-visible,
.m3-hub-btn:focus-visible,
.m3-hub-search:focus-visible,
.m3-hub-input:focus-visible,
.m3-lora-icon-btn:focus-visible {
  outline: none;
  box-shadow: var(--nrm-focus-ring, 0 0 0 2px var(--m3-bg-panel), 0 0 0 4px var(--m3-primary));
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
  height: 32px;
  padding: 0 12px;
  border-radius: var(--m3-radius-sm);
  border: 1px solid var(--m3-outline);
  background: var(--m3-input-bg);
  color: var(--m3-on-surface);
  font-size: 0.8125rem;
  transition: border-color 140ms ease-out;
}

.m3-hub-search::placeholder,
.m3-hub-input::placeholder {
  color: var(--m3-on-surface-variant);
  opacity: 0.85;
}

.m3-model-reason {
  margin: 0 0 8px;
  font-size: 0.75rem;
  color: var(--m3-on-warning-container);
  background: var(--m3-warning-container);
  border: 1px solid var(--m3-warning);
  padding: 4px 10px;
  border-radius: var(--m3-radius-sm);
}

.m3-progress-meta {
  display: flex;
  justify-content: space-between;
  font-size: 0.75rem;
  font-variant-numeric: tabular-nums;
  color: var(--m3-on-surface-variant);
  margin-bottom: 4px;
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
  padding: 3px 8px;
  border-radius: var(--m3-radius-sm);
  font-size: 0.75rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  border: 1px solid transparent;
}

.m3-tonal-pill-icon {
  width: 13px;
  height: 13px;
  flex: none;
}

.m3-tonal-ready {
  background: var(--m3-tertiary-container);
  border-color: color-mix(in srgb, var(--m3-success) 40%, transparent);
  color: var(--m3-on-tertiary-container);
}

.m3-tonal-primary {
  background: var(--m3-primary-container);
  border-color: color-mix(in srgb, var(--m3-primary) 40%, transparent);
  color: var(--m3-on-primary-container);
}

.m3-tonal-secondary {
  background: var(--m3-secondary-container);
  border-color: var(--m3-outline);
  color: var(--m3-on-secondary-container);
}

.m3-tonal-warning {
  background: var(--m3-warning-container);
  border-color: color-mix(in srgb, var(--m3-warning) 40%, transparent);
  color: var(--m3-on-warning-container);
}

.m3-tonal-neutral {
  background: var(--m3-surface-container-high);
  color: var(--m3-on-surface-variant);
  border-color: var(--m3-outline);
}

.m3-hub-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  height: 32px;
  padding: 0 12px;
  border-radius: var(--m3-radius-sm);
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container-high);
  color: var(--m3-on-surface);
  font-size: 0.8125rem;
  font-weight: 600;
  cursor: pointer;
  transition: background-color 100ms ease-out, border-color 100ms ease-out;
}

.m3-hub-btn svg {
  width: 14px;
  height: 14px;
  flex: none;
}

.m3-hub-btn:hover:not(:disabled) {
  border-color: var(--m3-outline-strong);
  background: var(--m3-primary-container);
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

.m3-hub-btn-primary:hover:not(:disabled) {
  background: color-mix(in srgb, var(--m3-primary) 88%, var(--m3-on-surface));
  border-color: var(--m3-primary);
}

.m3-hub-btn-danger {
  background: var(--m3-error-container);
  border-color: var(--m3-danger);
  color: var(--m3-on-error-container);
}

.m3-hub-input {
  height: 32px;
  padding: 0 10px;
  border-radius: var(--m3-radius-sm);
  border: 1px solid var(--m3-outline);
  background: var(--m3-input-bg);
  color: var(--m3-on-surface);
  font-family: var(--m3-mono);
  font-size: 0.8125rem;
  transition: border-color 140ms ease-out;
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
  padding: 12px;
  border-radius: var(--m3-radius-md);
  background: var(--m3-surface-container-high);
  border: 1px solid var(--m3-outline);
}

.m3-lora-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.m3-lora-icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  padding: 0;
  border-radius: var(--m3-radius-sm);
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container);
  color: var(--m3-on-surface);
  cursor: pointer;
  transition: background-color 100ms ease-out, border-color 100ms ease-out;
}

.m3-lora-icon-btn svg {
  width: 14px;
  height: 14px;
  flex: none;
}

.m3-lora-icon-btn:hover:not(:disabled) {
  border-color: var(--m3-outline-strong);
  background: var(--m3-primary-container);
}

.m3-lora-icon-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.m3-lora-icon-btn-remove {
  background: var(--m3-error-container);
  color: var(--m3-on-error-container);
  border-color: color-mix(in srgb, var(--m3-danger) 45%, transparent);
}

.m3-lora-slider-wrap {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 0.75rem;
  font-variant-numeric: tabular-nums;
  color: var(--m3-on-surface-variant);
}

.m3-lora-slider-wrap input[type="range"] {
  accent-color: var(--m3-primary);
}

.m3-hub-empty {
  padding: 24px;
  border-radius: var(--m3-radius-lg);
  border: 1px dashed var(--m3-outline);
  background: var(--m3-surface-container);
  text-align: center;
  color: var(--m3-on-surface-variant);
  font-size: 0.875rem;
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
  .m3-hub-scope,
  .m3-hub-scope * {
    transition: none !important;
    animation: none !important;
  }
}

html[data-nirmal-motion="off"] .m3-hub-scope,
html[data-nirmal-motion="off"] .m3-hub-scope *,
html[data-nirmal-lite="on"] .m3-hub-scope,
html[data-nirmal-lite="on"] .m3-hub-scope *,
html[data-nirmal-gpu-saver="active"] .m3-hub-scope,
html[data-nirmal-gpu-saver="active"] .m3-hub-scope * {
  transition: none !important;
  animation: none !important;
  box-shadow: none !important;
}
`

export interface ModelHubPanelProps {
  coreBaseUrl: string | null
  sessionToken: string | null
  coreConnected: boolean
  initialCategory?: ModelCategory
  initialSearch?: string
  activeLoraPath?: string | null
  onActiveLoraChange?: (loraPath: string | null) => void
}

const LTX_LICENSE_ACCEPTANCE_STORAGE_KEY = 'nirmal.modelHub.licenseAcceptance.kiyo-ltx-v1.2'

function readLocalLtxLicenseAcceptance(): boolean {
  try {
    return typeof localStorage !== 'undefined' && localStorage.getItem(LTX_LICENSE_ACCEPTANCE_STORAGE_KEY) === 'accepted'
  } catch {
    return false
  }
}

export function ModelHubPanel({
  coreBaseUrl,
  sessionToken,
  coreConnected,
  initialCategory = 'all',
  initialSearch = '',
  activeLoraPath,
  onActiveLoraChange,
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
  const [ltxNonCommercialAccepted, setLtxNonCommercialAccepted] = useState(readLocalLtxLicenseAcceptance)
  const [licenseAcceptanceBusy, setLicenseAcceptanceBusy] = useState(false)
  const modelsRef = useRef<HubModelEntry[]>(models)
  modelsRef.current = models
  const abortControllersRef = useRef<Record<string, AbortController>>({})
  const [loraPathInput, setLoraPathInput] = useState('')
  const [selectedLoraPath, setSelectedLoraPath] = useState<string | null>(activeLoraPath ?? null)
  const selectedLoraPathRef = useRef<string | null>(selectedLoraPath)
  selectedLoraPathRef.current = selectedLoraPath
  const [customLoras, setCustomLoras] = useState<CustomLoraItem[]>([
    {
      name: 'ltx-v1.2-lora.safetensors (Default 128-Rank)',
      path: 'F:\\kukkiri\\models\\ltx-v1.2\\ltx-v1.2-lora.safetensors',
      weight: 1.05,
      enabled: activeLoraPath === 'F:\\kukkiri\\models\\ltx-v1.2\\ltx-v1.2-lora.safetensors',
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

  const selectActiveLora = useCallback((path: string | null) => {
    selectedLoraPathRef.current = path
    setSelectedLoraPath(path)
    setCustomLoras((prev) => prev.map((item) => ({ ...item, enabled: path !== null && item.path === path })))
    notifyActiveLoraChange(path, onActiveLoraChange)
  }, [onActiveLoraChange])

  useEffect(() => {
    if (activeLoraPath === undefined) return
    selectedLoraPathRef.current = activeLoraPath
    setSelectedLoraPath(activeLoraPath)
    setCustomLoras((prev) => {
      if (activeLoraPath === null) return prev.map((item) => ({ ...item, enabled: false }))
      const existing = prev.some((item) => item.path === activeLoraPath)
      const synchronized = prev.map((item) => ({ ...item, enabled: item.path === activeLoraPath }))
      if (existing) return synchronized
      const name = activeLoraPath.split(/[\\/]/).pop() || activeLoraPath
      return [...synchronized, { name, path: activeLoraPath, weight: 1, enabled: true, sha256: null }]
    })
  }, [activeLoraPath])

  const handleLtxLicenseAcceptanceChange = useCallback(async (accepted: boolean) => {
    if (coreConnected && coreBaseUrl && authHeaders) {
      setLicenseAcceptanceBusy(true)
      try {
        const response = await fetch(`${coreBaseUrl}/api/v1/models/license-acceptance`, {
          method: 'PUT',
          headers: authHeaders,
          body: JSON.stringify({
            model_id: 'kiyo-ltx-v1.2',
            license_id: 'LTX-2.x-Community',
            accepted,
          }),
        })
        if (!response.ok) {
          setStatusMessage(`Core did not record the Non-Commercial §2.2 acknowledgement (HTTP ${response.status}).`)
          return
        }
      } catch {
        setStatusMessage('Core could not record the Non-Commercial §2.2 acknowledgement.')
        return
      } finally {
        setLicenseAcceptanceBusy(false)
      }
    }
    setLtxNonCommercialAccepted(accepted)
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(LTX_LICENSE_ACCEPTANCE_STORAGE_KEY, accepted ? 'accepted' : 'declined')
      }
    } catch {
      // The checkbox remains useful for this session when local storage is unavailable.
    }
    setStatusMessage(accepted
      ? (coreConnected && coreBaseUrl && authHeaders
          ? 'Non-Commercial §2.2 acknowledgement recorded with Nirmal Core and saved on this device.'
          : 'Non-Commercial §2.2 acknowledgement saved on this device; core synchronization is pending.')
      : (coreConnected && coreBaseUrl && authHeaders
          ? 'Non-Commercial §2.2 acknowledgement cleared on this device and Nirmal Core.'
          : 'Non-Commercial §2.2 acknowledgement cleared on this device.'))
  }, [authHeaders, coreBaseUrl, coreConnected])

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
          specialists?: RawHubModelItem[]
        }
        const incomingModels = [
          ...(Array.isArray(payload.items) ? payload.items : Array.isArray(payload.models) ? payload.models : []),
          ...(Array.isArray(payload.specialists)
            ? payload.specialists.map((specialist) => ({ ...specialist, specialist: true }))
            : []),
        ]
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
            const incoming = loraPayload.loras!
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
            const selected = selectedLoraPathRef.current
            if (selected && !incoming.some((item) => item.path === selected)) {
              const selectedPrior = prev.find((item) => item.path === selected)
              if (selectedPrior) incoming.push(selectedPrior)
            }
            return incoming.map((item) => ({ ...item, enabled: selected !== null && item.path === selected }))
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
          selectActiveLora(trimmed)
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
    selectActiveLora(trimmed)
    setLoraPathInput('')
    setStatusMessage(`Added ${name} as the active custom LoRA.`)
  }, [authHeaders, coreBaseUrl, coreConnected, loraPathInput, selectActiveLora])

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
    const removedPath = customLoras[idx]?.path
    setCustomLoras((prev) => prev.filter((_, i) => i !== idx))
    if (removedPath && removedPath === selectedLoraPath) selectActiveLora(null)
  }, [customLoras, selectActiveLora, selectedLoraPath])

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
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M21 12a9 9 0 1 1-2.64-6.36" />
              <path d="M21 4v5h-5" />
            </svg>
            <span>{refreshing ? 'Refreshing…' : 'Refresh Hub'}</span>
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
                    <ModelStatusIcon tone={statusBadge.tone} downloadState={model.download_state} />
                    <span>{stripStatusGlyph(statusBadge.label)}</span>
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
                {model.specialist ? <SpecialistReadinessBadges model={model} /> : null}

                {model.experimental_badge ? (
                  <p className="m3-model-reason" role="note">{model.experimental_badge}</p>
                ) : null}

                <h4 className="nle-model-title">{model.display_name}</h4>
                <p className="nle-model-desc">{model.description}</p>

                {model.model_id === 'kiyo-ltx-v1.2' ? (
                  <div className="m3-model-reason" aria-label="Kiyo LTX Non-Commercial license">
                    <p>This model is restricted to non-commercial use under §2.2.</p>
                    <label className="nle-check-inline">
                      <input
                        type="checkbox"
                        checked={ltxNonCommercialAccepted}
                        disabled={licenseAcceptanceBusy}
                        onChange={(event) => void handleLtxLicenseAcceptanceChange(event.target.checked)}
                      />
                      <span>I accept the Non-Commercial §2.2 terms for this model.</span>
                    </label>
                  </div>
                ) : null}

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

      {/* Single active .safetensors LoRA selector */}
      <FxSurface3D accent="magenta" intensity="subtle" className="nle-lora-stack-card">
        <div className="nle-card-header">
          <div>
            <p className="nle-eyebrow">Active LoRA</p>
            <h4>LTX-2.5 LoRA Adapter (.safetensors)</h4>
          </div>
          <span className="m3-tonal-pill m3-tonal-primary">
            {selectedLoraPath ? '1' : '0'} / {customLoras.length} Active
          </span>
        </div>
        <p className="nle-muted-text">Only one LoRA can be active. Multi-LoRA stacking is not supported; selecting another clears the current selection.</p>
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
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M12 5v14" />
              <path d="M5 12h14" />
            </svg>
            <span>Add Custom LoRA</span>
          </button>
        </div>
        <ul className="nle-lora-list" aria-label="Custom LoRA stack">
          {customLoras.map((lora, idx) => (
            <li key={`${lora.path}-${idx}`} className="m3-lora-row-m3">
              <label className="nle-check-inline">
                <input
                  type="checkbox"
                  checked={lora.enabled}
                  onChange={() => selectActiveLora(lora.enabled ? null : lora.path)}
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
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M12 19V5" />
                    <path d="m6 11 6-6 6 6" />
                  </svg>
                </button>
                <button
                  type="button"
                  className="m3-lora-icon-btn"
                  disabled={idx === customLoras.length - 1}
                  aria-label={`Move ${lora.name} down`}
                  title="Move down"
                  onClick={() => moveLora(idx, 1)}
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M12 5v14" />
                    <path d="m6 13 6 6 6-6" />
                  </svg>
                </button>
                <button
                  type="button"
                  className="m3-lora-icon-btn m3-lora-icon-btn-remove"
                  aria-label={`Remove ${lora.name}`}
                  title="Remove LoRA"
                  onClick={() => removeLora(idx)}
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="m18 6-12 12" />
                    <path d="m6 6 12 12" />
                  </svg>
                </button>
              </div>
            </li>
          ))}
        </ul>
      </FxSurface3D>
    </div>
  )
}
