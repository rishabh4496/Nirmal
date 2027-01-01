import { licenseAccepted, pushLicenseChoice, storeLicenseChoice } from '../lib/licenseAcceptance'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { FxSurface3D } from './FxSurface3D'
import { InstallerModelProgress, type InstallerModelProgressItem } from './InstallerModelProgress'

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
  source_repository?: string | null
  download_url?: string | null
  expected_artifacts?: Array<{
    name?: string | null
    expected_bytes?: number | null
    sha256?: string | null
    source_repository?: string | null
    download_url?: string | null
  }> | null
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
  size_bytes?: number | null
  vram_badge: '6 GB Safe' | '12 GB FP8' | '12 GB+ · Experimental'
  sha256_badge: string
  local_path: string | null
  download_supported: boolean
  download_state: string
  download_percent: number
  download_bytes_done?: number | null
  download_bytes_total?: number | null
  download_reason_code?: string | null
  download_reason?: string | null
  download_id?: string | null
  description: string
  reason_code?: string | null
  reason?: string | null
  experimental_badge?: string | null
  specialist?: boolean
  source_links?: HubModelSourceLink[]
}

export interface HubModelSourceLink {
  label: string
  href: string
}

type SetupQueueStatus = 'queued' | 'downloading' | 'verifying' | 'completed' | 'failed' | 'cancelled'

interface SetupQueueEntry {
  state: SetupQueueStatus
  message?: string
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

const PINNED_MODEL_SOURCE_REPOSITORIES: Record<string, string> = {
  'kiyo-ltx-v1.2': 'treehog/kukkiri',
  'rfdetr-seg-medium': 'treehog/kukkiri',
  'kiyo-v4': 'treehog/kukkiri',
  'fast.realesrgan-x4plus': 'Comfy-Org/Real-ESRGAN',
  'fast.span': 'Phips/4xNomosUni_span_multijpg',
  'fast.realplksr': 'xocialize/4x_webphoto_realplksr',
  'faster-whisper-tiny': 'Systran/faster-whisper-tiny',
  'faster-whisper-base': 'Systran/faster-whisper-base',
  'faster-whisper-small': 'Systran/faster-whisper-small',
  'faster-whisper-medium': 'Systran/faster-whisper-medium',
  'faster-whisper-large-v3-turbo': 'mobiuslabsgmbh/faster-whisper-large-v3-turbo',
  'open-jasna-ltx': 'ppphhh26/PH-SR-Studio',
  'seedvr2-3b': 'ByteDance-Seed/SeedVR2-3B',
  'generative.seedvr2-3b': 'ByteDance-Seed/SeedVR2-3B',
  'flashvsr-plus': 'ruchangyao/FlashVSR_plus',
  'generative.flashvsr-plus': 'ruchangyao/FlashVSR_plus',
  'ltx-2.5-ic-loras': 'Lightricks/LTX-2.5',
}

const REPOSITORY_NAME_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/

function officialRepositoryUrl(repository: string): string | null {
  const trimmed = repository.trim()
  if (!REPOSITORY_NAME_RE.test(trimmed)) return null
  return `https://huggingface.co/${trimmed.split('/').map(encodeURIComponent).join('/')}`
}

function safeOfficialArtifactUrl(value: string | null | undefined): string | null {
  if (!value) return null
  try {
    const url = new URL(value)
    if (url.protocol !== 'https:' || !['github.com', 'huggingface.co'].includes(url.hostname.toLowerCase())) {
      return null
    }
    return url.toString()
  } catch {
    return null
  }
}

export function getModelSourceLinks(
  modelId: string,
  sourceRepository?: string | null,
  expectedArtifacts?: RawHubModelItem['expected_artifacts'],
): HubModelSourceLink[] {
  const links = new Map<string, HubModelSourceLink>()
  const repositories = new Set<string>()
  if (typeof sourceRepository === 'string') repositories.add(sourceRepository)
  for (const artifact of expectedArtifacts ?? []) {
    if (typeof artifact.source_repository === 'string') repositories.add(artifact.source_repository)
  }
  const fallbackRepository = PINNED_MODEL_SOURCE_REPOSITORIES[modelId]
  if (fallbackRepository) repositories.add(fallbackRepository)

  for (const repository of repositories) {
    const href = officialRepositoryUrl(repository)
    if (!href) continue
    links.set(href, { label: repository, href })
  }
  for (const artifact of expectedArtifacts ?? []) {
    const href = safeOfficialArtifactUrl(artifact.download_url)
    if (!href) continue
    const label = artifact.name?.trim() ? `Official file: ${artifact.name.trim()}` : 'Official file source'
    links.set(href, { label, href })
  }
  return [...links.values()]
}

export function estimateModelSizeBytes(model: Pick<HubModelEntry, 'size_bytes' | 'size_label'>): number | null {
  if (typeof model.size_bytes === 'number' && Number.isFinite(model.size_bytes) && model.size_bytes > 0) {
    return model.size_bytes
  }
  const match = model.size_label.match(/(?:^|\b)(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|TB)\b/i)
  if (!match) return null
  const unitPower = ['B', 'KB', 'MB', 'GB', 'TB'].indexOf(match[2]!.toUpperCase())
  return Math.round(Number(match[1]) * 1024 ** unitPower)
}

export interface DownloadWaitResult {
  state: 'completed' | 'failed' | 'cancelled'
  message: string
}

export async function waitForDownloadTerminal(
  fetchImpl: typeof fetch,
  baseUrl: string,
  modelId: string,
  headers: Record<string, string>,
  options: {
    pollIntervalMs?: number
    maxConsecutiveErrors?: number
    shouldStop?: () => boolean
    onState?: (state: 'downloading' | 'verifying') => void
  } = {},
): Promise<DownloadWaitResult> {
  const pollIntervalMs = options.pollIntervalMs ?? 1200
  const maxConsecutiveErrors = options.maxConsecutiveErrors ?? 5
  let consecutiveErrors = 0

  while (!options.shouldStop?.()) {
    try {
      const response = await fetchImpl(
        `${baseUrl}/api/v1/models/${encodeURIComponent(modelId)}/download`,
        { headers },
      )
      if (!response.ok) {
        if (response.status === 404) {
          return { state: 'failed', message: 'The download status endpoint returned 404. Refresh the Model Hub and retry.' }
        }
        consecutiveErrors += 1
        if (consecutiveErrors >= maxConsecutiveErrors) {
          return {
            state: 'failed',
            message: `Could not check download status after ${consecutiveErrors} attempts (HTTP ${response.status}). Retry this model.`,
          }
        }
      } else {
        const payload = (await response.json().catch(() => ({}))) as {
          download?: BackendDownloadState | null
          download_state?: string | BackendDownloadState | null
        }
        const snapshot = payload.download ?? payload.download_state
        const state = typeof snapshot === 'string'
          ? snapshot.trim().toLowerCase()
          : snapshot?.state?.trim().toLowerCase() ?? ''
        consecutiveErrors = 0
        if (state === 'completed') return { state: 'completed', message: 'Download and SHA-256 verification completed.' }
        if (state === 'failed') {
          const detail = typeof snapshot === 'object' && snapshot
            ? (snapshot.reason?.trim() || snapshot.reason_code?.trim() || 'The download or SHA-256 verification failed.')
            : 'The download or SHA-256 verification failed.'
          return { state: 'failed', message: detail }
        }
        if (state === 'cancelled' || state === 'canceled') {
          return { state: 'cancelled', message: 'The download was cancelled.' }
        }
        if (state === 'idle' || !state) {
          return { state: 'failed', message: 'The download did not start. Check the model status and retry.' }
        }
        if (state === 'downloading' || state === 'verifying') options.onState?.(state)
      }
    } catch {
      consecutiveErrors += 1
      if (consecutiveErrors >= maxConsecutiveErrors) {
        return {
          state: 'failed',
          message: `Could not check download status after ${consecutiveErrors} network errors. Check the connection and retry.`,
        }
      }
    }
    await new Promise<void>((resolve) => setTimeout(resolve, pollIntervalMs))
  }
  return { state: 'cancelled', message: 'The setup queue was stopped.' }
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
    reasonCode: state === 'failed' || state === 'cancelled' ? (existing?.download_reason_code ?? null) : null,
    reason: state === 'failed' || state === 'cancelled' ? (existing?.download_reason ?? null) : null,
  }
}

export const DIRECT_DOWNLOAD_WHISPER_IDS = new Set<string>([
  'faster-whisper-tiny',
  'faster-whisper-base',
  'faster-whisper-small',
  'faster-whisper-medium',
  'faster-whisper-large-v3-turbo',
])

export const DIRECT_DOWNLOAD_SPECIALIST_IDS = new Set<string>([
  'yunet-face-router',
  'codeformer-face',
  'gfpgan-v1.4',
  'restormer-defocus',
  'restormer-motion',
  'arcface-w600k-r50',
  'edgeface-base',
  'hyperswap-1a-256',
  'xseg-3',
])

export const UNPINNED_CANDIDATE_MODEL_IDS = new Set<string>([
  'open-jasna-ltx',
  'ltx-2.5-ic-loras',
])

export function defaultDownloadSupported(modelId: string, existing?: HubModelEntry): boolean {
  if (UNPINNED_CANDIDATE_MODEL_IDS.has(modelId)) return false
  if (DIRECT_DOWNLOAD_WHISPER_IDS.has(modelId) || DIRECT_DOWNLOAD_SPECIALIST_IDS.has(modelId)) {
    return true
  }
  return existing?.download_supported ?? true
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
  const artifactSizes = (incoming.expected_artifacts ?? []).map((artifact) => artifact.expected_bytes)
  const expectedArtifactBytes = artifactSizes.length > 0
    && artifactSizes.every((bytes): bytes is number => typeof bytes === 'number' && Number.isFinite(bytes) && bytes > 0)
    ? artifactSizes.reduce((total, bytes) => total + bytes, 0)
    : null
  const sizeLabel =
    typeof incoming.size_label === 'string' && incoming.size_label.trim()
      ? incoming.size_label
      : typeof incoming.size_bytes === 'number' && incoming.size_bytes > 0
        ? formatByteSize(incoming.size_bytes)
        : expectedArtifactBytes !== null
          ? formatByteSize(expectedArtifactBytes)
          : existing?.size_label ?? 'Size not reported'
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
    size_bytes:
      typeof incoming.size_bytes === 'number' && Number.isFinite(incoming.size_bytes) && incoming.size_bytes > 0
        ? incoming.size_bytes
        : expectedArtifactBytes ?? existing?.size_bytes ?? null,
    vram_badge: incoming.vram_badge ?? existing?.vram_badge ?? '6 GB Safe',
    sha256_badge: sha256Badge,
    local_path:
      incoming.local_path !== undefined ? incoming.local_path : (existing?.local_path ?? null),
    download_supported:
      typeof incoming.download_supported === 'boolean'
        ? incoming.download_supported
        : defaultDownloadSupported(incoming.model_id, existing),
    download_state: download.state,
    download_percent: download.percent,
    download_bytes_done: download.bytesDone,
    download_bytes_total: download.bytesTotal,
    download_reason_code: download.reasonCode,
    download_reason: download.reason,
    download_id:
      incoming.download_id !== undefined ? incoming.download_id : (existing?.download_id ?? null),
    description:
      typeof incoming.description === 'string' && incoming.description.trim()
        ? incoming.description
        : existing?.description ?? '',
    reason_code:
      incoming.reason_code !== undefined
        ? incoming.reason_code
        : (existing?.reason_code ?? null),
    reason:
      incoming.reason !== undefined
        ? incoming.reason
        : (existing?.reason ?? null),
    experimental_badge: existing?.experimental_badge ?? null,
    ...(specialist ? { specialist: true } : {}),
    source_links: getModelSourceLinks(incoming.model_id, incoming.source_repository, incoming.expected_artifacts),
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

export function ltxLicenseAcceptanceBody(accepted: boolean): { non_commercial_accepted: boolean } {
  return { non_commercial_accepted: accepted }
}

export function resolveServerLicenseAcceptance(
  payload: { non_commercial_accepted?: unknown },
  fallback: boolean,
): boolean {
  return typeof payload.non_commercial_accepted === 'boolean'
    ? payload.non_commercial_accepted
    : fallback
}

const ADOPT_NOTE = 'Weights found on this PC. Click Adopt Local Weights to use them without downloading again.'
const FOLDER_CLEANUP_SUFFIX = "Move or remove that model's folder and download again."

// Notes that matter even before a model is on disk.
const ALWAYS_SHOWN_NOTES: Record<string, string> = {
  diffusion_runtime_not_installed: 'This version of Nirmal cannot run this model yet, so downloading it will not enable it.',
  no_v2_runtime_binding: 'This version of Nirmal cannot run this model yet.',
  no_pinned_artifacts: 'No verified download source is published for this model yet.',
}

const REASON_CODE_NOTES: Record<string, string> = {
  ...ALWAYS_SHOWN_NOTES,
  // Model Hub / runtime / registry codes
  root_not_adopted: 'Model weights were found in an external folder that has not been adopted yet. Click Import from Kukkiri to adopt them read-only.',
  worker_disabled: 'Downloaded, but the LTX worker is not set up. Install it in Runtime Setup, or adopt a Kukkiri folder that includes python.exe.',
  interpreter_unavailable: 'The LTX worker Python interpreter is unavailable. Check Runtime Setup or adopt a Kukkiri folder that includes python.exe.',
  runtime_unavailable: 'The restoration worker runtime is unavailable. Check Runtime Setup.',
  weights_root_unconfigured: 'No weights folder is configured yet. Download the model or import an existing weights folder.',
  weights_unavailable: 'The required model weights are not available in the configured weights folder.',
  detector_missing: 'The RF-DETR detector is missing. Download RF-DETR Seg Medium first.',
  detector_runtime_missing: 'The RF-DETR detector runtime is not installed in this environment.',
  detector_license_unverified: 'The RF-DETR detector license metadata could not be verified.',
  detector_unverified: `The RF-DETR detector files failed verification. ${FOLDER_CLEANUP_SUFFIX}`,
  model_unsupported: 'This model is not supported by the current restoration runtime.',
  lora_stacking_unsupported: 'Only one LoRA adapter can be active at a time.',
  lora_unsupported: 'This restoration model does not support LoRA adapters.',
  restoration_engine_not_installed: 'The restoration engine package is not installed in this environment.',
  restoration_engine_unavailable: 'The restoration engine could not be initialized. Check Runtime Setup or the Live Terminal.',
  engine_not_installed: 'The required engine package is not installed in this environment.',
  engine_status_failed: 'Could not check the engine status. Try refreshing the Model Hub.',
  subtitle_engine_unavailable: 'The subtitle engine could not be initialized. Check Runtime Setup or the Live Terminal.',
  specialist_weights_unverified: 'Specialist weights are missing or failed verification. Download or verify the files.',
  specialist_adapter_unavailable: 'Weights are verified, but the multi-specialist restoration runtime is not available.',
  registered_lora: 'Registered local LoRA adapter.',
  discovered_not_registered: 'Local LoRA file found on disk, but it has not been registered with SHA-256 verification yet.',
  file_missing_or_changed: 'The registered LoRA file is missing or its size changed.',
  file_hash_mismatch: 'The registered LoRA file failed its SHA-256 check.',
  not_installed: 'Not installed yet.',
  // Download & verification codes
  size_mismatch: `A file in the weights folder has the wrong size. ${FOLDER_CLEANUP_SUFFIX}`,
  artifact_hash_mismatch: `A file in the weights folder failed its SHA-256 check. ${FOLDER_CLEANUP_SUFFIX}`,
  hash_mismatch: `The downloaded file did not match the pinned SHA-256. ${FOLDER_CLEANUP_SUFFIX}`,
  verification_failed: `The downloaded files did not pass verification. ${FOLDER_CLEANUP_SUFFIX}`,
  existing_artifact_mismatch: `Existing files do not match the expected size or SHA-256. ${FOLDER_CLEANUP_SUFFIX}`,
  destination_exists: `A different file already exists at the destination. ${FOLDER_CLEANUP_SUFFIX}`,
  destination_appeared: `A file appeared at the destination during download and was left untouched. ${FOLDER_CLEANUP_SUFFIX}`,
  download_failed: 'The download failed. Check your network connection and retry.',
  download_in_progress: 'A download for this model is already running.',
  download_unsupported: 'This model has no pinned HTTPS download source with a verified SHA-256.',
  pin_incomplete: 'This model has an incomplete size or SHA-256 pin, so in-app download is disabled.',
  insecure_url: 'Only HTTPS model download URLs are allowed.',
  insecure_redirect: 'The download server redirected away from HTTPS, so the download was stopped.',
  placement_failed: 'Could not move the verified files into place. Check folder permissions or file locks, then retry.',
  io_error: 'A disk read or write error occurred. Check free disk space and folder permissions, then retry.',
  cancelled: 'The download was cancelled.',
  hf_token_required: 'This gated model requires a Hugging Face token (HF_TOKEN). Save a token above and retry.',
  unverified_license: 'This model does not have verified license metadata, so in-app download is blocked.',
  unverified_pin: 'This model is missing a verified download pin (repository, revision, size, or SHA-256).',
  invalid_pin: 'This model has malformed pinned download metadata.',
  unknown_artifact: 'One or more requested model artifacts are not in the registry.',
  unknown_model: 'This model is not registered in Nirmal Core.',
  model_root_unavailable: 'The local model folder could not be created or accessed. Check disk path and permissions.',
  weights_root_unavailable: 'The configured weights folder could not be created or accessed. Check disk path and permissions.',
  unsafe_format: 'Fast upscalers must use verified .safetensors files.',
  // Upscale registry codes
  missing: 'The model file is not present in the configured weights folder.',
  unverified: 'Verified artifact metadata is incomplete for this model.',
  format_failed: 'Only .safetensors artifacts are accepted by this upscaler loader.',
  size_failed: `The model file size does not match the registry pin. ${FOLDER_CLEANUP_SUFFIX}`,
  hash_failed: `The model file SHA-256 does not match the registry pin. ${FOLDER_CLEANUP_SUFFIX}`,
  dependency_missing: 'Verified on disk, but the Spandrel/PyTorch runtime dependencies are not installed.',
  invalid_weights: `The model file could not be loaded by Spandrel. ${FOLDER_CLEANUP_SUFFIX}`,
  unknown: 'The engine status could not be determined.',
  // Subtitle engine & download codes
  model_missing: 'The subtitle checkpoint folder is missing.',
  artifact_directory_unreadable: `Could not read this model's folder. Check permissions, or ${FOLDER_CLEANUP_SUFFIX.toLowerCase()}`,
  unmanifested_artifact: `Unexpected extra files were found in this model's folder. ${FOLDER_CLEANUP_SUFFIX}`,
  revision_marker_missing: `The revision marker (nirmal-revision.txt) is missing from this model's folder. ${FOLDER_CLEANUP_SUFFIX}`,
  revision_marker_unreadable: `Could not read the revision marker in this model's folder. ${FOLDER_CLEANUP_SUFFIX}`,
  revision_mismatch: `This model's folder contains a different checkpoint revision. ${FOLDER_CLEANUP_SUFFIX}`,
  artifact_missing: `One or more required files are missing from this model's folder. ${FOLDER_CLEANUP_SUFFIX}`,
  artifact_changed: `A file in this model's folder changed during verification. ${FOLDER_CLEANUP_SUFFIX}`,
  artifact_unreadable: `Could not read a file in this model's folder. ${FOLDER_CLEANUP_SUFFIX}`,
  unknown_checkpoint: 'This subtitle checkpoint is not in the supported catalog.',
  unsupported_device: 'The selected subtitle inference device is not supported (use auto, cpu, or cuda).',
  invalid_model_root: 'The configured subtitle model folder path is invalid.',
  runtime_missing: 'faster-whisper is not installed. Install the subtitle runtime in Runtime Setup.',
  runtime_version_mismatch: 'The installed faster-whisper version does not match the pinned version. Update via Runtime Setup.',
  runtime_source_mismatch: 'faster-whisper must come from the pinned PyAV 19-compatible source revision. Reinstall via Runtime Setup.',
  runtime_dependency_missing: 'A required subtitle runtime dependency (ctranslate2 or av) is missing.',
  cuda_runtime_unavailable: 'CTranslate2 could not inspect CUDA devices for subtitle inference.',
  cuda_unavailable: 'No CUDA device is visible to CTranslate2. Use CPU or Auto device, or check your CUDA runtime.',
}

export function formatReasonCodeNote(
  code: string | null | undefined,
  detail?: string | null,
): string | null {
  const normalizedCode = typeof code === 'string' && code.trim() ? code.trim() : null
  const normalizedDetail = typeof detail === 'string' && detail.trim() ? detail.trim() : null
  if (!normalizedCode) return normalizedDetail
  const known = REASON_CODE_NOTES[normalizedCode]
  if (known) {
    if (normalizedDetail && normalizedDetail !== normalizedCode && !known.includes(normalizedDetail)) {
      return `${known} (${normalizedDetail})`
    }
    return known
  }
  if (normalizedDetail && normalizedDetail !== normalizedCode) {
    return `Status note (${normalizedCode}): ${normalizedDetail}`
  }
  return `Status note: ${normalizedCode}`
}

export function getDownloadFailureMessage(
  model: Pick<HubModelEntry, 'download_reason_code' | 'download_reason'>,
): string {
  return (
    formatReasonCodeNote(model.download_reason_code, model.download_reason)
    ?? 'Check the Live Terminal for details and retry.'
  )
}

function needsAdoption(model: Pick<HubModelEntry, 'reason' | 'reason_code'>): boolean {
  return (model.reason ?? model.reason_code) === 'discovered_in_unadopted_root'
}

export function modelStatusNote(
  model: Pick<HubModelEntry, 'installed' | 'ready' | 'reason' | 'reason_code'>,
): string | null {
  const code = model.reason ?? model.reason_code
  if (model.ready || !code) return null
  if (needsAdoption(model)) return ADOPT_NOTE
  if (code in ALWAYS_SHOWN_NOTES) return ALWAYS_SHOWN_NOTES[code]!
  // "Not Installed" and the download button already say everything else.
  if (!model.installed) return null
  return formatReasonCodeNote(code)
}

export function getModelDownloadButtonPresentation(
  model: Pick<HubModelEntry, 'ready' | 'verified' | 'download_supported' | 'requires_hf_token' | 'download_state'> & {
    installed?: boolean
  },
  hfTokenSaved: boolean,
  isDownloading = false,
): { label: string; primary: boolean } {
  if (isDownloading) {
    return {
      label: model.download_state === 'verifying' ? 'Verifying…' : 'Downloading…',
      primary: !model.ready && !model.verified,
    }
  }
  if (!model.download_supported) {
    return {
      label: model.ready || model.verified ? 'Re-Verify Unavailable' : 'Download Unavailable',
      primary: false,
    }
  }
  if (model.ready || model.verified) {
    return { label: 'Re-Verify SHA-256', primary: false }
  }
  if (model.installed) {
    return { label: 'Verify Files', primary: true }
  }
  if (model.requires_hf_token && !hfTokenSaved) {
    return { label: 'Download & Verify (HF_TOKEN)', primary: true }
  }
  return { label: 'Download & Verify (SHA-256)', primary: true }
}

export function isModelDownloadButtonDisabled(
  model: Pick<HubModelEntry, 'download_supported'>,
  isDownloading = false,
): boolean {
  return isDownloading || !model.download_supported
}

export function getStartingDownloadPatch(
  model: Pick<HubModelEntry, 'download_state'>,
): Pick<
  HubModelEntry,
  | 'download_state'
  | 'download_percent'
  | 'download_bytes_done'
  | 'download_bytes_total'
  | 'download_reason_code'
  | 'download_reason'
> {
  void model
  return {
    download_state: 'downloading',
    download_percent: 0,
    download_bytes_done: 0,
    download_bytes_total: null,
    download_reason_code: null,
    download_reason: null,
  }
}

export function isDownloadProgressIndeterminate(
  model: Pick<HubModelEntry, 'download_bytes_total'>,
): boolean {
  return (
    model.download_bytes_total === null
    || model.download_bytes_total === undefined
    || model.download_bytes_total <= 0
  )
}

export function getAdoptButtonPresentation(
  modelId: string,
  adoptingTarget: string | null,
): { label: string; disabled: boolean } {
  return {
    label: adoptingTarget === modelId ? 'Verifying…' : 'Adopt Local Weights',
    disabled: adoptingTarget !== null,
  }
}

export function getImportButtonPresentation(
  adoptingTarget: string | null,
): { label: string; disabled: boolean } {
  return {
    label: adoptingTarget === '__top__' ? 'Verifying…' : 'Import from Kukkiri',
    disabled: adoptingTarget !== null,
  }
}

export interface SimpleHttpResponse {
  ok: boolean
  status: number
  json: () => Promise<unknown>
}

export type SimpleFetch = (
  input: string,
  init?: RequestInit,
) => Promise<SimpleHttpResponse>

function extractApiError(data: unknown, fallbackStatus?: number): { code: string | null; message: string } {
  const obj = data && typeof data === 'object' ? (data as Record<string, unknown>) : null
  const errObj = obj?.error && typeof obj.error === 'object' ? (obj.error as Record<string, unknown>) : null
  const code =
    typeof errObj?.code === 'string'
      ? errObj.code
      : typeof obj?.code === 'string'
        ? obj.code
        : null
  const message =
    typeof errObj?.message === 'string' && errObj.message.trim()
      ? errObj.message
      : typeof obj?.message === 'string' && obj.message.trim()
        ? obj.message
        : fallbackStatus !== undefined
          ? `Request failed (HTTP ${fallbackStatus}).`
          : 'Request failed.'
  return { code, message }
}

export function shouldReconcileDownloadError(
  status: number | null,
  errorCode?: string | null,
): boolean {
  if (status === null) return true
  if (status === 409 && (errorCode === 'download_in_progress' || !errorCode)) return true
  return false
}

export async function reconcileDownloadState(
  fetchFn: SimpleFetch,
  baseUrl: string,
  modelId: string,
  headers: Record<string, string>,
  existing?: HubModelEntry,
): Promise<HubModelEntry | null> {
  try {
    const res = await fetchFn(
      `${baseUrl}/api/v1/models/${encodeURIComponent(modelId)}/download`,
      { headers },
    )
    if (!res.ok) return null
    const data = (await res.json().catch(() => ({}))) as {
      download?: BackendDownloadState
      download_state?: string | BackendDownloadState
    }
    const incomingState = data.download ?? data.download_state
    if (!incomingState) return null
    return normalizeHubItem(
      {
        model_id: modelId,
        download: typeof incomingState === 'object' ? incomingState : undefined,
        download_state: incomingState,
      },
      existing,
    )
  } catch {
    return null
  }
}

export async function saveHfTokenRequest(
  fetchFn: SimpleFetch,
  baseUrl: string,
  headers: Record<string, string>,
  token: string,
): Promise<{ ok: true } | { ok: false; error: string }> {
  try {
    const res = await fetchFn(`${baseUrl}/api/v1/credentials/huggingface`, {
      method: 'PUT',
      headers,
      body: JSON.stringify({ token }),
    })
    if (res.ok) return { ok: true }
    const data = await res.json().catch(() => ({}))
    return { ok: false, error: extractApiError(data, res.status).message }
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) }
  }
}

export async function registerCustomLoraRequest(
  fetchFn: SimpleFetch,
  baseUrl: string,
  headers: Record<string, string>,
  path: string,
): Promise<{ ok: true; sha256: string | null } | { ok: false; error: string }> {
  try {
    const res = await fetchFn(`${baseUrl}/api/v1/models/lora/register`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ path }),
    })
    const data = (await res.json().catch(() => ({}))) as {
      sha256?: string
      lora?: { sha256?: string }
    }
    if (res.ok) {
      return { ok: true, sha256: data.lora?.sha256 ?? data.sha256 ?? null }
    }
    return { ok: false, error: extractApiError(data, res.status).message }
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) }
  }
}

export async function cancelDownloadRequest(
  fetchFn: SimpleFetch,
  baseUrl: string,
  modelId: string,
  headers: Record<string, string>,
): Promise<
  | { ok: true; downloadState: BackendDownloadState | null }
  | { ok: false; error: string }
> {
  try {
    const res = await fetchFn(
      `${baseUrl}/api/v1/models/${encodeURIComponent(modelId)}/download/cancel`,
      {
        method: 'POST',
        headers,
      },
    )
    const data = (await res.json().catch(() => ({}))) as {
      download?: BackendDownloadState
      download_state?: BackendDownloadState
    }
    if (res.ok) {
      const snap = data.download ?? data.download_state ?? null
      return { ok: true, downloadState: snap && typeof snap === 'object' ? snap : null }
    }
    return { ok: false, error: extractApiError(data, res.status).message }
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) }
  }
}

export function shouldApplyPollResult(currentSeq: number, capturedSeq: number): boolean {
  return currentSeq === capturedSeq
}

export const MAX_POLL_ERRORS = 3

export function evaluatePollFailure(
  status: number | null,
  consecutiveErrors: number,
  maxErrors = MAX_POLL_ERRORS,
): { stop: boolean; nextErrors: number; reason: string } {
  if (status === 404) {
    return {
      stop: true,
      nextErrors: consecutiveErrors + 1,
      reason: 'Download status endpoint returned 404 (not found). Refreshed the Model Hub.',
    }
  }
  const nextErrors = consecutiveErrors + 1
  const stop = nextErrors >= maxErrors
  const detail = status !== null ? `HTTP ${status}` : 'network error'
  return {
    stop,
    nextErrors,
    reason: stop
      ? `Stopped polling download status after ${nextErrors} consecutive errors (${detail}). Refreshed the Model Hub.`
      : `Temporary error polling download status (${detail}).`,
  }
}

export function SpecialistReadinessBadges({ model }: { model: HubModelEntry }) {
  return (
    <div className="m3-hub-card-badges m3-specialist-strip" aria-label="Specialist artifact states">
      <span className={`m3-specialist-state${model.installed ? ' m3-specialist-state-on' : ''}`}>
        {model.installed ? 'Installed' : 'Not installed'}
      </span>
      <span className="m3-specialist-sep" aria-hidden="true">·</span>
      <span className={`m3-specialist-state${model.verified ? ' m3-specialist-state-on' : ''}`}>
        {model.verified ? 'Verified' : 'Not verified'}
      </span>
      <span className="m3-specialist-sep" aria-hidden="true">·</span>
      <span className={`m3-specialist-state${model.ready ? ' m3-specialist-state-ready' : ''}`}>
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

export type ModelCategoryGroup = Exclude<ModelCategory, 'all'>

export interface ModelFamilyGroup {
  key: string
  title: string
  summary: string
  isMultiVariant: boolean
  defaultExpanded: boolean
  models: HubModelEntry[]
  readyCount: number
  installedCount: number
  vramSummary: string
}

export interface ModelCategorySection {
  id: ModelCategoryGroup
  title: string
  summary: string
  totalCount: number
  readyCount: number
  installedCount: number
  multiVariantCount: number
  families: ModelFamilyGroup[]
}

const CATEGORY_SECTION_META: ReadonlyArray<{
  id: ModelCategoryGroup
  title: string
  summary: string
}> = [
  {
    id: 'restoration',
    title: 'De-Mosaic & Blur Restoration',
    summary: 'Generative LTX, BasicVSR++, deblur, face enhancement & identity specialists',
  },
  {
    id: 'upscale',
    title: 'Video Upscalers',
    summary: 'Fast 4× Spandrel & diffusion super-resolution engines',
  },
  {
    id: 'detector',
    title: 'Detectors & Routers',
    summary: 'Mosaic segmentation detector & CPU face routing checkpoints',
  },
  {
    id: 'subtitle',
    title: 'Subtitles & Speech',
    summary: 'Local offline transcription & English translation',
  },
  {
    id: 'lora',
    title: 'LoRA Adapters',
    summary: 'Optional gated IC-LoRA weights & custom fine-tunes',
  },
]

interface FamilyRule {
  key: string
  title: string
  summary: string
  order: number
  defaultExpanded: boolean
  match: (id: string) => boolean
  variantRank?: (id: string) => number
}

const KNOWN_FAMILY_RULES: ReadonlyArray<FamilyRule> = [
  {
    key: 'kiyo',
    title: 'Kiyo Restoration Suite',
    summary: 'Temporal LTX-2.5 generative default & fast BasicVSR++ TensorRT previewer',
    order: 10,
    defaultExpanded: true,
    match: (id) => id.startsWith('kiyo-'),
    variantRank: (id) => (id === 'kiyo-ltx-v1.2' ? 0 : id === 'kiyo-v4' ? 1 : 2),
  },
  {
    key: 'open-jasna',
    title: 'Open-Jasna LTX',
    summary: 'Long-window generative LTX restoration pipeline',
    order: 20,
    defaultExpanded: true,
    match: (id) => id.startsWith('open-jasna'),
  },
  {
    key: 'seedvr2',
    title: 'SeedVR2 Diffusion Rescue',
    summary: 'One-step diffusion restoration checkpoints (Apache-2.0)',
    order: 30,
    defaultExpanded: false,
    match: (id) => id.startsWith('seedvr2'),
  },
  {
    key: 'restormer',
    title: 'Restormer Deblur Specialists',
    summary: 'Single-image defocus & motion deblurring checkpoints (MIT)',
    order: 40,
    defaultExpanded: false,
    match: (id) => id.startsWith('restormer-'),
    variantRank: (id) => (id === 'restormer-defocus' ? 0 : id === 'restormer-motion' ? 1 : 2),
  },
  {
    key: 'face-enhancement',
    title: 'Face Enhancement Specialists',
    summary: 'Opt-in face depixelation & restoration backends (CodeFormer / GFPGAN)',
    order: 50,
    defaultExpanded: false,
    match: (id) => id === 'codeformer' || id.startsWith('codeformer-') || id.startsWith('gfpgan'),
    variantRank: (id) => (id.startsWith('codeformer') ? 0 : id.startsWith('gfpgan') ? 1 : 2),
  },
  {
    key: 'face-identity',
    title: 'Face Identity Lock (Opt-In)',
    summary: 'Non-commercial identity extractor, swapper, mask & scorer pack',
    order: 60,
    defaultExpanded: false,
    match: (id) =>
      id.startsWith('arcface')
      || id.startsWith('hyperswap')
      || id.startsWith('ghost')
      || id.startsWith('xseg')
      || id.startsWith('edgeface'),
    variantRank: (id) => {
      if (id.startsWith('arcface')) return 0
      if (id.startsWith('hyperswap')) return 1
      if (id.startsWith('ghost')) return 2
      if (id.startsWith('xseg')) return 3
      if (id.startsWith('edgeface')) return 4
      return 9
    },
  },
  {
    key: 'fast-spandrel',
    title: 'Fast 4× Spandrel Upscalers',
    summary: 'Compact CUDA super-resolution models safe for 6 GB GPUs',
    order: 10,
    defaultExpanded: false,
    match: (id) => id.startsWith('fast.'),
    variantRank: (id) => {
      if (id === 'fast.realesrgan-x4plus') return 0
      if (id === 'fast.span') return 1
      if (id === 'fast.realplksr') return 2
      return 9
    },
  },
  {
    key: 'flashvsr',
    title: 'FlashVSR+ Diffusion Upscalers',
    summary: 'Streaming diffusion video super-resolution checkpoints',
    order: 20,
    defaultExpanded: false,
    match: (id) => id.startsWith('flashvsr'),
  },
  {
    key: 'detectors-routers',
    title: 'Detectors & Face Routers',
    summary: 'Mosaic segmentation detector & CPU face routing checkpoint',
    order: 10,
    defaultExpanded: true,
    match: (id) => id.startsWith('rfdetr') || id.startsWith('yunet'),
    variantRank: (id) => (id.startsWith('rfdetr') ? 0 : id.startsWith('yunet') ? 1 : 2),
  },
  {
    key: 'faster-whisper',
    title: 'Faster-Whisper Speech Models',
    summary: 'Local CTranslate2 transcription & English translation models',
    order: 10,
    defaultExpanded: false,
    match: (id) => id.startsWith('faster-whisper'),
  },
  {
    key: 'ltx-ic-loras',
    title: 'LTX-2.5 IC-LoRAs',
    summary: 'Official gated Lightricks reference-anchored LoRA weights',
    order: 10,
    defaultExpanded: false,
    match: (id) => id.startsWith('ltx-2.5-ic-lora'),
  },
]

function humanizeFamilyPrefix(prefix: string): string {
  return prefix
    .split(/[-_.]+/)
    .filter(Boolean)
    .map((part) => (part.length <= 3 ? part.toUpperCase() : part[0]!.toUpperCase() + part.slice(1)))
    .join(' ')
}

function inferAutomaticFamilyKey(modelId: string): string {
  const lowered = modelId.trim().toLowerCase()
  const dotIdx = lowered.indexOf('.')
  if (dotIdx > 0) {
    return `auto:${lowered.slice(0, dotIdx)}`
  }
  const variantMatch = lowered.match(
    /^([a-z][a-z0-9]*(?:-[a-z]+)?)-(?:v?\d|small|base|medium|large|turbo|xl|fp\d|int\d|fast|lite|pro|defocus|motion|detail)/i,
  )
  if (variantMatch?.[1]) {
    return `auto:${variantMatch[1]}`
  }
  return `single:${lowered}`
}

export function getModelCategoryGroup(
  model: Pick<HubModelEntry, 'model_id' | 'category'>,
): ModelCategoryGroup {
  if (model.model_id.toLowerCase().startsWith('yunet')) return 'detector'
  return model.category
}

export function resolveModelFamily(model: HubModelEntry): {
  key: string
  title: string
  summary: string
  order: number
  defaultExpanded: boolean
  variantRank: number
} {
  const id = model.model_id.trim().toLowerCase()
  const matched = KNOWN_FAMILY_RULES.find((rule) => rule.match(id))
  if (matched) {
    return {
      key: matched.key,
      title: matched.title,
      summary: matched.summary,
      order: matched.order,
      defaultExpanded: matched.defaultExpanded,
      variantRank: matched.variantRank ? matched.variantRank(id) : 50,
    }
  }
  const autoKey = inferAutomaticFamilyKey(id)
  if (autoKey.startsWith('auto:')) {
    const prefix = autoKey.slice(5)
    return {
      key: autoKey,
      title: `${humanizeFamilyPrefix(prefix)} Family`,
      summary: `Grouped variations sharing the “${prefix}” prefix`,
      order: 80,
      defaultExpanded: false,
      variantRank: 50,
    }
  }
  return {
    key: autoKey,
    title: model.display_name,
    summary: model.description,
    order: 90,
    defaultExpanded: true,
    variantRank: 0,
  }
}

function summarizeVramBadges(models: HubModelEntry[]): string {
  const badges = new Set(models.map((m) => m.vram_badge))
  if (badges.size === 1) return models[0]!.vram_badge
  const has6 = badges.has('6 GB Safe')
  const has12 = badges.has('12 GB FP8')
  const hasExp = badges.has('12 GB+ · Experimental')
  if (has6 && hasExp) return '6–12 GB+ · Exp.'
  if (has6 && has12) return '6–12 GB'
  if (has12 && hasExp) return '12 GB+ · Exp.'
  return 'Mixed VRAM'
}

function formatReadinessPill(readyCount: number, installedCount: number, totalCount: number): {
  label: string
  tone: 'ready' | 'primary' | 'neutral'
} {
  if (readyCount > 0 && readyCount === totalCount) {
    return { label: `${readyCount}/${totalCount} Ready`, tone: 'ready' }
  }
  if (readyCount > 0) {
    return {
      label: installedCount > readyCount
        ? `${readyCount}/${totalCount} Ready · ${installedCount} Inst.`
        : `${readyCount}/${totalCount} Ready`,
      tone: 'ready',
    }
  }
  if (installedCount > 0) {
    return { label: `${installedCount}/${totalCount} Installed`, tone: 'primary' }
  }
  return { label: `0/${totalCount} Ready`, tone: 'neutral' }
}

export function groupModelsByCategoryAndFamily(models: HubModelEntry[]): ModelCategorySection[] {
  const byCategory = new Map<ModelCategoryGroup, HubModelEntry[]>()
  for (const model of models) {
    const groupId = getModelCategoryGroup(model)
    const bucket = byCategory.get(groupId)
    if (bucket) bucket.push(model)
    else byCategory.set(groupId, [model])
  }

  const sections: ModelCategorySection[] = []
  for (const meta of CATEGORY_SECTION_META) {
    const categoryModels = byCategory.get(meta.id)
    if (!categoryModels || categoryModels.length === 0) continue

    const familyMap = new Map<
      string,
      {
        key: string
        title: string
        summary: string
        order: number
        defaultExpanded: boolean
        entries: Array<{ model: HubModelEntry; variantRank: number }>
      }
    >()

    for (const model of categoryModels) {
      const resolved = resolveModelFamily(model)
      const familyKey = `${meta.id}:${resolved.key}`
      const existing = familyMap.get(familyKey)
      if (existing) {
        existing.entries.push({ model, variantRank: resolved.variantRank })
      } else {
        familyMap.set(familyKey, {
          key: familyKey,
          title: resolved.title,
          summary: resolved.summary,
          order: resolved.order,
          defaultExpanded: resolved.defaultExpanded,
          entries: [{ model, variantRank: resolved.variantRank }],
        })
      }
    }

    const families: ModelFamilyGroup[] = [...familyMap.values()]
      .sort((a, b) => a.order - b.order || a.title.localeCompare(b.title))
      .map((family) => {
        const sortedModels = family.entries
          .sort((a, b) => a.variantRank - b.variantRank || a.model.model_id.localeCompare(b.model.model_id))
          .map((entry) => entry.model)
        const isMultiVariant = sortedModels.length >= 2
        const readyCount = sortedModels.filter((m) => m.ready).length
        const installedCount = sortedModels.filter((m) => m.installed).length
        return {
          key: family.key,
          title: family.title,
          summary: family.summary,
          isMultiVariant,
          defaultExpanded: isMultiVariant ? family.defaultExpanded : true,
          models: sortedModels,
          readyCount,
          installedCount,
          vramSummary: summarizeVramBadges(sortedModels),
        }
      })

    sections.push({
      id: meta.id,
      title: meta.title,
      summary: meta.summary,
      totalCount: categoryModels.length,
      readyCount: categoryModels.filter((m) => m.ready).length,
      installedCount: categoryModels.filter((m) => m.installed).length,
      multiVariantCount: families.filter((f) => f.isMultiVariant).length,
      families,
    })
  }
  return sections
}

export function computeHubDisclosureState(
  sections: ModelCategorySection[],
  expandedCategories: Record<string, boolean>,
  expandedFamilies: Record<string, boolean>,
  searchQuery: string,
): {
  openCategories: Record<string, boolean>
  openFamilies: Record<string, boolean>
} {
  const isSearching = searchQuery.trim().length > 0
  const openCategories: Record<string, boolean> = {}
  const openFamilies: Record<string, boolean> = {}
  for (const section of sections) {
    openCategories[section.id] = isSearching ? true : (expandedCategories[section.id] ?? true)
    for (const family of section.families) {
      if (!family.isMultiVariant) continue
      openFamilies[family.key] = isSearching
        ? true
        : (expandedFamilies[family.key] ?? family.defaultExpanded)
    }
  }
  return { openCategories, openFamilies }
}

function HubChevron({ expanded }: { expanded: boolean }) {
  return (
    <svg
      className={`m3-hub-chevron${expanded ? ' m3-hub-chevron-open' : ''}`}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="m9 6 6 6-6 6" />
    </svg>
  )
}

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
    size_label: '15.4 GB (1-Click or Optional Import)',
    vram_badge: '12 GB FP8',
    sha256_badge: 'SHA-256 43e7d04b…bfb09',
    local_path: null,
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
    size_label: '197 MB (weights + FP16 ONNX)',
    vram_badge: '6 GB Safe',
    sha256_badge: 'SHA-256 43a37ca6…1327',
    local_path: null,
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
    local_path: null,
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
    local_path: null,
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
    local_path: null,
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
    size_label: '464 MB',
    vram_badge: '6 GB Safe',
    sha256_badge: 'SHA-256 Pinned (Systran)',
    local_path: null,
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
    size_label: 'Size not pinned',
    vram_badge: '12 GB FP8',
    sha256_badge: 'Unpinned (Download unavailable)',
    local_path: null,
    download_supported: false,
    download_state: 'idle',
    download_percent: 0,
    description: 'Alternate all-region generative LTX candidate (121-frame / 17-frame overlap). Exact checkpoint SHA-256 is not pinned yet, so in-app download is disabled.',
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
    size_label: '12.6 GB',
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
    size_label: '5.3 GB',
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
    size_label: 'Size not pinned (Gated IC-LoRAs)',
    vram_badge: '12 GB FP8',
    sha256_badge: 'Unpinned (Auth pin pending)',
    local_path: null,
    download_supported: false,
    download_state: 'idle',
    download_percent: 0,
    description: 'Gated Lightricks IC-LoRA candidate weights (Deblur, Restore, Decompression, Refine-Details). Exact SHA-256 pin is pending authenticated verification, so in-app download is disabled.',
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
    size_label: '431 MB',
    vram_badge: '6 GB Safe',
    sha256_badge: 'SHA-256 c7480977…f766',
    local_path: null,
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

.m3-hub-scope .nle-hub-top-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr));
  gap: 12px;
  align-items: stretch;
}

.m3-hub-scope .nle-first-run-setup {
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 16px;
}

.m3-hub-scope .nle-setup-source-options,
.m3-hub-scope .nle-setup-controls,
.m3-hub-scope .nle-setup-row-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
}

.m3-hub-scope .nle-setup-source-option {
  display: inline-flex;
  align-items: flex-start;
  gap: 7px;
  padding: 8px 10px;
  border: 1px solid var(--m3-outline);
  border-radius: var(--m3-radius-md);
  background: var(--m3-surface-container-high);
  cursor: pointer;
}

.m3-hub-scope .nle-setup-source-option input,
.m3-hub-scope .nle-setup-model-checkbox {
  margin-top: 2px;
  accent-color: var(--m3-primary);
}

.m3-hub-scope .nle-setup-summary {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 16px;
  color: var(--m3-on-surface-variant);
  font-size: 0.8125rem;
  font-variant-numeric: tabular-nums;
}

.m3-hub-scope .nle-setup-model-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 420px;
  overflow: auto;
}

.m3-hub-scope .nle-setup-model-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  gap: 8px 16px;
  padding: 9px 10px;
  border: 1px solid var(--m3-outline);
  border-radius: var(--m3-radius-md);
  background: color-mix(in srgb, var(--m3-surface-container-high) 70%, transparent);
}

.m3-hub-scope .nle-setup-model-choice {
  display: flex;
  align-items: flex-start;
  gap: 9px;
  min-width: 0;
}

.m3-hub-scope .nle-setup-model-copy {
  display: flex;
  flex-direction: column;
  gap: 3px;
  min-width: 0;
  font-size: 0.8125rem;
}

.m3-hub-scope .nle-setup-model-copy small,
.m3-hub-scope .nle-setup-model-status {
  color: var(--m3-on-surface-variant);
  font-size: 0.75rem;
}

.m3-hub-scope .nle-setup-model-copy a {
  color: var(--m3-primary);
  overflow-wrap: anywhere;
}

.m3-hub-scope .nle-setup-model-status-error {
  color: var(--m3-danger);
}

.m3-hub-scope .nle-setup-model-status-success {
  color: var(--m3-success);
}

.m3-hub-scope .nle-setup-status-line {
  margin: 0;
  color: var(--m3-on-surface-variant);
  font-size: 0.8125rem;
}

@media (max-width: 640px) {
  .m3-hub-scope .nle-setup-model-row {
    grid-template-columns: minmax(0, 1fr);
  }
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

@keyframes nle-indeterminate-slide {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(300%); }
}

.m3-hub-scope .nle-progress-fill-indeterminate {
  width: 35%;
  animation: nle-indeterminate-slide 1.2s ease-in-out infinite;
}

.m3-hub-scope .m3-model-card-error {
  margin: 0 0 8px;
  font-size: 0.75rem;
  color: var(--m3-on-error-container);
  background: var(--m3-error-container);
  border: 1px solid var(--m3-danger);
  padding: 4px 10px;
  border-radius: var(--m3-radius-sm);
}

.m3-hub-scope .m3-model-card-info {
  margin: 0 0 8px;
  font-size: 0.75rem;
  color: var(--m3-on-surface);
  background: var(--m3-primary-container);
  border: 1px solid var(--m3-primary);
  padding: 4px 10px;
  border-radius: var(--m3-radius-sm);
}

.m3-hub-scope .m3-inline-field-error {
  margin: 6px 0 0;
  font-size: 0.75rem;
  color: var(--m3-on-error-container);
  font-weight: 600;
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
  box-shadow: 0 4px 12px -4px color-mix(in srgb, var(--m3-primary) 55%, transparent);
}

.m3-hub-btn-primary:hover:not(:disabled) {
  background: var(--nrm-accent-hover, color-mix(in srgb, var(--m3-primary) 88%, #ffffff));
  border-color: var(--nrm-accent-hover, var(--m3-primary));
  color: var(--m3-on-primary);
  box-shadow: 0 6px 18px -6px color-mix(in srgb, var(--m3-primary) 70%, transparent);
}

.m3-specialist-strip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: var(--m3-radius-sm);
  border: 1px solid var(--m3-outline);
  background: color-mix(in srgb, var(--m3-surface-container-high) 65%, transparent);
  color: var(--m3-on-surface-variant);
  font-size: 0.6875rem;
  font-weight: 500;
  line-height: 1.3;
}

.m3-specialist-state-on {
  color: var(--m3-on-surface);
}

.m3-specialist-state-ready {
  color: var(--m3-success);
  font-weight: 600;
}

.m3-specialist-sep {
  opacity: 0.45;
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

.m3-hub-bulk-controls {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.m3-hub-sections {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.m3-hub-category {
  border: 1px solid var(--m3-outline);
  border-radius: var(--m3-radius-lg);
  background: var(--m3-surface-container);
  overflow: hidden;
}

.m3-hub-category-header {
  display: flex;
  width: 100%;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 14px;
  border: 0;
  background: var(--m3-surface-container);
  color: var(--m3-on-surface);
  text-align: left;
  cursor: pointer;
  transition: background-color 120ms ease-out;
}

.m3-hub-category-header:hover {
  background: var(--m3-surface-container-high);
}

.m3-hub-category-header:focus-visible,
.m3-hub-family-header:focus-visible {
  outline: none;
  box-shadow: inset 0 0 0 2px var(--m3-primary);
}

.m3-hub-category-title-wrap,
.m3-hub-family-title-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
  flex: 1 1 auto;
}

.m3-hub-category-copy,
.m3-hub-family-copy {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

.m3-hub-category-title {
  font-size: 0.875rem;
  font-weight: 600;
  color: var(--m3-on-surface);
}

.m3-hub-category-summary {
  font-size: 0.75rem;
  color: var(--m3-on-surface-variant);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.m3-hub-header-pills {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: flex-end;
  gap: 6px;
  flex: none;
}

.m3-hub-chevron {
  width: 15px;
  height: 15px;
  flex: none;
  color: var(--m3-on-surface-variant);
  transition: transform 140ms ease-out, color 140ms ease-out;
}

.m3-hub-chevron-open {
  transform: rotate(90deg);
  color: var(--m3-on-surface);
}

.m3-hub-category-body {
  border-top: 1px solid var(--m3-outline);
  display: flex;
  flex-direction: column;
}

.m3-hub-collapse-panel[hidden] {
  display: none;
}

.m3-hub-family {
  background: var(--m3-surface-container);
}

.m3-hub-family + .m3-hub-family,
.m3-hub-family + .m3-model-row,
.m3-model-row + .m3-hub-family,
.m3-model-row + .m3-model-row {
  border-top: 1px solid var(--m3-outline);
}

.m3-hub-family-header {
  display: flex;
  width: 100%;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 9px 14px 9px 24px;
  border: 0;
  background: color-mix(in srgb, var(--m3-bg-raised) 55%, var(--m3-bg-panel));
  color: var(--m3-on-surface);
  text-align: left;
  cursor: pointer;
  transition: background-color 120ms ease-out;
}

.m3-hub-family-header:hover {
  background: var(--m3-surface-container-high);
}

.m3-hub-family-title {
  font-size: 0.8125rem;
  font-weight: 600;
  color: var(--m3-on-surface);
}

.m3-hub-family-summary {
  font-size: 0.75rem;
  color: var(--m3-on-surface-variant);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.m3-hub-family-list {
  display: flex;
  flex-direction: column;
  border-top: 1px solid var(--m3-outline);
  background: var(--m3-surface-container);
}

.m3-model-row {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px 14px;
  background: var(--m3-surface-container);
  transition: background-color 120ms ease-out;
}

.m3-model-row:hover {
  background: color-mix(in srgb, var(--m3-bg-raised) 38%, var(--m3-bg-panel));
}

.m3-model-row-nested {
  padding-left: 38px;
  background: color-mix(in srgb, var(--nrm-bg-app, #171A1D) 30%, var(--m3-bg-panel));
}

.m3-model-row-nested + .m3-model-row-nested {
  border-top: 1px solid var(--m3-outline);
}

.m3-model-row-top {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
}

.m3-model-row-main {
  display: flex;
  flex-direction: column;
  gap: 5px;
  min-width: 0;
  flex: 1 1 320px;
}

.m3-model-row-heading {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.m3-model-row-title {
  margin: 0;
  font-size: 0.875rem;
  font-weight: 600;
  color: var(--m3-on-surface);
}

.m3-model-id-chip {
  padding: 1px 6px;
  border-radius: var(--m3-radius-sm);
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container-high);
  color: var(--m3-on-surface-variant);
  font-family: var(--m3-mono);
  font-size: 0.75rem;
}

.m3-model-row-desc {
  margin: 0;
  font-size: 0.8125rem;
  line-height: 1.45;
  color: var(--m3-on-surface-variant);
  max-width: 74ch;
}

.m3-model-row-side {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 8px;
  flex: 0 0 auto;
}

.m3-model-row-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
  font-size: 0.75rem;
  font-variant-numeric: tabular-nums;
  color: var(--m3-on-surface-variant);
}

.m3-model-row-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.m3-model-row-badges .m3-hub-card-badges {
  margin-bottom: 0;
}

@media (max-width: 760px) {
  .m3-hub-category-summary,
  .m3-hub-family-summary {
    white-space: normal;
  }

  .m3-model-row-nested {
    padding-left: 20px;
  }

  .m3-model-row-side,
  .m3-model-row-meta {
    align-items: flex-start;
    justify-content: flex-start;
  }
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

.m3-hub-scope .m3-hub-card-badges:not(.m3-specialist-strip) {
  border: none;
  background: transparent;
  padding: 0;
  margin: 0;
  box-shadow: none;
}

.m3-hub-scope .nle-check-inline {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
}

.m3-hub-scope .nle-check-inline > span {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 6px;
}

.m3-hub-scope .nle-card-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.m3-hub-scope .nle-inline-form {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 8px;
}

.m3-hub-scope .nle-inline-form .m3-hub-input {
  flex: 1 1 220px;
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
  initialModels?: HubModelEntry[]
  activeLoraPath?: string | null
  onActiveLoraChange?: (loraPath: string | null) => void
  onLicenseAcceptedChange?: (accepted: boolean) => void
  onModelsChanged?: () => void
  /** Integration mount for the shared installer progress dashboard. */
  installerProgressSlot?: ReactNode
}

/** The job settings carry their own acceptance flag; keep it in step with the Model Hub. */
export function withLicenseAcceptance<T extends { non_commercial_accepted?: boolean }>(settings: T, accepted: boolean): T {
  return settings.non_commercial_accepted === accepted ? settings : { ...settings, non_commercial_accepted: accepted }
}

export function ModelHubPanel({
  coreBaseUrl,
  sessionToken,
  coreConnected,
  initialCategory = 'all',
  initialSearch = '',
  initialModels,
  activeLoraPath,
  onActiveLoraChange,
  onLicenseAcceptedChange,
  onModelsChanged,
  installerProgressSlot,
}: ModelHubPanelProps) {
  // Refs keep callbacks stable even when the parent passes new closures each render.
  const licenseAcceptedRef = useRef(onLicenseAcceptedChange)
  licenseAcceptedRef.current = onLicenseAcceptedChange
  const onModelsChangedRef = useRef(onModelsChanged)
  onModelsChangedRef.current = onModelsChanged
  const [category, setCategory] = useState<ModelCategory>(initialCategory)
  const [searchQuery, setSearchQuery] = useState(initialSearch)
  const [models, setModels] = useState<HubModelEntry[]>(initialModels ?? BUILTIN_MODEL_CATALOG)
  const [expandedCategories, setExpandedCategories] = useState<Record<string, boolean>>({})
  const [expandedFamilies, setExpandedFamilies] = useState<Record<string, boolean>>({})
  const [kukkiriRoot, setKukkiriRoot] = useState('')
  const [hfTokenInput, setHfTokenInput] = useState('')
  const [hfTokenSaved, setHfTokenSaved] = useState(false)
  const [statusMessage, setStatusMessage] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [busyModelId, setBusyModelId] = useState<string | null>(null)
  const [setupSource, setSetupSource] = useState<'nirmal' | 'kukkiri'>('nirmal')
  const [setupSelectedIds, setSetupSelectedIds] = useState<string[]>(['kiyo-ltx-v1.2', 'rfdetr-seg-medium'])
  const [setupQueueStatuses, setSetupQueueStatuses] = useState<Record<string, SetupQueueEntry>>({})
  const [setupQueueRunning, setSetupQueueRunning] = useState(false)
  const [setupQueueCurrentModelId, setSetupQueueCurrentModelId] = useState<string | null>(null)
  const [ltxNonCommercialAccepted, setLtxNonCommercialAccepted] = useState(() => licenseAccepted())
  const [licenseAcceptanceBusy, setLicenseAcceptanceBusy] = useState(false)
  const [licenseAcceptanceError, setLicenseAcceptanceError] = useState<string | null>(null)
  const [adoptingTarget, setAdoptingTarget] = useState<string | null>(null)
  const [cardMessages, setCardMessages] = useState<Record<string, { text: string; tone: 'error' | 'warning' | 'info' }>>({})
  const modelsRef = useRef<HubModelEntry[]>(models)
  modelsRef.current = models
  const abortControllersRef = useRef<Record<string, AbortController>>({})
  const modelActionSeqRef = useRef<Record<string, number>>({})
  const pollErrorCountsRef = useRef<Record<string, number>>({})
  const pollStoppedRef = useRef<Set<string>>(new Set())
  const setupQueueStopRequestedRef = useRef(false)
  const setupQueueCurrentModelIdRef = useRef<string | null>(null)
  const setupQueueRunActiveRef = useRef(false)
  const setCardMessage = useCallback((modelId: string, text: string, tone: 'error' | 'warning' | 'info' = 'info') => {
    setCardMessages((prev) => ({ ...prev, [modelId]: { text, tone } }))
  }, [])
  const clearCardMessage = useCallback((modelId: string) => {
    setCardMessages((prev) => {
      if (!(modelId in prev)) return prev
      const next = { ...prev }
      delete next[modelId]
      return next
    })
  }, [])
  const bumpActionSeq = useCallback((modelId: string): number => {
    const next = (modelActionSeqRef.current[modelId] ?? 0) + 1
    modelActionSeqRef.current[modelId] = next
    return next
  }, [])
  const [loraPathInput, setLoraPathInput] = useState('')
  const [selectedLoraPath, setSelectedLoraPath] = useState<string | null>(activeLoraPath ?? null)
  const selectedLoraPathRef = useRef<string | null>(selectedLoraPath)
  selectedLoraPathRef.current = selectedLoraPath
  // The default row stands for the LoRA built into Kiyo LTX (empty path = send no override),
  // so it works on any PC.
  const [customLoras, setCustomLoras] = useState<CustomLoraItem[]>(() => {
    const builtIn = {
      name: 'ltx-v1.2-lora.safetensors (Default 128-Rank)',
      path: '',
      weight: 1.05,
      enabled: !activeLoraPath,
      sha256: null,
    }
    return activeLoraPath
      ? [builtIn, { name: activeLoraPath.split(/[\\/]/).pop() || activeLoraPath, path: activeLoraPath, weight: 1, enabled: true, sha256: null }]
      : [builtIn]
  })

  useEffect(() => {
    const controllers = abortControllersRef.current
    return () => {
      setupQueueStopRequestedRef.current = true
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
    setCustomLoras((prev) => prev.map((item) => ({ ...item, enabled: item.path === (path ?? '') })))
    notifyActiveLoraChange(path, onActiveLoraChange)
  }, [onActiveLoraChange])

  useEffect(() => {
    if (activeLoraPath === undefined) return
    selectedLoraPathRef.current = activeLoraPath
    setSelectedLoraPath(activeLoraPath)
    setCustomLoras((prev) => {
      if (activeLoraPath === null) return prev.map((item) => ({ ...item, enabled: item.path === '' }))
      const existing = prev.some((item) => item.path === activeLoraPath)
      const synchronized = prev.map((item) => ({ ...item, enabled: item.path === activeLoraPath }))
      if (existing) return synchronized
      const name = activeLoraPath.split(/[\\/]/).pop() || activeLoraPath
      return [...synchronized, { name, path: activeLoraPath, weight: 1, enabled: true, sha256: null }]
    })
  }, [activeLoraPath])

  const handleLtxLicenseAcceptanceChange = useCallback(async (accepted: boolean) => {
    setLicenseAcceptanceError(null)
    let confirmed = accepted
    if (coreConnected && coreBaseUrl && authHeaders) {
      setLicenseAcceptanceBusy(true)
      try {
        const response = await fetch(`${coreBaseUrl}/api/v1/models/license-acceptance`, {
          method: 'PUT',
          headers: authHeaders,
          body: JSON.stringify(ltxLicenseAcceptanceBody(accepted)),
        })
        const data = await response.json().catch(() => ({}))
        if (!response.ok) {
          const msg = `Could not record Non-Commercial §2.2 acknowledgement: ${extractApiError(data, response.status).message}`
          setLicenseAcceptanceError(msg)
          setStatusMessage(msg)
          return
        }
        confirmed = resolveServerLicenseAcceptance(data as { non_commercial_accepted?: unknown }, accepted)
      } catch (err) {
        const msg = `Could not record Non-Commercial §2.2 acknowledgement: ${err instanceof Error ? err.message : String(err)}`
        setLicenseAcceptanceError(msg)
        setStatusMessage(msg)
        return
      } finally {
        setLicenseAcceptanceBusy(false)
      }
    }
    setLtxNonCommercialAccepted(confirmed)
    licenseAcceptedRef.current?.(confirmed)
    storeLicenseChoice(confirmed)
    setStatusMessage(confirmed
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
          non_commercial_accepted?: boolean
        }
        // Installation accepted the licenses; bring Core in line with this device's choice.
        const accepted = licenseAccepted()
        if (payload.non_commercial_accepted !== accepted) {
          await pushLicenseChoice(coreBaseUrl, authHeaders)
        }
        setLtxNonCommercialAccepted(accepted)
        if (accepted) licenseAcceptedRef.current?.(true)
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
        .filter(
          (m) =>
            (m.download_state === 'downloading' || m.download_state === 'verifying')
            && !pollStoppedRef.current.has(m.model_id),
        )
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
        if (pollStoppedRef.current.has(modelId)) continue
        const capturedSeq = modelActionSeqRef.current[modelId] ?? 0
        try {
          const res = await fetch(
            `${coreBaseUrl}/api/v1/models/${encodeURIComponent(modelId)}/download`,
            { headers: authHeaders },
          )
          if (cancelled || !shouldApplyPollResult(modelActionSeqRef.current[modelId] ?? 0, capturedSeq)) {
            continue
          }
          if (!res.ok) {
            const evaluation = evaluatePollFailure(res.status, pollErrorCountsRef.current[modelId] ?? 0)
            pollErrorCountsRef.current[modelId] = evaluation.nextErrors
            if (evaluation.stop) {
              pollStoppedRef.current.add(modelId)
              needsHubRefresh = true
              setCardMessage(modelId, evaluation.reason, 'error')
              setStatusMessage(`${modelId}: ${evaluation.reason}`)
            }
            continue
          }
          pollErrorCountsRef.current[modelId] = 0
          const data = (await res.json().catch(() => ({}))) as {
            model_id?: string
            download?: BackendDownloadState
            download_state?: string | BackendDownloadState
          }
          if (cancelled || !shouldApplyPollResult(modelActionSeqRef.current[modelId] ?? 0, capturedSeq)) {
            continue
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
            pollStoppedRef.current.delete(modelId)
            if (updated.download_state === 'completed') {
              const msg = `Completed download & SHA-256 verification for ${modelId}.`
              setCardMessage(modelId, msg, 'info')
              setStatusMessage(msg)
              onModelsChangedRef.current?.()
            } else if (updated.download_state === 'failed') {
              const detail = getDownloadFailureMessage(updated)
              setCardMessage(modelId, `Download failed: ${detail}`, 'error')
              setStatusMessage(`Download for ${modelId} failed: ${detail}`)
            } else {
              const msg = `Download for ${modelId} ended with status: ${updated.download_state}.`
              setCardMessage(modelId, msg, 'warning')
              setStatusMessage(msg)
            }
          }
        } catch {
          if (cancelled || !shouldApplyPollResult(modelActionSeqRef.current[modelId] ?? 0, capturedSeq)) {
            continue
          }
          const evaluation = evaluatePollFailure(null, pollErrorCountsRef.current[modelId] ?? 0)
          pollErrorCountsRef.current[modelId] = evaluation.nextErrors
          if (evaluation.stop) {
            pollStoppedRef.current.add(modelId)
            needsHubRefresh = true
            setCardMessage(modelId, evaluation.reason, 'error')
            setStatusMessage(`${modelId}: ${evaluation.reason}`)
          }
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
  }, [activePollingIds, activePollingKey, authHeaders, coreBaseUrl, coreConnected, refreshHub, setCardMessage])

  const handleDownloadModel = useCallback(
    async (modelId: string) => {
      if (!coreConnected || !coreBaseUrl || !authHeaders) {
        const msg = `Core runtime is not connected. Open Standalone Runtime Setup inside Nirmal Studio desktop to 1-click install the managed runtime and download ${modelId} directly in-app (no external scripts required).`
        setCardMessage(modelId, msg, 'warning')
        setStatusMessage(msg)
        return
      }
      const seq = bumpActionSeq(modelId)
      pollStoppedRef.current.delete(modelId)
      pollErrorCountsRef.current[modelId] = 0
      clearCardMessage(modelId)
      const controller = new AbortController()
      abortControllersRef.current[modelId] = controller
      setBusyModelId(modelId)
      setModels((prev) =>
        prev.map((m) => (m.model_id === modelId ? { ...m, ...getStartingDownloadPatch(m) } : m)),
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
          error?: { code?: string; message?: string }
        }
        if (!shouldApplyPollResult(modelActionSeqRef.current[modelId] ?? 0, seq)) {
          return
        }
        if (!res.ok) {
          const parsedErr = extractApiError(data, res.status)
          if (shouldReconcileDownloadError(res.status, parsedErr.code)) {
            const existing = modelsRef.current.find((m) => m.model_id === modelId)
            const reconciled = await reconcileDownloadState(
              fetch,
              coreBaseUrl,
              modelId,
              authHeaders,
              existing,
            )
            if (!shouldApplyPollResult(modelActionSeqRef.current[modelId] ?? 0, seq)) {
              return
            }
            if (reconciled) {
              setModels((prev) => prev.map((m) => (m.model_id === modelId ? reconciled : m)))
              if (reconciled.download_state === 'downloading' || reconciled.download_state === 'verifying') {
                const msg = `Download for ${modelId} is already in progress; attached to live progress.`
                setCardMessage(modelId, msg, 'info')
                setStatusMessage(msg)
                return
              }
              if (reconciled.download_state === 'failed') {
                const detail = getDownloadFailureMessage(reconciled)
                setCardMessage(modelId, `Download failed: ${detail}`, 'error')
                setStatusMessage(`Download for ${modelId} failed: ${detail}`)
                await refreshHub()
                return
              }
              await refreshHub()
              setStatusMessage(parsedErr.message)
              return
            }
          }
          setModels((prev) =>
            prev.map((m) =>
              m.model_id === modelId
                ? {
                    ...m,
                    download_state: 'idle',
                    download_percent: 0,
                    download_bytes_done: 0,
                    download_bytes_total: null,
                  }
                : m,
            ),
          )
          const note = formatReasonCodeNote(parsedErr.code, parsedErr.message) ?? parsedErr.message
          setCardMessage(modelId, note, 'error')
          setStatusMessage(note)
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
          if (
            (typeof snapshot === 'string' && snapshot.trim().toLowerCase() === 'completed') ||
            (snapshot && typeof snapshot === 'object' && snapshot.state?.trim().toLowerCase() === 'completed')
          ) {
            onModelsChangedRef.current?.()
          }
        }
      } catch (err) {
        if (!shouldApplyPollResult(modelActionSeqRef.current[modelId] ?? 0, seq)) {
          return
        }
        if ((err as Error)?.name === 'AbortError') {
          setStatusMessage(`Cancelled download request for ${modelId}.`)
          setModels((prev) =>
            prev.map((m) =>
              m.model_id === modelId
                ? {
                    ...m,
                    download_state: 'cancelled',
                    download_percent: 0,
                    download_bytes_done: 0,
                    download_bytes_total: null,
                  }
                : m,
            ),
          )
          return
        }
        const existing = modelsRef.current.find((m) => m.model_id === modelId)
        const reconciled = await reconcileDownloadState(
          fetch,
          coreBaseUrl,
          modelId,
          authHeaders,
          existing,
        )
        if (!shouldApplyPollResult(modelActionSeqRef.current[modelId] ?? 0, seq)) {
          return
        }
        if (reconciled) {
          setModels((prev) => prev.map((m) => (m.model_id === modelId ? reconciled : m)))
          if (reconciled.download_state === 'downloading' || reconciled.download_state === 'verifying') {
            const msg = `Reconnected to active download for ${modelId}.`
            setCardMessage(modelId, msg, 'info')
            setStatusMessage(msg)
            return
          }
          if (reconciled.download_state === 'failed') {
            const detail = getDownloadFailureMessage(reconciled)
            setCardMessage(modelId, `Download failed: ${detail}`, 'error')
            setStatusMessage(`Download for ${modelId} failed: ${detail}`)
            await refreshHub()
            return
          }
          await refreshHub()
          return
        }
        const msg = `Network error starting download for ${modelId}: ${String(err)}`
        setCardMessage(modelId, msg, 'error')
        setStatusMessage(msg)
        setModels((prev) =>
          prev.map((m) =>
            m.model_id === modelId
              ? {
                  ...m,
                  download_state: 'idle',
                  download_percent: 0,
                  download_bytes_done: 0,
                  download_bytes_total: null,
                }
              : m,
          ),
        )
      } finally {
        if (abortControllersRef.current[modelId] === controller) {
          delete abortControllersRef.current[modelId]
        }
        setBusyModelId((cur) => (cur === modelId ? null : cur))
      }
    },
    [authHeaders, bumpActionSeq, clearCardMessage, coreBaseUrl, coreConnected, refreshHub, setCardMessage],
  )

  const handleCancelDownload = useCallback(
    async (modelId: string) => {
      bumpActionSeq(modelId)
      const controller = abortControllersRef.current[modelId]
      if (controller) {
        controller.abort()
        delete abortControllersRef.current[modelId]
      }
      if (coreConnected && coreBaseUrl && authHeaders) {
        const result = await cancelDownloadRequest(fetch, coreBaseUrl, modelId, authHeaders)
        if (!result.ok) {
          const msg = `Failed to cancel download for ${modelId}: ${result.error}`
          setCardMessage(modelId, msg, 'error')
          setStatusMessage(msg)
          await refreshHub()
          return
        }
        pollStoppedRef.current.delete(modelId)
        pollErrorCountsRef.current[modelId] = 0
        setBusyModelId((cur) => (cur === modelId ? null : cur))
        setModels((prev) =>
          prev.map((m) => {
            if (m.model_id !== modelId) return m
            if (result.downloadState) {
              return normalizeHubItem(
                { model_id: modelId, download: result.downloadState },
                m,
              )
            }
            return {
              ...m,
              download_state: 'cancelled',
              download_percent: 0,
              download_bytes_done: 0,
              download_bytes_total: null,
            }
          }),
        )
        const msg = `Cancelled active download for ${modelId}.`
        setCardMessage(modelId, msg, 'warning')
        setStatusMessage(msg)
        await refreshHub()
        return
      }
      setBusyModelId((cur) => (cur === modelId ? null : cur))
      setModels((prev) =>
        prev.map((m) =>
          m.model_id === modelId
            ? {
                ...m,
                download_state: 'cancelled',
                download_percent: 0,
                download_bytes_done: 0,
                download_bytes_total: null,
              }
            : m,
        ),
      )
      const msg = `Cancelled active download for ${modelId}.`
      setCardMessage(modelId, msg, 'warning')
      setStatusMessage(msg)
    },
    [authHeaders, bumpActionSeq, coreBaseUrl, coreConnected, refreshHub, setCardMessage],
  )

  const handleImportKukkiri = useCallback(async (overrideRoot?: string, sourceModelId?: string) => {
    const trimmedRoot = (typeof overrideRoot === 'string' ? overrideRoot : kukkiriRoot).trim()
    if (!trimmedRoot) {
      setStatusMessage('Enter the path to an existing weights folder to import it read-only.')
      return
    }
    if (!coreConnected || !coreBaseUrl || !authHeaders) {
      const msg = `Optional weights folder staged: ${trimmedRoot}. Connect to Nirmal Core to run live SHA-256 adoption.`
      if (sourceModelId) setCardMessage(sourceModelId, msg, 'warning')
      setStatusMessage(msg)
      return
    }
    if (sourceModelId) clearCardMessage(sourceModelId)
    setStatusMessage(`Scanning ${trimmedRoot} read-only and verifying SHA-256 pins. Large weights take a few minutes…`)
    setAdoptingTarget(sourceModelId ?? '__top__')
    try {
      const res = await fetch(`${coreBaseUrl}/api/v1/models/import-kukkiri`, {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({ root_path: trimmedRoot }),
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
        const msg = data.error?.message ?? `Kukkiri import failed (${res.status}).`
        if (sourceModelId) setCardMessage(sourceModelId, msg, 'error')
        setStatusMessage(msg)
      } else {
        const matchedPins = data.summary?.sha256_matched_registry_pins ?? data.matched_count ?? 0
        const readyNote = data.summary
          ? data.summary.restoration_ready
            ? ' Restoration runtime ready.'
            : data.summary.restoration_reason_code
              ? ` ${formatReasonCodeNote(data.summary.restoration_reason_code) ?? `Runtime needed: ${data.summary.restoration_reason_code}.`}`
              : ''
          : ''
        const msg = `Adopted weights read-only from ${trimmedRoot} (${matchedPins} SHA-256 pin(s) verified).${readyNote}`
        if (sourceModelId) setCardMessage(sourceModelId, msg, 'info')
        setStatusMessage(msg)
        await refreshHub()
        onModelsChangedRef.current?.()
      }
    } catch (err) {
      const msg = `Kukkiri import error: ${String(err)}`
      if (sourceModelId) setCardMessage(sourceModelId, msg, 'error')
      setStatusMessage(msg)
    } finally {
      setAdoptingTarget(null)
    }
  }, [authHeaders, clearCardMessage, coreBaseUrl, coreConnected, kukkiriRoot, refreshHub, setCardMessage])

  const handleSaveHfToken = useCallback(async () => {
    const trimmed = hfTokenInput.trim()
    if (!trimmed) return
    if (coreConnected && coreBaseUrl && authHeaders) {
      const result = await saveHfTokenRequest(fetch, coreBaseUrl, authHeaders, trimmed)
      if (!result.ok) {
        setStatusMessage(`Failed to save Hugging Face token: ${result.error}`)
        return
      }
      setHfTokenSaved(true)
      setHfTokenInput('')
      setStatusMessage('Hugging Face token stored securely in session for gated LTX-2.5 IC-LoRAs.')
      return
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
      const result = await registerCustomLoraRequest(fetch, coreBaseUrl, authHeaders, trimmed)
      if (!result.ok) {
        setStatusMessage(`Failed to register custom LoRA ${name}: ${result.error}`)
        return
      }
      setCustomLoras((prev) => [
        ...prev,
        {
          name,
          path: trimmed,
          weight: 1.0,
          enabled: true,
          sha256: result.sha256,
        },
      ])
      selectActiveLora(trimmed)
      setLoraPathInput('')
      setStatusMessage(`Registered custom LoRA ${name} with SHA-256 verification.`)
      onModelsChangedRef.current?.()
      return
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
    onModelsChangedRef.current?.()
  }, [customLoras, selectActiveLora, selectedLoraPath])

  const setupSelectableModels = useMemo(
    () => models.filter((model) =>
      model.download_supported
      && !model.ready
      && !(model.installed && model.verified)
      && model.download_state !== 'downloading'
      && model.download_state !== 'verifying'
      && (!model.requires_hf_token || hfTokenSaved),
    ),
    [hfTokenSaved, models],
  )
  const selectedSetupModels = useMemo(
    () => setupSelectableModels.filter((model) => setupSelectedIds.includes(model.model_id)),
    [setupSelectableModels, setupSelectedIds],
  )
  const installerProgressModels = useMemo<InstallerModelProgressItem[]>(() => {
    return setupSelectedIds.flatMap((modelId) => {
      const model = models.find((item) => item.model_id === modelId)
      if (!model) return []

      const queueEntry = setupQueueStatuses[modelId]
      const state: string = model.ready ? 'completed' : queueEntry?.state ?? model.download_state
      const bytesTotal = model.download_bytes_total ?? model.size_bytes ?? null
      const bytesDone = model.download_bytes_done
        ?? (state === 'queued' || state === 'idle' ? 0 : null)

      return [{
        modelId,
        label: model.display_name,
        sizeLabel: model.size_label,
        sizeBytes: model.size_bytes,
        download: {
          state,
          bytes_done: bytesDone,
          bytes_total: bytesTotal,
          percent: model.download_percent,
          reason_code: model.download_reason_code ?? null,
          reason: queueEntry?.message ?? model.download_reason ?? null,
        },
      }]
    })
  }, [models, setupQueueStatuses, setupSelectedIds])
  const selectedSetupSize = useMemo(() => {
    let bytes = 0
    let unknownCount = 0
    let approximate = false
    for (const model of selectedSetupModels) {
      const size = estimateModelSizeBytes(model)
      if (size === null) {
        unknownCount += 1
      } else {
        bytes += size
        if (!(typeof model.size_bytes === 'number' && model.size_bytes > 0)) approximate = true
      }
    }
    return { bytes, unknownCount, approximate }
  }, [selectedSetupModels])

  const selectAllSetupModels = useCallback(() => {
    setSetupSelectedIds(setupSelectableModels.map((model) => model.model_id))
  }, [setupSelectableModels])

  const clearSetupSelection = useCallback(() => {
    setSetupSelectedIds([])
  }, [])

  const toggleSetupModel = useCallback((modelId: string) => {
    setSetupSelectedIds((previous) => previous.includes(modelId)
      ? previous.filter((id) => id !== modelId)
      : [...previous, modelId])
  }, [])

  const runSetupQueue = useCallback(async (requestedIds: string[] = setupSelectedIds) => {
    if (setupQueueRunActiveRef.current || setupSource !== 'nirmal') return
    if (!coreConnected || !coreBaseUrl || !authHeaders) {
      setStatusMessage('Connect Nirmal Core before starting the verified model setup queue.')
      return
    }
    const queueIds = [...new Set(requestedIds)]
    if (queueIds.length === 0) {
      setStatusMessage('Select at least one model with a verified download source.')
      return
    }

    setupQueueRunActiveRef.current = true
    setupQueueStopRequestedRef.current = false
    setSetupQueueRunning(true)
    setSetupQueueStatuses((previous) => ({
      ...previous,
      ...Object.fromEntries(queueIds.map((modelId) => [modelId, { state: 'queued' as const }])),
    }))

    try {
      for (const modelId of queueIds) {
        if (setupQueueStopRequestedRef.current) {
          setSetupQueueStatuses((previous) => {
            const next = { ...previous }
            for (const id of queueIds) {
              if (next[id]?.state === 'queued') {
                next[id] = { state: 'cancelled', message: 'Not started because the queue was stopped.' }
              }
            }
            return next
          })
          break
        }

        const model = modelsRef.current.find((item) => item.model_id === modelId)
        if (!model || !model.download_supported || (model.requires_hf_token && !hfTokenSaved)) {
          setSetupQueueStatuses((previous) => ({
            ...previous,
            [modelId]: { state: 'failed', message: 'This model does not currently have an available verified download.' },
          }))
          continue
        }
        if (model.ready) {
          setSetupQueueStatuses((previous) => ({ ...previous, [modelId]: { state: 'completed', message: 'Already ready on this device.' } }))
          continue
        }

        setupQueueCurrentModelIdRef.current = modelId
        setSetupQueueCurrentModelId(modelId)
        setSetupQueueStatuses((previous) => ({ ...previous, [modelId]: { state: 'downloading' } }))
        await handleDownloadModel(modelId)
        const result = await waitForDownloadTerminal(fetch, coreBaseUrl, modelId, authHeaders, {
          shouldStop: () => setupQueueStopRequestedRef.current,
          onState: (state) => setSetupQueueStatuses((previous) => ({ ...previous, [modelId]: { state } })),
        })

        if (result.state === 'completed') {
          setModels((previous) => previous.map((item) => item.model_id === modelId
            ? { ...item, download_state: 'completed', download_percent: 100 }
            : item))
          setSetupQueueStatuses((previous) => ({ ...previous, [modelId]: { state: 'completed', message: result.message } }))
          setCardMessage(modelId, result.message, 'info')
          await refreshHub()
          onModelsChangedRef.current?.()
        } else if (result.state === 'cancelled') {
          setSetupQueueStatuses((previous) => ({ ...previous, [modelId]: { state: 'cancelled', message: result.message } }))
          setCardMessage(modelId, result.message, 'warning')
        } else {
          const message = result.message
          setSetupQueueStatuses((previous) => ({ ...previous, [modelId]: { state: 'failed', message } }))
          setCardMessage(modelId, `Download failed: ${message}`, 'error')
          setStatusMessage(`${model.display_name}: Download failed: ${message}`)
        }
        setupQueueCurrentModelIdRef.current = null
        setSetupQueueCurrentModelId(null)
        if (setupQueueStopRequestedRef.current) break
      }
    } catch (error) {
      const modelId = setupQueueCurrentModelIdRef.current
      const message = `Download queue error: ${error instanceof Error ? error.message : String(error)}`
      if (modelId) {
        setSetupQueueStatuses((previous) => ({ ...previous, [modelId]: { state: 'failed', message } }))
        setCardMessage(modelId, message, 'error')
      }
      setStatusMessage(message)
    } finally {
      setupQueueRunActiveRef.current = false
      setupQueueCurrentModelIdRef.current = null
      setSetupQueueCurrentModelId(null)
      setSetupQueueRunning(false)
    }
  }, [authHeaders, coreBaseUrl, coreConnected, handleDownloadModel, hfTokenSaved, refreshHub, setCardMessage, setupSelectedIds, setupSource])

  const stopSetupQueue = useCallback(async () => {
    setupQueueStopRequestedRef.current = true
    const modelId = setupQueueCurrentModelIdRef.current
    setSetupQueueStatuses((previous) => {
      const next = { ...previous }
      for (const [id, entry] of Object.entries(next)) {
        if (entry.state === 'queued') {
          next[id] = { state: 'cancelled', message: 'Not started because the queue was stopped.' }
        }
      }
      return next
    })
    setStatusMessage(modelId ? `Stopping the queue and cancelling ${modelId}…` : 'Stopping the model setup queue…')
    if (modelId) await handleCancelDownload(modelId)
  }, [handleCancelDownload])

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
      counts[getModelCategoryGroup(model)] += 1
    }
    return counts
  }, [models])

  const filteredModels = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    return models.filter((model) => {
      if (category !== 'all' && getModelCategoryGroup(model) !== category) return false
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

  const categorySections = useMemo(
    () => groupModelsByCategoryAndFamily(filteredModels),
    [filteredModels],
  )

  const { openCategories, openFamilies } = useMemo(
    () => computeHubDisclosureState(categorySections, expandedCategories, expandedFamilies, searchQuery),
    [categorySections, expandedCategories, expandedFamilies, searchQuery],
  )

  const isSearching = searchQuery.trim().length > 0

  const toggleCategory = useCallback((sectionId: ModelCategoryGroup) => {
    setExpandedCategories((prev) => ({
      ...prev,
      [sectionId]: !(prev[sectionId] ?? true),
    }))
  }, [])

  const toggleFamily = useCallback((familyKey: string, defaultExpanded: boolean) => {
    setExpandedFamilies((prev) => ({
      ...prev,
      [familyKey]: !(prev[familyKey] ?? defaultExpanded),
    }))
  }, [])

  const handleSetAllExpanded = useCallback((expanded: boolean) => {
    const nextCategories: Record<string, boolean> = {}
    const nextFamilies: Record<string, boolean> = {}
    for (const section of categorySections) {
      nextCategories[section.id] = expanded
      for (const family of section.families) {
        if (family.isMultiVariant) {
          nextFamilies[family.key] = expanded
        }
      }
    }
    setExpandedCategories((prev) => ({ ...prev, ...nextCategories }))
    setExpandedFamilies((prev) => ({ ...prev, ...nextFamilies }))
  }, [categorySections])

  const renderModelRow = (model: HubModelEntry, nested: boolean) => {
    const isDownloading =
      model.download_state === 'downloading' ||
      model.download_state === 'verifying' ||
      busyModelId === model.model_id
    const downloadButton = getModelDownloadButtonPresentation(model, hfTokenSaved, isDownloading)
    const adoptButton = getAdoptButtonPresentation(model.model_id, adoptingTarget)
    const cardMessage = cardMessages[model.model_id]
    const progressIndeterminate = isDownloadProgressIndeterminate(model)
    const statusBadge = getModelStatusBadge(model)
    const statusToneClass =
      statusBadge.tone === 'ready'
        ? 'm3-tonal-ready'
        : statusBadge.tone === 'warning'
          ? 'm3-tonal-warning'
          : statusBadge.tone === 'primary'
            ? 'm3-tonal-primary'
            : 'm3-tonal-neutral'

    return (
      <article
        key={model.model_id}
        className={`m3-model-row${nested ? ' m3-model-row-nested' : ''}`}
        data-model-id={model.model_id}
      >
        <div className="m3-model-row-top">
          <div className="m3-model-row-main">
            <div className="m3-model-row-heading">
              <h4 className="m3-model-row-title">{model.display_name}</h4>
              <code className="m3-model-id-chip">{model.model_id}</code>
            </div>

            <div className="m3-model-row-badges">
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
              {model.specialist ? <SpecialistReadinessBadges model={model} /> : null}
            </div>

            {model.description ? (
              <p className="m3-model-row-desc">{model.description}</p>
            ) : null}
          </div>

          <div className="m3-model-row-side">
            <div className="m3-model-row-meta">
              <span>Size: <strong>{model.size_label}</strong></span>
              {model.local_path ? (
                <span
                  className={`m3-tonal-pill ${model.verified ? 'm3-tonal-ready' : 'm3-tonal-primary'}`}
                  title={model.local_path}
                >
                  {model.verified ? 'Local PIN OK' : 'Local File'}
                </span>
              ) : null}
            </div>

            <div className="m3-hub-actions">
              {!isDownloading && model.local_path && needsAdoption(model) ? (
                // Downloading would fetch a second copy of weights already on this PC.
                <button
                  type="button"
                  className="m3-hub-btn m3-hub-btn-primary"
                  disabled={adoptButton.disabled}
                  onClick={() => void handleImportKukkiri(model.local_path ?? undefined, model.model_id)}
                >
                  {adoptButton.label}
                </button>
              ) : (
                <button
                  type="button"
                  className={`m3-hub-btn${downloadButton.primary ? ' m3-hub-btn-primary' : ''}`}
                  disabled={isModelDownloadButtonDisabled(model, isDownloading)}
                  onClick={() => handleDownloadModel(model.model_id)}
                >
                  {downloadButton.label}
                </button>
              )}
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
          </div>
        </div>

        {model.experimental_badge ? (
          <p className="m3-model-reason" role="note">{model.experimental_badge}</p>
        ) : null}

        {model.model_id === 'kiyo-ltx-v1.2' ? (
          <div className="m3-model-reason" aria-label="Kiyo LTX Non-Commercial license">
            <p>Non-commercial use only (§2.2). You accepted this when installing Nirmal Studio; untick to opt out.</p>
            <label className="nle-check-inline">
              <input
                type="checkbox"
                checked={ltxNonCommercialAccepted}
                disabled={licenseAcceptanceBusy}
                onChange={(event) => void handleLtxLicenseAcceptanceChange(event.target.checked)}
              />
              <span>I accept the Non-Commercial §2.2 terms for this model.</span>
            </label>
            {licenseAcceptanceError ? (
              <p className="m3-inline-field-error" role="alert">{licenseAcceptanceError}</p>
            ) : null}
          </div>
        ) : null}

        {cardMessage ? (
          <p
            className={
              cardMessage.tone === 'error'
                ? 'm3-model-card-error'
                : cardMessage.tone === 'warning'
                  ? 'm3-model-reason'
                  : 'm3-model-card-info'
            }
            role={cardMessage.tone === 'error' ? 'alert' : 'status'}
          >
            {cardMessage.text}
          </p>
        ) : null}

        {model.download_state === 'failed' ? (
          <p className="m3-model-reason" role="alert">
            Download failed: {getDownloadFailureMessage(model)}
          </p>
        ) : modelStatusNote(model) ? (
          <p className="m3-model-reason">{modelStatusNote(model)}</p>
        ) : null}

        {model.download_state === 'downloading' || model.download_state === 'verifying' ? (
          <div>
            <div className="m3-progress-meta">
              <span>{model.download_state === 'verifying' ? 'Verifying SHA-256…' : 'Downloading…'}</span>
              <span>
                {progressIndeterminate
                  ? (model.download_bytes_done ? formatByteSize(model.download_bytes_done) : 'Preparing…')
                  : (
                      <>
                        {model.download_percent.toFixed(0)}%
                        {model.download_bytes_total
                          ? ` (${formatByteSize(model.download_bytes_done ?? 0)} / ${formatByteSize(model.download_bytes_total)})`
                          : ''}
                      </>
                    )}
              </span>
            </div>
            <div
              className="nle-progress-track"
              role="progressbar"
              {...(progressIndeterminate ? {} : { 'aria-valuenow': model.download_percent })}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div
                className={`nle-progress-fill${progressIndeterminate ? ' nle-progress-fill-indeterminate' : ''}`}
                style={progressIndeterminate ? undefined : { width: `${model.download_percent}%` }}
              />
            </div>
          </div>
        ) : null}
      </article>
    )
  }

  return (
    <div className="m3-hub-scope nle-model-hub">
      <style>{M3_HUB_CSS}</style>

      {/* Top Action Bar: Optional Existing Weights Import + Optional HF Token */}
      <div className="nle-hub-top-grid">
        <FxSurface3D accent="emerald" intensity="subtle" className="nle-hub-utility-card">
          <p className="nle-eyebrow">Optional Legacy Migration</p>
          <h4>Import Existing Weights Folder (Optional)</h4>
          <p className="nle-muted-text">
            Optional utility for existing local weights. Reads a folder read-only without copying 17+ GB — new installs can download verified models directly in-app.
          </p>
          <div className="nle-inline-form">
            <input
              type="text"
              className="m3-hub-input"
              value={kukkiriRoot}
              onChange={(e) => setKukkiriRoot(e.target.value)}
              placeholder={String.raw`Optional path (e.g. F:\kukkiri\models)`}
              aria-label="Kukkiri weights folder"
            />
            <button
              type="button"
              className="m3-hub-btn m3-hub-btn-primary"
              disabled={getImportButtonPresentation(adoptingTarget).disabled}
              onClick={() => void handleImportKukkiri()}
            >
              {getImportButtonPresentation(adoptingTarget).label}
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

      <FxSurface3D accent="cyan" intensity="subtle" className="nle-hub-utility-card nle-first-run-setup">
        <div>
          <p className="nle-eyebrow">First-run model setup</p>
          <h3>Choose models to install</h3>
          <p className="nle-muted-text">
            Nirmal downloads only catalog-pinned files and checks their SHA-256 before installation. Network or server failures can still happen; failed models can be retried here.
          </p>
        </div>

        <div className="nle-setup-source-options" role="radiogroup" aria-label="Model setup source">
          <label className="nle-setup-source-option">
            <input
              type="radio"
              name="model-setup-source"
              value="nirmal"
              checked={setupSource === 'nirmal'}
              disabled={setupQueueRunning}
              onChange={() => setSetupSource('nirmal')}
            />
            <span>
              <strong>Nirmal verified downloads</strong>
              <small>Sequentially install selected models from their pinned HTTPS sources.</small>
            </span>
          </label>
          <label className="nle-setup-source-option">
            <input
              type="radio"
              name="model-setup-source"
              value="kukkiri"
              checked={setupSource === 'kukkiri'}
              disabled={setupQueueRunning}
              onChange={() => setSetupSource('kukkiri')}
            />
            <span>
              <strong>Existing Kukkiri folder</strong>
              <small>Read-only scan; adopts every matching verified file and does not copy weights.</small>
            </span>
          </label>
        </div>

        {setupSource === 'kukkiri' ? (
          <div className="nle-inline-form">
            <input
              type="text"
              className="m3-hub-input"
              value={kukkiriRoot}
              onChange={(event) => setKukkiriRoot(event.target.value)}
              placeholder={String.raw`Existing folder (e.g. F:\kukkiri\models)`}
              aria-label="Existing Kukkiri model folder for setup"
            />
            <button
              type="button"
              className="m3-hub-btn m3-hub-btn-primary"
              disabled={!coreConnected || !kukkiriRoot.trim() || adoptingTarget !== null}
              onClick={() => void handleImportKukkiri()}
            >
              {adoptingTarget ? 'Scanning read-only…' : 'Scan and adopt verified matches'}
            </button>
          </div>
        ) : null}

        <div className="nle-setup-controls">
          {setupSource === 'nirmal' ? (
            <>
              <div className="nle-setup-summary" aria-live="polite">
                <span>Selected: {selectedSetupModels.length} of {setupSelectableModels.length} downloadable models</span>
                <span>
                  {selectedSetupSize.bytes > 0
                    ? `${selectedSetupSize.approximate ? 'Estimated total: ~' : 'Total: '}${formatByteSize(selectedSetupSize.bytes)}`
                    : 'Total size not available'}
                  {selectedSetupSize.unknownCount > 0 ? ` + ${selectedSetupSize.unknownCount} unknown` : ''}
                </span>
                {setupQueueRunning && setupQueueCurrentModelId ? (
                  <span>Current: {models.find((model) => model.model_id === setupQueueCurrentModelId)?.display_name ?? setupQueueCurrentModelId}</span>
                ) : null}
              </div>
              <button
                type="button"
                className="m3-hub-btn"
                disabled={setupQueueRunning || setupSelectableModels.length === 0}
                onClick={selectAllSetupModels}
              >
                Select all
              </button>
              <button
                type="button"
                className="m3-hub-btn"
                disabled={setupQueueRunning || setupSelectedIds.length === 0}
                onClick={clearSetupSelection}
              >
                Select none
              </button>
              {setupQueueRunning ? (
                <button type="button" className="m3-hub-btn m3-hub-btn-danger" onClick={() => void stopSetupQueue()}>
                  Stop queue
                </button>
              ) : (
                <button
                  type="button"
                  className="m3-hub-btn m3-hub-btn-primary"
                  disabled={!coreConnected || selectedSetupModels.length === 0}
                  title={!coreConnected ? 'Connect Nirmal Core to install verified downloads.' : undefined}
                  onClick={() => void runSetupQueue()}
                >
                  Install selected ({selectedSetupModels.length})
                </button>
              )}
            </>
          ) : (
            <p className="nle-setup-status-line" role="note">
              This scan checks all pinned catalog files in the existing folder; it does not use the Nirmal download selection or total-size estimate.
            </p>
          )}
        </div>

        {setupSource === 'nirmal' ? (
          <InstallerModelProgress
            models={installerProgressModels}
            onCancel={(modelId) => {
              if (setupQueueCurrentModelIdRef.current === modelId) {
                void stopSetupQueue()
              } else {
                void handleCancelDownload(modelId)
              }
            }}
            onRetry={!setupQueueRunning ? (modelId) => void runSetupQueue([modelId]) : undefined}
          />
        ) : null}

        {installerProgressSlot ? (
          <div data-installer-progress-slot="model-install-queue">{installerProgressSlot}</div>
        ) : null}

        {setupSource === 'kukkiri' ? (
          <p className="nle-setup-status-line" role="note">
            The existing-folder import scans all pinned catalog files, so the model checkboxes below are disabled while this source is selected.
          </p>
        ) : null}

        <div className="nle-setup-model-list" aria-label="Selectable model setup catalog">
          {models.map((model) => {
            const canSelect = setupSelectableModels.some((item) => item.model_id === model.model_id)
            const checked = canSelect && setupSelectedIds.includes(model.model_id)
            const queueEntry = setupQueueStatuses[model.model_id]
            const sourceLinks = model.source_links?.length
              ? model.source_links
              : getModelSourceLinks(model.model_id)
            const active = model.download_state === 'downloading' || model.download_state === 'verifying'
            const availability = queueEntry
              ? queueEntry.state === 'failed'
                ? `Failed: ${queueEntry.message ?? 'Download failed.'}`
                : queueEntry.state === 'completed'
                  ? 'Installed and SHA-256 verified'
                  : queueEntry.state === 'cancelled'
                    ? `Cancelled${queueEntry.message ? `: ${queueEntry.message}` : ''}`
                    : queueEntry.state === 'verifying'
                      ? 'Verifying SHA-256…'
                      : queueEntry.state === 'downloading'
                        ? 'Downloading…'
                        : 'Queued'
              : model.ready
                ? 'Ready on this device'
                : active
                  ? (model.download_state === 'verifying' ? 'Verifying SHA-256…' : 'Download in progress')
                  : !model.download_supported
                    ? 'Unavailable: verified download pin is not published'
                    : model.requires_hf_token && !hfTokenSaved
                      ? 'Requires a Hugging Face token'
                      : model.installed && model.verified
                        ? 'Installed and verified; runtime not ready'
                        : model.installed
                        ? 'Installed; verification required'
                        : 'Verified download available'
            const statusClass = queueEntry?.state === 'failed'
              ? 'nle-setup-model-status nle-setup-model-status-error'
              : queueEntry?.state === 'completed' || model.ready
                ? 'nle-setup-model-status nle-setup-model-status-success'
                : 'nle-setup-model-status'

            return (
              <div className="nle-setup-model-row" key={model.model_id} data-setup-model-id={model.model_id}>
                <label className="nle-setup-model-choice">
                  <input
                    className="nle-setup-model-checkbox"
                    type="checkbox"
                    checked={checked}
                    disabled={setupSource !== 'nirmal' || setupQueueRunning || !canSelect}
                    onChange={() => toggleSetupModel(model.model_id)}
                    aria-label={`Select ${model.display_name} for verified install`}
                  />
                  <span className="nle-setup-model-copy">
                    <strong>{model.display_name}</strong>
                    <small>Size: {model.size_label}</small>
                    {sourceLinks.length > 0 ? (
                      <small>
                        Official source: {sourceLinks.map((link, index) => (
                          <span key={link.href}>
                            {index > 0 ? ' · ' : ''}
                            <a href={link.href} target="_blank" rel="noreferrer">{link.label}</a>
                          </span>
                        ))}
                      </small>
                    ) : (
                      <small>Official source link is not available in the catalog metadata.</small>
                    )}
                  </span>
                </label>
                <div className="nle-setup-row-actions">
                  <span className={statusClass} role={queueEntry?.state === 'failed' ? 'alert' : undefined}>
                    {availability}
                  </span>
                  {queueEntry?.state === 'failed' && setupSource === 'nirmal' && !setupQueueRunning ? (
                    <button
                      type="button"
                      className="m3-hub-btn"
                      disabled={!coreConnected}
                      onClick={() => void runSetupQueue([model.model_id])}
                    >
                      Retry
                    </button>
                  ) : null}
                </div>
              </div>
            )
          })}
        </div>
      </FxSurface3D>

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
          <div className="m3-hub-bulk-controls" role="group" aria-label="Expand or collapse model groups">
            <button
              type="button"
              className="m3-hub-btn"
              disabled={isSearching || categorySections.length === 0}
              title={isSearching ? 'Clear search to manually change expansion' : 'Expand all categories and variation groups'}
              onClick={() => handleSetAllExpanded(true)}
            >
              Expand All
            </button>
            <button
              type="button"
              className="m3-hub-btn"
              disabled={isSearching || categorySections.length === 0}
              title={isSearching ? 'Clear search to manually change expansion' : 'Collapse all categories and variation groups'}
              onClick={() => handleSetAllExpanded(false)}
            >
              Collapse All
            </button>
          </div>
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

      {/* Two-Level Collapsible Categorical & Family Layout */}
      {categorySections.length === 0 ? (
        <div className="m3-hub-empty">
          No models match “{searchQuery}” in the selected category.
        </div>
      ) : (
        <div className="m3-hub-sections" aria-label="Model categories catalog">
          {categorySections.map((section) => {
            const categoryExpanded = openCategories[section.id] ?? true
            const categoryHeaderId = `m3-hub-cat-header-${section.id}`
            const categoryPanelId = `m3-hub-cat-panel-${section.id}`
            const categoryReadiness = formatReadinessPill(
              section.readyCount,
              section.installedCount,
              section.totalCount,
            )
            const categoryToneClass =
              categoryReadiness.tone === 'ready'
                ? 'm3-tonal-ready'
                : categoryReadiness.tone === 'primary'
                  ? 'm3-tonal-primary'
                  : 'm3-tonal-neutral'

            return (
              <section
                key={section.id}
                className="m3-hub-category"
                data-category-section={section.id}
              >
                <button
                  id={categoryHeaderId}
                  type="button"
                  className="m3-hub-category-header"
                  aria-expanded={categoryExpanded}
                  aria-controls={categoryPanelId}
                  onClick={() => toggleCategory(section.id)}
                >
                  <span className="m3-hub-category-title-wrap">
                    <HubChevron expanded={categoryExpanded} />
                    <span className="m3-hub-category-copy">
                      <span className="m3-hub-category-title">{section.title}</span>
                      <span className="m3-hub-category-summary">{section.summary}</span>
                    </span>
                  </span>
                  <span className="m3-hub-header-pills">
                    <span className="m3-tonal-pill m3-tonal-neutral">
                      {section.totalCount} {section.totalCount === 1 ? 'model' : 'models'}
                    </span>
                    <span className={`m3-tonal-pill ${categoryToneClass}`}>
                      {categoryReadiness.label}
                    </span>
                  </span>
                </button>

                <div
                  id={categoryPanelId}
                  role="region"
                  aria-labelledby={categoryHeaderId}
                  className="m3-hub-category-body m3-hub-collapse-panel"
                  hidden={!categoryExpanded}
                >
                  {section.families.map((family) => {
                    if (!family.isMultiVariant) {
                      return renderModelRow(family.models[0]!, false)
                    }
                    const familyExpanded = openFamilies[family.key] ?? family.defaultExpanded
                    const safeKey = family.key.replace(/[^a-z0-9_-]/gi, '-')
                    const familyHeaderId = `m3-hub-fam-header-${safeKey}`
                    const familyPanelId = `m3-hub-fam-panel-${safeKey}`
                    const familyReadiness = formatReadinessPill(
                      family.readyCount,
                      family.installedCount,
                      family.models.length,
                    )
                    const familyToneClass =
                      familyReadiness.tone === 'ready'
                        ? 'm3-tonal-ready'
                        : familyReadiness.tone === 'primary'
                          ? 'm3-tonal-primary'
                          : 'm3-tonal-neutral'

                    return (
                      <div
                        key={family.key}
                        className="m3-hub-family"
                        data-model-family={family.key}
                      >
                        <button
                          id={familyHeaderId}
                          type="button"
                          className="m3-hub-family-header"
                          aria-expanded={familyExpanded}
                          aria-controls={familyPanelId}
                          onClick={() => toggleFamily(family.key, family.defaultExpanded)}
                        >
                          <span className="m3-hub-family-title-wrap">
                            <HubChevron expanded={familyExpanded} />
                            <span className="m3-hub-family-copy">
                              <span className="m3-hub-family-title">{family.title}</span>
                              <span className="m3-hub-family-summary">{family.summary}</span>
                            </span>
                          </span>
                          <span className="m3-hub-header-pills">
                            <span className="m3-tonal-pill m3-tonal-secondary">
                              {family.models.length} variations
                            </span>
                            <span className={`m3-tonal-pill ${familyToneClass}`}>
                              {familyReadiness.label}
                            </span>
                            <span className="m3-tonal-pill m3-tonal-neutral">
                              {family.vramSummary}
                            </span>
                          </span>
                        </button>

                        <div
                          id={familyPanelId}
                          role="region"
                          aria-labelledby={familyHeaderId}
                          className="m3-hub-family-list m3-hub-collapse-panel"
                          hidden={!familyExpanded}
                        >
                          {family.models.map((model) => renderModelRow(model, true))}
                        </div>
                      </div>
                    )
                  })}
                </div>
              </section>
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
                  onChange={() => selectActiveLora(lora.enabled ? null : lora.path || null)}
                />
                <span>
                  <strong>{lora.name}</strong>
                  <small>
                    {lora.path || 'Built in to Kiyo LTX'}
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
