/** Pure Model Hub API client: hub catalog, downloads, credentials and weight roots. No UI. */
import { invoke, isTauri } from '@tauri-apps/api/core'
import type { CoreConnection } from './coreClient'

export type ModelCategory = 'all' | 'restoration' | 'detector' | 'upscale' | 'subtitle' | 'lora'
type EntryCategory = Exclude<ModelCategory, 'all'>

export interface BackendDownloadState {
  state?: string | null
  bytes_done?: number | null
  bytes_total?: number | null
  percent?: number | null
  reason_code?: string | null
  reason?: string | null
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
  sha256?: string | null
  source_repository?: string | null
  expected_artifacts?: Array<{ expected_bytes?: number | null; source_repository?: string | null }> | null
  local_path?: string | null
  download_supported?: boolean | null
  download?: BackendDownloadState | null
  download_state?: string | BackendDownloadState | null
  download_percent?: number | null
  description?: string | null
  reason_code?: string | null
  reason?: string | null
}

export interface HubModelSourceLink { label: string; href: string }

export interface HubModelEntry {
  model_id: string
  display_name: string
  category: EntryCategory
  license_id: string | null
  license_label: string
  license_status: string
  installed: boolean
  verified: boolean
  ready: boolean
  requires_hf_token: boolean
  size_label: string
  size_bytes: number | null
  local_path: string | null
  download_supported: boolean
  download_state: string
  download_percent: number
  /** True while a download is active with no known total and no reported percent (W6-UI-03). */
  download_indeterminate?: boolean
  /** Bytes downloaded so far, or null when not reported. */
  download_bytes_done?: number | null
  download_reason_code: string | null
  download_reason: string | null
  description: string
  reason_code: string | null
  reason: string | null
  source_links: HubModelSourceLink[]
}

export const MODEL_HUB_PATH = '/api/v1/models/hub'
export const KUKKIRI_IMPORT_PATH = '/api/v1/models/import-kukkiri'
export const HUGGINGFACE_TOKEN_PATH = '/api/v1/credentials/huggingface'

/** Candidates without a pinned SHA-256 source never get an in-app download button. */
const UNPINNED_CANDIDATE_MODEL_IDS = new Set(['open-jasna-ltx', 'ltx-2.5-ic-loras'])
const REPOSITORY_NAME_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

const text = (value: unknown): string | null => (typeof value === 'string' && value.trim() ? value : null)
const finite = (value: unknown): number | null => (typeof value === 'number' && Number.isFinite(value) ? value : null)
const flag = (value: unknown, fallback: boolean | undefined): boolean => (typeof value === 'boolean' ? value : fallback ?? false)
const clampPercent = (value: number): number => Math.round(Math.min(100, Math.max(0, value)) * 100) / 100

export function formatByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const index = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)))
  const value = bytes / 1024 ** index
  return `${index === 0 ? Math.round(value) : value.toFixed(value >= 100 ? 0 : 1)} ${units[index]}`
}

function normalizeCategory(raw: string | null | undefined, fallback: EntryCategory): EntryCategory {
  const value = (raw ?? '').trim().toLowerCase()
  if (/^(specialists?|restoration(_specialists?)?|restore|de-?mosaic)$/.test(value)) return 'restoration'
  if (/^detectors?$/.test(value)) return 'detector'
  if (/^upscale(rs?)?$/.test(value)) return 'upscale'
  if (/^subtitles?$/.test(value)) return 'subtitle'
  if (/^loras?$/.test(value)) return 'lora'
  return fallback
}

function sourceLinks(incoming: RawHubModelItem): HubModelSourceLink[] {
  const names = [incoming.source_repository, ...(incoming.expected_artifacts ?? []).map((a) => a.source_repository)]
  return [...new Set(names.filter((name): name is string => REPOSITORY_NAME_RE.test(name?.trim() ?? '')))]
    .map((name) => ({ label: name.trim(), href: `https://huggingface.co/${name.trim()}` }))
}

function licenseBadge(modelId: string, licenseId: string | null, gated: boolean, fallback: string): string {
  if (gated || modelId === 'ltx-2.5-ic-loras') return 'Gated HF'
  if (modelId === 'kiyo-ltx-v1.2' || modelId === 'open-jasna-ltx') return 'Non-Commercial §2.2'
  if (licenseId?.toUpperCase().startsWith('GPL-3.0')) return 'GPL-3.0'
  if (licenseId && /^(MIT|APACHE-2\.0|BSD-|CC-BY-)/i.test(licenseId)) return '100% Free OSS'
  return fallback
}

export function normalizeHubItem(incoming: RawHubModelItem, existing?: HubModelEntry): HubModelEntry {
  const nested = isRecord(incoming.download) ? incoming.download : isRecord(incoming.download_state) ? incoming.download_state : null
  const state = (text(nested ? nested.state : incoming.download_state)?.trim().toLowerCase())
    ?? existing?.download_state ?? 'idle'
  const done = finite(nested?.bytes_done)
  const total = finite(nested?.bytes_total)
  const reported = finite(nested?.percent) ?? (total && done !== null ? (done / total) * 100 : null) ?? finite(incoming.download_percent)
  const percent = reported !== null ? clampPercent(reported) : state === 'completed' ? 100 : nested ? 0 : existing?.download_percent ?? 0
  // W6-UI-03: an active download with an unknown total has no percent to show. The numeric
  // `download_percent` stays 0 for existing consumers; this flag tells the UI to render an
  // indeterminate bar with the downloaded byte count instead of a fake 0% determinate one.
  const indeterminate = state === 'downloading' && !total && reported === null
  const failedState = state === 'failed' || state === 'cancelled'
  const licenseId = incoming.license_id !== undefined ? incoming.license_id : existing?.license_id ?? null
  const gated = flag(incoming.requires_hf_token, existing?.requires_hf_token)
  const artifactSizes = (incoming.expected_artifacts ?? []).map((a) => finite(a.expected_bytes) ?? 0)
  const artifactBytes = artifactSizes.length > 0 && artifactSizes.every((b) => b > 0)
    ? artifactSizes.reduce((sum, b) => sum + b, 0)
    : null
  const sizeBytes = (finite(incoming.size_bytes) || null) ?? artifactBytes ?? existing?.size_bytes ?? null
  const keep = <T,>(next: T | undefined, prior: T): T => (next !== undefined ? next : prior)
  return {
    model_id: incoming.model_id,
    display_name: text(incoming.display_name) ?? existing?.display_name ?? incoming.model_id,
    category: normalizeCategory(incoming.category, existing?.category ?? 'restoration'),
    license_id: licenseId,
    license_label: licenseBadge(incoming.model_id, licenseId, gated, text(incoming.license_label) ?? existing?.license_label ?? 'Unverified'),
    license_status: text(incoming.license_status) ?? existing?.license_status ?? 'unverified',
    installed: flag(incoming.installed, existing?.installed),
    verified: flag(incoming.verified, existing?.verified),
    ready: flag(incoming.ready, existing?.ready),
    requires_hf_token: gated,
    size_label: text(incoming.size_label) ?? (sizeBytes ? formatByteSize(sizeBytes) : existing?.size_label ?? 'Size not reported'),
    size_bytes: sizeBytes,
    local_path: keep(incoming.local_path, existing?.local_path ?? null),
    download_supported: typeof incoming.download_supported === 'boolean'
      ? incoming.download_supported
      : !UNPINNED_CANDIDATE_MODEL_IDS.has(incoming.model_id) && (existing?.download_supported ?? true),
    download_state: state,
    download_percent: percent,
    download_indeterminate: indeterminate,
    download_bytes_done: done,
    download_reason_code: nested ? text(nested.reason_code) : failedState ? existing?.download_reason_code ?? null : null,
    download_reason: nested ? text(nested.reason) : failedState ? existing?.download_reason ?? null : null,
    description: text(incoming.description) ?? existing?.description ?? '',
    reason_code: keep(incoming.reason_code, existing?.reason_code ?? null),
    reason: keep(incoming.reason, existing?.reason ?? null),
    source_links: incoming.source_repository || incoming.expected_artifacts ? sourceLinks(incoming) : existing?.source_links ?? [],
  }
}

function apiBase(connection: CoreConnection): string {
  if (!connection.connected || connection.port === null || !connection.sessionToken) {
    throw new Error('Core runtime is not connected.')
  }
  return `http://127.0.0.1:${connection.port}`
}

async function coreRequest(
  connection: CoreConnection,
  path: string,
  fetchImpl: typeof fetch,
  init: { method?: string; body?: unknown; signal?: AbortSignal } = {},
): Promise<Response> {
  const response = await fetchImpl(`${apiBase(connection)}${path}`, {
    ...(init.method ? { method: init.method } : {}),
    headers: { Accept: 'application/json', Authorization: `Bearer ${connection.sessionToken}`, 'Content-Type': 'application/json' },
    ...(init.body === undefined ? {} : { body: JSON.stringify(init.body) }),
    ...(init.signal ? { signal: init.signal } : {}),
  })
  return response
}

async function ensureOk(response: Response): Promise<Response> {
  if (response.ok) return response
  const payload: unknown = await response.json().catch(() => null)
  const nested = isRecord(payload) && isRecord(payload.error) ? payload.error : payload
  throw new Error((isRecord(nested) && text(nested.message)) || `Core request failed (${response.status}).`)
}

const modelPath = (modelId: string, suffix = '') => `/api/v1/models/${encodeURIComponent(modelId)}/download${suffix}`

export function parseModelHubItems(payload: unknown, existing: readonly HubModelEntry[] = []): HubModelEntry[] {
  if (!isRecord(payload)) return []
  const rawItems = Array.isArray(payload.items) ? payload.items : Array.isArray(payload.models) ? payload.models : []
  const byId = new Map(existing.map((model) => [model.model_id, model]))
  return rawItems
    .filter((item): item is Record<string, unknown> & { model_id: string } => isRecord(item) && text(item.model_id) !== null)
    .map((item) => normalizeHubItem(item as unknown as RawHubModelItem, byId.get(item.model_id)))
}

export async function fetchModelHub(connection: CoreConnection, fetchImpl: typeof fetch = fetch, signal?: AbortSignal): Promise<HubModelEntry[]> {
  const response = await ensureOk(await coreRequest(connection, MODEL_HUB_PATH, fetchImpl, { signal }))
  return parseModelHubItems(await response.json())
}

export async function startModelDownload(connection: CoreConnection, modelId: string, fetchImpl: typeof fetch = fetch, signal?: AbortSignal): Promise<void> {
  await ensureOk(await coreRequest(connection, modelPath(modelId), fetchImpl, { method: 'POST', body: {}, signal }))
}

export async function getModelDownloadSnapshot(
  connection: CoreConnection,
  modelId: string,
  fetchImpl: typeof fetch = fetch,
  signal?: AbortSignal,
): Promise<BackendDownloadState | string | null> {
  const response = await ensureOk(await coreRequest(connection, modelPath(modelId), fetchImpl, { signal }))
  const payload: unknown = await response.json()
  if (!isRecord(payload)) return null
  const snapshot = payload.download ?? payload.download_state
  return typeof snapshot === 'string' || isRecord(snapshot) ? (snapshot as BackendDownloadState | string) : null
}

export async function cancelModelDownload(connection: CoreConnection, modelId: string, fetchImpl: typeof fetch = fetch): Promise<void> {
  await ensureOk(await coreRequest(connection, modelPath(modelId, '/cancel'), fetchImpl, { method: 'POST' }))
}

export async function importKukkiriFolder(
  connection: CoreConnection,
  rootPath: string,
  fetchImpl: typeof fetch = fetch,
): Promise<{ matchedPins: number; restorationReady: boolean | null }> {
  const root = rootPath.trim()
  if (!root) throw new Error('Enter a Kukkiri folder path.')
  const response = await ensureOk(await coreRequest(connection, KUKKIRI_IMPORT_PATH, fetchImpl, { method: 'POST', body: { root_path: root } }))
  const payload: unknown = await response.json()
  const summary = isRecord(payload) && isRecord(payload.summary) ? payload.summary : null
  const matched = summary?.sha256_matched_registry_pins ?? (isRecord(payload) ? payload.matched_count : null)
  return {
    matchedPins: finite(matched) ?? 0,
    restorationReady: typeof summary?.restoration_ready === 'boolean' ? summary.restoration_ready : null,
  }
}

export async function saveHuggingFaceToken(connection: CoreConnection, token: string, fetchImpl: typeof fetch = fetch): Promise<string> {
  const trimmed = token.trim()
  if (!trimmed) throw new Error('Enter a Hugging Face token.')
  const response = await coreRequest(connection, HUGGINGFACE_TOKEN_PATH, fetchImpl, { method: 'PUT', body: { token: trimmed } })
  // Never surface a server payload for credential requests; it could repeat the submitted value.
  if (!response.ok) throw new Error(`Could not store the Hugging Face token (HTTP ${response.status}).`)
  return 'Hugging Face token stored for this core session.'
}

export function isModelDownloading(model: Pick<HubModelEntry, 'download_state'>): boolean {
  return model.download_state === 'downloading' || model.download_state === 'verifying'
}

export function getModelHubSummary(models: readonly HubModelEntry[]) {
  const ready = models.filter((model) => model.ready).length
  const downloading = models.filter(isModelDownloading).length
  return { ready, downloading, missing: Math.max(0, models.length - ready - downloading), total: models.length }
}

/** Tauri `UserRuntimeConfig` is `camelCase` + `deny_unknown_fields`: only these three keys may be sent. */
interface RuntimeConfigWire { pythonExecutable: string | null; weightsRoots: string[]; ltxWorkerPython: string | null }

const stringList = (value: unknown): string[] =>
  Array.isArray(value) ? value.filter((entry): entry is string => typeof entry === 'string') : []

/** Reads camelCase (current Rust wire) first, falling back to legacy snake_case keys. */
async function readRuntimeConfig(): Promise<RuntimeConfigWire> {
  if (!isTauri()) throw new Error('Weight folders are configured in the Nirmal Studio desktop app.')
  const raw = await invoke<unknown>('get_runtime_config')
  const config = isRecord(raw) && isRecord(raw.config) ? raw.config : isRecord(raw) ? raw : {}
  return {
    pythonExecutable: text(config.pythonExecutable ?? config.python_executable),
    weightsRoots: stringList(config.weightsRoots ?? config.weights_roots ?? []),
    ltxWorkerPython: text(config.ltxWorkerPython ?? config.ltx_worker_python),
  }
}

export async function getWeightRoots(): Promise<string[]> {
  return (await readRuntimeConfig()).weightsRoots
}

/**
 * Saving restarts Nirmal Core, so callers must reload the core connection afterwards.
 * Python/LTX overrides are round-tripped so saving weight roots never clears them.
 */
export async function saveWeightRoots(roots: string[]): Promise<void> {
  const current = await readRuntimeConfig()
  const weightsRoots = [...new Set(roots.map((root) => root.trim()).filter(Boolean))]
  await invoke<unknown>('save_runtime_config', {
    config: {
      pythonExecutable: current.pythonExecutable,
      weightsRoots,
      ltxWorkerPython: current.ltxWorkerPython,
    },
  })
}
