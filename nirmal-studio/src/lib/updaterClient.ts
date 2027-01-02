import { invoke, isTauri } from '@tauri-apps/api/core'
import { listen, type UnlistenFn } from '@tauri-apps/api/event'

export const CURRENT_APP_VERSION = '2.0.5'
export const CUSTOM_UPDATE_FEED_URL_STORAGE_KEY = 'nirmal.updater-feed-url.v1'

export type UpdateCheckStatus =
  | 'update_available'
  | 'up_to_date'
  | 'offline'
  | 'error'
  | 'unsupported'

export interface UpdateCheckResult {
  status: UpdateCheckStatus
  current_version: string
  target_version: string | null
  release_notes: string | null
  published_at: string | null
  download_url: string | null
  sha256: string | null
  size_bytes: number | null
  should_notify: boolean
  snoozed_until: string | null
  checked_at: string | null
  message: string | null
  error: string | null
}

export interface UpdateState {
  current_version: string
  auto_check_enabled: boolean
  last_checked_at: string | null
  last_applied_version: string | null
  last_applied_at: string | null
  snoozed_version: string | null
  snoozed_until: string | null
  staged_update_id: string | null
  staged_version: string | null
  feed_url: string | null
  supported: boolean
}

export type UpdateProgressPhase =
  | 'checking'
  | 'download'
  | 'downloading'
  | 'verify'
  | 'verifying'
  | 'extract'
  | 'extracting'
  | 'staging'
  | 'apply'
  | 'applying'
  | 'restart'
  | 'restarting'
  | 'done'
  | 'error'

export interface UpdateProgressEvent {
  phase: UpdateProgressPhase | (string & {})
  version: string | null
  percent: number | null
  downloaded_bytes: number | null
  total_bytes: number | null
  message: string
  error: string | null
}

export interface StagedUpdateResult {
  ok: boolean
  staged_id: string | null
  version: string | null
  installer_path: string | null
  sha256_verified: boolean
  message: string
  error: string | null
}

export interface ApplyUpdateResult {
  ok: boolean
  applied: boolean
  staged_id: string | null
  previous_version: string | null
  target_version: string | null
  restarting: boolean
  requires_restart: boolean
  launched_installer: boolean
  message: string
  error: string | null
}

export interface CheckForUpdatesOptions {
  manual?: boolean
  manifestUrl?: string
}

export interface UpdaterStorageLike {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {}
}

function readString(record: Record<string, unknown>, ...keys: string[]): string | null {
  for (const key of keys) {
    const val = record[key]
    if (typeof val === 'string' && val.length > 0) {
      return val
    }
  }
  return null
}

function readBoolean(record: Record<string, unknown>, ...keys: string[]): boolean | null {
  for (const key of keys) {
    const val = record[key]
    if (typeof val === 'boolean') {
      return val
    }
  }
  return null
}

function readNumber(record: Record<string, unknown>, ...keys: string[]): number | null {
  for (const key of keys) {
    const val = record[key]
    if (typeof val === 'number' && Number.isFinite(val)) {
      return val
    }
  }
  return null
}

function normalizeCheckStatus(rawStatus: string | null): UpdateCheckStatus {
  switch (rawStatus) {
    case 'update_available':
    case 'available':
      return 'update_available'
    case 'up_to_date':
    case 'current':
    case 'none':
      return 'up_to_date'
    case 'offline':
      return 'offline'
    case 'unsupported':
      return 'unsupported'
    case 'error':
      return 'error'
    default:
      return 'error'
  }
}

function readTimestampIso(
  record: Record<string, unknown>,
  stringKeys: string[],
  msKeys: string[],
): string | null {
  const iso = readString(record, ...stringKeys)
  if (iso) return iso
  const ms = readNumber(record, ...msKeys)
  if (ms !== null && ms > 0) {
    try {
      return new Date(ms).toISOString()
    } catch {
      return null
    }
  }
  return null
}

function readErrorText(value: unknown): string | null {
  if (typeof value === 'string' && value.trim().length > 0) {
    return value.trim()
  }
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const rec = value as Record<string, unknown>
    const msg = readString(rec, 'message', 'error')
    if (msg) return msg.trim()
    const code = readString(rec, 'code')
    if (code) return code.trim()
  }
  return null
}

function errorMessageOf(error: unknown, fallback: string): string {
  if (error instanceof Error && error.message.trim().length > 0) {
    return error.message.trim()
  }
  const structured = readErrorText(error)
  if (structured) {
    return structured
  }
  return fallback
}

export function createUnsupportedCheckResult(
  currentVersion: string = CURRENT_APP_VERSION,
): UpdateCheckResult {
  return {
    status: 'unsupported',
    current_version: currentVersion,
    target_version: null,
    release_notes: null,
    published_at: null,
    download_url: null,
    sha256: null,
    size_bytes: null,
    should_notify: false,
    snoozed_until: null,
    checked_at: null,
    message: 'Automatic updates require the Nirmal Studio desktop shell.',
    error: null,
  }
}

export function createUnsupportedUpdateState(
  currentVersion: string = CURRENT_APP_VERSION,
): UpdateState {
  return {
    current_version: currentVersion,
    auto_check_enabled: true,
    last_checked_at: null,
    last_applied_version: null,
    last_applied_at: null,
    snoozed_version: null,
    snoozed_until: null,
    staged_update_id: null,
    staged_version: null,
    feed_url: null,
    supported: false,
  }
}

const LOOPBACK_HTTP_HOSTS = new Set(['localhost', '127.0.0.1', '[::1]'])

function isLoopbackHttpAuthority(raw: string, hostname: string): boolean {
  if (!LOOPBACK_HTTP_HOSTS.has(hostname.toLowerCase())) return false
  const schemeEnd = raw.indexOf('://')
  if (schemeEnd < 0) return false
  const authority = raw.slice(schemeEnd + 3).split(/[/?#]/, 1)[0] ?? ''
  const match = /^(.*):([0-9]+)$/.exec(authority)
  if (!match) return false
  const port = Number(match[2])
  return port > 0 && port <= 65535
}

export function validateManifestUrl(raw: string): {
  valid: boolean
  normalized: string
  error: string | null
} {
  const trimmed = raw.trim()
  if (trimmed.length === 0) {
    return { valid: true, normalized: '', error: null }
  }
  try {
    const parsed = new URL(trimmed)
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
      return {
        valid: false,
        normalized: trimmed,
        error: 'Update feed URL must start with https:// or http://.',
      }
    }
    if (parsed.username || parsed.password) {
      return {
        valid: false,
        normalized: trimmed,
        error: 'Update feed URL must not include embedded credentials.',
      }
    }
    // Mirrors updater.rs validate_url: plain HTTP is allowed only for loopback hosts
    // with an explicit, non-zero port. Every other host must use HTTPS.
    if (parsed.protocol === 'http:' && !isLoopbackHttpAuthority(trimmed, parsed.hostname)) {
      return {
        valid: false,
        normalized: trimmed,
        error: 'Plain HTTP is allowed only for localhost, 127.0.0.1, or [::1] with an explicit port.',
      }
    }
    return { valid: true, normalized: parsed.toString(), error: null }
  } catch {
    return {
      valid: false,
      normalized: trimmed,
      error: 'Enter a valid http:// or https:// manifest URL.',
    }
  }
}

export function sanitizeManifestUrl(raw: string | null | undefined): string | undefined {
  if (typeof raw !== 'string') return undefined
  const result = validateManifestUrl(raw)
  return result.valid && result.normalized.length > 0 ? result.normalized : undefined
}

function getDefaultUpdaterStorage(): UpdaterStorageLike | null {
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return null
    }
    return window.localStorage
  } catch {
    return null
  }
}

export function loadCustomManifestUrl(
  storage: UpdaterStorageLike | null = getDefaultUpdaterStorage(),
): string {
  if (!storage) return ''
  try {
    const raw = storage.getItem(CUSTOM_UPDATE_FEED_URL_STORAGE_KEY)
    if (!raw) return ''
    return sanitizeManifestUrl(raw) ?? ''
  } catch {
    return ''
  }
}

export function saveCustomManifestUrl(
  url: string,
  storage: UpdaterStorageLike | null = getDefaultUpdaterStorage(),
): boolean {
  if (!storage) return false
  const validation = validateManifestUrl(url)
  if (!validation.valid) return false
  try {
    storage.setItem(CUSTOM_UPDATE_FEED_URL_STORAGE_KEY, validation.normalized)
    return true
  } catch {
    return false
  }
}

export function isVersionSnoozed(
  version: string | null | undefined,
  snoozedVersion: string | null | undefined,
  snoozedUntil: string | null | undefined,
  nowMs: number = Date.now(),
): boolean {
  if (!version || !snoozedUntil) return false
  if (snoozedVersion && snoozedVersion.trim() !== version.trim()) return false
  const untilMs = Date.parse(snoozedUntil)
  if (!Number.isFinite(untilMs)) return false
  return untilMs > nowMs
}

export function shouldShowUpdateNotification(
  checkResult: UpdateCheckResult | null,
  state?: Pick<UpdateState, 'snoozed_version' | 'snoozed_until'> | null,
  nowMs: number = Date.now(),
): boolean {
  if (!checkResult) return false
  if (checkResult.status !== 'update_available') return false
  if (!checkResult.should_notify) return false
  const target = checkResult.target_version?.trim()
  if (!target) return false
  if (isVersionSnoozed(target, target, checkResult.snoozed_until, nowMs)) {
    return false
  }
  if (state && isVersionSnoozed(target, state.snoozed_version, state.snoozed_until, nowMs)) {
    return false
  }
  return true
}

export function normalizeUpdateCheckResult(raw: unknown): UpdateCheckResult {
  const record = asRecord(raw)
  const status = normalizeCheckStatus(readString(record, 'status'))
  const currentVersion = readString(record, 'current_version', 'currentVersion') ?? CURRENT_APP_VERSION
  const targetVersion = readString(record, 'target_version', 'targetVersion', 'latest_version', 'latestVersion')
  const rawNotes = record.release_notes ?? record.releaseNotes ?? record.notes
  const releaseNotes = typeof rawNotes === 'string'
    ? rawNotes
    : Array.isArray(rawNotes)
      ? rawNotes.filter((line): line is string => typeof line === 'string').join('\n')
      : null
  const shouldNotify = readBoolean(record, 'should_notify', 'shouldNotify')
  const errorText = readErrorText(record.error)
  return {
    status,
    current_version: currentVersion,
    target_version: targetVersion,
    release_notes: releaseNotes,
    published_at: readString(record, 'published_at', 'publishedAt'),
    download_url: readString(record, 'download_url', 'downloadUrl', 'url'),
    sha256: readString(record, 'sha256'),
    size_bytes: readNumber(record, 'size_bytes', 'sizeBytes'),
    should_notify: shouldNotify ?? (status === 'update_available' && Boolean(targetVersion)),
    snoozed_until: readTimestampIso(record, ['snoozed_until', 'snoozedUntil'], ['snoozeUntilMs', 'snooze_until_ms']),
    checked_at: readTimestampIso(record, ['checked_at', 'checkedAt'], ['lastCheckedAtMs', 'last_checked_at_ms']),
    message: readString(record, 'message') ?? errorText,
    error: errorText,
  }
}

export function normalizeUpdateState(raw: unknown): UpdateState {
  const record = asRecord(raw)
  return {
    current_version: readString(record, 'current_version', 'currentVersion') ?? CURRENT_APP_VERSION,
    auto_check_enabled: readBoolean(record, 'auto_check_enabled', 'autoCheckEnabled', 'auto_check') ?? true,
    last_checked_at: readTimestampIso(
      record,
      ['last_checked_at', 'lastCheckedAt'],
      ['lastCheckedAtMs', 'last_checked_at_ms'],
    ),
    last_applied_version: readString(record, 'last_applied_version', 'lastAppliedVersion'),
    last_applied_at: readTimestampIso(
      record,
      ['last_applied_at', 'lastAppliedAt'],
      ['lastAppliedAtMs', 'last_applied_at_ms'],
    ),
    snoozed_version: readString(record, 'snoozed_version', 'snoozedVersion'),
    snoozed_until: readTimestampIso(
      record,
      ['snoozed_until', 'snoozedUntil'],
      ['snoozeUntilMs', 'snooze_until_ms'],
    ),
    staged_update_id: readString(record, 'staged_update_id', 'stagedUpdateId', 'staged_id', 'stagedId'),
    staged_version: readString(record, 'staged_version', 'stagedVersion'),
    feed_url: readString(record, 'feed_url', 'feedUrl', 'customManifestUrl', 'custom_manifest_url', 'manifest_url', 'manifestUrl'),
    supported: readBoolean(record, 'supported') ?? true,
  }
}

export function normalizeUpdateProgressEvent(raw: unknown): UpdateProgressEvent {
  const record = asRecord(raw)
  const downloadedBytes = readNumber(record, 'downloaded_bytes', 'downloadedBytes', 'bytes_downloaded')
  const totalBytes = readNumber(record, 'total_bytes', 'totalBytes', 'bytes_total')
  let percent = readNumber(record, 'percent', 'progress_percent', 'progressPercent')
  if (percent === null && downloadedBytes !== null && totalBytes !== null && totalBytes > 0) {
    percent = Math.min(100, Math.max(0, Math.round((downloadedBytes / totalBytes) * 1000) / 10))
  }
  return {
    phase: readString(record, 'phase', 'stage') ?? 'downloading',
    version: readString(record, 'version', 'target_version', 'targetVersion'),
    percent,
    downloaded_bytes: downloadedBytes,
    total_bytes: totalBytes,
    message: readString(record, 'message') ?? '',
    error: readErrorText(record.error),
  }
}

export function normalizeStagedUpdateResult(raw: unknown): StagedUpdateResult {
  const record = asRecord(raw)
  const stagedId = readString(record, 'staged_id', 'stagedId', 'id')
  const installerPath = readString(record, 'installer_path', 'installerPath', 'payloadPath', 'payload_path', 'path')
  const payloadSha256 = readString(record, 'payloadSha256', 'payload_sha256', 'sha256')
  const error = readErrorText(record.error)
  const ok = readBoolean(record, 'ok') ?? (error === null && Boolean(stagedId || installerPath))
  return {
    ok,
    staged_id: stagedId,
    version: readString(record, 'version', 'target_version', 'targetVersion'),
    installer_path: installerPath,
    sha256_verified: readBoolean(record, 'sha256_verified', 'sha256Verified', 'verified') ?? Boolean(payloadSha256),
    message: readString(record, 'message') ?? (ok ? 'Update package staged and verified.' : (error ?? 'Failed to stage update.')),
    error,
  }
}

export function normalizeApplyUpdateResult(raw: unknown, fallbackStagedId?: string): ApplyUpdateResult {
  const record = asRecord(raw)
  const error = readErrorText(record.error)
  const launchedInstaller = readBoolean(record, 'launched_installer', 'launchedInstaller') ?? false
  const requiresRestart = readBoolean(record, 'requires_restart', 'requiresRestart') ?? launchedInstaller
  const restarting = readBoolean(record, 'restarting', 'launch_after', 'launchAfter') ?? launchedInstaller
  const applied = readBoolean(record, 'applied') ?? (error === null && (readBoolean(record, 'ok') ?? restarting))
  const ok = readBoolean(record, 'ok') ?? (error === null && applied)
  return {
    ok,
    applied,
    staged_id: readString(record, 'staged_id', 'stagedId') ?? fallbackStagedId ?? null,
    previous_version: readString(record, 'previous_version', 'previousVersion'),
    target_version: readString(record, 'target_version', 'targetVersion', 'newVersion', 'new_version', 'version'),
    restarting,
    requires_restart: requiresRestart,
    launched_installer: launchedInstaller,
    message: readString(record, 'message') ?? (
      ok
        ? (launchedInstaller
            ? 'Installer launched. Restart Nirmal Studio to finish updating.'
            : 'Update applied successfully. Restart Nirmal Studio to complete installation.')
        : (error ?? 'Failed to apply update.')
    ),
    error,
  }
}

export function buildCheckForUpdatesPayload(options: CheckForUpdatesOptions = {}): {
  manual: boolean
  manifestUrl: string | undefined
} {
  const manual = Boolean(options.manual)
  if (typeof options.manifestUrl !== 'string') {
    return { manual, manifestUrl: undefined }
  }
  const validation = validateManifestUrl(options.manifestUrl)
  if (!validation.valid) {
    throw new Error(validation.error ?? 'Invalid update feed URL.')
  }
  // Preserve explicit empty string ("") so Rust clears custom_manifest_url in update_state.json
  return { manual, manifestUrl: validation.normalized }
}

export async function checkForUpdates(
  options: CheckForUpdatesOptions = {},
): Promise<UpdateCheckResult> {
  if (!isTauri()) {
    return createUnsupportedCheckResult()
  }

  let payload: { manual: boolean; manifestUrl: string | undefined }
  try {
    payload = buildCheckForUpdatesPayload(options)
  } catch (error) {
    const message = errorMessageOf(error, 'Invalid update feed URL.')
    return {
      status: 'error',
      current_version: CURRENT_APP_VERSION,
      target_version: null,
      release_notes: null,
      published_at: null,
      download_url: null,
      sha256: null,
      size_bytes: null,
      should_notify: false,
      snoozed_until: null,
      checked_at: new Date().toISOString(),
      message,
      error: message,
    }
  }

  try {
    const raw = await invoke<unknown>('check_for_updates', payload)
    return normalizeUpdateCheckResult(raw)
  } catch (error) {
    const message = errorMessageOf(error, 'Could not check for updates.')
    return {
      status: 'error',
      current_version: CURRENT_APP_VERSION,
      target_version: null,
      release_notes: null,
      published_at: null,
      download_url: null,
      sha256: null,
      size_bytes: null,
      should_notify: false,
      snoozed_until: null,
      checked_at: new Date().toISOString(),
      message,
      error: message,
    }
  }
}

export async function getUpdateState(): Promise<UpdateState> {
  if (!isTauri()) {
    return createUnsupportedUpdateState()
  }

  try {
    const raw = await invoke<unknown>('get_update_state')
    return normalizeUpdateState(raw)
  } catch {
    return createUnsupportedUpdateState()
  }
}

export async function setAutoUpdateCheck(enabled: boolean): Promise<UpdateState> {
  const nextEnabled = Boolean(enabled)
  if (!isTauri()) {
    return {
      ...createUnsupportedUpdateState(),
      auto_check_enabled: nextEnabled,
    }
  }

  try {
    const raw = await invoke<unknown>('set_auto_update_check', { enabled: nextEnabled })
    return normalizeUpdateState(raw)
  } catch (error) {
    throw new Error(errorMessageOf(error, 'Failed to save automatic update preference.'))
  }
}

export async function snoozeUpdate(version: string, hours: number = 24): Promise<UpdateState> {
  const safeHours = Number.isFinite(hours) && hours > 0 ? Math.round(hours) : 24
  if (!isTauri()) {
    return {
      ...createUnsupportedUpdateState(),
      snoozed_version: version,
      snoozed_until: new Date(Date.now() + safeHours * 3600_000).toISOString(),
    }
  }

  try {
    const raw = await invoke<unknown>('snooze_update', {
      version,
      hours: safeHours,
    })
    return normalizeUpdateState(raw)
  } catch (error) {
    throw new Error(errorMessageOf(error, 'Failed to snooze update notification.'))
  }
}

export async function downloadAndStageUpdate(manifestUrl?: string): Promise<StagedUpdateResult> {
  if (!isTauri()) {
    return {
      ok: false,
      staged_id: null,
      version: null,
      installer_path: null,
      sha256_verified: false,
      message: 'In-app updates require the Nirmal Studio desktop shell.',
      error: 'unsupported',
    }
  }

  let normalizedUrl: string | undefined
  if (typeof manifestUrl === 'string') {
    const validation = validateManifestUrl(manifestUrl)
    if (!validation.valid) {
      const message = validation.error ?? 'Invalid update feed URL.'
      return {
        ok: false,
        staged_id: null,
        version: null,
        installer_path: null,
        sha256_verified: false,
        message,
        error: message,
      }
    }
    // Verbatim, so an explicit "" reaches Rust, which clears custom_manifest_url. Dropping it to undefined would not.
    normalizedUrl = validation.normalized
  }
  try {
    const raw = await invoke<unknown>('download_and_stage_update', {
      manifestUrl: normalizedUrl,
    })
    return normalizeStagedUpdateResult(raw)
  } catch (error) {
    const message = errorMessageOf(error, 'Failed to download and stage update.')
    return {
      ok: false,
      staged_id: null,
      version: null,
      installer_path: null,
      sha256_verified: false,
      message,
      error: message,
    }
  }
}

export async function applyStagedUpdate(
  stagedId?: string,
  launchAfter: boolean = true,
): Promise<ApplyUpdateResult> {
  if (!isTauri()) {
    return {
      ok: false,
      applied: false,
      staged_id: stagedId ?? null,
      previous_version: CURRENT_APP_VERSION,
      target_version: null,
      restarting: false,
      requires_restart: false,
      launched_installer: false,
      message: 'In-app updates require the Nirmal Studio desktop shell.',
      error: 'unsupported',
    }
  }

  try {
    const raw = await invoke<unknown>('apply_staged_update', {
      stagedId,
      launchAfter,
    })
    return normalizeApplyUpdateResult(raw, stagedId)
  } catch (error) {
    const message = errorMessageOf(error, 'Failed to apply staged update.')
    return {
      ok: false,
      applied: false,
      staged_id: stagedId ?? null,
      previous_version: CURRENT_APP_VERSION,
      target_version: null,
      restarting: false,
      requires_restart: false,
      launched_installer: false,
      message,
      error: message,
    }
  }
}

export async function listenUpdateProgress(
  cb: (event: UpdateProgressEvent) => void,
): Promise<UnlistenFn> {
  if (!isTauri()) {
    return () => {}
  }
  return listen<unknown>('update-progress', (event) => {
    cb(normalizeUpdateProgressEvent(event.payload))
  })
}
