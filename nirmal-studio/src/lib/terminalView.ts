/**
 * Pure helpers for the Terminal workspace: category and level filters, labels, connection tone, search
 * stepping, row paging, highlight splitting and export text. No React or DOM, so the rules run under
 * plain `node --test`. Log capture and transport stay in `logClient.ts`.
 */
import type { CoreConnection } from './coreClient.ts'
import {
  formatEntriesForClipboard,
  type LogConnectionState,
  type LogLevel,
  type LogSourceCategory,
  type LogStreamConnection,
  type TerminalLogEntry,
} from './logClient.ts'

/** Rows mounted at once; "Show older" adds another page. The hook retains more in memory. */
export const ROW_PAGE_SIZE = 500

export type TerminalCategoryId = 'all' | 'core' | 'worker' | 'ffmpeg' | 'ui'

export const TERMINAL_CATEGORIES: ReadonlyArray<{ id: TerminalCategoryId; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'core', label: 'Core' },
  { id: 'worker', label: 'Worker' },
  { id: 'ffmpeg', label: 'FFmpeg' },
  { id: 'ui', label: 'UI' },
]

const CATEGORY_PREDICATES: Record<TerminalCategoryId, (entry: TerminalLogEntry) => boolean> = {
  all: () => true,
  core: (e) => e.category === 'core',
  worker: (e) => e.category === 'job' || e.category === 'gpu' || e.category === 'stderr',
  ffmpeg: (e) => e.category === 'ffmpeg',
  ui: (e) => e.category === 'ui' || e.origin === 'ui',
}

export function matchesCategory(id: TerminalCategoryId, entry: TerminalLogEntry): boolean {
  return CATEGORY_PREDICATES[id](entry)
}

/** The "Errors & Warnings" toggle: warning and error levels, plus any syntax error or traceback. */
export function matchesErrorsAndWarnings(entry: TerminalLogEntry): boolean {
  return entry.level === 'error' || entry.level === 'warn' || entry.isSyntaxError || Boolean(entry.exception)
}

export const SOURCE_LABELS: Record<LogSourceCategory, string> = {
  core: 'CORE',
  gpu: 'GPU',
  job: 'JOB',
  ffmpeg: 'FFMPEG',
  stderr: 'STDERR',
  ui: 'UI',
}

export const LEVEL_LABELS: Record<LogLevel, string> = {
  debug: 'DBG',
  info: 'INFO',
  warn: 'WARN',
  error: 'ERROR',
}

export const CONNECTION_LABELS: Record<LogConnectionState, string> = {
  core_stream: 'Live stream',
  core_polling: 'Polling core',
  process_stderr: 'Process output',
  offline: 'Offline',
}

/** Colour family shared by the TopBar dot and the header pill. */
export type ConnectionTone = 'live' | 'degraded' | 'offline'

export function connectionTone(state: LogConnectionState): ConnectionTone {
  if (state === 'core_stream') return 'live'
  if (state === 'core_polling' || state === 'process_stderr') return 'degraded'
  return 'offline'
}

/** Builds the log stream target once the core is connected; null keeps the hook in process-output mode. */
export function logStreamTarget(
  connection: Pick<CoreConnection, 'connected' | 'port' | 'sessionToken'>,
): LogStreamConnection | null {
  const { connected, port, sessionToken } = connection
  return connected && port && sessionToken ? { baseUrl: `http://127.0.0.1:${port}`, token: sessionToken } : null
}

export function countWarningsAndErrors(entries: readonly TerminalLogEntry[]): { errors: number; warnings: number } {
  let errors = 0
  let warnings = 0
  for (const entry of entries) {
    if (entry.level === 'error') errors += 1
    else if (entry.level === 'warn') warnings += 1
  }
  return { errors, warnings }
}

/** TopBar badge text: capped so a noisy run never widens the tab. */
export function formatErrorBadge(count: number): string {
  return count > 99 ? '99+' : String(count)
}

/** Number of entries newer than `anchorId` (the newest entry seen when frozen). A trimmed anchor means all are newer. */
export function countEntriesSince(entries: readonly TerminalLogEntry[], anchorId: string | null): number {
  if (anchorId === null) return entries.length
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    if (entries[i].id === anchorId) return entries.length - 1 - i
  }
  return entries.length
}

/**
 * Next search match, wrapping at both ends. `current` is null before the first step: Enter starts at the
 * oldest match and Shift+Enter at the newest.
 */
export function nextMatchIndex(current: number | null, total: number, step: 1 | -1): number | null {
  if (total <= 0) return null
  if (current === null || current < 0 || current >= total) return step === 1 ? 0 : total - 1
  return (current + step + total) % total
}

/** Row limit that keeps the match at `index` mounted, so stepping never lands on an unrendered row. */
export function limitToReveal(index: number, total: number, limit: number): number {
  const needed = total - index
  return needed > limit ? needed : limit
}

export interface TextSegment {
  text: string
  hit: boolean
}

/** Splits text around case-insensitive query hits so the view can mark them without innerHTML. */
export function splitHighlight(text: string, query: string): TextSegment[] {
  const needle = query.trim()
  if (needle.length === 0 || text.length === 0) return [{ text, hit: false }]
  const escaped = needle.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return text
    .split(new RegExp(`(${escaped})`, 'gi'))
    .map((part, i) => ({ text: part, hit: i % 2 === 1 }))
    .filter((segment) => segment.text.length > 0)
}

export function hasMetadata(meta: Record<string, unknown> | null | undefined): boolean {
  return Boolean(meta && Object.keys(meta).length > 0)
}

/** Pretty-printed metadata for the JSON toggle; null when there is nothing to show. */
export function formatMetaJson(meta: Record<string, unknown> | null | undefined): string | null {
  if (!meta || !hasMetadata(meta)) return null
  try {
    return JSON.stringify(meta, null, 2)
  } catch {
    return '[metadata could not be serialized]'
  }
}

/** "just now", "42s ago", "7m ago", "3h ago". Clock skew never yields a negative age. */
export function formatEventAge(ageMs: number): string {
  const seconds = Math.max(0, Math.floor(ageMs / 1000))
  if (seconds < 2) return 'just now'
  if (seconds < 60) return `${seconds}s ago`
  const minutes = Math.floor(seconds / 60)
  if (minutes < 60) return `${minutes}m ago`
  return `${Math.floor(minutes / 60)}h ago`
}

/** Plain-text export for the `.log` download: a short header, then the clipboard line format. */
export function formatExportLog(entries: readonly TerminalLogEntry[], exportedAt: Date): string {
  const header = [
    '# Nirmal Studio terminal export',
    `# exported ${exportedAt.toISOString()}`,
    `# lines ${entries.length}`,
  ]
  return `${header.join('\n')}\n${formatEntriesForClipboard(entries)}\n`
}

/** Download name such as `nirmal-terminal-20270102-153045.log`, in local time. */
export function exportFileName(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0')
  const day = `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}`
  const time = `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`
  return `nirmal-terminal-${day}-${time}.log`
}
