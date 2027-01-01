// Window-level capture for uncaught runtime errors and unhandled promise rejections.
// Entries are sanitized before they are stored or dispatched, so bearer and session
// tokens never reach the history, the Live Terminal, or a report callback.

export const RUNTIME_ERROR_EVENT = 'nirmal:runtime-error'
export const MAX_GLOBAL_ERROR_ENTRIES = 50
export const MAX_RUNTIME_ERROR_MESSAGE_LENGTH = 500

export type GlobalErrorKind = 'error' | 'unhandledrejection'

export interface GlobalErrorEntry {
  id: number
  kind: GlobalErrorKind
  message: string
  source: string | null
  timestamp: number
}

const REDACTED = '[redacted]'
const BEARER_PATTERN = /\bBearer\s+[A-Za-z0-9\-._~+/]+=*/gi
const SESSION_FIELD_PATTERN = /\b(session[_-]?token|sessionToken|access[_-]?token|api[_-]?key)(["']?\s*[:=]\s*["']?)([^\s"',;&]+)/gi

let sequence = 0
const recentEntries: GlobalErrorEntry[] = []

function rawMessageOf(value: unknown): string {
  if (value === undefined || value === null) return ''
  if (typeof value === 'string') return value
  if (value instanceof Error) return value.message || value.name
  if (value && typeof value === 'object' && 'message' in value) {
    const message = (value as { message?: unknown }).message
    if (typeof message === 'string') return message
  }
  try {
    return String(value)
  } catch {
    return ''
  }
}

function truncateByCodePoint(text: string, maxLength: number): string {
  const characters = Array.from(text)
  if (characters.length <= maxLength) return text
  return `${characters.slice(0, Math.max(0, maxLength - 1)).join('')}…`
}

/**
 * Converts any thrown value into a short, token-free message safe to display or log.
 */
export function sanitizeRuntimeErrorMessage(value: unknown): string {
  const redacted = rawMessageOf(value)
    .replace(BEARER_PATTERN, `Bearer ${REDACTED}`)
    .replace(SESSION_FIELD_PATTERN, (_match, field: string, separator: string) => `${field}${separator}${REDACTED}`)
    .replace(/\s+/g, ' ')
    .trim()
  if (!redacted) return 'Unexpected error'
  return truncateByCodePoint(redacted, MAX_RUNTIME_ERROR_MESSAGE_LENGTH)
}

/** Snapshot of the bounded recent-error history, oldest first. */
export function getRecentGlobalErrors(): readonly GlobalErrorEntry[] {
  return recentEntries.slice()
}

/** Clears the recent-error history. Intended for tests and for explicit user-driven dismissal. */
export function resetGlobalErrorHistory(): void {
  recentEntries.length = 0
}

function recordEntry(
  kind: GlobalErrorKind,
  value: unknown,
  source: string | null,
  onReport: ((entry: GlobalErrorEntry) => void) | undefined,
): void {
  sequence += 1
  const entry: GlobalErrorEntry = {
    id: sequence,
    kind,
    message: sanitizeRuntimeErrorMessage(value),
    source: source === null ? null : sanitizeRuntimeErrorMessage(source),
    timestamp: Date.now(),
  }
  recentEntries.push(entry)
  while (recentEntries.length > MAX_GLOBAL_ERROR_ENTRIES) {
    recentEntries.shift()
  }
  try {
    onReport?.(entry)
  } catch {
    // A failing report callback must never turn a captured error into a new crash.
  }
  if (typeof window !== 'undefined' && typeof CustomEvent !== 'undefined') {
    window.dispatchEvent(new CustomEvent<GlobalErrorEntry>(RUNTIME_ERROR_EVENT, { detail: entry }))
  }
}

/**
 * Captures window `error` and `unhandledrejection` events. Returns a teardown function
 * that removes both listeners. Calling the teardown more than once is safe.
 */
export function installGlobalErrorHandlers(onReport?: (entry: GlobalErrorEntry) => void): () => void {
  if (typeof window === 'undefined') return () => {}

  const handleError = (event: Event) => {
    const errorEvent = event as Event & { error?: unknown; message?: unknown; filename?: unknown }
    const value = errorEvent.error ?? errorEvent.message
    const source = typeof errorEvent.filename === 'string' && errorEvent.filename ? errorEvent.filename : null
    recordEntry('error', value, source, onReport)
  }

  const handleRejection = (event: Event) => {
    const rejection = event as Event & { reason?: unknown }
    recordEntry('unhandledrejection', rejection.reason, null, onReport)
  }

  window.addEventListener('error', handleError)
  window.addEventListener('unhandledrejection', handleRejection)

  let installed = true
  return () => {
    if (!installed) return
    installed = false
    window.removeEventListener('error', handleError)
    window.removeEventListener('unhandledrejection', handleRejection)
  }
}
