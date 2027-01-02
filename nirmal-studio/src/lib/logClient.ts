import { invoke, isTauri } from '@tauri-apps/api/core'
import { listen, type UnlistenFn } from '@tauri-apps/api/event'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

export const MAX_TERMINAL_LOGS = 2500
/** Lines held while the Tauri log tail loads; the oldest are dropped first beyond this. */
export const MAX_BUFFERED_TAURI_EVENTS = 2000
const DEDUPE_WINDOW_MS = 1500
const POLL_INTERVAL_MS = 2500
/** Live Tauri lines are coalesced into one state update per window so log bursts do not copy the whole list per line. */
const TAURI_LIVE_FLUSH_MS = 50
const INITIAL_SSE_BACKOFF_MS = 1000
const MAX_SSE_BACKOFF_MS = 15_000

export type LogLevel = 'debug' | 'info' | 'warn' | 'error'
export type LogOrigin = 'backend' | 'tauri' | 'ui'
export type LogSourceCategory = 'job' | 'gpu' | 'ffmpeg' | 'core' | 'stderr' | 'ui'
export type LogSourceFilter = 'all' | 'errors' | 'jobs' | 'gpu' | 'ffmpeg' | 'core'
export type LogConnectionState = 'core_stream' | 'core_polling' | 'process_stderr' | 'offline'

export interface SyntaxErrorDetail {
  filename: string | null
  lineno: number | null
  offset: number | null
  endLineno?: number | null
  endOffset?: number | null
  text: string | null
  msg: string
  caretLine: string | null
}

export interface ExceptionFrame {
  filename: string
  lineno: number | null
  name: string | null
  line: string | null
}

export interface ExceptionDetail {
  type: string
  module?: string | null
  message: string
  traceback: string
  frames?: ExceptionFrame[]
  isSyntaxError: boolean
  syntaxError: SyntaxErrorDetail | null
}

export interface TerminalLogEntry {
  id: string
  seq: number
  origin: LogOrigin
  tsMs: number
  timestampIso: string
  level: LogLevel
  source: string
  category: LogSourceCategory
  logger?: string | null
  message: string
  jobId?: string | null
  stage?: string | null
  traceId?: string | null
  meta?: Record<string, unknown> | null
  isSyntaxError: boolean
  exception?: ExceptionDetail | null
}

export interface CoreLogEntry {
  seq: number
  ts_ms: number
  stream: 'stdout' | 'stderr' | 'system' | string
  level: 'info' | 'warn' | 'error' | string
  line: string
  is_syntax_error: boolean
}

export interface CoreLogTailResponse {
  entries: CoreLogEntry[]
  next_seq: number
  dropped_count: number
}

export interface LogStreamConnection {
  baseUrl: string
  token: string
}

interface RawSyntaxError {
  filename?: unknown
  lineno?: unknown
  offset?: unknown
  end_lineno?: unknown
  end_offset?: unknown
  text?: unknown
  msg?: unknown
  caret_line?: unknown
}

interface RawException {
  type?: unknown
  module?: unknown
  message?: unknown
  traceback?: unknown
  frames?: unknown
  is_syntax_error?: unknown
  syntax_error?: unknown
}

interface RawBackendLogEntry {
  seq?: unknown
  ts?: unknown
  timestamp?: unknown
  level?: unknown
  source?: unknown
  logger?: unknown
  message?: unknown
  job_id?: unknown
  stage?: unknown
  trace_id?: unknown
  meta?: unknown
  exc?: unknown
  exception?: unknown
}

const BEARER_PATTERN = /\b(Bearer\s+)[A-Za-z0-9._~+/=-]+/gi
const HF_TOKEN_PATTERN = /\bhf_[A-Za-z0-9]{8,}\b/g
const PY_LOG_PREFIX_PATTERN = /^(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)\s+[\w.-]+:\s*/i
const ISO_PREFIX_PATTERN = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\s+/
const TRACEBACK_START_PATTERN = /^Traceback \(most recent call last\):/
const FILE_FRAME_PATTERN = /^\s*File\s+"([^"]+)",\s+line\s+(\d+)(?:,\s+in\s+(.+))?\s*$/
const CARET_LINE_PATTERN = /^\s*[\^~]+\s*$/
const SYNTAX_ERROR_LINE_PATTERN = /^\s*(SyntaxError|IndentationError|TabError)(?::\s*(.*))?$/
const GENERIC_EXCEPTION_LINE_PATTERN = /^\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))(?::\s*(.*))?$/
const INLINE_SYNTAX_LOCATION_PATTERN = /\(([^,()]+),\s*line\s+(\d+)\)\s*$/

/** Holds one early Tauri log line without letting a stalled tail grow memory without bound. */
export function bufferEarlyLogEvent(buffer: CoreLogEntry[], entry: CoreLogEntry, cap: number = MAX_BUFFERED_TAURI_EVENTS): void {
  buffer.push(entry)
  if (buffer.length > cap) buffer.splice(0, buffer.length - cap)
}

export function redactSensitiveText(value: string, sessionToken?: string | null): string {
  let result = value.replace(BEARER_PATTERN, '$1[REDACTED]').replace(HF_TOKEN_PATTERN, '[REDACTED]')
  if (sessionToken && sessionToken.length > 0) {
    result = result.split(sessionToken).join('[REDACTED]')
  }
  return result
}

function redactUnknown(value: unknown, sessionToken?: string | null): unknown {
  if (typeof value === 'string') return redactSensitiveText(value, sessionToken)
  if (Array.isArray(value)) return value.map((item) => redactUnknown(item, sessionToken))
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>).map(([k, v]) => [k, redactUnknown(v, sessionToken)]),
    )
  }
  return value
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function asNullableString(value: unknown): string | null {
  return typeof value === 'string' && value.length > 0 ? value : null
}

function asNullableNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function normalizeLevel(raw: unknown, fallback: LogLevel = 'info'): LogLevel {
  if (typeof raw !== 'string') return fallback
  const upper = raw.trim().toUpperCase()
  if (upper === 'DEBUG' || upper === 'TRACE') return 'debug'
  if (upper === 'WARN' || upper === 'WARNING') return 'warn'
  if (upper === 'ERR' || upper === 'ERROR' || upper === 'CRITICAL' || upper === 'FATAL') return 'error'
  if (upper === 'INFO') return 'info'
  return fallback
}

function parseTimestampMs(raw: unknown, fallbackMs = Date.now()): number {
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    return raw > 1e12 ? Math.trunc(raw) : Math.trunc(raw * 1000)
  }
  if (typeof raw === 'string' && raw.trim().length > 0) {
    const parsed = Date.parse(raw)
    if (Number.isFinite(parsed)) return parsed
    const numeric = Number(raw)
    if (Number.isFinite(numeric)) {
      return numeric > 1e12 ? Math.trunc(numeric) : Math.trunc(numeric * 1000)
    }
  }
  return fallbackMs
}

export function classifyLogCategory(params: {
  origin: LogOrigin
  source: string
  logger?: string | null
  stage?: string | null
  jobId?: string | null
  message: string
}): LogSourceCategory {
  if (params.origin === 'ui') return 'ui'
  const haystack = `${params.source} ${params.logger ?? ''} ${params.stage ?? ''}`.toLowerCase()
  const msgLower = params.message.toLowerCase()

  if (
    haystack.includes('ffmpeg')
    || haystack.includes('ffprobe')
    || haystack.includes('mux')
    || haystack.includes('encoder')
    || haystack.includes('convert')
    || msgLower.includes('[ffmpeg]')
    || /\bffmpeg(?:\.exe)?\b/.test(msgLower)
  ) {
    return 'ffmpeg'
  }
  if (
    haystack.includes('gpu')
    || haystack.includes('cuda')
    || haystack.includes('vram')
    || haystack.includes('tensorrt')
    || haystack.includes('trt')
    || haystack.includes('onnx')
    || haystack.includes('nvenc')
    || haystack.includes('ltx')
    || /\b(?:cuda|vram|tensorrt|rtx\s*\d{4})\b/.test(msgLower)
  ) {
    return 'gpu'
  }
  if (
    Boolean(params.jobId)
    || haystack.includes('job')
    || haystack.includes('batch')
    || haystack.includes('worker')
    || haystack.includes('pipeline')
    || haystack.includes('scan')
    || haystack.includes('restore')
    || haystack.includes('upscale')
    || haystack.includes('subtitle')
    || haystack.includes('dispatch')
    || haystack.includes('executor')
  ) {
    return 'job'
  }
  if (params.source.toLowerCase() === 'stderr') {
    return 'stderr'
  }
  return 'core'
}

export function matchesLogFilter(entry: TerminalLogEntry, filter: LogSourceFilter): boolean {
  switch (filter) {
    case 'all':
      return true
    case 'errors':
      return entry.level === 'error' || entry.isSyntaxError || Boolean(entry.exception)
    case 'jobs':
      return entry.category === 'job' || Boolean(entry.jobId)
    case 'gpu':
      return entry.category === 'gpu'
    case 'ffmpeg':
      return entry.category === 'ffmpeg'
    case 'core':
      return entry.category === 'core' || entry.category === 'stderr' || entry.category === 'ui'
  }
}

export function matchesLogSearch(entry: TerminalLogEntry, query: string): boolean {
  const needle = query.trim().toLowerCase()
  if (needle.length === 0) return true
  if (entry.message.toLowerCase().includes(needle)) return true
  if (entry.source.toLowerCase().includes(needle)) return true
  if (entry.stage && entry.stage.toLowerCase().includes(needle)) return true
  if (entry.jobId && entry.jobId.toLowerCase().includes(needle)) return true
  if (entry.logger && entry.logger.toLowerCase().includes(needle)) return true
  if (entry.exception) {
    if (entry.exception.type.toLowerCase().includes(needle)) return true
    if (entry.exception.message.toLowerCase().includes(needle)) return true
    if (entry.exception.traceback.toLowerCase().includes(needle)) return true
    if (entry.exception.syntaxError?.filename?.toLowerCase().includes(needle)) return true
  }
  return false
}

function normalizeSyntaxError(raw: unknown, sessionToken?: string | null): SyntaxErrorDetail | null {
  if (!isRecord(raw)) return null
  const typed = raw as RawSyntaxError
  const filename = asNullableString(typed.filename)
  const text = asNullableString(typed.text)
  const msg = asNullableString(typed.msg) ?? 'Syntax error'
  const caretLine = asNullableString(typed.caret_line)
  return {
    filename: filename ? redactSensitiveText(filename, sessionToken) : null,
    lineno: asNullableNumber(typed.lineno),
    offset: asNullableNumber(typed.offset),
    endLineno: asNullableNumber(typed.end_lineno),
    endOffset: asNullableNumber(typed.end_offset),
    text: text ? redactSensitiveText(text, sessionToken) : null,
    msg: redactSensitiveText(msg, sessionToken),
    caretLine,
  }
}

function normalizeException(raw: unknown, sessionToken?: string | null): ExceptionDetail | null {
  if (!isRecord(raw)) return null
  const typed = raw as RawException
  const typeName = asNullableString(typed.type) ?? 'Exception'
  const syntaxError = normalizeSyntaxError(typed.syntax_error, sessionToken)
  const isSyntaxError = Boolean(typed.is_syntax_error)
    || syntaxError !== null
    || typeName === 'SyntaxError'
    || typeName === 'IndentationError'
    || typeName === 'TabError'
  const frames: ExceptionFrame[] | undefined = Array.isArray(typed.frames)
    ? typed.frames
      .filter(isRecord)
      .map((frame) => ({
        filename: redactSensitiveText(String(frame.filename ?? '<unknown>'), sessionToken),
        lineno: asNullableNumber(frame.lineno),
        name: asNullableString(frame.name),
        line: typeof frame.line === 'string' ? redactSensitiveText(frame.line, sessionToken) : null,
      }))
    : undefined

  return {
    type: typeName,
    module: asNullableString(typed.module),
    message: redactSensitiveText(String(typed.message ?? ''), sessionToken),
    traceback: redactSensitiveText(String(typed.traceback ?? ''), sessionToken),
    ...(frames ? { frames } : {}),
    isSyntaxError,
    syntaxError,
  }
}

export function normalizeBackendLogEntry(
  raw: unknown,
  sessionToken?: string | null,
): TerminalLogEntry | null {
  if (!isRecord(raw)) return null
  const entry = raw as RawBackendLogEntry
  const seq = asNullableNumber(entry.seq)
  if (seq === null || seq < 0) return null

  const tsMs = parseTimestampMs(entry.timestamp ?? entry.ts)
  const message = redactSensitiveText(String(entry.message ?? ''), sessionToken)
  const source = asNullableString(entry.source) ?? 'core'
  const logger = asNullableString(entry.logger)
  const jobId = asNullableString(entry.job_id)
  const stage = asNullableString(entry.stage)
  const traceId = asNullableString(entry.trace_id)
  const exception = normalizeException(entry.exception ?? entry.exc, sessionToken)
  const syntaxInText = SYNTAX_ERROR_LINE_PATTERN.test(message)
  const isSyntaxError = Boolean(exception?.isSyntaxError) || syntaxInText
  const level = isSyntaxError ? 'error' : normalizeLevel(entry.level, 'info')
  const meta = isRecord(entry.meta)
    ? (redactUnknown(entry.meta, sessionToken) as Record<string, unknown>)
    : null

  return {
    id: `backend:${seq}`,
    seq,
    origin: 'backend',
    tsMs,
    timestampIso: new Date(tsMs).toISOString(),
    level,
    source,
    category: classifyLogCategory({ origin: 'backend', source, logger, stage, jobId, message }),
    logger,
    message,
    jobId,
    stage,
    traceId,
    meta,
    isSyntaxError,
    exception,
  }
}

export class StderrTracebackTracker {
  private active = false
  private lines: string[] = []
  private frames: ExceptionFrame[] = []
  private lastFile: string | null = null
  private lastLineNo: number | null = null
  private codeText: string | null = null
  private caretLine: string | null = null
  private lastTsMs = 0

  reset(): void {
    this.active = false
    this.lines = []
    this.frames = []
    this.lastFile = null
    this.lastLineNo = null
    this.codeText = null
    this.caretLine = null
    this.lastTsMs = 0
  }

  ingest(raw: CoreLogEntry, sessionToken?: string | null): TerminalLogEntry {
    const cleanLine = redactSensitiveText(raw.line ?? '', sessionToken)
    const tsMs = parseTimestampMs(raw.ts_ms)
    const stream = typeof raw.stream === 'string' && raw.stream.length > 0 ? raw.stream : 'stderr'
    let level = normalizeLevel(raw.level, stream === 'stderr' ? 'error' : 'info')
    let isSyntaxError = Boolean(raw.is_syntax_error)
    let exception: ExceptionDetail | null = null

    if (stream === 'stderr') {
      if (this.active && tsMs - this.lastTsMs > 5000) {
        this.reset()
      }
      this.lastTsMs = tsMs

      const isTracebackStart = TRACEBACK_START_PATTERN.test(cleanLine)
      const fileMatch = FILE_FRAME_PATTERN.exec(cleanLine)
      const syntaxMatch = SYNTAX_ERROR_LINE_PATTERN.exec(cleanLine)
      const genericExcMatch = !syntaxMatch ? GENERIC_EXCEPTION_LINE_PATTERN.exec(cleanLine) : null

      if (isTracebackStart) {
        this.reset()
        this.active = true
        this.lastTsMs = tsMs
        this.lines.push(cleanLine)
      } else if (fileMatch) {
        if (!this.active) {
          this.active = true
        }
        this.lines.push(cleanLine)
        this.lastFile = fileMatch[1] ?? null
        this.lastLineNo = fileMatch[2] ? Number.parseInt(fileMatch[2], 10) : null
        this.codeText = null
        this.caretLine = null
        this.frames.push({
          filename: this.lastFile ?? '<unknown>',
          lineno: Number.isFinite(this.lastLineNo) ? this.lastLineNo : null,
          name: fileMatch[3]?.trim() ?? null,
          line: null,
        })
      } else if (syntaxMatch || isSyntaxError) {
        if (this.active) {
          this.lines.push(cleanLine)
        } else {
          this.lines = [cleanLine]
        }
        const errorType = syntaxMatch?.[1] ?? 'SyntaxError'
        const rawMsg = syntaxMatch?.[2]?.trim() || cleanLine.trim()
        const inlineLoc = INLINE_SYNTAX_LOCATION_PATTERN.exec(rawMsg)
        const filename = this.lastFile ?? inlineLoc?.[1]?.trim() ?? null
        const lineno = this.lastLineNo ?? (inlineLoc?.[2] ? Number.parseInt(inlineLoc[2], 10) : null)
        const caretOffset = computeCaretOffset(this.caretLine)
        isSyntaxError = true
        level = 'error'
        exception = {
          type: errorType,
          message: rawMsg,
          traceback: this.lines.join('\n'),
          frames: this.frames.length > 0 ? [...this.frames] : undefined,
          isSyntaxError: true,
          syntaxError: {
            filename,
            lineno: Number.isFinite(lineno ?? NaN) ? lineno : null,
            offset: caretOffset,
            text: this.codeText,
            msg: rawMsg,
            caretLine: this.caretLine,
          },
        }
        this.reset()
      } else if (this.active && genericExcMatch) {
        this.lines.push(cleanLine)
        const errorType = genericExcMatch[1] ?? 'Exception'
        const errMsg = genericExcMatch[2]?.trim() || cleanLine.trim()
        level = 'error'
        exception = {
          type: errorType,
          message: errMsg,
          traceback: this.lines.join('\n'),
          frames: this.frames.length > 0 ? [...this.frames] : undefined,
          isSyntaxError: false,
          syntaxError: null,
        }
        this.reset()
      } else if (this.active) {
        if (CARET_LINE_PATTERN.test(cleanLine)) {
          this.lines.push(cleanLine)
          this.caretLine = cleanLine
        } else if (/^\s+/.test(cleanLine) && this.lines.length < 48) {
          this.lines.push(cleanLine)
          if (this.codeText === null && this.lastFile !== null) {
            this.codeText = cleanLine
            const lastFrame = this.frames[this.frames.length - 1]
            if (lastFrame && lastFrame.line === null) {
              lastFrame.line = cleanLine.trim()
            }
          }
        } else {
          this.reset()
        }
      }
    } else if (isSyntaxError) {
      level = 'error'
    }

    return {
      id: `tauri:${raw.seq}`,
      seq: raw.seq,
      origin: 'tauri',
      tsMs,
      timestampIso: new Date(tsMs).toISOString(),
      level,
      source: stream,
      category: classifyLogCategory({ origin: 'tauri', source: stream, message: cleanLine }),
      message: cleanLine,
      isSyntaxError,
      exception,
    }
  }
}

function computeCaretOffset(caretLine: string | null): number | null {
  if (!caretLine) return null
  const idx = caretLine.indexOf('^')
  return idx >= 0 ? idx + 1 : null
}

function dedupeSignature(message: string): string {
  return message
    .replace(ISO_PREFIX_PATTERN, '')
    .replace(PY_LOG_PREFIX_PATTERN, '')
    .replace(/\s+/g, ' ')
    .trim()
}

export function mergeTerminalEntries(
  existing: TerminalLogEntry[],
  incoming: TerminalLogEntry[],
  maxEntries = MAX_TERMINAL_LOGS,
): TerminalLogEntry[] {
  if (incoming.length === 0) return existing
  const next = [...existing]
  const idIndex = new Map<string, number>()
  for (let i = 0; i < next.length; i += 1) {
    idIndex.set(next[i]!.id, i)
  }

  for (const item of incoming) {
    const existingIdx = idIndex.get(item.id)
    if (existingIdx !== undefined) {
      next[existingIdx] = item
      continue
    }

    const sig = dedupeSignature(item.message)
    let handled = false

    if (sig.length > 0 && (item.origin === 'backend' || item.origin === 'tauri')) {
      for (let i = next.length - 1; i >= 0; i -= 1) {
        const candidate = next[i]!
        if (Math.abs(candidate.tsMs - item.tsMs) > DEDUPE_WINDOW_MS) {
          if (item.tsMs - candidate.tsMs > DEDUPE_WINDOW_MS * 3) break
          continue
        }
        if (candidate.origin === item.origin) continue
        if (candidate.origin === 'ui') continue

        const candSig = dedupeSignature(candidate.message)
        if (candSig !== sig) continue

        if (item.origin === 'backend' && candidate.origin === 'tauri') {
          const merged: TerminalLogEntry = {
            ...item,
            isSyntaxError: item.isSyntaxError || candidate.isSyntaxError,
            exception: item.exception ?? candidate.exception ?? null,
          }
          next[i] = merged
          idIndex.delete(candidate.id)
          idIndex.set(merged.id, i)
          handled = true
          break
        }
        if (item.origin === 'tauri' && candidate.origin === 'backend') {
          if (item.isSyntaxError && !candidate.isSyntaxError) {
            next[i] = {
              ...candidate,
              level: 'error',
              isSyntaxError: true,
              exception: candidate.exception ?? item.exception ?? null,
            }
          }
          handled = true
          break
        }
      }
    }

    if (!handled) {
      next.push(item)
      idIndex.set(item.id, next.length - 1)
    }
  }

  if (next.length > maxEntries) {
    return next.slice(next.length - maxEntries)
  }
  return next
}

export async function clearCoreLogs(): Promise<number | null> {
  if (!isTauri()) return null
  try {
    const nextSeq = await invoke<number>('clear_core_logs')
    return typeof nextSeq === 'number' && Number.isFinite(nextSeq) ? nextSeq : null
  } catch {
    return null
  }
}

export async function clearBackendLogs(connection: LogStreamConnection | null): Promise<number | null> {
  if (!connection) return null
  try {
    const response = await fetch(`${connection.baseUrl}/api/v1/logs/clear`, {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        Authorization: `Bearer ${connection.token}`,
      },
    })
    if (!response.ok) return null
    const data = await response.json().catch(() => null) as unknown
    if (isRecord(data) && typeof data.next_seq === 'number' && Number.isFinite(data.next_seq)) {
      return data.next_seq
    }
    return null
  } catch {
    return null
  }
}

export function formatTimestampHms(tsMs: number): string {
  const date = new Date(tsMs)
  const hh = String(date.getHours()).padStart(2, '0')
  const mm = String(date.getMinutes()).padStart(2, '0')
  const ss = String(date.getSeconds()).padStart(2, '0')
  const ms = String(date.getMilliseconds()).padStart(3, '0')
  return `${hh}:${mm}:${ss}.${ms}`
}

export function formatSyntaxLocation(detail: SyntaxErrorDetail | null | undefined): string | null {
  if (!detail) return null
  if (!detail.filename && detail.lineno === null) return null
  const file = detail.filename ?? '<unknown>'
  if (detail.lineno === null) return file
  if (detail.offset !== null) return `${file}:${detail.lineno}:${detail.offset}`
  return `${file}:${detail.lineno}`
}

export function formatEntryForClipboard(entry: TerminalLogEntry): string {
  const parts = [
    `[${formatTimestampHms(entry.tsMs)}]`,
    `[${entry.level.toUpperCase()}]`,
    `[${entry.category.toUpperCase()}]`,
  ]
  if (entry.stage) parts.push(`[stage:${entry.stage}]`)
  if (entry.jobId) parts.push(`[job:${entry.jobId.slice(0, 8)}]`)
  const header = `${parts.join(' ')} ${entry.message}`
  if (!entry.exception) return header
  const lines = [header]
  const loc = formatSyntaxLocation(entry.exception.syntaxError)
  if (loc) lines.push(`Location: ${loc}`)
  if (entry.exception.syntaxError?.text) {
    lines.push(entry.exception.syntaxError.text.replace(/\r?\n$/, ''))
    if (entry.exception.syntaxError.caretLine) {
      lines.push(entry.exception.syntaxError.caretLine)
    }
  }
  if (entry.exception.traceback) {
    lines.push(entry.exception.traceback.trimEnd())
  }
  return lines.join('\n')
}

export function formatEntriesForClipboard(entries: readonly TerminalLogEntry[]): string {
  return entries.map(formatEntryForClipboard).join('\n')
}

export function formatSyntaxErrorForFix(entry: TerminalLogEntry): string {
  const exc = entry.exception
  const syntax = exc?.syntaxError
  const lines: string[] = [
    `Nirmal Core ${exc?.type ?? (entry.isSyntaxError ? 'SyntaxError' : 'Error')}`,
  ]
  const loc = formatSyntaxLocation(syntax)
  if (loc) {
    lines.push(`File: ${loc}`)
  }
  lines.push(`Message: ${syntax?.msg || exc?.message || entry.message}`)
  if (syntax?.text) {
    lines.push('')
    lines.push('Offending code:')
    lines.push(syntax.text.replace(/\r?\n$/, ''))
    if (syntax.caretLine) {
      lines.push(syntax.caretLine)
    }
  }
  if (exc?.traceback) {
    lines.push('')
    lines.push('Traceback:')
    lines.push(exc.traceback.trimEnd())
  }
  return lines.join('\n')
}

interface ParsedSseEvent {
  id: string | null
  event: string
  data: string
}

function parseSseBlock(block: string): ParsedSseEvent | null {
  const lines = block.split(/\r?\n/)
  let id: string | null = null
  let event = 'message'
  const dataLines: string[] = []

  for (const line of lines) {
    if (line.length === 0 || line.startsWith(':')) continue
    const sep = line.indexOf(':')
    const field = sep === -1 ? line : line.slice(0, sep)
    let value = sep === -1 ? '' : line.slice(sep + 1)
    if (value.startsWith(' ')) value = value.slice(1)
    if (field === 'id') id = value
    else if (field === 'event') event = value
    else if (field === 'data') dataLines.push(value)
  }

  if (dataLines.length === 0) return null
  return { id, event, data: dataLines.join('\n') }
}

export interface UiLogInput {
  level?: LogLevel
  source?: string
  stage?: string | null
  jobId?: string | null
  message: string
  code?: string | null
  traceback?: string | null
}

export interface UseLiveTerminalLogsResult {
  entries: TerminalLogEntry[]
  connectionState: LogConnectionState
  errorCount: number
  syntaxErrorCount: number
  latestCriticalEntry: TerminalLogEntry | null
  pushUiLog: (input: UiLogInput) => void
  clearAllLogs: () => Promise<void>
}

export function useLiveTerminalLogs(
  connection: LogStreamConnection | null,
): UseLiveTerminalLogsResult {
  const [entries, setEntries] = useState<TerminalLogEntry[]>([])
  const [tauriActive, setTauriActive] = useState(false)
  const [backendMode, setBackendMode] = useState<'none' | 'sse' | 'polling'>('none')

  const tokenRef = useRef<string | null>(connection?.token ?? null)
  tokenRef.current = connection?.token ?? null
  const lastBackendSeqRef = useRef<number>(0)
  const uiSeqRef = useRef<number>(0)
  const tracebackTrackerRef = useRef<StderrTracebackTracker>(new StderrTracebackTracker())
  const pendingTauriRef = useRef<TerminalLogEntry[]>([])
  const tauriFlushTimerRef = useRef<number | null>(null)

  const appendEntries = useCallback((incoming: TerminalLogEntry[]) => {
    if (incoming.length === 0) return
    setEntries((current) => mergeTerminalEntries(current, incoming, MAX_TERMINAL_LOGS))
  }, [])

  const flushPendingTauri = useCallback(() => {
    tauriFlushTimerRef.current = null
    const batch = pendingTauriRef.current
    if (batch.length === 0) return
    pendingTauriRef.current = []
    appendEntries(batch)
  }, [appendEntries])

  const queueTauriEntries = useCallback((incoming: TerminalLogEntry[]) => {
    if (incoming.length === 0) return
    pendingTauriRef.current.push(...incoming)
    if (tauriFlushTimerRef.current === null) {
      tauriFlushTimerRef.current = window.setTimeout(flushPendingTauri, TAURI_LIVE_FLUSH_MS)
    }
  }, [flushPendingTauri])

  // Unmount cancels the pending flush; the dropped lines belong to a component that no longer renders.
  useEffect(() => () => {
    if (tauriFlushTimerRef.current !== null) window.clearTimeout(tauriFlushTimerRef.current)
    tauriFlushTimerRef.current = null
    pendingTauriRef.current = []
  }, [])

  // Stream A: Tauri process stdout/stderr stream (works even when nirmal-core fails before FastAPI binds)
  useEffect(() => {
    if (!isTauri()) {
      setTauriActive(false)
      return
    }
    let active = true
    let unlisten: UnlistenFn | null = null
    const bufferedEvents: CoreLogEntry[] = []
    let tailLoaded = false

    const normalizeTauri = (rawList: CoreLogEntry[]) => rawList.map((raw) =>
      tracebackTrackerRef.current.ingest(raw, tokenRef.current),
    )
    const processTauriBatch = (rawList: CoreLogEntry[]) => appendEntries(normalizeTauri(rawList))

    const start = async () => {
      try {
        unlisten = await listen<CoreLogEntry>('core-log', (event) => {
          if (!active || !event.payload) return
          if (!tailLoaded) {
            bufferEarlyLogEvent(bufferedEvents, event.payload)
            return
          }
          queueTauriEntries(normalizeTauri([event.payload]))
        })
        if (!active) {
          unlisten()
          unlisten = null
          return
        }
        setTauriActive(true)
        const tail = await invoke<CoreLogTailResponse>('get_core_log_tail', {
          limit: 500,
        })
        if (!active) return
        tailLoaded = true
        const combined = [...(tail?.entries ?? [])]
        const maxTailSeq = combined.reduce((acc, item) => Math.max(acc, item.seq), 0)
        for (const buffered of bufferedEvents) {
          if (buffered.seq > maxTailSeq) combined.push(buffered)
        }
        bufferedEvents.length = 0
        if (combined.length > 0) {
          processTauriBatch(combined)
        }
      } catch {
        // Without a tail the live stream must still flow: stop buffering and replay what was held back.
        tailLoaded = true
        const held = bufferedEvents.splice(0, bufferedEvents.length)
        if (active) {
          if (held.length > 0) processTauriBatch(held)
          setTauriActive(false)
        }
      }
    }

    void start()

    return () => {
      active = false
      if (unlisten) {
        unlisten()
        unlisten = null
      }
    }
  }, [appendEntries, queueTauriEntries])

  // Stream B: Backend structured HTTP/SSE stream with polling fallback & exponential backoff
  useEffect(() => {
    if (!connection) {
      setBackendMode('none')
      return
    }

    // Backend ids are `backend:${seq}` and a restarted Core resets seq to 0, so lines from the previous session
    // must go before the new session's lines arrive; Tauri lines are kept as they are.
    setEntries((cur) => (cur.some((entry) => entry.origin === 'backend')
      ? cur.filter((entry) => entry.origin !== 'backend')
      : cur))

    let cancelled = false
    let backoffMs = INITIAL_SSE_BACKOFF_MS
    let activeAbort: AbortController | null = null
    let pollTimer: number | null = null
    let retryTimer: number | null = null
    lastBackendSeqRef.current = 0

    const stopPolling = () => {
      if (pollTimer !== null) {
        window.clearInterval(pollTimer)
        pollTimer = null
      }
    }

    const fetchPollPage = async () => {
      if (cancelled) return
      try {
        const url = `${connection.baseUrl}/api/v1/logs?after_seq=${lastBackendSeqRef.current}&limit=200`
        const res = await fetch(url, {
          headers: {
            Accept: 'application/json',
            Authorization: `Bearer ${connection.token}`,
          },
        })
        if (cancelled) return
        if (!res.ok) {
          if (res.status === 401 || res.status === 403) {
            setBackendMode('none')
            stopPolling()
          }
          return
        }
        setBackendMode((prev) => (prev === 'sse' ? 'sse' : 'polling'))
        const payload = await res.json().catch(() => null) as unknown
        if (cancelled || !isRecord(payload) || !Array.isArray(payload.entries)) return
        const parsed: TerminalLogEntry[] = []
        for (const raw of payload.entries) {
          const item = normalizeBackendLogEntry(raw, connection.token)
          if (item) {
            if (item.seq > lastBackendSeqRef.current) {
              lastBackendSeqRef.current = item.seq
            }
            parsed.push(item)
          }
        }
        appendEntries(parsed)
      } catch {
        // Keep retrying on next interval until SSE reconnects
      }
    }

    const startPollingFallback = () => {
      if (cancelled || pollTimer !== null) return
      void fetchPollPage()
      pollTimer = window.setInterval(() => {
        void fetchPollPage()
      }, POLL_INTERVAL_MS)
    }

    const scheduleReconnect = () => {
      if (cancelled) return
      const delay = backoffMs
      backoffMs = Math.min(backoffMs * 2, MAX_SSE_BACKOFF_MS)
      retryTimer = window.setTimeout(() => {
        retryTimer = null
        void connectSse()
      }, delay)
    }

    const connectSse = async () => {
      if (cancelled) return
      activeAbort?.abort()
      const controller = new AbortController()
      activeAbort = controller

      try {
        const url = `${connection.baseUrl}/api/v1/logs/stream?after_seq=${lastBackendSeqRef.current}`
        const response = await fetch(url, {
          headers: {
            Accept: 'text/event-stream',
            Authorization: `Bearer ${connection.token}`,
          },
          signal: controller.signal,
        })

        if (cancelled) return
        if (response.status === 401 || response.status === 403) {
          setBackendMode('none')
          return
        }
        if (!response.ok || !response.body) {
          setBackendMode('none')
          startPollingFallback()
          scheduleReconnect()
          return
        }

        stopPolling()
        backoffMs = INITIAL_SSE_BACKOFF_MS
        setBackendMode('sse')

        const reader = response.body.getReader()
        const decoder = new TextDecoder('utf-8')
        let buffer = ''

        while (!cancelled) {
          const { done, value } = await reader.read()
          if (done || cancelled) break
          if (!value) continue
          buffer += decoder.decode(value, { stream: true })
          const blocks = buffer.split(/\r?\n\r?\n/)
          buffer = blocks.pop() ?? ''

          const batch: TerminalLogEntry[] = []
          for (const block of blocks) {
            const parsedEvent = parseSseBlock(block)
            if (!parsedEvent) continue
            if (parsedEvent.event !== 'log' && parsedEvent.event !== 'message') continue
            try {
              const rawJson = JSON.parse(parsedEvent.data) as unknown
              const normalized = normalizeBackendLogEntry(rawJson, connection.token)
              if (normalized) {
                if (normalized.seq > lastBackendSeqRef.current) {
                  lastBackendSeqRef.current = normalized.seq
                }
                batch.push(normalized)
              }
            } catch {
              // Ignore malformed SSE JSON payload
            }
          }
          if (batch.length > 0) {
            appendEntries(batch)
          }
        }

        if (!cancelled) {
          setBackendMode('none')
          startPollingFallback()
          scheduleReconnect()
        }
      } catch (error) {
        if (cancelled || (error instanceof Error && error.name === 'AbortError')) return
        setBackendMode('none')
        startPollingFallback()
        scheduleReconnect()
      }
    }

    void connectSse()

    return () => {
      cancelled = true
      activeAbort?.abort()
      stopPolling()
      if (retryTimer !== null) {
        window.clearTimeout(retryTimer)
      }
    }
  }, [appendEntries, connection])

  const pushUiLog = useCallback((input: UiLogInput) => {
    const seq = ++uiSeqRef.current
    const tsMs = Date.now()
    const cleanMessage = redactSensitiveText(input.message, tokenRef.current)
    const cleanTraceback = input.traceback ? redactSensitiveText(input.traceback, tokenRef.current) : null
    const isSyntaxError = SYNTAX_ERROR_LINE_PATTERN.test(cleanMessage)
      || Boolean(cleanTraceback && SYNTAX_ERROR_LINE_PATTERN.test(cleanTraceback))
    const level: LogLevel = isSyntaxError ? 'error' : (input.level ?? 'error')
    const entry: TerminalLogEntry = {
      id: `ui:${seq}`,
      seq,
      origin: 'ui',
      tsMs,
      timestampIso: new Date(tsMs).toISOString(),
      level,
      source: input.source ?? 'studio',
      category: 'ui',
      stage: input.stage ?? null,
      jobId: input.jobId ?? null,
      message: input.code ? `[${input.code}] ${cleanMessage}` : cleanMessage,
      isSyntaxError,
      exception: cleanTraceback
        ? {
            type: input.code ?? 'StudioError',
            message: cleanMessage,
            traceback: cleanTraceback,
            isSyntaxError,
            syntaxError: null,
          }
        : null,
    }
    appendEntries([entry])
  }, [appendEntries])

  const clearAllLogs = useCallback(async () => {
    tracebackTrackerRef.current.reset()
    let backendNextSeq: number | null = null
    try {
      // Clearing last: SSE/Tauri lines that arrive during the round trip are also pre-clear and must not survive.
      const [, nextSeq] = await Promise.all([
        clearCoreLogs(),
        clearBackendLogs(connection),
      ])
      backendNextSeq = nextSeq
    } finally {
      pendingTauriRef.current = []
      setEntries([])
      if (backendNextSeq !== null && backendNextSeq > lastBackendSeqRef.current) {
        lastBackendSeqRef.current = backendNextSeq - 1
      }
    }
  }, [connection])

  const connectionState: LogConnectionState = backendMode === 'sse'
    ? 'core_stream'
    : backendMode === 'polling'
      ? 'core_polling'
      : tauriActive
        ? 'process_stderr'
        : 'offline'

  const { errorCount, syntaxErrorCount, latestCriticalEntry } = useMemo(() => {
    let errors = 0
    let syntaxErrors = 0
    let latestSyntax: TerminalLogEntry | null = null
    let latestTraceback: TerminalLogEntry | null = null

    for (const entry of entries) {
      if (entry.level === 'error' || entry.isSyntaxError || Boolean(entry.exception)) {
        errors += 1
      }
      if (entry.isSyntaxError) {
        syntaxErrors += 1
        latestSyntax = entry
      } else if (entry.exception && entry.exception.traceback) {
        latestTraceback = entry
      }
    }

    return {
      errorCount: errors,
      syntaxErrorCount: syntaxErrors,
      latestCriticalEntry: latestSyntax ?? latestTraceback,
    }
  }, [entries])

  return {
    entries,
    connectionState,
    errorCount,
    syntaxErrorCount,
    latestCriticalEntry,
    pushUiLog,
    clearAllLogs,
  }
}
