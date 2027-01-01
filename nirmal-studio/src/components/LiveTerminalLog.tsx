import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  formatEntriesForClipboard,
  formatSyntaxErrorForFix,
  formatSyntaxLocation,
  formatTimestampHms,
  type LogConnectionState,
  type LogSourceFilter,
  type TerminalLogEntry,
} from '../lib/logClient'

export interface LiveTerminalLogProps {
  entries: TerminalLogEntry[]
  connectionState: LogConnectionState
  errorCount: number
  syntaxErrorCount: number
  latestCriticalEntry: TerminalLogEntry | null
  isOpen: boolean
  onClose: () => void
  onClear: () => void | Promise<void>
  processingActive: boolean
}

const FILTER_TABS: Array<{ id: LogSourceFilter; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'errors', label: 'Errors' },
  { id: 'jobs', label: 'Jobs' },
  { id: 'gpu', label: 'GPU' },
  { id: 'ffmpeg', label: 'FFmpeg' },
  { id: 'core', label: 'Core' },
]

function connectionLabel(state: LogConnectionState): string {
  switch (state) {
    case 'core_stream':
      return 'Core Stream'
    case 'core_polling':
      return 'Core Polling'
    case 'process_stderr':
      return 'Process Stderr'
    case 'offline':
      return 'Offline'
  }
}

function connectionClassSuffix(state: LogConnectionState): string {
  switch (state) {
    case 'core_stream':
      return 'core-stream'
    case 'core_polling':
      return 'polling'
    case 'process_stderr':
      return 'process-stderr'
    case 'offline':
      return 'offline'
  }
}

function levelBadgeLabel(level: TerminalLogEntry['level']): string {
  if (level === 'error') return 'ERR'
  if (level === 'warn') return 'WARN'
  if (level === 'debug') return 'DBG'
  return 'INFO'
}

function sourceTagLabel(entry: TerminalLogEntry): string {
  if (entry.category === 'ffmpeg') return 'FFMPEG'
  if (entry.category === 'gpu') return 'GPU'
  if (entry.category === 'job') return 'JOB'
  if (entry.category === 'stderr') return 'STDERR'
  if (entry.category === 'ui') return 'CLIENT'
  if (entry.source.toLowerCase() === 'stdout') return 'STDOUT'
  if (entry.source.toLowerCase() === 'system') return 'SYS'
  return 'CORE'
}

function matchesSourceFilter(entry: TerminalLogEntry, filter: LogSourceFilter): boolean {
  if (filter === 'all') return true
  if (filter === 'errors') {
    return entry.level === 'error' || entry.isSyntaxError || Boolean(entry.exception)
  }
  if (filter === 'jobs') return entry.category === 'job'
  if (filter === 'gpu') return entry.category === 'gpu'
  if (filter === 'ffmpeg') return entry.category === 'ffmpeg'
  return entry.category === 'core' || entry.category === 'stderr' || entry.category === 'ui'
}

function IconClose({ size = 13 }: { size?: number }) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      focusable="false"
    >
      <path d="M18 6 6 18M6 6l12 12" />
    </svg>
  )
}

export function IconTerminal({ size = 15, className }: { size?: number; className?: string }) {
  return (
    <svg
      aria-hidden="true"
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      focusable="false"
    >
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="m7 9 3 3-3 3M12 15h5" />
    </svg>
  )
}

async function copyText(text: string): Promise<boolean> {
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text)
      return true
    } catch {
      // Fall back to execCommand below
    }
  }
  if (typeof document === 'undefined') return false
  try {
    const area = document.createElement('textarea')
    area.value = text
    area.setAttribute('readonly', '')
    area.style.position = 'fixed'
    area.style.opacity = '0'
    document.body.appendChild(area)
    area.select()
    const ok = document.execCommand('copy')
    document.body.removeChild(area)
    return ok
  } catch {
    return false
  }
}

export function LiveTerminalLog({
  entries,
  connectionState,
  errorCount,
  syntaxErrorCount,
  latestCriticalEntry,
  isOpen,
  onClose,
  onClear,
  processingActive,
}: LiveTerminalLogProps) {
  const [filter, setFilter] = useState<LogSourceFilter>('all')
  const [search, setSearch] = useState('')
  const [autoScroll, setAutoScroll] = useState(true)
  const [isTall, setIsTall] = useState(false)
  const [expandedIds, setExpandedIds] = useState<ReadonlySet<string>>(() => new Set())
  const [dismissedBannerId, setDismissedBannerId] = useState<string | null>(null)
  const [copyFeedback, setCopyFeedback] = useState<'none' | 'all' | 'errors' | 'banner'>('none')

  const viewportRef = useRef<HTMLDivElement | null>(null)
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => () => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
  }, [])

  const errorEntries = useMemo(
    () => entries.filter((entry) => entry.level === 'error' || entry.isSyntaxError || Boolean(entry.exception)),
    [entries],
  )

  const filteredEntries = useMemo(() => {
    const query = search.trim().toLowerCase()
    return entries.filter((entry) => {
      if (!matchesSourceFilter(entry, filter)) return false
      if (!query) return true
      const haystack = [
        entry.message,
        entry.source,
        entry.logger ?? '',
        entry.stage ?? '',
        entry.jobId ?? '',
        entry.exception?.type ?? '',
        entry.exception?.message ?? '',
        entry.exception?.syntaxError?.filename ?? '',
        entry.exception?.traceback ?? '',
      ]
        .join(' ')
        .toLowerCase()
      return haystack.includes(query)
    })
  }, [entries, filter, search])

  const showBanner = Boolean(latestCriticalEntry && latestCriticalEntry.id !== dismissedBannerId)

  useEffect(() => {
    if (!isOpen || !autoScroll) return
    const el = viewportRef.current
    if (!el) return
    el.scrollTop = el.scrollHeight
  }, [autoScroll, filteredEntries.length, isOpen])

  const handleViewportScroll = useCallback(() => {
    const el = viewportRef.current
    if (!el) return
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 36
    if (!nearBottom && autoScroll) {
      setAutoScroll(false)
    } else if (nearBottom && !autoScroll) {
      setAutoScroll(true)
    }
  }, [autoScroll])

  const triggerCopyFeedback = useCallback((kind: 'all' | 'errors' | 'banner') => {
    setCopyFeedback(kind)
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
    copyTimerRef.current = setTimeout(() => setCopyFeedback('none'), 1600)
  }, [])

  const handleCopyAll = useCallback(async () => {
    const text = formatEntriesForClipboard(filteredEntries)
    if (!text) return
    if (await copyText(text)) triggerCopyFeedback('all')
  }, [filteredEntries, triggerCopyFeedback])

  const handleCopyErrors = useCallback(async () => {
    const text = formatEntriesForClipboard(errorEntries)
    if (!text) return
    if (await copyText(text)) triggerCopyFeedback('errors')
  }, [errorEntries, triggerCopyFeedback])

  const handleCopyBanner = useCallback(async () => {
    if (!latestCriticalEntry) return
    const text = formatSyntaxErrorForFix(latestCriticalEntry)
    if (await copyText(text)) triggerCopyFeedback('banner')
  }, [latestCriticalEntry, triggerCopyFeedback])

  const handleClear = useCallback(async () => {
    setExpandedIds(new Set())
    setDismissedBannerId(null)
    await onClear()
  }, [onClear])

  const toggleExpanded = useCallback((id: string) => {
    setExpandedIds((current) => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }, [])

  if (!isOpen) return null

  const connSuffix = connectionClassSuffix(connectionState)
  const bannerLoc = formatSyntaxLocation(latestCriticalEntry?.exception?.syntaxError)

  return (
    <section
      className={`nirmal-terminal-dock${isTall ? ' nirmal-terminal-dock-tall' : ''}`}
      aria-label="Live Terminal log dock"
      data-connection={connectionState}
    >
      <header className="nrm-term-toolbar">
        <div className="nrm-term-title-group">
          <IconTerminal size={14} className="nrm-term-icon" />
          <span className="nrm-term-title">Live Terminal</span>
          <span
            className={`nrm-term-conn nrm-term-conn-${connSuffix}`}
            title={`Log stream source: ${connectionLabel(connectionState)}`}
          >
            <span className={`nrm-term-conn-dot${processingActive ? ' nrm-term-conn-dot-pulse' : ''}`} aria-hidden="true" />
            <span>{connectionLabel(connectionState)}</span>
          </span>
          {errorCount > 0 && (
            <button
              type="button"
              className="nrm-term-badge nrm-term-badge-err"
              onClick={() => setFilter('errors')}
              title="Filter to errors"
            >
              {errorCount} error{errorCount === 1 ? '' : 's'}
            </button>
          )}
          {syntaxErrorCount > 0 && (
            <button
              type="button"
              className="nrm-term-badge nrm-term-badge-syntax"
              onClick={() => setFilter('errors')}
              title="Python syntax error detected"
            >
              Syntax Error ({syntaxErrorCount})
            </button>
          )}
        </div>

        <div className="nrm-term-controls">
          <input
            type="search"
            className="nrm-term-search"
            placeholder="Filter logs…"
            aria-label="Search terminal logs"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
          <button
            type="button"
            className={`nrm-term-btn${autoScroll ? ' nrm-term-btn-active' : ''}`}
            aria-pressed={autoScroll}
            onClick={() => setAutoScroll((prev) => !prev)}
            title="Auto-scroll to latest log line"
          >
            Auto-scroll
          </button>
          <button
            type="button"
            className="nrm-term-btn nrm-term-btn-danger"
            disabled={errorCount === 0}
            onClick={() => void handleCopyErrors()}
            title="Copy formatted errors, syntax locations, and tracebacks"
          >
            {copyFeedback === 'errors' ? 'Copied' : 'Copy Errors'}
          </button>
          <button
            type="button"
            className="nrm-term-btn"
            disabled={filteredEntries.length === 0}
            onClick={() => void handleCopyAll()}
            title="Copy visible log entries"
          >
            {copyFeedback === 'all' ? 'Copied' : 'Copy All'}
          </button>
          <button
            type="button"
            className="nrm-term-btn"
            onClick={() => void handleClear()}
            title="Clear terminal and core log buffers"
          >
            Clear
          </button>
          <button
            type="button"
            className="nrm-term-btn"
            onClick={() => setIsTall((prev) => !prev)}
            title={isTall ? 'Compact terminal height (220px)' : 'Expand terminal height (420px)'}
          >
            {isTall ? 'Compact' : 'Tall'}
          </button>
          <button
            type="button"
            className="nrm-term-btn nrm-term-close"
            onClick={onClose}
            aria-label="Collapse Live Terminal"
            title="Collapse terminal"
          >
            <IconClose size={13} />
          </button>
        </div>
      </header>

      <nav className="nrm-term-filter-bar" aria-label="Log source filters">
        {FILTER_TABS.map((tab) => {
          const active = filter === tab.id
          return (
            <button
              key={tab.id}
              type="button"
              className={`nrm-term-filter-tab${active ? ' nrm-term-filter-tab-active' : ''}`}
              aria-pressed={active}
              onClick={() => setFilter(tab.id)}
            >
              {tab.label}
              {tab.id === 'errors' && errorCount > 0 ? ` (${errorCount})` : ''}
            </button>
          )
        })}
        <span className="nrm-term-count">
          {filteredEntries.length} / {entries.length}
        </span>
      </nav>

      {showBanner && latestCriticalEntry && (
        <div
          className={`nrm-term-syntax-banner${latestCriticalEntry.isSyntaxError ? ' nrm-term-syntax-banner-critical' : ''}`}
          role="alert"
        >
          <div className="nrm-term-syntax-head">
            <div className="nrm-term-syntax-meta">
              <strong className="nrm-term-syntax-type">
                {latestCriticalEntry.exception?.type ?? (latestCriticalEntry.isSyntaxError ? 'SyntaxError' : 'Exception')}
              </strong>
              {bannerLoc && <code className="nrm-term-syntax-loc">{bannerLoc}</code>}
              <span className="nrm-term-syntax-msg">
                {latestCriticalEntry.exception?.syntaxError?.msg
                  ?? latestCriticalEntry.exception?.message
                  ?? latestCriticalEntry.message}
              </span>
            </div>
            <div className="nrm-term-syntax-actions">
              <button
                type="button"
                className="nrm-term-btn nrm-term-btn-danger"
                onClick={() => void handleCopyBanner()}
              >
                {copyFeedback === 'banner' ? 'Copied!' : 'Copy Error for Fix'}
              </button>
              <button
                type="button"
                className="nrm-term-btn nrm-term-close"
                aria-label="Dismiss error banner"
                onClick={() => setDismissedBannerId(latestCriticalEntry.id)}
              >
                <IconClose size={13} />
              </button>
            </div>
          </div>
          {latestCriticalEntry.exception?.syntaxError?.text && (
            <pre className="nrm-term-syntax-snippet">
              <code>{latestCriticalEntry.exception.syntaxError.text.replace(/\r?\n$/, '')}</code>
              {latestCriticalEntry.exception.syntaxError.caretLine && (
                <code className="nrm-term-syntax-caret">{`\n${latestCriticalEntry.exception.syntaxError.caretLine}`}</code>
              )}
            </pre>
          )}
        </div>
      )}

      <div
        ref={viewportRef}
        className="nrm-term-viewport"
        role="log"
        aria-live="polite"
        onScroll={handleViewportScroll}
      >
        {filteredEntries.length === 0 ? (
          <div className="nrm-term-empty">
            {entries.length === 0
              ? 'Waiting for background activity. Start a scan or upscale job to watch live pipeline, GPU, and FFmpeg logs here.'
              : 'No log lines match the active filter or search query.'}
          </div>
        ) : (
          filteredEntries.map((entry) => {
            const hasExc = Boolean(entry.exception?.traceback || entry.exception?.syntaxError?.text)
            const isExpanded = expandedIds.has(entry.id) || (entry.isSyntaxError && !expandedIds.has(`hide:${entry.id}`))
            const srcClass = entry.category === 'job'
              ? 'jobs'
              : entry.category === 'gpu'
                ? 'gpu'
                : entry.category === 'ffmpeg'
                  ? 'ffmpeg'
                  : 'core'
            const handleRowToggle = () => {
              if (!hasExc) return
              if (entry.isSyntaxError) toggleExpanded(`hide:${entry.id}`)
              else toggleExpanded(entry.id)
            }
            return (
              <div
                key={entry.id}
                className={`nrm-term-row nrm-term-row-${entry.level}${entry.isSyntaxError ? ' nrm-term-row-syntax' : ''}`}
              >
                <div className="nrm-term-row-main">
                  <span className="nrm-term-ts">{formatTimestampHms(entry.tsMs)}</span>
                  <span className={`nrm-term-lvl nrm-term-lvl-${entry.level}`}>{levelBadgeLabel(entry.level)}</span>
                  <span className={`nrm-term-src nrm-term-src-${srcClass}`}>{sourceTagLabel(entry)}</span>
                  {entry.stage && <span className="nrm-term-chip">{entry.stage}</span>}
                  {entry.jobId && <span className="nrm-term-chip" title={entry.jobId}>#{entry.jobId.slice(0, 8)}</span>}
                  <span className="nrm-term-msg">{entry.message}</span>
                  {hasExc && (
                    <button
                      type="button"
                      className="nrm-term-exc-toggle"
                      aria-expanded={isExpanded}
                      onClick={handleRowToggle}
                    >
                      {isExpanded ? 'Hide trace' : 'Show trace'}
                    </button>
                  )}
                </div>
                {hasExc && isExpanded && entry.exception && (
                  <div className="nrm-term-exc-box">
                    {entry.exception.syntaxError?.text && (
                      <pre className="nrm-term-syntax-snippet">
                        <code>{entry.exception.syntaxError.text.replace(/\r?\n$/, '')}</code>
                        {entry.exception.syntaxError.caretLine && (
                          <code className="nrm-term-syntax-caret">{`\n${entry.exception.syntaxError.caretLine}`}</code>
                        )}
                      </pre>
                    )}
                    {entry.exception.traceback && (
                      <pre className="nrm-term-traceback">{entry.exception.traceback.trimEnd()}</pre>
                    )}
                  </div>
                )}
              </div>
            )
          })
        )}
      </div>
    </section>
  )
}
