/**
 * Full-canvas Terminal workspace over the live core, worker, FFmpeg and UI log stream. Studio lifts the log
 * hook and passes `terminalState`; rendered alone it opens its own stream, so it still works standalone.
 */
import { memo, useCallback, useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react'
import type { LiveTerminalDrawerProps } from '../contracts/opticalStudioContract'
import { IconTerminal } from '../components/StudioIcons.tsx'
import type { CoreConnection } from '../lib/coreClient'
import {
  formatEntriesForClipboard,
  formatTimestampHms,
  matchesLogSearch,
  useLiveTerminalLogs,
  type TerminalLogEntry,
  type UseLiveTerminalLogsResult,
} from '../lib/logClient'
import {
  CONNECTION_LABELS,
  LEVEL_LABELS,
  ROW_PAGE_SIZE,
  SOURCE_LABELS,
  TERMINAL_CATEGORIES,
  connectionTone,
  countEntriesSince,
  countWarningsAndErrors,
  exportFileName,
  formatEventAge,
  formatExportLog,
  formatMetaJson,
  hasMetadata,
  limitToReveal,
  logStreamTarget,
  matchesCategory,
  matchesErrorsAndWarnings,
  nextMatchIndex,
  splitHighlight,
  type TerminalCategoryId,
} from '../lib/terminalView'
import { ensureStageStyles } from '../stage/baseStyles'

const FOLLOW_SLACK_PX = 24

export interface LiveTerminalWorkspaceProps extends LiveTerminalDrawerProps {
  /** Log state lifted into Studio. Omit it to let the workspace subscribe to the stream itself. */
  terminalState?: UseLiveTerminalLogsResult
}

interface WorkspaceProps {
  connection: CoreConnection
  onClose: () => void
  log: UseLiveTerminalLogsResult
}

/** Frozen view: the snapshot on screen and the newest entry it had, so "new" lines can be counted. */
interface FrozenView {
  anchorId: string | null
  snapshot: TerminalLogEntry[]
}

/**
 * Closes on Escape. The latest `onClose` is read through a ref, so an inline callback from a parent that
 * re-renders on every log flush does not re-subscribe the window listener each time.
 */
function useEscapeToClose(open: boolean, onClose: () => void): void {
  const closeRef = useRef(onClose)
  useLayoutEffect(() => {
    closeRef.current = onClose
  })
  useEffect(() => {
    if (!open) return undefined
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return
      event.preventDefault()
      closeRef.current()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open])
}

/** Saves text as a file through a transient object URL; the revoke is deferred so the download can start. */
function downloadText(fileName: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = fileName
  document.body.append(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function LastEventAge({ tsMs }: { tsMs: number | null }) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [])
  if (tsMs === null) return <span className="op-term-meta">No events yet</span>
  return <span className="op-term-meta">Last event {formatEventAge(now - tsMs)}</span>
}

interface LogRowProps {
  entry: TerminalLogEntry
  search: string
  active: boolean
  traceOpen: boolean
  jsonOpen: boolean
  onToggle: (key: string) => void
}

/** Memoised so a streaming update re-renders only the rows whose inputs changed. */
const LogRow = memo(function LogRow({ entry, search, active, traceOpen, jsonOpen, onToggle }: LogRowProps) {
  const traceback = entry.exception?.traceback ?? ''
  const json = jsonOpen ? formatMetaJson(entry.meta) : null
  return (
    <div className="op-term-row" data-level={entry.level} data-active={active ? 'true' : undefined}>
      <span className="op-term-time">{formatTimestampHms(entry.tsMs)}</span>
      <span className="op-term-pill" data-level={entry.level}>{LEVEL_LABELS[entry.level]}</span>
      <span className="op-term-pill" data-source={entry.category}>{SOURCE_LABELS[entry.category]}</span>
      <div className="op-term-msg">
        <span>
          {splitHighlight(entry.message, search).map((part, i) => (part.hit
            ? <mark key={i}>{part.text}</mark>
            : <span key={i}>{part.text}</span>))}
        </span>
        {traceOpen && traceback && <pre className="op-term-detail">{traceback}</pre>}
        {json && <pre className="op-term-detail">{json}</pre>}
      </div>
      <div className="op-term-actions">
        {traceback && (
          <button type="button" className="op-term-chip" aria-pressed={traceOpen} onClick={() => onToggle(`${entry.id}:trace`)}>
            {traceOpen ? 'Hide trace' : 'Show trace'}
          </button>
        )}
        {hasMetadata(entry.meta) && (
          <button type="button" className="op-term-chip" aria-pressed={jsonOpen} onClick={() => onToggle(`${entry.id}:json`)}>
            JSON
          </button>
        )}
      </div>
    </div>
  )
})

function TerminalWorkspace({ connection, onClose, log }: WorkspaceProps) {
  const { entries, connectionState, errorCount, clearAllLogs } = log
  const [category, setCategory] = useState<TerminalCategoryId>('all')
  const [errorsOnly, setErrorsOnly] = useState(false)
  const [query, setQuery] = useState('')
  const search = useDeferredValue(query)
  const [frozen, setFrozen] = useState<FrozenView | null>(null)
  const [limit, setLimit] = useState(ROW_PAGE_SIZE)
  /** The active match is kept by entry id: a numeric index would drift onto another line when the cap evicts rows. */
  const [activeId, setActiveId] = useState<string | null>(null)
  const [detail, setDetail] = useState<ReadonlySet<string>>(() => new Set())
  const [status, setStatus] = useState<string | null>(null)
  const body = useRef<HTMLDivElement>(null)
  const follow = useRef(true)

  const source = frozen ? frozen.snapshot : entries
  const matching = useMemo(
    () => source.filter((entry) => matchesCategory(category, entry)
      && (!errorsOnly || matchesErrorsAndWarnings(entry))
      && matchesLogSearch(entry, search)),
    [source, category, errorsOnly, search],
  )
  const rowStart = Math.max(0, matching.length - limit)
  const rows = matching.slice(rowStart)
  const activeIndex = activeId === null ? -1 : matching.findIndex((entry) => entry.id === activeId)
  const current = activeIndex >= 0 ? activeIndex : null
  const warnings = useMemo(() => countWarningsAndErrors(entries).warnings, [entries])
  const newCount = frozen ? countEntriesSince(entries, frozen.anchorId) : 0
  const lastId = entries.length > 0 ? entries[entries.length - 1].id : null
  const lastTs = entries.length > 0 ? entries[entries.length - 1].tsMs : null
  const searching = search.trim().length > 0

  useLayoutEffect(() => {
    if (follow.current && body.current) body.current.scrollTop = body.current.scrollHeight
  }, [matching])

  useEffect(() => {
    if (activeId === null) return
    body.current?.querySelector('[data-active="true"]')?.scrollIntoView({ block: 'center' })
  }, [activeId])

  const step = (direction: 1 | -1) => {
    const next = nextMatchIndex(current, matching.length, direction)
    const target = next === null ? undefined : matching[next]
    if (next === null || target === undefined) return
    follow.current = false
    setActiveId(target.id)
    setLimit((value) => limitToReveal(next, matching.length, value))
  }

  const onSearchKey = (event: ReactKeyboardEvent<HTMLInputElement>) => {
    if (event.key !== 'Enter') return
    event.preventDefault()
    step(event.shiftKey ? -1 : 1)
  }

  const togglePause = () => {
    if (frozen) {
      follow.current = true
      setFrozen(null)
      return
    }
    setFrozen({ anchorId: lastId, snapshot: entries })
  }

  const toggleDetail = useCallback((key: string) => {
    setDetail((previous) => {
      const next = new Set(previous)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      return next
    })
  }, [])

  const copy = () => {
    // Some webviews expose no clipboard API; say so instead of throwing on a missing method.
    if (!navigator.clipboard?.writeText) {
      setStatus('Clipboard is unavailable in this window')
      return
    }
    navigator.clipboard.writeText(formatEntriesForClipboard(matching)).then(
      () => setStatus(`Copied ${matching.length} lines`),
      () => setStatus('Copy failed'),
    )
  }

  const exportLog = () => {
    const now = new Date()
    const fileName = exportFileName(now)
    try {
      downloadText(fileName, formatExportLog(matching, now))
      setStatus(`Exported ${matching.length} lines to ${fileName}`)
    } catch {
      setStatus('Export failed')
    }
  }

  const clear = async () => {
    await clearAllLogs()
    setFrozen(null)
    setActiveId(null)
    setLimit(ROW_PAGE_SIZE)
    setDetail(new Set())
  }

  return (
    <section className="op-terminal-workspace" data-testid="live-terminal-drawer" aria-label="Terminal">
      <header className="op-term-header">
        <span className="op-term-title"><IconTerminal size={16} /><strong>Terminal</strong></span>
        <span className="op-term-pill" data-tone={connectionTone(connectionState)}>{CONNECTION_LABELS[connectionState]}</span>
        <span className="op-term-meta">
          Core <code>{connection.port !== null ? `127.0.0.1:${connection.port}` : 'not running'}</code>
        </span>
        <span className="op-term-meta">{entries.length} lines</span>
        {errorCount > 0 && <span className="op-term-pill" data-level="error">{errorCount} {errorCount === 1 ? 'error' : 'errors'}</span>}
        {warnings > 0 && <span className="op-term-pill" data-level="warn">{warnings} {warnings === 1 ? 'warning' : 'warnings'}</span>}
        {frozen && <span className="op-term-pill" data-tone="degraded">Paused</span>}
        <LastEventAge tsMs={lastTs} />
      </header>

      <div className="op-term-filters">
        <div className="op-term-group" role="group" aria-label="Log category">
          {TERMINAL_CATEGORIES.map(({ id, label }) => (
            <button key={id} type="button" className="op-term-chip" aria-pressed={category === id} onClick={() => setCategory(id)}>
              {label}
            </button>
          ))}
        </div>
        <button type="button" className="op-term-chip" aria-pressed={errorsOnly} onClick={() => setErrorsOnly((value) => !value)}>
          Errors & Warnings
        </button>
        <div className="op-term-search">
          <input
            type="search"
            aria-label="Search logs"
            placeholder="Search logs"
            value={query}
            onChange={(event) => {
              setQuery(event.target.value)
              setActiveId(null)
            }}
            onKeyDown={onSearchKey}
          />
          {searching && (
            <>
              <span className="op-term-count">{(current ?? -1) + 1} / {matching.length} matches</span>
              <button type="button" className="op-term-chip" aria-label="Previous match" disabled={matching.length === 0} onClick={() => step(-1)}>↑</button>
              <button type="button" className="op-term-chip" aria-label="Next match" disabled={matching.length === 0} onClick={() => step(1)}>↓</button>
            </>
          )}
        </div>
        <button type="button" className="op-term-chip" aria-pressed={frozen !== null} onClick={togglePause}>
          {frozen ? `Resume (${newCount} new)` : 'Pause'}
        </button>
        <button type="button" className="op-term-chip" disabled={matching.length === 0} onClick={copy}>Copy All</button>
        <button type="button" className="op-term-chip" disabled={matching.length === 0} onClick={exportLog}>Export .log</button>
        <button type="button" className="op-term-chip" disabled={entries.length === 0} onClick={() => void clear()}>Clear</button>
        <button type="button" className="op-term-chip" onClick={onClose}>Close (Esc)</button>
      </div>
      {status && <p className="op-term-status" role="status">{status}</p>}

      <div className="op-term-head" aria-hidden="true">
        <span>Time</span>
        <span>Level</span>
        <span>Source</span>
        <span>Message</span>
        <span>Details</span>
      </div>
      <div
        ref={body}
        className="op-term-body"
        role="log"
        aria-live="off"
        onScroll={(event) => {
          const node = event.currentTarget
          follow.current = node.scrollHeight - node.scrollTop - node.clientHeight < FOLLOW_SLACK_PX
        }}
      >
        {rowStart > 0 && (
          <div className="op-term-older">
            <span>Showing the newest {rows.length} of {matching.length} lines. Copy & export include all matching lines.</span>
            <button type="button" className="op-term-chip" onClick={() => setLimit((value) => value + ROW_PAGE_SIZE)}>
              Show older
            </button>
          </div>
        )}
        {rows.length === 0 && (
          <p className="op-term-empty">{entries.length === 0 ? 'No log lines yet.' : 'No log lines match these filters.'}</p>
        )}
        {rows.map((entry) => (
          <LogRow
            key={entry.id}
            entry={entry}
            search={search}
            active={entry.id === activeId}
            traceOpen={detail.has(`${entry.id}:trace`)}
            jsonOpen={detail.has(`${entry.id}:json`)}
            onToggle={toggleDetail}
          />
        ))}
      </div>
    </section>
  )
}

/** Opens its own stream; only used when Studio does not lift the log state. */
function StandaloneWorkspace({ connection, onClose }: Omit<WorkspaceProps, 'log'>) {
  const { connected, port, sessionToken } = connection
  const target = useMemo(() => logStreamTarget({ connected, port, sessionToken }), [connected, port, sessionToken])
  const log = useLiveTerminalLogs(target)
  return <TerminalWorkspace connection={connection} onClose={onClose} log={log} />
}

export function LiveTerminalDrawer({ open, terminalState, connection, onClose }: LiveTerminalWorkspaceProps) {
  ensureStageStyles()
  useEscapeToClose(open, onClose)
  if (!open) return null
  return terminalState
    ? <TerminalWorkspace connection={connection} onClose={onClose} log={terminalState} />
    : <StandaloneWorkspace connection={connection} onClose={onClose} />
}

export default LiveTerminalDrawer
