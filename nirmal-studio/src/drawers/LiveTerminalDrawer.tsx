/** Streaming terminal drawer over `useLiveTerminalLogs`. */
import { useDeferredValue, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { LiveTerminalDrawerProps } from '../contracts/opticalStudioContract'
import {
  formatEntriesForClipboard,
  formatTimestampHms,
  matchesLogSearch,
  useLiveTerminalLogs,
  type TerminalLogEntry,
} from '../lib/logClient'
import { ensureStageStyles } from '../stage/baseStyles'

/** The hook retains more; only the newest rows are mounted. */
const MAX_ROWS = 500
const FOLLOW_SLACK_PX = 24

type Category = 'all' | 'core' | 'worker' | 'ffmpeg' | 'ui'

const CATEGORIES: Record<Category, (entry: TerminalLogEntry) => boolean> = {
  all: () => true,
  core: (e) => e.category === 'core',
  worker: (e) => e.category === 'job' || e.category === 'gpu' || e.category === 'stderr',
  ffmpeg: (e) => e.category === 'ffmpeg',
  ui: (e) => e.category === 'ui' || e.origin === 'ui',
}

const STATES = {
  core_stream: 'Live stream',
  core_polling: 'Polling core',
  process_stderr: 'Process output only',
  offline: 'Offline',
} as const

function Terminal({ connection, onClose }: Omit<LiveTerminalDrawerProps, 'open'>) {
  const { connected, port, sessionToken } = connection
  const target = useMemo(
    () => (connected && port && sessionToken ? { baseUrl: `http://127.0.0.1:${port}`, token: sessionToken } : null),
    [connected, port, sessionToken],
  )
  const { entries, connectionState, errorCount, clearAllLogs } = useLiveTerminalLogs(target)
  const [category, setCategory] = useState<Category>('all')
  const [query, setQuery] = useState('')
  const [copyStatus, setCopyStatus] = useState<string | null>(null)
  const search = useDeferredValue(query)
  const body = useRef<HTMLDivElement>(null)
  const follow = useRef(true)

  const matching = useMemo(
    () => entries.filter((e) => CATEGORIES[category](e) && matchesLogSearch(e, search)),
    [entries, category, search],
  )
  const rows = matching.slice(-MAX_ROWS)

  useLayoutEffect(() => {
    if (follow.current && body.current) body.current.scrollTop = body.current.scrollHeight
  }, [matching])

  const copy = () => {
    // Some webviews expose no clipboard API; say so instead of throwing on a missing method.
    if (!navigator.clipboard?.writeText) {
      setCopyStatus('Clipboard is unavailable in this window')
      return
    }
    navigator.clipboard.writeText(formatEntriesForClipboard(matching)).then(
      () => setCopyStatus(`Copied ${matching.length} lines`),
      () => setCopyStatus('Copy failed'),
    )
  }

  return (
    <section className="op-drawer op-terminal-drawer op-glass" data-testid="live-terminal-drawer" aria-label="Terminal">
      <header className="op-row">
        <strong>Terminal</strong>
        <span className="op-muted">{STATES[connectionState]}</span>
        {errorCount > 0 && <span className="op-error">{errorCount} errors</span>}
        <span className="op-grow" />
        {(Object.keys(CATEGORIES) as Category[]).map((id) => (
          <button key={id} type="button" className="op-btn" aria-pressed={category === id} onClick={() => setCategory(id)}>
            {id}
          </button>
        ))}
        <input
          className="op-field"
          type="search"
          placeholder="Search logs"
          aria-label="Search logs"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        <button type="button" className="op-btn" disabled={matching.length === 0} onClick={copy}>Copy</button>
        <button type="button" className="op-btn" disabled={entries.length === 0} onClick={() => void clearAllLogs()}>
          Clear logs
        </button>
        <button type="button" className="op-btn" aria-label="Close terminal" onClick={onClose}>✕</button>
      </header>
      {copyStatus && <span className="op-muted" role="status">{copyStatus}</span>}
      <div
        ref={body}
        className="op-drawer-body"
        role="log"
        aria-live="off"
        onScroll={(event) => {
          const node = event.currentTarget
          follow.current = node.scrollHeight - node.scrollTop - node.clientHeight < FOLLOW_SLACK_PX
        }}
      >
        {matching.length > rows.length && (
          <p className="op-muted">Showing the newest {rows.length} of {matching.length} lines. Copy includes all.</p>
        )}
        {rows.length === 0 && <p className="op-muted">No log lines to show.</p>}
        {rows.map((entry) => (
          <div
            key={entry.id}
            className={`op-log-line ${entry.level === 'error' ? 'op-error' : entry.level === 'warn' ? 'op-warn' : ''}`}
          >
            <span className="op-muted">{formatTimestampHms(entry.tsMs)}</span>
            <span className="op-muted">{entry.category}</span>
            <span>{entry.message}{entry.exception?.traceback ? `\n${entry.exception.traceback}` : ''}</span>
          </div>
        ))}
      </div>
    </section>
  )
}

export function LiveTerminalDrawer({ open, ...props }: LiveTerminalDrawerProps) {
  ensureStageStyles()
  return open ? <Terminal {...props} /> : null
}

export default LiveTerminalDrawer
