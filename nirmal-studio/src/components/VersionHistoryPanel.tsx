import {
  mergeReleaseHistoryWithRemote,
  parseReleaseNotesPoints,
  type ReleaseHistoryEntry,
  type ReleaseRelation,
  type ResolvedReleaseEntry,
} from '../lib/releaseHistory'

export interface VersionHistoryPanelProps {
  currentVersion: string
  targetVersion?: string | null
  remoteNotes?: string | null
  remotePublishedAt?: string | null
  /** When true, opens the full history accordion by default (useful inside Preferences). */
  showAllByDefault?: boolean
  /** Optional custom history list for deterministic tests. */
  history?: readonly ReleaseHistoryEntry[]
}

const RELATION_LABELS: Record<ReleaseRelation, string> = {
  latest_update: 'Latest Update',
  installed: 'Installed',
  newer: 'Newer',
  earlier: 'Earlier',
}

const HISTORY_STYLES = `
.op-vh { display: grid; gap: 10px; margin-top: 6px; font-size: 0.78rem; color: var(--op-ink); }
.op-vh-compare { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 8px 10px; border: 1px solid var(--op-border-subtle); border-radius: 10px; background: var(--op-well); font-family: var(--op-font-mono); font-size: 0.74rem; }
.op-vh-arrow { color: var(--op-accent); font-weight: 700; }
.op-vh-card { display: grid; gap: 8px; padding: 10px 12px; border: 1px solid var(--op-border-subtle); border-radius: 12px; background: var(--op-well); }
.op-vh-card[data-relation='latest_update'] { border-color: color-mix(in srgb, var(--op-accent) 55%, var(--op-border-subtle)); }
.op-vh-card[data-relation='installed'] { border-color: color-mix(in srgb, var(--op-success) 45%, var(--op-border-subtle)); }
.op-vh-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; }
.op-vh-ver { display: inline-flex; align-items: center; gap: 6px; font-weight: 700; }
.op-vh-badge { padding: 1px 7px; border-radius: 999px; font-family: var(--op-font-mono); font-size: 0.68rem; font-weight: 700; border: 1px solid var(--op-border-subtle); color: var(--op-ink-muted); }
.op-vh-badge[data-relation='latest_update'] { color: var(--op-accent); border-color: color-mix(in srgb, var(--op-accent) 50%, transparent); }
.op-vh-badge[data-relation='installed'] { color: var(--op-success); border-color: color-mix(in srgb, var(--op-success) 50%, transparent); }
.op-vh-date { color: var(--op-ink-muted); font-family: var(--op-font-mono); font-size: 0.7rem; }
.op-vh-summary { margin: 0; color: var(--op-ink-muted); line-height: 1.4; }
.op-vh-section-title { margin: 2px 0 0; font-size: 0.71rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; color: var(--op-ink-muted); }
.op-vh-list { margin: 0; padding-left: 18px; display: grid; gap: 4px; line-height: 1.42; }
.op-vh-older { display: grid; gap: 6px; max-height: 300px; overflow: auto; padding-right: 2px; }
.op-vh-details { border: 1px solid var(--op-border-subtle); border-radius: 10px; background: var(--op-well); padding: 7px 10px; }
.op-vh-details > summary { cursor: pointer; list-style: none; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; font-weight: 600; }
.op-vh-details > summary::-webkit-details-marker { display: none; }
.op-vh-details-body { display: grid; gap: 6px; margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--op-border-subtle); }
`

function ReleasePoints({ entry, extraRemotePoints }: { entry: ResolvedReleaseEntry; extraRemotePoints?: string[] }) {
  const improvements = entry.improvements.length > 0 ? entry.improvements : (extraRemotePoints ?? [])
  return (
    <>
      <p className="op-vh-summary">{entry.summary}</p>
      {improvements.length > 0 && (
        <>
          <div className="op-vh-section-title">Improvements &amp; New Features</div>
          <ul className="op-vh-list">
            {improvements.map((point, index) => <li key={`imp-${index}`}>{point}</li>)}
          </ul>
        </>
      )}
      {entry.bugFixes.length > 0 && (
        <>
          <div className="op-vh-section-title">Bugs Found &amp; Fixed</div>
          <ul className="op-vh-list">
            {entry.bugFixes.map((point, index) => <li key={`fix-${index}`}>{point}</li>)}
          </ul>
        </>
      )}
    </>
  )
}

export function VersionHistoryPanel({
  currentVersion,
  targetVersion = null,
  remoteNotes = null,
  remotePublishedAt = null,
  showAllByDefault = false,
  history,
}: VersionHistoryPanelProps) {
  const entries = mergeReleaseHistoryWithRemote({
    currentVersion,
    targetVersion,
    remoteNotes,
    remotePublishedAt,
    history,
  })
  const featured = entries[0] ?? null
  const older = entries.slice(1)
  const remotePoints = parseReleaseNotesPoints(remoteNotes)
  const hasUpdate = Boolean(targetVersion && targetVersion.trim() !== currentVersion.trim())

  return (
    <div className="op-vh" data-testid="version-history-panel">
      <style>{HISTORY_STYLES}</style>
      <div className="op-vh-compare">
        <span>Installed: <strong>v{currentVersion}</strong></span>
        {hasUpdate && targetVersion ? (
          <>
            <span className="op-vh-arrow" aria-hidden="true">→</span>
            <span>New update: <strong>v{targetVersion}</strong></span>
          </>
        ) : (
          <span className="op-vh-date">All {entries.length} releases documented</span>
        )}
      </div>

      {featured && (
        <article className="op-vh-card" data-relation={featured.relation}>
          <div className="op-vh-head">
            <span className="op-vh-ver">
              <span>v{featured.version} — {featured.title}</span>
              <span className="op-vh-badge" data-relation={featured.relation}>
                {RELATION_LABELS[featured.relation]}
              </span>
            </span>
            {featured.date ? <span className="op-vh-date">{featured.date}</span> : null}
          </div>
          <ReleasePoints
            entry={featured}
            extraRemotePoints={featured.relation === 'latest_update' ? remotePoints : undefined}
          />
        </article>
      )}

      {older.length > 0 && (
        <details className="op-vh-details" open={showAllByDefault}>
          <summary>
            <span>All Previous Versions ({older.length} releases: v{older[0]!.version} → v{older[older.length - 1]!.version})</span>
            <span className="op-vh-date">Click to expand</span>
          </summary>
          <div className="op-vh-details-body">
            <div className="op-vh-older">
              {older.map((entry) => (
                <details
                  key={entry.version}
                  className="op-vh-details"
                  open={entry.relation === 'installed'}
                >
                  <summary>
                    <span className="op-vh-ver">
                      <span>v{entry.version} — {entry.title}</span>
                      <span className="op-vh-badge" data-relation={entry.relation}>
                        {RELATION_LABELS[entry.relation]}
                      </span>
                    </span>
                    {entry.date ? <span className="op-vh-date">{entry.date}</span> : null}
                  </summary>
                  <div className="op-vh-details-body">
                    <ReleasePoints entry={entry} />
                  </div>
                </details>
              ))}
            </div>
          </div>
        </details>
      )}
    </div>
  )
}

export default VersionHistoryPanel
