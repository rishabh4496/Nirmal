import { useEffect, useId, useRef, useState } from 'react'

/** The download_state snapshot returned by the existing Model Hub API. */
export interface InstallerModelDownloadSnapshot {
  state?: string | null
  bytes_done?: number | null
  bytes_total?: number | null
  percent?: number | null
  reason_code?: string | null
  reason?: string | null
  started_at?: string | null
  finished_at?: string | null
}

/** A selected model plus its current Model Hub download snapshot. */
export interface InstallerModelProgressItem {
  modelId: string
  label: string
  sizeLabel?: string | null
  sizeBytes?: number | null
  download: InstallerModelDownloadSnapshot
}

export interface InstallerModelProgressProps {
  models: InstallerModelProgressItem[]
  onCancel?: (modelId: string) => void | Promise<void>
  onRetry?: (modelId: string) => void | Promise<void>
}

export interface InstallerModelProgressMetrics {
  state: string
  percent: number | null
  bytesDone: number | null
  bytesTotal: number | null
}

export interface InstallerProgressSummary {
  modelCount: number
  activeCount: number
  completedCount: number
  bytesDone: number | null
  bytesTotal: number | null
  percent: number | null
  transferRateBytesPerSecond: number | null
  etaSeconds: number | null
}

const ACTIVE_STATES = new Set(['downloading', 'verifying'])
const RATE_STALE_AFTER_MS = 5_000

function modelState(model: InstallerModelProgressItem): string {
  return model.download.state?.trim().toLowerCase() || 'initializing'
}

function validNonNegativeBytes(value: number | null | undefined): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null
}

function validPositiveBytes(value: number | null | undefined): number | null {
  const bytes = validNonNegativeBytes(value)
  return bytes !== null && bytes > 0 ? bytes : null
}

export function getInstallerModelProgressMetrics(
  model: InstallerModelProgressItem,
): InstallerModelProgressMetrics {
  const state = modelState(model)
  const reportedTotal = validPositiveBytes(model.download.bytes_total)
  const reportedDone = validNonNegativeBytes(model.download.bytes_done)
  const bytesDone = state === 'completed' && reportedTotal !== null
    ? reportedTotal
    : reportedDone
  const percent = state === 'completed'
    ? 100
    : reportedTotal !== null && reportedDone !== null
      ? Math.min(100, Math.max(0, (reportedDone / reportedTotal) * 100))
      : null

  return { state, percent, bytesDone, bytesTotal: reportedTotal }
}

export function calculateDownloadEtaSeconds(
  bytesTotal: number | null,
  bytesDone: number | null,
  bytesPerSecond: number | null,
): number | null {
  if (
    bytesTotal === null
    || bytesDone === null
    || bytesPerSecond === null
    || !Number.isFinite(bytesTotal)
    || !Number.isFinite(bytesDone)
    || !Number.isFinite(bytesPerSecond)
    || bytesTotal <= 0
    || bytesDone < 0
    || bytesPerSecond <= 0
  ) {
    return null
  }
  return Math.ceil(Math.max(0, bytesTotal - bytesDone) / bytesPerSecond)
}

export function formatInstallerEta(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—'
  if (seconds < 60) return '<1 min'
  const totalMinutes = Math.ceil(seconds / 60)
  const hours = Math.floor(totalMinutes / 60)
  const minutes = totalMinutes % 60
  if (hours === 0) return `${totalMinutes} min`
  return minutes === 0 ? `${hours} hr` : `${hours} hr ${minutes} min`
}

export function formatInstallerBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return 'Unknown'
  if (bytes < 1024) return `${Math.round(bytes)} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let value = bytes / 1024
  let unitIndex = 0
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024
    unitIndex += 1
  }
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[unitIndex]}`
}

export function formatInstallerTransferRate(bytesPerSecond: number): string {
  return `${formatInstallerBytes(bytesPerSecond)}/s`
}

interface RateSample {
  bytesDone: number
  sampledAtMs: number
  lastProgressAtMs: number
  bytesPerSecond: number | null
}

/** Samples rates using caller-provided monotonic timestamps, which keeps it testable. */
export class InstallerDownloadRateTracker {
  private samples = new Map<string, RateSample>()

  sample(
    models: InstallerModelProgressItem[],
    nowMs: number,
    staleAfterMs = RATE_STALE_AFTER_MS,
  ): ReadonlyMap<string, number | null> {
    const nextSamples = new Map<string, RateSample>()
    const rates = new Map<string, number | null>()

    for (const model of models) {
      if (modelState(model) !== 'downloading') continue
      const bytesDone = validNonNegativeBytes(model.download.bytes_done)
      if (bytesDone === null || !Number.isFinite(nowMs)) {
        rates.set(model.modelId, null)
        continue
      }

      const previous = this.samples.get(model.modelId)
      if (
        previous === undefined
        || nowMs <= previous.sampledAtMs
        || bytesDone < previous.bytesDone
      ) {
        nextSamples.set(model.modelId, {
          bytesDone,
          sampledAtMs: nowMs,
          lastProgressAtMs: nowMs,
          bytesPerSecond: null,
        })
        rates.set(model.modelId, null)
        continue
      }

      const elapsedSeconds = (nowMs - previous.sampledAtMs) / 1_000
      const hasAdvanced = bytesDone > previous.bytesDone && elapsedSeconds > 0
      const lastProgressAtMs = hasAdvanced ? nowMs : previous.lastProgressAtMs
      const bytesPerSecond = hasAdvanced
        ? (bytesDone - previous.bytesDone) / elapsedSeconds
        : nowMs - lastProgressAtMs >= staleAfterMs
          ? null
          : previous.bytesPerSecond

      nextSamples.set(model.modelId, {
        bytesDone,
        sampledAtMs: nowMs,
        lastProgressAtMs,
        bytesPerSecond,
      })
      rates.set(model.modelId, bytesPerSecond)
    }

    this.samples = nextSamples
    return rates
  }
}

export function summarizeInstallerProgress(
  models: InstallerModelProgressItem[],
  rates: ReadonlyMap<string, number | null> = new Map(),
): InstallerProgressSummary {
  const metrics = models.map(getInstallerModelProgressMetrics)
  const activeCount = metrics.filter(({ state }) => ACTIVE_STATES.has(state)).length
  const completedCount = metrics.filter(({ state }) => state === 'completed').length
  const everyBytesDoneKnown = metrics.every(({ bytesDone }) => bytesDone !== null)
  const everyTotalKnown = metrics.every(({ bytesTotal }) => bytesTotal !== null)
  const bytesDone = everyBytesDoneKnown
    ? metrics.reduce((sum, item) => sum + (item.bytesDone ?? 0), 0)
    : null
  const bytesTotal = everyTotalKnown
    ? metrics.reduce((sum, item) => sum + (item.bytesTotal ?? 0), 0)
    : null
  const percent =
    models.length > 0
    && bytesDone !== null
    && bytesTotal !== null
    && bytesTotal > 0
      ? Math.min(100, Math.max(0, (bytesDone / bytesTotal) * 100))
      : null

  const downloading = models.filter((model) => modelState(model) === 'downloading')
  const currentRates = downloading.map((model) => rates.get(model.modelId) ?? null)
  const transferRateBytesPerSecond = currentRates.length > 0
    && currentRates.every((rate): rate is number => rate !== null && rate > 0)
    ? currentRates.reduce((sum, rate) => sum + rate, 0)
    : null
  const etaSeconds =
    transferRateBytesPerSecond !== null && bytesDone !== null && bytesTotal !== null
      ? calculateDownloadEtaSeconds(bytesTotal, bytesDone, transferRateBytesPerSecond)
      : null

  return {
    modelCount: models.length,
    activeCount,
    completedCount,
    bytesDone,
    bytesTotal,
    percent,
    transferRateBytesPerSecond,
    etaSeconds,
  }
}

function statusLabel(state: string): string {
  switch (state) {
    case 'idle':
      return 'Waiting to start'
    case 'queued':
      return 'Queued'
    case 'initializing':
    case 'preparing':
      return 'Preparing download…'
    case 'downloading':
      return 'Downloading'
    case 'verifying':
      return 'Verifying SHA-256'
    case 'completed':
      return 'Installed and verified'
    case 'failed':
      return 'Download failed'
    case 'cancelled':
      return 'Cancelled'
    default:
      return state.replace(/[_-]+/g, ' ').replace(/^./, (first) => first.toUpperCase())
  }
}

function byteSummary(metrics: InstallerModelProgressMetrics): string {
  if (metrics.bytesDone === null) return 'Transfer bytes not reported'
  const done = formatInstallerBytes(metrics.bytesDone)
  return metrics.bytesTotal === null
    ? `${done} transferred · total not reported`
    : `${done} / ${formatInstallerBytes(metrics.bytesTotal)} transferred`
}

function modelSize(model: InstallerModelProgressItem): string | null {
  if (model.sizeLabel?.trim()) return model.sizeLabel.trim()
  const bytes = validPositiveBytes(model.sizeBytes)
  return bytes === null ? null : formatInstallerBytes(bytes)
}

function speedLabel(state: string, rate: number | null | undefined): string {
  if (state === 'verifying') return 'Speed: paused during verification'
  if (state !== 'downloading') return 'Speed: —'
  return rate !== null && rate !== undefined
    ? `Speed: ${formatInstallerTransferRate(rate)}`
    : 'Speed: waiting for transfer sample'
}

function etaLabel(state: string, seconds: number | null): string {
  if (state === 'verifying') return 'ETA: unavailable during verification'
  if (state === 'downloading') {
    return seconds === null ? 'ETA: calculating' : `ETA: ${formatInstallerEta(seconds)}`
  }
  return 'ETA: —'
}

const styles = `
.installer-model-progress {
  --imp-panel: var(--m3-surface-container, #202428);
  --imp-raised: var(--m3-surface-container-high, #292E33);
  --imp-text: var(--m3-on-surface, #F2F4F6);
  --imp-muted: var(--m3-on-surface-variant, #A8B0B8);
  --imp-line: var(--m3-outline, #3B4249);
  --imp-accent: var(--m3-primary, #79BFFF);
  --imp-success: var(--m3-success, #56C596);
  --imp-warning: var(--m3-warning, #E6B45E);
  --imp-danger: var(--m3-danger, #F47D7D);
  display: grid;
  gap: 14px;
  padding: 18px;
  color: var(--imp-text);
  background: var(--imp-panel);
  border: 1px solid var(--imp-line);
  border-radius: 8px;
  font: inherit;
}
.installer-model-progress__header,
.installer-model-progress__item-head,
.installer-model-progress__stats,
.installer-model-progress__actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.installer-model-progress__header h2,
.installer-model-progress__item h3 {
  margin: 0;
  font-size: 14px;
  font-weight: 650;
}
.installer-model-progress__count,
.installer-model-progress__size,
.installer-model-progress__stats,
.installer-model-progress__summary-grid,
.installer-model-progress__empty {
  color: var(--imp-muted);
  font-size: 12px;
}
.installer-model-progress__summary,
.installer-model-progress__item {
  display: grid;
  gap: 9px;
  padding: 13px;
  background: var(--imp-raised);
  border: 1px solid var(--imp-line);
  border-radius: 6px;
}
.installer-model-progress__summary-label,
.installer-model-progress__status {
  font-size: 12px;
  font-weight: 650;
}
.installer-model-progress__summary-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 5px 18px;
}
.installer-model-progress__list {
  display: grid;
  gap: 9px;
  margin: 0;
  padding: 0;
  list-style: none;
}
.installer-model-progress__item-head {
  align-items: flex-start;
}
.installer-model-progress__item-title {
  display: grid;
  gap: 3px;
  min-width: 0;
}
.installer-model-progress__size {
  overflow-wrap: anywhere;
}
.installer-model-progress__status {
  flex: 0 0 auto;
  color: var(--imp-accent);
}
.installer-model-progress__status[data-state="completed"] {
  color: var(--imp-success);
}
.installer-model-progress__status[data-state="failed"],
.installer-model-progress__status[data-state="cancelled"] {
  color: var(--imp-danger);
}
.installer-model-progress__status[data-state="verifying"] {
  color: var(--imp-warning);
}
.installer-model-progress__track {
  position: relative;
  overflow: hidden;
  width: 100%;
  height: 8px;
  border-radius: 999px;
  background: color-mix(in srgb, var(--imp-line) 70%, transparent);
}
.installer-model-progress__fill {
  height: 100%;
  border-radius: inherit;
  background: var(--imp-accent);
  transition: width 180ms ease-out;
}
.installer-model-progress__fill[data-state="completed"] {
  background: var(--imp-success);
}
.installer-model-progress__fill[data-indeterminate="true"] {
  width: 38%;
  animation: installer-model-progress-sweep 1.35s ease-in-out infinite alternate;
}
.installer-model-progress__stats {
  flex-wrap: wrap;
  font-variant-numeric: tabular-nums;
}
.installer-model-progress__message {
  margin: 0;
  color: var(--imp-warning);
  font-size: 12px;
}
.installer-model-progress__error {
  margin: 0;
  color: var(--imp-danger);
  font-size: 12px;
  overflow-wrap: anywhere;
}
.installer-model-progress__actions {
  justify-content: flex-end;
}
.installer-model-progress__button {
  min-height: 30px;
  padding: 5px 10px;
  color: var(--imp-text);
  background: transparent;
  border: 1px solid var(--imp-line);
  border-radius: 5px;
  font: inherit;
  font-size: 12px;
  cursor: pointer;
}
.installer-model-progress__button:hover {
  border-color: var(--imp-accent);
}
.installer-model-progress__button:focus-visible {
  outline: 2px solid var(--imp-accent);
  outline-offset: 2px;
}
.installer-model-progress__button[data-kind="retry"] {
  color: var(--imp-accent);
}
.installer-model-progress__empty {
  margin: 0;
}
@keyframes installer-model-progress-sweep {
  from { transform: translateX(-12%); }
  to { transform: translateX(175%); }
}
@media (max-width: 560px) {
  .installer-model-progress { padding: 12px; }
  .installer-model-progress__header,
  .installer-model-progress__item-head { align-items: flex-start; }
  .installer-model-progress__header { flex-direction: column; gap: 4px; }
  .installer-model-progress__stats { align-items: flex-start; flex-direction: column; gap: 4px; }
}
@media (prefers-reduced-motion: reduce) {
  .installer-model-progress__fill { transition: none; }
  .installer-model-progress__fill[data-indeterminate="true"] { animation-duration: 3s; }
}
`

export function InstallerModelProgress({
  models,
  onCancel,
  onRetry,
}: InstallerModelProgressProps) {
  const headingId = `installer-model-progress-${useId()}`
  const rateTracker = useRef<InstallerDownloadRateTracker | null>(null)
  if (rateTracker.current === null) rateTracker.current = new InstallerDownloadRateTracker()
  const [rates, setRates] = useState<ReadonlyMap<string, number | null>>(() => new Map())

  useEffect(() => {
    const updateRates = () => setRates(rateTracker.current?.sample(models, performance.now()) ?? new Map())
    updateRates()
    const timer = window.setInterval(updateRates, 1_000)
    return () => window.clearInterval(timer)
  }, [models])

  const summary = summarizeInstallerProgress(models, rates)
  const hasVerifyingModel = models.some((model) => modelState(model) === 'verifying')
  const allComplete = models.length > 0 && summary.completedCount === models.length
  const aggregateSpeed = summary.transferRateBytesPerSecond === null
    ? summary.activeCount === 0
      ? hasVerifyingModel ? 'Paused during verification' : '—'
      : 'Waiting for transfer samples'
    : formatInstallerTransferRate(summary.transferRateBytesPerSecond)
  const aggregateEta = summary.etaSeconds !== null
    ? formatInstallerEta(summary.etaSeconds)
    : allComplete
      ? 'Complete'
      : hasVerifyingModel && summary.transferRateBytesPerSecond === null
        ? 'Unavailable during verification'
        : summary.activeCount > 0
          ? 'Calculating'
          : '—'
  const aggregatePercent = allComplete ? 100 : summary.percent
  const aggregateBytes = summary.bytesDone === null
    ? 'Completed bytes unavailable'
    : summary.bytesTotal === null
      ? `${formatInstallerBytes(summary.bytesDone)} completed · total unknown`
      : `${formatInstallerBytes(summary.bytesDone)} / ${formatInstallerBytes(summary.bytesTotal)}`
  const aggregateProgressLabel = aggregatePercent === null
    ? `${summary.completedCount} of ${summary.modelCount} models complete; transfer total is unknown`
    : allComplete
      ? 'All selected models are installed and verified'
      : `${Math.round(aggregatePercent)} percent of known transfer bytes complete`

  return (
    <section className="installer-model-progress" aria-labelledby={headingId}>
      <style>{styles}</style>
      <header className="installer-model-progress__header">
        <h2 id={headingId}>Installing models</h2>
        <p className="installer-model-progress__count" aria-live="polite">
          {summary.activeCount} active / {summary.modelCount} selected
        </p>
      </header>

      {models.length > 0 ? (
        <div className="installer-model-progress__summary">
          <div className="installer-model-progress__summary-label">Overall download progress</div>
          <div
            className="installer-model-progress__track"
            role="progressbar"
            aria-label="Overall model download progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuetext={aggregateProgressLabel}
            {...(aggregatePercent === null ? {} : { 'aria-valuenow': aggregatePercent })}
          >
            <div
              className="installer-model-progress__fill"
              data-indeterminate={aggregatePercent === null ? 'true' : 'false'}
              style={aggregatePercent === null ? undefined : { width: `${aggregatePercent}%` }}
            />
          </div>
          <div className="installer-model-progress__summary-grid">
            <span>{aggregateProgressLabel}</span>
            <span>{summary.bytesTotal === null ? aggregateBytes : `${aggregateBytes} transferred`}</span>
            <span>Current transfer speed: {aggregateSpeed}</span>
            <span>Transfer ETA: {aggregateEta}</span>
          </div>
        </div>
      ) : (
        <p className="installer-model-progress__empty">No models selected.</p>
      )}

      {models.length > 0 ? (
        <ul className="installer-model-progress__list" aria-label="Selected models">
          {models.map((model) => {
            const metrics = getInstallerModelProgressMetrics(model)
            const rate = rates.get(model.modelId) ?? null
            const etaSeconds = metrics.state === 'downloading'
              ? calculateDownloadEtaSeconds(metrics.bytesTotal, metrics.bytesDone, rate)
              : null
            const progressLabel = metrics.percent === null
              ? `${model.label} download size is not yet known`
              : metrics.state === 'completed'
                ? `${model.label} download completed`
                : `${model.label} download is ${Math.round(metrics.percent)} percent complete`
            const failure = [model.download.reason_code, model.download.reason]
              .filter((value): value is string => Boolean(value?.trim()))
              .join(': ')
            const retryableState = metrics.state === 'failed' || metrics.state === 'cancelled'
            const itemSize = modelSize(model)

            return (
              <li className="installer-model-progress__item" key={model.modelId}>
                <div className="installer-model-progress__item-head">
                  <div className="installer-model-progress__item-title">
                    <h3>{model.label}</h3>
                    {itemSize ? <span className="installer-model-progress__size">Model size: {itemSize}</span> : null}
                  </div>
                  <span className="installer-model-progress__status" data-state={metrics.state}>
                    {statusLabel(metrics.state)}
                  </span>
                </div>
                <div
                  className="installer-model-progress__track"
                  role="progressbar"
                  aria-label={`${model.label} download progress`}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuetext={progressLabel}
                  {...(metrics.percent === null ? {} : { 'aria-valuenow': metrics.percent })}
                >
                  <div
                    className="installer-model-progress__fill"
                    data-state={metrics.state}
                    data-indeterminate={metrics.percent === null ? 'true' : 'false'}
                    style={metrics.percent === null ? undefined : { width: `${metrics.percent}%` }}
                  />
                </div>
                {metrics.state === 'verifying' ? (
                  <p className="installer-model-progress__message" role="status">
                    Network transfer complete. Verifying SHA-256; transfer speed and ETA are paused.
                  </p>
                ) : null}
                {metrics.state === 'failed' ? (
                  <p className="installer-model-progress__error" role="alert">
                    Download failed{failure ? `: ${failure}` : '.'}
                    {onRetry ? ' Review the issue, then retry.' : ''}
                  </p>
                ) : null}
                <div className="installer-model-progress__stats">
                  <span>{byteSummary(metrics)}</span>
                  <span>{speedLabel(metrics.state, rate)}</span>
                  <span>{etaLabel(metrics.state, etaSeconds)}</span>
                </div>
                {(onCancel && ACTIVE_STATES.has(metrics.state)) || (onRetry && retryableState) ? (
                  <div className="installer-model-progress__actions">
                    {onCancel && ACTIVE_STATES.has(metrics.state) ? (
                      <button
                        className="installer-model-progress__button"
                        type="button"
                        aria-label={`Cancel download for ${model.label}`}
                        onClick={() => void onCancel(model.modelId)}
                      >
                        Cancel
                      </button>
                    ) : null}
                    {onRetry && retryableState ? (
                      <button
                        className="installer-model-progress__button"
                        data-kind="retry"
                        type="button"
                        aria-label={`Retry download for ${model.label}`}
                        onClick={() => void onRetry(model.modelId)}
                      >
                        Retry
                      </button>
                    ) : null}
                  </div>
                ) : null}
              </li>
            )
          })}
        </ul>
      ) : null}
    </section>
  )
}
