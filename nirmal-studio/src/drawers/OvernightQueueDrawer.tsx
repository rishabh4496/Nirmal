/**
 * Bottom drawer for the API v2 batch queue and Overnight Mode.
 *
 * Keep it mounted while closed: polling, the overnight observer and the abortable
 * countdown all live here, and an active countdown stays visible with `open={false}`.
 */
import { useEffect, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { validateLocalOutputFilePath, verifyLocalOutputBeforeOpen } from '../components/upscale/outputPathValidation.ts'
import type { BatchItemView, BatchSummaryView } from '../components/upscale/types.ts'
import { ITEM_STATE_DISPLAY, V2ProgressBar } from '../components/upscale/V2ProgressBar.tsx'
import {
  BATCH_NON_PAUSEABLE_STATES,
  BATCH_NON_STOPPABLE_STATES,
  computeItemProgress,
  mergeBatchSnapshot,
  mergeJobSnapshotIntoBatch,
  TERMINAL_ITEM_STATES,
} from '../components/upscale/v2QueueState.ts'
import type { OvernightModeConfig, OvernightQueueDrawerProps } from '../contracts/opticalStudioContract.ts'
import { openValidatedOutputInExplorer } from '../lib/desktopFileOpener.ts'
import { createUpscaleApiV2Client, discardJobParts, type UpscaleApiV2Client } from '../lib/upscaleApiV2.ts'
import { countQueueWork, discardablePartIds, isLatestBatchTicket, queueActions, queueStore, takeBatchTicket, useQueueStore } from '../stores/queueStore.ts'
import { canonicalJobStateFromBatches, telemetryActions } from '../stores/telemetryStore.ts'

export type BatchAction = 'pause' | 'resume' | 'stop' | 'cancel'
const POLL_MS = 1500
/** How long an armed Cancel stays armed before it lapses back to a plain button. */
const CONFIRM_CANCEL_MS = 5000

/** Stop is graceful (`stopping` then `stopped`, resumable); Cancel abandons unfinished work. */
export function availableBatchActions(batch: BatchSummaryView): Record<BatchAction, boolean> {
  const resumable = batch.state === 'paused' || batch.state === 'stopped' || batch.items.some((item) => (
    item.state === 'paused' || (item.state === 'stopped' && item.resume_eligible === true)
  ))
  return {
    pause: !BATCH_NON_PAUSEABLE_STATES.has(batch.state),
    resume: resumable && batch.state !== 'stopping',
    stop: !BATCH_NON_STOPPABLE_STATES.has(batch.state),
    cancel: !['completed', 'failed', 'cancelled', 'no_work'].includes(batch.state),
  }
}

export async function runBatchAction(client: UpscaleApiV2Client, batchId: string, action: BatchAction): Promise<string | null> {
  takeBatchTicket(batchId)
  const call = {
    pause: client.pauseBatch, resume: client.resumeBatch, stop: client.stopBatch, cancel: client.cancelBatch,
  }[action]
  const result = await call(batchId)
  takeBatchTicket(batchId)
  if (!result.ok) return result.error.message
  const current = queueStore.getState().batches.find((batch) => batch.batch_id === batchId)
  queueActions.upsertBatch(mergeBatchSnapshot(current, result.data))
  return null
}

/** Pulls one batch and the job snapshots that still carry news. */
export async function refreshBatch(client: UpscaleApiV2Client, batchId: string): Promise<void> {
  const ticket = takeBatchTicket(batchId)
  const isLatest = () => isLatestBatchTicket(batchId, ticket)
  const latest = () => queueStore.getState().batches.find((batch) => batch.batch_id === batchId)
  const snapshot = await client.getBatch(batchId)
  if (!snapshot.ok || !latest() || !isLatest()) return
  const merged = mergeBatchSnapshot(latest(), snapshot.data)
  queueActions.upsertBatch(merged)
  const stale = merged.items.filter((item) => item.job_id !== null && (
    !TERMINAL_ITEM_STATES.has(item.state) || (item.state === 'completed' && !item.output_path)
  ))
  const jobs = await Promise.all(stale.map((item) => client.getJob(item.job_id!)))
  let updated = latest()
  if (!updated || !isLatest()) return
  for (const job of jobs) if (job.ok) updated = mergeJobSnapshotIntoBatch(updated, job.data)
  queueActions.upsertBatch(updated)
}

export function openableOutput(item: BatchItemView): { path: string; root: string | null } | null {
  const partial = item.partial_output?.verified ? item.partial_output.output_path : null
  const path = item.output_path_verified ? item.output_path : partial
  if (!path) return null
  const root = (path === partial ? item.temp_root ?? item.output_root : item.output_root) ?? null
  const check = validateLocalOutputFilePath(path, {
    allowedRoot: root, requireAllowedRoot: true, sourceInputPath: item.input,
  })
  return check.valid ? { path, root } : null
}

/**
 * Feeds the overnight observer and the canonical job state from the queue. The job state is projected
 * on every change, including an empty queue, so a finished or cleared queue reads IDLE rather than stale.
 */
export function syncQueueToOvernightAndTelemetry(batches: readonly BatchSummaryView[]): void {
  queueActions.observeQueueForOvernight(batches)
  telemetryActions.setJobState(canonicalJobStateFromBatches(batches))
}

/** A typed countdown while editing: null for an empty or non-numeric draft, which is never committed. */
export function parseCountdownDraft(draft: string): number | null {
  if (draft.trim() === '') return null
  const seconds = Number(draft)
  return Number.isFinite(seconds) ? seconds : null
}

/** Invokes the Windows sleep command when armed Overnight Mode finishes its countdown. */
export async function requestSystemSleep(invokeImpl?: (command: string) => Promise<unknown>): Promise<string | null> {
  const run = invokeImpl ?? (isTauri() ? invoke : null)
  if (!run) return 'Sleep is only possible in the desktop app.'
  try {
    const result = await run('request_system_sleep')
    if (result === false) return 'Windows did not enter sleep mode, so the PC was left awake.'
    return null
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error)
    return detail
      ? `Sleep request failed (${detail}), so the PC was left awake.`
      : 'This desktop build has no sleep command, so the PC was left awake.'
  }
}

export function OvernightQueueDrawer({ connection, open, onClose, onOpenOutputFile }: OvernightQueueDrawerProps) {
  const batches = useQueueStore((s) => s.batches)
  const overnight = useQueueStore((s) => s.overnight)
  const remaining = useQueueStore((s) => s.overnightRemainingSeconds)
  const [message, setMessage] = useState<string | null>(null)
  const [confirmCancel, setConfirmCancel] = useState<string | null>(null)
  // Typing is local until blur or Enter, so "1" on the way to "120" is never clamped to 5.
  const [countdownDraft, setCountdownDraft] = useState(String(overnight.countdownSeconds))
  const { connected, port, sessionToken } = connection
  const client = connected && port !== null && sessionToken
    ? createUpscaleApiV2Client({ baseUrl: `http://127.0.0.1:${port}`, token: sessionToken })
    : null
  const desktopSleepAvailable = typeof window !== 'undefined' && isTauri()
  const polling = countQueueWork(batches).pending > 0

  const openOutput = async (path: string, root: string | null) => {
    if (onOpenOutputFile) {
      onOpenOutputFile(path)
      return
    }
    const verified = await verifyLocalOutputBeforeOpen(path, { allowedRoot: root, requireAllowedRoot: true })
    if (!verified.valid) setMessage(verified.reason)
    else setMessage((await openValidatedOutputInExplorer(verified.normalizedPath)).message)
  }

  const finishOvernight = async (action: OvernightModeConfig['postQueueAction']) => {
    if (action === 'sleep') {
      const current = queueStore.getState().overnight
      if (current.enabled && current.postQueueAction === 'sleep') {
        setMessage(await requestSystemSleep())
      }
    }
    if (action === 'notify') {
      setMessage('Overnight queue finished.')
      if (typeof Notification === 'undefined') return
      if (Notification.permission === 'default') await Notification.requestPermission()
      if (Notification.permission === 'granted') new Notification('Nirmal Studio', { body: 'Overnight queue finished.' })
    }
    if (action === 'open_folder') {
      const output = queueStore.getState().batches.flatMap((batch) => batch.items).map(openableOutput).find(Boolean)
      if (output) await openOutput(output.path, output.root)
      else setMessage('Queue finished with no verified output to open.')
    }
  }

  useEffect(() => queueActions.onOvernightElapsed((action) => void finishOvernight(action)), [onOpenOutputFile])

  useEffect(() => {
    syncQueueToOvernightAndTelemetry(queueStore.getState().batches)
    return queueStore.subscribe((state, previous) => {
      if (state.batches !== previous.batches) syncQueueToOvernightAndTelemetry(state.batches)
    })
  }, [])

  // Follow the committed value (including clamping) whenever it changes from outside this field.
  useEffect(() => {
    setCountdownDraft(String(overnight.countdownSeconds))
  }, [overnight.countdownSeconds])

  const commitCountdown = () => {
    const seconds = parseCountdownDraft(countdownDraft)
    if (seconds !== null) queueActions.setOvernight({ countdownSeconds: seconds })
    setCountdownDraft(String(queueStore.getState().overnight.countdownSeconds))
  }

  useEffect(() => {
    if (!client || !polling) return undefined
    let inFlight = false
    const timer = setInterval(() => {
      if (inFlight) return
      inFlight = true
      void Promise.all(queueStore.getState().batches.map((batch) => (
        countQueueWork([batch]).pending > 0 ? refreshBatch(client, batch.batch_id) : Promise.resolve()
      ))).finally(() => { inFlight = false })
    }, POLL_MS)
    return () => clearInterval(timer)
  }, [connected, port, sessionToken, polling])

  // An armed Cancel lapses, so a stale first click never cancels a batch on a later single click.
  useEffect(() => {
    if (!confirmCancel) return undefined
    const timer = setTimeout(() => setConfirmCancel(null), CONFIRM_CANCEL_MS)
    return () => clearTimeout(timer)
  }, [confirmCancel])

  const countdown = remaining === null ? null : (
    <div className="op-overnight-countdown" role="alert">
      <span>
        Queue finished. {overnight.postQueueAction.replace('_', ' ')} in{' '}
        <strong className="op-tabular">{remaining}</strong> s
      </span>
      <button type="button" className="op-button" onClick={queueActions.abortOvernightCountdown}>Abort</button>
    </div>
  )
  if (!open) {
    return countdown && <section className="op-overnight-floating" data-testid="overnight-countdown">{countdown}</section>
  }

  const act = async (batchId: string, action: BatchAction) => {
    if (!client) { setMessage(connection.statusMessage); return }
    if (action === 'cancel' && confirmCancel !== batchId) {
      setConfirmCancel(batchId)
      return
    }
    setConfirmCancel(null)
    setMessage(await runBatchAction(client, batchId, action))
  }

  const discardParts = async (batchId: string, item: BatchItemView) => {
    if (!client || !item.job_id) return
    const ids = discardablePartIds(item)
    takeBatchTicket(batchId)
    const failure = await discardJobParts(connection, item.job_id, ids).then(() => null, (error: unknown) => (error instanceof Error ? error.message : String(error)))
    setMessage(failure ?? `Discarded ${ids.length} part${ids.length === 1 ? '' : 's'}.`)
    await refreshBatch(client, batchId)
  }

  return (
    <section className="op-drawer op-overnight-drawer" data-testid="overnight-queue-drawer" aria-label="Batch queue">
      <header className="op-drawer-header">
        <h2>Batch Queue</h2>
        <label className="op-toggle">
          <input
            type="checkbox"
            checked={overnight.enabled}
            onChange={(event) => queueActions.setOvernight({ enabled: event.currentTarget.checked })}
          />
          <span>Overnight Mode</span>
        </label>
        <label className="op-field">
          <span>When finished</span>
          <select
            value={overnight.postQueueAction}
            disabled={!overnight.enabled}
            onChange={(event) => queueActions.setOvernight({
              postQueueAction: event.currentTarget.value as OvernightModeConfig['postQueueAction'],
            })}
          >
            <option value="none">Do nothing</option>
            <option value="notify">Notify me</option>
            <option value="open_folder">Open output folder</option>
            <option value="sleep">Sleep the PC</option>
          </select>
        </label>
        <label className="op-field">
          <span>Countdown (s)</span>
          <input
            type="number"
            min={5}
            max={600}
            value={countdownDraft}
            disabled={!overnight.enabled}
            onChange={(event) => setCountdownDraft(event.currentTarget.value)}
            onBlur={commitCountdown}
            onKeyDown={(event) => { if (event.key === 'Enter') { event.preventDefault(); commitCountdown() } }}
          />
        </label>
        <button type="button" className="op-button" onClick={onClose}>Close</button>
      </header>
      {overnight.enabled && overnight.postQueueAction === 'sleep' && (
        <p className="op-note" data-tone={desktopSleepAvailable ? 'info' : 'warning'}>
          {desktopSleepAvailable
            ? 'When the queue finishes and the countdown ends, Nirmal Studio will request Windows sleep.'
            : 'Sleep is only available in the desktop app; in browser preview the PC will stay awake.'}
        </p>
      )}
      {countdown}
      {message && <p className="op-note" role="status">{message}</p>}
      {batches.length === 0 && <p className="op-note">Nothing queued.</p>}
      {batches.map((batch) => {
        const actions = availableBatchActions(batch)
        return (
          <article key={batch.batch_id} className="op-queue-batch" data-state={batch.state}>
            <header className="op-queue-batch-header">
              <strong>{batch.mode?.replaceAll('_', ' ') ?? 'Batch'}</strong>
              <span className="op-badge">{batch.state}</span>
              {(['pause', 'resume', 'stop', 'cancel'] as const).map((action) => (
                <button
                  key={action}
                  type="button"
                  className="op-button"
                  data-action={action}
                  disabled={!client || !actions[action]}
                  title={action === 'stop' ? 'Stop gracefully; finished parts are kept and can be resumed' : action === 'cancel' ? 'Cancel abandons unfinished work and cannot be resumed' : undefined}
                  onClick={() => void act(batch.batch_id, action)}
                >
                  {action === 'cancel' && confirmCancel === batch.batch_id
                    ? 'Confirm cancel'
                    : action[0]!.toUpperCase() + action.slice(1)}
                </button>
              ))}
            </header>
            <ul className="op-queue-items">
              {batch.items.map((item) => {
                const output = openableOutput(item)
                const name = item.input.split(/[\\/]/).pop() ?? item.input
                return (
                  <li key={item.job_id ?? item.input} className="op-queue-item" data-state={item.state}>
                    <V2ProgressBar
                      itemLabel={name}
                      itemState={item.state}
                      currentStage={item.stage}
                      stages={item.stages}
                      measurement={computeItemProgress(item)}
                      showStageRail={false}
                    />
                    <span className="op-queue-item-name" title={item.input}>{name}</span>
                    {/* The shared label map calls `cancelling` "Stopping"; keep Cancel visibly distinct from Stop. */}
                    <span className="op-badge">{item.state === 'cancelling' ? 'Cancelling' : ITEM_STATE_DISPLAY[item.state].label}</span>
                    {item.error && <span className="op-queue-item-error">{item.error.message}</span>}
                    {output && (
                      <button type="button" className="op-link-button" onClick={() => void openOutput(output.path, output.root)}>
                        Open in Explorer
                      </button>
                    )}
                    {discardablePartIds(item).length > 0 && (
                      <button type="button" className="op-link-button" disabled={!client} onClick={() => void discardParts(batch.batch_id, item)}>Discard Parts</button>
                    )}
                  </li>
                )
              })}
            </ul>
          </article>
        )
      })}
    </section>
  )
}
export default OvernightQueueDrawer
