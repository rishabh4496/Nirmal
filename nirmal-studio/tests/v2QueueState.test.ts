import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  STALL_TIMEOUT_SECONDS,
  applyApiV2EventToBatches,
  batchHasActiveWork,
  computeItemProgress,
  createBatchViewFromCreateResponse,
  evaluateItemTelemetry,
  mergeBatchSnapshot,
  mergeJobSnapshotIntoBatch,
} from '../src/components/upscale/v2QueueState.ts'
import type { BatchSummaryView } from '../src/components/upscale/types.ts'
import type { ApiV2EventEnvelope } from '../src/components/upscale/v2StreamContract.ts'

const BATCH_A = '11111111-1111-4111-8111-111111111111'
const BATCH_B = '22222222-2222-4222-8222-222222222222'
const JOB_1 = '33333333-3333-4333-8333-333333333333'
const JOB_2 = '44444444-4444-4444-8444-444444444444'
const UNKNOWN_JOB = '99999999-9999-4999-8999-999999999999'

function makeBatch(overrides: Partial<BatchSummaryView> = {}): BatchSummaryView {
  return {
    batch_id: BATCH_A,
    state: 'running',
    accepted_count: 1,
    rejected_count: 0,
    event_cursor: 0,
    output_root: 'C:\\out',
    temp_root: 'C:\\tmp',
    mode: 'upscale_only',
    items: [
      {
        input: 'C:\\in\\clip.mkv',
        job_id: JOB_1,
        state: 'queued',
        error: null,
        output_root: 'C:\\out',
        temp_root: 'C:\\tmp',
      },
    ],
    ...overrides,
  }
}

describe('v2QueueState', () => {
  it('seeds batch event_cursor at 0 from createBatch response', () => {
    const view = createBatchViewFromCreateResponse({
      batch_id: BATCH_A,
      state: 'queued',
      accepted_count: 1,
      rejected_count: 0,
      items: [{ input: 'C:\\in\\clip.mkv', job_id: JOB_1, state: 'queued', error: null }],
    }, { outputRoot: 'C:\\out', mode: 'upscale_only' })
    assert.equal(view.event_cursor, 0)
  })

  it('keeps existing-subtitle skips and no_work batches terminal and preserves subtitle queue metadata', () => {
    const view = createBatchViewFromCreateResponse({
      batch_id: BATCH_A,
      state: 'no_work',
      accepted_count: 0,
      rejected_count: 0,
      skipped_count: 1,
      items: [{
        input: 'C:\\in\\already-subtitled.mkv',
        job_id: null,
        state: 'skipped',
        error: null,
        reason: 'subtitle_stream_present',
      }],
    }, {
      outputRoot: 'C:\\out',
      outputContainer: 'mkv',
      mode: 'subtitle_only',
      subtitleWorkflow: {
        source_language: 'auto',
        output_language: 'en',
        skip_if_subtitles_exist: true,
        checkpoint: 'faster-whisper-small',
        device: 'auto',
      },
    })

    assert.equal(view.skipped_count, 1)
    assert.equal(view.output_container, 'mkv')
    assert.deepEqual(view.subtitle_workflow, {
      source_language: 'auto',
      output_language: 'en',
      skip_if_subtitles_exist: true,
      checkpoint: 'faster-whisper-small',
      device: 'auto',
    })
    assert.equal(view.items[0]?.job_id, null)
    assert.equal(view.items[0]?.reason, 'subtitle_stream_present')
    assert.equal(computeItemProgress(view.items[0]!).ratio, null)
    assert.equal(batchHasActiveWork(view), false)
  })

  it('rejects seq <= 0, mismatched seq/batch_seq, stale cursors, and isolates sibling batches', () => {
    const initial = {
      [BATCH_A]: makeBatch({ event_cursor: 2 }),
      [BATCH_B]: makeBatch({
        batch_id: BATCH_B,
        event_cursor: 0,
        items: [{ input: 'C:\\in\\other.mkv', job_id: JOB_2, state: 'queued', error: null }],
      }),
    }

    const zeroSeq: ApiV2EventEnvelope = {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 0,
      batch_seq: 0,
      job_seq: 1,
      at: '2026-12-29T08:00:00.000Z',
      type: 'job.state',
      data: { job_id: JOB_1, state: 'upscaling' },
    }
    assert.equal(applyApiV2EventToBatches(initial, zeroSeq), initial)

    const mismatched: ApiV2EventEnvelope = {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 5,
      batch_seq: 6,
      job_seq: 1,
      at: '2026-12-29T08:00:01.000Z',
      type: 'job.state',
      data: { job_id: JOB_1, state: 'upscaling' },
    }
    assert.equal(applyApiV2EventToBatches(initial, mismatched), initial)

    const stale: ApiV2EventEnvelope = {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 2,
      batch_seq: 2,
      job_seq: 1,
      at: '2026-12-29T08:00:02.000Z',
      type: 'job.state',
      data: { job_id: JOB_1, state: 'upscaling' },
    }
    assert.equal(applyApiV2EventToBatches(initial, stale), initial)

    const valid: ApiV2EventEnvelope = {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 3,
      batch_seq: 3,
      job_seq: 2,
      at: '2026-12-29T08:00:03.000Z',
      type: 'job.state',
      data: { job_id: JOB_1, state: 'upscaling' },
    }
    const after = applyApiV2EventToBatches(initial, valid)
    assert.equal(after[BATCH_A]!.event_cursor, 3)
    assert.equal(after[BATCH_A]!.items[0]!.state, 'upscaling')
    assert.equal(after[BATCH_A]!.items[0]!.stage, 'upscale')
    assert.equal(after[BATCH_A]!.items[0]!.event_cursor, 2)
    assert.equal(after[BATCH_B], initial[BATCH_B])
  })

  it('does not advance event_cursor when payload fails to parse or job_id is unknown', () => {
    const initial = { [BATCH_A]: makeBatch({ event_cursor: 1 }) }

    const unknownJob: ApiV2EventEnvelope = {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: UNKNOWN_JOB,
      seq: 2,
      batch_seq: 2,
      job_seq: 1,
      at: '2026-12-29T08:00:01.000Z',
      type: 'job.state',
      data: { job_id: UNKNOWN_JOB, state: 'upscaling' },
    }
    assert.equal(applyApiV2EventToBatches(initial, unknownJob), initial)

    const malformedPartial: ApiV2EventEnvelope = {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 2,
      batch_seq: 2,
      job_seq: 1,
      at: '2026-12-29T08:00:02.000Z',
      type: 'output.partial_ready',
      data: { job_id: JOB_1 },
    }
    assert.equal(applyApiV2EventToBatches(initial, malformedPartial), initial)

    // Unknown event type (e.g. removed stage.changed) cast through runtime boundary must not advance cursor.
    const removedStageChanged = {
      protocol_version: 2 as const,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 2,
      batch_seq: 2,
      job_seq: 1,
      at: '2026-12-29T08:00:03.000Z',
      type: 'stage.changed',
      data: { job_id: JOB_1, stage: 'upscale', state: 'running' },
    } as unknown as ApiV2EventEnvelope
    assert.equal(applyApiV2EventToBatches(initial, removedStageChanged), initial)
    assert.equal(initial[BATCH_A]!.event_cursor, 1)
  })

  it('ignores out-of-order HTTP getBatch and getJob snapshots whose cursors regress', () => {
    const batch = makeBatch({
      event_cursor: 5,
      items: [{
        input: 'C:\\in\\clip.mkv',
        job_id: JOB_1,
        state: 'upscaling',
        stage: 'upscale',
        event_cursor: 4,
        error: null,
        output_root: 'C:\\out',
        partial_output: {
          output_path: 'C:\\out\\partial.mp4',
          included_part_ids: ['p0'],
          start_frame: 0,
          end_frame: 99,
          first_pts: 0,
          last_pts: 99,
          time_base_num: 1,
          time_base_den: 24,
          frame_count: 100,
          verified: true,
          verification_verdict: 'pass',
          playable: true,
          source: 'event',
        },
      }],
    })

    const regressedBatch = mergeBatchSnapshot(batch, {
      batch_id: BATCH_A,
      state: 'queued',
      event_cursor: 3,
      items: [{ input: 'C:\\in\\clip.mkv', job_id: JOB_1, state: 'queued', error: null }],
    })
    assert.equal(regressedBatch, batch)

    const regressedJob = mergeJobSnapshotIntoBatch(batch, {
      job_id: JOB_1,
      batch_id: BATCH_A,
      state: 'queued',
      event_cursor: 2,
      partial_output_path: null,
      updated_at: '2026-12-29T08:00:00.000Z',
    })
    assert.equal(regressedJob, batch)
    assert.equal(regressedJob.items[0]!.partial_output?.verification_verdict, 'pass')
  })

  it('preserves event partial metadata on matching snapshot path and avoids fabricating metadata for snapshot-only paths', () => {
    const withEvent = makeBatch({
      items: [{
        input: 'C:\\in\\clip.mkv',
        job_id: JOB_1,
        state: 'stopped',
        event_cursor: 2,
        error: null,
        output_root: 'C:\\out',
        partial_output: {
          output_path: 'C:\\out\\partial.mp4',
          included_part_ids: ['p0'],
          start_frame: 0,
          end_frame: 49,
          first_pts: 0,
          last_pts: 49,
          time_base_num: 1,
          time_base_den: 24,
          frame_count: 50,
          verified: false,
          verification_verdict: 'borderline',
          playable: false,
          source: 'event',
        },
      }],
    })
    const afterMatch = mergeJobSnapshotIntoBatch(withEvent, {
      job_id: JOB_1,
      batch_id: BATCH_A,
      state: 'stopped',
      event_cursor: 3,
      partial_output_path: 'C:\\out\\partial.mp4',
    })
    assert.equal(afterMatch.items[0]!.partial_output?.verified, false)
    assert.equal(afterMatch.items[0]!.partial_output?.verification_verdict, 'borderline')
    assert.equal(afterMatch.items[0]!.partial_output?.playable, false)
    assert.equal(afterMatch.items[0]!.partial_output?.source, 'event')

    const snapshotOnly = mergeJobSnapshotIntoBatch(makeBatch(), {
      job_id: JOB_1,
      batch_id: BATCH_A,
      state: 'stopped',
      event_cursor: 1,
      partial_output_path: 'C:\\out\\snap-partial.mp4',
    })
    const partial = snapshotOnly.items[0]!.partial_output
    assert.ok(partial)
    assert.equal(partial.output_path, 'C:\\out\\snap-partial.mp4')
    assert.equal(partial.verified, true)
    assert.equal(partial.verification_verdict, null)
    assert.equal(partial.playable, null)
    assert.equal(partial.source, 'snapshot')
  })

  it('does not fabricate throughput, ETA, progress ratio, or server_completed_percent without real totals', () => {
    const start = { [BATCH_A]: makeBatch() }
    const s1 = applyApiV2EventToBatches(start, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 1,
      batch_seq: 1,
      job_seq: 1,
      at: '2026-12-29T08:00:00.000Z',
      type: 'job.state',
      data: { job_id: JOB_1, state: 'upscaling' },
    })
    const s2 = applyApiV2EventToBatches(s1, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 2,
      batch_seq: 2,
      job_seq: 2,
      at: '2026-12-29T08:00:01.000Z',
      type: 'upscale.progress',
      data: { job_id: JOB_1, model_id: 'm1', current_frame: 10, completed_windows: 1, total_windows: null },
    })
    assert.equal(s2[BATCH_A]!.items[0]!.observed_throughput, null)
    assert.equal(s2[BATCH_A]!.items[0]!.observed_eta, null)
    assert.equal(computeItemProgress(s2[BATCH_A]!.items[0]!).ratio, null)

    const s3 = applyApiV2EventToBatches(s2, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 3,
      batch_seq: 3,
      job_seq: 3,
      at: '2026-12-29T08:00:03.000Z',
      type: 'upscale.progress',
      data: { job_id: JOB_1, model_id: 'm1', current_frame: 30, completed_windows: 3, total_windows: null },
    })
    assert.ok(s3[BATCH_A]!.items[0]!.observed_throughput)
    assert.equal(s3[BATCH_A]!.items[0]!.observed_throughput.unit, 'frames/s')
    assert.equal(s3[BATCH_A]!.items[0]!.observed_eta, null)

    const stopped = applyApiV2EventToBatches(s3, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 4,
      batch_seq: 4,
      job_seq: 4,
      at: '2026-12-29T08:00:04.000Z',
      type: 'job.stopped',
      data: {
        job_id: JOB_1,
        state: 'stopped',
        completed_percent: 0,
        ready_part_ids: [],
        partial_ready_part_ids: [],
        partial_output_path: null,
        assembly_error: null,
      },
    })
    assert.equal(stopped[BATCH_A]!.items[0]!.resume_eligible, null)
    assert.equal(stopped[BATCH_A]!.items[0]!.stopped_summary?.resume_eligible, null)
    assert.equal(stopped[BATCH_A]!.items[0]!.stopped_summary?.server_completed_percent, null)
  })

  it('prevents cancelled flash on stopping/stopped batch manifest and builds polling stopped_summary', () => {
    const stoppingBatch = makeBatch({
      state: 'running',
      items: [{ input: 'C:\\in\\clip.mkv', job_id: JOB_1, state: 'stopping', error: null, output_root: 'C:\\out' }],
    })
    const afterManifest = mergeBatchSnapshot(stoppingBatch, {
      batch_id: BATCH_A,
      state: 'stopped',
      event_cursor: 1,
      items: [{ input: 'C:\\in\\clip.mkv', job_id: JOB_1, state: 'cancelled', error: null }],
    })
    assert.equal(afterManifest.items[0]!.state, 'stopping')

    const activeBatch = makeBatch({
      state: 'running',
      items: [{ input: 'C:\\in\\clip.mkv', job_id: JOB_1, state: 'upscaling', error: null, output_root: 'C:\\out' }],
    })
    const afterStopManifest = mergeBatchSnapshot(activeBatch, {
      batch_id: BATCH_A,
      state: 'stopped',
      event_cursor: 2,
      items: [{ input: 'C:\\in\\clip.mkv', job_id: JOB_1, state: 'cancelled', error: null }],
    })
    assert.equal(afterStopManifest.items[0]!.state, 'stopping')

    const afterJobSnapshot = mergeJobSnapshotIntoBatch(afterStopManifest, {
      job_id: JOB_1,
      batch_id: BATCH_A,
      state: 'stopped',
      event_cursor: 2,
      resume_eligible: true,
      partial_output_path: 'C:\\out\\partial.mp4',
    })
    assert.equal(afterJobSnapshot.items[0]!.state, 'stopped')
    assert.equal(afterJobSnapshot.items[0]!.resume_eligible, true)
    assert.equal(afterJobSnapshot.items[0]!.stopped_summary?.resume_eligible, true)
    assert.equal(afterJobSnapshot.items[0]!.stopped_summary?.partial_output_path, 'C:\\out\\partial.mp4')
    assert.equal(afterJobSnapshot.items[0]!.stopped_summary?.server_completed_percent, null)
    assert.equal(afterJobSnapshot.items[0]!.stopped_summary?.draining, false)
  })

  it('batchHasActiveWork returns false for queued batches with only terminal/stopped/paused items', () => {
    assert.equal(batchHasActiveWork(makeBatch({
      state: 'queued',
      items: [
        { input: 'C:\\in\\a.mkv', job_id: null, state: 'rejected', error: null },
        { input: 'C:\\in\\b.mkv', job_id: JOB_1, state: 'stopped', error: null },
      ],
    })), false)
    assert.equal(batchHasActiveWork(makeBatch({
      state: 'queued',
      items: [
        { input: 'C:\\in\\a.mkv', job_id: JOB_1, state: 'completed', error: null },
        { input: 'C:\\in\\b.mkv', job_id: JOB_2, state: 'paused', error: null },
      ],
    })), false)
    assert.equal(batchHasActiveWork(makeBatch({
      state: 'queued',
      items: [{ input: 'C:\\in\\a.mkv', job_id: JOB_1, state: 'queued', error: null }],
    })), true)
    assert.equal(batchHasActiveWork(makeBatch({ state: 'queued', items: [] })), true)
    assert.equal(batchHasActiveWork(makeBatch({ state: 'stopping', items: [] })), true)
    assert.equal(batchHasActiveWork(makeBatch({
      state: 'completed',
      items: [{ input: 'C:\\in\\a.mkv', job_id: JOB_1, state: 'completed', error: null }],
    })), false)
  })

  it('preserves reason and skipped_count across batch snapshots and WS batch.snapshot/batch.item events', () => {
    const initial = makeBatch({
      state: 'queued',
      mode: 'subtitle_only',
      accepted_count: 0,
      rejected_count: 0,
      skipped_count: 0,
      items: [],
    })

    const fromSnapshot = mergeBatchSnapshot(initial, {
      batch_id: BATCH_A,
      state: 'no_work',
      event_cursor: 1,
      skipped_count: 2,
      items: [{
        input: 'C:\\in\\a.mkv',
        job_id: null,
        state: 'skipped',
        error: null,
        reason: 'subtitle_stream_present',
      }],
    })
    assert.equal(fromSnapshot.skipped_count, 2)
    assert.equal(fromSnapshot.items[0]?.reason, 'subtitle_stream_present')

    const afterWsSnapshot = applyApiV2EventToBatches(
      { [BATCH_A]: initial },
      {
        protocol_version: 2,
        batch_id: BATCH_A,
        job_id: null,
        seq: 2,
        batch_seq: 2,
        job_seq: null,
        at: '2026-12-29T08:00:02.000Z',
        type: 'batch.snapshot',
        data: {
          batch_id: BATCH_A,
          state: 'no_work',
          skipped_count: 1,
          counts: { queued: 0, skipped: 1 },
          manifest: [{
            input: 'C:\\in\\subbed.mkv',
            job_id: null,
            state: 'skipped',
            error: null,
            reason: 'subtitle_stream_present',
          }],
        },
      },
    )
    assert.equal(afterWsSnapshot[BATCH_A]!.skipped_count, 1)
    assert.equal(afterWsSnapshot[BATCH_A]!.items[0]?.reason, 'subtitle_stream_present')

    // Re-receiving the same skipped item via batch.item preserves reason and does not double-count skipped_count.
    const afterSameItem = applyApiV2EventToBatches(afterWsSnapshot, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: null,
      seq: 3,
      batch_seq: 3,
      job_seq: null,
      at: '2026-12-29T08:00:03.000Z',
      type: 'batch.item',
      data: {
        batch_id: BATCH_A,
        input: 'C:\\in\\subbed.mkv',
        job_id: null,
        state: 'skipped',
        error: null,
      },
    })
    assert.equal(afterSameItem[BATCH_A]!.skipped_count, 1)
    assert.equal(afterSameItem[BATCH_A]!.items[0]?.reason, 'subtitle_stream_present')

    // A second skipped item increments skipped_count and keeps its reason.
    const afterSecondItem = applyApiV2EventToBatches(afterSameItem, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: null,
      seq: 4,
      batch_seq: 4,
      job_seq: null,
      at: '2026-12-29T08:00:04.000Z',
      type: 'batch.item',
      data: {
        batch_id: BATCH_A,
        input: 'C:\\in\\subbed-2.mkv',
        job_id: null,
        state: 'skipped',
        error: null,
        reason: 'subtitle_stream_present',
      },
    })
    assert.equal(afterSecondItem[BATCH_A]!.skipped_count, 2)
    assert.equal(afterSecondItem[BATCH_A]!.items[1]?.reason, 'subtitle_stream_present')
  })

  it('does not double-count a batch.item skipped event when batch.snapshot already reported skipped_count without items', () => {
    const afterEmptySnapshot = applyApiV2EventToBatches(
      { [BATCH_A]: makeBatch({ state: 'queued', mode: 'subtitle_only', items: [], skipped_count: 0 }) },
      {
        protocol_version: 2,
        batch_id: BATCH_A,
        job_id: null,
        seq: 1,
        batch_seq: 1,
        job_seq: null,
        at: '2026-12-29T08:00:01.000Z',
        type: 'batch.snapshot',
        data: {
          batch_id: BATCH_A,
          state: 'no_work',
          skipped_count: 1,
          counts: { skipped: 1 },
          manifest: [],
        },
      },
    )
    assert.equal(afterEmptySnapshot[BATCH_A]!.skipped_count, 1)

    const afterItem = applyApiV2EventToBatches(afterEmptySnapshot, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: null,
      seq: 2,
      batch_seq: 2,
      job_seq: null,
      at: '2026-12-29T08:00:02.000Z',
      type: 'batch.item',
      data: {
        batch_id: BATCH_A,
        input: 'C:\\in\\subbed.mkv',
        job_id: null,
        state: 'skipped',
        error: null,
        reason: 'subtitle_stream_present',
      },
    })
    assert.equal(afterItem[BATCH_A]!.skipped_count, 1)
    assert.equal(afterItem[BATCH_A]!.items[0]?.reason, 'subtitle_stream_present')
  })

  it('clears progress, samples, throughput, and ETA across stage and model transitions', () => {
    let state = {
      [BATCH_A]: makeBatch({
        items: [{
          input: 'C:\\in\\clip.mkv',
          job_id: JOB_1,
          state: 'upscaling',
          stage: 'upscale',
          error: null,
          output_root: 'C:\\out',
          total_frames_planned: 200,
        }],
      }),
    }

    state = applyApiV2EventToBatches(state, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 1,
      batch_seq: 1,
      job_seq: 1,
      at: '2026-12-29T08:00:00.000Z',
      type: 'upscale.progress',
      data: { job_id: JOB_1, model_id: 'm1', current_frame: 10, completed_windows: 1, total_windows: 10 },
    })
    state = applyApiV2EventToBatches(state, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 2,
      batch_seq: 2,
      job_seq: 2,
      at: '2026-12-29T08:00:03.000Z',
      type: 'upscale.progress',
      data: { job_id: JOB_1, model_id: 'm1', current_frame: 40, completed_windows: 2, total_windows: 10 },
    })
    state = applyApiV2EventToBatches(state, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 3,
      batch_seq: 3,
      job_seq: 3,
      at: '2026-12-29T08:00:06.000Z',
      type: 'upscale.progress',
      data: { job_id: JOB_1, model_id: 'm1', current_frame: 70, completed_windows: 3, total_windows: 10 },
    })
    assert.ok(state[BATCH_A]!.items[0]!.observed_throughput)
    assert.ok(state[BATCH_A]!.items[0]!.observed_eta)

    // Stage transition via job.state clears upscale samples, progress, throughput, and ETA.
    state = applyApiV2EventToBatches(state, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 4,
      batch_seq: 4,
      job_seq: 4,
      at: '2026-12-29T08:00:07.000Z',
      type: 'job.state',
      data: { job_id: JOB_1, state: 'assembling' },
    })
    const assembling = state[BATCH_A]!.items[0]!
    assert.equal(assembling.stage, 'assemble')
    assert.equal(assembling.progress, null)
    assert.deepEqual(assembling.frame_samples, [])
    assert.deepEqual(assembling.window_samples, [])
    assert.equal(assembling.observed_throughput, null)
    assert.equal(assembling.observed_eta, null)
    assert.equal(computeItemProgress(assembling).ratio, null)

    // Stage transition via HTTP snapshot with omitted `stage` infers `output_verify` over stale `existing.stage`.
    const withUpscale = applyApiV2EventToBatches(
      { [BATCH_A]: makeBatch({ items: [{ ...assembling, state: 'upscaling', stage: 'upscale', progress: { job_id: JOB_1, model_id: 'm1', current_frame: 50 }, frame_samples: [{ timestampMs: 1000, value: 10, unit: 'frames', stage: 'upscale', modelId: 'm1' }, { timestampMs: 3000, value: 50, unit: 'frames', stage: 'upscale', modelId: 'm1' }] }] }) },
      {
        protocol_version: 2,
        batch_id: BATCH_A,
        job_id: JOB_1,
        seq: 5,
        batch_seq: 5,
        job_seq: 5,
        at: '2026-12-29T08:00:08.000Z',
        type: 'upscale.progress',
        data: { job_id: JOB_1, model_id: 'm2', current_frame: 5 },
      },
    )
    const afterModelSwitch = withUpscale[BATCH_A]!.items[0]!
    assert.equal(afterModelSwitch.progress?.model_id, 'm2')
    assert.equal(afterModelSwitch.frame_samples?.length, 1)
    assert.equal(afterModelSwitch.observed_throughput, null)

    const afterSnapshotStageChange = mergeJobSnapshotIntoBatch(withUpscale[BATCH_A]!, {
      job_id: JOB_1,
      batch_id: BATCH_A,
      state: 'output_verifying',
      event_cursor: 6,
      updated_at: '2026-12-29T08:00:10.000Z',
    })
    assert.equal(afterSnapshotStageChange.items[0]!.stage, 'output_verify')
    assert.equal(afterSnapshotStageChange.items[0]!.progress, null)
    assert.deepEqual(afterSnapshotStageChange.items[0]!.frame_samples, [])
    assert.deepEqual(afterSnapshotStageChange.items[0]!.window_samples, [])
    assert.equal(afterSnapshotStageChange.items[0]!.observed_throughput, null)
    assert.equal(afterSnapshotStageChange.items[0]!.observed_eta, null)
  })

  it('expires stale FPS and ETA on a stall and resets sample window on recovery', () => {
    let state = {
      [BATCH_A]: makeBatch({
        items: [{
          input: 'C:\\in\\clip.mkv',
          job_id: JOB_1,
          state: 'upscaling',
          stage: 'upscale',
          error: null,
          output_root: 'C:\\out',
          total_frames_planned: 200,
        }],
      }),
    }
    const baseMs = Date.parse('2026-12-29T08:00:00.000Z')
    for (const [seq, offsetSec, frame] of [[1, 0, 10], [2, 3, 40], [3, 6, 70]] as const) {
      state = applyApiV2EventToBatches(state, {
        protocol_version: 2,
        batch_id: BATCH_A,
        job_id: JOB_1,
        seq,
        batch_seq: seq,
        job_seq: seq,
        at: new Date(baseMs + offsetSec * 1000).toISOString(),
        type: 'upscale.progress',
        data: { job_id: JOB_1, model_id: 'm1', current_frame: frame },
      })
    }
    const activeItem = state[BATCH_A]!.items[0]!
    assert.equal(activeItem.observed_throughput?.unit, 'frames/s')
    assert.equal(activeItem.observed_eta?.basis, 'frames')
    assert.equal(activeItem.telemetry_stalled, false)

    // Silent stall check using explicit nowMs.
    const expiredSilent = evaluateItemTelemetry(activeItem, baseMs + (6 + STALL_TIMEOUT_SECONDS) * 1000)
    assert.equal(expiredSilent.observed_throughput, null)
    assert.equal(expiredSilent.observed_eta, null)
    assert.equal(expiredSilent.telemetry_stalled, true)

    // Plateau event past stall timeout clears stale FPS/ETA inside reducer.
    state = applyApiV2EventToBatches(state, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 4,
      batch_seq: 4,
      job_seq: 4,
      at: new Date(baseMs + (6 + STALL_TIMEOUT_SECONDS + 5) * 1000).toISOString(),
      type: 'upscale.progress',
      data: { job_id: JOB_1, model_id: 'm1', current_frame: 70 },
    })
    assert.equal(state[BATCH_A]!.items[0]!.observed_throughput, null)
    assert.equal(state[BATCH_A]!.items[0]!.observed_eta, null)
    assert.equal(state[BATCH_A]!.items[0]!.telemetry_stalled, true)

    // Recovery after stall resets window rather than averaging across the stall gap.
    state = applyApiV2EventToBatches(state, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 5,
      batch_seq: 5,
      job_seq: 5,
      at: new Date(baseMs + (6 + STALL_TIMEOUT_SECONDS + 10) * 1000).toISOString(),
      type: 'upscale.progress',
      data: { job_id: JOB_1, model_id: 'm1', current_frame: 80 },
    })
    assert.equal(state[BATCH_A]!.items[0]!.frame_samples?.length, 1)
    assert.equal(state[BATCH_A]!.items[0]!.observed_throughput, null)
    assert.equal(state[BATCH_A]!.items[0]!.telemetry_stalled, false)
  })

  it('keeps throughput, ETA, and progress units consistent (no mixed frames/s with windows ETA)', () => {
    let state = {
      [BATCH_A]: makeBatch({
        items: [{
          input: 'C:\\in\\clip.mkv',
          job_id: JOB_1,
          state: 'upscaling',
          stage: 'upscale',
          error: null,
          output_root: 'C:\\out',
          total_frames_planned: 200,
        }],
      }),
    }
    const baseMs = Date.parse('2026-12-29T08:00:00.000Z')
    for (const [seq, offsetSec, frame, win] of [[1, 0, 10, 1], [2, 3, 40, 2], [3, 6, 70, 3]] as const) {
      state = applyApiV2EventToBatches(state, {
        protocol_version: 2,
        batch_id: BATCH_A,
        job_id: JOB_1,
        seq,
        batch_seq: seq,
        job_seq: seq,
        at: new Date(baseMs + offsetSec * 1000).toISOString(),
        type: 'upscale.progress',
        data: { job_id: JOB_1, model_id: 'm1', current_frame: frame, completed_windows: win, total_windows: 10 },
      })
    }
    const item = state[BATCH_A]!.items[0]!
    assert.equal(computeItemProgress(item).scope, 'windows')
    assert.equal(item.observed_throughput?.unit, 'windows/s')
    assert.equal(item.observed_eta?.basis, 'windows')

    // When window rate cannot be computed yet (only 1 window) but frame rate can, never mix frames/s with windows ETA.
    const singleWindow = applyApiV2EventToBatches(
      {
        [BATCH_A]: makeBatch({
          items: [{
            input: 'C:\\in\\clip.mkv',
            job_id: JOB_1,
            state: 'upscaling',
            stage: 'upscale',
            error: null,
            output_root: 'C:\\out',
            total_frames_planned: null,
          }],
        }),
      },
      {
        protocol_version: 2,
        batch_id: BATCH_A,
        job_id: JOB_1,
        seq: 1,
        batch_seq: 1,
        job_seq: 1,
        at: new Date(baseMs).toISOString(),
        type: 'upscale.progress',
        data: { job_id: JOB_1, model_id: 'm1', current_frame: 10, completed_windows: 0, total_windows: 5 },
      },
    )
    const afterFrameOnly = applyApiV2EventToBatches(singleWindow, {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      seq: 2,
      batch_seq: 2,
      job_seq: 2,
      at: new Date(baseMs + 3000).toISOString(),
      type: 'upscale.progress',
      data: { job_id: JOB_1, model_id: 'm1', current_frame: 40, completed_windows: 0, total_windows: 5 },
    })
    assert.equal(afterFrameOnly[BATCH_A]!.items[0]!.observed_throughput?.unit, 'frames/s')
    assert.equal(afterFrameOnly[BATCH_A]!.items[0]!.observed_eta, null)
  })
})
