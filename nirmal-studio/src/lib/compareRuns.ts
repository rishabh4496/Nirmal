/**
 * Pinned Snapshot & Run-vs-Run comparison manager for OpticalStage / CompareOverlay.
 *
 * Inspired by ReCast's runs.ts pattern: lets the user pin any Instant Frame result
 * (Tier 1 or Tier 2) with full provenance metadata as Snapshot A (and optional Snapshot B),
 * compare Source vs. Live, Snapshot A vs. Live, or Snapshot A vs. Snapshot B, and
 * deterministically revoke Blob object URLs on eviction, unpin, clear, or media switch.
 */
import type {
  CoverageMode,
  GpuAccelerationRung,
  InstantFrameTier,
} from './telemetry_types'
import type { ObjectUrlManagerLike } from './previewClient'

export type CompareMode = 'source_vs_live' | 'snapshot_vs_live' | 'snapshot_a_vs_b'
export type CompareSlot = 'A' | 'B'

export interface CompareRunSnapshot {
  runId: string
  label: string
  mediaPath: string
  frameIndex: number
  tier: InstantFrameTier
  modelId: string
  strength: number
  coverageMode: CoverageMode
  gpuRung: GpuAccelerationRung | null
  elapsedMs: number
  imageUrl: string
  blob: Blob | null
  width: number
  height: number
  pinnedAt: number
}

export interface PinCompareRunInput {
  runId?: string
  label?: string
  mediaPath: string
  frameIndex: number
  tier: InstantFrameTier
  modelId: string
  strength: number
  coverageMode: CoverageMode
  gpuRung: GpuAccelerationRung | null
  elapsedMs: number
  imageUrl?: string
  blob?: Blob | null
  /** Set true when passing an external blob: URL that this manager should own and revoke. */
  ownsObjectUrl?: boolean
  width: number
  height: number
}

export interface CompareRunsState {
  mode: CompareMode
  mediaPath: string | null
  slotAId: string | null
  slotBId: string | null
  snapshots: readonly CompareRunSnapshot[]
  maxSnapshots: number
}

export interface ComparePairProjection {
  effectiveMode: CompareMode
  leftUrl: string | null
  rightUrl: string | null
  leftLabel: string
  rightLabel: string
  snapshotA: CompareRunSnapshot | null
  snapshotB: CompareRunSnapshot | null
}

export interface CompareRunsManagerOptions {
  maxSnapshots?: number
  urlImpl?: ObjectUrlManagerLike
  now?: () => number
  idGenerator?: () => string
}

export interface CompareRunsManager {
  getState(): CompareRunsState
  subscribe(listener: (state: CompareRunsState) => void): () => void
  pinSnapshot(input: PinCompareRunInput, slot?: CompareSlot): CompareRunSnapshot
  assignSlot(slot: CompareSlot, runId: string | null): void
  getSlotSnapshot(slot: CompareSlot): CompareRunSnapshot | null
  setMode(mode: CompareMode): void
  unpinSnapshot(runId: string): boolean
  clear(): void
  setActiveMedia(mediaPath: string | null): void
  resolveComparePair(
    source: { imageUrl: string | null; label?: string },
    live: { imageUrl: string | null; label?: string },
  ): ComparePairProjection
  dispose(): void
}

const DEFAULT_MAX_SNAPSHOTS = 12
const MIN_MAX_SNAPSHOTS = 2
const MAX_ALLOWED_SNAPSHOTS = 64

function defaultUrlManager(): ObjectUrlManagerLike {
  return {
    createObjectURL: (blob: Blob) => URL.createObjectURL(blob),
    revokeObjectURL: (url: string) => URL.revokeObjectURL(url),
  }
}

function normalizeMediaPath(mediaPath: string | null): string | null {
  if (mediaPath === null) return null
  const trimmed = mediaPath.trim()
  if (!trimmed) return null
  return trimmed.replace(/\\/g, '/').toLowerCase()
}

function defaultSnapshotLabel(input: PinCompareRunInput): string {
  const tierTag = input.tier === 2 ? 'T2' : 'T1'
  const strengthText = Number.isFinite(input.strength) ? input.strength.toFixed(2) : '1.00'
  return `${input.modelId} · ${tierTag} · f${input.frameIndex} (${strengthText})`
}

export function createCompareRunsManager(options: CompareRunsManagerOptions = {}): CompareRunsManager {
  const maxSnapshots = Math.max(
    MIN_MAX_SNAPSHOTS,
    Math.min(MAX_ALLOWED_SNAPSHOTS, Math.trunc(options.maxSnapshots ?? DEFAULT_MAX_SNAPSHOTS)),
  )
  const urlManager = options.urlImpl ?? defaultUrlManager()
  const now = options.now ?? (() => Date.now())
  let sequence = 0
  const generateId = options.idGenerator ?? (() => {
    sequence += 1
    return `run-${now().toString(36)}-${sequence}`
  })

  let mode: CompareMode = 'source_vs_live'
  let activeMediaPath: string | null = null
  let activeMediaKey: string | null = null
  let slotAId: string | null = null
  let slotBId: string | null = null
  let snapshots: CompareRunSnapshot[] = []

  const ownedUrls = new Map<string, string>()
  const listeners = new Set<(state: CompareRunsState) => void>()

  const getSnapshotById = (runId: string | null): CompareRunSnapshot | null => {
    if (!runId) return null
    return snapshots.find((item) => item.runId === runId) ?? null
  }

  const revokeIfOwned = (runId: string): void => {
    const url = ownedUrls.get(runId)
    if (url !== undefined) {
      ownedUrls.delete(runId)
      try {
        urlManager.revokeObjectURL(url)
      } catch {
        // Ignore revocation failures on already-released URLs.
      }
    }
  }

  const buildState = (): CompareRunsState => ({
    mode,
    mediaPath: activeMediaPath,
    slotAId,
    slotBId,
    snapshots: snapshots.slice(),
    maxSnapshots,
  })

  const notify = (): void => {
    const snapshot = buildState()
    for (const listener of Array.from(listeners)) {
      listener(snapshot)
    }
  }

  const reconcileMode = (): void => {
    const hasA = getSnapshotById(slotAId) !== null
    const hasB = getSnapshotById(slotBId) !== null
    if (!hasA) slotAId = null
    if (!hasB) slotBId = null
    if (mode === 'snapshot_a_vs_b' && (!hasA || !hasB)) {
      mode = hasA ? 'snapshot_vs_live' : 'source_vs_live'
    } else if (mode === 'snapshot_vs_live' && !hasA) {
      mode = 'source_vs_live'
    }
  }

  const enforceRetention = (protectedIds: ReadonlySet<string>): void => {
    while (snapshots.length > maxSnapshots) {
      const candidateIndex = snapshots.findIndex((item) => !protectedIds.has(item.runId))
      const evictIndex = candidateIndex >= 0 ? candidateIndex : 0
      const [evicted] = snapshots.splice(evictIndex, 1)
      if (!evicted) break
      revokeIfOwned(evicted.runId)
      if (slotAId === evicted.runId) slotAId = null
      if (slotBId === evicted.runId) slotBId = null
    }
    reconcileMode()
  }

  const clearInternal = (nextMediaPath: string | null): void => {
    for (const item of snapshots) {
      revokeIfOwned(item.runId)
    }
    for (const runId of Array.from(ownedUrls.keys())) {
      revokeIfOwned(runId)
    }
    snapshots = []
    slotAId = null
    slotBId = null
    mode = 'source_vs_live'
    activeMediaPath = nextMediaPath
    activeMediaKey = normalizeMediaPath(nextMediaPath)
  }

  return {
    getState: buildState,

    subscribe(listener) {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },

    setActiveMedia(mediaPath) {
      const nextKey = normalizeMediaPath(mediaPath)
      if (nextKey === activeMediaKey) {
        if (mediaPath !== activeMediaPath) {
          activeMediaPath = mediaPath
          notify()
        }
        return
      }
      clearInternal(mediaPath)
      notify()
    },

    pinSnapshot(input, slot = 'A') {
      const inputKey = normalizeMediaPath(input.mediaPath)
      if (activeMediaKey !== null && inputKey !== activeMediaKey) {
        clearInternal(input.mediaPath)
      } else if (activeMediaKey === null) {
        activeMediaPath = input.mediaPath
        activeMediaKey = inputKey
      }

      const runId = input.runId && input.runId.trim().length > 0 ? input.runId.trim() : generateId()
      const existingIndex = snapshots.findIndex((item) => item.runId === runId)
      if (existingIndex >= 0) {
        revokeIfOwned(runId)
        snapshots.splice(existingIndex, 1)
      }

      const blob = input.blob ?? null
      let imageUrl: string
      if (blob !== null) {
        imageUrl = urlManager.createObjectURL(blob)
        ownedUrls.set(runId, imageUrl)
      } else if (typeof input.imageUrl === 'string' && input.imageUrl.length > 0) {
        imageUrl = input.imageUrl
        if (input.ownsObjectUrl === true) {
          ownedUrls.set(runId, imageUrl)
        }
      } else {
        throw new Error('Pinning a compare snapshot requires either a Blob or a non-empty imageUrl.')
      }

      const snapshot: CompareRunSnapshot = {
        runId,
        label: input.label && input.label.trim().length > 0 ? input.label.trim() : defaultSnapshotLabel(input),
        mediaPath: input.mediaPath,
        frameIndex: Math.max(0, Math.trunc(input.frameIndex)),
        tier: input.tier,
        modelId: input.modelId,
        strength: input.strength,
        coverageMode: input.coverageMode,
        gpuRung: input.gpuRung,
        elapsedMs: Math.max(0, input.elapsedMs),
        imageUrl,
        blob,
        width: Math.max(0, Math.trunc(input.width)),
        height: Math.max(0, Math.trunc(input.height)),
        pinnedAt: now(),
      }

      snapshots.push(snapshot)
      if (slot === 'A') {
        slotAId = snapshot.runId
        if (mode === 'source_vs_live') {
          mode = 'snapshot_vs_live'
        }
      } else {
        slotBId = snapshot.runId
        if (slotAId !== null) {
          mode = 'snapshot_a_vs_b'
        } else {
          // If B is pinned first, promote A or keep B ready while staying in source_vs_live.
          slotAId = snapshot.runId
          slotBId = null
          mode = 'snapshot_vs_live'
        }
      }

      const protectedIds = new Set<string>([snapshot.runId])
      if (slotAId) protectedIds.add(slotAId)
      if (slotBId) protectedIds.add(slotBId)
      enforceRetention(protectedIds)
      notify()
      return snapshot
    },

    assignSlot(slot, runId) {
      if (runId !== null && !getSnapshotById(runId)) {
        return
      }
      if (slot === 'A') {
        slotAId = runId
      } else {
        slotBId = runId
      }
      reconcileMode()
      if (slot === 'A' && slotAId !== null && mode === 'source_vs_live') {
        mode = 'snapshot_vs_live'
      } else if (slot === 'B' && slotAId !== null && slotBId !== null) {
        mode = 'snapshot_a_vs_b'
      }
      notify()
    },

    getSlotSnapshot(slot) {
      return getSnapshotById(slot === 'A' ? slotAId : slotBId)
    },

    setMode(nextMode) {
      if (nextMode === 'snapshot_a_vs_b' && (!getSnapshotById(slotAId) || !getSnapshotById(slotBId))) {
        mode = getSnapshotById(slotAId) ? 'snapshot_vs_live' : 'source_vs_live'
      } else if (nextMode === 'snapshot_vs_live' && !getSnapshotById(slotAId)) {
        mode = 'source_vs_live'
      } else {
        mode = nextMode
      }
      notify()
    },

    unpinSnapshot(runId) {
      const index = snapshots.findIndex((item) => item.runId === runId)
      if (index < 0) return false
      snapshots.splice(index, 1)
      revokeIfOwned(runId)
      if (slotAId === runId) {
        slotAId = slotBId
        slotBId = null
      } else if (slotBId === runId) {
        slotBId = null
      }
      reconcileMode()
      notify()
      return true
    },

    clear() {
      clearInternal(activeMediaPath)
      notify()
    },

    resolveComparePair(source, live) {
      const snapA = getSnapshotById(slotAId)
      const snapB = getSnapshotById(slotBId)
      if (mode === 'snapshot_a_vs_b' && snapA && snapB) {
        return {
          effectiveMode: 'snapshot_a_vs_b',
          leftUrl: snapA.imageUrl,
          rightUrl: snapB.imageUrl,
          leftLabel: `A: ${snapA.label}`,
          rightLabel: `B: ${snapB.label}`,
          snapshotA: snapA,
          snapshotB: snapB,
        }
      }
      if (mode === 'snapshot_vs_live' && snapA) {
        return {
          effectiveMode: 'snapshot_vs_live',
          leftUrl: snapA.imageUrl,
          rightUrl: live.imageUrl,
          leftLabel: `A: ${snapA.label}`,
          rightLabel: live.label ?? 'Live Result',
          snapshotA: snapA,
          snapshotB: snapB,
        }
      }
      return {
        effectiveMode: 'source_vs_live',
        leftUrl: source.imageUrl,
        rightUrl: live.imageUrl,
        leftLabel: source.label ?? 'Source',
        rightLabel: live.label ?? 'Live Result',
        snapshotA: snapA,
        snapshotB: snapB,
      }
    },

    dispose() {
      clearInternal(null)
      listeners.clear()
    },
  }
}
