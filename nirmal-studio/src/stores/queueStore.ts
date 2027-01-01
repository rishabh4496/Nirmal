// Stage 3 base stub — owned exclusively by SA-04-CLAUDE2B
import { useSyncExternalStore } from 'react'
import {
  createDefaultConvertSettings,
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
} from '../components/upscale/types'
import { DEFAULT_RESTORATION_SETTINGS_V2 } from '../lib/upscaleApiV2'
import type { QueueWorkspaceState } from '../contracts/opticalStudioContract'
import { createTransientStore } from './stageStore'

export const INITIAL_QUEUE_STATE: QueueWorkspaceState = {
  workflowMode: 'demosaic',
  coverageMode: 'auto_spans',
  sensitivity: 'balanced',
  spliceMode: 'smart_gop',
  performanceMode: 'balanced',
  strictAutoRevert: false,
  restoration: { ...DEFAULT_RESTORATION_SETTINGS_V2 },
  faceIdentity: {
    face_enhancement_enabled: false,
    face_backend: 'gfpgan',
    face_identity_lock_enabled: false,
    fidelity: 0.7,
  },
  loraModules: [],
  upscale: createDefaultUpscaleSettings(),
  subtitle: createDefaultSubtitleWorkflowSettings(),
  convert: createDefaultConvertSettings(),
  output: createDefaultOutputSettings(),
  batches: [],
  overnight: { enabled: false, postQueueAction: 'none', countdownSeconds: 30 },
  activeBottomDrawer: 'none',
}

export const queueStore = createTransientStore<QueueWorkspaceState>(INITIAL_QUEUE_STATE)

export function useQueueStore<U = QueueWorkspaceState>(
  selector: (state: QueueWorkspaceState) => U = (s) => s as unknown as U,
): U {
  return useSyncExternalStore(
    (cb) => queueStore.subscribe(cb),
    () => selector(queueStore.getState()),
    () => selector(INITIAL_QUEUE_STATE),
  )
}
