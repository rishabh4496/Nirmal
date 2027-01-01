// Stage 3 base stub — owned exclusively by SA-04-CLAUDE2B
import { useSyncExternalStore } from 'react'
import type { LiveTelemetryState } from '../contracts/opticalStudioContract'
import { createTransientStore } from './stageStore'

export const INITIAL_TELEMETRY_STATE: LiveTelemetryState = {
  gpuPreflight: null,
  activeRung: null,
  vramTier: null,
  telemetryFrame: null,
  jobState: 'IDLE',
  isInferring: false,
  allowDiagnosticCpuFallback: false,
  problems: [],
}

export const telemetryStore = createTransientStore<LiveTelemetryState>(INITIAL_TELEMETRY_STATE)

export function useTelemetryStore<U = LiveTelemetryState>(
  selector: (state: LiveTelemetryState) => U = (s) => s as unknown as U,
): U {
  return useSyncExternalStore(
    (cb) => telemetryStore.subscribe(cb),
    () => selector(telemetryStore.getState()),
    () => selector(INITIAL_TELEMETRY_STATE),
  )
}
