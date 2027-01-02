import { invoke } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'

interface StartupMilestone {
  phase: string
  message: string
  serviceReady: boolean
  processingWorkersReady: boolean | null
  activeGpuRung: string | null
  updatedAtMs: number
}

interface BootstrapProgressEvent {
  component: string
  stage: string
  percent: number | null
  message: string
  done: boolean
  error: string | null
}

const FALLBACK_IDLE_MS = 25_000
const MAX_BOOTSTRAP_WAIT_MS = 10 * 60 * 1000

const milestoneElement = document.querySelector<HTMLElement>('#milestone')
const metaElement = document.querySelector<HTMLElement>('#status-meta')
const labels: Record<string, string> = {
  checking_rtx_driver: 'Checking local GPU runtime',
  loading_trt_cache: 'Checking TensorRT cache',
  starting_instant_frame_worker: 'Starting Instant Frame worker',
  ready: 'Core service ready',
  degraded_ready: 'Studio ready · processing setup needed',
}

const splashStartedAt = Date.now()
let transitionStarted = false
let unlistenMilestones: (() => void) | undefined
let unlistenBootstrap: (() => void) | undefined
let milestoneTimer: number | undefined
let fallbackTimer: number | undefined

function clearTimers() {
  if (milestoneTimer !== undefined) {
    window.clearTimeout(milestoneTimer)
    milestoneTimer = undefined
  }
  if (fallbackTimer !== undefined) {
    window.clearTimeout(fallbackTimer)
    fallbackTimer = undefined
  }
}

function scheduleFallbackTimer() {
  if (transitionStarted) return
  if (fallbackTimer !== undefined) {
    window.clearTimeout(fallbackTimer)
    fallbackTimer = undefined
  }
  const remainingCap = Math.max(0, MAX_BOOTSTRAP_WAIT_MS - (Date.now() - splashStartedAt))
  if (remainingCap === 0) {
    void completeTransition()
    return
  }
  fallbackTimer = window.setTimeout(() => {
    fallbackTimer = undefined
    void completeTransition()
  }, Math.min(FALLBACK_IDLE_MS, remainingCap))
}

function showMilestone(value: StartupMilestone) {
  if (milestoneElement) milestoneElement.textContent = value.message || labels[value.phase] || 'Starting Nirmal Studio'
  if (metaElement) {
    const gpu = value.activeGpuRung?.replaceAll('_', ' ') ?? 'LOCAL · OFFLINE'
    metaElement.textContent = value.serviceReady
      ? value.processingWorkersReady === false ? 'SERVICE READY · WORKERS PENDING' : gpu
      : gpu
  }
  if (value.phase === 'ready' || value.phase === 'degraded_ready') {
    if (!transitionStarted && milestoneTimer === undefined) {
      milestoneTimer = window.setTimeout(() => {
        milestoneTimer = undefined
        void completeTransition()
      }, 260)
    }
    return
  }
  scheduleFallbackTimer()
}

function showBootstrapProgress(value: BootstrapProgressEvent) {
  if (transitionStarted) return
  if (milestoneElement && value.message) {
    milestoneElement.textContent = value.message
  }
  if (metaElement && !value.done) {
    metaElement.textContent = value.percent !== null
      ? `SETTING UP · ${Math.round(value.percent)}%`
      : 'SETTING UP LOCAL RUNTIME'
  }
  scheduleFallbackTimer()
}

async function completeTransition() {
  if (transitionStarted) return
  transitionStarted = true
  clearTimers()
  try {
    await invoke('complete_splash_transition')
    if (unlistenMilestones) {
      unlistenMilestones()
      unlistenMilestones = undefined
    }
    if (unlistenBootstrap) {
      unlistenBootstrap()
      unlistenBootstrap = undefined
    }
  } catch {
    // The timeout still leaves the splash responsive if the native bridge is unavailable.
    transitionStarted = false
    // A transient rejection must never strand the splash, so retry once a second until the bridge accepts.
    fallbackTimer = window.setTimeout(() => {
      fallbackTimer = undefined
      void completeTransition()
    }, 1000)
  }
}

async function connectStartupEvents() {
  try {
    const disposeMilestones = await listen<StartupMilestone>('core-startup-milestone', (event) => {
      showMilestone(event.payload)
    })
    if (transitionStarted) {
      disposeMilestones()
      return
    }
    unlistenMilestones = disposeMilestones
    const disposeBootstrap = await listen<BootstrapProgressEvent>('bootstrap-progress', (event) => {
      showBootstrapProgress(event.payload)
    })
    if (transitionStarted) {
      disposeBootstrap()
      return
    }
    unlistenBootstrap = disposeBootstrap
    const current = await invoke<StartupMilestone>('get_startup_milestone')
    showMilestone(current)
  } catch {
    if (milestoneElement) milestoneElement.textContent = 'Preparing the local core service'
  }
}

scheduleFallbackTimer()
void connectStartupEvents()
