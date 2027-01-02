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

const milestoneElement = document.querySelector<HTMLElement>('#milestone')
const metaElement = document.querySelector<HTMLElement>('#status-meta')
const labels: Record<string, string> = {
  checking_rtx_driver: 'Checking local GPU runtime',
  loading_trt_cache: 'Checking TensorRT cache',
  starting_instant_frame_worker: 'Starting Instant Frame worker',
  ready: 'Core service ready',
  degraded_ready: 'Studio ready · processing setup needed',
}

let transitionStarted = false
let unlistenMilestones: (() => void) | undefined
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

function showMilestone(value: StartupMilestone) {
  if (milestoneElement) milestoneElement.textContent = value.message || labels[value.phase] || 'Starting Nirmal Studio'
  if (metaElement) {
    const gpu = value.activeGpuRung?.replaceAll('_', ' ') ?? 'LOCAL · OFFLINE'
    metaElement.textContent = value.serviceReady
      ? value.processingWorkersReady === false ? 'SERVICE READY · WORKERS PENDING' : gpu
      : gpu
  }
  if ((value.phase === 'ready' || value.phase === 'degraded_ready') && !transitionStarted && milestoneTimer === undefined) {
    milestoneTimer = window.setTimeout(() => {
      milestoneTimer = undefined
      void completeTransition()
    }, 260)
  }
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
    const dispose = await listen<StartupMilestone>('core-startup-milestone', (event) => {
      showMilestone(event.payload)
    })
    if (transitionStarted) {
      dispose()
      return
    }
    unlistenMilestones = dispose
    const current = await invoke<StartupMilestone>('get_startup_milestone')
    showMilestone(current)
  } catch {
    if (milestoneElement) milestoneElement.textContent = 'Preparing the local core service'
  }
}

fallbackTimer = window.setTimeout(() => {
  fallbackTimer = undefined
  void completeTransition()
}, 25_000)
void connectStartupEvents()
