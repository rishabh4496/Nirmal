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

function showMilestone(value: StartupMilestone) {
  if (milestoneElement) milestoneElement.textContent = value.message || labels[value.phase] || 'Starting Nirmal Studio'
  if (metaElement) {
    const gpu = value.activeGpuRung?.replaceAll('_', ' ') ?? 'LOCAL · OFFLINE'
    metaElement.textContent = value.serviceReady
      ? value.processingWorkersReady === false ? 'SERVICE READY · WORKERS PENDING' : gpu
      : gpu
  }
  if (value.phase === 'ready' || value.phase === 'degraded_ready') {
    window.setTimeout(() => void completeTransition(), 260)
  }
}

async function completeTransition() {
  if (transitionStarted) return
  transitionStarted = true
  if (unlistenMilestones) unlistenMilestones()
  try {
    await invoke('complete_splash_transition')
  } catch {
    // The timeout still leaves the splash responsive if the native bridge is unavailable.
    transitionStarted = false
  }
}

async function connectStartupEvents() {
  try {
    unlistenMilestones = await listen<StartupMilestone>('core-startup-milestone', (event) => {
      showMilestone(event.payload)
    })
    const current = await invoke<StartupMilestone>('get_startup_milestone')
    showMilestone(current)
  } catch {
    if (milestoneElement) milestoneElement.textContent = 'Preparing the local core service'
  }
}

window.setTimeout(() => void completeTransition(), 25_000)
void connectStartupEvents()
