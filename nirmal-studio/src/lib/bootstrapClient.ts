import { invoke, isTauri } from '@tauri-apps/api/core'
import { listen, type UnlistenFn } from '@tauri-apps/api/event'

export type StandaloneComponentId = 'uv_python' | 'ffmpeg' | 'ai_stack' | 'ltx_worker' | 'all'
export type ManagedComponentId = Exclude<StandaloneComponentId, 'all'>
export type ComputeProfile = 'cuda' | 'cpu'

export interface ComponentCheckStatus {
  id: ManagedComponentId
  label: string
  installed: boolean
  version: string | null
  path: string | null
  detail: string
}

export interface StandaloneBootstrapStatus {
  supported: boolean
  ready_for_processing: boolean
  installing: boolean
  active_component: string | null
  components: ComponentCheckStatus[]
}

export interface BootstrapProgressEvent {
  component: string
  stage: string
  percent: number | null
  message: string
  done: boolean
  error: string | null
}

export const MANAGED_COMPONENTS_META: ReadonlyArray<{
  id: ManagedComponentId
  label: string
  description: string
  optional: boolean
}> = [
  {
    id: 'uv_python',
    label: 'uv & Python 3.12',
    description: 'Managed isolated runtime',
    optional: false,
  },
  {
    id: 'ffmpeg',
    label: 'FFmpeg & ffprobe',
    description: 'Managed static Windows binaries',
    optional: false,
  },
  {
    id: 'ai_stack',
    label: 'Core AI / GPU Stack',
    description: 'PyTorch + CUDA/CPU + RF-DETR + Spandrel + Faster-Whisper + ONNX',
    optional: false,
  },
  {
    id: 'ltx_worker',
    label: 'LTX Worker',
    description: 'Optional — for kiyo-ltx-v1.2',
    optional: true,
  },
]

export function createBrowserPreviewBootstrapStatus(): StandaloneBootstrapStatus {
  return {
    supported: false,
    ready_for_processing: false,
    installing: false,
    active_component: null,
    components: MANAGED_COMPONENTS_META.map((meta) => ({
      id: meta.id,
      label: meta.label,
      installed: false,
      version: null,
      path: null,
      detail: 'Available in the Nirmal Studio desktop app.',
    })),
  }
}

export async function getStandaloneBootstrapStatus(): Promise<StandaloneBootstrapStatus> {
  if (!isTauri()) {
    return createBrowserPreviewBootstrapStatus()
  }
  return invoke<StandaloneBootstrapStatus>('get_standalone_bootstrap_status')
}

export async function installStandaloneComponent(
  component: StandaloneComponentId,
  profile: ComputeProfile = 'cuda',
): Promise<StandaloneBootstrapStatus> {
  if (!isTauri()) {
    throw new Error('Standalone environment installation is available in the Nirmal Studio desktop app.')
  }
  return invoke<StandaloneBootstrapStatus>('install_standalone_component', {
    component,
    profile,
  })
}

export async function cancelStandaloneInstall(): Promise<boolean> {
  if (!isTauri()) {
    return false
  }
  return invoke<boolean>('cancel_standalone_install')
}

export async function listenBootstrapProgress(
  callback: (event: BootstrapProgressEvent) => void,
): Promise<UnlistenFn> {
  if (!isTauri()) {
    return () => undefined
  }
  return listen<BootstrapProgressEvent>('bootstrap-progress', (event) => {
    if (event.payload) {
      callback(event.payload)
    }
  })
}
