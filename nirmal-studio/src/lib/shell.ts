import { invoke, isTauri } from '@tauri-apps/api/core'

export interface ShellStatus {
  appName: string
  appVersion: string
  stage: string
  protocolVersion: number
  coreRuntimePresent: boolean
  coreProcessConnected: boolean
  processingWorkersReady: boolean
  statusMessage: string
}

const browserStatus: ShellStatus = {
  appName: 'Nirmal Studio',
  appVersion: '1.7.1',
  stage: 'Stage 1',
  protocolVersion: 1,
  coreRuntimePresent: true,
  coreProcessConnected: false,
  processingWorkersReady: false,
  statusMessage:
    'Browser preview only. This desktop shell is not active, and no core process is connected.',
}

export async function loadShellStatus(): Promise<ShellStatus> {
  if (!isTauri()) {
    return browserStatus
  }

  try {
    return await invoke<ShellStatus>('get_shell_status')
  } catch {
    return {
      ...browserStatus,
      statusMessage:
        'The desktop status endpoint could not be reached. A core process connection is unconfirmed.',
    }
  }
}
