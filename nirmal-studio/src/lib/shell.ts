import { invoke, isTauri } from '@tauri-apps/api/core'

export interface ShellStatus {
  appName: string
  appVersion: string
  stage: string
  protocolVersion: number
  coreRuntimePresent: boolean
  coreProcessConnected: boolean
  processingWorkersReady: boolean
  sessionId?: string | null
  baseUrl?: string | null
  port?: number | null
  statusMessage: string
}

export interface CoreSessionCredentials {
  connected: boolean
  baseUrl: string | null
  token: string | null
  protocolVersion: number | null
  sessionId: string | null
  port: number | null
  statusMessage: string
}

const browserStatus: ShellStatus = {
  appName: 'Nirmal Studio',
  appVersion: '0.1.0',
  stage: 'browser-preview',
  protocolVersion: 2,
  coreRuntimePresent: false,
  coreProcessConnected: false,
  processingWorkersReady: false,
  sessionId: null,
  baseUrl: null,
  port: null,
  statusMessage:
    'Browser preview only (offline). Launch Nirmal Studio desktop shell to spawn the local API v2 core server.',
}

const browserSession: CoreSessionCredentials = {
  connected: false,
  baseUrl: null,
  token: null,
  protocolVersion: null,
  sessionId: null,
  port: null,
  statusMessage:
    'Browser preview only (offline). No local core server session is active.',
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

export async function loadCoreSession(): Promise<CoreSessionCredentials> {
  if (!isTauri()) {
    return browserSession
  }

  try {
    return await invoke<CoreSessionCredentials>('get_core_session')
  } catch {
    return {
      ...browserSession,
      statusMessage:
        'The desktop session endpoint could not be reached. Core API v2 remains disconnected.',
    }
  }
}

export async function retryCoreConnection(): Promise<CoreSessionCredentials> {
  if (!isTauri()) {
    return browserSession
  }

  try {
    return await invoke<CoreSessionCredentials>('retry_core_connection')
  } catch {
    return {
      ...browserSession,
      statusMessage: 'Failed to invoke core runtime restart command.',
    }
  }
}
