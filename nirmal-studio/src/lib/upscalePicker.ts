import { invoke, isTauri } from '@tauri-apps/api/core'

export type PickerStatus =
  | 'selected'
  | 'cancelled'
  | 'unsupported'
  | 'unavailable'
  | 'error'

export interface PickerResult {
  status: PickerStatus
  paths: string[]
  message: string | null
}

export type SourcePathKind = 'file' | 'directory' | 'missing' | 'invalid'

export interface SourcePathInspection {
  path: string
  is_absolute: boolean
  exists: boolean
  kind: SourcePathKind
  is_reparse_point: boolean
  note: string
}

const BROWSER_UNAVAILABLE_MESSAGE =
  'Native file and folder pickers are available only in the Nirmal Studio desktop shell.'

const BROWSER_INSPECTION_NOTE =
  'Local filesystem inspection is available only in the Nirmal Studio desktop shell. This check is non-authoritative and does not probe codec, color space, or SDR BT.709 compliance.'

function unavailablePickerResult(): PickerResult {
  return {
    status: 'unavailable',
    paths: [],
    message: BROWSER_UNAVAILABLE_MESSAGE,
  }
}

function formatInvokeError(err: unknown): string {
  if (typeof err === 'string' && err.trim().length > 0) {
    return err.trim()
  }
  if (err instanceof Error && err.message.trim().length > 0) {
    return err.message.trim()
  }
  return 'The native picker command failed or is not registered in this shell.'
}

function normalizePickerResult(raw: unknown): PickerResult {
  if (typeof raw !== 'object' || raw === null) {
    return {
      status: 'error',
      paths: [],
      message: 'The native picker returned an invalid response payload.',
    }
  }

  const record = raw as Record<string, unknown>
  const status = record.status
  if (status !== 'selected' && status !== 'cancelled' && status !== 'unsupported') {
    return {
      status: 'error',
      paths: [],
      message: 'The native picker returned an unrecognized status.',
    }
  }

  const paths = Array.isArray(record.paths)
    ? record.paths.filter((entry): entry is string => typeof entry === 'string')
    : []
  const message = typeof record.message === 'string' ? record.message : null

  return { status, paths, message }
}

async function invokePicker(command: string, title?: string): Promise<PickerResult> {
  if (!isTauri()) {
    return unavailablePickerResult()
  }

  try {
    const raw = await invoke<unknown>(command, { title: title ?? null })
    return normalizePickerResult(raw)
  } catch (err) {
    return {
      status: 'error',
      paths: [],
      message: formatInvokeError(err),
    }
  }
}

export async function pickUpscaleFiles(title?: string): Promise<PickerResult> {
  return invokePicker('pick_upscale_files', title)
}

export async function pickUpscaleFolder(title?: string): Promise<PickerResult> {
  return invokePicker('pick_upscale_folder', title)
}

export async function pickOutputDirectory(title?: string): Promise<PickerResult> {
  return invokePicker('pick_output_directory', title)
}

function normalizeInspection(path: string, raw: unknown): SourcePathInspection {
  if (typeof raw !== 'object' || raw === null) {
    return {
      path,
      is_absolute: false,
      exists: false,
      kind: 'invalid',
      is_reparse_point: false,
      note: 'The desktop shell returned an invalid path inspection payload. Non-authoritative check only; does not probe codec, color space, or SDR BT.709 compliance.',
    }
  }

  const record = raw as Record<string, unknown>
  const rawKind = record.kind
  const kind: SourcePathKind =
    rawKind === 'file' || rawKind === 'directory' || rawKind === 'missing' || rawKind === 'invalid'
      ? rawKind
      : 'invalid'

  return {
    path: typeof record.path === 'string' ? record.path : path,
    is_absolute: record.is_absolute === true,
    exists: record.exists === true,
    kind,
    is_reparse_point: record.is_reparse_point === true,
    note:
      typeof record.note === 'string'
        ? record.note
        : 'Non-authoritative local metadata check only; does not probe codec, color space, or SDR BT.709 compliance.',
  }
}

export async function inspectUpscaleSourcePath(path: string): Promise<SourcePathInspection> {
  if (!isTauri()) {
    return {
      path,
      is_absolute: false,
      exists: false,
      kind: 'invalid',
      is_reparse_point: false,
      note: BROWSER_INSPECTION_NOTE,
    }
  }

  try {
    const raw = await invoke<unknown>('inspect_upscale_source_path', { path })
    return normalizeInspection(path, raw)
  } catch (err) {
    return {
      path,
      is_absolute: false,
      exists: false,
      kind: 'invalid',
      is_reparse_point: false,
      note: `Local path inspection command failed: ${formatInvokeError(err)} Non-authoritative check only; does not probe codec, color space, or SDR BT.709 compliance.`,
    }
  }
}

export type OpenLocalPathStatus = 'opened' | 'unsupported' | 'rejected' | 'unavailable' | 'error'

export interface OpenLocalPathResult {
  status: OpenLocalPathStatus
  path: string
  message: string | null
}

const BROWSER_OPEN_UNAVAILABLE_MESSAGE =
  'Opening local output files is available only in the Nirmal Studio desktop shell.'

export async function openLocalOutputPath(path: string): Promise<OpenLocalPathResult> {
  if (!isTauri()) {
    return {
      status: 'unavailable',
      path,
      message: BROWSER_OPEN_UNAVAILABLE_MESSAGE,
    }
  }

  try {
    const raw = await invoke<unknown>('open_local_output_path', { path })
    if (typeof raw !== 'object' || raw === null) {
      return {
        status: 'error',
        path,
        message: 'The desktop shell returned an invalid response when opening the output file.',
      }
    }
    const record = raw as Record<string, unknown>
    const status = record.status
    if (status !== 'opened' && status !== 'unsupported' && status !== 'rejected') {
      return {
        status: 'error',
        path,
        message: 'The desktop shell returned an unrecognized open status.',
      }
    }
    return {
      status,
      path: typeof record.path === 'string' ? record.path : path,
      message: typeof record.message === 'string' ? record.message : null,
    }
  } catch (err) {
    return {
      status: 'error',
      path,
      message: formatInvokeError(err),
    }
  }
}
