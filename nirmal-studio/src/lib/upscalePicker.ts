import { invoke, isTauri } from '@tauri-apps/api/core'

export type PickerStatus = 'selected' | 'cancelled' | 'unsupported' | 'unavailable' | 'error'
export type SourcePathKind = 'file' | 'directory' | 'missing' | 'invalid'

export interface PickerResult {
  status: PickerStatus
  paths: string[]
  message: string | null
}

export interface SourcePathInspection {
  path: string
  is_absolute: boolean
  exists: boolean
  kind: SourcePathKind
  is_reparse_point: boolean
  note: string | null
}

const unavailableMessage = 'Native file and folder pickers are available only in the Nirmal Studio desktop shell.'

function unavailablePicker(): PickerResult {
  return { status: 'unavailable', paths: [], message: unavailableMessage }
}

function errorPicker(error: unknown): PickerResult {
  const message = error instanceof Error ? error.message : String(error)
  return { status: 'error', paths: [], message: message || 'The native picker could not be opened.' }
}

export async function pickUpscaleFiles(title?: string): Promise<PickerResult> {
  if (!isTauri()) return unavailablePicker()
  try {
    return await invoke<PickerResult>('pick_upscale_files', { title: title ?? null })
  } catch (error) {
    return errorPicker(error)
  }
}

export async function pickUpscaleFolder(title?: string): Promise<PickerResult> {
  if (!isTauri()) return unavailablePicker()
  try {
    return await invoke<PickerResult>('pick_upscale_folder', { title: title ?? null })
  } catch (error) {
    return errorPicker(error)
  }
}

export async function pickOutputDirectory(title?: string): Promise<PickerResult> {
  if (!isTauri()) return unavailablePicker()
  try {
    return await invoke<PickerResult>('pick_output_directory', { title: title ?? null })
  } catch (error) {
    return errorPicker(error)
  }
}

export async function listUpscaleFolderMedia(folderPath: string): Promise<PickerResult> {
  if (!isTauri()) return unavailablePicker()
  const trimmed = folderPath.trim()
  if (!trimmed) {
    return { status: 'error', paths: [], message: 'Folder path is empty.' }
  }
  try {
    const paths = await invoke<string[]>('list_upscale_folder_media', { path: trimmed })
    return {
      status: 'selected',
      paths,
      message: paths.length === 0 ? 'No supported media files found in this folder.' : null,
    }
  } catch (error) {
    return errorPicker(error)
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
      note: unavailableMessage,
    }
  }
  try {
    return await invoke<SourcePathInspection>('inspect_upscale_source_path', { path })
  } catch (error) {
    return {
      path,
      is_absolute: false,
      exists: false,
      kind: 'invalid',
      is_reparse_point: false,
      note: error instanceof Error ? error.message : String(error),
    }
  }
}
