import { invoke, isTauri } from '@tauri-apps/api/core'

export type DesktopFileOpenerInvoke = (
  command: 'open_output_in_explorer',
  args: { path: string },
) => Promise<unknown>

export type DesktopFileOpenerResult = { ok: boolean; message: string }

/** Opens a previously validated local output path in Windows Explorer. */
export async function openValidatedOutputInExplorer(
  validatedPath: string,
  invokeImpl?: DesktopFileOpenerInvoke,
): Promise<DesktopFileOpenerResult> {
  try {
    const path = typeof validatedPath === 'string' ? validatedPath.trim() : ''
    if (!path) return { ok: false, message: 'Output path is empty.' }
    if (/^(?:\\\\|\/\/)/.test(path)) {
      return { ok: false, message: 'Network share paths cannot be opened in Explorer.' }
    }
    if (/(^|[\\/])\.\.(?:[\\/]|$)/.test(path)) {
      return { ok: false, message: 'Output path contains a parent-directory traversal segment.' }
    }

    // An injected invoke implementation is used by unit tests and embedding
    // callers; production calls always require the actual Tauri desktop shell.
    if (!invokeImpl && !isTauri()) {
      return { ok: false, message: 'Opening output files is available in the Nirmal Studio desktop app.' }
    }

    await (invokeImpl ?? invoke)('open_output_in_explorer', { path })
    return { ok: true, message: 'Opened in Explorer.' }
  } catch (error) {
    // Tauri `Result<String, String>` commands reject with a raw string, not an Error instance.
    const message = error instanceof Error
      ? error.message
      : typeof error === 'string' && error.trim() ? error.trim() : 'Could not open the output in Explorer.'
    return { ok: false, message }
  }
}
