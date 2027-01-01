# Handoff: s4-desktop-overnight-folder (SA-11-AG2B)

Branch: `t3/sa-11-ag2b-stage-4-overnight-sleep-and` (base `e72885e`). Date: 2027-01-02.

## Summary

Closed the two desktop bridge gaps surfaced in the Stage 3 handoffs (`s3-studio-shell.md` and
`s3-stores-deck-tests.md`) while keeping every touched `.tsx` file under 340 LOC and preserving
all existing exports and security checks.

1. **Native Media Folder Enumeration**
   - `nirmal-studio/src-tauri/src/upscale_picker.rs`:
     - Added `"tif"` to `STILL_IMAGE_EXTENSIONS` and `MEDIA_FILE_EXTENSIONS`.
     - Added `MAX_FOLDER_MEDIA_FILES = 512`.
     - Added `#[tauri::command] pub async fn list_upscale_folder_media(path: String) -> Result<Vec<String>, String>` backed by `spawn_blocking` and `list_folder_media(&path)`.
     - Reuses `inspect_path` (rejects empty, URI, UNC, relative, missing, non-directory, and reparse/symlink paths) plus explicit `Component::ParentDir` rejection.
     - Reads top-level entries via `symlink_metadata` (never following reparse points or subdirectories), filters by `MEDIA_FILE_EXTENSIONS` case-insensitively, sorts deterministically (lowercase primary key, exact UTF-8 tie-break), and truncates at `512`.
     - Added unit tests covering invalid/non-directory rejection, filtering/sorting/non-recursion, deterministic 512-file capping, and unix symlink exclusion.
   - `nirmal-studio/src-tauri/src/lib.rs`: registered `upscale_picker::list_upscale_folder_media`.
   - `nirmal-studio/src/lib/upscalePicker.ts`: added `listUpscaleFolderMedia(folderPath: string): Promise<PickerResult>` while preserving 100% of existing exports.
   - `nirmal-studio/src/layout/MediaBinSidebar.tsx` (283 LOC):
     - Added `isSupportedImagePath`, `isSupportedMediaPath` (covering `.bmp`, `.tif`, `.tiff` alongside `MediaDropzone`'s lists), and `resolveMediaBinPaths` for clean, testable folder resolution.
     - Both picked folders (`kind === 'directory'`) and dropped folders from Explorer (`kind === 'file'` inspected as `directory`, including names containing dots like `season.1`) now enumerate via `listUpscaleFolderMedia` and add files into `stageStore` / `MediaBinSidebar` with clear status notices (including duplicate count, empty folder, reparse-point skip, 512-file cap, and browser-preview fallback).
     - Added unmount guard (`mountedRef`) for async probe/folder resolution updates.

2. **Overnight Mode System Sleep Command**
   - `nirmal-studio/src-tauri/src/lib.rs`:
     - Added `#[tauri::command] async fn request_system_sleep() -> Result<bool, String>` backed by `spawn_blocking` and `invoke_system_sleep`.
     - On `#[cfg(windows)]`, runs `rundll32.exe powrprof.dll,SetSuspendState 0,1,0` with `CREATE_NO_WINDOW` (`0x0800_0000`) only when explicitly invoked by user-armed Overnight Mode; on non-Windows returns a clear unsupported error.
     - Registered `request_system_sleep` in `tauri::generate_handler!`.
     - Extracted `sleep_command_spec()` and `map_sleep_exit()` so Rust unit tests verify command arguments and exit-status mapping without ever invoking system sleep.
   - `nirmal-studio/src/drawers/OvernightQueueDrawer.tsx` (300 LOC):
     - Updated `requestSystemSleep` to invoke `'request_system_sleep'`, treating `false` or thrown errors honestly ("left awake").
     - Guarded `finishOvernight` sleep branch on `overnight.enabled && overnight.postQueueAction === 'sleep'`.
     - Updated the sleep notice to show `data-tone="info"` in Tauri (`isTauri()`) while keeping the `data-tone="warning"` fallback mentioning `PC will stay awake` in plain browser preview.

## Changed files (strictly within owned boundaries)

| Change | File | Lines |
| --- | --- | --- |
| Modified | `nirmal-studio/src-tauri/src/upscale_picker.rs` | 610 |
| Modified | `nirmal-studio/src-tauri/src/lib.rs` | 498 |
| Modified | `nirmal-studio/src/lib/upscalePicker.ts` | 100 |
| Modified | `nirmal-studio/src/layout/MediaBinSidebar.tsx` | 283 |
| Modified | `nirmal-studio/src/drawers/OvernightQueueDrawer.tsx` | 300 |
| New | `nirmal-studio/tests/overnightAndFolderPicker.test.ts` | 270 |
| New | `docs/handoffs/s4-desktop-overnight-folder.md` | this file |

## Commands and results

| Command | Exit | Result |
| --- | --- | --- |
| `cargo test --lib` (`NIRMAL_CORE_PYTHON=F:\Nirmal\.venv\Scripts\python.exe`) in `nirmal-studio/src-tauri` | `0` | `50 passed; 0 failed; 1 ignored` (6.32 s), including all 5 new tests for `list_folder_media`, `sleep_command_spec`, and `sleep_exit_mapping` |
| `tsc --noEmit` (temporary junction to `F:\Nirmal\nirmal-studio\node_modules`, removed before commit) | `0` | No errors |
| `node --test tests/overnightAndFolderPicker.test.ts` | `0` | `10/10 pass` |
| `node --test tests/overnightAndFolderPicker.test.ts tests/overnightQueueDrawer.test.ts` | `1` | `28/29 pass, 1 fail` — see out-of-scope note below |

## Out-of-scope follow-up for orchestrator

- `nirmal-studio/tests/overnightQueueDrawer.test.ts:225` is outside this task's strict file
  boundaries and still asserts the old Stage 3 placeholder command name:
  - Actual: `['request_system_sleep']`
  - Expected: `['sleep_system']`
  - All other 18/19 tests in `tests/overnightQueueDrawer.test.ts` pass (including the browser-preview
    warning check `/PC will stay awake/`). Update line 225 to `'request_system_sleep'` after merge.

## Not verified

- Real Windows sleep suspension (`rundll32.exe powrprof.dll,SetSuspendState 0,1,0`) was intentionally never invoked in automated tests.
- Live Tauri Explorer drag-and-drop and native folder picker dialogs were not exercised inside a running desktop shell.
