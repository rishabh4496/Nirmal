//! Native file/folder pickers and non-authoritative source path inspection for
//! the Nirmal Studio upscaler workflow.
//!
//! Registration snippet for `src-tauri/src/lib.rs`:
//! ```ignore
//! mod upscale_picker;
//!
//! // inside tauri::Builder::default().invoke_handler(...)
//! .invoke_handler(tauri::generate_handler![
//!     get_shell_status,
//!     upscale_picker::pick_upscale_files,
//!     upscale_picker::pick_upscale_folder,
//!     upscale_picker::pick_output_directory,
//!     upscale_picker::inspect_upscale_source_path,
//! ])
//! ```

use serde::Serialize;
use std::io::ErrorKind;
use std::path::Path;

const NON_AUTHORITATIVE_NOTE: &str =
    "Non-authoritative local metadata check only; does not probe codec, color space, or SDR BT.709 compliance.";
const REPARSE_POINT_NOTE_PREFIX: &str = "Reparse point/symlink detected and not followed. ";
#[cfg(any(target_os = "windows", test))]
const PICKER_STATUS_SELECTED: &str = "NIRMAL_PICKER_STATUS=SELECTED";
#[cfg(any(target_os = "windows", test))]
const PICKER_STATUS_CANCELLED: &str = "NIRMAL_PICKER_STATUS=CANCELLED";
#[cfg(any(target_os = "windows", test))]
const MAX_TITLE_CHARS: usize = 160;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(target_os = "windows")]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

#[cfg(target_os = "windows")]
const OPEN_FILES_SCRIPT: &str = r#"
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$owner = New-Object System.Windows.Forms.Form
$dialog = New-Object System.Windows.Forms.OpenFileDialog
try {
    $owner.TopMost = $true
    $owner.ShowInTaskbar = $false
    $dialog.Title = if ([string]::IsNullOrWhiteSpace($env:NIRMAL_PICKER_TITLE)) { 'Select video files to upscale' } else { $env:NIRMAL_PICKER_TITLE }
    $dialog.Filter = 'Video files (*.mp4;*.mkv;*.mov;*.avi;*.webm;*.m4v;*.ts;*.m2ts;*.wmv)|*.mp4;*.mkv;*.mov;*.avi;*.webm;*.m4v;*.ts;*.m2ts;*.wmv|All files (*.*)|*.*'
    $dialog.Multiselect = $true
    $dialog.CheckFileExists = $true
    $dialog.RestoreDirectory = $true
    $result = $dialog.ShowDialog($owner)
    if ($result -eq [System.Windows.Forms.DialogResult]::OK) {
        [Console]::Out.WriteLine('NIRMAL_PICKER_STATUS=SELECTED')
        foreach ($selectedPath in $dialog.FileNames) {
            [Console]::Out.WriteLine($selectedPath)
        }
    } else {
        [Console]::Out.WriteLine('NIRMAL_PICKER_STATUS=CANCELLED')
    }
} finally {
    $dialog.Dispose()
    $owner.Dispose()
}
"#;

#[cfg(target_os = "windows")]
const PICK_SOURCE_FOLDER_SCRIPT: &str = r#"
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$owner = New-Object System.Windows.Forms.Form
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
try {
    $owner.TopMost = $true
    $owner.ShowInTaskbar = $false
    $dialog.Description = if ([string]::IsNullOrWhiteSpace($env:NIRMAL_PICKER_TITLE)) { 'Select source folder to upscale' } else { $env:NIRMAL_PICKER_TITLE }
    $dialog.ShowNewFolderButton = $false
    $result = $dialog.ShowDialog($owner)
    if ($result -eq [System.Windows.Forms.DialogResult]::OK -and -not [string]::IsNullOrWhiteSpace($dialog.SelectedPath)) {
        [Console]::Out.WriteLine('NIRMAL_PICKER_STATUS=SELECTED')
        [Console]::Out.WriteLine($dialog.SelectedPath)
    } else {
        [Console]::Out.WriteLine('NIRMAL_PICKER_STATUS=CANCELLED')
    }
} finally {
    $dialog.Dispose()
    $owner.Dispose()
}
"#;

#[cfg(target_os = "windows")]
const PICK_OUTPUT_DIRECTORY_SCRIPT: &str = r#"
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$owner = New-Object System.Windows.Forms.Form
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
try {
    $owner.TopMost = $true
    $owner.ShowInTaskbar = $false
    $dialog.Description = if ([string]::IsNullOrWhiteSpace($env:NIRMAL_PICKER_TITLE)) { 'Select output directory' } else { $env:NIRMAL_PICKER_TITLE }
    $dialog.ShowNewFolderButton = $true
    $result = $dialog.ShowDialog($owner)
    if ($result -eq [System.Windows.Forms.DialogResult]::OK -and -not [string]::IsNullOrWhiteSpace($dialog.SelectedPath)) {
        [Console]::Out.WriteLine('NIRMAL_PICKER_STATUS=SELECTED')
        [Console]::Out.WriteLine($dialog.SelectedPath)
    } else {
        [Console]::Out.WriteLine('NIRMAL_PICKER_STATUS=CANCELLED')
    }
} finally {
    $dialog.Dispose()
    $owner.Dispose()
}
"#;

/// Outcome status returned by the native picker commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PickerStatus {
    Selected,
    Cancelled,
    Unsupported,
}

/// Response payload returned by the native file and folder picker commands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PickerResult {
    pub status: PickerStatus,
    pub paths: Vec<String>,
    pub message: Option<String>,
}

/// Filesystem kind reported by non-authoritative source path inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SourcePathKind {
    File,
    Directory,
    Missing,
    Invalid,
}

/// Result of inspecting a candidate local source path without following symlinks
/// or reparse points. This check never probes media streams, codecs, or color metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SourcePathInspection {
    pub path: String,
    pub is_absolute: bool,
    pub exists: bool,
    pub kind: SourcePathKind,
    pub is_reparse_point: bool,
    pub note: String,
}

/// Opens a native multi-select video file picker on a blocking worker thread.
///
/// On Windows this launches PowerShell (`-NoProfile -STA -Command`) with a fixed
/// WinForms `OpenFileDialog` script and `CREATE_NO_WINDOW`. Any caller-supplied
/// title is passed solely through the `NIRMAL_PICKER_TITLE` environment variable.
#[tauri::command]
pub async fn pick_upscale_files(title: Option<String>) -> Result<PickerResult, String> {
    tauri::async_runtime::spawn_blocking(move || run_open_files_picker(title))
        .await
        .map_err(|err| format!("Failed to join file picker task: {err}"))?
}

/// Opens a native source folder picker on a blocking worker thread.
///
/// On Windows this launches PowerShell (`-NoProfile -STA -Command`) with a fixed
/// WinForms `FolderBrowserDialog` script and `CREATE_NO_WINDOW`. Any caller-supplied
/// title is passed solely through the `NIRMAL_PICKER_TITLE` environment variable.
#[tauri::command]
pub async fn pick_upscale_folder(title: Option<String>) -> Result<PickerResult, String> {
    tauri::async_runtime::spawn_blocking(move || run_source_folder_picker(title))
        .await
        .map_err(|err| format!("Failed to join folder picker task: {err}"))?
}

/// Opens a native output directory picker on a blocking worker thread.
///
/// Allows creating a new folder in the dialog. On Windows this launches PowerShell
/// (`-NoProfile -STA -Command`) with a fixed WinForms `FolderBrowserDialog` script
/// and `CREATE_NO_WINDOW`. Any caller-supplied title is passed solely through the
/// `NIRMAL_PICKER_TITLE` environment variable.
#[tauri::command]
pub async fn pick_output_directory(title: Option<String>) -> Result<PickerResult, String> {
    tauri::async_runtime::spawn_blocking(move || run_output_directory_picker(title))
        .await
        .map_err(|err| format!("Failed to join output directory picker task: {err}"))?
}

/// Outcome status returned by opening a local verified output file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenPathStatus {
    Opened,
    Unsupported,
    Rejected,
}

/// Response payload returned when opening a finalized local output file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OpenPathResult {
    pub status: OpenPathStatus,
    pub path: String,
    pub message: Option<String>,
}

/// Opens an existing local regular file (such as a verified part or partial output)
/// with the system default handler. Rejects empty paths, NUL bytes, URI schemes,
/// UNC/network prefixes, relative paths, missing files, directories, and reparse points.
///
/// On Windows, the path is passed strictly via the `NIRMAL_OPEN_PATH` environment
/// variable to `Invoke-Item -LiteralPath` with `CREATE_NO_WINDOW`.
#[tauri::command]
pub async fn open_local_output_path(path: String) -> Result<OpenPathResult, String> {
    tauri::async_runtime::spawn_blocking(move || open_local_output_path_inner(path))
        .await
        .map_err(|err| format!("Failed to join open output task: {err}"))?
}

fn validate_openable_output_path(path: &str) -> Result<(), &'static str> {
    validate_local_absolute_path(path)?;
    let path_ref = Path::new(path);
    let metadata = match std::fs::symlink_metadata(path_ref) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return Err("Output file does not exist on disk.");
        }
        Err(_) => {
            return Err("Output file metadata could not be read.");
        }
    };
    if is_metadata_reparse_point(&metadata) {
        return Err("Refusing to open a symlink or reparse point.");
    }
    if !metadata.file_type().is_file() {
        return Err("Only regular local files can be opened from the part/output view.");
    }
    Ok(())
}

#[cfg(target_os = "windows")]
const OPEN_LOCAL_FILE_SCRIPT: &str = r#"
$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($env:NIRMAL_OPEN_PATH)) {
    throw 'NIRMAL_OPEN_PATH is empty.'
}
if (-not (Test-Path -LiteralPath $env:NIRMAL_OPEN_PATH -PathType Leaf)) {
    throw 'Output file was not found.'
}
Invoke-Item -LiteralPath $env:NIRMAL_OPEN_PATH
"#;

#[cfg(target_os = "windows")]
fn open_local_output_path_inner(path: String) -> Result<OpenPathResult, String> {
    if let Err(reason) = validate_openable_output_path(&path) {
        return Ok(OpenPathResult {
            status: OpenPathStatus::Rejected,
            path,
            message: Some(reason.to_string()),
        });
    }

    use std::os::windows::process::CommandExt;
    use std::process::Command;

    let output = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", OPEN_LOCAL_FILE_SCRIPT])
        .env("NIRMAL_OPEN_PATH", &path)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|err| format!("Failed to launch Windows file opener: {err}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let detail = if stderr.is_empty() {
            format!("exit status {}", output.status)
        } else {
            stderr
        };
        return Err(format!("Failed to open output file ({detail})."));
    }

    Ok(OpenPathResult {
        status: OpenPathStatus::Opened,
        path,
        message: None,
    })
}

#[cfg(not(target_os = "windows"))]
fn open_local_output_path_inner(path: String) -> Result<OpenPathResult, String> {
    if let Err(reason) = validate_openable_output_path(&path) {
        return Ok(OpenPathResult {
            status: OpenPathStatus::Rejected,
            path,
            message: Some(reason.to_string()),
        });
    }

    Ok(OpenPathResult {
        status: OpenPathStatus::Unsupported,
        path,
        message: Some(
            "Opening local output files is currently supported only on Windows.".to_string(),
        ),
    })
}

/// Performs a pure local filesystem metadata check on `path` without following
/// symlinks, junctions, or other reparse points.
///
/// Rejects empty paths, NUL bytes, URI schemes (e.g. `http://`), UNC/network-like
/// prefixes (`\\` or `//`), and non-absolute paths. This check is explicitly
/// non-authoritative and does not probe codec, color space, or SDR BT.709 compliance.
#[tauri::command]
pub fn inspect_upscale_source_path(path: String) -> SourcePathInspection {
    inspect_path_inner(path)
}

#[cfg(target_os = "windows")]
fn run_open_files_picker(title: Option<String>) -> Result<PickerResult, String> {
    run_powershell_picker(
        OPEN_FILES_SCRIPT,
        &sanitize_picker_title(title, "Select video files to upscale"),
    )
}

#[cfg(not(target_os = "windows"))]
fn run_open_files_picker(_title: Option<String>) -> Result<PickerResult, String> {
    Ok(PickerResult {
        status: PickerStatus::Unsupported,
        paths: Vec::new(),
        message: Some(
            "Native file and folder pickers are currently supported only on Windows.".to_string(),
        ),
    })
}

#[cfg(target_os = "windows")]
fn run_source_folder_picker(title: Option<String>) -> Result<PickerResult, String> {
    run_powershell_picker(
        PICK_SOURCE_FOLDER_SCRIPT,
        &sanitize_picker_title(title, "Select source folder to upscale"),
    )
}

#[cfg(not(target_os = "windows"))]
fn run_source_folder_picker(_title: Option<String>) -> Result<PickerResult, String> {
    Ok(PickerResult {
        status: PickerStatus::Unsupported,
        paths: Vec::new(),
        message: Some(
            "Native file and folder pickers are currently supported only on Windows.".to_string(),
        ),
    })
}

#[cfg(target_os = "windows")]
fn run_output_directory_picker(title: Option<String>) -> Result<PickerResult, String> {
    run_powershell_picker(
        PICK_OUTPUT_DIRECTORY_SCRIPT,
        &sanitize_picker_title(title, "Select output directory"),
    )
}

#[cfg(not(target_os = "windows"))]
fn run_output_directory_picker(_title: Option<String>) -> Result<PickerResult, String> {
    Ok(PickerResult {
        status: PickerStatus::Unsupported,
        paths: Vec::new(),
        message: Some(
            "Native file and folder pickers are currently supported only on Windows.".to_string(),
        ),
    })
}

#[cfg(target_os = "windows")]
fn run_powershell_picker(script: &str, title: &str) -> Result<PickerResult, String> {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    let output = Command::new("powershell.exe")
        .args(["-NoProfile", "-STA", "-Command", script])
        .env("NIRMAL_PICKER_TITLE", title)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|err| format!("Failed to launch native Windows picker dialog: {err}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        return if detail.is_empty() {
            Err(format!(
                "Native Windows picker exited with status {}.",
                output.status
            ))
        } else {
            Err(format!(
                "Native Windows picker failed ({}): {detail}",
                output.status
            ))
        };
    }

    let stdout = String::from_utf8(output.stdout)
        .map_err(|_| "Native Windows picker returned non-UTF-8 output.".to_string())?;

    parse_picker_output(&stdout)
}

#[cfg(any(target_os = "windows", test))]
fn sanitize_picker_title(title: Option<String>, default_title: &str) -> String {
    match title {
        Some(raw) => {
            let cleaned: String = raw
                .chars()
                .filter(|ch| !ch.is_control())
                .take(MAX_TITLE_CHARS)
                .collect();
            let trimmed = cleaned.trim();
            if trimmed.is_empty() {
                default_title.to_string()
            } else {
                trimmed.to_string()
            }
        }
        None => default_title.to_string(),
    }
}

#[cfg(any(target_os = "windows", test))]
fn parse_picker_output(stdout: &str) -> Result<PickerResult, String> {
    let trimmed_bom = stdout.strip_prefix('\u{feff}').unwrap_or(stdout);
    let mut lines = trimmed_bom
        .lines()
        .map(|line| line.trim_end_matches('\r'))
        .filter(|line| !line.is_empty());

    let Some(marker) = lines.next() else {
        return Err("Native picker did not return a status marker.".to_string());
    };

    match marker {
        PICKER_STATUS_CANCELLED => Ok(PickerResult {
            status: PickerStatus::Cancelled,
            paths: Vec::new(),
            message: None,
        }),
        PICKER_STATUS_SELECTED => {
            let paths: Vec<String> = lines.map(ToOwned::to_owned).collect();
            if paths.is_empty() {
                Err("Native picker reported selection with no paths.".to_string())
            } else {
                Ok(PickerResult {
                    status: PickerStatus::Selected,
                    paths,
                    message: None,
                })
            }
        }
        _ => Err("Native picker returned an unexpected status marker.".to_string()),
    }
}

fn has_uri_scheme(value: &str) -> bool {
    let Some(sep_idx) = value.find("://") else {
        return false;
    };
    if sep_idx == 0 {
        return false;
    }
    let mut chars = value[..sep_idx].chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '.' | '-'))
}

fn is_windows_drive_absolute(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
}

fn is_posix_absolute(value: &str) -> bool {
    value.starts_with('/') && !value.starts_with("//")
}

fn validate_local_absolute_path(value: &str) -> Result<(), &'static str> {
    if value.trim().is_empty() {
        return Err("Path cannot be empty.");
    }
    if value.contains('\0') {
        return Err("Path cannot contain NUL characters.");
    }
    if has_uri_scheme(value) {
        return Err("URI schemes are not accepted; provide a local absolute path.");
    }
    if value.starts_with("\\\\") || value.starts_with("//") {
        return Err("UNC or network-prefixed paths are not allowed.");
    }
    if cfg!(target_os = "windows") {
        if !is_windows_drive_absolute(value) {
            return Err("Path must be an absolute local Windows path (e.g. C:\\media\\clip.mp4).");
        }
    } else if !is_windows_drive_absolute(value) && !is_posix_absolute(value) {
        return Err("Path must be an absolute local path.");
    }
    Ok(())
}

fn invalid_inspection(path: String, is_absolute: bool, reason: &str) -> SourcePathInspection {
    SourcePathInspection {
        path,
        is_absolute,
        exists: false,
        kind: SourcePathKind::Invalid,
        is_reparse_point: false,
        note: format!("{reason} {NON_AUTHORITATIVE_NOTE}"),
    }
}

fn is_metadata_reparse_point(metadata: &std::fs::Metadata) -> bool {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::fs::MetadataExt;
        (metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            || metadata.file_type().is_symlink()
    }
    #[cfg(not(target_os = "windows"))]
    {
        metadata.file_type().is_symlink()
    }
}

fn inspect_path_inner(path: String) -> SourcePathInspection {
    if let Err(reason) = validate_local_absolute_path(&path) {
        return invalid_inspection(path, false, reason);
    }

    let path_ref = Path::new(&path);
    match std::fs::symlink_metadata(path_ref) {
        Ok(metadata) => {
            let is_reparse_point = is_metadata_reparse_point(&metadata);
            let file_type = metadata.file_type();
            let kind = if file_type.is_dir() {
                SourcePathKind::Directory
            } else if file_type.is_file() {
                SourcePathKind::File
            } else {
                SourcePathKind::Invalid
            };
            let note = if is_reparse_point {
                format!("{REPARSE_POINT_NOTE_PREFIX}{NON_AUTHORITATIVE_NOTE}")
            } else {
                NON_AUTHORITATIVE_NOTE.to_string()
            };
            SourcePathInspection {
                path,
                is_absolute: true,
                exists: true,
                kind,
                is_reparse_point,
                note,
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => SourcePathInspection {
            path,
            is_absolute: true,
            exists: false,
            kind: SourcePathKind::Missing,
            is_reparse_point: false,
            note: format!("Path does not exist locally. {NON_AUTHORITATIVE_NOTE}"),
        },
        Err(err) => invalid_inspection(
            path,
            true,
            &format!("Local metadata inspection failed ({:?}).", err.kind()),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_and_whitespace_paths() {
        for raw in ["", "   ", "\t\n"] {
            let res = inspect_upscale_source_path(raw.to_string());
            assert_eq!(res.kind, SourcePathKind::Invalid);
            assert!(!res.is_absolute);
            assert!(!res.exists);
            assert!(!res.is_reparse_point);
            assert!(res.note.contains("Non-authoritative"));
            assert!(res.note.contains("SDR BT.709"));
        }
    }

    #[test]
    fn rejects_uri_schemes() {
        for raw in [
            "http://example.com/video.mp4",
            "https://example.com/video.mp4",
            "file:///C:/media/clip.mp4",
            "s3://bucket/video.mkv",
            "custom+scheme://host/item",
        ] {
            let res = inspect_upscale_source_path(raw.to_string());
            assert_eq!(res.kind, SourcePathKind::Invalid, "expected invalid for {raw}");
            assert!(!res.is_absolute);
            assert!(!res.exists);
        }
    }

    #[test]
    fn rejects_unc_and_network_prefixed_paths() {
        for raw in [
            r"\\server\share\video.mp4",
            r"\\?\C:\media\video.mp4",
            "//server/share/video.mp4",
        ] {
            let res = inspect_upscale_source_path(raw.to_string());
            assert_eq!(res.kind, SourcePathKind::Invalid, "expected invalid for {raw}");
            assert!(!res.is_absolute);
            assert!(!res.exists);
        }
    }

    #[test]
    fn rejects_relative_paths() {
        for raw in ["clip.mp4", "media/clip.mp4", r"C:relative.mp4", r"\root-relative.mp4"] {
            let res = inspect_upscale_source_path(raw.to_string());
            assert_eq!(res.kind, SourcePathKind::Invalid, "expected invalid for {raw}");
            assert!(!res.is_absolute);
            assert!(!res.exists);
        }
    }

    #[test]
    fn rejects_nul_byte_in_path() {
        let res = inspect_upscale_source_path("C:\\media\\clip\0.mp4".to_string());
        assert_eq!(res.kind, SourcePathKind::Invalid);
        assert!(!res.is_absolute);
        assert!(!res.exists);
    }

    #[test]
    fn reports_missing_absolute_path() {
        let temp_dir = std::env::temp_dir();
        let candidate = temp_dir.join("nirmal_definitely_missing_source_9c4e7f81.mkv");
        let path_str = candidate.to_string_lossy().to_string();
        let res = inspect_upscale_source_path(path_str.clone());
        assert_eq!(res.path, path_str);
        assert!(res.is_absolute);
        assert!(!res.exists);
        assert_eq!(res.kind, SourcePathKind::Missing);
        assert!(!res.is_reparse_point);
        assert!(res.note.contains("Non-authoritative"));
    }

    #[test]
    fn inspects_existing_temp_directory() {
        let temp_dir = std::env::temp_dir();
        let path_str = temp_dir.to_string_lossy().to_string();
        let res = inspect_upscale_source_path(path_str.clone());
        assert_eq!(res.path, path_str);
        assert!(res.is_absolute);
        assert!(res.exists);
        assert_eq!(res.kind, SourcePathKind::Directory);
        assert!(res.note.contains("Non-authoritative"));
    }

    #[test]
    fn picker_result_shape_and_parsing() {
        let cancelled = parse_picker_output("\u{feff}NIRMAL_PICKER_STATUS=CANCELLED\r\n").unwrap();
        assert_eq!(
            cancelled,
            PickerResult {
                status: PickerStatus::Cancelled,
                paths: Vec::new(),
                message: None,
            }
        );

        let selected = parse_picker_output(
            "NIRMAL_PICKER_STATUS=SELECTED\r\nF:\\media\\a.mkv\r\nF:\\media\\日本語.mp4\r\n",
        )
        .unwrap();
        assert_eq!(
            selected,
            PickerResult {
                status: PickerStatus::Selected,
                paths: vec![
                    "F:\\media\\a.mkv".to_string(),
                    "F:\\media\\日本語.mp4".to_string(),
                ],
                message: None,
            }
        );

        assert!(parse_picker_output("NIRMAL_PICKER_STATUS=SELECTED\r\n").is_err());
        assert!(parse_picker_output("").is_err());
        assert!(parse_picker_output("UNEXPECTED").is_err());
    }

    #[test]
    fn sanitizes_picker_title_safely() {
        assert_eq!(
            sanitize_picker_title(None, "Default"),
            "Default".to_string()
        );
        assert_eq!(
            sanitize_picker_title(Some("  \r\n\0  ".to_string()), "Default"),
            "Default".to_string()
        );
        assert_eq!(
            sanitize_picker_title(Some("Choose\r\nClips\0Now".to_string()), "Default"),
            "ChooseClipsNow".to_string()
        );
        let long = "a".repeat(250);
        assert_eq!(
            sanitize_picker_title(Some(long), "Default").chars().count(),
            MAX_TITLE_CHARS
        );
    }

    #[test]
    fn platform_path_helpers_match_expected_forms() {
        assert!(is_windows_drive_absolute(r"C:\media\clip.mp4"));
        assert!(is_windows_drive_absolute("D:/media/clip.mp4"));
        assert!(!is_windows_drive_absolute("C:media\\clip.mp4"));
        assert!(!is_windows_drive_absolute(r"\media\clip.mp4"));
        assert!(is_posix_absolute("/media/clip.mp4"));
        assert!(!is_posix_absolute("//server/share"));
        assert!(!has_uri_scheme(r"C:\media\clip.mp4"));
        assert!(has_uri_scheme("http://127.0.0.1:8000/file"));
    }

    #[test]
    fn open_output_path_rejects_unsafe_and_missing_paths() {
        for raw in [
            "",
            "clip.mp4",
            "http://example.com/clip.mp4",
            "file:///C:/media/clip.mp4",
            r"\\server\share\clip.mp4",
            "C:\\media\\bad\0.mp4",
        ] {
            assert!(
                validate_openable_output_path(raw).is_err(),
                "expected rejection for {raw}"
            );
        }

        let temp_dir = std::env::temp_dir();
        assert!(
            validate_openable_output_path(&temp_dir.to_string_lossy()).is_err(),
            "directories should be rejected by regular-file opener"
        );

        let missing = temp_dir.join("nirmal_missing_output_part_5f2a9c10.mkv");
        assert!(validate_openable_output_path(&missing.to_string_lossy()).is_err());

        let existing = temp_dir.join("nirmal_test_open_output_5f2a9c10.mkv");
        std::fs::write(&existing, b"test").expect("write temp file");
        let res = validate_openable_output_path(&existing.to_string_lossy());
        let _ = std::fs::remove_file(&existing);
        assert!(res.is_ok(), "existing regular absolute file should be allowed");
    }
}
