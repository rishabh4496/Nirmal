//! Native picker commands and non-authoritative local source-path inspection.
//!
//! The caller must still let nirmal-core perform authoritative validation and
//! media probing. This module only returns paths and filesystem metadata.

use serde::Serialize;
use std::path::{Path, PathBuf};

#[cfg(windows)]
const HIDDEN_CONSOLE_FLAG: u32 = 0x0800_0000;
#[cfg(windows)]
const PICKER_TITLE_ENV: &str = "NIRMAL_PICKER_TITLE";

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PickerResult {
    pub status: String,
    pub paths: Vec<String>,
    pub message: Option<String>,
}

impl PickerResult {
    fn selected(paths: Vec<String>) -> Self {
        Self {
            status: "selected".to_owned(),
            paths,
            message: None,
        }
    }

    fn cancelled() -> Self {
        Self {
            status: "cancelled".to_owned(),
            paths: Vec::new(),
            message: None,
        }
    }

    #[cfg(not(windows))]
    fn unsupported(message: impl Into<String>) -> Self {
        Self {
            status: "unsupported".to_owned(),
            paths: Vec::new(),
            message: Some(message.into()),
        }
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct SourcePathInspection {
    pub path: String,
    pub is_absolute: bool,
    pub exists: bool,
    pub kind: String,
    pub is_reparse_point: bool,
    pub note: Option<String>,
}

/// Opens the native multi-select video file picker without blocking Tauri's UI thread.
#[tauri::command]
pub async fn pick_upscale_files(title: Option<String>) -> Result<PickerResult, String> {
    tauri::async_runtime::spawn_blocking(move || pick_files_blocking(title))
        .await
        .map_err(|error| format!("File picker task failed: {error}"))?
}

/// Opens the native source-folder picker without blocking Tauri's UI thread.
#[tauri::command]
pub async fn pick_upscale_folder(title: Option<String>) -> Result<PickerResult, String> {
    tauri::async_runtime::spawn_blocking(move || pick_folder_blocking(title, false))
        .await
        .map_err(|error| format!("Folder picker task failed: {error}"))?
}

/// Opens the native output-directory picker without blocking Tauri's UI thread.
#[tauri::command]
pub async fn pick_output_directory(title: Option<String>) -> Result<PickerResult, String> {
    tauri::async_runtime::spawn_blocking(move || pick_folder_blocking(title, true))
        .await
        .map_err(|error| format!("Output-directory picker task failed: {error}"))?
}

/// Inspects local path metadata only; it does not probe media or follow reparse points.
#[tauri::command]
pub fn inspect_upscale_source_path(path: String) -> SourcePathInspection {
    inspect_path(&path)
}

fn pick_files_blocking(title: Option<String>) -> Result<PickerResult, String> {
    #[cfg(windows)]
    {
        run_windows_picker(
            title.or_else(|| Some("Choose videos to process".to_owned())),
            WINDOWS_FILE_PICKER_SCRIPT,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = title;
        Ok(PickerResult::unsupported(
            "Native video file picker is currently supported only on Windows.",
        ))
    }
}

fn pick_folder_blocking(title: Option<String>, output: bool) -> Result<PickerResult, String> {
    #[cfg(windows)]
    {
        let default_title = if output {
            "Choose an output folder"
        } else {
            "Choose a source folder"
        };
        run_windows_picker(
            title.or_else(|| Some(default_title.to_owned())),
            WINDOWS_FOLDER_PICKER_SCRIPT,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = title;
        Ok(PickerResult::unsupported(
            "Native folder picker is currently supported only on Windows.",
        ))
    }
}

fn inspect_path(path: &str) -> SourcePathInspection {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return invalid_path(path, "Path is empty.");
    }
    if has_uri_scheme(trimmed) {
        return invalid_path(path, "URI paths are not local filesystem paths.");
    }
    if trimmed.starts_with("\\\\") || trimmed.starts_with("//") {
        return invalid_path(path, "UNC and network paths are not accepted.");
    }

    let path_buf = PathBuf::from(trimmed);
    let is_absolute = path_buf.is_absolute();
    if !is_absolute {
        return SourcePathInspection {
            path: path.to_owned(),
            is_absolute: false,
            exists: false,
            kind: "invalid".to_owned(),
            is_reparse_point: false,
            note: Some("Path must be absolute.".to_owned()),
        };
    }

    let mut current = PathBuf::new();
    let mut final_metadata = None;
    for component in path_buf.components() {
        current.push(component.as_os_str());
        if matches!(component, std::path::Component::Prefix(_)) {
            continue;
        }
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) => {
                if is_reparse_point(&current, &metadata) {
                    return SourcePathInspection {
                        path: path.to_owned(),
                        is_absolute,
                        exists: true,
                        kind: "invalid".to_owned(),
                        is_reparse_point: true,
                        note: Some(
                            "Reparse points and symbolic links are not followed.".to_owned(),
                        ),
                    };
                }
                final_metadata = Some(metadata);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return SourcePathInspection {
                    path: path.to_owned(),
                    is_absolute,
                    exists: false,
                    kind: "missing".to_owned(),
                    is_reparse_point: false,
                    note: Some("Path does not exist. Media probing has not run.".to_owned()),
                };
            }
            Err(error) => {
                return SourcePathInspection {
                    path: path.to_owned(),
                    is_absolute,
                    exists: false,
                    kind: "invalid".to_owned(),
                    is_reparse_point: false,
                    note: Some(format!("Path metadata could not be read: {error}")),
                };
            }
        }
    }

    match final_metadata {
        Some(metadata) => {
            let kind = if metadata.file_type().is_file() {
                "file"
            } else if metadata.file_type().is_dir() {
                "directory"
            } else {
                "invalid"
            };
            let note = if kind == "invalid" {
                Some("Path is not a regular file or directory.".to_owned())
            } else {
                Some(
                    "Local metadata check only; media and color profile are not probed.".to_owned(),
                )
            };
            SourcePathInspection {
                path: path.to_owned(),
                is_absolute,
                exists: true,
                kind: kind.to_owned(),
                is_reparse_point: false,
                note,
            }
        }
        None => SourcePathInspection {
            path: path.to_owned(),
            is_absolute,
            exists: false,
            kind: "missing".to_owned(),
            is_reparse_point: false,
            note: Some("Path does not exist. Media probing has not run.".to_owned()),
        },
    }
}

fn invalid_path(path: &str, note: &str) -> SourcePathInspection {
    SourcePathInspection {
        path: path.to_owned(),
        is_absolute: false,
        exists: false,
        kind: "invalid".to_owned(),
        is_reparse_point: false,
        note: Some(note.to_owned()),
    }
}

fn has_uri_scheme(value: &str) -> bool {
    let Some((scheme, _)) = value.split_once("://") else {
        return false;
    };
    !scheme.is_empty()
        && scheme.chars().enumerate().all(|(index, ch)| {
            ch.is_ascii_alphanumeric() || (index > 0 && matches!(ch, '+' | '.' | '-'))
        })
        && scheme
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_alphabetic())
}

#[cfg(windows)]
fn is_reparse_point(path: &Path, metadata: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    let _ = path;
    metadata.file_type().is_symlink() || metadata.file_attributes() & 0x0400 != 0
}

#[cfg(not(windows))]
fn is_reparse_point(path: &Path, metadata: &std::fs::Metadata) -> bool {
    let _ = path;
    metadata.file_type().is_symlink()
}

#[cfg(windows)]
fn run_windows_picker(title: Option<String>, script: &str) -> Result<PickerResult, String> {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    let output = Command::new("powershell.exe")
        .args(["-NoProfile", "-STA", "-Command", script])
        .env(PICKER_TITLE_ENV, title.unwrap_or_default())
        .creation_flags(HIDDEN_CONSOLE_FLAG)
        .output()
        .map_err(|error| format!("Could not start the native picker: {error}"))?;
    if !output.status.success() {
        let detail = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(if detail.is_empty() {
            format!("Native picker exited with status {}.", output.status)
        } else {
            format!("Native picker failed: {detail}")
        });
    }

    let stdout = String::from_utf8(output.stdout)
        .map_err(|_| "Native picker returned non-UTF-8 path data.".to_owned())?;
    let mut lines = stdout.lines();
    match lines.next().unwrap_or_default() {
        "__CANCELLED__" => Ok(PickerResult::cancelled()),
        "__SELECTED__" => {
            let paths = lines
                .map(str::trim_end)
                .filter(|path| !path.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>();
            if paths.is_empty() {
                Err("Native picker reported selection without a path.".to_owned())
            } else {
                Ok(PickerResult::selected(paths))
            }
        }
        _ => Err("Native picker returned an invalid response.".to_owned()),
    }
}

#[cfg(windows)]
const WINDOWS_FILE_PICKER_SCRIPT: &str = r#"
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms | Out-Null
$title = [Environment]::GetEnvironmentVariable('NIRMAL_PICKER_TITLE')
if ([string]::IsNullOrWhiteSpace($title)) { $title = 'Choose videos to process' }
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = $title
$dialog.Multiselect = $true
$dialog.CheckFileExists = $true
$dialog.Filter = 'Video files (*.mp4;*.mkv;*.mov;*.avi;*.webm;*.m4v;*.ts;*.m2ts;*.wmv)|*.mp4;*.mkv;*.mov;*.avi;*.webm;*.m4v;*.ts;*.m2ts;*.wmv|All files (*.*)|*.*'
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
  [Console]::Out.WriteLine('__SELECTED__')
  foreach ($path in $dialog.FileNames) { [Console]::Out.WriteLine($path) }
} else {
  [Console]::Out.WriteLine('__CANCELLED__')
}
"#;

#[cfg(windows)]
const WINDOWS_FOLDER_PICKER_SCRIPT: &str = r#"
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms | Out-Null
$title = [Environment]::GetEnvironmentVariable('NIRMAL_PICKER_TITLE')
if ([string]::IsNullOrWhiteSpace($title)) { $title = 'Choose a folder' }
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = $title
$dialog.ShowNewFolderButton = $true
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
  [Console]::Out.WriteLine('__SELECTED__')
  [Console]::Out.WriteLine($dialog.SelectedPath)
} else {
  [Console]::Out.WriteLine('__CANCELLED__')
}
"#;

#[cfg(test)]
mod tests {
    use super::{has_uri_scheme, inspect_path, PickerResult};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_ID: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir() -> PathBuf {
        let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("nirmal-upscale-picker-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&path).expect("temporary test directory should be created");
        path
    }

    #[test]
    fn rejects_uri_unc_and_relative_paths() {
        assert_eq!(inspect_path("").kind, "invalid");
        assert_eq!(
            inspect_path("https://example.com/video.mp4").kind,
            "invalid"
        );
        assert_eq!(inspect_path("\\\\server\\share\\video.mp4").kind, "invalid");
        assert_eq!(inspect_path("//server/share/video.mp4").kind, "invalid");
        assert_eq!(inspect_path("relative/video.mp4").kind, "invalid");
        assert!(has_uri_scheme("custom+app://value"));
        assert!(!has_uri_scheme("C:\\media\\video.mp4"));
    }

    #[test]
    fn missing_absolute_path_is_reported_without_media_claims() {
        #[cfg(windows)]
        let path = r"Z:\__nirmal_missing_test_file__.mp4";
        #[cfg(not(windows))]
        let path = "/__nirmal_missing_test_file__.mp4";
        let result = inspect_path(path);
        assert!(result.is_absolute);
        assert!(!result.exists);
        assert_eq!(result.kind, "missing");
        assert!(result
            .note
            .unwrap_or_default()
            .contains("Media probing has not run"));
    }

    #[test]
    fn accepts_regular_file_under_regular_ancestors() {
        let directory = temp_dir();
        let file = directory.join("clip.mp4");
        std::fs::write(&file, b"test").expect("temporary test file should be created");

        let result = inspect_path(file.to_str().expect("temporary path should be UTF-8"));
        assert!(result.is_absolute);
        assert!(result.exists);
        assert_eq!(result.kind, "file");
        assert!(!result.is_reparse_point);

        std::fs::remove_dir_all(directory).expect("temporary test directory should be removed");
    }

    #[cfg(unix)]
    #[test]
    fn rejects_file_under_symlink_ancestor() {
        use std::os::unix::fs::symlink;

        let directory = temp_dir();
        let actual = directory.join("actual");
        let link = directory.join("linked");
        std::fs::create_dir(&actual).expect("target directory should be created");
        std::fs::write(actual.join("clip.mp4"), b"test")
            .expect("temporary test file should be created");
        symlink(&actual, &link).expect("temporary directory symlink should be created");

        let selected = link.join("clip.mp4");
        let result = inspect_path(selected.to_str().expect("temporary path should be UTF-8"));
        assert!(result.exists);
        assert_eq!(result.kind, "invalid");
        assert!(result.is_reparse_point);

        std::fs::remove_dir_all(directory).expect("temporary test directory should be removed");
    }

    #[test]
    fn picker_result_serializes_expected_shape() {
        let result = PickerResult::selected(vec![r"C:\media\clip.mkv".to_owned()]);
        let json = serde_json::to_value(result).expect("picker result should serialize");
        assert_eq!(json["status"], "selected");
        assert_eq!(json["paths"][0], r"C:\media\clip.mkv");
        assert!(json["message"].is_null());
    }
}
