//! Native picker commands and non-authoritative local source-path inspection.
//!
//! The caller must still let nirmal-core perform authoritative validation and
//! media probing. This module only returns paths and filesystem metadata.

#[cfg(windows)]
use rfd::FileDialog;
use serde::Serialize;
use std::path::{Path, PathBuf};

const VIDEO_FILE_EXTENSIONS: &[&str] = &[
    "mp4", "mkv", "mov", "avi", "webm", "m4v", "ts", "m2ts", "wmv",
];
const STILL_IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"];
const MEDIA_FILE_EXTENSIONS: &[&str] = &[
    "mp4", "mkv", "mov", "avi", "webm", "m4v", "ts", "m2ts", "wmv", "png", "jpg", "jpeg", "webp",
    "bmp", "tif", "tiff",
];
const MAX_FOLDER_MEDIA_FILES: usize = 512;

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

/// Opens the native multi-select video and still-image picker without blocking Tauri's UI thread.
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

/// Enumerates top-level regular supported video and still-image files inside a validated local folder.
#[tauri::command]
pub async fn list_upscale_folder_media(path: String) -> Result<Vec<String>, String> {
    tauri::async_runtime::spawn_blocking(move || list_folder_media(&path))
        .await
        .map_err(|error| format!("Folder media listing task failed: {error}"))?
}

fn list_folder_media(path: &str) -> Result<Vec<String>, String> {
    let trimmed = path.trim();
    let inspection = inspect_path(trimmed);
    if Path::new(trimmed)
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err("Folder paths must not contain '..' segments.".to_owned());
    }
    if !inspection.is_absolute || !inspection.exists || inspection.is_reparse_point {
        return Err(inspection
            .note
            .unwrap_or_else(|| "Folder path is invalid or inaccessible.".to_owned()));
    }
    if inspection.kind != "directory" {
        return Err(inspection
            .note
            .unwrap_or_else(|| "Selected path is not a directory.".to_owned()));
    }

    let entries = std::fs::read_dir(trimmed)
        .map_err(|error| format!("Could not read folder contents: {error}"))?;
    let mut files = Vec::new();
    for entry_result in entries {
        let Ok(entry) = entry_result else {
            continue;
        };
        let entry_path = entry.path();
        let Ok(metadata) = std::fs::symlink_metadata(&entry_path) else {
            continue;
        };
        if is_reparse_point(&entry_path, &metadata) || !metadata.file_type().is_file() {
            continue;
        }
        let Some(ext) = entry_path.extension().and_then(|value| value.to_str()) else {
            continue;
        };
        if !MEDIA_FILE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()) {
            continue;
        }
        if let Ok(text) = entry_path.into_os_string().into_string() {
            files.push(text);
        }
    }

    files.sort_by(|a, b| {
        a.to_ascii_lowercase()
            .cmp(&b.to_ascii_lowercase())
            .then_with(|| a.cmp(b))
    });
    files.truncate(MAX_FOLDER_MEDIA_FILES);
    Ok(files)
}

fn pick_files_blocking(title: Option<String>) -> Result<PickerResult, String> {
    #[cfg(windows)]
    {
        let dialog = FileDialog::new()
            .add_filter("Video files", VIDEO_FILE_EXTENSIONS)
            .add_filter("Still image files", STILL_IMAGE_EXTENSIONS)
            .add_filter("All media files", MEDIA_FILE_EXTENSIONS)
            .add_filter("All files", &["*"])
            .set_title(title.unwrap_or_else(|| "Choose media to process".to_owned()));
        map_file_picker_result(dialog.pick_files())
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
        let dialog = FileDialog::new().set_title(title.unwrap_or_else(|| default_title.to_owned()));
        map_folder_picker_result(dialog.pick_folder())
    }
    #[cfg(not(windows))]
    {
        let _ = title;
        let _ = output;
        Ok(PickerResult::unsupported(
            "Native folder picker is currently supported only on Windows.",
        ))
    }
}

#[cfg(windows)]
fn map_file_picker_result(paths: Option<Vec<PathBuf>>) -> Result<PickerResult, String> {
    match paths {
        Some(paths) if !paths.is_empty() => paths
            .into_iter()
            .map(path_buf_to_string)
            .collect::<Result<Vec<_>, _>>()
            .map(PickerResult::selected),
        Some(_) | None => Ok(PickerResult::cancelled()),
    }
}

#[cfg(windows)]
fn map_folder_picker_result(path: Option<PathBuf>) -> Result<PickerResult, String> {
    match path {
        Some(path) => path_buf_to_string(path).map(|path| PickerResult::selected(vec![path])),
        None => Ok(PickerResult::cancelled()),
    }
}

#[cfg(windows)]
fn path_buf_to_string(path: PathBuf) -> Result<String, String> {
    path.into_os_string()
        .into_string()
        .map_err(|_| "Selected path could not be represented as a valid Unicode string.".to_owned())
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

#[cfg(test)]
mod tests {
    use super::{
        has_uri_scheme, inspect_path, list_folder_media, PickerResult, MAX_FOLDER_MEDIA_FILES,
        MEDIA_FILE_EXTENSIONS, STILL_IMAGE_EXTENSIONS, VIDEO_FILE_EXTENSIONS,
    };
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

    #[test]
    fn media_picker_filters_cover_video_and_still_image_formats() {
        for extension in ["mp4", "mkv", "mov", "wmv"] {
            assert!(VIDEO_FILE_EXTENSIONS.contains(&extension));
            assert!(MEDIA_FILE_EXTENSIONS.contains(&extension));
        }
        for extension in ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"] {
            assert!(STILL_IMAGE_EXTENSIONS.contains(&extension));
            assert!(MEDIA_FILE_EXTENSIONS.contains(&extension));
        }
    }

    #[test]
    fn list_folder_media_rejects_invalid_and_non_directory_paths() {
        assert!(list_folder_media("").is_err());
        assert!(list_folder_media("relative/dir").is_err());
        assert!(list_folder_media("https://example.com/dir").is_err());
        assert!(list_folder_media(r"\\server\share\dir").is_err());
        assert!(list_folder_media("//server/share/dir").is_err());
        assert!(list_folder_media(r"C:\media\..\other").is_err());

        let directory = temp_dir();
        let file = directory.join("clip.mp4");
        std::fs::write(&file, b"test").expect("temporary file should be created");
        assert!(list_folder_media(file.to_str().unwrap()).is_err());
        std::fs::remove_dir_all(directory).expect("temporary test directory should be removed");
    }

    #[test]
    fn list_folder_media_filters_sorts_top_level_and_ignores_subdirs() {
        let directory = temp_dir();
        for name in [
            "b_clip.MP4",
            "a_frame.tif",
            "c_photo.jpeg",
            "d_anim.webm",
            "e_raw.bmp",
            "notes.txt",
            "archive.zip",
            "f_still.tiff",
        ] {
            std::fs::write(directory.join(name), b"data").expect("test file should be created");
        }
        let nested = directory.join("nested");
        std::fs::create_dir(&nested).expect("nested directory should be created");
        std::fs::write(nested.join("hidden.mkv"), b"data")
            .expect("nested test file should be created");

        let listed = list_folder_media(directory.to_str().unwrap()).expect("should list folder");
        let names: Vec<_> = listed
            .iter()
            .map(|p| std::path::Path::new(p).file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec![
                "a_frame.tif",
                "b_clip.MP4",
                "c_photo.jpeg",
                "d_anim.webm",
                "e_raw.bmp",
                "f_still.tiff"
            ]
        );

        std::fs::remove_dir_all(directory).expect("temporary test directory should be removed");
    }

    #[test]
    fn list_folder_media_caps_results_deterministically() {
        let directory = temp_dir();
        for index in 0..(MAX_FOLDER_MEDIA_FILES + 12) {
            std::fs::write(directory.join(format!("item_{index:04}.png")), b"x")
                .expect("test file should be created");
        }

        let listed = list_folder_media(directory.to_str().unwrap()).expect("should list folder");
        assert_eq!(listed.len(), MAX_FOLDER_MEDIA_FILES);
        assert!(listed[0].ends_with("item_0000.png"));
        assert!(listed[MAX_FOLDER_MEDIA_FILES - 1]
            .ends_with(&format!("item_{:04}.png", MAX_FOLDER_MEDIA_FILES - 1)));

        std::fs::remove_dir_all(directory).expect("temporary test directory should be removed");
    }

    #[cfg(unix)]
    #[test]
    fn list_folder_media_rejects_symlink_folder_and_entries() {
        use std::os::unix::fs::symlink;

        let directory = temp_dir();
        let actual = directory.join("actual");
        let link_dir = directory.join("link_dir");
        std::fs::create_dir(&actual).expect("target directory should be created");
        std::fs::write(actual.join("real.mp4"), b"data").expect("real file should be created");
        symlink(&actual, &link_dir).expect("dir symlink should be created");
        assert!(list_folder_media(link_dir.to_str().unwrap()).is_err());

        let file_link = actual.join("alias.mkv");
        symlink(actual.join("real.mp4"), &file_link).expect("file symlink should be created");
        let listed = list_folder_media(actual.to_str().unwrap()).expect("should list real folder");
        assert_eq!(listed.len(), 1);
        assert!(listed[0].ends_with("real.mp4"));

        std::fs::remove_dir_all(directory).expect("temporary test directory should be removed");
    }

    #[cfg(windows)]
    #[test]
    fn native_file_picker_mapping_preserves_cancel_and_selected_paths() {
        use super::map_file_picker_result;

        assert_eq!(
            map_file_picker_result(None).unwrap(),
            PickerResult::cancelled()
        );
        assert_eq!(
            map_file_picker_result(Some(Vec::new())).unwrap(),
            PickerResult::cancelled()
        );

        let selected = PathBuf::from(r"F:\videos\clip.mkv");
        assert_eq!(
            map_file_picker_result(Some(vec![selected.clone()])).unwrap(),
            PickerResult::selected(vec![selected.into_os_string().into_string().unwrap()])
        );
    }

    #[cfg(windows)]
    #[test]
    fn native_folder_picker_mapping_preserves_cancel_and_selected_path() {
        use super::map_folder_picker_result;

        assert_eq!(
            map_folder_picker_result(None).unwrap(),
            PickerResult::cancelled()
        );

        let selected = PathBuf::from(r"F:\videos\restored");
        let expected = selected.clone().into_os_string().into_string().unwrap();
        assert_eq!(
            map_folder_picker_result(Some(selected)).unwrap(),
            PickerResult::selected(vec![expected])
        );
    }
}
