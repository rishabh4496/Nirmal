use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;
use zip::ZipArchive;

const DEFAULT_MANIFEST_URL: &str =
    "https://github.com/rishabh4496/Nirmal-releases/releases/latest/download/update-manifest.json";
const MAX_DOWNLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;
const MAX_EXTRACTED_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct UpdaterContext {
    pub state_path: PathBuf,
    pub staging_dir: PathBuf,
    pub manifest_url: String,
    pub current_version: String,
}

impl Default for UpdaterContext {
    fn default() -> Self {
        let app_data = std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("app.nirmal.studio");
        let local_data = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("app.nirmal.studio");
        Self {
            state_path: app_data.join("update_state.json"),
            staging_dir: local_data.join("updates"),
            manifest_url: std::env::var("NIRMAL_UPDATE_MANIFEST_URL")
                .unwrap_or_else(|_| DEFAULT_MANIFEST_URL.to_owned()),
            current_version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UpdateState {
    pub auto_check_enabled: bool,
    pub snoozed_version: Option<String>,
    pub snooze_until_ms: Option<u64>,
    pub last_checked_at_ms: Option<u64>,
    pub last_applied_version: Option<String>,
    pub pending_applied_version: Option<String>,
    pub last_error: Option<UpdateError>,
    pub custom_manifest_url: Option<String>,
}

impl Default for UpdateState {
    fn default() -> Self {
        Self {
            auto_check_enabled: true,
            snoozed_version: None,
            snooze_until_ms: None,
            last_checked_at_ms: None,
            last_applied_version: None,
            pending_applied_version: None,
            last_error: None,
            custom_manifest_url: None,
        }
    }
}

impl UpdateState {
    fn defaults() -> Self {
        Self::default()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct UpdateManifest {
    pub schema_version: u32,
    pub version: String,
    pub published_at: String,
    pub release_notes: String,
    pub min_supported_version: String,
    pub assets: UpdateAssets,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct UpdateAssets {
    pub portable_zip: Option<UpdateAsset>,
    pub nsis_exe: Option<UpdateAsset>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct UpdateAsset {
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateCheckResult {
    pub status: String,
    pub current_version: String,
    pub latest_version: Option<String>,
    pub should_notify: bool,
    pub release_notes: Option<String>,
    pub error: Option<UpdateError>,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateError {
    pub code: String,
    pub message: String,
}

impl UpdateError {
    fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.to_owned(),
            message: message.into(),
        }
    }
}

impl From<io::Error> for UpdateError {
    fn from(error: io::Error) -> Self {
        Self::new("io_error", error.to_string())
    }
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetKind {
    PortableZip,
    NsisExe,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StagedFile {
    pub relative_path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StagedUpdate {
    pub staged_id: String,
    pub version: String,
    pub kind: AssetKind,
    pub payload_path: PathBuf,
    pub extracted_dir: Option<PathBuf>,
    pub payload_sha256: String,
    pub files: Vec<StagedFile>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateProgress {
    pub stage: String,
    pub version: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percent: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ApplyUpdateResult {
    pub applied: bool,
    pub previous_version: String,
    pub new_version: String,
    pub requires_restart: bool,
    pub launched_installer: bool,
}

fn reconcile_pending_applied_version(ctx: &UpdaterContext, state: &mut UpdateState) -> bool {
    let mut changed = false;
    if let Some(pending) = state.pending_applied_version.clone() {
        if let (Ok(current_ver), Ok(pending_ver)) =
            (parse_version(&ctx.current_version), parse_version(&pending))
        {
            if current_ver >= pending_ver {
                state.last_applied_version = Some(pending);
                state.pending_applied_version = None;
                state.last_error = None;
                changed = true;
            }
        }
    }
    if changed {
        prune_superseded_staging_dirs(ctx, &ctx.current_version);
    }
    changed
}

fn dir_contains_reparse_point(dir: &Path) -> bool {
    let mut pending = vec![dir.to_path_buf()];
    while let Some(current) = pending.pop() {
        let Ok(entries) = fs::read_dir(&current) else {
            return true;
        };
        for entry in entries {
            let Ok(entry) = entry else {
                return true;
            };
            let path = entry.path();
            let Ok(metadata) = fs::symlink_metadata(&path) else {
                return true;
            };
            if is_symlink_or_reparse_point(&metadata) {
                return true;
            }
            if metadata.is_dir() {
                pending.push(path);
            }
        }
    }
    false
}

/// Safely removes `staging_dir/<ver>` directories whose strict SemVer is `<= up_to_version`.
fn prune_superseded_staging_dirs(ctx: &UpdaterContext, up_to_version: &str) {
    let Ok(threshold) = parse_version(up_to_version) else {
        return;
    };
    if !ctx.staging_dir.is_dir() || check_not_reparse_point(&ctx.staging_dir).is_err() {
        return;
    }
    let Ok(entries) = fs::read_dir(&ctx.staging_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !metadata.is_dir() || is_symlink_or_reparse_point(&metadata) {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Ok(ver) = parse_version(name) else {
            continue;
        };
        if ver > threshold {
            continue;
        }
        if !is_path_within(&path, &ctx.staging_dir) {
            continue;
        }
        if reject_reparse_point_lineage(&path, &ctx.staging_dir).is_err() {
            continue;
        }
        if dir_contains_reparse_point(&path) {
            continue;
        }
        let _ = fs::remove_dir_all(&path);
    }
}

pub fn handle_update_failed_arg(
    ctx: &UpdaterContext,
    failed_version: &str,
) -> Result<bool, UpdateError> {
    let cleaned = failed_version.trim();
    if cleaned.is_empty() {
        return Ok(false);
    }
    let safe_version = if cleaned.eq_ignore_ascii_case("unknown") || parse_version(cleaned).is_ok()
    {
        cleaned.to_owned()
    } else {
        "unknown".to_owned()
    };
    let mut state = load_state(ctx);
    let matches_pending = state
        .pending_applied_version
        .as_deref()
        .is_some_and(|pending| safe_version == "unknown" || pending == safe_version);
    if matches_pending {
        state.pending_applied_version = None;
    }
    let message = if safe_version == "unknown" {
        "The previous in-place update failed and the existing version was restored. See setup.log for details.".to_owned()
    } else {
        format!(
            "In-place update to {safe_version} failed and the existing version was restored. See setup.log for details."
        )
    };
    state.last_error = Some(UpdateError::new("in_place_update_failed", message));
    save_state(ctx, &state)?;
    Ok(true)
}

pub fn record_launch_update_status_from_args(
    ctx: &UpdaterContext,
    args: impl IntoIterator<Item = String>,
) {
    let failed_arg = args.into_iter().find_map(|arg| {
        arg.strip_prefix("--update-failed=")
            .map(str::to_owned)
    });
    if let Some(failed_ver) = failed_arg {
        let _ = handle_update_failed_arg(ctx, &failed_ver);
    } else {
        let _ = get_update_state(ctx);
    }
}

pub fn get_update_state(ctx: &UpdaterContext) -> UpdateState {
    let mut state = load_state(ctx);
    if reconcile_pending_applied_version(ctx, &mut state) {
        let _ = save_state(ctx, &state);
    }
    state
}

pub fn set_auto_update_check(
    ctx: &UpdaterContext,
    enabled: bool,
) -> Result<UpdateState, UpdateError> {
    let mut state = load_state(ctx);
    state.auto_check_enabled = enabled;
    save_state(ctx, &state)?;
    Ok(state)
}

pub fn snooze_update(
    ctx: &UpdaterContext,
    version: String,
    hours: u64,
) -> Result<UpdateState, UpdateError> {
    parse_version(&version).map_err(|message| UpdateError::new("invalid_version", message))?;
    let mut state = load_state(ctx);
    state.snoozed_version = Some(version);
    state.snooze_until_ms = Some(now_ms().saturating_add(hours.saturating_mul(60 * 60 * 1000)));
    save_state(ctx, &state)?;
    Ok(state)
}

pub fn check_for_updates(ctx: &UpdaterContext, manual: bool) -> UpdateCheckResult {
    check_for_updates_with_manifest(ctx, manual, None)
}

pub fn check_for_updates_with_manifest(
    ctx: &UpdaterContext,
    manual: bool,
    manifest_url_override: Option<&str>,
) -> UpdateCheckResult {
    let mut state = load_state(ctx);
    reconcile_pending_applied_version(ctx, &mut state);
    let override_trimmed = manifest_url_override.map(str::trim);
    let (url, pending_custom_url, clear_custom_url) = match override_trimmed {
        Some("") => (ctx.manifest_url.clone(), None, true),
        Some(custom) => (custom.to_owned(), Some(custom.to_owned()), false),
        None => (
            state
                .custom_manifest_url
                .clone()
                .unwrap_or_else(|| ctx.manifest_url.clone()),
            None,
            false,
        ),
    };
    if clear_custom_url {
        state.custom_manifest_url = None;
        if let Err(error) = save_state(ctx, &state) {
            return UpdateCheckResult {
                status: "error".to_owned(),
                current_version: ctx.current_version.clone(),
                latest_version: None,
                should_notify: false,
                release_notes: None,
                error: Some(error),
            };
        }
    }
    let result: Result<UpdateCheckResult, UpdateError> = (|| {
        validate_url(&url)?;
        let manifest = fetch_manifest(&url)?;
        validate_manifest(&manifest)?;
        let current = parse_version(&ctx.current_version)
            .map_err(|message| UpdateError::new("invalid_current_version", message))?;
        let min_supported = parse_version(&manifest.min_supported_version)
            .map_err(|message| UpdateError::new("invalid_version", message))?;
        if current < min_supported {
            return Err(UpdateError::new(
                "unsupported_version",
                format!(
                    "Installed version {} is older than the minimum supported version {} for automatic updates.",
                    ctx.current_version, manifest.min_supported_version
                ),
            ));
        }
        if let Some(custom) = pending_custom_url {
            state.custom_manifest_url = Some(custom);
        }
        let latest = parse_version(&manifest.version)
            .map_err(|message| UpdateError::new("invalid_version", message))?;
        let update_available = latest > current;
        let newer_than_snoozed = state
            .snoozed_version
            .as_deref()
            .and_then(|version| parse_version(version).ok())
            .map(|version| latest > version)
            .unwrap_or(false);
        let snooze_expired = state
            .snooze_until_ms
            .map(|until| now_ms() >= until)
            .unwrap_or(true);
        let should_notify = update_available
            && (manual || state.snoozed_version.is_none() || newer_than_snoozed || snooze_expired);
        Ok(UpdateCheckResult {
            status: if update_available {
                "update_available".to_owned()
            } else {
                "up_to_date".to_owned()
            },
            current_version: ctx.current_version.clone(),
            latest_version: Some(manifest.version),
            should_notify,
            release_notes: Some(manifest.release_notes),
            error: None,
        })
    })();

    state.last_checked_at_ms = Some(now_ms());
    let persist_error = save_state(ctx, &state).err();
    match result {
        Ok(mut value) => {
            if let Some(error) = persist_error {
                value.status = "error".to_owned();
                value.should_notify = false;
                value.error = Some(error);
            }
            value
        }
        Err(error) => UpdateCheckResult {
            status: if error.code == "offline" {
                "offline".to_owned()
            } else {
                "error".to_owned()
            },
            current_version: ctx.current_version.clone(),
            latest_version: None,
            should_notify: false,
            release_notes: None,
            error: Some(persist_error.unwrap_or(error)),
        },
    }
}

pub fn download_and_stage_update<F>(
    ctx: &UpdaterContext,
    manifest_url_override: Option<&str>,
    mut progress_cb: F,
) -> Result<StagedUpdate, UpdateError>
where
    F: FnMut(UpdateProgress),
{
    let mut state = load_state(ctx);
    reconcile_pending_applied_version(ctx, &mut state);
    let override_trimmed = manifest_url_override.map(str::trim);
    let (manifest_url, pending_custom_url, clear_custom_url) = match override_trimmed {
        Some("") => (ctx.manifest_url.clone(), None, true),
        Some(custom) => (custom.to_owned(), Some(custom.to_owned()), false),
        None => (
            state
                .custom_manifest_url
                .clone()
                .unwrap_or_else(|| ctx.manifest_url.clone()),
            None,
            false,
        ),
    };
    if clear_custom_url {
        state.custom_manifest_url = None;
        save_state(ctx, &state)?;
    }
    validate_url(&manifest_url)?;
    let manifest = fetch_manifest(&manifest_url)?;
    validate_manifest(&manifest)?;
    let current = parse_version(&ctx.current_version)
        .map_err(|message| UpdateError::new("invalid_current_version", message))?;
    let min_supported = parse_version(&manifest.min_supported_version)
        .map_err(|message| UpdateError::new("invalid_version", message))?;
    if current < min_supported {
        return Err(UpdateError::new(
            "unsupported_version",
            format!(
                "Installed version {} is older than the minimum supported version {} for automatic updates.",
                ctx.current_version, manifest.min_supported_version
            ),
        ));
    }
    if let Some(custom) = pending_custom_url {
        state.custom_manifest_url = Some(custom);
        save_state(ctx, &state)?;
    }
    let latest = parse_version(&manifest.version)
        .map_err(|message| UpdateError::new("invalid_version", message))?;
    if latest <= current {
        return Err(UpdateError::new(
            "no_update_available",
            "The release is not newer than the installed version.",
        ));
    }
    let (kind, asset) = select_update_asset(&manifest.assets)?;
    validate_asset(asset)?;

    let version_dir = ctx.staging_dir.join(&manifest.version);
    fs::create_dir_all(&version_dir)?;
    let extension = match kind {
        AssetKind::PortableZip => "zip",
        AssetKind::NsisExe => "exe",
    };
    let tmp_path = version_dir.join(format!("payload.{extension}.tmp"));
    let payload_path = version_dir.join(format!("payload.{extension}"));
    let result = download_asset(asset, &manifest.version, &tmp_path, &mut progress_cb);
    let payload_sha256 = match result {
        Ok(hash) => hash,
        Err(error) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(error);
        }
    };
    progress_cb(progress(
        "verify",
        &manifest.version,
        asset.size_bytes,
        asset.size_bytes,
    ));
    if payload_path.exists() {
        fs::remove_file(&payload_path)?;
    }
    fs::rename(&tmp_path, &payload_path)?;

    let extracted_dir = if matches!(kind, AssetKind::PortableZip) {
        let dir = version_dir.join("extracted");
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        progress_cb(progress("extract", &manifest.version, 0, asset.size_bytes));
        extract_portable_zip(&payload_path, &dir)?;
        validate_stage_manifest(&dir)?;
        progress_cb(progress(
            "extract",
            &manifest.version,
            asset.size_bytes,
            asset.size_bytes,
        ));
        Some(dir)
    } else {
        None
    };
    let files = match extracted_dir.as_deref() {
        Some(root) => list_staged_files(root)?,
        None => Vec::new(),
    };
    if matches!(kind, AssetKind::PortableZip) && files.is_empty() {
        return Err(UpdateError::new(
            "empty_payload",
            "The portable update archive contains no files.",
        ));
    }
    let staged = StagedUpdate {
        staged_id: manifest.version.clone(),
        version: manifest.version.clone(),
        kind,
        payload_path,
        extracted_dir,
        payload_sha256,
        files,
    };
    let record_path = version_dir.join("staged.json");
    let bytes = serde_json::to_vec_pretty(&staged)
        .map_err(|error| UpdateError::new("serialize_error", error.to_string()))?;
    atomic_write(&record_path, &bytes)?;
    Ok(staged)
}

#[cfg(test)]
fn select_manifest_url(
    ctx: &UpdaterContext,
    state: &mut UpdateState,
    override_url: Option<&str>,
) -> String {
    match override_url {
        Some(url) if url.trim().is_empty() => {
            state.custom_manifest_url = None;
            ctx.manifest_url.clone()
        }
        Some(url) => {
            let url = url.trim().to_owned();
            state.custom_manifest_url = Some(url.clone());
            url
        }
        None => state
            .custom_manifest_url
            .clone()
            .unwrap_or_else(|| ctx.manifest_url.clone()),
    }
}

pub fn load_staged_update(
    ctx: &UpdaterContext,
    staged_id: &str,
) -> Result<StagedUpdate, UpdateError> {
    parse_version(staged_id).map_err(|message| UpdateError::new("invalid_staged_id", message))?;
    let path = ctx.staging_dir.join(staged_id).join("staged.json");
    let bytes = fs::read(path)?;
    let staged: StagedUpdate = serde_json::from_slice(&bytes)
        .map_err(|error| UpdateError::new("invalid_staged_record", error.to_string()))?;
    if staged.staged_id != staged_id || staged.version != staged_id {
        return Err(UpdateError::new(
            "invalid_staged_record",
            "The staged update ID does not match its recorded version.",
        ));
    }
    Ok(staged)
}

fn validate_staged_metadata_and_version(
    ctx: &UpdaterContext,
    staged: &StagedUpdate,
) -> Result<PathBuf, UpdateError> {
    if staged.staged_id != staged.version {
        return Err(UpdateError::new(
            "invalid_staged_record",
            "Staged ID mismatch.",
        ));
    }
    let current_ver = parse_version(&ctx.current_version)
        .map_err(|message| UpdateError::new("invalid_current_version", message))?;
    let staged_ver = parse_version(&staged.version)
        .map_err(|message| UpdateError::new("invalid_version", message))?;
    if staged_ver <= current_ver {
        return Err(UpdateError::new(
            "downgrade_blocked",
            "The staged update is not newer than the installed version.",
        ));
    }
    let staged_root = ctx.staging_dir.join(&staged.version);
    reject_reparse_point_lineage(&staged.payload_path, &ctx.staging_dir)?;
    if !is_path_within(&staged.payload_path, &staged_root) {
        return Err(UpdateError::new(
            "invalid_staged_record",
            "Staged payload escapes the staging directory.",
        ));
    }
    if let Some(extracted_dir) = staged.extracted_dir.as_deref() {
        reject_reparse_point_lineage(extracted_dir, &ctx.staging_dir)?;
        if extracted_dir != staged_root.join("extracted") {
            return Err(UpdateError::new(
                "invalid_staged_record",
                "Extracted payload path does not match its staging ID.",
            ));
        }
    }
    Ok(staged_root)
}

pub fn apply_staged_update(
    ctx: &UpdaterContext,
    staged: &StagedUpdate,
    install_dir: &Path,
    launch_after: bool,
) -> Result<ApplyUpdateResult, UpdateError> {
    verify_staged_update_payload(ctx, staged)?;
    apply_staged_update_verified(ctx, staged, install_dir, launch_after)
}

/// Applies a staged update after the caller has already run `verify_staged_update_payload`.
/// Re-checks version monotonicity and path/reparse boundaries without re-hashing an NSIS EXE.
pub fn apply_staged_update_verified(
    ctx: &UpdaterContext,
    staged: &StagedUpdate,
    install_dir: &Path,
    launch_after: bool,
) -> Result<ApplyUpdateResult, UpdateError> {
    validate_staged_metadata_and_version(ctx, staged)?;
    match staged.kind {
        AssetKind::NsisExe => apply_nsis(ctx, staged, install_dir, launch_after),
        AssetKind::PortableZip => apply_portable(ctx, staged, install_dir),
    }
}

pub fn verify_staged_update_payload(
    ctx: &UpdaterContext,
    staged: &StagedUpdate,
) -> Result<(), UpdateError> {
    let staged_root = validate_staged_metadata_and_version(ctx, staged)?;
    verify_file_hash(&staged.payload_path, &staged.payload_sha256)?;
    match staged.kind {
        AssetKind::NsisExe => {
            if staged.payload_path.extension().and_then(|ext| ext.to_str()) != Some("exe") {
                return Err(UpdateError::new(
                    "invalid_installer",
                    "The staged installer is not an EXE.",
                ));
            }
        }
        AssetKind::PortableZip => {
            let extracted_dir = staged.extracted_dir.as_deref().ok_or_else(|| {
                UpdateError::new("invalid_staged_record", "Extracted payload is missing.")
            })?;
            reject_reparse_point_lineage(extracted_dir, &ctx.staging_dir)?;
            if extracted_dir != staged_root.join("extracted") {
                return Err(UpdateError::new(
                    "invalid_staged_record",
                    "Extracted payload path does not match its staging ID.",
                ));
            }
            validate_stage_manifest(extracted_dir)?;
            let actual_files = list_staged_files(extracted_dir)?;
            let mut expected: Vec<_> = staged
                .files
                .iter()
                .map(|f| f.relative_path.clone())
                .collect();
            let mut actual: Vec<_> = actual_files
                .iter()
                .map(|f| f.relative_path.clone())
                .collect();
            expected.sort();
            actual.sort();
            if expected != actual {
                return Err(UpdateError::new(
                    "staged_payload_changed",
                    "The extracted update file list changed after verification.",
                ));
            }
            for file in &staged.files {
                let target = extracted_dir.join(safe_relative_path(&file.relative_path)?);
                reject_reparse_point_lineage(&target, extracted_dir)?;
                verify_file_hash(&target, &file.sha256)?;
            }
        }
    }
    Ok(())
}

pub fn ensure_install_dir_writable(install_dir: &Path) -> Result<(), UpdateError> {
    let metadata = fs::symlink_metadata(install_dir).map_err(|error| {
        UpdateError::new(
            "install_dir_not_writable",
            format!(
                "Cannot access install directory {}: {error}",
                install_dir.display()
            ),
        )
    })?;
    if !metadata.is_dir() || is_symlink_or_reparse_point(&metadata) {
        return Err(UpdateError::new(
            "install_dir_not_writable",
            format!(
                "Install directory is not a regular local directory: {}",
                install_dir.display()
            ),
        ));
    }
    let probe = install_dir.join(format!(".nirmal-update-write-check-{}", Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .map_err(|error| {
            UpdateError::new(
                "install_dir_not_writable",
                format!(
                    "Install directory is not writable ({}): {error}",
                    install_dir.display()
                ),
            )
        })?;
    let write_res = file.write_all(b"1");
    drop(file);
    let _ = fs::remove_file(&probe);
    write_res.map_err(|error| {
        UpdateError::new(
            "install_dir_not_writable",
            format!(
                "Install directory is not writable ({}): {error}",
                install_dir.display()
            ),
        )
    })
}

fn apply_nsis(
    ctx: &UpdaterContext,
    staged: &StagedUpdate,
    install_dir: &Path,
    launch_after: bool,
) -> Result<ApplyUpdateResult, UpdateError> {
    if staged.payload_path.extension().and_then(|ext| ext.to_str()) != Some("exe") {
        return Err(UpdateError::new(
            "invalid_installer",
            "The staged installer is not an EXE.",
        ));
    }
    if !launch_after {
        return Ok(ApplyUpdateResult {
            applied: false,
            previous_version: ctx.current_version.clone(),
            new_version: staged.version.clone(),
            requires_restart: false,
            launched_installer: false,
        });
    }
    ensure_install_dir_writable(install_dir)?;
    let mut command = Command::new(&staged.payload_path);
    command
        .arg("--in-place-update")
        .arg(format!("--install-dir={}", install_dir.display()))
        .arg(format!("--wait-pid={}", std::process::id()))
        .arg(format!("--update-version={}", staged.version))
        .arg("--relaunch");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0000_0008 | 0x0000_0200);
    }
    command
        .spawn()
        .map_err(|error| UpdateError::new("installer_launch_failed", error.to_string()))?;
    // Do not mark last_applied_version until the updated build launches and reconciles.
    let mut state = load_state(ctx);
    state.pending_applied_version = Some(staged.version.clone());
    state.snoozed_version = None;
    state.snooze_until_ms = None;
    save_state(ctx, &state)?;
    Ok(ApplyUpdateResult {
        applied: true,
        previous_version: ctx.current_version.clone(),
        new_version: staged.version.clone(),
        requires_restart: true,
        launched_installer: true,
    })
}

fn select_update_asset(assets: &UpdateAssets) -> Result<(AssetKind, &UpdateAsset), UpdateError> {
    #[cfg(windows)]
    let choice = assets
        .nsis_exe
        .as_ref()
        .map(|asset| (AssetKind::NsisExe, asset))
        .or_else(|| {
            assets
                .portable_zip
                .as_ref()
                .map(|asset| (AssetKind::PortableZip, asset))
        });
    #[cfg(not(windows))]
    let choice = assets
        .portable_zip
        .as_ref()
        .map(|asset| (AssetKind::PortableZip, asset))
        .or_else(|| {
            assets
                .nsis_exe
                .as_ref()
                .map(|asset| (AssetKind::NsisExe, asset))
        });
    choice.ok_or_else(|| UpdateError::new("missing_asset", "The manifest has no usable asset."))
}

fn validate_portable_payload_layout(files: &[StagedFile]) -> Result<(), UpdateError> {
    let has_studio_exe = files
        .iter()
        .any(|file| file.relative_path.eq_ignore_ascii_case("nirmal-studio.exe"));
    let all_under_core_runtime = !files.is_empty()
        && files.iter().all(|file| {
            file.relative_path
                .to_ascii_lowercase()
                .starts_with("nirmal-core-runtime/")
        });
    if !has_studio_exe && !all_under_core_runtime {
        return Err(UpdateError::new(
            "incompatible_portable_payload",
            "Portable update archive lacks nirmal-studio.exe and contains files outside nirmal-core-runtime/.",
        ));
    }
    Ok(())
}

fn apply_portable(
    ctx: &UpdaterContext,
    staged: &StagedUpdate,
    install_dir: &Path,
) -> Result<ApplyUpdateResult, UpdateError> {
    let extracted_dir = staged.extracted_dir.as_deref().ok_or_else(|| {
        UpdateError::new("invalid_staged_record", "Extracted payload is missing.")
    })?;
    if !is_path_within(extracted_dir, &ctx.staging_dir.join(&staged.version)) {
        return Err(UpdateError::new(
            "invalid_staged_record",
            "Extracted payload escapes staging.",
        ));
    }
    let actual_files = list_staged_files(extracted_dir)?;
    let mut expected: Vec<_> = staged
        .files
        .iter()
        .map(|f| f.relative_path.clone())
        .collect();
    let mut actual: Vec<_> = actual_files
        .iter()
        .map(|f| f.relative_path.clone())
        .collect();
    expected.sort();
    actual.sort();
    if expected != actual {
        return Err(UpdateError::new(
            "staged_payload_changed",
            "The extracted update file list changed after verification.",
        ));
    }
    validate_portable_payload_layout(&staged.files)?;
    for file in &staged.files {
        verify_file_hash(
            &extracted_dir.join(safe_relative_path(&file.relative_path)?),
            &file.sha256,
        )?;
    }

    fs::create_dir_all(install_dir)?;
    let backup_dir = unique_backup_dir(install_dir, &ctx.current_version);
    fs::create_dir(&backup_dir)?;
    let mut applied: Vec<PathBuf> = Vec::new();
    let mut backed_up: Vec<PathBuf> = Vec::new();
    let mut created_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    let update_result = (|| {
        let mut ordered = staged.files.clone();
        ordered.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
        for file in &ordered {
            let relative = safe_relative_path(&file.relative_path)?;
            if is_user_data_path(&relative) {
                continue;
            }
            let source = extracted_dir.join(&relative);
            let target = install_dir.join(&relative);
            let backup_target = backup_dir.join(&relative);
            match fs::symlink_metadata(&target) {
                Ok(metadata) => {
                    if is_symlink_or_reparse_point(&metadata) || !metadata.is_file() {
                        return Err(UpdateError::new(
                            "target_conflict",
                            format!(
                                "The update target is not a regular file: {}",
                                target.display()
                            ),
                        ));
                    }
                    if let Some(parent) = backup_target.parent() {
                        make_dirs_recorded(parent, &backup_dir, &mut created_dirs)?;
                    }
                    fs::rename(&target, &backup_target)?;
                    backed_up.push(relative.clone());
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
            if let Some(parent) = target.parent() {
                make_dirs_recorded(parent, install_dir, &mut created_dirs)?;
            }
            applied.push(relative.clone());
            fs::copy(&source, &target)?;
            verify_file_hash(&target, &file.sha256)?;
        }
        let mut state = load_state(ctx);
        state.last_applied_version = Some(staged.version.clone());
        state.pending_applied_version = None;
        state.last_error = None;
        state.snoozed_version = None;
        state.snooze_until_ms = None;
        save_state(ctx, &state)?;
        Ok(())
    })();

    if let Err(error) = update_result {
        let rollback_error = rollback_install(
            install_dir,
            &backup_dir,
            &applied,
            &backed_up,
            &created_dirs,
        );
        // After a clean rollback every original is back, so nothing of value is left here.
        // After a failed one the backup holds the originals and must stay.
        if rollback_error.is_none() {
            remove_backup_dir(&backup_dir);
        }
        return match rollback_error {
            Some(rollback) => Err(UpdateError::new(
                "apply_and_rollback_failed",
                format!("{}; rollback also failed: {rollback}", error.message),
            )),
            None => Err(UpdateError::new("apply_failed_rolled_back", error.message)),
        };
    }
    remove_backup_dir(&backup_dir);
    prune_superseded_staging_dirs(ctx, &staged.version);
    Ok(ApplyUpdateResult {
        applied: true,
        previous_version: ctx.current_version.clone(),
        new_version: staged.version.clone(),
        requires_restart: true,
        launched_installer: false,
    })
}

/// Windows scanners can briefly keep a temporary file next to a just-moved executable.
fn remove_backup_dir(backup_dir: &Path) {
    for _ in 0..20 {
        if fs::remove_dir_all(backup_dir).is_ok() || !backup_dir.exists() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

fn rollback_install(
    install_dir: &Path,
    backup_dir: &Path,
    applied: &[PathBuf],
    backed_up: &[PathBuf],
    created_dirs: &BTreeSet<PathBuf>,
) -> Option<String> {
    let mut errors = Vec::new();
    for relative in applied.iter().rev() {
        let target = install_dir.join(relative);
        if target.exists() {
            if let Err(error) = fs::remove_file(&target) {
                errors.push(error.to_string());
            }
        }
    }
    for relative in backed_up.iter().rev() {
        let source = backup_dir.join(relative);
        let target = install_dir.join(relative);
        if let Some(parent) = target.parent() {
            if let Err(error) = fs::create_dir_all(parent) {
                errors.push(error.to_string());
                continue;
            }
        }
        if let Err(error) = fs::rename(source, target) {
            errors.push(error.to_string());
        }
    }
    let mut dirs: Vec<_> = created_dirs.iter().cloned().collect();
    dirs.sort_by_key(|path| std::cmp::Reverse(path.components().count()));
    for dir in dirs {
        let _ = fs::remove_dir(dir);
    }
    if errors.is_empty() {
        None
    } else {
        Some(errors.join("; "))
    }
}

fn make_dirs_recorded(
    path: &Path,
    boundary: &Path,
    created: &mut BTreeSet<PathBuf>,
) -> Result<(), UpdateError> {
    if !is_path_within(path, boundary) {
        return Err(UpdateError::new(
            "unsafe_path",
            "A target directory escaped its boundary.",
        ));
    }
    let mut missing = Vec::new();
    let mut cursor = path;
    while !cursor.exists() && is_path_within(cursor, boundary) {
        missing.push(cursor.to_path_buf());
        let Some(parent) = cursor.parent() else { break };
        cursor = parent;
    }
    fs::create_dir_all(path)?;
    for dir in missing {
        created.insert(dir);
    }
    Ok(())
}

fn unique_backup_dir(install_dir: &Path, version: &str) -> PathBuf {
    let base = install_dir.join(format!(".update-backup-{version}"));
    if !base.exists() {
        return base;
    }
    install_dir.join(format!(".update-backup-{version}-{}", Uuid::new_v4()))
}

fn is_user_data_path(path: &Path) -> bool {
    let components: Vec<_> = path
        .components()
        .filter_map(|part| match part {
            Component::Normal(value) => Some(value.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    let Some(first) = components.first() else {
        return true;
    };
    if first == "models" || first == "weights" {
        return true;
    }
    components.len() == 1
        && matches!(
            first.as_str(),
            "runtime_config.json" | "nirmal.sqlite3" | "model-hub.json" | "update_state.json"
        )
}

fn fetch_manifest(url: &str) -> Result<UpdateManifest, UpdateError> {
    let response = get_following_redirects_with_headers(
        url,
        &[("Cache-Control", "no-cache"), ("Pragma", "no-cache")],
    )?;
    let mut bytes = Vec::new();
    response
        .into_reader()
        .take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| UpdateError::new("offline", error.to_string()))?;
    if bytes.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(UpdateError::new(
            "manifest_too_large",
            "The update manifest is too large.",
        ));
    }
    serde_json::from_slice(&bytes)
        .map_err(|error| UpdateError::new("invalid_manifest", error.to_string()))
}

fn validate_manifest(manifest: &UpdateManifest) -> Result<(), UpdateError> {
    if manifest.schema_version != 1 {
        return Err(UpdateError::new(
            "unsupported_manifest",
            "Unsupported update manifest schema.",
        ));
    }
    parse_version(&manifest.version)
        .map_err(|message| UpdateError::new("invalid_version", message))?;
    parse_version(&manifest.min_supported_version)
        .map_err(|message| UpdateError::new("invalid_version", message))?;
    if manifest.published_at.trim().is_empty() {
        return Err(UpdateError::new(
            "invalid_manifest",
            "published_at is required.",
        ));
    }
    if manifest.assets.portable_zip.is_none() && manifest.assets.nsis_exe.is_none() {
        return Err(UpdateError::new(
            "missing_asset",
            "The update manifest contains no assets.",
        ));
    }
    if let Some(asset) = &manifest.assets.portable_zip {
        validate_asset(asset)?;
    }
    if let Some(asset) = &manifest.assets.nsis_exe {
        validate_asset(asset)?;
    }
    Ok(())
}

fn validate_asset(asset: &UpdateAsset) -> Result<(), UpdateError> {
    validate_url(&asset.url)?;
    if asset.size_bytes == 0 || asset.size_bytes > MAX_DOWNLOAD_BYTES {
        return Err(UpdateError::new(
            "invalid_asset_size",
            "Asset size must be between 1 byte and 2 GiB.",
        ));
    }
    if !is_sha256(&asset.sha256) {
        return Err(UpdateError::new(
            "invalid_sha256",
            "Asset SHA-256 must contain 64 hex characters.",
        ));
    }
    Ok(())
}

fn download_asset<F>(
    asset: &UpdateAsset,
    version: &str,
    path: &Path,
    progress_cb: &mut F,
) -> Result<String, UpdateError>
where
    F: FnMut(UpdateProgress),
{
    validate_url(&asset.url)?;
    let response = get_following_redirects(&asset.url)?;
    let mut reader = response.into_reader();
    // A crash mid-download leaves this staging-owned partial behind. Remove it so the
    // first retry starts cleanly instead of failing create_new on the first attempt.
    if fs::symlink_metadata(path).is_ok() {
        fs::remove_file(path)?;
    }
    let mut output = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut hasher = Sha256::new();
    let mut downloaded = 0u64;
    let mut buffer = [0u8; 64 * 1024];
    progress_cb(progress("download", version, 0, asset.size_bytes));
    loop {
        let count = reader
            .read(&mut buffer)
            .map_err(|error| UpdateError::new("offline", error.to_string()))?;
        if count == 0 {
            break;
        }
        downloaded = downloaded.saturating_add(count as u64);
        if downloaded > asset.size_bytes || downloaded > MAX_DOWNLOAD_BYTES {
            return Err(UpdateError::new(
                "size_mismatch",
                "The downloaded asset exceeds its declared size.",
            ));
        }
        output.write_all(&buffer[..count])?;
        hasher.update(&buffer[..count]);
        progress_cb(progress("download", version, downloaded, asset.size_bytes));
    }
    output.sync_all()?;
    if downloaded != asset.size_bytes {
        return Err(UpdateError::new(
            "size_mismatch",
            "The downloaded asset was truncated.",
        ));
    }
    let actual = digest_hex(hasher.finalize().as_slice());
    if !actual.eq_ignore_ascii_case(&asset.sha256) {
        return Err(UpdateError::new(
            "sha256_mismatch",
            "The downloaded asset SHA-256 did not match.",
        ));
    }
    Ok(actual)
}

fn progress(stage: &str, version: &str, downloaded: u64, total: u64) -> UpdateProgress {
    UpdateProgress {
        stage: stage.to_owned(),
        version: version.to_owned(),
        downloaded_bytes: downloaded,
        total_bytes: total,
        percent: if total == 0 {
            0.0
        } else {
            (downloaded as f64 / total as f64 * 100.0).min(100.0)
        },
    }
}

fn extract_portable_zip(payload: &Path, destination: &Path) -> Result<(), UpdateError> {
    reject_windows_reparse_entries(payload)?;
    let mut archive = ZipArchive::new(File::open(payload)?)
        .map_err(|error| UpdateError::new("invalid_zip", error.to_string()))?;
    let mut extracted_bytes = 0u64;
    for index in 0..archive.len() {
        let mut entry = archive
            .by_index(index)
            .map_err(|error| UpdateError::new("invalid_zip", error.to_string()))?;
        let name = entry.name().to_owned();
        let relative = safe_relative_path(&name)?;
        if relative.as_os_str().is_empty() {
            continue;
        }
        if let Some(mode) = entry.unix_mode() {
            let kind = mode & 0o170000;
            if kind == 0o120000 || (kind != 0 && kind != 0o100000 && kind != 0o040000) {
                return Err(UpdateError::new(
                    "unsafe_zip_entry",
                    "Symlinks and special ZIP entries are forbidden.",
                ));
            }
        }
        let target = destination.join(&relative);
        if !is_path_within(&target, destination) {
            return Err(UpdateError::new(
                "unsafe_zip_entry",
                "A ZIP entry escaped the extraction directory.",
            ));
        }
        if entry.is_dir() {
            fs::create_dir_all(&target)?;
            continue;
        }
        let declared_size = entry.size();
        let remaining = MAX_EXTRACTED_BYTES.saturating_sub(extracted_bytes);
        if declared_size > remaining {
            return Err(UpdateError::new(
                "archive_too_large",
                "The expanded update exceeds the extraction limit.",
            ));
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        if fs::symlink_metadata(&target).is_ok() {
            return Err(UpdateError::new(
                "duplicate_zip_entry",
                "The ZIP contains colliding file paths.",
            ));
        }
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)?;
        let copy_limit = declared_size.min(remaining);
        let copied = copy_zip_entry_bounded(&mut entry, &mut output, copy_limit)?;
        if copied > remaining || copied > declared_size {
            drop(output);
            let _ = fs::remove_file(&target);
            return Err(UpdateError::new(
                "archive_too_large",
                "The expanded update exceeds its declared size or extraction limit.",
            ));
        }
        extracted_bytes = extracted_bytes.saturating_add(copied);
        output.sync_all()?;
    }
    Ok(())
}

fn copy_zip_entry_bounded<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    max_bytes: u64,
) -> io::Result<u64> {
    let mut limited = reader.take(max_bytes.saturating_add(1));
    io::copy(&mut limited, writer)
}

pub(crate) fn reject_windows_reparse_entries(payload: &Path) -> Result<(), UpdateError> {
    let mut file = File::open(payload)?;
    let file_len = file.metadata()?.len();
    let tail_len = file_len.min(65_557) as usize;
    if tail_len < 22 {
        return Err(UpdateError::new(
            "invalid_zip",
            "The ZIP end record is missing.",
        ));
    }
    file.seek(SeekFrom::End(-(tail_len as i64)))?;
    let mut tail = vec![0; tail_len];
    file.read_exact(&mut tail)?;
    let end_record = tail
        .windows(4)
        .enumerate()
        .rev()
        .find_map(|(index, signature)| {
            if signature != b"PK\x05\x06" || index + 22 > tail.len() {
                return None;
            }
            let comment_len = u16::from_le_bytes([tail[index + 20], tail[index + 21]]) as usize;
            (index + 22 + comment_len == tail.len()).then_some(index)
        })
        .ok_or_else(|| UpdateError::new("invalid_zip", "The ZIP end record is malformed."))?;
    let entries = u16::from_le_bytes([tail[end_record + 10], tail[end_record + 11]]);
    let central_size =
        u32::from_le_bytes(tail[end_record + 12..end_record + 16].try_into().unwrap());
    let central_offset =
        u32::from_le_bytes(tail[end_record + 16..end_record + 20].try_into().unwrap());
    if entries == u16::MAX || central_size == u32::MAX || central_offset == u32::MAX {
        return Err(UpdateError::new(
            "unsupported_zip",
            "ZIP64 central directories are not supported.",
        ));
    }
    let central_start = central_offset as u64;
    let central_end = central_start
        .checked_add(central_size as u64)
        .ok_or_else(|| UpdateError::new("invalid_zip", "The ZIP central directory overflows."))?;
    if central_start > file_len || central_end > file_len {
        return Err(UpdateError::new(
            "invalid_zip",
            "The ZIP central directory exceeds archive bounds.",
        ));
    }
    file.seek(SeekFrom::Start(central_start))?;
    let mut cursor = central_start;
    for _ in 0..entries {
        if cursor.saturating_add(46) > central_end {
            return Err(UpdateError::new(
                "invalid_zip",
                "The ZIP central directory entry exceeds declared bounds.",
            ));
        }
        let mut header = [0u8; 46];
        file.read_exact(&mut header)?;
        if &header[..4] != b"PK\x01\x02" {
            return Err(UpdateError::new(
                "invalid_zip",
                "The ZIP central directory is malformed.",
            ));
        }
        let external_attributes = u32::from_le_bytes(header[38..42].try_into().unwrap());
        const WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        if external_attributes & WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(UpdateError::new(
                "unsafe_zip_entry",
                "Windows reparse-point ZIP entries are forbidden.",
            ));
        }
        let name_len = u16::from_le_bytes([header[28], header[29]]) as u64;
        let extra_len = u16::from_le_bytes([header[30], header[31]]) as u64;
        let comment_len = u16::from_le_bytes([header[32], header[33]]) as u64;
        let entry_end = cursor
            .checked_add(46)
            .and_then(|pos| pos.checked_add(name_len))
            .and_then(|pos| pos.checked_add(extra_len))
            .and_then(|pos| pos.checked_add(comment_len))
            .ok_or_else(|| UpdateError::new("invalid_zip", "The ZIP entry header overflows."))?;
        if entry_end > central_end {
            return Err(UpdateError::new(
                "invalid_zip",
                "The ZIP entry exceeds central directory bounds.",
            ));
        }
        file.seek(SeekFrom::Start(entry_end))?;
        cursor = entry_end;
    }
    Ok(())
}

fn safe_relative_path(value: &str) -> Result<PathBuf, UpdateError> {
    if value.is_empty() || value.contains('\0') || value.contains('\\') || value.starts_with('/') {
        return Err(UpdateError::new(
            "unsafe_path",
            "The payload contains an invalid path.",
        ));
    }
    let normalized = value.trim_end_matches('/');
    if normalized.is_empty() {
        return Ok(PathBuf::new());
    }
    let mut relative = PathBuf::new();
    for part in normalized.split('/') {
        if part.is_empty() || part == "." || part == ".." || part.contains(':') {
            return Err(UpdateError::new(
                "unsafe_path",
                "The payload contains a rooted or traversing path.",
            ));
        }
        relative.push(part);
    }
    if relative.is_absolute()
        || relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(UpdateError::new(
            "unsafe_path",
            "The payload contains a rooted or traversing path.",
        ));
    }
    Ok(relative)
}

fn is_symlink_or_reparse_point(metadata: &fs::Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        return metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0;
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn list_staged_files(root: &Path) -> Result<Vec<StagedFile>, UpdateError> {
    let mut result = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let mut entries = fs::read_dir(&dir)?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let metadata = fs::symlink_metadata(entry.path())?;
            if is_symlink_or_reparse_point(&metadata) {
                return Err(UpdateError::new(
                    "unsafe_path",
                    "A staged payload contains a reparse point or symlink.",
                ));
            }
            if metadata.is_dir() {
                pending.push(entry.path());
            } else if metadata.is_file() {
                let relative = entry
                    .path()
                    .strip_prefix(root)
                    .map_err(|_| {
                        UpdateError::new("unsafe_path", "A staged file escaped its root.")
                    })?
                    .to_string_lossy()
                    .replace('\\', "/");
                let relative = safe_relative_path(&relative)?;
                result.push(StagedFile {
                    relative_path: relative.to_string_lossy().replace('\\', "/"),
                    sha256: hash_file(&entry.path())?,
                });
            } else {
                return Err(UpdateError::new(
                    "unsafe_path",
                    "A staged payload contains a special file.",
                ));
            }
        }
    }
    result.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    Ok(result)
}

fn validate_stage_manifest(extracted_dir: &Path) -> Result<(), UpdateError> {
    let nested_manifest = extracted_dir
        .join("nirmal-core-runtime")
        .join("stage-manifest.json");
    let root_manifest = extracted_dir.join("stage-manifest.json");
    let manifest_path = if nested_manifest.is_file() {
        nested_manifest
    } else if root_manifest.is_file() {
        root_manifest
    } else {
        return Ok(());
    };
    let bytes = fs::read(&manifest_path)?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| UpdateError::new("invalid_stage_manifest", error.to_string()))?;
    let uv_expected = value
        .get("uv_lock_sha256")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| UpdateError::new("invalid_stage_manifest", "uv_lock_sha256 is missing."))?;
    let core_expected = value
        .get("core_payload_sha256")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            UpdateError::new("invalid_stage_manifest", "core_payload_sha256 is missing.")
        })?;
    if !is_sha256(uv_expected) || !is_sha256(core_expected) {
        return Err(UpdateError::new(
            "invalid_stage_manifest",
            "Stage manifest hashes must be SHA-256 hex values.",
        ));
    }
    let runtime_dir = manifest_path.parent().ok_or_else(|| {
        UpdateError::new(
            "invalid_stage_manifest",
            "Stage manifest has no parent directory.",
        )
    })?;
    let uv_lock = if runtime_dir.join("nirmal-core").join("uv.lock").is_file() {
        runtime_dir.join("nirmal-core").join("uv.lock")
    } else {
        runtime_dir.join("uv.lock")
    };
    if !uv_lock.is_file() || !hash_file(&uv_lock)?.eq_ignore_ascii_case(uv_expected) {
        return Err(UpdateError::new(
            "stage_manifest_mismatch",
            "uv.lock did not match stage-manifest.json.",
        ));
    }
    let core_actual = if runtime_dir.join("nirmal-core").is_dir() {
        packaged_core_payload_hash(runtime_dir)?
    } else {
        hash_tree(runtime_dir, Some(Path::new("stage-manifest.json")))?
    };
    if !core_actual.eq_ignore_ascii_case(core_expected) {
        return Err(UpdateError::new(
            "stage_manifest_mismatch",
            "Core payload did not match stage-manifest.json.",
        ));
    }
    Ok(())
}

fn packaged_core_payload_hash(payload_dir: &Path) -> Result<String, UpdateError> {
    let files = list_staged_files(payload_dir)?;
    let mut payload_files: Vec<_> = files
        .into_iter()
        .filter(|file| {
            file.relative_path.starts_with("nirmal-core/")
                || file.relative_path == "scripts/setup_core.ps1"
        })
        .collect();
    if !payload_files
        .iter()
        .any(|file| file.relative_path == "scripts/setup_core.ps1")
    {
        return Err(UpdateError::new(
            "invalid_stage_manifest",
            "The packaged core setup script is missing.",
        ));
    }
    payload_files.sort_by(|left, right| {
        left.relative_path
            .encode_utf16()
            .cmp(right.relative_path.encode_utf16())
    });
    let mut hasher = Sha256::new();
    for file in payload_files {
        hasher.update(file.sha256.as_bytes());
        hasher.update(b"  ");
        hasher.update(file.relative_path.as_bytes());
        hasher.update(b"\n");
    }
    Ok(digest_hex(hasher.finalize().as_slice()))
}

fn hash_tree(root: &Path, excluded: Option<&Path>) -> Result<String, UpdateError> {
    let files = list_staged_files(root)?;
    let mut hasher = Sha256::new();
    for file in files {
        let relative = safe_relative_path(&file.relative_path)?;
        if excluded.is_some_and(|path| path == relative) {
            continue;
        }
        let path_bytes = file.relative_path.as_bytes();
        hasher.update((path_bytes.len() as u64).to_le_bytes());
        hasher.update(path_bytes);
        let mut input = File::open(root.join(relative))?;
        io::copy(&mut input, &mut HashWriter(&mut hasher))?;
    }
    Ok(digest_hex(hasher.finalize().as_slice()))
}

struct HashWriter<'a>(&'a mut Sha256);

impl Write for HashWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn verify_file_hash(path: &Path, expected: &str) -> Result<(), UpdateError> {
    let actual = hash_file(path)?;
    if actual.eq_ignore_ascii_case(expected) {
        Ok(())
    } else {
        Err(UpdateError::new(
            "sha256_mismatch",
            format!("SHA-256 mismatch for {}.", path.display()),
        ))
    }
}

fn hash_file(path: &Path) -> Result<String, UpdateError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(digest_hex(hasher.finalize().as_slice()))
}

fn digest_hex(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

fn map_http_error(error: ureq::Error) -> UpdateError {
    match error {
        ureq::Error::Transport(error) => UpdateError::new("offline", error.to_string()),
        ureq::Error::Status(status, _) => UpdateError::new(
            "http_status",
            format!("Update server returned HTTP {status}."),
        ),
    }
}

fn http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_connect(std::time::Duration::from_secs(10))
        .timeout_read(std::time::Duration::from_secs(30))
        .timeout_write(std::time::Duration::from_secs(30))
        .build()
}

const MAX_UPDATE_REDIRECTS: usize = 5;

fn get_following_redirects(initial_url: &str) -> Result<ureq::Response, UpdateError> {
    get_following_redirects_with_headers(initial_url, &[])
}

fn get_following_redirects_with_headers(
    initial_url: &str,
    extra_headers: &[(&str, &str)],
) -> Result<ureq::Response, UpdateError> {
    let agent = http_agent();
    let mut current_url = initial_url.to_owned();
    for redirects_followed in 0..=MAX_UPDATE_REDIRECTS {
        validate_url(&current_url)?;
        let mut request = agent.get(&current_url);
        for (name, value) in extra_headers {
            request = request.set(name, value);
        }
        let response = match request.call() {
            Ok(response) if matches!(response.status(), 301 | 302 | 303 | 307 | 308) => response,
            Ok(response) => return Ok(response),
            Err(ureq::Error::Status(status, response))
                if matches!(status, 301 | 302 | 303 | 307 | 308) =>
            {
                response
            }
            Err(error) => return Err(map_http_error(error)),
        };
        if redirects_followed == MAX_UPDATE_REDIRECTS {
            return Err(UpdateError::new(
                "redirect_limit",
                "The update request exceeded the redirect limit.",
            ));
        }
        let location = response.header("location").ok_or_else(|| {
            UpdateError::new(
                "invalid_redirect",
                "The update redirect did not include a Location header.",
            )
        })?;
        let next_url = resolve_update_redirect(&current_url, location)?;
        if current_url
            .get(..current_url.find("://").unwrap_or_default())
            .is_some_and(|scheme| scheme.eq_ignore_ascii_case("https"))
            && next_url
                .get(..next_url.find("://").unwrap_or_default())
                .is_some_and(|scheme| scheme.eq_ignore_ascii_case("http"))
        {
            return Err(UpdateError::new(
                "insecure_url",
                "Update redirects may not downgrade HTTPS to HTTP.",
            ));
        }
        current_url = next_url;
    }
    Err(UpdateError::new(
        "redirect_limit",
        "The update request exceeded the redirect limit.",
    ))
}

fn resolve_update_redirect(current: &str, location: &str) -> Result<String, UpdateError> {
    if location.is_empty() || location.contains('\\') || location.chars().any(char::is_whitespace)
    {
        return Err(UpdateError::new(
            "invalid_redirect",
            "The update redirect Location is malformed.",
        ));
    }
    if location.contains("://") {
        return Ok(location.to_owned());
    }
    let scheme_end = current.find("://").ok_or_else(|| {
        UpdateError::new("insecure_url", "The current update URL is malformed.")
    })?;
    let authority_start = scheme_end + 3;
    let authority_end = current[authority_start..]
        .find(['/', '?', '#'])
        .map(|offset| authority_start + offset)
        .unwrap_or(current.len());
    let origin = &current[..authority_end];
    if location.starts_with("//") {
        return Ok(format!("{}:{location}", &current[..scheme_end]));
    }
    let current_without_query = current
        .split(['?', '#'])
        .next()
        .unwrap_or(current);
    if location.starts_with('/') {
        return Ok(format!("{origin}{location}"));
    }
    if location.starts_with('?') || location.starts_with('#') {
        return Ok(format!("{current_without_query}{location}"));
    }
    let path_start = current_without_query[authority_end..]
        .find('/')
        .map(|offset| authority_end + offset)
        .unwrap_or(current_without_query.len());
    let directory_end = current_without_query
        .rfind('/')
        .filter(|index| *index >= path_start)
        .map(|index| index + 1)
        .unwrap_or(path_start);
    Ok(format!("{}{location}", &current_without_query[..directory_end]))
}

fn validate_url(url: &str) -> Result<(), UpdateError> {
    if url.contains('\\')
        || url.contains('#')
        || url.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(UpdateError::new(
            "insecure_url",
            "The update URL is malformed.",
        ));
    }
    let Some((scheme, remainder)) = url.split_once("://") else {
        return Err(UpdateError::new(
            "insecure_url",
            "Update URLs must use HTTPS or loopback HTTP.",
        ));
    };
    let authority = remainder.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err(UpdateError::new(
            "insecure_url",
            "The update URL authority is invalid.",
        ));
    }
    let parsed = tauri::Url::parse(url)
        .map_err(|_| UpdateError::new("insecure_url", "The update URL is malformed."))?;
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.fragment().is_some()
        || parsed.host_str().is_none_or(str::is_empty)
        || parsed.port() == Some(0)
    {
        return Err(UpdateError::new(
            "insecure_url",
            "The update URL authority is invalid.",
        ));
    }
    if scheme.eq_ignore_ascii_case("https") && parsed.scheme() == "https" {
        return Ok(());
    }
    if !scheme.eq_ignore_ascii_case("http") || parsed.scheme() != "http" {
        return Err(UpdateError::new(
            "insecure_url",
            "Update URLs must use HTTPS or loopback HTTP.",
        ));
    }
    let host = parsed.host_str().unwrap_or("");
    let loopback_host =
        host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "[::1]";
    let valid_port = parsed.port().is_some_and(|value| value > 0);
    if loopback_host && valid_port {
        Ok(())
    } else {
        Err(UpdateError::new(
            "insecure_url",
            "Plain HTTP is allowed only for localhost, 127.0.0.1, or [::1] with an explicit port.",
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PreReleaseId {
    Numeric(u64),
    AlphaNumeric(String),
}

impl Ord for PreReleaseId {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match (self, other) {
            (PreReleaseId::Numeric(a), PreReleaseId::Numeric(b)) => a.cmp(b),
            (PreReleaseId::Numeric(_), PreReleaseId::AlphaNumeric(_)) => Ordering::Less,
            (PreReleaseId::AlphaNumeric(_), PreReleaseId::Numeric(_)) => Ordering::Greater,
            (PreReleaseId::AlphaNumeric(a), PreReleaseId::AlphaNumeric(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PreReleaseId {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SemVer {
    major: u64,
    minor: u64,
    patch: u64,
    prerelease: Vec<PreReleaseId>,
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match (self.major, self.minor, self.patch).cmp(&(other.major, other.minor, other.patch)) {
            Ordering::Equal => match (self.prerelease.is_empty(), other.prerelease.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => self.prerelease.cmp(&other.prerelease),
            },
            ord => ord,
        }
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn parse_version(value: &str) -> Result<SemVer, String> {
    let without_build = match value.split_once('+') {
        Some((before, build)) => {
            if build.is_empty()
                || !build
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'.' || byte == b'-')
            {
                return Err(format!("Invalid build suffix: {value}"));
            }
            before
        }
        None => value,
    };
    let (base, prerelease) = match without_build.split_once('-') {
        Some((base, suffix)) => {
            if suffix.is_empty() {
                return Err(format!("Invalid version suffix: {value}"));
            }
            let mut ids = Vec::new();
            for part in suffix.split('.') {
                if part.is_empty()
                    || !part
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
                {
                    return Err(format!("Invalid version suffix: {value}"));
                }
                if part.bytes().all(|byte| byte.is_ascii_digit()) {
                    if part.len() > 1 && part.starts_with('0') {
                        return Err(format!("Invalid prerelease identifier: {value}"));
                    }
                    let num = part
                        .parse::<u64>()
                        .map_err(|_| format!("Invalid prerelease identifier: {value}"))?;
                    ids.push(PreReleaseId::Numeric(num));
                } else {
                    ids.push(PreReleaseId::AlphaNumeric(part.to_owned()));
                }
            }
            (base, ids)
        }
        None => (without_build, Vec::new()),
    };
    let mut parts = base.split('.');
    let parse_part = |part: Option<&str>| -> Result<u64, String> {
        let Some(part) = part else {
            return Err(format!("Invalid strict version: {value}"));
        };
        if part.is_empty()
            || !part.bytes().all(|byte| byte.is_ascii_digit())
            || (part.len() > 1 && part.starts_with('0'))
        {
            return Err(format!("Invalid strict version: {value}"));
        }
        part.parse()
            .map_err(|_| format!("Invalid strict version: {value}"))
    };
    let major = parse_part(parts.next())?;
    let minor = parse_part(parts.next())?;
    let patch = parse_part(parts.next())?;
    if parts.next().is_some() {
        return Err(format!("Invalid strict version: {value}"));
    }
    Ok(SemVer {
        major,
        minor,
        patch,
        prerelease,
    })
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn has_relative_components(path: &Path) -> bool {
    if path
        .components()
        .any(|component| matches!(component, Component::CurDir | Component::ParentDir))
    {
        return true;
    }
    let raw = path.to_string_lossy();
    raw.split(['\\', '/'])
        .any(|segment| segment == "." || segment == "..")
}

fn is_path_within(path: &Path, parent: &Path) -> bool {
    if has_relative_components(path) || has_relative_components(parent) {
        return false;
    }
    let path_components: Vec<_> = path.components().collect();
    let parent_components: Vec<_> = parent.components().collect();
    if parent_components.is_empty() || path_components.len() < parent_components.len() {
        return false;
    }
    path_components
        .iter()
        .zip(parent_components.iter())
        .all(|(left, right)| left == right)
}

fn reject_reparse_point_lineage(path: &Path, boundary: &Path) -> Result<(), UpdateError> {
    if !is_path_within(path, boundary) {
        return Err(UpdateError::new(
            "unsafe_path",
            "Path escapes its allowed boundary or contains relative components.",
        ));
    }
    let mut cursor = boundary.to_path_buf();
    check_not_reparse_point(&cursor)?;
    if let Ok(rel) = path.strip_prefix(boundary) {
        for component in rel.components() {
            cursor.push(component.as_os_str());
            check_not_reparse_point(&cursor)?;
        }
    }
    Ok(())
}

fn check_not_reparse_point(path: &Path) -> Result<(), UpdateError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if is_symlink_or_reparse_point(&metadata) => Err(UpdateError::new(
            "unsafe_path",
            format!("Path traverses a symlink or reparse point: {}", path.display()),
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn load_state(ctx: &UpdaterContext) -> UpdateState {
    fs::read(&ctx.state_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<UpdateState>(&bytes).ok())
        .unwrap_or_else(UpdateState::defaults)
}

fn save_state(ctx: &UpdaterContext, state: &UpdateState) -> Result<(), UpdateError> {
    let bytes = serde_json::to_vec_pretty(state)
        .map_err(|error| UpdateError::new("serialize_error", error.to_string()))?;
    atomic_write(&ctx.state_path, &bytes)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), UpdateError> {
    let parent = path
        .parent()
        .ok_or_else(|| UpdateError::new("invalid_state_path", "State path has no parent."))?;
    fs::create_dir_all(parent)?;
    let file_name = path
        .file_name()
        .ok_or_else(|| UpdateError::new("invalid_state_path", "State path has no filename."))?
        .to_string_lossy();
    let temp = parent.join(format!(".{file_name}.{}.tmp", Uuid::new_v4()));
    let write_result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        replace_file(&temp, path)
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    write_result
}

#[cfg(windows)]
fn replace_file(source: &Path, destination: &Path) -> Result<(), UpdateError> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
    };
    let source: Vec<u16> = source.as_os_str().encode_wide().chain(Some(0)).collect();
    let destination: Vec<u16> = destination
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect();
    let success = unsafe {
        MoveFileExW(
            source.as_ptr(),
            destination.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if success == 0 {
        Err(io::Error::last_os_error().into())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn replace_file(source: &Path, destination: &Path) -> Result<(), UpdateError> {
    fs::rename(source, destination)?;
    if let Some(parent) = destination.parent() {
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::{
        apply_staged_update, check_for_updates_with_manifest, get_update_state, is_path_within,
        parse_version, reconcile_pending_applied_version, select_manifest_url, validate_url,
        AssetKind, StagedUpdate, UpdateState, UpdaterContext,
    };
    use std::path::Path;

    #[test]
    fn strict_versions_compare_numeric_triplets_and_prerelease_precedence() {
        assert!(parse_version("1.4.0-rc.1+build.5").unwrap() > parse_version("1.3.99").unwrap());
        assert!(parse_version("2.0.4").unwrap() > parse_version("2.0.4-rc.1").unwrap());
        assert!(parse_version("2.0.4-rc.10").unwrap() > parse_version("2.0.4-rc.2").unwrap());
        assert!(parse_version("2.0.4-beta").unwrap() > parse_version("2.0.4-alpha").unwrap());
        assert!(parse_version("2.0.4-alpha").unwrap() > parse_version("2.0.4-1").unwrap());
        assert!(parse_version("2.0.4-alpha.1").unwrap() > parse_version("2.0.4-alpha").unwrap());
        assert_eq!(
            parse_version("1.4.0+build.1").unwrap(),
            parse_version("1.4.0+build.2").unwrap()
        );
        assert!(parse_version("01.4.0").is_err());
        assert!(parse_version("1.4").is_err());
        assert!(parse_version("2.0.4-01").is_err());
        assert!(parse_version("2.0.4-").is_err());
    }

    #[test]
    fn url_policy_only_allows_loopback_http_and_rejects_fragments_and_controls() {
        assert!(validate_url("https://example.com/update.json").is_ok());
        assert!(validate_url("http://127.0.0.1:3100/update.json").is_ok());
        assert!(validate_url("http://localhost:3100/update.json").is_ok());
        assert!(validate_url("http://[::1]:3100/update.json").is_ok());
        assert!(validate_url("http://[::1]/update.json").is_err());
        assert!(validate_url("http://127.0.0.2:3100/update.json").is_err());
        assert!(validate_url("http://example.com/update.json").is_err());
        assert!(validate_url("http://localhost/update.json").is_err());
        assert!(validate_url("https://user:pass@example.com/update.json").is_err());
        assert!(validate_url("http://user:pass@localhost:3100/update.json").is_err());
        assert!(validate_url("https://example.com/update.json#frag").is_err());
        assert!(validate_url("https://example.com/update.json\n").is_err());
        assert!(validate_url("https://example.com:0/update.json").is_err());
    }

    #[test]
    fn path_within_rejects_parent_and_cur_dir_components() {
        assert!(is_path_within(
            Path::new(r"C:\staging\2.0.4\payload.exe"),
            Path::new(r"C:\staging\2.0.4")
        ));
        assert!(!is_path_within(
            Path::new(r"C:\staging\2.0.4\..\evil.exe"),
            Path::new(r"C:\staging\2.0.4")
        ));
        assert!(!is_path_within(
            Path::new(r"C:\staging\2.0.4\.\payload.exe"),
            Path::new(r"C:\staging\2.0.4")
        ));
    }

    #[test]
    fn invalid_manifest_override_is_not_persisted() {
        let root =
            std::env::temp_dir().join(format!("nirmal-update-url-{}", uuid::Uuid::new_v4()));
        let ctx = UpdaterContext {
            state_path: root.join("update_state.json"),
            staging_dir: root.join("staging"),
            manifest_url: "https://default.example/update.json".into(),
            current_version: "2.0.4".into(),
        };
        let res = check_for_updates_with_manifest(
            &ctx,
            true,
            Some("http://evil.example/manifest.json"),
        );
        assert_eq!(res.status, "error");
        assert_eq!(get_update_state(&ctx).custom_manifest_url, None);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn apply_staged_update_blocks_downgrade_and_equal_version() {
        let root =
            std::env::temp_dir().join(format!("nirmal-update-down-{}", uuid::Uuid::new_v4()));
        let ctx = UpdaterContext {
            state_path: root.join("update_state.json"),
            staging_dir: root.join("staging"),
            manifest_url: "https://default.example/update.json".into(),
            current_version: "2.0.4".into(),
        };
        let install_dir = root.join("install");
        std::fs::create_dir_all(&install_dir).unwrap();
        let staged_dir = ctx.staging_dir.join("2.0.3");
        std::fs::create_dir_all(&staged_dir).unwrap();
        let payload = staged_dir.join("payload.exe");
        std::fs::write(&payload, b"old").unwrap();
        let staged = StagedUpdate {
            staged_id: "2.0.3".into(),
            version: "2.0.3".into(),
            kind: AssetKind::NsisExe,
            payload_path: payload,
            extracted_dir: None,
            payload_sha256: super::hash_file(&staged_dir.join("payload.exe")).unwrap(),
            files: Vec::new(),
        };
        let err = apply_staged_update(&ctx, &staged, &install_dir, false).unwrap_err();
        assert_eq!(err.code, "downgrade_blocked");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn pending_applied_version_reconciles_on_matching_launch() {
        let root =
            std::env::temp_dir().join(format!("nirmal-update-pend-{}", uuid::Uuid::new_v4()));
        let ctx = UpdaterContext {
            state_path: root.join("update_state.json"),
            staging_dir: root.join("staging"),
            manifest_url: "https://default.example/update.json".into(),
            current_version: "2.0.5".into(),
        };
        let mut state = UpdateState {
            pending_applied_version: Some("2.0.5".into()),
            ..UpdateState::default()
        };
        assert!(reconcile_pending_applied_version(&ctx, &mut state));
        assert_eq!(state.last_applied_version.as_deref(), Some("2.0.5"));
        assert_eq!(state.pending_applied_version, None);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn bounded_zip_copy_stops_at_cap_plus_one() {
        let payload = vec![b'x'; 1024];
        let mut cursor = std::io::Cursor::new(&payload);
        let mut out = Vec::new();
        let copied = super::copy_zip_entry_bounded(&mut cursor, &mut out, 100).expect("copy");
        assert_eq!(copied, 101);
        assert_eq!(out.len(), 101);
    }

    #[test]
    fn blank_manifest_override_clears_and_persists_custom_feed() {
        let root =
            std::env::temp_dir().join(format!("nirmal-update-state-{}", uuid::Uuid::new_v4()));
        let ctx = UpdaterContext {
            state_path: root.join("update_state.json"),
            staging_dir: root.join("staging"),
            manifest_url: "https://default.example/update.json".into(),
            current_version: "1.0.0".into(),
        };
        let mut state = UpdateState {
            custom_manifest_url: Some("https://stale.example/update.json".into()),
            ..UpdateState::default()
        };
        let selected = select_manifest_url(&ctx, &mut state, Some("  \t "));
        super::save_state(&ctx, &state).expect("persist cleared feed");
        assert_eq!(selected, ctx.manifest_url);
        assert_eq!(state.custom_manifest_url, None);
        assert_eq!(super::load_state(&ctx).custom_manifest_url, None);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn select_update_asset_prefers_nsis_on_windows() {
        let assets = super::UpdateAssets {
            portable_zip: Some(super::UpdateAsset {
                url: "https://example.com/app.zip".into(),
                sha256: "a".repeat(64),
                size_bytes: 100,
            }),
            nsis_exe: Some(super::UpdateAsset {
                url: "https://example.com/setup.exe".into(),
                sha256: "b".repeat(64),
                size_bytes: 200,
            }),
        };
        let (kind, selected) = super::select_update_asset(&assets).expect("asset selected");
        if cfg!(windows) {
            assert!(matches!(kind, AssetKind::NsisExe));
            assert_eq!(selected.url, "https://example.com/setup.exe");
        } else {
            assert!(matches!(kind, AssetKind::PortableZip));
            assert_eq!(selected.url, "https://example.com/app.zip");
        }
    }

    #[test]
    fn portable_layout_rejects_core_only_archive_polluting_root() {
        let bad = vec![
            super::StagedFile {
                relative_path: "stage-manifest.json".into(),
                sha256: "a".repeat(64),
            },
            super::StagedFile {
                relative_path: "nirmal-core/uv.lock".into(),
                sha256: "b".repeat(64),
            },
        ];
        let err = super::validate_portable_payload_layout(&bad).expect_err("should reject");
        assert_eq!(err.code, "incompatible_portable_payload");

        let core_runtime_only = vec![super::StagedFile {
            relative_path: "nirmal-core-runtime/nirmal-core/uv.lock".into(),
            sha256: "c".repeat(64),
        }];
        assert!(super::validate_portable_payload_layout(&core_runtime_only).is_ok());

        let full_bundle = vec![
            super::StagedFile {
                relative_path: "nirmal-studio.exe".into(),
                sha256: "d".repeat(64),
            },
            super::StagedFile {
                relative_path: "nirmal-core-runtime/nirmal-core/uv.lock".into(),
                sha256: "e".repeat(64),
            },
        ];
        assert!(super::validate_portable_payload_layout(&full_bundle).is_ok());
    }

    #[test]
    fn prune_superseded_staging_dirs_keeps_newer_and_non_version_entries() {
        let root =
            std::env::temp_dir().join(format!("nirmal-update-prune-{}", uuid::Uuid::new_v4()));
        let staging = root.join("staging");
        std::fs::create_dir_all(staging.join("2.0.3")).unwrap();
        std::fs::create_dir_all(staging.join("2.0.5")).unwrap();
        std::fs::create_dir_all(staging.join("2.0.6")).unwrap();
        std::fs::create_dir_all(staging.join("not-a-version")).unwrap();
        std::fs::write(staging.join("2.0.3/payload.exe"), b"old").unwrap();
        std::fs::write(staging.join("2.0.5/payload.exe"), b"cur").unwrap();
        std::fs::write(staging.join("2.0.6/payload.exe"), b"new").unwrap();
        std::fs::write(staging.join("not-a-version/keep.txt"), b"keep").unwrap();
        let ctx = UpdaterContext {
            state_path: root.join("update_state.json"),
            staging_dir: staging.clone(),
            manifest_url: "https://default.example/update.json".into(),
            current_version: "2.0.5".into(),
        };
        let mut state = UpdateState {
            pending_applied_version: Some("2.0.5".into()),
            last_error: Some(super::UpdateError::new("in_place_update_failed", "old err")),
            ..UpdateState::default()
        };
        assert!(reconcile_pending_applied_version(&ctx, &mut state));
        assert_eq!(state.last_error, None);
        assert!(!staging.join("2.0.3").exists());
        assert!(!staging.join("2.0.5").exists());
        assert!(staging.join("2.0.6").exists());
        assert!(staging.join("not-a-version").exists());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn handle_update_failed_arg_clears_pending_and_records_last_error() {
        let root =
            std::env::temp_dir().join(format!("nirmal-update-fail-{}", uuid::Uuid::new_v4()));
        let ctx = UpdaterContext {
            state_path: root.join("update_state.json"),
            staging_dir: root.join("staging"),
            manifest_url: "https://default.example/update.json".into(),
            current_version: "2.0.5".into(),
        };
        let initial = UpdateState {
            pending_applied_version: Some("2.0.6".into()),
            ..UpdateState::default()
        };
        super::save_state(&ctx, &initial).expect("save initial state");
        super::record_launch_update_status_from_args(
            &ctx,
            vec!["--update-failed=2.0.6".to_owned()],
        );
        let updated = super::load_state(&ctx);
        assert_eq!(updated.pending_applied_version, None);
        let err = updated.last_error.expect("last_error should be recorded");
        assert_eq!(err.code, "in_place_update_failed");
        assert!(err.message.contains("2.0.6"));
        let _ = std::fs::remove_dir_all(root);
    }
}
