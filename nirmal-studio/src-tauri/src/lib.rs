use serde::Serialize;
use tauri::{Manager, State};

mod core_runtime;
mod job_object;
use core_runtime::{
    CoreConnection, CoreLogTailResponse, CoreRuntime, RuntimeConfigSnapshot, StartupMilestone,
    UserRuntimeConfig,
};
pub mod bootstrap;
pub use core_runtime::inject_managed_ffmpeg_env;
pub mod updater;
mod upscale_picker;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ShellStatus {
    app_name: &'static str,
    app_version: &'static str,
    stage: &'static str,
    protocol_version: u32,
    core_runtime_present: bool,
    core_process_connected: bool,
    processing_workers_ready: bool,
    status_message: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct RuntimeRestartStatus {
    core_connection: CoreConnection,
    shell_status: ShellStatus,
}

fn shell_status(runtime: &CoreRuntime, connection: &CoreConnection) -> ShellStatus {
    ShellStatus {
        app_name: "Nirmal Studio",
        app_version: env!("CARGO_PKG_VERSION"),
        stage: "Stage 1 telemetry",
        protocol_version: 1,
        core_runtime_present: runtime.runtime_present(),
        core_process_connected: connection.connected,
        processing_workers_ready: runtime
            .startup_milestone()
            .processing_workers_ready
            .unwrap_or(false),
        status_message: connection.status_message.clone(),
    }
}

#[tauri::command]
fn get_shell_status(runtime: State<'_, std::sync::Arc<CoreRuntime>>) -> ShellStatus {
    let connection = runtime.connection();
    shell_status(&runtime, &connection)
}

#[tauri::command]
fn get_core_connection(runtime: State<'_, std::sync::Arc<CoreRuntime>>) -> CoreConnection {
    runtime.connection()
}

#[tauri::command]
fn get_startup_milestone(runtime: State<'_, std::sync::Arc<CoreRuntime>>) -> StartupMilestone {
    runtime.startup_milestone()
}

#[tauri::command]
fn complete_splash_transition(app: tauri::AppHandle) -> Result<(), String> {
    let main = app
        .get_webview_window("main")
        .ok_or_else(|| "The Studio window is unavailable.".to_owned())?;
    main.show()
        .map_err(|error| format!("Could not show the Studio window: {error}"))?;
    main.set_focus()
        .map_err(|error| format!("Could not focus the Studio window: {error}"))?;
    if let Some(splash) = app.get_webview_window("splash") {
        let _ = splash.close();
    }
    Ok(())
}

#[tauri::command]
fn get_runtime_config(runtime: State<'_, std::sync::Arc<CoreRuntime>>) -> RuntimeConfigSnapshot {
    runtime.runtime_config_snapshot()
}

#[tauri::command]
async fn save_runtime_config(
    config: UserRuntimeConfig,
    runtime: State<'_, std::sync::Arc<CoreRuntime>>,
) -> Result<RuntimeRestartStatus, String> {
    let runtime = std::sync::Arc::clone(&runtime);
    tauri::async_runtime::spawn_blocking(move || -> Result<RuntimeRestartStatus, String> {
        let core_connection = runtime.save_runtime_config(config)?;
        Ok(RuntimeRestartStatus {
            shell_status: shell_status(&runtime, &core_connection),
            core_connection,
        })
    })
    .await
    .map_err(|error| format!("Saving the runtime configuration failed: {error}"))?
}

#[tauri::command]
async fn reset_runtime_config(
    runtime: State<'_, std::sync::Arc<CoreRuntime>>,
) -> Result<RuntimeRestartStatus, String> {
    let runtime = std::sync::Arc::clone(&runtime);
    tauri::async_runtime::spawn_blocking(move || -> Result<RuntimeRestartStatus, String> {
        let core_connection = runtime.reset_runtime_config()?;
        Ok(RuntimeRestartStatus {
            shell_status: shell_status(&runtime, &core_connection),
            core_connection,
        })
    })
    .await
    .map_err(|error| format!("Resetting the runtime configuration failed: {error}"))?
}

#[tauri::command]
fn get_core_log_tail(
    runtime: State<'_, std::sync::Arc<CoreRuntime>>,
    after_seq: Option<u64>,
    limit: Option<usize>,
) -> CoreLogTailResponse {
    runtime.get_log_tail(after_seq, limit)
}

#[tauri::command]
fn clear_core_logs(runtime: State<'_, std::sync::Arc<CoreRuntime>>) -> u64 {
    runtime.clear_logs()
}

#[tauri::command]
async fn get_standalone_bootstrap_status(
    manager: State<'_, bootstrap::BootstrapManager>,
    runtime: State<'_, std::sync::Arc<CoreRuntime>>,
) -> Result<bootstrap::StandaloneBootstrapStatus, String> {
    // Status probes spawn interpreters; keep them off the UI thread.
    let manager = manager.inner().clone();
    let runtime = std::sync::Arc::clone(&runtime);
    tauri::async_runtime::spawn_blocking(move || {
        let mut status = manager.status();
        // A packaged first-run bootstrap is an install too: report it so the setup card
        // offers Cancel and does not start a competing install.
        if runtime.is_session_building() && !status.installing {
            status.installing = true;
            status.active_component = Some("uv_python".to_owned());
        }
        status
    })
    .await
    .map_err(|error| format!("Standalone status check failed: {error}"))
}

#[tauri::command]
async fn install_standalone_component(
    app: tauri::AppHandle,
    runtime: State<'_, std::sync::Arc<CoreRuntime>>,
    manager: State<'_, bootstrap::BootstrapManager>,
    component: String,
    profile: Option<String>,
) -> Result<bootstrap::StandaloneBootstrapStatus, String> {
    manager.set_app_handle(app);
    let runtime = std::sync::Arc::clone(&runtime);
    let manager = manager.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        manager.install(&runtime, &component, profile.as_deref())
    })
    .await
    .map_err(|error| format!("Standalone installation task failed: {error}"))?
}

#[tauri::command]
fn cancel_standalone_install(
    manager: State<'_, bootstrap::BootstrapManager>,
    runtime: State<'_, std::sync::Arc<CoreRuntime>>,
) -> bool {
    // Cancels a component install and/or the packaged first-run bootstrap. Both share
    // the job-tree kill path, so the uv process tree is terminated either way.
    let install_cancelled = manager.cancel();
    let startup_cancelled = runtime.cancel_session_build();
    install_cancelled || startup_cancelled
}

/// Reveals a local output file in Windows Explorer with it selected.
#[tauri::command]
async fn open_output_in_explorer(path: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || reveal_output_in_explorer(&path))
        .await
        .map_err(|error| format!("Opening the output location failed: {error}"))?
}

fn reveal_output_in_explorer(raw: &str) -> Result<String, String> {
    use std::path::{Component, Path};

    let requested = raw.trim();
    if requested.is_empty() {
        return Err("No output path was provided.".to_owned());
    }
    if requested.starts_with("\\\\") || requested.starts_with("//") {
        return Err("Network (UNC) paths cannot be opened from Nirmal Studio.".to_owned());
    }
    if Path::new(requested)
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err("Output paths must not contain '..' segments.".to_owned());
    }
    if has_reparse_or_symlink_component(Path::new(requested))? {
        return Err("Symbolic links and reparse points cannot be opened from Nirmal Studio.".to_owned());
    }
    let canonical = std::fs::canonicalize(requested)
        .map_err(|_| "The output path does not exist on disk.".to_owned())?;
    let display = canonical.to_string_lossy().into_owned();
    if display.starts_with(r"\\?\UNC\") {
        return Err("Network (UNC) paths cannot be opened from Nirmal Studio.".to_owned());
    }
    let display = display.strip_prefix(r"\\?\").unwrap_or(&display).to_owned();
    launch_explorer_select(&display)?;
    Ok(display)
}

fn has_reparse_or_symlink_component(path: &std::path::Path) -> Result<bool, String> {
    let mut current = std::path::PathBuf::new();
    for component in path.components() {
        current.push(component.as_os_str());
        if matches!(component, std::path::Component::Prefix(_)) {
            continue;
        }
        if let Ok(metadata) = std::fs::symlink_metadata(&current) {
            if metadata.file_type().is_symlink() {
                return Ok(true);
            }
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
                if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

#[cfg(windows)]
fn launch_explorer_select(path: &str) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    // Detached: Explorer is a GUI process and is never waited on. The path is quoted
    // with raw_arg so Rust does not re-escape the /select, argument.
    std::process::Command::new("explorer.exe")
        .raw_arg(format!("/select,\"{path}\""))
        .spawn()
        .map(|_child| ())
        .map_err(|error| format!("Could not open Windows Explorer: {error}"))
}

#[cfg(not(windows))]
fn launch_explorer_select(_path: &str) -> Result<(), String> {
    Err("Opening the output location is supported on Windows only.".to_owned())
}

fn sleep_command_spec() -> (&'static str, &'static [&'static str]) {
    ("rundll32.exe", &["powrprof.dll,SetSuspendState", "0,1,0"])
}

fn map_sleep_exit(success: bool, code: Option<i32>) -> Result<bool, String> {
    if success {
        Ok(true)
    } else {
        Err(format!(
            "Windows sleep command exited with status {}.",
            code.map_or_else(|| "unknown".to_owned(), |value| value.to_string())
        ))
    }
}

/// Requests Windows sleep when explicitly invoked by user-armed Overnight Mode.
#[tauri::command]
async fn request_system_sleep() -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(invoke_system_sleep)
        .await
        .map_err(|error| format!("System sleep task failed: {error}"))?
}

#[cfg(windows)]
fn invoke_system_sleep() -> Result<bool, String> {
    use std::os::windows::process::CommandExt;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let (program, args) = sleep_command_spec();
    let status = std::process::Command::new(program)
        .args(args)
        .creation_flags(CREATE_NO_WINDOW)
        .status()
        .map_err(|error| format!("Could not invoke Windows sleep: {error}"))?;
    map_sleep_exit(status.success(), status.code())
}

#[cfg(not(windows))]
fn invoke_system_sleep() -> Result<bool, String> {
    Err("System sleep is supported on Windows only.".to_owned())
}

#[tauri::command]
async fn check_for_updates(
    manual: Option<bool>,
    manifest_url: Option<String>,
) -> Result<updater::UpdateCheckResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let ctx = updater::UpdaterContext::default();
        updater::check_for_updates_with_manifest(
            &ctx,
            manual.unwrap_or(false),
            manifest_url.as_deref(),
        )
    })
    .await
    .map_err(|error| format!("Update check task failed: {error}"))
}

#[tauri::command]
fn get_update_state() -> updater::UpdateState {
    updater::get_update_state(&updater::UpdaterContext::default())
}

#[tauri::command]
fn set_auto_update_check(enabled: bool) -> Result<updater::UpdateState, updater::UpdateError> {
    updater::set_auto_update_check(&updater::UpdaterContext::default(), enabled)
}

#[tauri::command]
fn snooze_update(
    version: String,
    hours: Option<u64>,
) -> Result<updater::UpdateState, updater::UpdateError> {
    updater::snooze_update(
        &updater::UpdaterContext::default(),
        version,
        hours.unwrap_or(24),
    )
}

#[tauri::command]
async fn download_and_stage_update(
    app: tauri::AppHandle,
    manifest_url: Option<String>,
) -> Result<updater::StagedUpdate, updater::UpdateError> {
    use tauri::Emitter;
    tauri::async_runtime::spawn_blocking(move || {
        let ctx = updater::UpdaterContext::default();
        updater::download_and_stage_update(&ctx, manifest_url.as_deref(), |progress| {
            let _ = app.emit("update-progress", progress);
        })
    })
    .await
    .map_err(|error| updater::UpdateError {
        code: "update_download_task_failed".to_owned(),
        message: error.to_string(),
    })?
}

#[tauri::command]
async fn apply_staged_update(
    app: tauri::AppHandle,
    runtime: State<'_, std::sync::Arc<CoreRuntime>>,
    staged_id: Option<String>,
    launch_after: Option<bool>,
) -> Result<updater::ApplyUpdateResult, updater::UpdateError> {
    let runtime = std::sync::Arc::clone(&runtime);
    let runtime_for_apply = std::sync::Arc::clone(&runtime);
    let result = tauri::async_runtime::spawn_blocking(move || {
        let staged_id = staged_id.ok_or_else(|| updater::UpdateError {
            code: "missing_staged_id".to_owned(),
            message: "A staged update ID is required.".to_owned(),
        })?;
        let ctx = updater::UpdaterContext::default();
        let staged = updater::load_staged_update(&ctx, &staged_id)?;
        let install_dir = std::env::current_exe()
            .map_err(|error| updater::UpdateError {
                code: "install_directory_unavailable".to_owned(),
                message: error.to_string(),
            })?
            .parent()
            .map(std::path::Path::to_path_buf)
            .ok_or_else(|| updater::UpdateError {
                code: "install_directory_unavailable".to_owned(),
                message: "The application executable has no parent directory.".to_owned(),
            })?;
        updater::verify_staged_update_payload(&ctx, &staged)?;
        updater::ensure_install_dir_writable(&install_dir)?;
        if let Err(error) = stop_core_runtime_for_update(&runtime_for_apply) {
            if !runtime_for_apply.connection().connected {
                runtime_for_apply.spawn_startup();
            }
            return Err(error);
        }
        let apply_result = updater::apply_staged_update_verified(
            &ctx,
            &staged,
            &install_dir,
            launch_after.unwrap_or(true),
        );
        if apply_result.is_err() {
            runtime_for_apply.spawn_startup();
        }
        apply_result
    })
    .await
    .map_err(|error| updater::UpdateError {
        code: "update_apply_task_failed".to_owned(),
        message: error.to_string(),
    })??;

    // Exit cleanly so the detached --in-place-update installer can swap nirmal-studio.exe
    // and relaunch the updated version seamlessly.
    if result.launched_installer && result.requires_restart {
        let app_to_exit = app.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(350));
            app_to_exit.exit(0);
        });
    }
    Ok(result)
}

fn stop_core_runtime_for_update(runtime: &CoreRuntime) -> Result<(), updater::UpdateError> {
    stop_core_runtime_with_timeout(runtime, std::time::Duration::from_secs(8));
    Ok(())
}

fn stop_core_runtime_with_timeout(runtime: &CoreRuntime, max_wait: std::time::Duration) {
    let connection = runtime.connection();
    if !connection.connected {
        return;
    }
    let (Some(port), Some(token)) = (connection.port, connection.session_token) else {
        runtime.force_stop_session();
        return;
    };
    let deadline = std::time::Instant::now() + max_wait;
    let request_timeout = max_wait.min(std::time::Duration::from_secs(2));
    let shutdown_requested = ureq::AgentBuilder::new()
        .redirects(0)
        .timeout(request_timeout)
        .build()
        .post(&format!("http://127.0.0.1:{port}/api/v1/shutdown"))
        .set("Authorization", &format!("Bearer {token}"))
        .call()
        .is_ok_and(|response| response.status() == 202);
    if !shutdown_requested {
        runtime.force_stop_session();
        return;
    }
    while std::time::Instant::now() < deadline {
        if !runtime.connection().connected {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    runtime.force_stop_session();
}

struct ShutdownGuard(std::sync::atomic::AtomicBool);

fn run_graceful_shutdown_once(app: &tauri::AppHandle) {
    if let Some(guard) = app.try_state::<ShutdownGuard>() {
        if guard.0.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
    }
    if let Some(runtime) = app.try_state::<std::sync::Arc<CoreRuntime>>() {
        stop_core_runtime_with_timeout(runtime.inner(), std::time::Duration::from_secs(3));
    }
}

fn should_exit_on_splash_close(
    label: &str,
    is_close_requested: bool,
    main_visible: Option<bool>,
) -> bool {
    label == "splash" && is_close_requested && main_visible != Some(true)
}

pub fn run() {
    tauri::Builder::default()
        .on_window_event(|window, event| {
            let is_close_requested = matches!(event, tauri::WindowEvent::CloseRequested { .. });
            if window.label() == "main" && is_close_requested {
                run_graceful_shutdown_once(window.app_handle());
            } else if window.label() == "splash" && is_close_requested {
                let main_visible = window
                    .app_handle()
                    .get_webview_window("main")
                    .and_then(|main| main.is_visible().ok());
                if should_exit_on_splash_close(window.label(), is_close_requested, main_visible) {
                    run_graceful_shutdown_once(window.app_handle());
                    window.app_handle().exit(0);
                }
            }
        })
        .setup(|app| {
            app.manage(ShutdownGuard(std::sync::atomic::AtomicBool::new(false)));
            updater::record_launch_update_status_from_args(
                &updater::UpdaterContext::default(),
                std::env::args().skip(1),
            );
            let resource_dir = app.path().resource_dir().ok();
            let app_data_dir = app.path().app_data_dir().ok();
            let app_handle = app.handle().clone();
            let runtime = std::sync::Arc::new(CoreRuntime::new_pending(
                resource_dir,
                app_data_dir,
                Some(app_handle),
            ));
            app.manage(std::sync::Arc::clone(&runtime));
            // A first-run packaged bootstrap can take minutes. Start it on a background
            // thread so the native window paints now; status reports "starting" until then.
            runtime.spawn_startup();
            let bootstrap_manager = bootstrap::BootstrapManager::default();
            bootstrap_manager.set_app_handle(app.handle().clone());
            if let Some(app_data_dir) = app.path().app_data_dir().ok() {
                bootstrap_manager.set_runtime_config_file(app_data_dir.join("runtime_config.json"));
            }
            app.manage(bootstrap_manager);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_shell_status,
            get_core_connection,
            get_startup_milestone,
            complete_splash_transition,
            get_runtime_config,
            save_runtime_config,
            reset_runtime_config,
            get_core_log_tail,
            clear_core_logs,
            get_standalone_bootstrap_status,
            install_standalone_component,
            cancel_standalone_install,
            check_for_updates,
            get_update_state,
            set_auto_update_check,
            snooze_update,
            download_and_stage_update,
            apply_staged_update,
            upscale_picker::pick_upscale_files,
            upscale_picker::pick_upscale_folder,
            upscale_picker::pick_output_directory,
            upscale_picker::inspect_upscale_source_path,
            upscale_picker::list_upscale_folder_media,
            open_output_in_explorer,
            request_system_sleep
        ])
        .build(tauri::generate_context!())
        .expect("error while building Nirmal Studio")
        .run(|app_handle, event| {
            if matches!(
                event,
                tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
            ) {
                run_graceful_shutdown_once(app_handle);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::{map_sleep_exit, should_exit_on_splash_close, sleep_command_spec};

    #[test]
    fn splash_close_exits_only_when_main_window_is_not_visible() {
        assert!(should_exit_on_splash_close("splash", true, None));
        assert!(should_exit_on_splash_close("splash", true, Some(false)));
        assert!(!should_exit_on_splash_close("splash", true, Some(true)));
        assert!(!should_exit_on_splash_close("main", true, Some(false)));
        assert!(!should_exit_on_splash_close("splash", false, Some(false)));
    }

    #[test]
    fn sleep_command_spec_uses_expected_windows_suspend_args() {
        let (program, args) = sleep_command_spec();
        assert_eq!(program, "rundll32.exe");
        assert_eq!(args, &["powrprof.dll,SetSuspendState", "0,1,0"]);
    }

    #[test]
    fn sleep_exit_mapping_reports_success_and_failure() {
        assert_eq!(map_sleep_exit(true, Some(0)), Ok(true));
        let err = map_sleep_exit(false, Some(1)).expect_err("non-zero exit should fail");
        assert!(err.contains("1"));
        let unknown = map_sleep_exit(false, None).expect_err("signal exit should fail");
        assert!(unknown.contains("unknown"));
    }
}
