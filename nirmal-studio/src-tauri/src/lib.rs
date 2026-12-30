use serde::Serialize;
use tauri::{Manager, State};

mod core_runtime;
use core_runtime::{CoreConnection, CoreRuntime, RuntimeConfigSnapshot, UserRuntimeConfig};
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
        processing_workers_ready: false,
        status_message: connection.status_message.clone(),
    }
}

#[tauri::command]
fn get_shell_status(runtime: State<'_, CoreRuntime>) -> ShellStatus {
    let connection = runtime.connection();
    shell_status(&runtime, &connection)
}

#[tauri::command]
fn get_core_connection(runtime: State<'_, CoreRuntime>) -> CoreConnection {
    runtime.connection()
}

#[tauri::command]
fn get_runtime_config(runtime: State<'_, CoreRuntime>) -> RuntimeConfigSnapshot {
    runtime.runtime_config_snapshot()
}

#[tauri::command]
fn save_runtime_config(
    config: UserRuntimeConfig,
    runtime: State<'_, CoreRuntime>,
) -> Result<RuntimeRestartStatus, String> {
    let core_connection = runtime.save_runtime_config(config)?;
    Ok(RuntimeRestartStatus {
        shell_status: shell_status(&runtime, &core_connection),
        core_connection,
    })
}

#[tauri::command]
fn reset_runtime_config(runtime: State<'_, CoreRuntime>) -> Result<RuntimeRestartStatus, String> {
    let core_connection = runtime.reset_runtime_config()?;
    Ok(RuntimeRestartStatus {
        shell_status: shell_status(&runtime, &core_connection),
        core_connection,
    })
}

pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let resource_dir = app.path().resource_dir().ok();
            let app_data_dir = app.path().app_data_dir().ok();
            app.manage(CoreRuntime::start(resource_dir, app_data_dir));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_shell_status,
            get_core_connection,
            get_runtime_config,
            save_runtime_config,
            reset_runtime_config,
            upscale_picker::pick_upscale_files,
            upscale_picker::pick_upscale_folder,
            upscale_picker::pick_output_directory,
            upscale_picker::inspect_upscale_source_path
        ])
        .run(tauri::generate_context!())
        .expect("error while running Nirmal Studio");
}
