use serde::Serialize;
use tauri::Manager;

mod core_runtime;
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
    session_id: Option<String>,
    base_url: Option<String>,
    port: Option<u16>,
    status_message: String,
}

#[tauri::command]
fn get_shell_status(state: tauri::State<'_, core_runtime::CoreRuntimeManager>) -> ShellStatus {
    let view = state.status_view();
    ShellStatus {
        app_name: "Nirmal Studio",
        app_version: env!("CARGO_PKG_VERSION"),
        stage: "api-v2-desktop",
        protocol_version: view.protocol_version,
        core_runtime_present: view.core_runtime_present,
        core_process_connected: view.core_process_connected,
        processing_workers_ready: view.processing_workers_ready,
        session_id: view.session_id,
        base_url: view.base_url,
        port: view.port,
        status_message: view.status_message,
    }
}

pub fn run() {
    let runtime = core_runtime::CoreRuntimeManager::new();
    let runtime_for_setup = runtime.clone();

    let app = tauri::Builder::default()
        .manage(runtime)
        .setup(move |_app| {
            runtime_for_setup.start_async();
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_shell_status,
            core_runtime::get_core_session,
            core_runtime::retry_core_connection,
            upscale_picker::pick_upscale_files,
            upscale_picker::pick_upscale_folder,
            upscale_picker::pick_output_directory,
            upscale_picker::inspect_upscale_source_path,
            upscale_picker::open_local_output_path,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Nirmal Studio");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            if let Some(manager) = app_handle.try_state::<core_runtime::CoreRuntimeManager>() {
                manager.shutdown();
            }
        }
    });
}
