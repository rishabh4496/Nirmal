use serde::Serialize;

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
    status_message: &'static str,
}

#[tauri::command]
fn get_shell_status() -> ShellStatus {
    ShellStatus {
        app_name: "Nirmal Studio",
        app_version: env!("CARGO_PKG_VERSION"),
        stage: "stage-1-scaffold",
        protocol_version: 1,
        core_runtime_present: true,
        core_process_connected: false,
        processing_workers_ready: false,
        status_message: "This is the Stage 1 desktop shell. The core runtime scaffold exists, but core process launch is not wired in this shell yet and processing workers are not implemented yet.",
    }
}

pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            get_shell_status,
            upscale_picker::pick_upscale_files,
            upscale_picker::pick_upscale_folder,
            upscale_picker::pick_output_directory,
            upscale_picker::inspect_upscale_source_path,
            upscale_picker::open_local_output_path,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Nirmal Studio");
}
