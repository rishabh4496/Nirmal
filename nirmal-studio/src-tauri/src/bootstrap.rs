use crate::core_runtime::{CoreRuntime, UserRuntimeConfig};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use tauri::Emitter;
use uuid::Uuid;
use zip::ZipArchive;

const MAX_EXTRACTED_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const UV_ARCHIVE_URL: &str =
    "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip";
const UV_ARCHIVE_SHA256: &str = "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f";
const FFMPEG_ARCHIVE_URL: &str = "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2027-01-01-12-40/ffmpeg-n9.1-71-g6642cd76fc-win64-lgpl-shared-9.1.zip";
const FFMPEG_ARCHIVE_SHA256: &str =
    "acead485c36f4b4835981f8c93181ee6350027a7d18563e92fc76e8de64ff3f7";
const LTX_REVISION: &str = "f0f2f8607189c78a72420b2b63cb1975b5eca179";
const FASTER_WHISPER_REVISION: &str = "2ce7f9d7a9fbe315a5804a33bf7224d42e101174";
// Use the locked x64 Python 3.12 wheels directly. With uv's first-index
// resolution, a global CUDA extra index can also shadow unrelated PyPI pins.
const CUDA_TORCH: &str = "torch @ https://download-r2.pytorch.org/whl/cu130/torch-2.14.0%2Bcu130-cp312-cp312-win_amd64.whl#sha256=6a20371bf5af2af933a6149e5ec13f7ea7ad506276137dae9386f98d236c02ff";
const CUDA_TORCHVISION: &str = "torchvision @ https://download-r2.pytorch.org/whl/cu130/torchvision-0.29.0%2Bcu130-cp312-cp312-win_amd64.whl#sha256=b33bbcaef5227b66de396163b7a8fb4d444072ffcc4d672774c7368db8f3a52a";

#[derive(Clone, Debug, Serialize)]
pub struct ComponentCheckStatus {
    pub id: String,
    pub label: String,
    pub installed: bool,
    pub version: Option<String>,
    pub path: Option<String>,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct StandaloneBootstrapStatus {
    pub supported: bool,
    pub ready_for_processing: bool,
    pub installing: bool,
    pub active_component: Option<String>,
    pub components: Vec<ComponentCheckStatus>,
}

#[derive(Clone, Debug, Serialize)]
pub struct BootstrapProgressEvent {
    pub component: String,
    pub stage: String,
    pub percent: Option<f64>,
    pub message: String,
    pub done: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct BootstrapPaths {
    pub tools_dir: PathBuf,
    pub uv_executable: PathBuf,
    pub python_install_dir: PathBuf,
    pub ffmpeg_bin_dir: PathBuf,
    pub runtime_venv_dir: PathBuf,
    pub ltx_worker_venv_dir: PathBuf,
    pub runtime_config_file: PathBuf,
    pub search_path_dirs: Option<Vec<PathBuf>>,
}

impl BootstrapPaths {
    /// Creates a deterministic standalone layout rooted at `tools_dir`.
    pub fn under(tools_dir: impl Into<PathBuf>) -> Self {
        let tools_dir = tools_dir.into();
        let app_dir = tools_dir.parent().unwrap_or(&tools_dir).to_path_buf();
        Self {
            uv_executable: tools_dir.join("uv").join("uv.exe"),
            python_install_dir: tools_dir.join("python"),
            ffmpeg_bin_dir: tools_dir.join("ffmpeg").join("bin"),
            runtime_venv_dir: tools_dir.join("runtime-venv"),
            ltx_worker_venv_dir: tools_dir.join("ltx-worker-venv"),
            runtime_config_file: app_dir.join("runtime_config.json"),
            search_path_dirs: None,
            tools_dir,
        }
    }

    pub fn with_runtime_config_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.runtime_config_file = path.into();
        self
    }

    pub fn with_search_path_dirs(mut self, directories: Vec<PathBuf>) -> Self {
        self.search_path_dirs = Some(directories);
        self
    }

    fn supported(&self) -> bool {
        cfg!(windows) && !self.tools_dir.as_os_str().is_empty()
    }
}

impl Default for BootstrapPaths {
    fn default() -> Self {
        let app_dir = env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_default()
            .join("Nirmal Studio");
        Self::under(app_dir.join("tools"))
    }
}

// First launch and the setup panel can request uv at the same time. Publish
// one verified executable, then reuse it for every step of the installation.
static UV_INSTALL_LOCK: Mutex<()> = Mutex::new(());

fn resolve_archive_sha256(
    url: &str,
    default_url: &str,
    default_sha256: &str,
    override_sha256: Option<&str>,
    env_sha256_name: &str,
) -> Result<String, String> {
    if let Some(raw) = override_sha256 {
        let trimmed = raw.trim();
        if trimmed.len() == 64 && trimmed.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Ok(trimmed.to_owned());
        }
        return Err(format!(
            "{env_sha256_name} must be a valid 64-character SHA-256 hex digest."
        ));
    }
    if url == default_url {
        return Ok(default_sha256.to_owned());
    }
    Err(format!(
        "{env_sha256_name} is required when overriding the archive URL."
    ))
}

pub(crate) fn ensure_uv(
    paths: &BootstrapPaths,
    cancel: &AtomicBool,
    progress: impl FnMut(ArchiveProgress, &str),
) -> Result<PathBuf, String> {
    let _lock = UV_INSTALL_LOCK
        .lock()
        .map_err(|_| "uv installation lock failed.")?;
    if is_symlink_or_reparse_point(&paths.uv_executable) {
        return Err("Managed uv executable cannot be a symlink or reparse point.".into());
    }
    if let Some(uv_parent) = paths.uv_executable.parent() {
        if is_symlink_or_reparse_point(uv_parent) {
            return Err("Managed uv directory cannot be a symlink or reparse point.".into());
        }
    }
    if paths.uv_executable.is_file() {
        return Ok(paths.uv_executable.clone());
    }
    if let Some(path) = find_on_path_from(paths.search_path_dirs.as_deref(), "uv.exe") {
        return Ok(path);
    }
    if cancel.load(Ordering::Acquire) {
        return Err("Installation cancelled by user.".into());
    }
    let url = env::var("NIRMAL_UV_ARCHIVE_URL")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| UV_ARCHIVE_URL.into());
    let override_hash = env::var("NIRMAL_UV_ARCHIVE_SHA256").ok();
    let expected_sha256 = resolve_archive_sha256(
        &url,
        UV_ARCHIVE_URL,
        UV_ARCHIVE_SHA256,
        override_hash.as_deref(),
        "NIRMAL_UV_ARCHIVE_SHA256",
    )?;
    download_and_extract_archive_with_cancel(
        &url,
        Some(&expected_sha256),
        paths
            .uv_executable
            .parent()
            .ok_or("Missing managed uv directory.")?,
        ArchiveSelection::Uv,
        cancel,
        progress,
    )
    .map_err(|error| format!("Could not install uv for Windows x64: {error}"))?;
    Ok(paths.uv_executable.clone())
}

#[derive(Clone, Debug, Default)]
pub struct BootstrapState {
    pub installing: bool,
    pub active_component: Option<String>,
}

#[derive(Clone, Default)]
pub struct BootstrapManager {
    paths: Arc<Mutex<Option<BootstrapPaths>>>,
    state: Arc<Mutex<BootstrapState>>,
    cancel: Arc<AtomicBool>,
    app_handle: Arc<Mutex<Option<tauri::AppHandle>>>,
}

impl BootstrapManager {
    pub fn with_paths(paths: BootstrapPaths) -> Self {
        Self {
            paths: Arc::new(Mutex::new(Some(paths))),
            ..Self::default()
        }
    }

    pub fn set_app_handle(&self, app_handle: tauri::AppHandle) {
        if let Ok(mut slot) = self.app_handle.lock() {
            *slot = Some(app_handle);
        }
    }

    pub fn set_runtime_config_file(&self, path: impl Into<PathBuf>) {
        let Ok(mut slot) = self.paths.lock() else {
            return;
        };
        let paths = slot.get_or_insert_with(BootstrapPaths::default);
        paths.runtime_config_file = path.into();
    }

    pub fn status(&self) -> StandaloneBootstrapStatus {
        let paths = self.paths();
        let state = self
            .state
            .lock()
            .map(|state| state.clone())
            .unwrap_or_default();
        check_bootstrap_status(&paths, &state)
    }

    pub fn cancel(&self) -> bool {
        let installing = self
            .state
            .lock()
            .map(|state| state.installing)
            .unwrap_or(false);
        if installing {
            self.cancel.store(true, Ordering::Release);
        }
        installing
    }

    pub fn install(
        &self,
        runtime: &CoreRuntime,
        component: &str,
        profile: Option<&str>,
    ) -> Result<StandaloneBootstrapStatus, String> {
        if !cfg!(windows) {
            return Err("Standalone environment installation is supported on Windows only.".into());
        }
        let component = component.trim().to_ascii_lowercase();
        if !matches!(
            component.as_str(),
            "uv_python" | "ffmpeg" | "ai_stack" | "ltx_worker" | "all"
        ) {
            return Err(format!("Unknown standalone component: {component}"));
        }
        let profile = profile.unwrap_or("cuda").to_ascii_lowercase();
        if !matches!(profile.as_str(), "cuda" | "cpu") {
            return Err("Compute profile must be 'cuda' or 'cpu'.".into());
        }
        {
            let mut state = self
                .state
                .lock()
                .map_err(|_| "Standalone bootstrap state is unavailable.".to_owned())?;
            if state.installing {
                return Err("A standalone component installation is already running.".into());
            }
            state.installing = true;
            state.active_component = Some(component.clone());
        }
        self.cancel.store(false, Ordering::Release);

        let paths = self.paths();
        let result = self.install_requested(runtime, &paths, &component, &profile);
        clear_python_probe_cache();
        if let Ok(mut state) = self.state.lock() {
            state.installing = false;
            state.active_component = None;
        }
        match result {
            Ok(()) => {
                self.emit(
                    runtime,
                    &BootstrapProgressEvent {
                        component,
                        stage: "complete".into(),
                        percent: Some(100.0),
                        message: "Standalone installation complete.".into(),
                        done: true,
                        error: None,
                    },
                );
                Ok(self.status())
            }
            Err(error) => {
                let error = if self.cancel.load(Ordering::Acquire) {
                    "Installation cancelled by user.".to_owned()
                } else {
                    error
                };
                self.emit(
                    runtime,
                    &BootstrapProgressEvent {
                        component,
                        stage: "failed".into(),
                        percent: None,
                        message: error.clone(),
                        done: true,
                        error: Some(error.clone()),
                    },
                );
                Err(error)
            }
        }
    }

    fn paths(&self) -> BootstrapPaths {
        self.paths
            .lock()
            .ok()
            .and_then(|paths| paths.clone())
            .unwrap_or_default()
    }

    fn install_requested(
        &self,
        runtime: &CoreRuntime,
        paths: &BootstrapPaths,
        component: &str,
        profile: &str,
    ) -> Result<(), String> {
        if component == "all" {
            for item in ["uv_python", "ffmpeg", "ai_stack"] {
                self.check_cancelled()?;
                if self.component_installed(paths, runtime, item) {
                    self.status_line(
                        runtime,
                        item,
                        "check",
                        format!("{item} is already installed; skipping."),
                    );
                    continue;
                }
                self.install_one(runtime, paths, item, profile)?;
            }
            return Ok(());
        }
        self.install_one(runtime, paths, component, profile)
    }

    fn component_installed(&self, paths: &BootstrapPaths, runtime: &CoreRuntime, id: &str) -> bool {
        check_bootstrap_status(paths, &BootstrapState::default())
            .components
            .iter()
            .find(|item| item.id == id)
            .is_some_and(|item| item.installed)
            || match id {
                "ai_stack" => runtime
                    .runtime_config_snapshot()
                    .config
                    .python_executable
                    .is_some_and(|path| Path::new(&path).is_file()),
                "ltx_worker" => runtime
                    .runtime_config_snapshot()
                    .config
                    .ltx_worker_python
                    .is_some_and(|path| Path::new(&path).is_file()),
                _ => false,
            }
    }

    fn install_one(
        &self,
        runtime: &CoreRuntime,
        paths: &BootstrapPaths,
        component: &str,
        profile: &str,
    ) -> Result<(), String> {
        self.check_cancelled()?;
        match component {
            "uv_python" => self.ensure_uv_python(runtime, paths).map(|_| ()),
            "ffmpeg" => self.install_ffmpeg(runtime, paths),
            "ai_stack" => self.install_ai_stack(runtime, paths, profile),
            "ltx_worker" => self.install_ltx_worker(runtime, paths),
            _ => Err(format!("Unknown standalone component: {component}")),
        }
    }

    fn ensure_uv_python(
        &self,
        runtime: &CoreRuntime,
        paths: &BootstrapPaths,
    ) -> Result<PathBuf, String> {
        let uv = ensure_uv(paths, &self.cancel, |progress, message| {
            self.download_progress(runtime, "uv_python", "download", progress.percent, message)
        })?;

        let managed_python_exists = find_python_under(&paths.python_install_dir).is_some();
        if !managed_python_exists {
            self.status_line(
                runtime,
                "uv_python",
                "python",
                "Installing managed Python 3.12 with uv.",
            );
            let mut command = Command::new(&uv);
            command
                .args(["python", "install", "3.12", "--no-bin", "--no-registry"])
                .env("UV_PYTHON_INSTALL_DIR", &paths.python_install_dir)
                .env("UV_NO_CONFIG", "1");
            self.run_logged_command(runtime, "uv_python", "python", &mut command)?;
        }
        if find_python_under(&paths.python_install_dir).is_none() {
            return Err("uv completed without creating a managed Python 3.12 executable.".into());
        }
        Ok(uv)
    }

    fn install_ffmpeg(&self, runtime: &CoreRuntime, paths: &BootstrapPaths) -> Result<(), String> {
        self.status_line(
            runtime,
            "ffmpeg",
            "download",
            "Downloading the FFmpeg essentials archive.",
        );
        let url = env::var("NIRMAL_FFMPEG_ARCHIVE_URL")
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| FFMPEG_ARCHIVE_URL.into());
        let override_hash = env::var("NIRMAL_FFMPEG_ARCHIVE_SHA256").ok();
        let expected_sha256 = resolve_archive_sha256(
            &url,
            FFMPEG_ARCHIVE_URL,
            FFMPEG_ARCHIVE_SHA256,
            override_hash.as_deref(),
            "NIRMAL_FFMPEG_ARCHIVE_SHA256",
        )?;
        let extracted = download_and_extract_archive_with_cancel(
            &url,
            Some(&expected_sha256),
            &paths.ffmpeg_bin_dir,
            ArchiveSelection::FfmpegTools,
            &self.cancel,
            |progress, message| {
                self.download_progress(runtime, "ffmpeg", "download", progress.percent, message)
            },
        )?;
        let ffmpeg_found = extracted.iter().any(|path| {
            path.file_name()
                .is_some_and(|name| name.eq_ignore_ascii_case("ffmpeg.exe"))
        });
        let ffprobe_found = extracted.iter().any(|path| {
            path.file_name()
                .is_some_and(|name| name.eq_ignore_ascii_case("ffprobe.exe"))
        });
        if !ffmpeg_found
            || !ffprobe_found
            || !paths.ffmpeg_bin_dir.join("ffmpeg.exe").is_file()
            || !paths.ffmpeg_bin_dir.join("ffprobe.exe").is_file()
        {
            return Err("The FFmpeg archive did not provide both ffmpeg.exe and ffprobe.exe under a bin directory.".into());
        }
        self.status_line(
            runtime,
            "ffmpeg",
            "verify",
            "Verified managed ffmpeg.exe and ffprobe.exe.",
        );
        Ok(())
    }

    fn install_ai_stack(
        &self,
        runtime: &CoreRuntime,
        paths: &BootstrapPaths,
        profile: &str,
    ) -> Result<(), String> {
        let uv = self.ensure_uv_python(runtime, paths)?;
        fs::create_dir_all(&paths.tools_dir).map_err(|error| error.to_string())?;
        let python = paths.runtime_venv_dir.join("Scripts").join("python.exe");
        self.create_venv(runtime, "ai_stack", &uv, &paths.runtime_venv_dir)?;
        self.status_line(
            runtime,
            "ai_stack",
            "packages",
            format!("Installing the {profile} Core AI Python stack."),
        );

        // faster-whisper requires the onnxruntime namespace. The CPU and CUDA
        // distributions install overlapping DLLs, so install its dependencies
        // explicitly and keep exactly one provider distribution in each venv.
        let mut packages = vec![
            "fastapi==0.170.0",
            "uvicorn==0.58.0",
            "websockets==17.4",
            "pydantic==2.14.4",
            "numpy==2.5.5",
            "pillow==13.0.0",
            "scipy==1.18.1",
            "av==19.1.0",
            "safetensors==0.8.0",
            "spandrel==0.4.2",
            "spandrel-extra-arches==0.2.0",
            "rfdetr==1.14.1",
            "ctranslate2==4.9.5",
            "huggingface-hub==2.8.0",
            "tokenizers==0.23.3",
            "tqdm==4.70.2",
        ];
        if profile == "cuda" {
            packages.extend([
                CUDA_TORCH,
                CUDA_TORCHVISION,
                "onnxruntime-gpu==1.32.0",
                // CTranslate2 still loads cublas64_12.dll at inference time.
                "nvidia-cublas-cu12==12.9.2.10",
                "PyNvVideoCodec @ https://pypi.nvidia.com/pynvvideocodec/pynvvideocodec-3.0.0-cp312-cp312-win_amd64.whl#sha256=b0f68bd598b9f2db46e8e23abbf562d6c8c59c545135469859762fa909c168a7",
            ]);
        } else {
            packages.extend([
                "torch==2.14.0",
                "torchvision==0.29.0",
                "onnxruntime==1.32.0",
            ]);
        }
        self.install_packages(runtime, "ai_stack", &uv, &python, &packages)?;
        let whisper = format!(
            "faster-whisper @ https://github.com/SYSTRAN/faster-whisper/archive/{FASTER_WHISPER_REVISION}.zip"
        );
        self.install_packages(runtime, "ai_stack", &uv, &python, &["--no-deps", &whisper])?;

        let mut config = runtime.runtime_config_snapshot().config;
        config.python_executable = Some(python.to_string_lossy().into_owned());
        runtime.save_runtime_config(config)?;
        self.status_line(
            runtime,
            "ai_stack",
            "configure",
            "Saved the managed runtime Python in runtime_config.json.",
        );
        Ok(())
    }

    fn install_packages(
        &self,
        runtime: &CoreRuntime,
        component: &str,
        uv: &Path,
        python: &Path,
        packages: &[&str],
    ) -> Result<(), String> {
        let mut command = Command::new(uv);
        command
            .args(["pip", "install", "--python"])
            .arg(python)
            .args(packages)
            .env("UV_PYTHON_INSTALL_DIR", self.paths().python_install_dir)
            .env("UV_NO_CONFIG", "1");
        self.run_logged_command(runtime, component, "packages", &mut command)
    }

    fn install_ltx_worker(
        &self,
        runtime: &CoreRuntime,
        paths: &BootstrapPaths,
    ) -> Result<(), String> {
        let uv = self.ensure_uv_python(runtime, paths)?;
        let python = paths.ltx_worker_venv_dir.join("Scripts").join("python.exe");
        self.create_venv(runtime, "ltx_worker", &uv, &paths.ltx_worker_venv_dir)?;
        self.status_line(
            runtime,
            "ltx_worker",
            "packages",
            "Installing the pinned CUDA LTX worker dependencies.",
        );
        let packages = [
            CUDA_TORCH,
            CUDA_TORCHVISION,
            "torchaudio @ https://download-r2.pytorch.org/whl/cu130/torchaudio-2.11.0%2Bcu130-cp312-cp312-win_amd64.whl#sha256=f74949f9ace1e4a6cf9468bdb3211b9cfa0af6ea348125471ac71c8621d6c77d",
            "safetensors==0.8.0",
            "numpy==2.5.5",
            "einops==0.8.2",
            "scipy==1.18.1",
            "accelerate==1.16.0",
            "colour-science==0.4.7",
            "transformers==5.14.1",
            "av==19.1.0",
            "tqdm==4.70.2",
            "pillow==13.0.0",
            "openimageio==3.2.4.0",
            "cloudpickle==3.1.3",
        ];
        self.install_packages(runtime, "ltx_worker", &uv, &python, &packages)?;
        let archive = format!("https://github.com/Lightricks/LTX-2/archive/{LTX_REVISION}.zip");
        let core = format!("ltx-core @ {archive}#subdirectory=packages/ltx-core");
        let pipelines = format!("ltx-pipelines @ {archive}#subdirectory=packages/ltx-pipelines");
        self.install_packages(
            runtime,
            "ltx_worker",
            &uv,
            &python,
            &["--no-deps", &core, &pipelines],
        )?;

        let mut config = runtime.runtime_config_snapshot().config;
        config.ltx_worker_python = Some(python.to_string_lossy().into_owned());
        runtime.save_runtime_config(config)?;
        self.status_line(
            runtime,
            "ltx_worker",
            "configure",
            "Saved the managed LTX worker Python in runtime_config.json.",
        );
        Ok(())
    }

    fn create_venv(
        &self,
        runtime: &CoreRuntime,
        component: &str,
        uv: &Path,
        venv_dir: &Path,
    ) -> Result<(), String> {
        self.check_cancelled()?;
        self.status_line(
            runtime,
            component,
            "venv",
            format!("Creating or updating {}.", venv_dir.display()),
        );
        let mut command = Command::new(uv);
        command
            .args([
                "venv",
                "--managed-python",
                "--python",
                "3.12",
                "--allow-existing",
            ])
            .arg(venv_dir)
            .env("UV_PYTHON_INSTALL_DIR", self.paths().python_install_dir)
            .env("UV_NO_CONFIG", "1");
        self.run_logged_command(runtime, component, "venv", &mut command)
    }

    fn run_logged_command(
        &self,
        runtime: &CoreRuntime,
        component: &str,
        stage: &str,
        command: &mut Command,
    ) -> Result<(), String> {
        self.check_cancelled()?;
        command.stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        let (mut child, mut child_job) = crate::core_runtime::spawn_in_windows_job(
            command,
            crate::core_runtime::WINDOWS_CREATE_NO_WINDOW,
        )
        .map(|(child, job)| (child, Some(job)))
        .map_err(|error| format!("Could not start installer subprocess: {error}"))?;
        #[cfg(not(windows))]
        let mut child = command
            .spawn()
            .map_err(|error| format!("Could not start installer subprocess: {error}"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Installer subprocess stdout was unavailable.".to_owned())?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| "Installer subprocess stderr was unavailable.".to_owned())?;
        let (tx, rx) = mpsc::channel();
        let out_tx = tx.clone();
        let out_reader = thread::spawn(move || forward_lines(stdout, "stdout", out_tx));
        let err_reader = thread::spawn(move || forward_lines(stderr, "stderr", tx));
        let exit_status = loop {
            while let Ok((stream, line)) = rx.try_recv() {
                let line = crate::core_runtime::redact_log_text(&line);
                runtime.log_external_line(&stream, line.clone());
                if let Ok(app) = self.app_handle.lock() {
                    if let Some(app) = app.as_ref() {
                        let _ = app.emit(
                            "bootstrap-progress",
                            BootstrapProgressEvent {
                                component: component.to_owned(),
                                stage: stage.to_owned(),
                                percent: None,
                                message: line,
                                done: false,
                                error: None,
                            },
                        );
                    }
                }
            }
            if self.cancel.load(Ordering::Acquire) {
                #[cfg(windows)]
                drop(child_job.take());
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_reader.join();
                let _ = err_reader.join();
                return Err("Installation cancelled by user.".into());
            }
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => thread::sleep(Duration::from_millis(30)),
                Err(error) => {
                    #[cfg(windows)]
                    drop(child_job.take());
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_reader.join();
                    let _ = err_reader.join();
                    return Err(format!("Could not monitor installer subprocess: {error}"));
                }
            }
        };
        #[cfg(windows)]
        drop(child_job.take());
        let _ = out_reader.join();
        let _ = err_reader.join();
        while let Ok((stream, line)) = rx.try_recv() {
            let line = crate::core_runtime::redact_log_text(&line);
            runtime.log_external_line(&stream, line.clone());
            if let Ok(app) = self.app_handle.lock() {
                if let Some(app) = app.as_ref() {
                    let _ = app.emit(
                        "bootstrap-progress",
                        BootstrapProgressEvent {
                            component: component.to_owned(),
                            stage: stage.to_owned(),
                            percent: None,
                            message: line,
                            done: false,
                            error: None,
                        },
                    );
                }
            }
        }
        if exit_status.success() {
            Ok(())
        } else {
            Err(format!(
                "Installer subprocess failed with exit code {}.",
                exit_status
                    .code()
                    .map_or_else(|| "unknown".into(), |code| code.to_string())
            ))
        }
    }

    fn check_cancelled(&self) -> Result<(), String> {
        if self.cancel.load(Ordering::Acquire) {
            Err("Installation cancelled by user.".into())
        } else {
            Ok(())
        }
    }

    fn status_line(
        &self,
        runtime: &CoreRuntime,
        component: &str,
        stage: &str,
        message: impl Into<String>,
    ) {
        let message = crate::core_runtime::redact_log_text(&message.into());
        if let Ok(app) = self.app_handle.lock() {
            if let Some(app) = app.as_ref() {
                let _ = app.emit(
                    "bootstrap-progress",
                    BootstrapProgressEvent {
                        component: component.into(),
                        stage: stage.into(),
                        percent: None,
                        message: message.clone(),
                        done: false,
                        error: None,
                    },
                );
            }
        }
        runtime.log_external_line("system", message);
    }

    fn download_progress(
        &self,
        runtime: &CoreRuntime,
        component: &str,
        stage: &str,
        percent: Option<f64>,
        message: &str,
    ) {
        let message = crate::core_runtime::redact_log_text(message);
        if let Ok(app) = self.app_handle.lock() {
            if let Some(app) = app.as_ref() {
                let _ = app.emit(
                    "bootstrap-progress",
                    BootstrapProgressEvent {
                        component: component.into(),
                        stage: stage.into(),
                        percent,
                        message: message.clone(),
                        done: false,
                        error: None,
                    },
                );
            }
        }
        runtime.log_external_line("system", message);
    }

    fn emit(&self, runtime: &CoreRuntime, event: &BootstrapProgressEvent) {
        let mut event = event.clone();
        event.message = crate::core_runtime::redact_log_text(&event.message);
        if let Ok(app) = self.app_handle.lock() {
            if let Some(app) = app.as_ref() {
                let _ = app.emit("bootstrap-progress", &event);
            }
        }
        runtime.log_external_line("system", &event.message);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveSelection {
    Uv,
    FfmpegTools,
    All,
}

#[derive(Clone, Debug)]
pub struct ArchiveProgress {
    pub percent: Option<f64>,
    pub bytes_received: u64,
    pub total_bytes: Option<u64>,
}

pub fn download_and_extract_archive(
    url: &str,
    expected_sha256: Option<&str>,
    destination: &Path,
    selection: ArchiveSelection,
    mut progress: impl FnMut(ArchiveProgress),
) -> Result<Vec<PathBuf>, String> {
    download_and_extract_archive_with_cancel(
        url,
        expected_sha256,
        destination,
        selection,
        &AtomicBool::new(false),
        |archive_progress, _message| progress(archive_progress),
    )
}

fn download_and_extract_archive_with_cancel(
    url: &str,
    expected_sha256: Option<&str>,
    destination: &Path,
    selection: ArchiveSelection,
    cancel: &AtomicBool,
    mut progress: impl FnMut(ArchiveProgress, &str),
) -> Result<Vec<PathBuf>, String> {
    let response = open_allowed_url(url)?;
    let total = response
        .header("content-length")
        .and_then(|value| value.parse::<u64>().ok());
    let archive_path = env::temp_dir().join(format!("nirmal-bootstrap-{}.zip", Uuid::new_v4()));
    let download_result = (|| {
        let mut reader = response.into_reader();
        let mut output = File::create(&archive_path).map_err(|error| error.to_string())?;
        let mut hasher = Sha256::new();
        let mut received = 0_u64;
        let mut buffer = [0_u8; 64 * 1024];
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err("Installation cancelled by user.".into());
            }
            let read = reader
                .read(&mut buffer)
                .map_err(|error| format!("Archive download failed: {error}"))?;
            if read == 0 {
                break;
            }
            output
                .write_all(&buffer[..read])
                .map_err(|error| error.to_string())?;
            hasher.update(&buffer[..read]);
            received = received.saturating_add(read as u64);
            let percent = total
                .filter(|size| *size > 0)
                .map(|size| (received as f64 / size as f64 * 100.0).min(100.0));
            progress(
                ArchiveProgress {
                    percent,
                    bytes_received: received,
                    total_bytes: total,
                },
                &format!(
                    "Downloaded {received} bytes{}.",
                    total.map_or_else(String::new, |size| format!(" of {size}"))
                ),
            );
        }
        output.flush().map_err(|error| error.to_string())?;
        if let Some(expected) = expected_sha256 {
            let actual = hasher
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            if !actual.eq_ignore_ascii_case(expected.trim()) {
                return Err(format!(
                    "Archive SHA-256 mismatch (expected {}, got {actual}).",
                    expected.trim()
                ));
            }
        }
        Ok(())
    })();
    if let Err(error) = download_result {
        let _ = fs::remove_file(&archive_path);
        return Err(error);
    }
    let result = extract_archive_atomically(&archive_path, destination, selection, cancel);
    let _ = fs::remove_file(&archive_path);
    result
}

fn open_allowed_url(initial_url: &str) -> Result<ureq::Response, String> {
    let mut url = initial_url.to_owned();
    let agent = ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(60))
        .timeout_write(Duration::from_secs(30))
        .build();
    for _ in 0..9 {
        validate_download_url(&url)?;
        // With redirects disabled ureq returns 3xx responses as Ok, often
        // with an empty body. Only pass the final archive body to the hasher.
        let response = match agent.get(&url).call() {
            Ok(response) if matches!(response.status(), 301 | 302 | 303 | 307 | 308) => response,
            Ok(response) if response.status() == 200 => return Ok(response),
            Ok(response) | Err(ureq::Error::Status(_, response)) => {
                return Err(format!(
                    "Archive server returned HTTP {}.",
                    response.status()
                ))
            }
            Err(error) => return Err(format!("Archive download request failed: {error}")),
        };
        let location = response
            .header("location")
            .ok_or("Archive redirect omitted Location.")?;
        let next = tauri::Url::parse(&url)
            .and_then(|current| current.join(location))
            .map_err(|_| "Archive redirect URL is malformed.")?;
        if url.starts_with("https://") && next.scheme() != "https" {
            return Err("Archive redirects must not downgrade HTTPS.".into());
        }
        url = next.to_string();
    }
    Err("Archive download exceeded the redirect limit.".into())
}

pub fn validate_download_url(url: &str) -> Result<(), String> {
    if url.contains('\\') || url.chars().any(char::is_whitespace) || url.contains('#') {
        return Err("Archive URL is malformed or contains a fragment.".into());
    }
    if let Some(rest) = url.strip_prefix("https://") {
        let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
        if authority.is_empty() || authority.contains('@') || authority.contains('?') {
            return Err("Archive HTTPS URL authority is invalid.".into());
        }
        let parsed = tauri::Url::parse(url).map_err(|_| "Archive HTTPS URL is malformed.")?;
        if parsed.scheme() != "https"
            || parsed.host_str().is_none_or(str::is_empty)
            || !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.fragment().is_some()
        {
            return Err("Archive HTTPS URL authority is invalid.".into());
        }
        if parsed.port().is_some_and(|port| port != 443) {
            return Err("Archive HTTPS URLs must use the standard port 443.".into());
        }
        return Ok(());
    }
    let Some(rest) = url.strip_prefix("http://") else {
        return Err("Archive URLs must use HTTPS, except for loopback test servers.".into());
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.contains('@') || authority.contains('#') || authority.contains('?') {
        return Err("Archive URL authority is invalid.".into());
    }
    let (host, port) = authority
        .rsplit_once(':')
        .ok_or_else(|| "Loopback HTTP archive URL must include a port.".to_owned())?;
    let valid_host = host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1";
    let valid_port = port.parse::<u16>().is_ok_and(|port| port > 0);
    if valid_host && valid_port {
        Ok(())
    } else {
        Err(
            "Non-HTTPS archive URLs are allowed only for localhost or 127.0.0.1 loopback servers."
                .into(),
        )
    }
}

fn extract_archive_atomically(
    archive_path: &Path,
    destination: &Path,
    selection: ArchiveSelection,
    cancel: &AtomicBool,
) -> Result<Vec<PathBuf>, String> {
    let parent = destination
        .parent()
        .ok_or_else(|| "Archive destination has no parent directory.".to_owned())?;
    fs::create_dir_all(parent)
        .map_err(|error| format!("Could not prepare archive destination: {error}"))?;
    let staged_dir = parent.join(format!(".bootstrap-stage-{}", Uuid::new_v4()));
    fs::create_dir(&staged_dir)
        .map_err(|error| format!("Could not create staged archive directory: {error}"))?;
    let result = (|| {
        crate::updater::reject_windows_reparse_entries(archive_path)
            .map_err(|error| error.message)?;
        let file = File::open(archive_path).map_err(|error| error.to_string())?;
        let mut archive =
            ZipArchive::new(file).map_err(|error| format!("Invalid ZIP archive: {error}"))?;
        let mut outputs = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut extracted_bytes = 0_u64;
        for index in 0..archive.len() {
            if cancel.load(Ordering::Acquire) {
                return Err("Installation cancelled by user.".into());
            }
            let mut entry = archive
                .by_index(index)
                .map_err(|error| format!("Could not read ZIP entry: {error}"))?;
            let name = entry.name().to_owned();
            validate_zip_entry_path(&name)?;
            if let Some(mode) = entry.unix_mode() {
                let file_type = mode & 0o170000;
                if file_type == 0o120000 {
                    return Err(format!("ZIP symlink entries are not allowed: {name}"));
                }
                if file_type != 0 && file_type != 0o100000 && file_type != 0o040000 {
                    return Err(format!("ZIP special-file entries are not allowed: {name}"));
                }
            }
            if entry.is_dir() {
                continue;
            }
            let Some(target_name) = selected_target(&name, selection) else {
                continue;
            };
            if !seen.insert(target_name.to_ascii_lowercase()) {
                return Err(format!(
                    "Archive contains duplicate selected file: {target_name}"
                ));
            }
            let declared_size = entry.size();
            let remaining = MAX_EXTRACTED_BYTES.saturating_sub(extracted_bytes);
            if declared_size > remaining {
                return Err(format!(
                    "Extracted archive exceeds maximum allowed size before {target_name}."
                ));
            }
            let target = staged_dir.join(&target_name);
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&target)
                .map_err(|error| format!("Could not stage {target_name}: {error}"))?;
            let copy_limit = declared_size.min(remaining);
            let mut limited = (&mut entry).take(copy_limit.saturating_add(1));
            let copied = io::copy(&mut limited, &mut output)
                .map_err(|error| format!("Could not extract {target_name}: {error}"))?;
            if copied > remaining || copied > declared_size {
                drop(output);
                let _ = fs::remove_file(&target);
                return Err(format!(
                    "Archive entry {target_name} exceeded its declared size or extraction limit."
                ));
            }
            extracted_bytes = extracted_bytes.saturating_add(copied);
            output.flush().map_err(|error| error.to_string())?;
            outputs.push(target_name);
        }
        if outputs.is_empty() {
            return Err("Archive did not contain any requested files.".into());
        }
        match selection {
            ArchiveSelection::FfmpegTools
                if !seen.contains("ffmpeg.exe") || !seen.contains("ffprobe.exe") =>
            {
                return Err(
                    "Archive did not contain both ffmpeg.exe and ffprobe.exe in a bin directory."
                        .into(),
                );
            }
            ArchiveSelection::Uv if !seen.contains("uv.exe") => {
                return Err("Archive did not contain uv.exe.".into())
            }
            _ => {}
        }
        atomic_replace_directory(&staged_dir, destination)?;
        Ok(outputs
            .into_iter()
            .map(|name| destination.join(name))
            .collect())
    })();
    if staged_dir.exists() {
        let _ = fs::remove_dir_all(&staged_dir);
    }
    result
}

fn validate_zip_entry_path(name: &str) -> Result<(), String> {
    if name.is_empty() || name.starts_with('/') || name.starts_with('\\') || name.contains('\0') {
        return Err(format!("Unsafe rooted ZIP entry path: {name}"));
    }
    let normalized = name.replace('\\', "/");
    if normalized.as_bytes().get(1) == Some(&b':') && normalized.as_bytes()[0].is_ascii_alphabetic()
    {
        return Err(format!("Unsafe drive-qualified ZIP entry path: {name}"));
    }
    for component in Path::new(&normalized).components() {
        match component {
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("Unsafe ZIP entry path: {name}"))
            }
            _ => {}
        }
    }
    Ok(())
}

fn selected_target(name: &str, selection: ArchiveSelection) -> Option<String> {
    let normalized = name.replace('\\', "/");
    let raw_basename = normalized.rsplit('/').next()?;
    let basename = raw_basename.to_ascii_lowercase();
    match selection {
        ArchiveSelection::Uv if basename == "uv.exe" => Some("uv.exe".to_owned()),
        ArchiveSelection::FfmpegTools => {
            let parts: Vec<&str> = normalized.split('/').collect();
            let in_bin = parts.len() >= 2 && parts[parts.len() - 2].eq_ignore_ascii_case("bin");
            if !in_bin {
                return None;
            }
            if basename == "ffmpeg.exe" {
                Some("ffmpeg.exe".to_owned())
            } else if basename == "ffprobe.exe" {
                Some("ffprobe.exe".to_owned())
            } else if basename.ends_with(".dll")
                && !raw_basename.contains([':', '\0'])
                && raw_basename != "."
                && raw_basename != ".."
            {
                Some(raw_basename.to_owned())
            } else {
                None
            }
        }
        ArchiveSelection::All => (basename == "uv.exe").then(|| "uv.exe".to_owned()),
        _ => None,
    }
}

fn atomic_replace_directory(staged: &Path, destination: &Path) -> Result<(), String> {
    let backup = destination.with_file_name(format!(".bootstrap-backup-{}", Uuid::new_v4()));
    let had_destination = destination.exists();
    if had_destination {
        fs::rename(destination, &backup).map_err(|error| {
            format!("Could not stage existing destination for replacement: {error}")
        })?;
    }
    if let Err(error) = fs::rename(staged, destination) {
        if had_destination {
            let _ = fs::rename(&backup, destination);
        }
        return Err(format!(
            "Could not atomically activate downloaded archive: {error}"
        ));
    }
    if had_destination {
        let _ = fs::remove_dir_all(backup);
    }
    Ok(())
}

pub fn check_bootstrap_status(
    paths: &BootstrapPaths,
    state: &BootstrapState,
) -> StandaloneBootstrapStatus {
    let config = read_runtime_config(&paths.runtime_config_file).unwrap_or_default();
    let uv = first_existing(&[paths.uv_executable.clone()])
        .or_else(|| find_on_path_from(paths.search_path_dirs.as_deref(), "uv.exe"))
        .or_else(|| find_on_path_from(paths.search_path_dirs.as_deref(), "uv"));
    let configured_python = config
        .python_executable
        .as_deref()
        .map(PathBuf::from)
        .filter(|path| path.is_file());
    let python_312 = find_python_under(&paths.python_install_dir)
        .into_iter()
        .chain(configured_python.iter().cloned())
        .chain(find_on_path_from(
            paths.search_path_dirs.as_deref(),
            "python.exe",
        ))
        .chain(find_on_path_from(
            paths.search_path_dirs.as_deref(),
            "python3.12.exe",
        ))
        .find(|path| is_python_312(path));
    let uv_python_installed = uv.is_some() && python_312.is_some();
    let ffmpeg_managed = paths.ffmpeg_bin_dir.join("ffmpeg.exe");
    let ffprobe_managed = paths.ffmpeg_bin_dir.join("ffprobe.exe");
    let ffmpeg = if ffmpeg_managed.is_file() {
        Some(ffmpeg_managed)
    } else {
        find_on_path_from(paths.search_path_dirs.as_deref(), "ffmpeg.exe")
    };
    let ffprobe = if ffprobe_managed.is_file() {
        Some(ffprobe_managed)
    } else {
        find_on_path_from(paths.search_path_dirs.as_deref(), "ffprobe.exe")
    };
    let ffmpeg_installed = ffmpeg.is_some() && ffprobe.is_some();
    // uv creates python.exe before it installs any packages. Only a successful
    // install saves the interpreter in Studio's runtime configuration.
    let runtime_python = configured_python;
    let ltx_python = config
        .ltx_worker_python
        .as_deref()
        .map(PathBuf::from)
        .filter(|path| path.is_file());
    let components = vec![
        component_status(
            "uv_python",
            "uv & Python 3.12",
            uv_python_installed,
            uv_python_installed
                .then(|| "uv and Python 3.12 are available.".to_owned())
                .unwrap_or_else(|| "uv or Python 3.12 is missing.".into()),
            uv.as_ref().map(|path| path.to_string_lossy().into_owned()),
            python_312.as_ref().map(|_| "3.12".to_owned()),
        ),
        component_status(
            "ffmpeg",
            "FFmpeg & ffprobe",
            ffmpeg_installed,
            if ffmpeg_installed {
                "ffmpeg.exe and ffprobe.exe are available."
            } else {
                "ffmpeg.exe or ffprobe.exe is missing."
            }
            .into(),
            ffmpeg
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
            None,
        ),
        component_status(
            "ai_stack",
            "Core AI / GPU Stack",
            runtime_python.is_some(),
            if runtime_python.is_some() {
                "A configured Core AI Python environment is available."
            } else {
                "The Core AI Python environment is missing."
            }
            .into(),
            runtime_python
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
            None,
        ),
        component_status(
            "ltx_worker",
            "LTX Worker",
            ltx_python.is_some(),
            if ltx_python.is_some() {
                "The optional LTX worker Python environment is available."
            } else {
                "The optional LTX worker is not installed."
            }
            .into(),
            ltx_python
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
            None,
        ),
    ];
    let required_ready = ["uv_python", "ffmpeg", "ai_stack"].iter().all(|id| {
        components
            .iter()
            .any(|component| component.id == *id && component.installed)
    });
    StandaloneBootstrapStatus {
        supported: paths.supported(),
        ready_for_processing: required_ready,
        installing: state.installing,
        active_component: state.active_component.clone(),
        components,
    }
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RuntimeConfigFields {
    python_executable: Option<String>,
    ltx_worker_python: Option<String>,
}

fn read_runtime_config(path: &Path) -> Option<RuntimeConfigFields> {
    fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
}

fn component_status(
    id: &str,
    label: &str,
    installed: bool,
    detail: String,
    path: Option<String>,
    version: Option<String>,
) -> ComponentCheckStatus {
    ComponentCheckStatus {
        id: id.into(),
        label: label.into(),
        installed,
        version,
        path,
        detail,
    }
}

fn is_symlink_or_reparse_point(path: &Path) -> bool {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return false;
    };
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return true;
        }
    }
    false
}

fn find_python_under(root: &Path) -> Option<PathBuf> {
    if is_symlink_or_reparse_point(root) || !root.is_dir() {
        return None;
    }
    let mut dirs = vec![root.to_path_buf()];
    let mut candidates = Vec::new();
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if is_symlink_or_reparse_point(&path) {
                continue;
            }
            let Ok(metadata) = fs::symlink_metadata(&path) else {
                continue;
            };
            if metadata.is_file()
                && path
                    .file_name()
                    .is_some_and(|name| name.eq_ignore_ascii_case("python.exe"))
            {
                candidates.push(path.clone());
            } else if metadata.is_dir() {
                dirs.push(path);
            }
        }
    }
    candidates.into_iter().find(|path| is_python_312(path))
}

/// Upper bound for one interpreter probe. A hung Windows Store App Execution Alias
/// `python.exe` must never freeze a status poll, so the probe job is killed on expiry.
const PYTHON_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
/// How long a probe result is reused. Status polling runs every few seconds, so this
/// keeps it from re-spawning every candidate interpreter on each poll.
const PYTHON_PROBE_CACHE_TTL: Duration = Duration::from_secs(60);
const PYTHON_PROBE_CACHE_CAPACITY: usize = 32;

/// Recent probe results keyed by interpreter path: (path, checked at, is 3.12).
static PYTHON_PROBE_CACHE: Mutex<Vec<(PathBuf, std::time::Instant, bool)>> = Mutex::new(Vec::new());

fn is_python_312(path: &Path) -> bool {
    let now = std::time::Instant::now();
    if let Ok(cache) = PYTHON_PROBE_CACHE.lock() {
        if let Some((_, checked_at, is_312)) = cache.iter().find(|(cached, _, _)| cached == path) {
            if now.duration_since(*checked_at) < PYTHON_PROBE_CACHE_TTL {
                return *is_312;
            }
        }
    }
    let mut command = Command::new(path);
    command.args([
        "-c",
        "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
    ]);
    let is_312 = crate::core_runtime::run_bounded_probe(&mut command, PYTHON_PROBE_TIMEOUT)
        .is_some_and(|version| version == "3.12");
    if let Ok(mut cache) = PYTHON_PROBE_CACHE.lock() {
        cache.retain(|(cached, _, _)| cached != path);
        cache.push((path.to_path_buf(), now, is_312));
        if cache.len() > PYTHON_PROBE_CACHE_CAPACITY {
            cache.remove(0);
        }
    }
    is_312
}

/// Drops cached probes so an installation that just finished is seen immediately.
fn clear_python_probe_cache() {
    if let Ok(mut cache) = PYTHON_PROBE_CACHE.lock() {
        cache.clear();
    }
}

fn find_on_path_from(directories: Option<&[PathBuf]>, executable: &str) -> Option<PathBuf> {
    let path_dirs = match directories {
        Some(directories) => directories.to_vec(),
        None => env::split_paths(&env::var_os("PATH")?).collect(),
    };
    path_dirs
        .into_iter()
        .map(|directory| directory.join(executable))
        .find(|candidate| candidate.is_file())
}

fn first_existing(paths: &[PathBuf]) -> Option<PathBuf> {
    paths.iter().find(|path| path.is_file()).cloned()
}

fn forward_lines(reader: impl Read, stream: &'static str, tx: mpsc::Sender<(String, String)>) {
    let mut reader = io::BufReader::new(reader);
    let mut bytes = Vec::new();
    loop {
        bytes.clear();
        match io::BufRead::read_until(&mut reader, b'\n', &mut bytes) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                while matches!(bytes.last(), Some(b'\r' | b'\n')) {
                    bytes.pop();
                }
                if tx
                    .send((
                        stream.to_owned(),
                        String::from_utf8_lossy(&bytes).into_owned(),
                    ))
                    .is_err()
                {
                    break;
                }
            }
        }
    }
}

pub fn runtime_config_with_bootstrap_python(
    config: &UserRuntimeConfig,
    python: &Path,
    ltx: bool,
) -> UserRuntimeConfig {
    let mut config = config.clone();
    if ltx {
        config.ltx_worker_python = Some(python.to_string_lossy().into_owned());
    } else {
        config.python_executable = Some(python.to_string_lossy().into_owned());
    }
    config
}

#[cfg(test)]
mod tests {
    use super::{resolve_archive_sha256, validate_download_url};

    #[test]
    fn archive_url_override_requires_valid_sha256() {
        let valid_hash = "a".repeat(64);
        assert_eq!(
            resolve_archive_sha256(
                "https://default.example/a.zip",
                "https://default.example/a.zip",
                &valid_hash,
                None,
                "NIRMAL_UV_ARCHIVE_SHA256",
            )
            .unwrap(),
            valid_hash
        );
        assert!(resolve_archive_sha256(
            "https://override.example/a.zip",
            "https://default.example/a.zip",
            &valid_hash,
            None,
            "NIRMAL_UV_ARCHIVE_SHA256",
        )
        .unwrap_err()
        .contains("NIRMAL_UV_ARCHIVE_SHA256"));
        assert!(resolve_archive_sha256(
            "https://override.example/a.zip",
            "https://default.example/a.zip",
            &valid_hash,
            Some("not-a-hash"),
            "NIRMAL_FFMPEG_ARCHIVE_SHA256",
        )
        .unwrap_err()
        .contains("64-character"));
        assert_eq!(
            resolve_archive_sha256(
                "https://override.example/a.zip",
                "https://default.example/a.zip",
                "b".repeat(64).as_str(),
                Some(&valid_hash),
                "NIRMAL_FFMPEG_ARCHIVE_SHA256",
            )
            .unwrap(),
            valid_hash
        );
    }

    #[test]
    fn validate_download_url_rejects_userinfo_fragments_and_non_443_https_ports() {
        assert!(validate_download_url("https://downloads.example.com/archive.zip").is_ok());
        assert!(validate_download_url("https://downloads.example.com:443/archive.zip").is_ok());
        assert!(validate_download_url("http://127.0.0.1:8080/archive.zip").is_ok());
        assert!(validate_download_url("http://localhost:8080/archive.zip").is_ok());

        assert!(validate_download_url("https://user:pass@downloads.example.com/a.zip").is_err());
        assert!(validate_download_url("https://@downloads.example.com/a.zip").is_err());
        assert!(validate_download_url("http://user@127.0.0.1:8080/a.zip").is_err());
        assert!(validate_download_url("https://downloads.example.com/a.zip#frag").is_err());
        assert!(validate_download_url("http://127.0.0.1:8080/a.zip#frag").is_err());
        assert!(validate_download_url("https://downloads.example.com:8443/a.zip").is_err());
        assert!(validate_download_url("https://downloads.example.com:0/a.zip").is_err());
        assert!(validate_download_url("http://localhost/a.zip").is_err());
        assert!(validate_download_url("http://example.com:8080/a.zip")
            .unwrap_err()
            .contains("HTTPS"));
    }
}
