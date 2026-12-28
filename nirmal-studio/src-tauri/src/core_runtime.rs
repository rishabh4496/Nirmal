//! Local Python core server lifecycle manager for Nirmal Studio.
//!
//! Spawns `python -m nirmal.api.server` strictly on loopback (`127.0.0.1`) with
//! an ephemeral port (`--port 0`), `--protocol-version 2`, and `--data-dir <dir>`,
//! supplying a fresh per-session CSPRNG bearer token via `NIRMAL_SESSION_TOKEN`.
//!
//! On Windows, the child process is bound to a Job Object configured with
//! `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so closing or crashing Studio terminates
//! the entire child process tree. The bearer token stays strictly in process memory
//! and is never logged, written to disk, or passed on the command line.

use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const TARGET_PROTOCOL_VERSION: u32 = 2;
const MIN_PYTHON_MAJOR: u32 = 3;
const MIN_PYTHON_MINOR: u32 = 12;
const READY_PREFIX: &str = "NIRMAL_READY ";
const READY_EVENT_TYPE: &str = "nirmal.server.ready";
const READY_TIMEOUT: Duration = Duration::from_secs(15);

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Public connection status (never contains the session bearer token).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CoreStatusView {
    pub core_runtime_present: bool,
    pub core_process_connected: bool,
    pub processing_workers_ready: bool,
    pub protocol_version: u32,
    pub session_id: Option<String>,
    pub base_url: Option<String>,
    pub port: Option<u16>,
    pub status_message: String,
}

/// In-memory API v2 session credentials returned strictly over Tauri IPC.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CoreSessionInfo {
    pub connected: bool,
    pub base_url: Option<String>,
    pub token: Option<String>,
    pub protocol_version: Option<u32>,
    pub session_id: Option<String>,
    pub port: Option<u16>,
    pub status_message: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct ReadyHandshake {
    #[serde(rename = "type")]
    pub kind: String,
    pub protocol_version: u32,
    pub port: u16,
    pub session_id: String,
}

#[cfg(target_os = "windows")]
struct WindowsJobObject {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(target_os = "windows")]
unsafe impl Send for WindowsJobObject {}
#[cfg(target_os = "windows")]
unsafe impl Sync for WindowsJobObject {}

#[cfg(target_os = "windows")]
impl WindowsJobObject {
    fn create_kill_on_close() -> Result<Self, String> {
        use std::mem::{size_of, zeroed};
        use windows_sys::Win32::System::JobObjects::{
            JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        let handle = unsafe {
            windows_sys::Win32::System::JobObjects::CreateJobObjectW(
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            return Err("CreateJobObjectW failed to create Windows Job Object.".to_string());
        }

        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { zeroed() };
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

        let ok = unsafe {
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if ok == 0 {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(handle);
            }
            return Err(
                "SetInformationJobObject failed to set JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE."
                    .to_string(),
            );
        }

        Ok(Self { handle })
    }

    fn assign_process(&self, child: &Child) -> Result<(), String> {
        use std::os::windows::io::AsRawHandle;
        let ok = unsafe {
            windows_sys::Win32::System::JobObjects::AssignProcessToJobObject(
                self.handle,
                child.as_raw_handle(),
            )
        };
        if ok == 0 {
            return Err(
                "AssignProcessToJobObject failed to bind core server to Windows Job Object."
                    .to_string(),
            );
        }
        Ok(())
    }

    fn terminate(&self, exit_code: u32) {
        unsafe {
            windows_sys::Win32::System::JobObjects::TerminateJobObject(self.handle, exit_code);
        }
    }
}

#[cfg(target_os = "windows")]
impl Drop for WindowsJobObject {
    fn drop(&mut self) {
        self.terminate(1);
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.handle);
        }
    }
}

struct RunningCoreProcess {
    child: Child,
    #[cfg(target_os = "windows")]
    job: Option<WindowsJobObject>,
}

impl RunningCoreProcess {
    fn shutdown(&mut self) {
        #[cfg(target_os = "windows")]
        if let Some(job) = self.job.take() {
            job.terminate(1);
            // Dropping `job` closes the handle and enforces KILL_ON_JOB_CLOSE.
            drop(job);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct CoreRuntimeState {
    core_runtime_present: bool,
    connected: bool,
    protocol_version: Option<u32>,
    port: Option<u16>,
    session_id: Option<String>,
    token: Option<String>,
    status_message: String,
    process: Option<RunningCoreProcess>,
}

impl CoreRuntimeState {
    fn initial() -> Self {
        Self {
            core_runtime_present: resolve_nirmal_core_dir().is_some(),
            connected: false,
            protocol_version: None,
            port: None,
            session_id: None,
            token: None,
            status_message: "Starting local Python core server…".to_string(),
            process: None,
        }
    }

    fn clear_connection(&mut self, message: String) {
        if let Some(mut proc) = self.process.take() {
            proc.shutdown();
        }
        self.connected = false;
        self.protocol_version = None;
        self.port = None;
        self.session_id = None;
        self.token = None;
        self.status_message = message;
    }

    fn status_view(&self) -> CoreStatusView {
        CoreStatusView {
            core_runtime_present: self.core_runtime_present,
            core_process_connected: self.connected,
            processing_workers_ready: self.connected && self.protocol_version == Some(TARGET_PROTOCOL_VERSION),
            protocol_version: self.protocol_version.unwrap_or(TARGET_PROTOCOL_VERSION),
            session_id: self.session_id.clone(),
            base_url: self.port.map(|p| format!("http://127.0.0.1:{p}")),
            port: self.port,
            status_message: self.status_message.clone(),
        }
    }

    fn session_info(&self) -> CoreSessionInfo {
        CoreSessionInfo {
            connected: self.connected,
            base_url: self.port.map(|p| format!("http://127.0.0.1:{p}")),
            token: if self.connected {
                self.token.clone()
            } else {
                None
            },
            protocol_version: self.protocol_version,
            session_id: self.session_id.clone(),
            port: self.port,
            status_message: self.status_message.clone(),
        }
    }
}

/// Thread-safe handle to the managed local Python core process.
#[derive(Clone)]
pub struct CoreRuntimeManager {
    state: Arc<Mutex<CoreRuntimeState>>,
}

impl CoreRuntimeManager {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(CoreRuntimeState::initial())),
        }
    }

    pub fn start_async(&self) {
        let manager = self.clone();
        thread::spawn(move || {
            manager.start_sync();
        });
    }

    pub fn start_sync(&self) {
        // Shut down any previous process before launching a fresh session.
        self.shutdown();

        let core_dir = match resolve_nirmal_core_dir() {
            Some(dir) => dir,
            None => {
                if let Ok(mut guard) = self.state.lock() {
                    guard.core_runtime_present = false;
                    guard.clear_connection(
                        "Local nirmal-core runtime directory was not found. Package nirmal-core beside the desktop binary or set NIRMAL_CORE_DIR."
                            .to_string(),
                    );
                }
                return;
            }
        };

        let python_cmd = match resolve_python_executable(&core_dir) {
            Ok(py) => py,
            Err(err_msg) => {
                if let Ok(mut guard) = self.state.lock() {
                    guard.core_runtime_present = true;
                    guard.clear_connection(err_msg);
                }
                return;
            }
        };

        if let Err(err_msg) = verify_python_version(&python_cmd) {
            if let Ok(mut guard) = self.state.lock() {
                guard.core_runtime_present = true;
                guard.clear_connection(err_msg);
            }
            return;
        }

        let data_dir = default_core_data_dir();
        if let Err(err) = std::fs::create_dir_all(&data_dir) {
            if let Ok(mut guard) = self.state.lock() {
                guard.core_runtime_present = true;
                guard.clear_connection(format!(
                    "Failed to create core data directory ({:?}).",
                    err.kind()
                ));
            }
            return;
        }

        let token = match generate_session_token() {
            Ok(tok) => tok,
            Err(err) => {
                if let Ok(mut guard) = self.state.lock() {
                    guard.core_runtime_present = true;
                    guard.clear_connection(err);
                }
                return;
            }
        };

        if let Ok(mut guard) = self.state.lock() {
            guard.core_runtime_present = true;
            guard.status_message = "Spawning local Python core server (API v2)…".to_string();
        }

        match spawn_and_handshake(&python_cmd, &core_dir, &data_dir, &token) {
            Ok((handshake, running)) => {
                if let Ok(mut guard) = self.state.lock() {
                    guard.core_runtime_present = true;
                    guard.connected = true;
                    guard.protocol_version = Some(handshake.protocol_version);
                    guard.port = Some(handshake.port);
                    guard.session_id = Some(handshake.session_id.clone());
                    guard.token = Some(token);
                    guard.status_message = format!(
                        "Connected to local core server on 127.0.0.1:{} (protocol_version {}).",
                        handshake.port, handshake.protocol_version
                    );
                    guard.process = Some(running);
                }
            }
            Err(err_msg) => {
                let sanitized = redact_token(&err_msg, &token);
                if let Ok(mut guard) = self.state.lock() {
                    guard.core_runtime_present = true;
                    guard.clear_connection(sanitized);
                }
            }
        }
    }

    pub fn status_view(&self) -> CoreStatusView {
        match self.state.lock() {
            Ok(guard) => guard.status_view(),
            Err(_) => CoreStatusView {
                core_runtime_present: false,
                core_process_connected: false,
                processing_workers_ready: false,
                protocol_version: TARGET_PROTOCOL_VERSION,
                session_id: None,
                base_url: None,
                port: None,
                status_message: "Core runtime state lock was poisoned.".to_string(),
            },
        }
    }

    pub fn session_info(&self) -> CoreSessionInfo {
        match self.state.lock() {
            Ok(guard) => guard.session_info(),
            Err(_) => CoreSessionInfo {
                connected: false,
                base_url: None,
                token: None,
                protocol_version: None,
                session_id: None,
                port: None,
                status_message: "Core runtime state lock was poisoned.".to_string(),
            },
        }
    }

    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.clear_connection("Local core server stopped.".to_string());
        }
    }
}

impl Default for CoreRuntimeManager {
    fn default() -> Self {
        Self::new()
    }
}

fn generate_session_token() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes)
        .map_err(|_| "Failed to generate cryptographically secure session token.".to_string())?;
    let mut hex = String::with_capacity(64);
    for byte in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

fn build_server_args(data_dir: &Path) -> Vec<String> {
    vec![
        "-m".to_string(),
        "nirmal.api.server".to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        "0".to_string(),
        "--protocol-version".to_string(),
        TARGET_PROTOCOL_VERSION.to_string(),
        "--data-dir".to_string(),
        data_dir.to_string_lossy().to_string(),
    ]
}

fn is_valid_uuid_format(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (idx, &b) in bytes.iter().enumerate() {
        match idx {
            8 | 13 | 18 | 23 => {
                if b != b'-' {
                    return false;
                }
            }
            _ => {
                if !b.is_ascii_hexdigit() {
                    return false;
                }
            }
        }
    }
    true
}

pub fn parse_ready_line(line: &str, expected_protocol_version: u32) -> Result<ReadyHandshake, String> {
    let trimmed = line.trim();
    let Some(json_str) = trimmed.strip_prefix(READY_PREFIX) else {
        return Err("Line does not start with NIRMAL_READY prefix.".to_string());
    };
    let handshake: ReadyHandshake = serde_json::from_str(json_str)
        .map_err(|_| "NIRMAL_READY payload is not valid JSON matching the ready schema.".to_string())?;
    if handshake.kind != READY_EVENT_TYPE {
        return Err(format!(
            "Unexpected ready handshake type: expected {READY_EVENT_TYPE}."
        ));
    }
    if handshake.protocol_version != expected_protocol_version {
        return Err(format!(
            "Protocol version mismatch: requested {expected_protocol_version}, server reported {}.",
            handshake.protocol_version
        ));
    }
    if handshake.port == 0 {
        return Err("Server reported invalid loopback port 0.".to_string());
    }
    if !is_valid_uuid_format(&handshake.session_id) {
        return Err("Server reported invalid session_id UUID.".to_string());
    }
    Ok(handshake)
}

fn redact_token(text: &str, token: &str) -> String {
    if token.is_empty() {
        return text.to_string();
    }
    text.replace(token, "[REDACTED]")
}

fn is_nirmal_core_dir(dir: &Path) -> bool {
    dir.join("nirmal").join("api").join("server.py").is_file()
}

fn resolve_nirmal_core_dir() -> Option<PathBuf> {
    if let Ok(override_dir) = std::env::var("NIRMAL_CORE_DIR") {
        let candidate = PathBuf::from(override_dir.trim());
        if is_nirmal_core_dir(&candidate) {
            return Some(candidate);
        }
    }

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            for rel in ["nirmal-core", "../nirmal-core", "../Resources/nirmal-core"] {
                let candidate = exe_dir.join(rel);
                if is_nirmal_core_dir(&candidate) {
                    return Some(candidate);
                }
            }
        }
    }

    // Development workspace fallback.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dev_candidate = manifest_dir.join("..").join("..").join("nirmal-core");
    if is_nirmal_core_dir(&dev_candidate) {
        return Some(dev_candidate);
    }

    None
}

fn venv_python_rel_paths() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &[".venv/Scripts/python.exe", "venv/Scripts/python.exe"]
    }
    #[cfg(not(target_os = "windows"))]
    {
        &[".venv/bin/python", "venv/bin/python"]
    }
}

fn path_fallback_python() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        PathBuf::from("python")
    }
    #[cfg(not(target_os = "windows"))]
    {
        PathBuf::from("python3")
    }
}

fn resolve_python_executable(core_dir: &Path) -> Result<PathBuf, String> {
    let override_py = std::env::var("NIRMAL_PYTHON").ok();
    resolve_python_executable_from(core_dir, override_py.as_deref())
}

fn resolve_python_executable_from(
    core_dir: &Path,
    nirmal_python_override: Option<&str>,
) -> Result<PathBuf, String> {
    if let Some(raw) = nirmal_python_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if candidate.is_file() {
                return Ok(candidate);
            }
            return Err(format!(
                "NIRMAL_PYTHON points to a missing file ({trimmed}). Fix or unset NIRMAL_PYTHON."
            ));
        }
    }

    // 1. Packaged / local venv inside nirmal-core.
    for rel in venv_python_rel_paths() {
        let candidate = core_dir.join(rel);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    // 2. Development workspace sibling venv beside nirmal-core (e.g. F:\Nirmal\.venv).
    if let Some(parent) = core_dir.parent() {
        for rel in venv_python_rel_paths() {
            let candidate = parent.join(rel);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    // 3. PATH fallback (version-verified before spawning the core server).
    Ok(path_fallback_python())
}

fn parse_python_version_output(raw: &str) -> Result<(u32, u32), String> {
    let trimmed = raw.trim();
    let mut parts = trimmed.split('.');
    let major_str = parts
        .next()
        .ok_or_else(|| "Python version output was empty.".to_string())?;
    let minor_str = parts
        .next()
        .ok_or_else(|| format!("Python version output did not include minor version ({trimmed})."))?;
    let major: u32 = major_str
        .parse()
        .map_err(|_| format!("Invalid Python major version ({major_str})."))?;
    let minor: u32 = minor_str
        .parse()
        .map_err(|_| format!("Invalid Python minor version ({minor_str})."))?;
    Ok((major, minor))
}

fn is_supported_python_version(major: u32, minor: u32) -> bool {
    major == MIN_PYTHON_MAJOR && minor >= MIN_PYTHON_MINOR
}

fn verify_python_version(python_cmd: &Path) -> Result<(u32, u32), String> {
    let mut cmd = Command::new(python_cmd);
    cmd.args([
        "-c",
        "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = cmd.output().map_err(|err| {
        format!(
            "Failed to run Python interpreter '{}' ({:?}). Use the project .venv (>=3.12) or set NIRMAL_PYTHON.",
            python_cmd.display(),
            err.kind()
        )
    })?;

    if !output.status.success() {
        return Err(format!(
            "Python interpreter '{}' failed version check (exit status {}).",
            python_cmd.display(),
            output.status
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let (major, minor) = parse_python_version_output(&stdout)?;
    if !is_supported_python_version(major, minor) {
        return Err(format!(
            "Selected Python interpreter '{}' is {major}.{minor}, but nirmal-core requires Python >={MIN_PYTHON_MAJOR}.{MIN_PYTHON_MINOR} (per pyproject.toml). Use the project .venv or set NIRMAL_PYTHON.",
            python_cmd.display()
        ));
    }
    Ok((major, minor))
}

fn default_core_data_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("Nirmal").join("core");
            }
        }
        if let Ok(user_profile) = std::env::var("USERPROFILE") {
            return PathBuf::from(user_profile)
                .join("AppData")
                .join("Local")
                .join("Nirmal")
                .join("core");
        }
    }
    std::env::temp_dir().join("Nirmal").join("core")
}

fn spawn_and_handshake(
    python_cmd: &Path,
    core_dir: &Path,
    data_dir: &Path,
    token: &str,
) -> Result<(ReadyHandshake, RunningCoreProcess), String> {
    let args = build_server_args(data_dir);
    let mut cmd = Command::new(python_cmd);
    cmd.args(&args)
        .current_dir(core_dir)
        .env("NIRMAL_SESSION_TOKEN", token)
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    #[cfg(target_os = "windows")]
    let job = WindowsJobObject::create_kill_on_close()?;

    let mut child = cmd
        .spawn()
        .map_err(|err| format!("Failed to spawn local Python core server ({:?}).", err.kind()))?;

    #[cfg(target_os = "windows")]
    if let Err(err) = job.assign_process(&child) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(err);
    }

    let stdout = match child.stdout.take() {
        Some(out) => out,
        None => {
            let mut running = RunningCoreProcess {
                child,
                #[cfg(target_os = "windows")]
                job: Some(job),
            };
            running.shutdown();
            return Err("Core server stdout pipe was unavailable.".to_string());
        }
    };

    let stderr = child.stderr.take();
    let last_stderr = Arc::new(Mutex::new(None::<String>));
    let last_stderr_reader = Arc::clone(&last_stderr);
    let token_for_stderr = token.to_string();
    if let Some(err_stream) = stderr {
        thread::spawn(move || {
            let reader = BufReader::new(err_stream);
            for line in reader.lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    let sanitized = redact_token(trimmed, &token_for_stderr);
                    if let Ok(mut slot) = last_stderr_reader.lock() {
                        *slot = Some(sanitized);
                    }
                }
            }
        });
    }

    let (tx, rx) = mpsc::channel::<Result<String, String>>();
    thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            match line {
                Ok(text) => {
                    if text.trim_start().starts_with(READY_PREFIX) {
                        let _ = tx.send(Ok(text));
                        return;
                    }
                }
                Err(_) => {
                    let _ = tx.send(Err("Core server stdout stream failed.".to_string()));
                    return;
                }
            }
        }
        let _ = tx.send(Err(
            "Core server exited before emitting NIRMAL_READY.".to_string(),
        ));
    });

    let deadline = Instant::now() + READY_TIMEOUT;
    let ready_line = loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            let mut running = RunningCoreProcess {
                child,
                #[cfg(target_os = "windows")]
                job: Some(job),
            };
            running.shutdown();
            let detail = last_stderr
                .lock()
                .ok()
                .and_then(|s| s.clone())
                .map(|s| format!(" Last stderr: {s}"))
                .unwrap_or_default();
            return Err(format!(
                "Timed out waiting for core server NIRMAL_READY handshake.{detail}"
            ));
        }

        match rx.recv_timeout(remaining.min(Duration::from_millis(250))) {
            Ok(Ok(line)) => break line,
            Ok(Err(err)) => {
                let exit_code = child.wait().ok().and_then(|s| s.code());
                let mut running = RunningCoreProcess {
                    child,
                    #[cfg(target_os = "windows")]
                    job: Some(job),
                };
                running.shutdown();
                let detail = last_stderr
                    .lock()
                    .ok()
                    .and_then(|s| s.clone())
                    .map(|s| format!(" Stderr: {s}"))
                    .unwrap_or_default();
                let code_part = exit_code
                    .map(|c| format!(" (exit code {c})"))
                    .unwrap_or_default();
                return Err(format!("{err}{code_part}.{detail}"));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let mut running = RunningCoreProcess {
                    child,
                    #[cfg(target_os = "windows")]
                    job: Some(job),
                };
                running.shutdown();
                return Err("Core server ready channel disconnected unexpectedly.".to_string());
            }
        }
    };

    let handshake = match parse_ready_line(&ready_line, TARGET_PROTOCOL_VERSION) {
        Ok(parsed) => parsed,
        Err(err) => {
            let mut running = RunningCoreProcess {
                child,
                #[cfg(target_os = "windows")]
                job: Some(job),
            };
            running.shutdown();
            return Err(err);
        }
    };

    Ok((
        handshake,
        RunningCoreProcess {
            child,
            #[cfg(target_os = "windows")]
            job: Some(job),
        },
    ))
}

/// Returns the in-memory API v2 loopback session credentials to the Tauri webview.
#[tauri::command]
pub fn get_core_session(state: tauri::State<'_, CoreRuntimeManager>) -> CoreSessionInfo {
    state.session_info()
}

/// Restarts the local Python core server startup handshake.
#[tauri::command]
pub async fn retry_core_connection(
    state: tauri::State<'_, CoreRuntimeManager>,
) -> Result<CoreSessionInfo, String> {
    let manager = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        manager.start_sync();
        manager.session_info()
    })
    .await
    .map_err(|err| format!("Failed to join core restart task: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_valid_64_char_hex_session_token() {
        let tok_a = generate_session_token().expect("token a");
        let tok_b = generate_session_token().expect("token b");
        assert_eq!(tok_a.len(), 64);
        assert!(tok_a.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(tok_a, tok_b);
    }

    #[test]
    fn builds_exact_server_cli_args_without_token_or_unknown_flags() {
        let data_dir = PathBuf::from(r"C:\Users\test\AppData\Local\Nirmal\core");
        let args = build_server_args(&data_dir);
        assert_eq!(
            args,
            vec![
                "-m",
                "nirmal.api.server",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--protocol-version",
                "2",
                "--data-dir",
                r"C:\Users\test\AppData\Local\Nirmal\core",
            ]
        );
        assert!(!args.iter().any(|a| a.contains("TOKEN")));
    }

    #[test]
    fn parses_valid_nirmal_ready_handshake() {
        let line = r#"NIRMAL_READY {"type":"nirmal.server.ready","protocol_version":2,"port":51234,"session_id":"123e4567-e89b-42d3-a456-426614174000"}"#;
        let parsed = parse_ready_line(line, 2).expect("valid ready line");
        assert_eq!(parsed.kind, "nirmal.server.ready");
        assert_eq!(parsed.protocol_version, 2);
        assert_eq!(parsed.port, 51234);
        assert_eq!(parsed.session_id, "123e4567-e89b-42d3-a456-426614174000");
    }

    #[test]
    fn rejects_invalid_ready_handshakes() {
        for bad in [
            "READY {}",
            r#"NIRMAL_READY not-json"#,
            r#"NIRMAL_READY {"type":"wrong","protocol_version":2,"port":51234,"session_id":"123e4567-e89b-42d3-a456-426614174000"}"#,
            r#"NIRMAL_READY {"type":"nirmal.server.ready","protocol_version":1,"port":51234,"session_id":"123e4567-e89b-42d3-a456-426614174000"}"#,
            r#"NIRMAL_READY {"type":"nirmal.server.ready","protocol_version":2,"port":0,"session_id":"123e4567-e89b-42d3-a456-426614174000"}"#,
            r#"NIRMAL_READY {"type":"nirmal.server.ready","protocol_version":2,"port":51234,"session_id":"not-a-uuid"}"#,
        ] {
            assert!(parse_ready_line(bad, 2).is_err(), "expected rejection for {bad}");
        }
    }

    #[test]
    fn redacts_session_token_from_diagnostics() {
        let secret = "deadbeef".repeat(8);
        let msg = format!("startup failed with {secret} in stderr");
        let clean = redact_token(&msg, &secret);
        assert!(!clean.contains(&secret));
        assert!(clean.contains("[REDACTED]"));
    }

    #[test]
    fn resolves_sibling_project_venv_before_path_and_respects_precedence() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let root = std::env::temp_dir().join(format!("nirmal_venv_test_{stamp}"));
        let core_dir = root.join("nirmal-core");
        let server_py = core_dir.join("nirmal").join("api").join("server.py");
        std::fs::create_dir_all(server_py.parent().unwrap()).expect("mkdir server");
        std::fs::write(&server_py, "# stub").expect("write server.py");

        let rel = venv_python_rel_paths()[0];
        let sibling_py = root.join(rel);
        std::fs::create_dir_all(sibling_py.parent().unwrap()).expect("mkdir sibling venv");
        std::fs::write(&sibling_py, b"").expect("write sibling python");

        // 1. Sibling project .venv beside nirmal-core is selected before PATH.
        let picked = resolve_python_executable_from(&core_dir, None).expect("sibling venv");
        assert_eq!(picked, sibling_py);

        // 2. Packaged/local core_dir/.venv takes precedence over sibling .venv.
        let inner_py = core_dir.join(rel);
        std::fs::create_dir_all(inner_py.parent().unwrap()).expect("mkdir inner venv");
        std::fs::write(&inner_py, b"").expect("write inner python");
        let picked_inner = resolve_python_executable_from(&core_dir, None).expect("inner venv");
        assert_eq!(picked_inner, inner_py);

        // 3. Explicit NIRMAL_PYTHON override takes precedence over both.
        let override_py = root.join("custom_python.exe");
        std::fs::write(&override_py, b"").expect("write override python");
        let picked_override =
            resolve_python_executable_from(&core_dir, Some(&override_py.to_string_lossy()))
                .expect("override python");
        assert_eq!(picked_override, override_py);

        // 4. Invalid explicit NIRMAL_PYTHON returns error instead of silently falling back.
        let missing_override = root.join("does_not_exist_python.exe");
        assert!(
            resolve_python_executable_from(&core_dir, Some(&missing_override.to_string_lossy()))
                .is_err()
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn validates_python_major_minor_requirement() {
        assert_eq!(parse_python_version_output("3.12\n").unwrap(), (3, 12));
        assert_eq!(parse_python_version_output("3.13").unwrap(), (3, 13));
        assert!(is_supported_python_version(3, 12));
        assert!(is_supported_python_version(3, 13));
        assert!(is_supported_python_version(3, 14));
        assert!(!is_supported_python_version(3, 11));
        assert!(!is_supported_python_version(3, 10));
        assert!(!is_supported_python_version(2, 7));
        assert!(parse_python_version_output("").is_err());
        assert!(parse_python_version_output("3").is_err());
        assert!(parse_python_version_output("not-a-version").is_err());
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_job_object_terminates_spawned_child_tree() {
        use std::os::windows::process::CommandExt;

        let job = WindowsJobObject::create_kill_on_close().expect("create job object");
        let mut child = Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Start-Process -NoNewWindow -FilePath powershell.exe -ArgumentList '-NoProfile','-NonInteractive','-Command','Start-Sleep -Seconds 30'; Start-Sleep -Seconds 30",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn test process");

        job.assign_process(&child).expect("assign child to job");
        assert!(child.try_wait().expect("try_wait").is_none());

        drop(job);

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if child.try_wait().expect("try_wait after drop").is_some() {
                break;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("Child process did not terminate when Windows Job Object closed.");
            }
            thread::sleep(Duration::from_millis(50));
        }
    }
}
