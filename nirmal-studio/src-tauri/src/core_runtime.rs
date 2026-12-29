use serde::Serialize;
use serde_json::Value;
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Mutex};
use std::thread;
use std::time::Duration;
use uuid::Uuid;

const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CoreConnection {
    pub connected: bool,
    pub port: Option<u16>,
    pub session_token: Option<String>,
    pub status_message: String,
}

struct CoreSession {
    child: Child,
    port: u16,
    token: String,
    #[cfg(windows)]
    job: WindowsJob,
}

impl Drop for CoreSession {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            // Closing the kill-on-close job first also terminates any descendants.
            drop(std::mem::replace(&mut self.job, WindowsJob::invalid()));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct RuntimeInner {
    session: Option<CoreSession>,
    status_message: String,
}

pub struct CoreRuntime {
    inner: Mutex<RuntimeInner>,
    runtime_present: bool,
}

impl CoreRuntime {
    pub fn start(resource_dir: Option<PathBuf>, app_data_dir: Option<PathBuf>) -> Self {
        let runtime_present = runtime_source_present(resource_dir.as_deref());
        match start_session(resource_dir.as_deref(), app_data_dir.as_deref()) {
            Ok(session) => Self {
                inner: Mutex::new(RuntimeInner {
                    session: Some(session),
                    status_message: "Connected to the local Nirmal core runtime.".to_owned(),
                }),
                runtime_present: true,
            },
            Err(message) => Self {
                inner: Mutex::new(RuntimeInner {
                    session: None,
                    status_message: message,
                }),
                runtime_present,
            },
        }
    }

    pub fn connection(&self) -> CoreConnection {
        let Ok(mut inner) = self.inner.lock() else {
            return disconnected("Core runtime state is unavailable.");
        };
        if let Some(session) = inner.session.as_mut() {
            match session.child.try_wait() {
                Ok(None) => {
                    return CoreConnection {
                        connected: true,
                        port: Some(session.port),
                        session_token: Some(session.token.clone()),
                        status_message: inner.status_message.clone(),
                    };
                }
                Ok(Some(_)) => {
                    inner.session.take();
                    inner.status_message =
                        "The core process exited. Restart Nirmal Studio to relaunch it.".to_owned();
                }
                Err(_) => {
                    inner.session.take();
                    inner.status_message =
                        "The core process status could not be checked.".to_owned();
                }
            }
        }
        disconnected(&inner.status_message)
    }

    /// Whether the source core package can be located for this installation.
    pub fn runtime_present(&self) -> bool {
        self.runtime_present
    }
}

fn disconnected(message: &str) -> CoreConnection {
    CoreConnection {
        connected: false,
        port: None,
        session_token: None,
        status_message: message.to_owned(),
    }
}

fn start_session(
    resource_dir: Option<&Path>,
    app_data_dir: Option<&Path>,
) -> Result<CoreSession, String> {
    let runtime = runtime_location(resource_dir, app_data_dir)?;
    let token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());

    let mut command = Command::new(&runtime.python);
    command
        .args([
            "-m",
            "nirmal.api.server",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--protocol-version",
            "1",
        ])
        .current_dir(&runtime.working_dir)
        .env("NIRMAL_SESSION_TOKEN", &token)
        .env("NIRMAL_ALLOWED_ORIGIN", allowed_origins())
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if runtime.packaged {
        // A packaged installation always uses its private app-data environment.
        // Do not let developer overrides redirect it into another application tree.
        command
            .env_remove("NIRMAL_CORE_DIR")
            .env_remove("NIRMAL_CORE_PYTHON");
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }

    let mut child = command.spawn().map_err(|_| {
        "The Nirmal core could not start. Check the configured Python 3.12 environment and dependencies.".to_owned()
    })?;

    #[cfg(windows)]
    let job = match WindowsJob::assign(&child) {
        Ok(job) => job,
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Windows could not attach the core process to its cleanup job.".to_owned());
        }
    };

    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err("The core process did not expose startup output.".to_owned());
    };
    if let Some(stderr) = child.stderr.take() {
        thread::spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut sink = io::sink();
            let _ = io::copy(&mut reader, &mut sink);
        });
    }

    let (ready_tx, ready_rx) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            let Ok(line) = line else { break };
            if let Some(json) = line.strip_prefix("NIRMAL_READY ") {
                let _ = ready_tx.send(parse_ready(json));
                return;
            }
        }
        let _ = ready_tx.send(Err(
            "The core process exited before it announced readiness.".to_owned(),
        ));
    });

    let ready = match ready_rx.recv_timeout(STARTUP_TIMEOUT) {
        Ok(Ok(ready)) => ready,
        Ok(Err(message)) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(message);
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err("The core runtime did not become ready within 30 seconds.".to_owned());
        }
    };
    if !health_check(ready.port, &token) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(
            "The core runtime announced readiness but failed its authenticated health check."
                .to_owned(),
        );
    }

    Ok(CoreSession {
        child,
        port: ready.port,
        token,
        #[cfg(windows)]
        job,
    })
}

struct RuntimeLocation {
    python: PathBuf,
    working_dir: PathBuf,
    packaged: bool,
}

fn runtime_location(
    resource_dir: Option<&Path>,
    app_data_dir: Option<&Path>,
) -> Result<RuntimeLocation, String> {
    if let Some(payload_dir) = packaged_payload_directory(resource_dir) {
        #[cfg(windows)]
        {
            return packaged_runtime_location(&payload_dir, app_data_dir);
        }
        #[cfg(not(windows))]
        {
            let _ = payload_dir;
            return Err(
                "The bundled Windows core runtime is not supported on this platform.".to_owned(),
            );
        }
    }

    if cfg!(windows) && !cfg!(debug_assertions) {
        return Err("The installed Nirmal Studio package is missing its bundled core payload. Reinstall Nirmal Studio using the Windows installer.".to_owned());
    }

    let project_root = project_root()?;
    let core_root = core_directory(&project_root)?;
    let python = python_executable(&project_root, &core_root)?;
    Ok(RuntimeLocation {
        python,
        working_dir: core_root,
        packaged: false,
    })
}

fn packaged_payload_directory(resource_dir: Option<&Path>) -> Option<PathBuf> {
    resource_dir
        .map(|path| path.join("nirmal-core-runtime"))
        .filter(|path| path.join("stage-manifest.json").is_file())
}

fn runtime_source_present(resource_dir: Option<&Path>) -> bool {
    if let Some(payload_dir) = packaged_payload_directory(resource_dir) {
        return is_core_directory(&payload_dir.join("nirmal-core"));
    }
    if cfg!(windows) && !cfg!(debug_assertions) {
        return false;
    }
    project_root()
        .and_then(|root| core_directory(&root))
        .is_ok()
}

#[cfg(windows)]
fn packaged_runtime_location(
    payload_dir: &Path,
    app_data_dir: Option<&Path>,
) -> Result<RuntimeLocation, String> {
    let core_root = payload_dir.join("nirmal-core");
    if !is_core_directory(&core_root)
        || !core_root.join("pyproject.toml").is_file()
        || !core_root.join("uv.lock").is_file()
    {
        return Err("The installed Nirmal Studio package contains an incomplete core payload. Repair or reinstall the Windows installer.".to_owned());
    }
    let app_data_dir = app_data_dir.ok_or_else(|| {
        "Nirmal Studio could not locate its private application data directory for the isolated core runtime.".to_owned()
    })?;
    let manifest_path = payload_dir.join("stage-manifest.json");
    let manifest: Value = serde_json::from_slice(
        &fs::read(&manifest_path)
            .map_err(|_| "The packaged core stage manifest could not be read.".to_owned())?,
    )
    .map_err(|_| "The packaged core stage manifest is invalid.".to_owned())?;
    if manifest.get("schema_version").and_then(Value::as_u64) != Some(2) {
        return Err("The packaged core stage manifest version is not supported. Repair or reinstall Nirmal Studio.".to_owned());
    }
    let core_version = manifest
        .get("core_version")
        .and_then(Value::as_str)
        .filter(|value| {
            !value.is_empty()
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b".-_".contains(&byte))
        })
        .ok_or_else(|| "The packaged core manifest has an invalid version.".to_owned())?;
    let lock_hash = manifest
        .get("uv_lock_sha256")
        .and_then(Value::as_str)
        .filter(|value| value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .ok_or_else(|| "The packaged core manifest has no valid uv.lock SHA-256.".to_owned())?;
    let payload_hash = manifest
        .get("core_payload_sha256")
        .and_then(Value::as_str)
        .filter(|value| value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .ok_or_else(|| {
            "The packaged core manifest has no valid source payload SHA-256.".to_owned()
        })?;
    if manifest.get("weights_bundled").and_then(Value::as_bool) != Some(false)
        || manifest.get("cuda_bundled").and_then(Value::as_bool) != Some(false)
        || manifest
            .get("python_runtime_bundled")
            .and_then(Value::as_bool)
            != Some(false)
    {
        return Err(
            "The packaged core manifest does not meet the source-only runtime policy.".to_owned(),
        );
    }

    let runtime_root = app_data_dir.join("core-runtime").join(format!(
        "{core_version}-{}-{}",
        &lock_hash[..16],
        &payload_hash[..16]
    ));
    let venv = runtime_root.join(".venv");
    let python = venv.join("Scripts").join("python.exe");
    if !python.is_file() {
        bootstrap_packaged_core(payload_dir, &runtime_root, &venv)?;
    }
    if !python.is_file() {
        return Err("The isolated Python 3.12 environment was not created. Install 64-bit Python 3.12 and uv, then restart Nirmal Studio.".to_owned());
    }
    probe_python(&python, &runtime_root).map_err(|_| {
        "The isolated Nirmal Core runtime is incomplete or incompatible. Repair the runtime by removing Nirmal Studio's core-runtime app-data folder and restarting with uv available.".to_owned()
    })?;

    Ok(RuntimeLocation {
        python,
        working_dir: runtime_root,
        packaged: true,
    })
}

#[cfg(windows)]
fn bootstrap_packaged_core(
    payload_dir: &Path,
    runtime_root: &Path,
    venv: &Path,
) -> Result<(), String> {
    let setup_script = payload_dir.join("scripts").join("setup_core.ps1");
    if !setup_script.is_file() {
        return Err("The packaged Nirmal Core bootstrap script is missing. Repair or reinstall Nirmal Studio.".to_owned());
    }
    fs::create_dir_all(runtime_root).map_err(|_| {
        "Nirmal Studio could not create its private core-runtime app-data folder.".to_owned()
    })?;

    let uv = Command::new("uv").arg("--version").output().map_err(|_| {
        "Nirmal Studio needs uv on PATH to install the Python core's locked dependencies. Install uv and restart Nirmal Studio.".to_owned()
    })?;
    if !uv.status.success() {
        return Err(
            "uv is installed but could not start. Repair uv, then restart Nirmal Studio."
                .to_owned(),
        );
    }

    let result = Command::new("powershell.exe")
        .args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(setup_script)
        .args(["-Installer", "uv", "-NoEditable", "-VenvDir"])
        .arg(venv)
        .env("UV_CACHE_DIR", runtime_root.join("uv-cache"))
        .env("UV_PYTHON_INSTALL_DIR", runtime_root.join("uv-python"))
        .output()
        .map_err(|_| {
            "Nirmal Studio could not start Windows PowerShell to prepare its isolated Python core runtime.".to_owned()
        })?;
    if !result.status.success() {
        let output = format!(
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        if output.contains("Python 3.12 was not found")
            || output.contains("unexpected Python version")
            || output.contains("64-bit Python required")
        {
            return Err("Nirmal Studio could not find a usable 64-bit Python 3.12 runtime. Install Python 3.12 x64 or allow uv to obtain it, then restart Nirmal Studio.".to_owned());
        }
        if output.contains("uv sync failed") {
            return Err("Nirmal Studio could not install the locked Python core dependencies. Check network access and restart; the Kukkiri and Pinokio environments are not used.".to_owned());
        }
        return Err("Nirmal Studio could not prepare its isolated Python core runtime with uv. Check that Python 3.12 x64 and uv are available, then restart the app.".to_owned());
    }
    Ok(())
}

struct ReadyMessage {
    port: u16,
}

fn parse_ready(json: &str) -> Result<ReadyMessage, String> {
    let value: Value = serde_json::from_str(json)
        .map_err(|_| "The core runtime emitted an invalid readiness message.".to_owned())?;
    let port = value
        .get("port")
        .and_then(Value::as_u64)
        .and_then(|value| u16::try_from(value).ok())
        .filter(|value| *value != 0);
    let valid = value.get("type").and_then(Value::as_str) == Some("nirmal.server.ready")
        && value.get("protocol_version").and_then(Value::as_u64) == Some(1)
        && value.get("session_id").and_then(Value::as_str).is_some();
    if !valid {
        return Err("The core runtime emitted an incompatible readiness message.".to_owned());
    }
    Ok(ReadyMessage {
        port: port.ok_or_else(|| "The core runtime did not report a valid port.".to_owned())?,
    })
}

fn health_check(port: u16, token: &str) -> bool {
    for _ in 0..20 {
        if health_request(port, token) {
            return true;
        }
        thread::sleep(Duration::from_millis(100));
    }
    false
}

fn health_request(port: u16, token: &str) -> bool {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(HEALTH_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HEALTH_TIMEOUT));
    let request = format!(
        "GET /api/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut response = String::new();
    if stream.read_to_string(&mut response).is_err() {
        return false;
    }
    response.starts_with("HTTP/1.1 200") || response.starts_with("HTTP/1.0 200")
}

fn project_root() -> Result<PathBuf, String> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| "The project root could not be resolved.".to_owned())
}

// This currently resolves a source checkout or an explicit NIRMAL_CORE_DIR only.
// Release bundles still need separate Python core/runtime resource packaging;
// large ML dependencies are intentionally not copied into the Tauri bundle here.
fn core_directory(project_root: &Path) -> Result<PathBuf, String> {
    let current_dir = env::current_dir().unwrap_or_default();
    resolve_core_directory(
        project_root,
        &current_dir,
        env::var_os("NIRMAL_CORE_DIR").as_deref(),
    )
}

fn resolve_core_directory(
    project_root: &Path,
    current_dir: &Path,
    configured: Option<&std::ffi::OsStr>,
) -> Result<PathBuf, String> {
    if let Some(configured) = configured {
        let path = PathBuf::from(configured);
        if !path.is_absolute() || !is_core_directory(&path) {
            return Err("NIRMAL_CORE_DIR must point to an absolute directory containing nirmal/api/server.py.".to_owned());
        }
        return path
            .canonicalize()
            .map_err(|_| "NIRMAL_CORE_DIR could not be resolved.".to_owned());
    }
    let candidates = [
        project_root.join("nirmal-core"),
        current_dir.join("nirmal-core"),
    ];
    candidates
        .into_iter()
        .find(|path| is_core_directory(path))
        .and_then(|path| path.canonicalize().ok())
        .ok_or_else(|| {
            "The nirmal-core Python package was not found beside the Studio project.".to_owned()
        })
}

fn is_core_directory(path: &Path) -> bool {
    path.join("nirmal").join("api").join("server.py").is_file()
}

fn python_executable(project_root: &Path, core_root: &Path) -> Result<PathBuf, String> {
    if let Some(configured) = env::var_os("NIRMAL_CORE_PYTHON") {
        let path = PathBuf::from(configured);
        if path.is_file() {
            probe_python(&path, core_root)?;
            return Ok(path);
        }
        return Err(
            "NIRMAL_CORE_PYTHON does not point to an existing Python executable.".to_owned(),
        );
    }

    let candidates = [
        core_root.join(".venv").join("Scripts").join("python.exe"),
        project_root
            .join(".venv")
            .join("Scripts")
            .join("python.exe"),
        PathBuf::from("python"),
    ];
    for candidate in candidates {
        if candidate.is_file() || candidate == Path::new("python") {
            if probe_python(&candidate, core_root).is_ok() {
                return Ok(candidate);
            }
        }
    }
    Err("No Python 3.12 interpreter with the nirmal-core service dependencies was found. Set NIRMAL_CORE_PYTHON or repair the isolated environment.".to_owned())
}

fn probe_python(executable: &Path, core_root: &Path) -> Result<(), String> {
    let version_output = Command::new(executable)
        .current_dir(core_root)
        .args([
            "-c",
            "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')",
        ])
        .output()
        .map_err(|_| "The configured Python executable could not be started.".to_owned())?;
    if !version_output.status.success() {
        return Err("The configured Python executable failed its version check.".to_owned());
    }
    let version_text = String::from_utf8_lossy(&version_output.stdout);
    if !is_supported_python_version(&version_text) {
        return Err("Nirmal requires Python 3.12 for the verified local runtime.".to_owned());
    }

    let import_output = Command::new(executable)
        .current_dir(core_root)
        .args(["-c", "import nirmal.api.server; import nirmal.api.app"])
        .output()
        .map_err(|_| {
            "The configured Python could not import the nirmal-core service.".to_owned()
        })?;
    if !import_output.status.success() {
        return Err(
            "The Python 3.12 environment is missing nirmal-core service dependencies.".to_owned(),
        );
    }
    Ok(())
}

fn parse_python_version(output: &str) -> Option<(u32, u32, u32)> {
    let version = output.trim().lines().next()?.trim();
    let mut parts = version.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    (parts.next().is_none()).then_some((major, minor, patch))
}

fn is_supported_python_version(output: &str) -> bool {
    parse_python_version(output).is_some_and(|(major, minor, _patch)| (major, minor) == (3, 12))
}

fn allowed_origins() -> &'static str {
    if cfg!(debug_assertions) {
        "http://localhost:1420,http://tauri.localhost"
    } else {
        "http://tauri.localhost"
    }
}

#[cfg(windows)]
struct WindowsJob(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
unsafe impl Send for WindowsJob {}

#[cfg(windows)]
impl WindowsJob {
    fn invalid() -> Self {
        Self(std::ptr::null_mut())
    }

    fn assign(child: &Child) -> Result<Self, ()> {
        use std::mem::{size_of, zeroed};
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::CreateJobObjectW;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        // SAFETY: null security/name create a private unnamed job owned by this process.
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return Err(());
        }
        // SAFETY: the structure is initialized before the Windows API reads it.
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { zeroed() };
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: a valid structure pointer and its exact byte size are supplied.
        let configured = unsafe {
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&mut limits as *mut JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if configured == 0 {
            // SAFETY: handle was created above and is not used after this close.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
            return Err(());
        }
        let process = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
        // SAFETY: Child owns a valid process handle while it remains alive.
        let assigned = unsafe { AssignProcessToJobObject(handle, process) };
        if assigned == 0 {
            // SAFETY: handle was created above and is not used after this close.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
            return Err(());
        }
        Ok(Self(handle))
    }
}

#[cfg(windows)]
impl Drop for WindowsJob {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: this instance owns the job handle and closes it once.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        health_request, is_supported_python_version, parse_ready, project_root,
        resolve_core_directory, CoreRuntime,
    };
    use std::net::TcpStream;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn readiness_message_requires_the_real_protocol_and_port() {
        let ready = parse_ready(
            r#"{"type":"nirmal.server.ready","protocol_version":1,"session_id":"00000000-0000-4000-8000-000000000000","port":45678}"#,
        )
        .expect("valid readiness message");
        assert_eq!(ready.port, 45678);
        assert!(
            parse_ready(r#"{"type":"nirmal.server.ready","protocol_version":2,"port":45678}"#)
                .is_err()
        );
        assert!(
            parse_ready(r#"{"type":"nirmal.server.ready","protocol_version":1,"port":0}"#).is_err()
        );
    }

    #[test]
    fn python_version_gate_rejects_incompatible_path_versions() {
        assert!(is_supported_python_version("3.12.10\n"));
        assert!(is_supported_python_version("3.12.1\n"));
        assert!(!is_supported_python_version("3.10.14\n"));
        assert!(!is_supported_python_version("3.14.0\n"));
        assert!(!is_supported_python_version("3.15.0\n"));
        assert!(!is_supported_python_version("Python 3.12.10\n"));
    }

    #[test]
    fn invalid_explicit_core_directory_does_not_fall_through_to_checkout() {
        let project = project_root().expect("project root resolves");
        let fallback_core = project.join("nirmal-core");
        assert!(fallback_core
            .join("nirmal")
            .join("api")
            .join("server.py")
            .is_file());

        let invalid_override =
            std::env::temp_dir().join(format!("nirmal-missing-core-{}", std::process::id()));
        let result = resolve_core_directory(&project, &project, Some(invalid_override.as_os_str()));
        assert!(
            result.is_err(),
            "invalid NIRMAL_CORE_DIR fell through to the checkout"
        );
    }

    #[test]
    fn launches_authenticated_python_core_and_terminates_its_job_on_drop() {
        let runtime = CoreRuntime::start(None, None);
        assert!(runtime.runtime_present());
        let connection = runtime.connection();
        assert!(connection.connected, "{}", connection.status_message);
        let port = connection.port.expect("connected core has a bound port");
        let token = connection
            .session_token
            .as_deref()
            .expect("connected core has a session token");
        assert_eq!(token.len(), 64);
        assert!(health_request(port, token));
        drop(runtime);

        let mut stopped = false;
        for _ in 0..20 {
            if TcpStream::connect(("127.0.0.1", port)).is_err() {
                stopped = true;
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        assert!(stopped, "core listener remained open after runtime drop");
    }
}
