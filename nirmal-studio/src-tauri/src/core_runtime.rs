use crate::job_object::JobObject;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
#[cfg(windows)]
use std::path::Prefix;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::Emitter;
use uuid::Uuid;

const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);
const SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(15);
const BOOTSTRAP_TIMEOUT: Duration = Duration::from_secs(10 * 60);
const MAX_CAPTURED_OUTPUT: usize = 64 * 1024;
const CORE_LOG_CAPACITY: usize = 3000;
const DEFAULT_LOG_TAIL_LIMIT: usize = 500;
const STARTUP_STDERR_TAIL_LINES: usize = 8;
const STARTUP_STDERR_TAIL_CHARS: usize = 800;
const REDACTED_PLACEHOLDER: &str = "[REDACTED]";
const USER_RUNTIME_CONFIG_FILE: &str = "runtime_config.json";
const PACKAGED_ENV_DENYLIST: &[&str] = &[
    "NIRMAL_CORE_DIR",
    "NIRMAL_CORE_PYTHON",
    "NIRMAL_LTX_WORKER_PYTHON",
    "NIRMAL_SUBTITLE_MODEL_ROOT",
    "KUKKIRI_ROOT",
    "KUKKIRI_MODELS_ROOT",
    "KUKKIRI_WEIGHTS",
    "KUKKIRI_WEIGHTS_ROOT",
    "NIRMAL_WEIGHTS_ROOTS",
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
];
const PACKAGED_ENV_PREFIX_DENYLIST: &[&str] = &["UV_", "PYTHON", "PIP_", "PY_PYTHON", "CONDA_"];
pub(crate) const WINDOWS_CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CoreConnection {
    pub connected: bool,
    pub port: Option<u16>,
    pub session_token: Option<String>,
    pub status_message: String,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UserRuntimeConfig {
    pub python_executable: Option<String>,
    pub weights_roots: Vec<String>,
    pub ltx_worker_python: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeConfigSnapshot {
    pub config: UserRuntimeConfig,
    pub active_python_executable: Option<String>,
    pub active_weights_roots: Vec<String>,
    pub active_ltx_worker_python: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CoreLogEntry {
    pub seq: u64,
    pub ts_ms: u64,
    pub stream: String, // "stdout" | "stderr" | "system"
    pub level: String,  // "info" | "warn" | "error"
    pub line: String,
    pub is_syntax_error: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct CoreLogTailResponse {
    pub entries: Vec<CoreLogEntry>,
    pub next_seq: u64,
    pub dropped_count: u64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StartupMilestone {
    pub phase: String,
    pub message: String,
    pub service_ready: bool,
    pub processing_workers_ready: Option<bool>,
    pub active_gpu_rung: Option<String>,
    pub updated_at_ms: u64,
}

impl StartupMilestone {
    fn initial() -> Self {
        Self {
            phase: "checking_rtx_driver".to_owned(),
            message: "Checking the local NVIDIA driver and CUDA runtime.".to_owned(),
            service_ready: false,
            processing_workers_ready: None,
            active_gpu_rung: None,
            updated_at_ms: now_ts_ms(),
        }
    }
}

struct CoreLogBuffer {
    entries: VecDeque<CoreLogEntry>,
    capacity: usize,
    next_seq: u64,
    dropped_count: u64,
}

impl CoreLogBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(capacity.min(CORE_LOG_CAPACITY)),
            capacity,
            next_seq: 1,
            dropped_count: 0,
        }
    }

    fn push(
        &mut self,
        stream: &str,
        level: &str,
        line: String,
        is_syntax_error: bool,
    ) -> CoreLogEntry {
        let entry = CoreLogEntry {
            seq: self.next_seq,
            ts_ms: now_ts_ms(),
            stream: stream.to_owned(),
            level: level.to_owned(),
            line,
            is_syntax_error,
        };
        self.next_seq = self.next_seq.saturating_add(1);
        if self.capacity > 0 {
            if self.entries.len() == self.capacity {
                self.entries.pop_front();
                self.dropped_count = self.dropped_count.saturating_add(1);
            }
            self.entries.push_back(entry.clone());
        } else {
            self.dropped_count = self.dropped_count.saturating_add(1);
        }
        entry
    }

    fn tail(&self, after_seq: Option<u64>, limit: Option<usize>) -> CoreLogTailResponse {
        let limit = limit
            .unwrap_or(DEFAULT_LOG_TAIL_LIMIT)
            .min(CORE_LOG_CAPACITY);
        let entries = match after_seq {
            None => {
                let skip = self.entries.len().saturating_sub(limit);
                self.entries.iter().skip(skip).cloned().collect()
            }
            Some(seq) => self
                .entries
                .iter()
                .filter(|entry| entry.seq > seq)
                .take(limit)
                .cloned()
                .collect(),
        };
        CoreLogTailResponse {
            entries,
            next_seq: self.next_seq,
            dropped_count: self.dropped_count,
        }
    }

    fn clear(&mut self) -> u64 {
        self.entries.clear();
        self.dropped_count = 0;
        self.next_seq
    }

    fn recent_stderr_summary(
        &self,
        since_seq: u64,
        max_lines: usize,
        max_chars: usize,
    ) -> Option<String> {
        let stderr_entries: Vec<&CoreLogEntry> = self
            .entries
            .iter()
            .filter(|entry| {
                entry.seq >= since_seq && entry.stream == "stderr" && !entry.line.trim().is_empty()
            })
            .collect();
        if stderr_entries.is_empty() {
            return None;
        }

        let start = stderr_entries.len().saturating_sub(max_lines);
        let mut selected: Vec<&CoreLogEntry> = Vec::new();

        // Ensure earlier syntax error or traceback header lines aren't dropped out of the summary.
        if let Some(important) = stderr_entries[..start]
            .iter()
            .rev()
            .find(|entry| entry.is_syntax_error)
            .copied()
        {
            selected.push(important);
        } else if let Some(traceback) = stderr_entries[..start]
            .iter()
            .rev()
            .find(|entry| entry.line.contains("Traceback (most recent call last):"))
            .copied()
        {
            selected.push(traceback);
        }
        selected.extend_from_slice(&stderr_entries[start..]);

        let joined = selected
            .into_iter()
            .map(|entry| entry.line.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        if joined.len() <= max_chars {
            return Some(joined);
        }
        let mut cut = joined.len().saturating_sub(max_chars);
        while cut < joined.len() && !joined.is_char_boundary(cut) {
            cut += 1;
        }
        Some(format!("...{}", &joined[cut..]))
    }
}

#[derive(Clone)]
struct CoreLogSink {
    buffer: Arc<Mutex<CoreLogBuffer>>,
    app_handle: Option<tauri::AppHandle>,
    startup_milestone: Arc<Mutex<StartupMilestone>>,
}

impl CoreLogSink {
    fn new(app_handle: Option<tauri::AppHandle>) -> Self {
        Self {
            buffer: Arc::new(Mutex::new(CoreLogBuffer::new(CORE_LOG_CAPACITY))),
            app_handle,
            startup_milestone: Arc::new(Mutex::new(StartupMilestone::initial())),
        }
    }

    fn set_startup_milestone(
        &self,
        phase: &str,
        message: &str,
        service_ready: bool,
        processing_workers_ready: Option<bool>,
        active_gpu_rung: Option<String>,
    ) {
        let milestone = StartupMilestone {
            phase: phase.to_owned(),
            message: redact_log_text(message),
            service_ready,
            processing_workers_ready,
            active_gpu_rung,
            updated_at_ms: now_ts_ms(),
        };
        if let Ok(mut current) = self.startup_milestone.lock() {
            *current = milestone.clone();
        }
        if let Some(app) = &self.app_handle {
            let _ = app.emit("core-startup-milestone", &milestone);
        }
    }

    fn startup_milestone(&self) -> StartupMilestone {
        self.startup_milestone
            .lock()
            .map(|milestone| milestone.clone())
            .unwrap_or_else(|_| StartupMilestone::initial())
    }

    fn push_raw(
        &self,
        stream: &str,
        level: &str,
        line: &str,
        session_token: &str,
        is_syntax_error: bool,
    ) {
        let redacted = redact_secrets(line, session_token);
        let entry = {
            let Ok(mut buffer) = self.buffer.lock() else {
                return;
            };
            buffer.push(stream, level, redacted, is_syntax_error)
        };
        if let Some(app) = &self.app_handle {
            let _ = app.emit("core-log", &entry);
        }
    }

    fn push_system(&self, level: &str, message: &str, session_token: &str) {
        self.push_raw("system", level, message, session_token, false);
    }

    fn next_seq(&self) -> u64 {
        self.buffer
            .lock()
            .map(|buffer| buffer.next_seq)
            .unwrap_or(1)
    }

    fn recent_stderr_summary(&self, since_seq: u64) -> Option<String> {
        let buffer = self.buffer.lock().ok()?;
        buffer.recent_stderr_summary(
            since_seq,
            STARTUP_STDERR_TAIL_LINES,
            STARTUP_STDERR_TAIL_CHARS,
        )
    }

    fn tail(&self, after_seq: Option<u64>, limit: Option<usize>) -> CoreLogTailResponse {
        let Ok(buffer) = self.buffer.lock() else {
            return CoreLogTailResponse {
                entries: Vec::new(),
                next_seq: 1,
                dropped_count: 0,
            };
        };
        buffer.tail(after_seq, limit)
    }

    fn clear(&self) -> u64 {
        let Ok(mut buffer) = self.buffer.lock() else {
            return 1;
        };
        buffer.clear()
    }
}

fn now_ts_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn read_lossy_line(reader: &mut impl BufRead, buf: &mut Vec<u8>) -> io::Result<Option<String>> {
    buf.clear();
    let read = reader.read_until(b'\n', buf)?;
    if read == 0 {
        return Ok(None);
    }
    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    Ok(Some(String::from_utf8_lossy(buf).into_owned()))
}

fn classify_log_line(stream: &str, line: &str, in_traceback: &mut bool) -> (&'static str, bool) {
    let is_syntax_error = line.contains("SyntaxError")
        || line.contains("IndentationError")
        || line.contains("TabError");
    let is_traceback_header = line.contains("Traceback (most recent call last):");
    let is_traceback_file_line =
        stream == "stderr" && *in_traceback && line.trim_start().starts_with("File \"");

    if is_traceback_header {
        *in_traceback = true;
    } else if *in_traceback {
        let trimmed = line.trim_start();
        if !trimmed.is_empty() && !line.starts_with([' ', '\t']) && !trimmed.starts_with("File \"")
        {
            *in_traceback = false;
        }
    }

    if is_syntax_error {
        return ("error", true);
    }
    if is_traceback_header || is_traceback_file_line {
        return ("info", false);
    }
    if line.contains("ERROR")
        || line.contains("CRITICAL")
        || line.contains("Exception:")
        || line.contains("Error:")
        || line.contains("ModuleNotFoundError")
        || line.contains("ImportError")
    {
        return ("error", false);
    }
    if line.contains("WARNING") || line.contains("WARN") {
        return ("warn", false);
    }
    ("info", false)
}

fn redact_secrets(line: &str, session_token: &str) -> String {
    let mut redacted = if line.starts_with("NIRMAL_READY ") {
        redact_nirmal_ready_line(line)
    } else {
        line.to_owned()
    };
    if !session_token.is_empty() && redacted.contains(session_token) {
        redacted = redacted.replace(session_token, REDACTED_PLACEHOLDER);
    }
    redacted = redact_bearer_tokens(&redacted);
    redact_hf_tokens(&redacted)
}

pub(crate) fn redact_log_text(text: &str) -> String {
    redact_secrets(text, "")
}

fn redact_nirmal_ready_line(line: &str) -> String {
    let Some(json) = line.strip_prefix("NIRMAL_READY ") else {
        return line.to_owned();
    };
    if let Ok(Value::Object(mut map)) = serde_json::from_str::<Value>(json) {
        if map.contains_key("token") {
            map.insert(
                "token".to_owned(),
                Value::String(REDACTED_PLACEHOLDER.to_owned()),
            );
        }
        if let Ok(serialized) = serde_json::to_string(&Value::Object(map)) {
            return format!("NIRMAL_READY {serialized}");
        }
    }
    format!("NIRMAL_READY {}", redact_json_token_field(json))
}

fn redact_json_token_field(input: &str) -> String {
    let key = "\"token\"";
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find(key) {
        out.push_str(&rest[..pos + key.len()]);
        let after_key = &rest[pos + key.len()..];
        let trimmed_ws = after_key.trim_start();
        let ws_len = after_key.len() - trimmed_ws.len();
        if let Some(after_colon) = trimmed_ws.strip_prefix(':') {
            let trimmed_val_ws = after_colon.trim_start();
            let val_ws_len = after_colon.len() - trimmed_val_ws.len();
            if let Some(after_quote) = trimmed_val_ws.strip_prefix('"') {
                let mut escaped = false;
                let mut end_idx = None;
                for (idx, ch) in after_quote.char_indices() {
                    if escaped {
                        escaped = false;
                    } else if ch == '\\' {
                        escaped = true;
                    } else if ch == '"' {
                        end_idx = Some(idx);
                        break;
                    }
                }
                if let Some(end_idx) = end_idx {
                    out.push_str(&after_key[..ws_len]);
                    out.push(':');
                    out.push_str(&after_colon[..val_ws_len]);
                    out.push('"');
                    out.push_str(REDACTED_PLACEHOLDER);
                    out.push('"');
                    rest = &after_quote[end_idx + 1..];
                    continue;
                }
            }
        }
        rest = after_key;
    }
    out.push_str(rest);
    out
}

fn redact_bearer_tokens(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        let boundary_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if boundary_ok && bytes[i..].len() >= 7 && bytes[i..i + 6].eq_ignore_ascii_case(b"bearer") {
            let mut j = i + 6;
            let ws_start = j;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            if j > ws_start {
                let tok_start = j;
                while j < bytes.len() && is_bearer_token_byte(bytes[j]) {
                    j += 1;
                }
                if j > tok_start {
                    out.push_str(&input[i..tok_start]);
                    out.push_str(REDACTED_PLACEHOLDER);
                    i = j;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_bearer_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(byte, b'-' | b'_' | b'.' | b'+' | b'/' | b'=' | b'~' | b':')
}

fn redact_hf_tokens(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        let boundary_ok = i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_');
        if boundary_ok && bytes[i..].starts_with(b"hf_") {
            let tok_start = i + 3;
            let mut j = tok_start;
            while j < bytes.len() && bytes[j].is_ascii_alphanumeric() {
                j += 1;
            }
            let followed_by_underscore = j < bytes.len() && bytes[j] == b'_';
            if !followed_by_underscore && j - tok_start >= 6 {
                out.push_str(REDACTED_PLACEHOLDER);
                i = j;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn format_startup_error(base_message: String, log_sink: &CoreLogSink, start_seq: u64) -> String {
    if let Some(summary) = log_sink.recent_stderr_summary(start_seq) {
        format!("{base_message}\nRecent core stderr:\n{summary}")
    } else {
        base_message
    }
}

struct CoreSession {
    child: Child,
    port: u16,
    token: String,
    processing_workers_ready: Option<bool>,
    active_gpu_rung: Option<String>,
    #[cfg(windows)]
    job: Option<WindowsJob>,
}

impl Drop for CoreSession {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            // Closing the kill-on-close job first also terminates any descendants.
            drop(self.job.take());
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct RuntimeInner {
    session: Option<CoreSession>,
    status_message: String,
    config: UserRuntimeConfig,
    active_python: Option<PathBuf>,
    active_weights_roots: Vec<String>,
    active_ltx_worker_python: Option<PathBuf>,
    /// Bumped by every configuration change so a superseded build is discarded.
    generation: u64,
    /// Warning from loading the saved configuration; consumed by the first startup.
    config_warning: Option<String>,
}

/// Cancellation and progress hooks handed to a session build. The bounded subprocess
/// runner observes `cancel` and terminates the whole job tree, so a slow first-run
/// bootstrap can be stopped cleanly.
pub(crate) struct BuildControl<'a> {
    pub(crate) cancel: &'a std::sync::atomic::AtomicBool,
    pub(crate) progress: &'a dyn Fn(&str),
}

const STARTING_MESSAGE: &str = "Starting the local Nirmal core runtime…";
/// Component row that the packaged first-run bootstrap reports progress against.
const BOOTSTRAP_PROGRESS_COMPONENT: &str = "uv_python";

pub struct CoreRuntime {
    inner: Mutex<RuntimeInner>,
    logs: CoreLogSink,
    runtime_present: bool,
    resource_dir: Option<PathBuf>,
    app_data_dir: Option<PathBuf>,
    /// Serializes session builds so two never bootstrap the same runtime directory.
    build_gate: Mutex<()>,
    building: std::sync::atomic::AtomicBool,
    build_cancel: std::sync::atomic::AtomicBool,
}

impl CoreRuntime {
    /// Synchronous startup for tests; the app uses `new_pending` + `spawn_startup`.
    #[cfg(test)]
    pub fn start(resource_dir: Option<PathBuf>, app_data_dir: Option<PathBuf>) -> Self {
        let runtime = Self::new_pending(resource_dir, app_data_dir, None);
        runtime.run_startup();
        runtime
    }

    /// Creates the runtime without starting a session, so the native window can be
    /// managed and painted before any packaged bootstrap work begins.
    pub fn new_pending(
        resource_dir: Option<PathBuf>,
        app_data_dir: Option<PathBuf>,
        app_handle: Option<tauri::AppHandle>,
    ) -> Self {
        let logs = CoreLogSink::new(app_handle);
        let runtime_present = runtime_source_present(resource_dir.as_deref());
        let (config, config_warning) =
            match load_runtime_config_file_with_warnings(app_data_dir.as_deref()) {
                Ok(Some((config, warning))) => (config, warning),
                Ok(None) => (UserRuntimeConfig::default(), None),
                Err(message) => (UserRuntimeConfig::default(), Some(message)),
            };
        if let Some(warning) = &config_warning {
            logs.push_system("warn", warning, "");
        }
        Self {
            inner: Mutex::new(RuntimeInner {
                session: None,
                status_message: STARTING_MESSAGE.to_owned(),
                config,
                active_python: None,
                active_weights_roots: Vec::new(),
                active_ltx_worker_python: None,
                generation: 0,
                config_warning,
            }),
            logs,
            runtime_present,
            resource_dir,
            app_data_dir,
            build_gate: Mutex::new(()),
            building: std::sync::atomic::AtomicBool::new(false),
            build_cancel: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Starts the core session on a background thread. A first-run packaged bootstrap
    /// can take minutes; running it here keeps the Tauri setup thread and window free.
    pub fn spawn_startup(self: &Arc<Self>) {
        let runtime = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("nirmal-core-startup".to_owned())
            .spawn(move || runtime.run_startup());
        if let Err(error) = spawned {
            let message = format!("Could not start the core runtime thread: {error}");
            if let Ok(mut inner) = self.inner.lock() {
                inner.status_message = message.clone();
            }
            self.logs
                .set_startup_milestone("degraded_ready", &message, false, None, None);
            self.logs.push_system("error", &message, "");
        }
    }

    fn run_startup(&self) {
        self.logs.set_startup_milestone(
            "checking_rtx_driver",
            "Checking the local NVIDIA driver and CUDA runtime.",
            false,
            None,
            None,
        );
        let (generation, config, warning) = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            (
                inner.generation,
                inner.config.clone(),
                inner.config_warning.take(),
            )
        };
        let result = self.run_build(|control| {
            start_session(
                self.resource_dir.as_deref(),
                self.app_data_dir.as_deref(),
                &config,
                &self.logs,
                control,
            )
        });
        self.install_session(generation, result, warning);
    }

    /// Whether a session build (packaged bootstrap or restart) is running right now.
    pub fn is_session_building(&self) -> bool {
        self.building.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Cancels an in-flight session build (startup bootstrap or restart). Returns false
    /// when no build is running.
    pub fn cancel_session_build(&self) -> bool {
        let building = self.building.load(std::sync::atomic::Ordering::Acquire);
        if building {
            self.build_cancel
                .store(true, std::sync::atomic::Ordering::Release);
        }
        building
    }

    /// Runs one session build with the gate held and no state lock held, so status
    /// polling (`connection()`) stays responsive while a slow bootstrap runs.
    fn run_build<F>(&self, build: F) -> Result<(CoreSession, RuntimeLocation), String>
    where
        F: FnOnce(&BuildControl<'_>) -> Result<(CoreSession, RuntimeLocation), String>,
    {
        use std::sync::atomic::Ordering;
        let Ok(_gate) = self.build_gate.lock() else {
            return Err("The core runtime build lock is unavailable.".to_owned());
        };
        self.build_cancel.store(false, Ordering::Release);
        self.building.store(true, Ordering::Release);
        let reported = std::cell::Cell::new(false);
        let progress = |message: &str| {
            reported.set(true);
            self.report_progress(message);
        };
        let control = BuildControl {
            cancel: &self.build_cancel,
            progress: &progress,
        };
        let result = build(&control);
        self.building.store(false, Ordering::Release);
        if reported.get() {
            match &result {
                Ok(_) => self.emit_bootstrap_event("Nirmal core runtime is ready.", true, None),
                Err(message) => self.emit_bootstrap_event(message, true, Some(message)),
            }
        }
        result
    }

    fn report_progress(&self, message: &str) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.status_message = redact_log_text(message);
        }
        self.logs.push_system("info", message, "");
        self.emit_bootstrap_event(message, false, None);
    }

    fn emit_bootstrap_event(&self, message: &str, done: bool, error: Option<&str>) {
        use tauri::Emitter;
        let Some(app) = &self.logs.app_handle else {
            return;
        };
        let stage = match (done, error.is_some()) {
            (false, _) => "bootstrap",
            (true, false) => "complete",
            (true, true) => "failed",
        };
        let _ = app.emit(
            "bootstrap-progress",
            &crate::bootstrap::BootstrapProgressEvent {
                component: BOOTSTRAP_PROGRESS_COMPONENT.to_owned(),
                stage: stage.to_owned(),
                percent: None,
                message: redact_log_text(message),
                done,
                error: error.map(redact_log_text),
            },
        );
    }

    /// Swaps a finished build into place. The state update runs under the lock; any
    /// superseded or replaced session is dropped and terminal startup milestones are
    /// emitted only after the lock is released.
    fn install_session(
        &self,
        generation: u64,
        result: Result<(CoreSession, RuntimeLocation), String>,
        warning: Option<String>,
    ) {
        let mut discarded: Option<CoreSession> = None;
        let mut replaced: Option<CoreSession> = None;
        let mut terminal_milestone: Option<(
            &'static str,
            String,
            bool,
            Option<bool>,
            Option<String>,
        )> = None;
        {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            if inner.generation != generation {
                // A newer configuration superseded this build; never install it or emit ready.
                discarded = result.ok().map(|(session, _)| session);
            } else {
                match result {
                    Ok((session, location)) => {
                        let processing_workers_ready = session.processing_workers_ready;
                        let active_gpu_rung = session.active_gpu_rung.clone();
                        let (phase, message) = ready_milestone_copy(processing_workers_ready);
                        replaced = inner.session.replace(session);
                        inner.active_python = Some(location.python);
                        inner.active_weights_roots = location.weights_roots;
                        inner.active_ltx_worker_python = location.ltx_worker_python;
                        inner.status_message = warning.unwrap_or_else(|| {
                            "Connected to the local Nirmal core runtime.".to_owned()
                        });
                        terminal_milestone = Some((
                            phase,
                            message.to_owned(),
                            true,
                            processing_workers_ready,
                            active_gpu_rung,
                        ));
                    }
                    Err(message) => {
                        self.logs.push_system("error", &message, "");
                        replaced = inner.session.take();
                        inner.active_python = None;
                        inner.active_weights_roots.clear();
                        inner.active_ltx_worker_python = None;
                        inner.status_message = warning
                            .map_or(message.clone(), |warning| format!("{warning} {message}"));
                        terminal_milestone = Some((
                            "degraded_ready",
                            inner.status_message.clone(),
                            false,
                            None,
                            None,
                        ));
                    }
                }
            }
        }
        drop(discarded);
        drop(replaced);
        if let Some((phase, message, service_ready, processing_workers_ready, active_gpu_rung)) =
            terminal_milestone
        {
            self.logs.set_startup_milestone(
                phase,
                &message,
                service_ready,
                processing_workers_ready,
                active_gpu_rung,
            );
        }
    }

    pub fn get_log_tail(
        &self,
        after_seq: Option<u64>,
        limit: Option<usize>,
    ) -> CoreLogTailResponse {
        self.logs.tail(after_seq, limit)
    }

    pub fn clear_logs(&self) -> u64 {
        self.logs.clear()
    }

    pub fn log_external_line(&self, stream: &str, line: impl Into<String>) {
        let line = line.into();
        let mut in_traceback = false;
        let (level, is_syntax_error) = classify_log_line(stream, &line, &mut in_traceback);
        self.logs
            .push_raw(stream, level, &line, "", is_syntax_error);
    }

    pub fn runtime_config_snapshot(&self) -> RuntimeConfigSnapshot {
        let Ok(inner) = self.inner.lock() else {
            return RuntimeConfigSnapshot {
                config: UserRuntimeConfig::default(),
                active_python_executable: None,
                active_weights_roots: Vec::new(),
                active_ltx_worker_python: None,
            };
        };
        RuntimeConfigSnapshot {
            config: inner.config.clone(),
            active_python_executable: inner
                .active_python
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
            active_weights_roots: inner.active_weights_roots.clone(),
            active_ltx_worker_python: inner
                .active_ltx_worker_python
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
        }
    }

    pub fn save_runtime_config(&self, config: UserRuntimeConfig) -> Result<CoreConnection, String> {
        validate_user_runtime_config(&config)?;
        let app_data_dir = self.app_data_dir.as_deref().ok_or_else(|| {
            "Nirmal Studio could not locate its private application data directory.".to_owned()
        })?;
        write_runtime_config_file(app_data_dir, &config)?;
        self.restart_with_config(config)
    }

    pub fn reset_runtime_config(&self) -> Result<CoreConnection, String> {
        let app_data_dir = self.app_data_dir.as_deref().ok_or_else(|| {
            "Nirmal Studio could not locate its private application data directory.".to_owned()
        })?;
        remove_runtime_config_file(app_data_dir)?;
        self.restart_with_config(UserRuntimeConfig::default())
    }

    fn restart_with_config(&self, config: UserRuntimeConfig) -> Result<CoreConnection, String> {
        let build_config = config.clone();
        self.restart_with_builder(config, |control| {
            start_session(
                self.resource_dir.as_deref(),
                self.app_data_dir.as_deref(),
                &build_config,
                &self.logs,
                control,
            )
        })
    }

    /// Applies a configuration change. The new session is built with no state lock
    /// held; the lock is taken only to swap it in, and the replaced session is dropped
    /// after the lock is released, so `connection()` never waits on a restart.
    fn restart_with_builder<F>(
        &self,
        config: UserRuntimeConfig,
        build: F,
    ) -> Result<CoreConnection, String>
    where
        F: FnOnce(&BuildControl<'_>) -> Result<(CoreSession, RuntimeLocation), String>,
    {
        let generation = {
            let mut inner = self
                .inner
                .lock()
                .map_err(|_| "Core runtime state is unavailable.".to_owned())?;
            inner.generation = inner.generation.wrapping_add(1);
            inner.config = config;
            inner.status_message = "Restarting the local Nirmal core runtime…".to_owned();
            inner.generation
        };
        self.logs.push_system(
            "info",
            "Restarting Nirmal core runtime with updated configuration.",
            "",
        );
        // A build still in flight belongs to the previous configuration; stop it so the
        // new build can take the gate promptly.
        self.cancel_session_build();
        let result = self.run_build(build);
        self.install_session(generation, result, None);
        Ok(self.connection())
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
                Ok(Some(status)) => {
                    let token = session.token.clone();
                    inner.session.take();
                    inner.status_message =
                        "The core process exited. Restart Nirmal Studio to relaunch it.".to_owned();
                    self.logs.push_system(
                        "error",
                        &format!("The core process exited ({status})."),
                        &token,
                    );
                }
                Err(error) => {
                    let token = session.token.clone();
                    inner.session.take();
                    inner.status_message =
                        "The core process status could not be checked.".to_owned();
                    self.logs.push_system(
                        "error",
                        &format!("The core process status could not be checked: {error}"),
                        &token,
                    );
                }
            }
        }
        disconnected(&inner.status_message)
    }

    /// Force-stops and drops the managed core session (terminating its JobObject tree on Windows).
    pub(crate) fn force_stop_session(&self) -> bool {
        let session = {
            let Ok(mut inner) = self.inner.lock() else {
                return false;
            };
            let taken = inner.session.take();
            if taken.is_some() {
                inner.status_message = "Core runtime stopped for update.".to_owned();
            }
            taken
        };
        if let Some(session) = session {
            let token = session.token.clone();
            drop(session);
            self.logs.push_system(
                "warn",
                "Force-stopped the core runtime session after graceful shutdown failed.",
                &token,
            );
            true
        } else {
            false
        }
    }

    /// Whether the source core package can be located for this installation.
    pub fn runtime_present(&self) -> bool {
        self.runtime_present
    }

    /// Returns the latest startup event for splash pages that subscribe after launch.
    pub fn startup_milestone(&self) -> StartupMilestone {
        self.logs.startup_milestone()
    }
}

fn ready_milestone_copy(processing_workers_ready: Option<bool>) -> (&'static str, &'static str) {
    let phase = if processing_workers_ready == Some(false) {
        "degraded_ready"
    } else {
        "ready"
    };
    let message = if processing_workers_ready == Some(false) {
        "Core service is ready; processing workers still need setup or verified models."
    } else if processing_workers_ready == Some(true) {
        "Core service and processing workers are ready."
    } else {
        "Core service is ready; processing readiness is reported separately."
    };
    (phase, message)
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
    config: &UserRuntimeConfig,
    log_sink: &CoreLogSink,
    control: &BuildControl<'_>,
) -> Result<(CoreSession, RuntimeLocation), String> {
    validate_user_runtime_config(config)?;
    let runtime = runtime_location(resource_dir, app_data_dir, config, control)?;
    log_sink.set_startup_milestone(
        "loading_trt_cache",
        "Loading the local core and checking its TensorRT cache path.",
        false,
        None,
        None,
    );
    let token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let log_start_seq = log_sink.next_seq();
    log_sink.push_system(
        "info",
        &format!(
            "Starting Nirmal core runtime ({}).",
            runtime.python.display()
        ),
        &token,
    );

    let mut command = Command::new(&runtime.python);
    if runtime.packaged {
        configure_packaged_environment(&mut command);
    }
    let managed_ffmpeg_bin_dir = standalone_ffmpeg_bin_dir();
    if managed_ffmpeg_bin_dir.join("ffmpeg.exe").is_file() {
        inject_managed_ffmpeg_env(&mut command, &managed_ffmpeg_bin_dir);
    }
    prepend_runtime_dll_paths(
        &mut command,
        runtime_dll_path_candidates(&runtime, &managed_ffmpeg_bin_dir),
    );
    if let Some(python_path) = &runtime.python_path {
        command.env("PYTHONPATH", python_path);
    }
    if !runtime.weights_roots.is_empty() {
        let joined_roots = env::join_paths(runtime.weights_roots.iter().map(PathBuf::from))
            .unwrap_or_else(|_| OsString::from(runtime.weights_roots.join(";")));
        command.env("NIRMAL_WEIGHTS_ROOTS", &joined_roots);
    }
    if !runtime.packaged {
        for var in ["NIRMAL_UPSCALE_MODEL_ROOT", "NIRMAL_RESTORATION_MODEL_ROOT"] {
            if let Some(value) = env::var_os(var) {
                if !value.is_empty() {
                    let entries: Vec<PathBuf> = env::split_paths(&value).collect();
                    if let Ok(joined) = env::join_paths(entries) {
                        command.env(var, joined);
                    }
                }
            }
        }
        for var in ["NIRMAL_SUBTITLE_MODEL_ROOT", "NIRMAL_MODELS_ROOT"] {
            if let Some(value) = env::var_os(var) {
                if !value.is_empty() {
                    command.env(var, value);
                }
            }
        }
    }
    if let Some(ltx_worker_python) = &runtime.ltx_worker_python {
        log_sink.push_system(
            "info",
            &format!(
                "Configured LTX worker Python ({}).",
                ltx_worker_python.display()
            ),
            &token,
        );
        command.env("NIRMAL_LTX_WORKER_PYTHON", ltx_worker_python);
    }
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
    #[cfg(windows)]
    let (mut child, job) = spawn_in_windows_job(&mut command, WINDOWS_CREATE_NO_WINDOW).map_err(
        |error| {
            if error.kind() == io::ErrorKind::Other {
                "Windows could not attach the core process to its cleanup job.".to_owned()
            } else {
                "The Nirmal core could not start. Check the configured Python 3.12 environment and dependencies.".to_owned()
            }
        },
    )?;

    #[cfg(not(windows))]
    let mut child = {
        configure_hidden_process(&mut command);
        command.spawn().map_err(|_| {
            "The Nirmal core could not start. Check the configured Python 3.12 environment and dependencies.".to_owned()
        })?
    };

    let Some(stdout) = child.stdout.take() else {
        #[cfg(windows)]
        drop(job);
        let _ = child.kill();
        let _ = child.wait();
        return Err("The core process did not expose startup output.".to_owned());
    };
    let mut stderr_handle = child.stderr.take().map(|stderr| {
        let stderr_logs = log_sink.clone();
        let stderr_token = token.clone();
        thread::spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut buf = Vec::new();
            let mut in_traceback = false;
            while let Ok(Some(line)) = read_lossy_line(&mut reader, &mut buf) {
                let (level, is_syntax_error) =
                    classify_log_line("stderr", &line, &mut in_traceback);
                stderr_logs.push_raw("stderr", level, &line, &stderr_token, is_syntax_error);
            }
        })
    });

    let (ready_tx, ready_rx) = mpsc::sync_channel(1);
    let stdout_logs = log_sink.clone();
    let stdout_token = token.clone();
    thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut buf = Vec::new();
        let mut in_traceback = false;
        let mut ready_tx = Some(ready_tx);
        while let Ok(Some(line)) = read_lossy_line(&mut reader, &mut buf) {
            if ready_tx.is_some() {
                if let Some(json) = line.strip_prefix("NIRMAL_READY ") {
                    let parsed = parse_ready(json);
                    let (level, is_syntax_error) =
                        classify_log_line("stdout", &line, &mut in_traceback);
                    stdout_logs.push_raw("stdout", level, &line, &stdout_token, is_syntax_error);
                    match &parsed {
                        Ok(ready) => stdout_logs.push_system(
                            "info",
                            &format!("Nirmal core announced readiness on port {}.", ready.port),
                            &stdout_token,
                        ),
                        Err(message) => stdout_logs.push_system("error", message, &stdout_token),
                    }
                    if let Some(tx) = ready_tx.take() {
                        let _ = tx.send(parsed);
                    }
                    continue;
                }
            }
            let (level, is_syntax_error) = classify_log_line("stdout", &line, &mut in_traceback);
            stdout_logs.push_raw("stdout", level, &line, &stdout_token, is_syntax_error);
        }
        if let Some(tx) = ready_tx.take() {
            let _ = tx.send(Err(
                "The core process exited before it announced readiness.".to_owned(),
            ));
        }
    });

    let ready = match ready_rx.recv_timeout(STARTUP_TIMEOUT) {
        Ok(Ok(ready)) => ready,
        Ok(Err(message)) => {
            #[cfg(windows)]
            drop(job);
            let _ = child.kill();
            let _ = child.wait();
            if let Some(handle) = stderr_handle.take() {
                let _ = handle.join();
            }
            return Err(format_startup_error(message, log_sink, log_start_seq));
        }
        Err(_) => {
            #[cfg(windows)]
            drop(job);
            let _ = child.kill();
            let _ = child.wait();
            if let Some(handle) = stderr_handle.take() {
                let _ = handle.join();
            }
            return Err(format_startup_error(
                "The core runtime did not become ready within 30 seconds.".to_owned(),
                log_sink,
                log_start_seq,
            ));
        }
    };
    log_sink.set_startup_milestone(
        "starting_instant_frame_worker",
        "Core service is online; checking local processing worker readiness.",
        false,
        None,
        None,
    );
    if !health_check(ready.port, &token) {
        #[cfg(windows)]
        drop(job);
        let _ = child.kill();
        let _ = child.wait();
        if let Some(handle) = stderr_handle.take() {
            let _ = handle.join();
        }
        return Err(format_startup_error(
            "The core runtime announced readiness but failed its authenticated health check."
                .to_owned(),
            log_sink,
            log_start_seq,
        ));
    }
    let (processing_workers_ready, active_gpu_rung) = startup_health_details(ready.port, &token);

    Ok((
        CoreSession {
            child,
            port: ready.port,
            token,
            processing_workers_ready,
            active_gpu_rung,
            #[cfg(windows)]
            job: Some(job),
        },
        runtime,
    ))
}

struct RuntimeLocation {
    python: PathBuf,
    working_dir: PathBuf,
    packaged: bool,
    python_path: Option<PathBuf>,
    weights_roots: Vec<String>,
    ltx_worker_python: Option<PathBuf>,
}

pub fn validate_user_runtime_config(config: &UserRuntimeConfig) -> Result<(), String> {
    if let Some(python) = &config.python_executable {
        let path = Path::new(python);
        validate_local_path(path, LocalPathKind::File, "Python executable")?;
        if !path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().eq_ignore_ascii_case("python.exe"))
        {
            return Err("The configured Python executable must end in python.exe.".to_owned());
        }
        probe_supported_python_version(path)?;
    }

    for root in &config.weights_roots {
        if root.contains(';') {
            return Err("A weights folder path cannot contain a semicolon.".to_owned());
        }
        validate_local_path(Path::new(root), LocalPathKind::Directory, "Weights root")?;
    }

    if let Some(python) = &config.ltx_worker_python {
        let path = Path::new(python);
        validate_local_path(path, LocalPathKind::File, "LTX worker Python executable")?;
        if !path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().eq_ignore_ascii_case("python.exe"))
        {
            return Err("The LTX worker Python executable must end in python.exe.".to_owned());
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum LocalPathKind {
    File,
    Directory,
}

fn validate_local_path(path: &Path, kind: LocalPathKind, label: &str) -> Result<(), String> {
    if !is_absolute_local_path(path) {
        return Err(format!("{label} must be an absolute local path."));
    }
    if path
        .components()
        .any(|component| matches!(component, Component::CurDir | Component::ParentDir))
    {
        return Err(format!("{label} cannot contain relative path components."));
    }
    reject_reparse_point_traversal(path, label)?;
    let metadata = fs::symlink_metadata(path)
        .map_err(|_| format!("{label} does not exist or cannot be inspected."))?;
    if is_reparse_point(&metadata) {
        return Err(format!("{label} cannot be a reparse point."));
    }
    let correct_kind = match kind {
        LocalPathKind::File => metadata.is_file(),
        LocalPathKind::Directory => metadata.is_dir(),
    };
    if !correct_kind {
        return Err(match kind {
            LocalPathKind::File => format!("{label} must be an existing file."),
            LocalPathKind::Directory => format!("{label} must be an existing directory."),
        });
    }
    Ok(())
}

#[cfg(windows)]
fn is_absolute_local_path(path: &Path) -> bool {
    path.is_absolute()
        && matches!(
            path.components().next(),
            Some(Component::Prefix(prefix)) if matches!(prefix.kind(), Prefix::Disk(_))
        )
}

#[cfg(not(windows))]
fn is_absolute_local_path(path: &Path) -> bool {
    path.is_absolute() && !path.as_os_str().to_string_lossy().starts_with("//")
}

fn reject_reparse_point_traversal(path: &Path, label: &str) -> Result<(), String> {
    let mut current = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => current.push(prefix.as_os_str()),
            Component::RootDir => current.push(component.as_os_str()),
            Component::Normal(part) => {
                current.push(part);
                let metadata = fs::symlink_metadata(&current)
                    .map_err(|_| format!("{label} does not exist or cannot be inspected."))?;
                if is_reparse_point(&metadata) {
                    return Err(format!(
                        "{label} cannot traverse a symbolic link or reparse point."
                    ));
                }
            }
            Component::CurDir | Component::ParentDir => {
                return Err(format!("{label} cannot contain relative path components."));
            }
        }
    }
    Ok(())
}

fn is_reparse_point(metadata: &fs::Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        return metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0;
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn probe_supported_python_version(executable: &Path) -> Result<(), String> {
    let mut command = Command::new(executable);
    command.args([
        "-c",
        "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')",
    ]);
    configure_packaged_environment(&mut command);
    let output = run_command_with_timeout(&mut command, SUBPROCESS_TIMEOUT)
        .map_err(|_| "The configured Python executable could not be started.".to_owned())?;
    if output.timed_out || !output.status.success() {
        return Err("The configured Python executable failed its version check.".to_owned());
    }
    if !is_supported_python_version(&String::from_utf8_lossy(&output.stdout)) {
        return Err("Nirmal requires Python 3.12 for the verified local runtime.".to_owned());
    }
    Ok(())
}

fn runtime_config_path(app_data_dir: &Path) -> PathBuf {
    app_data_dir.join(USER_RUNTIME_CONFIG_FILE)
}

fn validate_runtime_config_for_startup(
    mut config: UserRuntimeConfig,
) -> Result<(UserRuntimeConfig, Option<String>), String> {
    if let Some(python) = &config.python_executable {
        let path = Path::new(python);
        validate_local_path(path, LocalPathKind::File, "Python executable")?;
        if !path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().eq_ignore_ascii_case("python.exe"))
        {
            return Err("The configured Python executable must end in python.exe.".to_owned());
        }
        probe_supported_python_version(path)?;
    }

    let mut kept_roots = Vec::with_capacity(config.weights_roots.len());
    let mut skipped_warnings = Vec::new();
    for root in config.weights_roots {
        if root.contains(';') {
            skipped_warnings.push(format!("Skipped invalid weights root '{root}' (contains ';')."));
            continue;
        }
        match validate_local_path(Path::new(&root), LocalPathKind::Directory, "Weights root") {
            Ok(()) => kept_roots.push(root),
            Err(reason) => {
                skipped_warnings.push(format!("Skipped unavailable weights root '{root}': {reason}"));
            }
        }
    }
    config.weights_roots = kept_roots;

    if let Some(python) = &config.ltx_worker_python {
        let path = Path::new(python);
        validate_local_path(path, LocalPathKind::File, "LTX worker Python executable")?;
        if !path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().eq_ignore_ascii_case("python.exe"))
        {
            return Err("The LTX worker Python executable must end in python.exe.".to_owned());
        }
    }

    let warning = if skipped_warnings.is_empty() {
        None
    } else {
        Some(skipped_warnings.join(" "))
    };
    Ok((config, warning))
}

fn load_runtime_config_file_with_warnings(
    app_data_dir: Option<&Path>,
) -> Result<Option<(UserRuntimeConfig, Option<String>)>, String> {
    let Some(app_data_dir) = app_data_dir else {
        return Ok(None);
    };
    let path = runtime_config_path(app_data_dir);
    let metadata = match fs::symlink_metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err("The saved runtime configuration could not be inspected.".to_owned()),
    };
    if !metadata.is_file() || is_reparse_point(&metadata) {
        return Err("The saved runtime configuration is not a regular local file.".to_owned());
    }
    let bytes = fs::read(&path)
        .map_err(|_| "The saved runtime configuration could not be read.".to_owned())?;
    let config: UserRuntimeConfig = serde_json::from_slice(&bytes)
        .map_err(|_| "The saved runtime configuration is invalid JSON.".to_owned())?;
    let (config, warning) = validate_runtime_config_for_startup(config)?;
    Ok(Some((config, warning)))
}

#[cfg(test)]
fn load_runtime_config_file(
    app_data_dir: Option<&Path>,
) -> Result<Option<UserRuntimeConfig>, String> {
    load_runtime_config_file_with_warnings(app_data_dir).map(|opt| opt.map(|(cfg, _)| cfg))
}

fn write_runtime_config_file(
    app_data_dir: &Path,
    config: &UserRuntimeConfig,
) -> Result<(), String> {
    fs::create_dir_all(app_data_dir).map_err(|_| {
        "Nirmal Studio could not create its private application data directory.".to_owned()
    })?;
    reject_reparse_point_traversal(app_data_dir, "Application data directory")?;

    let path = runtime_config_path(app_data_dir);
    if let Ok(metadata) = fs::symlink_metadata(&path) {
        if !metadata.is_file() || is_reparse_point(&metadata) {
            return Err("The saved runtime configuration is not a regular local file.".to_owned());
        }
    }
    let temporary_path = app_data_dir.join(format!(
        ".{USER_RUNTIME_CONFIG_FILE}.{}.tmp",
        Uuid::new_v4().simple()
    ));
    let serialized = serde_json::to_vec_pretty(config)
        .map_err(|_| "The runtime configuration could not be serialized.".to_owned())?;
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary_path)
            .map_err(|_| "The runtime configuration could not be written.".to_owned())?;
        file.write_all(&serialized)
            .map_err(|_| "The runtime configuration could not be written.".to_owned())?;
        file.sync_all()
            .map_err(|_| "The runtime configuration could not be flushed.".to_owned())?;
        fs::rename(&temporary_path, &path)
            .map_err(|_| "The runtime configuration could not be saved.".to_owned())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary_path);
    }
    result
}

fn remove_runtime_config_file(app_data_dir: &Path) -> Result<(), String> {
    let path = runtime_config_path(app_data_dir);
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err("The saved runtime configuration could not be removed.".to_owned()),
    }
}

fn runtime_location(
    resource_dir: Option<&Path>,
    app_data_dir: Option<&Path>,
    config: &UserRuntimeConfig,
    control: &BuildControl<'_>,
) -> Result<RuntimeLocation, String> {
    if let Some(payload_dir) = packaged_payload_directory(resource_dir) {
        #[cfg(windows)]
        {
            return packaged_runtime_location(&payload_dir, app_data_dir, config, control);
        }
        #[cfg(not(windows))]
        {
            let _ = (payload_dir, control);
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
    let python = config
        .python_executable
        .as_ref()
        .map(PathBuf::from)
        .map(Ok)
        .unwrap_or_else(|| python_executable(&project_root, &core_root))?;
    let weights_roots =
        resolve_weights_roots(&config.weights_roots, env::var_os("LOCALAPPDATA").as_deref());
    let weights_root_paths: Vec<PathBuf> = weights_roots.iter().map(PathBuf::from).collect();
    let ltx_worker_python = discover_ltx_worker_python(
        config.ltx_worker_python.as_deref().map(Path::new),
        app_data_dir,
        &weights_root_paths,
        false,
    );
    Ok(RuntimeLocation {
        python_path: config.python_executable.as_ref().map(|_| core_root.clone()),
        python,
        working_dir: core_root,
        packaged: false,
        weights_roots,
        ltx_worker_python,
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
    config: &UserRuntimeConfig,
    control: &BuildControl<'_>,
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
    let manifest_bytes = fs::read(&manifest_path)
        .map_err(|_| "The packaged core stage manifest could not be read.".to_owned())?;
    let manifest_hash = sha256_hex(Sha256::digest(&manifest_bytes).iter().copied());
    let manifest: Value = serde_json::from_slice(&manifest_bytes)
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
    verify_packaged_payload(payload_dir, lock_hash, payload_hash)?;

    let weights_roots =
        resolve_weights_roots(&config.weights_roots, env::var_os("LOCALAPPDATA").as_deref());
    let weights_root_paths: Vec<PathBuf> = weights_roots.iter().map(PathBuf::from).collect();
    let ltx_worker_python = discover_ltx_worker_python(
        config.ltx_worker_python.as_deref().map(Path::new),
        Some(app_data_dir),
        &weights_root_paths,
        true,
    );
    if let Some(python) = &config.python_executable {
        let python = PathBuf::from(python);
        return Ok(RuntimeLocation {
            python,
            working_dir: core_root.clone(),
            packaged: true,
            python_path: Some(core_root),
            weights_roots,
            ltx_worker_python,
        });
    }

    let runtime_root = app_data_dir.join("core-runtime").join(format!(
        "{core_version}-{}-{}",
        &lock_hash[..16],
        &payload_hash[..16]
    ));
    let venv = runtime_root.join(".venv");
    let python = venv.join("Scripts").join("python.exe");
    let python_ready =
        python.is_file() && probe_python_isolated(&python, &runtime_root, true).is_ok();
    if !python_ready {
        bootstrap_packaged_core(
            payload_dir,
            &runtime_root,
            &venv,
            lock_hash,
            payload_hash,
            &manifest_hash,
            control,
        )?;
    }
    if !python.is_file() {
        return Err("The isolated Python 3.12 environment was not created. Check network access and restart Nirmal Studio to retry.".to_owned());
    }
    probe_python_isolated(&python, &runtime_root, true).map_err(|_| {
        "The isolated Nirmal Core runtime is incomplete or incompatible. Restart Nirmal Studio to retry setup.".to_owned()
    })?;

    Ok(RuntimeLocation {
        python,
        working_dir: runtime_root,
        packaged: true,
        python_path: None,
        weights_roots,
        ltx_worker_python,
    })
}

fn verify_packaged_payload(
    payload_dir: &Path,
    expected_lock_hash: &str,
    expected_payload_hash: &str,
) -> Result<(), String> {
    let lock_path = payload_dir.join("nirmal-core").join("uv.lock");
    let actual_lock_hash = sha256_file(&lock_path).map_err(|_| {
        "The packaged Nirmal Core uv.lock file could not be read. Repair or reinstall Nirmal Studio."
            .to_owned()
    })?;
    if !actual_lock_hash.eq_ignore_ascii_case(expected_lock_hash) {
        return Err(
            "The packaged Nirmal Core uv.lock file failed its SHA-256 integrity check. Repair or reinstall Nirmal Studio."
                .to_owned(),
        );
    }

    remove_interpreter_caches(&payload_dir.join("nirmal-core"));
    let actual_payload_hash = packaged_core_payload_hash(payload_dir)?;
    if !actual_payload_hash.eq_ignore_ascii_case(expected_payload_hash) {
        return Err(
            "The packaged Nirmal Core source payload failed its SHA-256 integrity check. Repair or reinstall Nirmal Studio."
                .to_owned(),
        );
    }
    Ok(())
}

/// Deletes bytecode an interpreter left in the installed source tree. It is not part
/// of the signed payload, and unverified bytecode must not load. Only `.pyc` files are
/// removed; anything else stays and fails the integrity check that follows.
fn remove_interpreter_caches(directory: &Path) {
    // Never walk a link or junction: that would delete files outside the payload.
    if !fs::symlink_metadata(directory)
        .is_ok_and(|metadata| metadata.is_dir() && !is_reparse_point(&metadata))
    {
        return;
    }
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    let is_cache = directory
        .file_name()
        .is_some_and(|name| name == "__pycache__");
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if is_reparse_point(&metadata) {
            continue;
        }
        if metadata.is_dir() {
            remove_interpreter_caches(&path);
        } else if is_cache && path.extension().is_some_and(|extension| extension == "pyc") {
            let _ = fs::remove_file(&path);
        }
    }
    if is_cache {
        // Succeeds only once nothing but bytecode was in it.
        let _ = fs::remove_dir(directory);
    }
}

fn packaged_core_payload_hash(payload_dir: &Path) -> Result<String, String> {
    let core_root = payload_dir.join("nirmal-core");
    let setup_script = payload_dir.join("scripts").join("setup_core.ps1");
    packaged_core_payload_hash_for(&core_root, &setup_script)
}

fn packaged_core_payload_hash_for(core_root: &Path, setup_script: &Path) -> Result<String, String> {
    let core_metadata = fs::symlink_metadata(core_root).map_err(|_| {
        "The packaged Nirmal Core source directory could not be read. Repair or reinstall Nirmal Studio."
            .to_owned()
    })?;
    if !core_metadata.is_dir() || is_reparse_point(&core_metadata) {
        return Err(
            "The packaged Nirmal Core source directory is not a regular directory. Repair or reinstall Nirmal Studio."
                .to_owned(),
        );
    }
    let mut files = Vec::new();
    collect_core_payload_files(core_root, core_root, &mut files)?;

    let setup_metadata = fs::symlink_metadata(setup_script).map_err(|_| {
        "The packaged Nirmal Core bootstrap script could not be read. Repair or reinstall Nirmal Studio."
            .to_owned()
    })?;
    if !setup_metadata.is_file() || is_reparse_point(&setup_metadata) {
        return Err(
            "The packaged Nirmal Core bootstrap script is not a regular file. Repair or reinstall Nirmal Studio."
                .to_owned(),
        );
    }
    files.push((
        "scripts/setup_core.ps1".to_owned(),
        setup_script.to_path_buf(),
    ));
    files.sort_by(|(left, _), (right, _)| left.encode_utf16().cmp(right.encode_utf16()));

    let mut manifest_material = Sha256::new();
    for (relative_path, path) in files {
        let file_hash = sha256_file(&path).map_err(|_| {
            "A file in the packaged Nirmal Core source payload could not be read. Repair or reinstall Nirmal Studio."
                .to_owned()
        })?;
        manifest_material.update(file_hash.as_bytes());
        manifest_material.update(b"  ");
        manifest_material.update(relative_path.as_bytes());
        manifest_material.update(b"\n");
    }
    Ok(sha256_hex(manifest_material.finalize().iter().copied()))
}

fn collect_core_payload_files(
    core_root: &Path,
    directory: &Path,
    files: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let entries = fs::read_dir(directory).map_err(|_| {
        "The packaged Nirmal Core source directory could not be read. Repair or reinstall Nirmal Studio."
            .to_owned()
    })?;
    for entry in entries {
        let entry = entry.map_err(|_| {
            "The packaged Nirmal Core source directory could not be read. Repair or reinstall Nirmal Studio."
                .to_owned()
        })?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|_| {
            "A file in the packaged Nirmal Core source payload could not be inspected. Repair or reinstall Nirmal Studio."
                .to_owned()
        })?;
        if is_reparse_point(&metadata) {
            return Err(
                "The packaged Nirmal Core source payload contains a symbolic link or reparse point. Repair or reinstall Nirmal Studio."
                    .to_owned(),
            );
        }
        if metadata.is_dir() {
            collect_core_payload_files(core_root, &path, files)?;
        } else if metadata.is_file() {
            let relative_path = path
                .strip_prefix(core_root)
                .map_err(|_| {
                    "A file in the packaged Nirmal Core source payload has an invalid path. Repair or reinstall Nirmal Studio."
                        .to_owned()
                })?
                .to_string_lossy()
                .replace('\\', "/");
            files.push((format!("nirmal-core/{relative_path}"), path));
        } else {
            return Err(
                "The packaged Nirmal Core source payload contains an unsupported filesystem entry. Repair or reinstall Nirmal Studio."
                    .to_owned(),
            );
        }
    }
    Ok(())
}

fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 16 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(sha256_hex(hasher.finalize().iter().copied()))
}

fn sha256_hex(bytes: impl IntoIterator<Item = u8>) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(64);
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

#[cfg(windows)]
fn bootstrap_packaged_core(
    payload_dir: &Path,
    runtime_root: &Path,
    venv: &Path,
    expected_lock_hash: &str,
    expected_payload_hash: &str,
    expected_manifest_hash: &str,
    control: &BuildControl<'_>,
) -> Result<(), String> {
    (control.progress)("Preparing the isolated Nirmal core runtime…");
    fs::create_dir_all(runtime_root).map_err(|_| {
        "Nirmal Studio could not create its private core-runtime app-data folder.".to_owned()
    })?;
    let runtime_metadata = fs::symlink_metadata(runtime_root).map_err(|_| {
        "Nirmal Studio could not inspect its private core-runtime app-data folder.".to_owned()
    })?;
    if !runtime_metadata.is_dir() || is_reparse_point(&runtime_metadata) {
        return Err(
            "The private core-runtime app-data path is not a regular directory.".to_owned(),
        );
    }

    let staged_core = payload_dir.join("nirmal-core");
    let build_core = runtime_root.join("build").join("nirmal-core");
    copy_staged_core_to_build(&staged_core, &build_core)?;
    let copied_payload_hash = packaged_core_payload_hash_for(
        &build_core,
        &payload_dir.join("scripts").join("setup_core.ps1"),
    )?;
    if !copied_payload_hash.eq_ignore_ascii_case(expected_payload_hash) {
        return Err(
            "The private Nirmal Core build copy failed its SHA-256 integrity check. Repair or reinstall Nirmal Studio."
                .to_owned(),
        );
    }

    // Recheck the immutable source after copying and before uv can execute build
    // hooks. This also detects a manifest or staged-file change during the copy.
    verify_packaged_payload(payload_dir, expected_lock_hash, expected_payload_hash)?;
    let current_manifest_hash =
        sha256_file(&payload_dir.join("stage-manifest.json")).map_err(|_| {
            "The packaged core stage manifest could not be read. Repair or reinstall Nirmal Studio."
                .to_owned()
        })?;
    if !current_manifest_hash.eq_ignore_ascii_case(expected_manifest_hash) {
        return Err(
            "The packaged core stage manifest changed during bootstrap. Repair or reinstall Nirmal Studio."
                .to_owned(),
        );
    }

    ensure_not_cancelled(control)?;
    let uv_path = crate::bootstrap::ensure_uv(
        &crate::bootstrap::BootstrapPaths::default(),
        control.cancel,
        |_, _| {},
    )?;
    let mut uv_command = Command::new(&uv_path);
    uv_command.arg("--version");
    configure_packaged_environment(&mut uv_command);
    let uv = run_command_with_timeout(&mut uv_command, SUBPROCESS_TIMEOUT).map_err(|error| {
        format!(
            "Nirmal Studio could not start {}: {error}",
            uv_path.display()
        )
    })?;
    if uv.timed_out {
        return Err(
            "uv did not respond within 15 seconds. Repair uv, then restart Nirmal Studio."
                .to_owned(),
        );
    }
    if !uv.status.success() {
        return Err(
            "uv is installed but could not start. Repair uv, then restart Nirmal Studio."
                .to_owned(),
        );
    }

    (control.progress)("Creating the isolated Python 3.12 environment…");
    let mut venv_command = packaged_uv_command(&uv_path, runtime_root, venv, &build_core);
    venv_command
        .args(["venv", "--managed-python", "--python", "3.12", "--clear"])
        .arg(venv);
    run_packaged_uv_step(
        &mut venv_command,
        "Nirmal Studio could not create its isolated Python 3.12 environment with uv. Check network access and restart the app.",
        control.cancel,
    )?;

    (control.progress)(
        "Installing the locked Nirmal core dependencies. The first run can take several minutes…",
    );
    let mut sync_command = packaged_uv_command(&uv_path, runtime_root, venv, &build_core);
    sync_command.args(["sync", "--locked", "--no-editable", "--no-dev"]);
    run_packaged_uv_step(
        &mut sync_command,
        "Nirmal Studio could not install the locked Python core dependencies. Check network access and restart; the Kukkiri and Pinokio environments are not used.",
        control.cancel,
    )?;

    let python = venv.join("Scripts").join("python.exe");
    probe_python_isolated(&python, runtime_root, true).map_err(|_| {
        "The isolated Python 3.12 environment failed its Nirmal Core import check. Repair the runtime and restart Nirmal Studio.".to_owned()
    })?;

    verify_packaged_payload(payload_dir, expected_lock_hash, expected_payload_hash)?;
    let current_manifest_hash =
        sha256_file(&payload_dir.join("stage-manifest.json")).map_err(|_| {
            "The packaged core stage manifest could not be read. Repair or reinstall Nirmal Studio."
                .to_owned()
        })?;
    if !current_manifest_hash.eq_ignore_ascii_case(expected_manifest_hash) {
        return Err(
            "The packaged core stage manifest changed during bootstrap. Repair or reinstall Nirmal Studio."
                .to_owned(),
        );
    }
    Ok(())
}

#[cfg(windows)]
fn packaged_uv_command(uv: &Path, runtime_root: &Path, venv: &Path, build_core: &Path) -> Command {
    let mut command = Command::new(uv);
    configure_packaged_environment(&mut command);
    command
        .current_dir(build_core)
        .env("UV_PROJECT_ENVIRONMENT", venv)
        .env("UV_CACHE_DIR", runtime_root.join("uv-cache"))
        .env("UV_PYTHON_INSTALL_DIR", runtime_root.join("uv-python"));
    command
}

#[cfg(windows)]
fn ensure_not_cancelled(control: &BuildControl<'_>) -> Result<(), String> {
    if control.cancel.load(std::sync::atomic::Ordering::Acquire) {
        return Err("Installation cancelled by user.".to_owned());
    }
    Ok(())
}

#[cfg(windows)]
fn run_packaged_uv_step(
    command: &mut Command,
    failure_message: &str,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(), String> {
    let result = run_command_with_timeout_cancellable(command, BOOTSTRAP_TIMEOUT, Some(cancel))
        .map_err(|_| {
            "Nirmal Studio could not start uv to prepare its isolated Python core runtime."
                .to_owned()
        })?;
    // Cancellation kills the whole job (uv and its descendants) before this returns.
    if result.cancelled {
        return Err("Installation cancelled by user.".to_owned());
    }
    if result.timed_out {
        return Err(
            "Nirmal Studio core setup exceeded 10 minutes. Check network access, then restart Studio to retry."
                .to_owned(),
        );
    }
    if !result.status.success() {
        return Err(failure_message.to_owned());
    }
    Ok(())
}

#[cfg(windows)]
fn copy_staged_core_to_build(source: &Path, destination: &Path) -> Result<(), String> {
    let source_metadata = fs::symlink_metadata(source).map_err(|_| {
        "The packaged Nirmal Core source directory could not be inspected. Repair or reinstall Nirmal Studio."
            .to_owned()
    })?;
    if !source_metadata.is_dir() || is_reparse_point(&source_metadata) {
        return Err(
            "The packaged Nirmal Core source directory is not a regular directory. Repair or reinstall Nirmal Studio."
                .to_owned(),
        );
    }

    let destination_parent = destination.parent().ok_or_else(|| {
        "Nirmal Studio could not resolve its private core build directory.".to_owned()
    })?;
    match fs::symlink_metadata(destination_parent) {
        Ok(metadata) if metadata.is_dir() && !is_reparse_point(&metadata) => {}
        Ok(_) => {
            return Err(
                "The private Nirmal Core build parent is not a regular directory.".to_owned(),
            )
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            fs::create_dir(destination_parent).map_err(|_| {
                "Nirmal Studio could not create its private core build directory.".to_owned()
            })?;
        }
        Err(_) => {
            return Err(
                "Nirmal Studio could not inspect its private core build directory.".to_owned(),
            )
        }
    }
    if let Ok(metadata) = fs::symlink_metadata(destination) {
        if !metadata.is_dir() || is_reparse_point(&metadata) {
            return Err(
                "The private Nirmal Core build path is not a regular directory.".to_owned(),
            );
        }
        reject_symlinks_recursively(destination)?;
        fs::remove_dir_all(destination).map_err(|_| {
            "Nirmal Studio could not replace its previous private core build copy.".to_owned()
        })?;
    }
    copy_core_directory_contents(source, destination)?;
    Ok(())
}

#[cfg(windows)]
fn copy_core_directory_contents(source: &Path, destination: &Path) -> Result<(), String> {
    let source_metadata = fs::symlink_metadata(source).map_err(|_| {
        "A file in the packaged Nirmal Core source payload could not be inspected.".to_owned()
    })?;
    if is_reparse_point(&source_metadata) {
        return Err(
            "The packaged Nirmal Core source payload contains a symbolic link. Repair or reinstall Nirmal Studio."
                .to_owned(),
        );
    }
    if source_metadata.is_dir() {
        fs::create_dir(destination).map_err(|_| {
            "Nirmal Studio could not create a directory in its private core build copy.".to_owned()
        })?;
        let entries = fs::read_dir(source).map_err(|_| {
            "The packaged Nirmal Core source directory could not be read.".to_owned()
        })?;
        for entry in entries {
            let entry = entry.map_err(|_| {
                "The packaged Nirmal Core source directory could not be read.".to_owned()
            })?;
            let source_entry = entry.path();
            let destination_entry = destination.join(entry.file_name());
            copy_core_directory_contents(&source_entry, &destination_entry)?;
        }
    } else if source_metadata.is_file() {
        fs::copy(source, destination).map_err(|_| {
            "Nirmal Studio could not copy a file into its private core build copy.".to_owned()
        })?;
        let mut permissions = fs::metadata(destination)
            .map_err(|_| "The private core build copy could not be inspected.".to_owned())?
            .permissions();
        if permissions.readonly() {
            permissions.set_readonly(false);
            fs::set_permissions(destination, permissions).map_err(|_| {
                "Nirmal Studio could not make its private core build copy writable.".to_owned()
            })?;
        }
    } else {
        return Err(
            "The packaged Nirmal Core source payload contains an unsupported filesystem entry. Repair or reinstall Nirmal Studio."
                .to_owned(),
        );
    }
    Ok(())
}

#[cfg(windows)]
fn reject_symlinks_recursively(directory: &Path) -> Result<(), String> {
    let entries = fs::read_dir(directory).map_err(|_| {
        "The previous private Nirmal Core build copy could not be inspected.".to_owned()
    })?;
    for entry in entries {
        let entry = entry.map_err(|_| {
            "The previous private Nirmal Core build copy could not be inspected.".to_owned()
        })?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|_| {
            "The previous private Nirmal Core build copy could not be inspected.".to_owned()
        })?;
        if is_reparse_point(&metadata) {
            return Err(
                "The previous private Nirmal Core build copy contains a symbolic link or reparse point.".to_owned(),
            );
        }
        if metadata.is_dir() {
            reject_symlinks_recursively(&path)?;
        } else if !metadata.is_file() {
            return Err(
                "The previous private Nirmal Core build copy contains an unsupported filesystem entry."
                    .to_owned(),
            );
        }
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
    let protocol_version = value.get("protocol_version").and_then(Value::as_u64);
    let valid = value.get("type").and_then(Value::as_str) == Some("nirmal.server.ready")
        && matches!(protocol_version, Some(1 | 2))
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

fn startup_health_details(port: u16, token: &str) -> (Option<bool>, Option<String>) {
    let Some(value) = authenticated_json_get(
        port,
        token,
        "/api/v2/health?allow_diagnostic_cpu_fallback=false",
    ) else {
        return (None, None);
    };
    let processing_workers_ready = value
        .get("processing_workers_ready")
        .and_then(Value::as_bool);
    let active_gpu_rung = value
        .get("gpu_preflight")
        .and_then(|status| status.get("active_rung"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    (processing_workers_ready, active_gpu_rung)
}

fn authenticated_json_get(port: u16, token: &str, path: &str) -> Option<Value> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(HEALTH_TIMEOUT)).ok()?;
    stream.set_write_timeout(Some(HEALTH_TIMEOUT)).ok()?;
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).ok()?;
    let mut response = String::new();
    stream.read_to_string(&mut response).ok()?;
    let (headers, body) = response.split_once("\r\n\r\n")?;
    if !headers.starts_with("HTTP/1.1 200") && !headers.starts_with("HTTP/1.0 200") {
        return None;
    }
    serde_json::from_str(body).ok()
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
    probe_python_isolated(executable, core_root, false)
}

fn probe_python_isolated(
    executable: &Path,
    core_root: &Path,
    packaged: bool,
) -> Result<(), String> {
    let mut version_command = Command::new(executable);
    version_command
        .current_dir(core_root)
        .args([
            "-c",
            "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')",
        ]);
    if packaged {
        configure_packaged_environment(&mut version_command);
    }
    let version_output = run_command_with_timeout(&mut version_command, SUBPROCESS_TIMEOUT)
        .map_err(|_| "The configured Python executable could not be started.".to_owned())?;
    if version_output.timed_out {
        return Err(
            "The configured Python executable did not respond to its version check.".to_owned(),
        );
    }
    if !version_output.status.success() {
        return Err("The configured Python executable failed its version check.".to_owned());
    }
    let version_text = String::from_utf8_lossy(&version_output.stdout);
    if !is_supported_python_version(&version_text) {
        return Err("Nirmal requires Python 3.12 for the verified local runtime.".to_owned());
    }

    let mut import_command = Command::new(executable);
    import_command
        .current_dir(core_root)
        .args(["-c", "import nirmal.api.server; import nirmal.api.app"]);
    if packaged {
        configure_packaged_environment(&mut import_command);
    }
    let import_output =
        run_command_with_timeout(&mut import_command, SUBPROCESS_TIMEOUT).map_err(|_| {
            "The configured Python could not import the nirmal-core service.".to_owned()
        })?;
    if import_output.timed_out {
        return Err(
            "The Python 3.12 environment did not respond to its service import check.".to_owned(),
        );
    }
    if !import_output.status.success() {
        return Err(
            "The Python 3.12 environment is missing nirmal-core service dependencies.".to_owned(),
        );
    }
    Ok(())
}

struct TimedCommandOutput {
    status: ExitStatus,
    stdout: Vec<u8>,
    #[allow(dead_code)]
    stderr: Vec<u8>,
    timed_out: bool,
    cancelled: bool,
}

fn run_command_with_timeout(
    command: &mut Command,
    timeout: Duration,
) -> io::Result<TimedCommandOutput> {
    run_command_with_timeout_cancellable(command, timeout, None)
}

/// Runs a short probe through the job-managed, timeout-bounded runner. Returns the
/// trimmed stdout only when the probe starts, exits successfully, and finishes in time.
pub(crate) fn run_bounded_probe(command: &mut Command, timeout: Duration) -> Option<String> {
    let output = run_command_with_timeout(command, timeout).ok()?;
    (!output.timed_out && output.status.success())
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// Like `run_command_with_timeout`, but also stops early when `cancel` is set. Either
/// way the whole job tree is terminated before this returns.
fn run_command_with_timeout_cancellable(
    command: &mut Command,
    timeout: Duration,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> io::Result<TimedCommandOutput> {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    let (mut child, mut job) = {
        let (child, job) = spawn_in_windows_job(command, WINDOWS_CREATE_NO_WINDOW)?;
        (child, Some(job))
    };
    #[cfg(not(windows))]
    let mut child = {
        configure_hidden_process(command);
        command.spawn()?
    };

    let Some(stdout) = child.stdout.take() else {
        #[cfg(windows)]
        drop(job.take());
        let _ = child.kill();
        let _ = child.wait();
        return Err(io::Error::other("subprocess stdout was not captured"));
    };
    let Some(stderr) = child.stderr.take() else {
        #[cfg(windows)]
        drop(job.take());
        let _ = child.kill();
        let _ = child.wait();
        return Err(io::Error::other("subprocess stderr was not captured"));
    };
    let stdout_reader = thread::spawn(move || read_capped_output(stdout));
    let stderr_reader = thread::spawn(move || read_capped_output(stderr));

    let cancel_requested =
        || cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire));
    let started = Instant::now();
    let (status, timed_out, cancelled) = loop {
        match child.try_wait() {
            Ok(Some(status)) => break (status, false, false),
            Ok(None) if !cancel_requested() && started.elapsed() < timeout => {
                thread::sleep(Duration::from_millis(25))
            }
            Ok(None) => {
                let cancelled = cancel_requested();
                // Terminate the entire job before waiting so descendants cannot linger
                // or keep captured stdout/stderr pipes open.
                #[cfg(windows)]
                drop(job.take());
                let _ = child.kill();
                let status = child.wait()?;
                break (status, !cancelled, cancelled);
            }
            Err(error) => {
                #[cfg(windows)]
                drop(job.take());
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(error);
            }
        }
    };
    // Kill any descendants that kept a captured pipe open after the direct child exited.
    #[cfg(windows)]
    drop(job.take());
    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();

    Ok(TimedCommandOutput {
        status,
        stdout,
        stderr,
        timed_out,
        cancelled,
    })
}

fn read_capped_output(mut reader: impl Read) -> Vec<u8> {
    let mut captured = Vec::new();
    let mut buffer = [0_u8; 4096];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) | Err(_) => return captured,
            Ok(read) => {
                if read >= MAX_CAPTURED_OUTPUT {
                    captured.clear();
                    captured.extend_from_slice(&buffer[read - MAX_CAPTURED_OUTPUT..read]);
                } else {
                    captured.extend_from_slice(&buffer[..read]);
                    let excess = captured.len().saturating_sub(MAX_CAPTURED_OUTPUT);
                    if excess > 0 {
                        captured.drain(..excess);
                    }
                }
            }
        }
    }
}

fn configure_packaged_environment(command: &mut Command) {
    command
        .env_clear()
        .envs(sanitized_packaged_environment(env::vars_os()))
        .env("UV_NO_CONFIG", "1")
        .env("PYTHONNOUSERSITE", "1")
        // Bytecode written beside the installed source fails its integrity check.
        .env("PYTHONDONTWRITEBYTECODE", "1");
}

fn standalone_ffmpeg_bin_dir() -> PathBuf {
    env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("Nirmal Studio")
        .join("tools")
        .join("ffmpeg")
        .join("bin")
}

fn is_safe_regular_file(path: &Path) -> bool {
    validate_local_path(path, LocalPathKind::File, "Python executable").is_ok()
}

fn discover_ltx_worker_python(
    configured: Option<&Path>,
    app_local_data_dir: Option<&Path>,
    weights_roots: &[PathBuf],
    packaged: bool,
) -> Option<PathBuf> {
    let standard_kukkiri = if cfg!(windows) {
        vec![PathBuf::from(r"F:\kukkiri\python.exe")]
    } else {
        Vec::new()
    };
    discover_ltx_worker_python_with_env(
        configured,
        app_local_data_dir,
        weights_roots,
        packaged,
        env::var_os("NIRMAL_LTX_WORKER_PYTHON").as_deref(),
        env::var_os("LOCALAPPDATA").as_deref(),
        &standard_kukkiri,
    )
}

fn discover_ltx_worker_python_with_env(
    configured: Option<&Path>,
    app_local_data_dir: Option<&Path>,
    weights_roots: &[PathBuf],
    packaged: bool,
    env_ltx_worker_python: Option<&OsStr>,
    local_app_data: Option<&OsStr>,
    standard_kukkiri_candidates: &[PathBuf],
) -> Option<PathBuf> {
    // 1. Explicit configured path from runtime_config.json.
    if let Some(path) = configured {
        if is_safe_regular_file(path) {
            return Some(path.to_path_buf());
        }
    }

    // 2. In dev mode only, honor NIRMAL_LTX_WORKER_PYTHON.
    if !packaged {
        if let Some(env_path) = env_ltx_worker_python.filter(|value| !value.is_empty()) {
            let path = PathBuf::from(env_path);
            if is_safe_regular_file(&path) {
                return Some(path);
            }
        }
    }

    // 3. Managed bootstrapper LTX worker venv under app_local_data_dir
    //    (and %LOCALAPPDATA%\Nirmal Studio, matching BootstrapPaths::default()).
    let managed_rel_paths = [
        Path::new("tools")
            .join("ltx-worker-venv")
            .join("Scripts")
            .join("python.exe"),
        Path::new("ltx-worker-venv")
            .join("Scripts")
            .join("python.exe"),
        Path::new("ltx-worker").join("Scripts").join("python.exe"),
        Path::new("ltx_worker").join("Scripts").join("python.exe"),
    ];
    let mut managed_bases: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_local_data_dir {
        if !dir.as_os_str().is_empty() {
            managed_bases.push(dir.to_path_buf());
        }
    }
    if let Some(local) = local_app_data.filter(|value| !value.is_empty()) {
        let studio_dir = PathBuf::from(local).join("Nirmal Studio");
        if !managed_bases.iter().any(|existing| {
            weights_root_dedup_key(&existing.to_string_lossy())
                == weights_root_dedup_key(&studio_dir.to_string_lossy())
        }) {
            managed_bases.push(studio_dir);
        }
    }
    for base in &managed_bases {
        for rel in &managed_rel_paths {
            let candidate = base.join(rel);
            if is_safe_regular_file(&candidate) {
                return Some(candidate);
            }
        }
    }

    // 4. Configured/adopted weight roots (including models.path roots):
    //    sibling (<root>/python.exe) and parent (<root>/../python.exe).
    for root in weights_roots {
        let sibling = root.join("python.exe");
        if is_safe_regular_file(&sibling) {
            return Some(sibling);
        }
        if let Some(parent) = root.parent() {
            let parent_python = parent.join("python.exe");
            if is_safe_regular_file(&parent_python) {
                return Some(parent_python);
            }
        }
    }

    // 5. Standard local Kukkiri installs (regular file, non-reparse-safe).
    if let Some(local) = local_app_data.filter(|value| !value.is_empty()) {
        let local_kukkiri = PathBuf::from(local).join("Kukkiri").join("python.exe");
        if is_safe_regular_file(&local_kukkiri) {
            return Some(local_kukkiri);
        }
    }
    for candidate in standard_kukkiri_candidates {
        if is_safe_regular_file(candidate) {
            return Some(candidate.clone());
        }
    }

    None
}

fn weights_root_dedup_key(path: &str) -> String {
    path.trim()
        .trim_end_matches(['\\', '/'])
        .to_ascii_lowercase()
}

fn decode_models_path_bytes(bytes: &[u8]) -> Option<String> {
    if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        if rest.len() % 2 != 0 {
            return None;
        }
        let units: Vec<u16> = rest
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        return String::from_utf16(&units).ok();
    }
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        if rest.len() % 2 != 0 {
            return None;
        }
        let units: Vec<u16> = rest
            .chunks_exact(2)
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
            .collect();
        return String::from_utf16(&units).ok();
    }
    let utf8 = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    String::from_utf8(utf8.to_vec()).ok()
}

fn read_local_models_paths_fallback(local_app_data: Option<&OsStr>) -> Vec<String> {
    let Some(base) = local_app_data else {
        return Vec::new();
    };
    if base.is_empty() {
        return Vec::new();
    }
    let nirmal_dir = PathBuf::from(base).join("Nirmal");
    let Ok(dir_meta) = fs::symlink_metadata(&nirmal_dir) else {
        return Vec::new();
    };
    if !dir_meta.is_dir() || is_reparse_point(&dir_meta) {
        return Vec::new();
    }
    let models_path_file = nirmal_dir.join("models.path");
    let Ok(metadata) = fs::symlink_metadata(&models_path_file) else {
        return Vec::new();
    };
    if !metadata.is_file() || is_reparse_point(&metadata) {
        return Vec::new();
    }
    let Ok(bytes) = fs::read(&models_path_file) else {
        return Vec::new();
    };
    let Some(raw) = decode_models_path_bytes(&bytes) else {
        return Vec::new();
    };
    let mut roots = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.contains(';') || trimmed.contains('\0') {
            continue;
        }
        if validate_local_path(
            Path::new(trimmed),
            LocalPathKind::Directory,
            "Models fallback root",
        )
        .is_ok()
        {
            roots.push(trimmed.to_owned());
        }
    }
    roots
}

fn resolve_weights_roots(configured: &[String], local_app_data: Option<&OsStr>) -> Vec<String> {
    let mut roots = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for root in configured
        .iter()
        .cloned()
        .chain(read_local_models_paths_fallback(local_app_data))
    {
        let key = weights_root_dedup_key(&root);
        if !key.is_empty() && seen.insert(key) {
            roots.push(root);
        }
    }
    roots
}

fn runtime_dll_path_candidates(runtime: &RuntimeLocation, ffmpeg_bin_dir: &Path) -> Vec<PathBuf> {
    let mut candidates = vec![ffmpeg_bin_dir.to_path_buf()];
    if let Some(scripts_dir) = runtime.python.parent() {
        candidates.push(scripts_dir.to_path_buf());
        let mut python_roots = vec![scripts_dir.to_path_buf()];
        if let Some(venv_dir) = scripts_dir.parent() {
            python_roots.push(venv_dir.to_path_buf());
        }
        for root in python_roots {
            candidates.push(root.join("Library").join("bin"));
            let site_packages = root.join("Lib").join("site-packages");
            for relative in [
                "torch/lib",
                "nvidia/cuda_runtime/bin",
                "nvidia/cublas/bin",
                "nvidia/cudnn/bin",
                "nvidia/cufft/bin",
                "nvidia/curand/bin",
                "nvidia/cusolver/bin",
                "nvidia/cusparse/bin",
                "nvidia/nvjitlink/bin",
                "nvidia/nvtx/bin",
                "tensorrt_libs",
                "tensorrt",
                "tensorrt_rtx",
                "tensorrt_rtx/lib",
                "tensorrt_rtx/bin",
                "tensorrt_rtx_libs",
                "tensorrt_rtx_libs/lib",
                "tensorrt_rtx_libs/bin",
                "onnxruntime/capi",
            ] {
                candidates.push(site_packages.join(relative));
            }
            let nvidia_packages = site_packages.join("nvidia");
            if let Ok(packages) = fs::read_dir(nvidia_packages) {
                for package in packages.flatten() {
                    candidates.push(package.path().join("bin"));
                }
            }
        }
    }

    // Packaged runtime bins can live above the core working directory. Search a
    // small, fixed number of ancestors without recursively scanning user files.
    for root in runtime.working_dir.ancestors().take(4) {
        candidates.push(root.join("runtime").join("bin"));
        candidates.push(root.join("bin"));
    }

    for (name, value) in env::vars_os() {
        let key = name.to_string_lossy().to_ascii_uppercase();
        if key == "CUDA_PATH"
            || key.starts_with("CUDA_PATH_V")
            || key == "CUDNN_PATH"
            || key == "TENSORRT_ROOT"
            || key == "TENSORRT_PATH"
        {
            let root = PathBuf::from(value);
            candidates.push(root.join("bin"));
            candidates.push(root);
        }
    }

    let mut seen = std::collections::HashSet::new();
    candidates
        .into_iter()
        .filter(|path| path.is_dir())
        .filter(|path| seen.insert(path.to_string_lossy().to_ascii_lowercase()))
        .collect()
}

fn prepend_runtime_dll_paths(command: &mut Command, candidates: Vec<PathBuf>) {
    let explicit_path = command
        .get_envs()
        .find(|(name, _)| name.to_string_lossy().eq_ignore_ascii_case("PATH"))
        .and_then(|(_, value)| value.map(OsStr::to_os_string));
    let inherited_path = explicit_path.or_else(|| env::var_os("PATH"));
    let mut entries = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for path in candidates.into_iter().filter(|path| path.is_dir()).chain(
        inherited_path
            .iter()
            .flat_map(|path| env::split_paths(path)),
    ) {
        let key = path.to_string_lossy().to_ascii_lowercase();
        if seen.insert(key) {
            entries.push(path);
        }
    }
    if let Ok(path) = env::join_paths(entries) {
        command.env("PATH", path);
    }
}

pub fn inject_managed_ffmpeg_env(command: &mut Command, ffmpeg_bin_dir: &Path) {
    let ffmpeg = ffmpeg_bin_dir.join("ffmpeg.exe");
    let ffprobe = ffmpeg_bin_dir.join("ffprobe.exe");
    let mut path_entries = vec![ffmpeg_bin_dir.to_path_buf()];
    if let Some(path) = env::var_os("PATH") {
        path_entries.extend(env::split_paths(&path));
    }
    if let Ok(path) = env::join_paths(path_entries) {
        command.env("PATH", path);
    }
    command
        .env("NIRMAL_FFMPEG", ffmpeg)
        .env("NIRMAL_FFPROBE", ffprobe);
}

fn sanitized_packaged_environment(
    variables: impl IntoIterator<Item = (OsString, OsString)>,
) -> Vec<(OsString, OsString)> {
    variables
        .into_iter()
        .filter(|(name, _)| !is_packaged_environment_denied(name))
        .collect()
}

fn is_packaged_environment_denied(name: &OsStr) -> bool {
    let name = name.to_string_lossy().to_ascii_uppercase();
    PACKAGED_ENV_DENYLIST.iter().any(|denied| name == *denied)
        || PACKAGED_ENV_PREFIX_DENYLIST
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

#[cfg(not(windows))]
fn configure_hidden_process(command: &mut Command) {
    let _ = command;
}

#[cfg(windows)]
pub(crate) type WindowsJob = JobObject;

#[cfg(windows)]
pub(crate) fn spawn_in_windows_job(
    command: &mut Command,
    creation_flags: u32,
) -> io::Result<(Child, WindowsJob)> {
    JobObject::spawn(command, creation_flags)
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
        "http://localhost:1420,http://127.0.0.1:1420,http://localhost:4173,http://127.0.0.1:4173,https://tauri.localhost,http://tauri.localhost"
    } else {
        "https://tauri.localhost,http://tauri.localhost"
    }
}

#[cfg(test)]
mod tests {
    use super::{
        classify_log_line, configure_packaged_environment, discover_ltx_worker_python_with_env,
        health_request, is_packaged_environment_denied, is_supported_python_version,
        load_runtime_config_file, packaged_core_payload_hash, packaged_core_payload_hash_for,
        parse_ready, prepend_runtime_dll_paths, project_root, read_lossy_line, redact_log_text,
        redact_secrets, remove_runtime_config_file, resolve_core_directory, resolve_weights_roots,
        run_command_with_timeout, runtime_dll_path_candidates, sanitized_packaged_environment,
        sha256_file, validate_user_runtime_config, verify_packaged_payload,
        write_runtime_config_file, CoreLogBuffer, CoreLogSink, CoreRuntime, CoreSession,
        RuntimeLocation, UserRuntimeConfig, PACKAGED_ENV_DENYLIST, PACKAGED_ENV_PREFIX_DENYLIST,
        WINDOWS_CREATE_NO_WINDOW,
    };
    #[cfg(windows)]
    use super::{copy_staged_core_to_build, packaged_uv_command, remove_interpreter_caches};
    use std::ffi::{OsStr, OsString};
    use std::fs;
    use std::net::TcpStream;
    use std::path::PathBuf;
    use std::process::Command;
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
        let ready_v2 = parse_ready(
            r#"{"type":"nirmal.server.ready","protocol_version":2,"session_id":"00000000-0000-4000-8000-000000000000","port":45679}"#,
        )
        .expect("valid v2 readiness message");
        assert_eq!(ready_v2.port, 45679);
        assert!(
            parse_ready(
                r#"{"type":"nirmal.server.ready","protocol_version":3,"session_id":"00000000-0000-4000-8000-000000000000","port":45679}"#,
            )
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
    fn user_runtime_config_rejects_unc_relative_and_missing_paths() {
        for python in [
            r"\\server\share\python.exe".to_owned(),
            r"relative\python.exe".to_owned(),
            std::env::temp_dir()
                .join("nirmal-missing-runtime-python")
                .join("python.exe")
                .to_string_lossy()
                .into_owned(),
        ] {
            let config = UserRuntimeConfig {
                python_executable: Some(python),
                ..UserRuntimeConfig::default()
            };
            assert!(validate_user_runtime_config(&config).is_err());
        }

        for root in [
            r"\\server\share\models".to_owned(),
            r"relative\models".to_owned(),
            std::env::temp_dir()
                .join("nirmal-missing-runtime-models")
                .to_string_lossy()
                .into_owned(),
        ] {
            let config = UserRuntimeConfig {
                weights_roots: vec![root],
                ..UserRuntimeConfig::default()
            };
            assert!(validate_user_runtime_config(&config).is_err());
        }
    }

    #[test]
    fn user_runtime_config_saves_loads_and_resets() {
        let stage = TestStage::new();
        let app_data = stage.0.join("app-data");
        let weights_root = stage.0.join("models");
        fs::create_dir_all(&weights_root).expect("create weights root");
        let config = UserRuntimeConfig {
            python_executable: None,
            weights_roots: vec![weights_root.to_string_lossy().into_owned()],
            ltx_worker_python: None,
        };

        write_runtime_config_file(&app_data, &config).expect("write runtime configuration");
        assert_eq!(
            load_runtime_config_file(Some(&app_data)).expect("load runtime configuration"),
            Some(config.clone())
        );

        let updated_config = UserRuntimeConfig::default();
        write_runtime_config_file(&app_data, &updated_config)
            .expect("replace runtime configuration");
        assert_eq!(
            load_runtime_config_file(Some(&app_data)).expect("load replaced configuration"),
            Some(updated_config)
        );

        remove_runtime_config_file(&app_data).expect("remove runtime configuration");
        assert_eq!(
            load_runtime_config_file(Some(&app_data)).expect("load reset configuration"),
            None
        );
    }

    #[test]
    fn packaged_payload_check_discards_interpreter_caches_instead_of_failing() {
        let stage = TestStage::new();
        fs::create_dir_all(stage.0.join("nirmal-core/nirmal/api")).expect("create core tree");
        fs::create_dir_all(stage.0.join("scripts")).expect("create scripts tree");
        fs::write(stage.0.join("nirmal-core/uv.lock"), b"lock fixture\n").expect("write lock file");
        fs::write(stage.0.join("nirmal-core/nirmal/api/server.py"), b"pass\n")
            .expect("write server source");
        fs::write(stage.0.join("scripts/setup_core.ps1"), b"# fixture\n")
            .expect("write setup script");
        let payload_hash = packaged_core_payload_hash(&stage.0).expect("hash staged payload");
        let lock_hash =
            sha256_file(&stage.0.join("nirmal-core/uv.lock")).expect("hash staged lock file");

        let cache = stage.0.join("nirmal-core/nirmal/api/__pycache__");
        fs::create_dir_all(&cache).expect("create cache");
        fs::write(cache.join("server.cpython-312.pyc"), b"bytecode").expect("write cache");

        verify_packaged_payload(&stage.0, &lock_hash, &payload_hash)
            .expect("interpreter caches must not block startup");
        assert!(
            !cache.exists(),
            "unverified bytecode must never be left to load"
        );
    }

    #[cfg(windows)]
    #[test]
    fn interpreter_cache_cleanup_deletes_only_bytecode_and_never_follows_a_junction() {
        let stage = TestStage::new();
        let outside = stage.0.join("outside").join("pkg").join("__pycache__");
        fs::create_dir_all(&outside).expect("create outside cache");
        fs::write(outside.join("x.cpython-312.pyc"), b"not ours").expect("write outside file");
        let junction = stage.0.join("junction");
        let linked = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(&junction)
            .arg(stage.0.join("outside"))
            .status()
            .expect("run mklink");
        assert!(linked.success(), "junction fixture");

        remove_interpreter_caches(&junction);
        assert!(
            outside.join("x.cpython-312.pyc").exists(),
            "cleanup must not walk through a junction"
        );

        let cache = stage.0.join("plain").join("__pycache__");
        fs::create_dir_all(&cache).expect("create cache");
        fs::write(cache.join("a.cpython-312.pyc"), b"bytecode").expect("write bytecode");
        fs::write(cache.join("notes.txt"), b"keep").expect("write user file");
        remove_interpreter_caches(&stage.0.join("plain"));
        assert!(!cache.join("a.cpython-312.pyc").exists());
        assert!(
            cache.join("notes.txt").exists(),
            "only bytecode may be deleted"
        );
        let _ = fs::remove_dir(&junction);
    }

    #[test]
    fn packaged_children_never_write_bytecode_into_the_payload() {
        let mut command = std::process::Command::new("python");
        configure_packaged_environment(&mut command);
        assert!(command.get_envs().any(|(name, value)| {
            name == "PYTHONDONTWRITEBYTECODE" && value == Some(std::ffi::OsStr::new("1"))
        }));
    }

    #[test]
    fn packaged_payload_hash_matches_stager_and_rejects_modified_files() {
        let stage = TestStage::new();
        fs::create_dir_all(stage.0.join("nirmal-core/nirmal/api")).expect("create core tree");
        fs::create_dir_all(stage.0.join("scripts")).expect("create scripts tree");
        fs::write(stage.0.join("nirmal-core/uv.lock"), b"lock fixture\n").expect("write lock file");
        fs::write(
            stage.0.join("nirmal-core/pyproject.toml"),
            b"[project]\nname = 'fixture'\n",
        )
        .expect("write project metadata");
        fs::write(stage.0.join("nirmal-core/nirmal/api/server.py"), b"pass\n")
            .expect("write server source");
        fs::write(stage.0.join("scripts/setup_core.ps1"), b"# fixture\n")
            .expect("write setup script");

        let payload_hash = packaged_core_payload_hash(&stage.0).expect("hash staged payload");
        assert_eq!(
            payload_hash,
            "4d2f3a05bb85d9422691ac684eedb71bfab39a6e9266300779aeeac5af0cd64f"
        );
        let lock_hash =
            sha256_file(&stage.0.join("nirmal-core/uv.lock")).expect("hash staged lock file");
        assert_eq!(
            lock_hash,
            "9acd1fcc324e576627b197e3f6fe4dec1a8692add25159367910753060730947"
        );
        verify_packaged_payload(&stage.0, &lock_hash, &payload_hash)
            .expect("untampered staged payload validates");

        fs::write(
            stage.0.join("nirmal-core/nirmal/api/server.py"),
            b"changed\n",
        )
        .expect("tamper with core source");
        assert_eq!(
            verify_packaged_payload(&stage.0, &lock_hash, &payload_hash)
                .expect_err("modified source must be rejected"),
            "The packaged Nirmal Core source payload failed its SHA-256 integrity check. Repair or reinstall Nirmal Studio."
        );

        fs::write(stage.0.join("nirmal-core/uv.lock"), b"changed lock\n")
            .expect("tamper with lock file");
        assert_eq!(
            verify_packaged_payload(&stage.0, &lock_hash, &payload_hash)
                .expect_err("modified lock must be rejected"),
            "The packaged Nirmal Core uv.lock file failed its SHA-256 integrity check. Repair or reinstall Nirmal Studio."
        );
    }

    #[test]
    fn packaged_payload_hash_uses_ordinal_path_order_for_mixed_case_and_punctuation() {
        use sha2::{Digest, Sha256};

        let stage = TestStage::new();
        let core_root = stage.0.join("nirmal-core");
        let setup_script = stage.0.join("scripts/setup_core.ps1");
        let files = [
            ("nirmal/api/z_last.py", "last file\n"),
            ("nirmal/api/a_under.py", "under file\n"),
            ("nirmal/api/App_extra.py", "upper app\n"),
            ("uv.lock", "lock fixture\n"),
            ("nirmal/__init__.py", "package fixture\n"),
            ("nirmal/api/app.py", "lower app\n"),
            ("pyproject.toml", "pyproject fixture\n"),
            ("nirmal/api/a-dash.py", "dash file\n"),
        ];
        for (relative_path, contents) in files {
            let path = core_root.join(relative_path);
            fs::create_dir_all(path.parent().expect("fixture file parent"))
                .expect("create fixture directory");
            fs::write(path, contents.as_bytes()).expect("write fixture file");
        }
        fs::create_dir_all(setup_script.parent().expect("setup script parent"))
            .expect("create setup script directory");
        fs::write(&setup_script, b"setup fixture\n").expect("write setup script");

        // Independent ordinal sort expectation matching PowerShell [System.StringComparer]::Ordinal
        // ('-' < '_' < 'A' < 'a' in ASCII/UTF-16 ordinal order) and canonical sha256sum line format.
        let mut expected_entries: Vec<(String, String)> = files
            .iter()
            .map(|(rel, body)| {
                let mut h = Sha256::new();
                h.update(body.as_bytes());
                let digest: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
                (format!("nirmal-core/{rel}"), digest)
            })
            .collect();
        let mut setup_h = Sha256::new();
        setup_h.update(b"setup fixture\n");
        let setup_digest: String = setup_h
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        expected_entries.push(("scripts/setup_core.ps1".to_owned(), setup_digest));
        expected_entries.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));

        let mut expected_manifest = Sha256::new();
        for (rel, digest) in expected_entries {
            expected_manifest.update(format!("{digest}  {rel}\n").as_bytes());
        }
        let expected_hex: String = expected_manifest
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();

        assert_eq!(
            packaged_core_payload_hash_for(&core_root, &setup_script)
                .expect("hash ordinally sorted payload"),
            expected_hex
        );
    }

    #[test]
    fn packaged_child_environment_drops_worker_weights_and_python_overrides() {
        let inputs = [
            (OsString::from("PATH"), OsString::from("safe-path")),
            (
                OsString::from("nirmal_ltx_worker_python"),
                OsString::from("other-python"),
            ),
            (
                OsString::from("NIRMAL_SUBTITLE_MODEL_ROOT"),
                OsString::from("other-subtitle-models"),
            ),
            (
                OsString::from("KUKKIRI_WEIGHTS_ROOT"),
                OsString::from("other-weights"),
            ),
            (
                OsString::from("NIRMAL_WEIGHTS_ROOTS"),
                OsString::from("other-roots"),
            ),
            (OsString::from("PYTHONPATH"), OsString::from("other-path")),
            (OsString::from("PYTHONHOME"), OsString::from("other-home")),
            (
                OsString::from("PYTHONUSERBASE"),
                OsString::from("other-userbase"),
            ),
            (
                OsString::from("UV_INDEX_URL"),
                OsString::from("https://example.invalid/simple"),
            ),
            (OsString::from("UV_NO_CONFIG"), OsString::from("0")),
            (
                OsString::from("PIP_INDEX_URL"),
                OsString::from("https://example.invalid/simple"),
            ),
            (OsString::from("VIRTUAL_ENV"), OsString::from("other-venv")),
            (
                OsString::from("CONDA_PREFIX"),
                OsString::from("other-conda"),
            ),
            (OsString::from("PY_PYTHON"), OsString::from("3.15")),
        ];
        let result = sanitized_packaged_environment(inputs);
        assert_eq!(
            result,
            vec![(OsString::from("PATH"), OsString::from("safe-path"))]
        );
        for name in [
            "NIRMAL_LTX_WORKER_PYTHON",
            "NIRMAL_SUBTITLE_MODEL_ROOT",
            "KUKKIRI_WEIGHTS",
            "KUKKIRI_WEIGHTS_ROOT",
            "KUKKIRI_MODELS_ROOT",
            "KUKKIRI_ROOT",
            "NIRMAL_WEIGHTS_ROOTS",
            "PYTHONPATH",
            "PYTHONHOME",
            "PYTHONUSERBASE",
            "UV_INDEX_URL",
            "UV_NO_CONFIG",
            "PIP_INDEX_URL",
            "VIRTUAL_ENV",
            "CONDA_PREFIX",
            "PY_PYTHON",
        ] {
            assert!(is_packaged_environment_denied(OsStr::new(name)), "{name}");
            assert!(
                PACKAGED_ENV_DENYLIST
                    .iter()
                    .any(|denied| denied.eq_ignore_ascii_case(name))
                    || PACKAGED_ENV_PREFIX_DENYLIST
                        .iter()
                        .any(|prefix| name.to_ascii_uppercase().starts_with(prefix))
            );
        }
    }

    #[test]
    fn packaged_child_environment_disables_user_uv_and_python_configuration() {
        let mut command = Command::new("not-launched");
        configure_packaged_environment(&mut command);
        let variables: Vec<_> = command
            .get_envs()
            .filter_map(|(name, value)| value.map(|value| (name, value)))
            .collect();
        assert!(variables.iter().any(|(name, value)| {
            *name == OsStr::new("UV_NO_CONFIG") && *value == OsStr::new("1")
        }));
        assert!(variables.iter().any(|(name, value)| {
            *name == OsStr::new("PYTHONNOUSERSITE") && *value == OsStr::new("1")
        }));
    }

    #[test]
    fn windows_hidden_process_flag_is_create_no_window() {
        assert_eq!(WINDOWS_CREATE_NO_WINDOW, 0x0800_0000);
    }

    #[test]
    fn packaged_launcher_sources_contain_no_hidden_powershell_bootstrap_strings() {
        let runtime_source = include_str!("core_runtime.rs");
        let picker_source = include_str!("upscale_picker.rs");
        let blocked_executable = concat!("power", "shell.exe");
        let blocked_policy = concat!("Execution", "Policy");
        for source in [runtime_source, picker_source] {
            assert!(!source.contains(blocked_executable));
            assert!(!source.contains(blocked_policy));
        }
    }

    #[cfg(windows)]
    #[test]
    fn native_core_copy_leaves_read_only_staged_files_unchanged() {
        let stage = TestStage::new();
        let source = stage.0.join("staged/nirmal-core");
        let destination = stage.0.join("runtime/build/nirmal-core");
        fs::create_dir_all(source.join("nirmal/api")).expect("create staged core tree");
        fs::create_dir_all(destination.parent().expect("build destination parent"))
            .expect("create private build parent");
        let staged_file = source.join("nirmal/api/server.py");
        fs::write(&staged_file, b"immutable source fixture\n").expect("write staged file");
        let mut staged_permissions = fs::metadata(&staged_file)
            .expect("inspect staged file")
            .permissions();
        staged_permissions.set_readonly(true);
        fs::set_permissions(&staged_file, staged_permissions).expect("mark staged file read-only");

        copy_staged_core_to_build(&source, &destination).expect("copy staged core natively");

        let copied_file = destination.join("nirmal/api/server.py");
        assert_eq!(
            fs::read(&staged_file).expect("read staged file"),
            b"immutable source fixture\n"
        );
        assert!(
            fs::metadata(&staged_file)
                .expect("inspect staged file after copy")
                .permissions()
                .readonly(),
            "native copy changed the staged file's read-only flag"
        );
        assert_eq!(
            fs::read(&copied_file).expect("read copied file"),
            b"immutable source fixture\n"
        );
        assert!(
            !fs::metadata(&copied_file)
                .expect("inspect copied file")
                .permissions()
                .readonly(),
            "private build copy should be writable even when the stage is read-only"
        );
    }

    #[cfg(windows)]
    #[test]
    fn packaged_uv_command_has_isolated_runtime_paths() {
        let stage = TestStage::new();
        let runtime_root = stage.0.join("runtime");
        let venv = runtime_root.join(".venv");
        let build_core = runtime_root.join("build/nirmal-core");
        let uv = stage.0.join("tools/uv/uv.exe");
        let command = packaged_uv_command(&uv, &runtime_root, &venv, &build_core);
        assert_eq!(command.get_program(), uv.as_os_str());
        let args: Vec<_> = command.get_args().collect();
        let variables: Vec<_> = command
            .get_envs()
            .filter_map(|(name, value)| value.map(|value| (name, value)))
            .collect();
        let uv_cache = runtime_root.join("uv-cache");
        let uv_python = runtime_root.join("uv-python");
        assert!(args.is_empty());
        assert_eq!(command.get_current_dir(), Some(build_core.as_path()));
        for (name, expected) in [
            ("UV_PROJECT_ENVIRONMENT", venv.as_os_str()),
            ("UV_CACHE_DIR", uv_cache.as_os_str()),
            ("UV_PYTHON_INSTALL_DIR", uv_python.as_os_str()),
        ] {
            assert!(
                variables.iter().any(|(actual_name, value)| {
                    *actual_name == OsStr::new(name) && *value == expected
                }),
                "missing isolated uv environment variable {name}"
            );
        }
        assert!(variables.iter().any(|(name, value)| {
            *name == OsStr::new("UV_NO_CONFIG") && *value == OsStr::new("1")
        }));
    }

    #[test]
    fn packaged_uv_resolution_prefers_existing_managed_executable_without_path_lookup() {
        let stage = TestStage::new();
        let managed_uv = stage.0.join("tools/uv/uv.exe");
        fs::create_dir_all(managed_uv.parent().expect("managed uv parent"))
            .expect("create managed uv directory");
        fs::write(&managed_uv, b"uv fixture").expect("write managed uv fixture");

        let paths = crate::bootstrap::BootstrapPaths::under(stage.0.join("tools"))
            .with_search_path_dirs(Vec::new());
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let resolved = crate::bootstrap::ensure_uv(&paths, &cancelled, |_, _| {
            panic!("existing uv should not be downloaded")
        });
        assert_eq!(resolved.unwrap(), managed_uv);
    }

    #[test]
    fn packaged_uv_bootstrap_uses_job_managed_timeout_cleanup() {
        let source = include_str!("core_runtime.rs");
        let job_source = include_str!("job_object.rs");
        assert!(source.contains(
            "run_command_with_timeout_cancellable(command, BOOTSTRAP_TIMEOUT, Some(cancel))"
        ));
        assert!(source.contains("spawn_in_windows_job(command, WINDOWS_CREATE_NO_WINDOW)"));
        assert!(job_source.contains("CREATE_SUSPENDED"));
        assert!(job_source.contains("AssignProcessToJobObject"));
        assert!(job_source.contains("TerminateJobObject(self.0, 1)"));
    }

    #[test]
    fn startup_milestone_keeps_service_and_worker_readiness_separate() {
        let logs = CoreLogSink::new(None);
        logs.set_startup_milestone(
            "degraded_ready",
            "Core service is ready; processing workers need setup.",
            true,
            Some(false),
            Some("RUNG_3_PYTORCH_CUDA_FP16".to_owned()),
        );
        let milestone = logs.startup_milestone();
        assert_eq!(milestone.phase, "degraded_ready");
        assert!(milestone.service_ready);
        assert_eq!(milestone.processing_workers_ready, Some(false));
        assert_eq!(
            milestone.active_gpu_rung.as_deref(),
            Some("RUNG_3_PYTORCH_CUDA_FP16")
        );
    }

    #[test]
    fn runtime_dll_paths_are_prepended_and_existing_path_is_preserved() {
        let stage = TestStage::new();
        let ffmpeg = stage.0.join("ffmpeg-bin");
        let cuda = stage.0.join("cuda-bin");
        let existing = stage.0.join("existing-bin");
        for directory in [&ffmpeg, &cuda, &existing] {
            fs::create_dir_all(directory).expect("create PATH fixture directory");
        }
        let mut command = Command::new("python.exe");
        command.env("PATH", &existing);

        prepend_runtime_dll_paths(
            &mut command,
            vec![ffmpeg.clone(), cuda.clone(), ffmpeg.clone()],
        );

        let path = command
            .get_envs()
            .find(|(name, _)| name.to_string_lossy().eq_ignore_ascii_case("PATH"))
            .and_then(|(_, value)| value)
            .expect("PATH should be set");
        let entries: Vec<_> = std::env::split_paths(path).collect();
        assert_eq!(entries, vec![ffmpeg, cuda, existing]);
    }

    #[test]
    fn runtime_dll_candidates_support_venv_and_embeddable_python_with_tensorrt_rtx() {
        let stage = TestStage::new();
        let ffmpeg = stage.0.join("ffmpeg-bin");
        fs::create_dir_all(&ffmpeg).expect("create ffmpeg bin");

        // Standard venv layout: <root>/Scripts/python.exe
        let venv_root = stage.0.join("venv");
        let venv_scripts = venv_root.join("Scripts");
        let venv_python = venv_scripts.join("python.exe");
        let venv_torch_lib = venv_root.join("Lib/site-packages/torch/lib");
        let venv_trt_rtx = venv_root.join("Lib/site-packages/tensorrt_rtx");
        let venv_trt_rtx_lib = venv_trt_rtx.join("lib");
        let venv_trt_rtx_libs_bin = venv_root.join("Lib/site-packages/tensorrt_rtx_libs/bin");
        for dir in [
            &venv_scripts,
            &venv_torch_lib,
            &venv_trt_rtx_lib,
            &venv_trt_rtx_libs_bin,
        ] {
            fs::create_dir_all(dir).expect("create venv fixture directory");
        }
        fs::write(&venv_python, b"").expect("create venv python marker");
        let venv_location = RuntimeLocation {
            python: venv_python,
            working_dir: stage.0.join("work-venv"),
            packaged: false,
            python_path: None,
            weights_roots: Vec::new(),
            ltx_worker_python: None,
        };
        let venv_candidates = runtime_dll_path_candidates(&venv_location, &ffmpeg);
        assert!(venv_candidates.contains(&venv_torch_lib));
        assert!(venv_candidates.contains(&venv_trt_rtx));
        assert!(venv_candidates.contains(&venv_trt_rtx_lib));
        assert!(venv_candidates.contains(&venv_trt_rtx_libs_bin));

        // Embeddable Python layout: <root>/runtime/python312/python.exe
        let embed_root = stage.0.join("runtime/python312");
        let embed_python = embed_root.join("python.exe");
        let embed_trt_libs = embed_root.join("Lib/site-packages/tensorrt_libs");
        let embed_trt_rtx = embed_root.join("Lib/site-packages/tensorrt_rtx");
        let embed_trt_rtx_bin = embed_trt_rtx.join("bin");
        let embed_trt_rtx_libs = embed_root.join("Lib/site-packages/tensorrt_rtx_libs");
        let embed_trt_rtx_libs_lib = embed_trt_rtx_libs.join("lib");
        for dir in [
            &embed_root,
            &embed_trt_libs,
            &embed_trt_rtx_bin,
            &embed_trt_rtx_libs_lib,
        ] {
            fs::create_dir_all(dir).expect("create embeddable fixture directory");
        }
        fs::write(&embed_python, b"").expect("create embeddable python marker");
        let embed_location = RuntimeLocation {
            python: embed_python,
            working_dir: stage.0.join("work-embed"),
            packaged: true,
            python_path: None,
            weights_roots: Vec::new(),
            ltx_worker_python: None,
        };
        let embed_candidates = runtime_dll_path_candidates(&embed_location, &ffmpeg);
        assert!(embed_candidates.contains(&embed_root));
        assert!(embed_candidates.contains(&embed_trt_libs));
        assert!(embed_candidates.contains(&embed_trt_rtx));
        assert!(embed_candidates.contains(&embed_trt_rtx_bin));
        assert!(embed_candidates.contains(&embed_trt_rtx_libs));
        assert!(embed_candidates.contains(&embed_trt_rtx_libs_lib));

        let mut dedup_check = std::collections::HashSet::new();
        for path in &embed_candidates {
            assert!(
                dedup_check.insert(path.to_string_lossy().to_ascii_lowercase()),
                "duplicate DLL candidate: {}",
                path.display()
            );
        }
    }

    #[test]
    fn resolve_weights_roots_includes_valid_models_path_fallback_and_rejects_invalid() {
        let stage = TestStage::new();
        let local_app_data = stage.0.join("local-app-data");
        let nirmal_dir = local_app_data.join("Nirmal");
        let fallback_dir = stage.0.join("fallback-models");
        let existing_dir = stage.0.join("configured-models");
        fs::create_dir_all(&nirmal_dir).expect("create Nirmal local data dir");
        fs::create_dir_all(&fallback_dir).expect("create fallback models dir");
        fs::create_dir_all(&existing_dir).expect("create configured models dir");

        let models_path_file = nirmal_dir.join("models.path");
        fs::write(
            &models_path_file,
            format!("\u{feff}{}\r\n", fallback_dir.display()),
        )
        .expect("write models.path");

        let fallback_str = fallback_dir.to_string_lossy().into_owned();
        let existing_str = existing_dir.to_string_lossy().into_owned();
        let resolved = resolve_weights_roots(
            std::slice::from_ref(&existing_str),
            Some(local_app_data.as_os_str()),
        );
        assert_eq!(resolved, vec![existing_str.clone(), fallback_str.clone()]);

        // Duplicate with trailing slash should not be appended twice.
        let dup = format!("{fallback_str}\\");
        let deduped = resolve_weights_roots(&[dup.clone()], Some(local_app_data.as_os_str()));
        assert_eq!(deduped, vec![dup]);

        // Reject relative, UNC, and missing directories.
        for bad in [
            r"relative\models",
            r"\\server\share\models",
            r"C:\nonexistent-nirmal-models-dir-xyz",
        ] {
            fs::write(&models_path_file, bad).expect("write invalid models.path");
            let result = resolve_weights_roots(
                std::slice::from_ref(&existing_str),
                Some(local_app_data.as_os_str()),
            );
            assert_eq!(result, vec![existing_str.clone()], "must reject {bad}");
        }
    }

    #[test]
    fn resolve_weights_roots_merges_multiline_models_path_and_deduplicates() {
        let stage = TestStage::new();
        let local_app_data = stage.0.join("local-app-data");
        let nirmal_dir = local_app_data.join("Nirmal");
        let first_cfg = stage.0.join("first-models");
        let second_fallback = stage.0.join("second-models");
        let third_fallback = stage.0.join("third-models");
        for dir in [&nirmal_dir, &first_cfg, &second_fallback, &third_fallback] {
            fs::create_dir_all(dir).expect("create fixture directory");
        }
        let first_str = first_cfg.to_string_lossy().into_owned();
        let first_dup_upper = format!("{}\\", first_str.to_ascii_uppercase());
        let second_str = second_fallback.to_string_lossy().into_owned();
        let third_str = third_fallback.to_string_lossy().into_owned();

        let models_path_file = nirmal_dir.join("models.path");
        fs::write(
            &models_path_file,
            format!(
                "\u{feff}\n{first_dup_upper}\r\n{second_str}\r\nC:\\missing-nirmal-dir-xyz\r\n   \r\n{third_str}\r\n{second_str}\\\r\n"
            ),
        )
        .expect("write multiline models.path");

        let resolved = resolve_weights_roots(
            &[first_str.clone(), first_dup_upper],
            Some(local_app_data.as_os_str()),
        );
        assert_eq!(resolved, vec![first_str, second_str, third_str]);
    }

    #[test]
    fn discover_ltx_worker_python_respects_priority_order() {
        let stage = TestStage::new();
        let configured_py = stage.0.join("configured/python.exe");
        let env_py = stage.0.join("env/python.exe");
        let app_data = stage.0.join("app-data");
        let managed_tools_py = app_data.join("tools/ltx-worker-venv/Scripts/python.exe");
        let managed_alt_py = app_data.join("ltx-worker/Scripts/python.exe");
        let local_app_data = stage.0.join("local-app-data");
        let studio_managed_py =
            local_app_data.join("Nirmal Studio/tools/ltx-worker-venv/Scripts/python.exe");
        let kukkiri_root = stage.0.join("kukkiri");
        let kukkiri_models = kukkiri_root.join("models");
        let parent_py = kukkiri_root.join("python.exe");
        let sibling_py = kukkiri_models.join("python.exe");
        let local_kukkiri_py = local_app_data.join("Kukkiri/python.exe");
        let standard_py = stage.0.join("standard-kukkiri/python.exe");

        for file in [
            &configured_py,
            &env_py,
            &managed_tools_py,
            &managed_alt_py,
            &studio_managed_py,
            &parent_py,
            &sibling_py,
            &local_kukkiri_py,
            &standard_py,
        ] {
            fs::create_dir_all(file.parent().expect("python parent"))
                .expect("create python parent");
            fs::write(file, b"python fixture").expect("write python fixture");
        }

        let roots = vec![kukkiri_models.clone()];
        let standard = [standard_py.clone()];

        // 1. Explicit configured path always wins (packaged and dev).
        assert_eq!(
            discover_ltx_worker_python_with_env(
                Some(&configured_py),
                Some(&app_data),
                &roots,
                true,
                Some(env_py.as_os_str()),
                Some(local_app_data.as_os_str()),
                &standard,
            ),
            Some(configured_py.clone())
        );

        // 2. Dev mode honors NIRMAL_LTX_WORKER_PYTHON over managed/weights/standard.
        assert_eq!(
            discover_ltx_worker_python_with_env(
                None,
                Some(&app_data),
                &roots,
                false,
                Some(env_py.as_os_str()),
                Some(local_app_data.as_os_str()),
                &standard,
            ),
            Some(env_py.clone())
        );

        // 2b. Packaged mode ignores NIRMAL_LTX_WORKER_PYTHON and picks managed venv.
        assert_eq!(
            discover_ltx_worker_python_with_env(
                None,
                Some(&app_data),
                &roots,
                true,
                Some(env_py.as_os_str()),
                Some(local_app_data.as_os_str()),
                &standard,
            ),
            Some(managed_tools_py.clone())
        );

        // 3. Removing tools/ltx-worker-venv falls back to ltx-worker/Scripts/python.exe.
        fs::remove_file(&managed_tools_py).expect("remove tools managed python");
        assert_eq!(
            discover_ltx_worker_python_with_env(
                None,
                Some(&app_data),
                &roots,
                true,
                None,
                Some(local_app_data.as_os_str()),
                &standard,
            ),
            Some(managed_alt_py.clone())
        );

        // 3b. Removing app_data managed venv falls back to %LOCALAPPDATA%\Nirmal Studio\tools\ltx-worker-venv.
        fs::remove_file(&managed_alt_py).expect("remove alt managed python");
        assert_eq!(
            discover_ltx_worker_python_with_env(
                None,
                Some(&app_data),
                &roots,
                true,
                None,
                Some(local_app_data.as_os_str()),
                &standard,
            ),
            Some(studio_managed_py.clone())
        );

        // 4. Removing managed venvs falls back to weight root sibling, then parent (<root>/../python.exe).
        fs::remove_file(&studio_managed_py).expect("remove studio managed python");
        assert_eq!(
            discover_ltx_worker_python_with_env(
                None,
                Some(&app_data),
                &roots,
                true,
                None,
                Some(local_app_data.as_os_str()),
                &standard,
            ),
            Some(sibling_py.clone())
        );
        fs::remove_file(&sibling_py).expect("remove sibling python");
        assert_eq!(
            discover_ltx_worker_python_with_env(
                None,
                Some(&app_data),
                &roots,
                true,
                None,
                Some(local_app_data.as_os_str()),
                &standard,
            ),
            Some(parent_py.clone())
        );

        // 5. Removing weight root pythons falls back to %LOCALAPPDATA%\Kukkiri\python.exe, then standard candidate.
        fs::remove_file(&parent_py).expect("remove parent python");
        assert_eq!(
            discover_ltx_worker_python_with_env(
                None,
                Some(&app_data),
                &roots,
                true,
                None,
                Some(local_app_data.as_os_str()),
                &standard,
            ),
            Some(local_kukkiri_py.clone())
        );
        fs::remove_file(&local_kukkiri_py).expect("remove local kukkiri python");
        assert_eq!(
            discover_ltx_worker_python_with_env(
                None,
                Some(&app_data),
                &roots,
                true,
                None,
                Some(local_app_data.as_os_str()),
                &standard,
            ),
            Some(standard_py.clone())
        );

        // 6. Relative path or directory (non-file) is ignored; returns None when nothing valid exists.
        fs::remove_file(&standard_py).expect("remove standard python");
        let dir_not_file = stage.0.join("dir-named-python.exe");
        fs::create_dir_all(&dir_not_file).expect("create directory");
        assert_eq!(
            discover_ltx_worker_python_with_env(
                Some(std::path::Path::new(r"relative\python.exe")),
                Some(&app_data),
                &roots,
                false,
                Some(dir_not_file.as_os_str()),
                Some(local_app_data.as_os_str()),
                &[],
            ),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn discover_ltx_worker_python_rejects_reparse_point_candidate() {
        let stage = TestStage::new();
        let real_dir = stage.0.join("real-kukkiri");
        fs::create_dir_all(&real_dir).expect("create real dir");
        fs::write(real_dir.join("python.exe"), b"python fixture").expect("write real python");

        let junction = stage.0.join("junction-kukkiri");
        let linked = Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(&junction)
            .arg(&real_dir)
            .status()
            .expect("run mklink");
        assert!(linked.success(), "junction fixture");

        let result = discover_ltx_worker_python_with_env(
            Some(&junction.join("python.exe")),
            None,
            &[],
            true,
            None,
            None,
            &[],
        );
        let _ = fs::remove_dir(&junction);
        assert_eq!(result, None, "must reject reparse-point Python candidate");
    }

    #[test]
    fn runtime_config_snapshot_serializes_active_ltx_worker_python() {
        let runtime = CoreRuntime::new_pending(None, None, None);
        let initial = runtime.runtime_config_snapshot();
        assert_eq!(initial.active_ltx_worker_python, None);
        let initial_json = serde_json::to_value(&initial).expect("serialize initial snapshot");
        assert!(initial_json.get("activeLtxWorkerPython").is_some());
        assert!(initial_json["activeLtxWorkerPython"].is_null());
        assert!(initial_json.get("activePythonExecutable").is_some());
        assert!(initial_json.get("activeWeightsRoots").is_some());
        assert!(initial_json.get("config").is_some());

        let child = {
            let exe = std::env::current_exe().expect("test executable");
            Command::new(exe)
                .args(["--exact", "core_runtime::tests::timeout_child_process"])
                .env("NIRMAL_TIMEOUT_CHILD", "1")
                .spawn()
                .expect("spawn dummy child")
        };
        let ltx_path = PathBuf::from(r"F:\kukkiri\python.exe");
        let location = RuntimeLocation {
            python: PathBuf::from(r"C:\python\python.exe"),
            working_dir: std::env::temp_dir(),
            packaged: true,
            python_path: None,
            weights_roots: vec![r"F:\nirmal installed models".to_owned()],
            ltx_worker_python: Some(ltx_path.clone()),
        };
        let session = CoreSession {
            child,
            port: 45680,
            token: "snapshot-test".to_owned(),
            processing_workers_ready: Some(true),
            active_gpu_rung: Some("RUNG_1".to_owned()),
            #[cfg(windows)]
            job: None,
        };
        runtime.install_session(0, Ok((session, location)), None);
        let snapshot = runtime.runtime_config_snapshot();
        assert_eq!(
            snapshot.active_ltx_worker_python.as_deref(),
            Some(r"F:\kukkiri\python.exe")
        );
        let json = serde_json::to_value(&snapshot).expect("serialize snapshot");
        assert_eq!(
            json.get("activeLtxWorkerPython").and_then(|v| v.as_str()),
            Some(r"F:\kukkiri\python.exe")
        );
        assert_eq!(
            json.get("activePythonExecutable").and_then(|v| v.as_str()),
            Some(r"C:\python\python.exe")
        );
        assert_eq!(
            json.get("activeWeightsRoots"),
            Some(&serde_json::json!([r"F:\nirmal installed models"]))
        );
        runtime.force_stop_session();
    }

    #[test]
    fn install_session_emits_ready_only_for_winning_generation_after_commit() {
        let runtime = CoreRuntime::new_pending(None, None, None);
        let initial_phase = runtime.startup_milestone().phase;
        assert_eq!(initial_phase, "checking_rtx_driver");

        // Bump generation so generation 0 is stale.
        {
            let mut inner = runtime.inner.lock().expect("lock inner");
            inner.generation = 1;
        }
        let dummy_child = {
            let exe = std::env::current_exe().expect("test executable");
            Command::new(exe)
                .args(["--exact", "core_runtime::tests::timeout_child_process"])
                .spawn()
                .expect("spawn dummy child")
        };
        let stale_location = RuntimeLocation {
            python: PathBuf::from("python.exe"),
            working_dir: std::env::temp_dir(),
            packaged: false,
            python_path: None,
            weights_roots: Vec::new(),
            ltx_worker_python: None,
        };
        let stale_session = CoreSession {
            child: dummy_child,
            port: 12345,
            token: "stale".to_owned(),
            processing_workers_ready: Some(true),
            active_gpu_rung: Some("RUNG_1".to_owned()),
            #[cfg(windows)]
            job: None,
        };
        runtime.install_session(0, Ok((stale_session, stale_location)), None);
        assert_eq!(runtime.startup_milestone().phase, "checking_rtx_driver");
        assert!(!runtime.connection().connected);

        // Winning generation emits ready only after committing inner.session.
        let winning_child = {
            let exe = std::env::current_exe().expect("test executable");
            Command::new(exe)
                .args(["--exact", "core_runtime::tests::timeout_child_process"])
                .env("NIRMAL_TIMEOUT_CHILD", "1")
                .spawn()
                .expect("spawn winning child")
        };
        let winning_location = RuntimeLocation {
            python: PathBuf::from("python.exe"),
            working_dir: std::env::temp_dir(),
            packaged: false,
            python_path: None,
            weights_roots: Vec::new(),
            ltx_worker_python: None,
        };
        let winning_session = CoreSession {
            child: winning_child,
            port: 12346,
            token: "winner".to_owned(),
            processing_workers_ready: Some(true),
            active_gpu_rung: Some("RUNG_1".to_owned()),
            #[cfg(windows)]
            job: None,
        };
        runtime.install_session(1, Ok((winning_session, winning_location)), None);
        let milestone = runtime.startup_milestone();
        assert_eq!(milestone.phase, "ready");
        assert!(milestone.service_ready);
        assert_eq!(milestone.processing_workers_ready, Some(true));
        assert!(runtime.connection().connected);
        runtime.force_stop_session();
    }

    #[test]
    fn connection_does_not_block_while_a_restart_builds_a_session() {
        use std::sync::mpsc;
        use std::time::Duration;

        // new_pending starts no session, so the assertion below does not depend on
        // whether NIRMAL_CORE_PYTHON or a local venv is available on this machine.
        let runtime = std::sync::Arc::new(CoreRuntime::new_pending(None, None, None));
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let restarting = std::sync::Arc::clone(&runtime);
        let restart = std::thread::spawn(move || {
            restarting.restart_with_builder(UserRuntimeConfig::default(), move |_control| {
                entered_tx.send(()).expect("signal that the build started");
                release_rx
                    .recv()
                    .expect("wait until the test releases the build");
                Err("test build finished without a session".to_owned())
            })
        });
        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the restart build should start");

        // While the build is parked, status polling must still answer promptly.
        let polling = std::sync::Arc::clone(&runtime);
        let (connection_tx, connection_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = connection_tx.send(polling.connection());
        });
        let connection = connection_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("connection() must not block while a restart is building");
        assert!(!connection.connected);

        release_tx.send(()).expect("release the parked build");
        restart
            .join()
            .expect("restart thread should not panic")
            .expect("restart should return the current connection");
    }

    // Run the compiled test executable with a system-only PATH, redirected
    // LOCALAPPDATA and the staged nirmal-core-runtime under NIRMAL_TEST_ROOT.
    #[cfg(windows)]
    #[test]
    #[ignore = "downloads the Windows Python, FFmpeg, CUDA and LTX runtimes"]
    fn packaged_first_launch_without_developer_tools() {
        use crate::bootstrap::{BootstrapManager, BootstrapPaths};
        let root = PathBuf::from(std::env::var_os("NIRMAL_TEST_ROOT").expect("test root"));
        assert!(root.is_absolute());
        assert!(root
            .join("nirmal-core-runtime/stage-manifest.json")
            .is_file());
        assert_eq!(
            std::env::var_os("LOCALAPPDATA").unwrap(),
            root.join("local")
        );
        let paths = BootstrapPaths::default();
        assert!(!paths.tools_dir.exists());
        for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap()) {
            for tool in ["uv.exe", "git.exe", "python.exe"] {
                assert!(!dir.join(tool).exists(), "unexpected {tool} in PATH");
            }
        }
        let app_data = root.join("studio");
        let runtime = CoreRuntime::start(Some(root), Some(app_data.clone()));
        let connection = runtime.connection();
        assert!(connection.connected, "{}", connection.status_message);
        assert!(paths.uv_executable.is_file());
        let python = runtime
            .runtime_config_snapshot()
            .active_python_executable
            .unwrap();
        let venv = PathBuf::from(python);
        let config =
            fs::read_to_string(venv.ancestors().nth(2).unwrap().join("pyvenv.cfg")).unwrap();
        assert!(
            config.contains("uv-python"),
            "unexpected interpreter: {config}"
        );
        let installer = BootstrapManager::with_paths(
            paths.with_runtime_config_file(app_data.join("runtime_config.json")),
        );
        for component in ["all", "ltx_worker"] {
            let status = installer
                .install(&runtime, component, Some("cuda"))
                .unwrap_or_else(|error| {
                    for entry in runtime.get_log_tail(None, Some(12)).entries {
                        eprintln!("{}", entry.line);
                    }
                    panic!("{component}: {error}");
                });
            assert!(status.ready_for_processing);
            assert!(runtime.connection().connected);
            eprintln!("{component}: {:?}", runtime.runtime_config_snapshot());
        }
        assert!(installer
            .status()
            .components
            .iter()
            .all(|item| item.installed));
    }

    #[test]
    fn timed_subprocess_returns_after_its_deadline() {
        let exe = std::env::current_exe().expect("test executable path");
        let mut command = Command::new(exe);
        command.args([
            "--exact",
            "core_runtime::tests::timeout_child_process",
            "--nocapture",
        ]);
        command.env("NIRMAL_TIMEOUT_CHILD", "1");
        let result = run_command_with_timeout(&mut command, Duration::from_millis(100))
            .expect("timeout subprocess launches");
        assert!(result.timed_out);
        assert!(!result.status.success());
    }

    #[test]
    fn timeout_child_process() {
        if std::env::var_os("NIRMAL_TIMEOUT_CHILD").is_some() {
            thread::sleep(Duration::from_secs(5));
        }
    }

    #[cfg(windows)]
    #[test]
    fn timed_subprocess_kills_grandchild_process_tree_on_timeout() {
        let marker_dir = TestStage::new();
        fs::create_dir_all(&marker_dir.0).expect("create marker dir");
        let pid_file = marker_dir.0.join("grandchild.pid");
        let exe = std::env::current_exe().expect("test executable path");
        let mut command = Command::new(exe);
        command.args([
            "--exact",
            "core_runtime::tests::grandchild_spawner_child_process",
            "--nocapture",
        ]);
        command.env("NIRMAL_SPAWN_GRANDCHILD_CHILD", "1");
        command.env("NIRMAL_GRANDCHILD_PID_FILE", &pid_file);

        let started = std::time::Instant::now();
        let result = run_command_with_timeout(&mut command, Duration::from_millis(1500))
            .expect("grandchild spawner launches");
        let elapsed = started.elapsed();

        let grandchild_pid = fs::read_to_string(&pid_file)
            .expect("grandchild PID marker should be written before timeout")
            .trim()
            .parse::<u32>()
            .expect("grandchild PID marker should be a valid u32");
        let _guard = GrandchildCleanupGuard(grandchild_pid);

        assert!(result.timed_out, "expected child tree to hit timeout");
        assert!(!result.status.success());
        assert!(
            elapsed < Duration::from_secs(10),
            "pipe-holding grandchild stalled timeout return for {elapsed:?}"
        );
        assert!(
            wait_for_process_exit(grandchild_pid, Duration::from_secs(2)),
            "grandchild process {grandchild_pid} survived parent job termination"
        );
    }

    #[cfg(windows)]
    #[test]
    fn grandchild_spawner_child_process() {
        if std::env::var_os("NIRMAL_SPAWN_GRANDCHILD_CHILD").is_none() {
            return;
        }
        let pid_file = std::env::var_os("NIRMAL_GRANDCHILD_PID_FILE")
            .expect("grandchild PID marker env var is set");
        let exe = std::env::current_exe().expect("test executable path");
        let mut grandchild = Command::new(exe)
            .args([
                "--exact",
                "core_runtime::tests::grandchild_keeper_process",
                "--nocapture",
            ])
            .env("NIRMAL_GRANDCHILD_KEEPER", "1")
            .env("NIRMAL_GRANDCHILD_PID_FILE", pid_file)
            .stdout(std::process::Stdio::inherit())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .expect("grandchild process spawns");
        let _ = grandchild.wait();
    }

    #[cfg(windows)]
    #[test]
    fn grandchild_keeper_process() {
        if std::env::var_os("NIRMAL_GRANDCHILD_KEEPER").is_none() {
            return;
        }
        let pid_file = std::env::var_os("NIRMAL_GRANDCHILD_PID_FILE")
            .expect("grandchild PID marker env var is set");
        let pid_path = PathBuf::from(pid_file);
        fs::write(&pid_path, std::process::id().to_string()).expect("write grandchild PID");
        thread::sleep(Duration::from_secs(30));
    }

    #[cfg(windows)]
    struct GrandchildCleanupGuard(u32);

    #[cfg(windows)]
    impl Drop for GrandchildCleanupGuard {
        fn drop(&mut self) {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Threading::{
                OpenProcess, TerminateProcess, PROCESS_TERMINATE,
            };

            // SAFETY: best-effort cleanup if an assertion fails before job termination.
            let handle = unsafe { OpenProcess(PROCESS_TERMINATE, 0, self.0) };
            if !handle.is_null() {
                unsafe {
                    TerminateProcess(handle, 1);
                    CloseHandle(handle);
                }
            }
        }
    }

    #[cfg(windows)]
    fn wait_for_process_exit(pid: u32, timeout: Duration) -> bool {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, WaitForSingleObject,
            PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
        };

        const STILL_ACTIVE: u32 = 259;
        const WAIT_OBJECT_0: u32 = 0;

        // SAFETY: querying existence and exit status of the grandchild PID we recorded.
        let handle = unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                0,
                pid,
            )
        };
        if handle.is_null() {
            return true;
        }
        let mut exit_code = STILL_ACTIVE;
        let queried = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
        let exited = if queried != 0 && exit_code != STILL_ACTIVE {
            true
        } else {
            let wait_ms = timeout.as_millis().min(u32::MAX as u128) as u32;
            unsafe { WaitForSingleObject(handle, wait_ms) == WAIT_OBJECT_0 }
        };
        unsafe { CloseHandle(handle) };
        exited
    }

    struct TestStage(PathBuf);

    impl TestStage {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "nirmal-packaged-payload-test-{}",
                uuid::Uuid::new_v4()
            ));
            Self(path)
        }
    }

    impl Drop for TestStage {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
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

    #[test]
    fn redacts_session_token_bearer_hf_and_nirmal_ready_token() {
        let session_token = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

        // Active session token anywhere in line
        let line = format!("debug token={session_token} end");
        assert_eq!(
            redact_secrets(&line, session_token),
            "debug token=[REDACTED] end"
        );

        // Bearer token (case-insensitive)
        assert_eq!(
            redact_secrets(
                "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc-123_def",
                session_token
            ),
            "Authorization: Bearer [REDACTED]"
        );
        assert_eq!(
            redact_secrets("header bearer tok_999!", session_token),
            "header bearer [REDACTED]!"
        );
        // Should not mangle already-redacted values or words ending in bearer
        assert_eq!(
            redact_secrets("Authorization: Bearer [REDACTED]", session_token),
            "Authorization: Bearer [REDACTED]"
        );
        assert_eq!(
            redact_secrets("torchbearer notes", session_token),
            "torchbearer notes"
        );

        // Hugging Face token pattern (without touching Python identifiers like hf_hub_download)
        assert_eq!(
            redact_secrets("using key hf_AbCdEf1234567890 in env", session_token),
            "using key [REDACTED] in env"
        );
        assert_eq!(
            redact_secrets("from huggingface_hub import hf_hub_download", session_token),
            "from huggingface_hub import hf_hub_download"
        );

        // NIRMAL_READY JSON token field redaction
        let ready_line = r#"NIRMAL_READY {"type":"nirmal.server.ready","protocol_version":1,"session_id":"abc","port":1234,"token":"super-secret-value"}"#;
        let redacted_ready = redact_secrets(ready_line, session_token);
        assert!(redacted_ready.starts_with("NIRMAL_READY "));
        assert!(!redacted_ready.contains("super-secret-value"));
        let parsed: serde_json::Value =
            serde_json::from_str(redacted_ready.strip_prefix("NIRMAL_READY ").unwrap())
                .expect("redacted NIRMAL_READY remains valid JSON");
        assert_eq!(
            parsed.get("token").and_then(|v| v.as_str()),
            Some("[REDACTED]")
        );
        assert_eq!(parsed.get("port").and_then(|v| v.as_u64()), Some(1234));

        // Malformed NIRMAL_READY still redacts "token": "..."
        let malformed_ready = r#"NIRMAL_READY {"port":1234, "token" : "secret\"part", broken"#;
        let redacted_malformed = redact_secrets(malformed_ready, session_token);
        assert!(!redacted_malformed.contains("secret"));
        assert!(redacted_malformed.contains(r#""token" : "[REDACTED]""#));
    }

    #[test]
    fn redacts_bootstrap_progress_lines_before_ui_emission() {
        let line = "Downloading with Bearer eyJhbGciOiJIUzI1NiJ9 and token hf_AbCdEf1234567890";
        let redacted = redact_log_text(line);
        assert_eq!(
            redacted,
            "Downloading with Bearer [REDACTED] and token [REDACTED]"
        );
        assert!(!redacted.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(!redacted.contains("hf_AbCdEf1234567890"));
    }

    #[test]
    fn classifies_syntax_errors_tracebacks_errors_warnings_and_info() {
        let mut in_traceback = false;

        assert_eq!(
            classify_log_line(
                "stderr",
                "Traceback (most recent call last):",
                &mut in_traceback
            ),
            ("info", false)
        );
        assert!(in_traceback);

        assert_eq!(
            classify_log_line(
                "stderr",
                "  File \"server.py\", line 42, in <module>",
                &mut in_traceback
            ),
            ("info", false)
        );
        assert!(in_traceback);

        assert_eq!(
            classify_log_line("stderr", "    def oops(:", &mut in_traceback),
            ("info", false)
        );
        assert!(in_traceback);

        assert_eq!(
            classify_log_line("stderr", "SyntaxError: invalid syntax", &mut in_traceback),
            ("error", true)
        );
        assert!(!in_traceback);

        // Outside traceback, stderr File " line is plain info
        assert_eq!(
            classify_log_line("stderr", "  File \"notes.txt\"", &mut in_traceback),
            ("info", false)
        );

        assert_eq!(
            classify_log_line(
                "stderr",
                "IndentationError: unexpected indent",
                &mut in_traceback
            ),
            ("error", true)
        );
        assert_eq!(
            classify_log_line(
                "stderr",
                "TabError: inconsistent use of tabs and spaces",
                &mut in_traceback
            ),
            ("error", true)
        );
        assert_eq!(
            classify_log_line(
                "stderr",
                "ModuleNotFoundError: No module named 'foo'",
                &mut in_traceback
            ),
            ("error", false)
        );
        assert_eq!(
            classify_log_line(
                "stderr",
                "ImportError: cannot import name 'bar'",
                &mut in_traceback
            ),
            ("error", false)
        );
        assert_eq!(
            classify_log_line("stderr", "RuntimeError: boom", &mut in_traceback),
            ("error", false)
        );
        assert_eq!(
            classify_log_line("stdout", "ERROR failed to load", &mut in_traceback),
            ("error", false)
        );
        assert_eq!(
            classify_log_line("stdout", "CRITICAL out of memory", &mut in_traceback),
            ("error", false)
        );
        assert_eq!(
            classify_log_line("stderr", "WARNING slow fallback", &mut in_traceback),
            ("warn", false)
        );
        assert_eq!(
            classify_log_line("stdout", "[WARN] retrying", &mut in_traceback),
            ("warn", false)
        );
        assert_eq!(
            classify_log_line("stdout", "server listening", &mut in_traceback),
            ("info", false)
        );
    }

    #[test]
    fn startup_config_prunes_missing_weights_roots_without_dropping_valid_fields() {
        let stage = TestStage::new();
        let app_data = stage.0.join("app-data");
        let valid_models = stage.0.join("models-ok");
        let missing_models = stage.0.join("models-missing");
        let ltx_python = stage.0.join("python.exe");
        fs::create_dir_all(&valid_models).expect("create valid models dir");
        fs::write(&ltx_python, b"stub").expect("create ltx python stub");
        let config = UserRuntimeConfig {
            python_executable: None,
            weights_roots: vec![
                valid_models.to_string_lossy().into_owned(),
                missing_models.to_string_lossy().into_owned(),
            ],
            ltx_worker_python: Some(ltx_python.to_string_lossy().into_owned()),
        };
        write_runtime_config_file(&app_data, &config).expect("write config");
        let (loaded, warning) = super::load_runtime_config_file_with_warnings(Some(&app_data))
            .expect("startup load should succeed")
            .expect("config should exist");
        assert_eq!(
            loaded.weights_roots,
            vec![valid_models.to_string_lossy().into_owned()]
        );
        assert_eq!(
            loaded.ltx_worker_python.as_deref(),
            Some(ltx_python.to_string_lossy().as_ref())
        );
        assert!(warning.is_some_and(|w| w.contains("models-missing")));
        assert!(validate_user_runtime_config(&config).is_err());
    }

    #[test]
    fn models_path_fallback_decodes_utf16_le_and_be_boms() {
        let sample = "D:\\Models\\測試\r\n";
        let mut le = vec![0xFFu8, 0xFE];
        for unit in sample.encode_utf16() {
            le.extend_from_slice(&unit.to_le_bytes());
        }
        assert_eq!(super::decode_models_path_bytes(&le).as_deref(), Some(sample));

        let mut be = vec![0xFEu8, 0xFF];
        for unit in sample.encode_utf16() {
            be.extend_from_slice(&unit.to_be_bytes());
        }
        assert_eq!(super::decode_models_path_bytes(&be).as_deref(), Some(sample));

        let mut utf8_bom = vec![0xEFu8, 0xBB, 0xBF];
        utf8_bom.extend_from_slice(sample.as_bytes());
        assert_eq!(
            super::decode_models_path_bytes(&utf8_bom).as_deref(),
            Some(sample)
        );
    }

    #[test]
    fn ring_buffer_evicts_oldest_paginates_after_seq_and_preserves_seq_on_clear() {
        let mut buffer = CoreLogBuffer::new(3);
        buffer.push("stdout", "info", "line 1".to_owned(), false);
        buffer.push("stdout", "info", "line 2".to_owned(), false);
        buffer.push("stderr", "warn", "line 3".to_owned(), false);
        buffer.push("stderr", "error", "line 4".to_owned(), true);
        buffer.push("stdout", "info", "line 5".to_owned(), false);

        let all = buffer.tail(None, None);
        assert_eq!(all.next_seq, 6);
        assert_eq!(all.dropped_count, 2);
        let seqs: Vec<u64> = all.entries.iter().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![3, 4, 5]);

        // Initial tail with limit returns the most recent entries
        let latest_two = buffer.tail(None, Some(2));
        let seqs: Vec<u64> = latest_two.entries.iter().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![4, 5]);

        // after_seq pagination returns ascending entries strictly after seq
        let page = buffer.tail(Some(3), Some(1));
        assert_eq!(page.next_seq, 6);
        assert_eq!(page.dropped_count, 2);
        assert_eq!(page.entries.len(), 1);
        assert_eq!(page.entries[0].seq, 4);
        assert!(page.entries[0].is_syntax_error);

        let next_page = buffer.tail(Some(4), Some(10));
        assert_eq!(next_page.entries.len(), 1);
        assert_eq!(next_page.entries[0].seq, 5);

        let empty_page = buffer.tail(Some(5), Some(10));
        assert!(empty_page.entries.is_empty());

        // Clear removes entries, preserves monotonic next_seq
        let after_clear_seq = buffer.clear();
        assert_eq!(after_clear_seq, 6);
        let cleared = buffer.tail(None, None);
        assert!(cleared.entries.is_empty());
        assert_eq!(cleared.next_seq, 6);
        assert_eq!(cleared.dropped_count, 0);

        // Next entry continues from 6
        let entry = buffer.push("system", "info", "after clear".to_owned(), false);
        assert_eq!(entry.seq, 6);
        assert_eq!(buffer.tail(Some(5), Some(10)).next_seq, 7);
    }

    #[test]
    fn lossy_line_reader_handles_invalid_utf8_crlf_and_final_line_without_newline() {
        let input: &[u8] = b"first line\r\nbad \xff\xfe bytes\nlast-no-newline";
        let mut reader = std::io::Cursor::new(input);
        let mut buf = Vec::new();

        assert_eq!(
            read_lossy_line(&mut reader, &mut buf).unwrap(),
            Some("first line".to_owned())
        );
        assert_eq!(
            read_lossy_line(&mut reader, &mut buf).unwrap(),
            Some("bad \u{FFFD}\u{FFFD} bytes".to_owned())
        );
        assert_eq!(
            read_lossy_line(&mut reader, &mut buf).unwrap(),
            Some("last-no-newline".to_owned())
        );
        assert_eq!(read_lossy_line(&mut reader, &mut buf).unwrap(), None);
    }
}
