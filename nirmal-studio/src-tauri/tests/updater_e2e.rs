use nirmal_studio_lib::updater::{
    apply_staged_update, check_for_updates_with_manifest, download_and_stage_update, snooze_update,
    UpdateAsset, UpdateAssets, UpdateManifest, UpdaterContext,
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use uuid::Uuid;
use zip::write::FileOptions;
use zip::ZipWriter;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("nirmal-updater-{label}-{}", Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create test directory");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct LoopbackServer {
    base_url: String,
    routes: Arc<Mutex<HashMap<String, Vec<u8>>>>,
    redirects: Arc<Mutex<HashMap<String, String>>>,
    captured_headers: Arc<Mutex<HashMap<String, HashMap<String, String>>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl LoopbackServer {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
        listener
            .set_nonblocking(true)
            .expect("set listener nonblocking");
        let address = listener.local_addr().expect("read listener address");
        let routes = Arc::new(Mutex::new(HashMap::new()));
        let worker_routes = Arc::clone(&routes);
        let redirects = Arc::new(Mutex::new(HashMap::new()));
        let worker_redirects = Arc::clone(&redirects);
        let captured_headers = Arc::new(Mutex::new(HashMap::new()));
        let worker_headers = Arc::clone(&captured_headers);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let thread = thread::spawn(move || {
            while !worker_stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        serve_one(stream, &worker_routes, &worker_redirects, &worker_headers)
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(3));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            base_url: format!("http://127.0.0.1:{}", address.port()),
            routes,
            redirects,
            captured_headers,
            stop,
            thread: Some(thread),
        }
    }

    fn header(&self, path: &str, name: &str) -> Option<String> {
        self.captured_headers
            .lock()
            .unwrap()
            .get(path)
            .and_then(|map| map.get(&name.to_ascii_lowercase()))
            .cloned()
    }

    fn set(&self, path: &str, body: Vec<u8>) {
        self.routes.lock().unwrap().insert(path.to_owned(), body);
    }

    fn redirect(&self, path: &str, location: &str) {
        self.redirects
            .lock()
            .unwrap()
            .insert(path.to_owned(), location.to_owned());
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base_url)
    }
}

impl Drop for LoopbackServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.base_url.trim_start_matches("http://"));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn serve_one(
    mut stream: TcpStream,
    routes: &Arc<Mutex<HashMap<String, Vec<u8>>>>,
    redirects: &Arc<Mutex<HashMap<String, String>>>,
    captured_headers: &Arc<Mutex<HashMap<String, HashMap<String, String>>>>,
) {
    // Windows hands accepted sockets the listener's non-blocking mode; block until the request arrives.
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut request = Vec::new();
    let mut byte = [0u8; 1];
    while request.len() < 16 * 1024 {
        match stream.read(&mut byte) {
            Ok(0) | Err(_) => return,
            Ok(_) => {
                request.push(byte[0]);
                if request.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
        }
    }
    let request_text = String::from_utf8_lossy(&request).into_owned();
    let mut lines = request_text.lines();
    let first_line = lines.next().unwrap_or_default().to_owned();
    let path = first_line.split_whitespace().nth(1).unwrap_or("/");
    let mut headers_map = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers_map.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }
    captured_headers
        .lock()
        .unwrap()
        .insert(path.to_owned(), headers_map);
    if let Some(location) = redirects.lock().unwrap().get(path).cloned() {
        let header = format!(
            "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(header.as_bytes());
        let _ = stream.flush();
        return;
    }
    let body = routes.lock().unwrap().get(path).cloned();
    let (status, body) = body.map_or(("404 Not Found", b"not found".to_vec()), |body| {
        ("200 OK", body)
    });
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/octet-stream\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(&body);
    let _ = stream.flush();
}

fn context(temp: &TempDir, current_version: &str) -> UpdaterContext {
    UpdaterContext {
        state_path: temp.path().join("appdata/update_state.json"),
        staging_dir: temp.path().join("local/updates"),
        manifest_url: "https://updates.invalid/manifest.json".to_owned(),
        current_version: current_version.to_owned(),
    }
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn manifest(version: &str, asset_url: &str, payload: &[u8]) -> Vec<u8> {
    serde_json::to_vec(&UpdateManifest {
        schema_version: 1,
        version: version.to_owned(),
        published_at: "2027-01-01T00:00:00Z".to_owned(),
        release_notes: format!("Release {version}"),
        min_supported_version: "1.0.0".to_owned(),
        assets: UpdateAssets {
            portable_zip: Some(UpdateAsset {
                url: asset_url.to_owned(),
                sha256: sha256(payload),
                size_bytes: payload.len() as u64,
            }),
            nsis_exe: None,
        },
    })
    .unwrap()
}

fn zip_payload(files: &[(&str, &[u8])]) -> Vec<u8> {
    let cursor = std::io::Cursor::new(Vec::new());
    let mut zip = ZipWriter::new(cursor);
    for (path, bytes) in files {
        zip.start_file(
            *path,
            FileOptions::default().compression_method(zip::CompressionMethod::Deflated),
        )
        .expect("start zip file");
        zip.write_all(bytes).expect("write zip entry");
    }
    zip.finish().expect("finish zip").into_inner()
}

fn set_symlink_mode(mut bytes: Vec<u8>) -> Vec<u8> {
    let signature = b"PK\x01\x02";
    let index = bytes
        .windows(signature.len())
        .position(|window| window == signature)
        .expect("central directory entry");
    let external_attributes = index + 38;
    bytes[external_attributes..external_attributes + 4]
        .copy_from_slice(&0xA000_0000u32.to_le_bytes());
    bytes
}

fn set_windows_reparse_attribute(mut bytes: Vec<u8>) -> Vec<u8> {
    let signature = b"PK\x01\x02";
    let index = bytes
        .windows(signature.len())
        .position(|window| window == signature)
        .expect("central directory entry");
    let external_attributes = index + 38;
    let attributes = u32::from_le_bytes(
        bytes[external_attributes..external_attributes + 4]
            .try_into()
            .unwrap(),
    );
    bytes[external_attributes..external_attributes + 4]
        .copy_from_slice(&(attributes | 0x0000_0400).to_le_bytes());
    bytes
}

fn stage_manifest_bytes(uv_lock: &[u8], core_files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut entries: Vec<_> = core_files
        .iter()
        .map(|(path, bytes)| (*path, sha256(bytes)))
        .collect();
    entries.sort_by(|(left, _), (right, _)| left.encode_utf16().cmp(right.encode_utf16()));
    let mut hasher = Sha256::new();
    for (path, digest) in entries {
        hasher.update(digest.as_bytes());
        hasher.update(b"  ");
        hasher.update(path.as_bytes());
        hasher.update(b"\n");
    }
    serde_json::to_vec(&serde_json::json!({
        "uv_lock_sha256": sha256(uv_lock),
        "core_payload_sha256": hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
    }))
    .unwrap()
}

fn install_manifest(server: &LoopbackServer, route: &str, version: &str, payload: &[u8]) {
    server.set("/payload.zip", payload.to_vec());
    server.set(
        route,
        manifest(version, &server.url("/payload.zip"), payload),
    );
}

#[test]
fn semver_update_available_equal_and_downgrade_blocked() {
    let temp = TempDir::new("semver");
    let server = LoopbackServer::new();
    let payload = b"zip marker";
    install_manifest(&server, "/new.json", "1.4.0", payload);
    install_manifest(&server, "/same.json", "1.3.1", payload);
    install_manifest(&server, "/old.json", "1.2.9", payload);
    let ctx = context(&temp, "1.3.1");

    let available = check_for_updates_with_manifest(&ctx, false, Some(&server.url("/new.json")));
    assert_eq!(
        server.header("/new.json", "cache-control").as_deref(),
        Some("no-cache")
    );
    assert_eq!(
        server.header("/new.json", "pragma").as_deref(),
        Some("no-cache")
    );
    let equal = check_for_updates_with_manifest(&ctx, false, Some(&server.url("/same.json")));
    let downgrade = check_for_updates_with_manifest(&ctx, false, Some(&server.url("/old.json")));
    assert_eq!(available.status, "update_available");
    assert!(available.should_notify);
    assert_eq!(equal.status, "up_to_date");
    assert!(!equal.should_notify);
    assert_eq!(downgrade.status, "up_to_date");
    assert!(!downgrade.should_notify);
}

#[test]
fn later_snooze_persists_and_newer_or_manual_update_notifies() {
    let temp = TempDir::new("snooze");
    let server = LoopbackServer::new();
    let payload = b"zip marker";
    install_manifest(&server, "/manifest.json", "1.4.0", payload);
    let ctx = context(&temp, "1.3.1");
    assert!(
        check_for_updates_with_manifest(&ctx, false, Some(&server.url("/manifest.json")))
            .should_notify
    );
    snooze_update(&ctx, "1.4.0".to_owned(), 24).expect("persist snooze");

    let restarted = context(&temp, "1.3.1");
    let hidden =
        check_for_updates_with_manifest(&restarted, false, Some(&server.url("/manifest.json")));
    let manual =
        check_for_updates_with_manifest(&restarted, true, Some(&server.url("/manifest.json")));
    assert_eq!(hidden.status, "update_available");
    assert!(!hidden.should_notify);
    assert!(manual.should_notify);

    install_manifest(&server, "/manifest.json", "1.4.1", payload);
    let newer =
        check_for_updates_with_manifest(&restarted, false, Some(&server.url("/manifest.json")));
    assert!(newer.should_notify);
}

#[test]
fn rejects_non_loopback_http_urls() {
    let temp = TempDir::new("url-policy");
    let result = check_for_updates_with_manifest(
        &context(&temp, "1.3.1"),
        false,
        Some("http://updates.example.com/manifest.json"),
    );
    assert_eq!(result.status, "error");
    assert_eq!(result.error.unwrap().code, "insecure_url");
}

#[test]
fn rejects_tampered_archive_and_removes_partial_download() {
    let temp = TempDir::new("tamper");
    let server = LoopbackServer::new();
    let payload = zip_payload(&[("nirmal-studio.exe", b"v1.4.0")]);
    let mut tampered = payload.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    server.set(
        "/manifest.json",
        manifest("1.4.0", &server.url("/payload.zip"), &payload),
    );
    server.set("/payload.zip", tampered);
    let ctx = context(&temp, "1.3.1");
    let error =
        download_and_stage_update(&ctx, Some(&server.url("/manifest.json")), |_| {}).unwrap_err();
    assert_eq!(error.code, "sha256_mismatch");
    let tmp = ctx.staging_dir.join("1.4.0/payload.zip.tmp");
    assert!(
        !tmp.exists(),
        "partial ZIP must be deleted after SHA-256 mismatch"
    );
}

#[test]
fn rejects_zip_slip_and_symlink_entries() {
    let temp = TempDir::new("zip-security");
    let server = LoopbackServer::new();
    let slip = zip_payload(&[("../evil.txt", b"escaped")]);
    install_manifest(&server, "/slip.json", "1.4.0", &slip);
    let ctx = context(&temp, "1.3.1");
    let slip_error =
        download_and_stage_update(&ctx, Some(&server.url("/slip.json")), |_| {}).unwrap_err();
    assert_eq!(slip_error.code, "unsafe_path");
    assert!(!temp.path().join("evil.txt").exists());

    let symlink = set_symlink_mode(zip_payload(&[("runtime-link", b"target.txt")]));
    install_manifest(&server, "/symlink.json", "1.4.0", &symlink);
    let symlink_error =
        download_and_stage_update(&ctx, Some(&server.url("/symlink.json")), |_| {}).unwrap_err();
    assert_eq!(
        symlink_error.code, "unsafe_zip_entry",
        "symlink ZIP rejection failed: {}",
        symlink_error.message
    );

    let reparse = set_windows_reparse_attribute(zip_payload(&[("runtime-file", b"payload")]));
    install_manifest(&server, "/reparse.json", "1.4.0", &reparse);
    let reparse_error =
        download_and_stage_update(&ctx, Some(&server.url("/reparse.json")), |_| {}).unwrap_err();
    assert_eq!(reparse_error.code, "unsafe_zip_entry");
}

#[test]
fn redirected_full_upgrade_preserves_all_user_data_byte_for_byte() {
    let temp = TempDir::new("installed-upgrade");
    let server = LoopbackServer::new();
    let install = temp.path().join("installed");
    fs::create_dir_all(install.join("nirmal-core-runtime")).unwrap();
    fs::create_dir_all(install.join("models")).unwrap();
    fs::create_dir_all(install.join("weights")).unwrap();
    fs::write(
        install.join("nirmal-studio.exe"),
        b"installed-version=1.3.1",
    )
    .unwrap();
    fs::write(
        install.join("nirmal-core-runtime/stage-manifest.json"),
        b"old-stage-manifest",
    )
    .unwrap();
    let user_files: [(&str, &[u8]); 5] = [
        ("runtime_config.json", b"{\"python_executable\":\"local\"}"),
        ("nirmal.sqlite3", b"sqlite-user-data\0\x01"),
        ("model-hub.json", b"{\"favorite\":\"local-model\"}"),
        ("models/custom-model.bin", b"model weights bytes\0\xff"),
        ("weights/weights.safetensors", b"user-owned weights\0\x02"),
    ];
    for (name, bytes) in user_files {
        let path = install.join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, bytes).unwrap();
    }

    let uv_lock = b"version = 1\n";
    let pyproject = b"[project]\nname='nirmal-core'\n";
    let runtime_worker = b"runtime-version=1.4.0\n";
    let setup_script = b"Write-Output 'ready'\n";
    let core_files: [(&str, &[u8]); 4] = [
        ("nirmal-core/uv.lock", uv_lock),
        ("nirmal-core/pyproject.toml", pyproject),
        ("nirmal-core/nirmal/__init__.py", runtime_worker),
        ("scripts/setup_core.ps1", setup_script),
    ];
    let stage_manifest = stage_manifest_bytes(uv_lock, &core_files);
    let payload = zip_payload(&[
        ("nirmal-studio.exe", b"installed-version=1.4.0"),
        ("nirmal-core-runtime/stage-manifest.json", &stage_manifest),
        ("nirmal-core-runtime/nirmal-core/uv.lock", uv_lock),
        ("nirmal-core-runtime/nirmal-core/pyproject.toml", pyproject),
        (
            "nirmal-core-runtime/nirmal-core/nirmal/__init__.py",
            runtime_worker,
        ),
        ("nirmal-core-runtime/scripts/setup_core.ps1", setup_script),
    ]);
    server.set(
        "/manifest-final.json",
        manifest("1.4.0", &server.url("/asset-redirect"), &payload),
    );
    server.set("/asset-final.zip", payload);
    server.redirect("/manifest.json", "/manifest-final.json");
    server.redirect("/asset-redirect", "/asset-final.zip");
    let ctx = context(&temp, "1.3.1");
    let update_check =
        check_for_updates_with_manifest(&ctx, false, Some(&server.url("/manifest.json")));
    assert!(update_check.should_notify, "{update_check:?}");
    let staged =
        download_and_stage_update(&ctx, Some(&server.url("/manifest.json")), |_| {}).unwrap();
    let result = apply_staged_update(&ctx, &staged, &install, false).unwrap();
    assert!(result.applied);
    assert!(result.requires_restart);
    assert_eq!(result.previous_version, "1.3.1");
    assert_eq!(result.new_version, "1.4.0");
    assert_eq!(
        fs::read(install.join("nirmal-studio.exe")).unwrap(),
        b"installed-version=1.4.0"
    );
    assert_eq!(
        sha256(&fs::read(install.join("nirmal-studio.exe")).unwrap()),
        sha256(b"installed-version=1.4.0")
    );
    assert_eq!(
        fs::read(install.join("nirmal-core-runtime/nirmal-core/nirmal/__init__.py")).unwrap(),
        runtime_worker
    );
    for (name, bytes) in user_files {
        assert_eq!(
            fs::read(install.join(name)).unwrap(),
            bytes,
            "user file changed: {name}"
        );
    }
    let state: serde_json::Value =
        serde_json::from_slice(&fs::read(&ctx.state_path).unwrap()).unwrap();
    assert_eq!(state["lastAppliedVersion"], "1.4.0");
    assert!(!install.join(".update-backup-1.3.1").exists());
}

#[test]
fn update_redirect_rejects_non_https_remote_location() {
    let temp = TempDir::new("unsafe-redirect");
    let server = LoopbackServer::new();
    server.redirect("/manifest.json", "http://updates.example.com/manifest.json");
    let ctx = context(&temp, "1.3.1");

    let result = check_for_updates_with_manifest(&ctx, false, Some(&server.url("/manifest.json")));

    assert_eq!(result.status, "error");
    assert_eq!(result.error.expect("redirect should return an error").code, "insecure_url");
}

#[test]
fn mid_apply_failure_rolls_back_old_files_and_removes_new_files() {
    let temp = TempDir::new("rollback");
    let server = LoopbackServer::new();
    let install = temp.path().join("installed");
    fs::create_dir_all(&install).unwrap();
    fs::write(
        install.join("nirmal-studio.exe"),
        b"installed-version=1.3.1",
    )
    .unwrap();
    fs::create_dir_all(install.join("zz-conflict")).unwrap();
    fs::write(install.join("zz-conflict/user-file.txt"), b"untouched").unwrap();
    let payload = zip_payload(&[
        ("00-new-file.txt", b"new payload"),
        ("nirmal-studio.exe", b"installed-version=1.4.0"),
        ("zz-conflict", b"cannot replace a directory"),
    ]);
    install_manifest(&server, "/manifest.json", "1.4.0", &payload);
    let ctx = context(&temp, "1.3.1");
    let staged =
        download_and_stage_update(&ctx, Some(&server.url("/manifest.json")), |_| {}).unwrap();
    let error = apply_staged_update(&ctx, &staged, &install, false).unwrap_err();
    assert_eq!(error.code, "apply_failed_rolled_back");
    assert_eq!(
        fs::read(install.join("nirmal-studio.exe")).unwrap(),
        b"installed-version=1.3.1"
    );
    assert!(!install.join("00-new-file.txt").exists());
    assert_eq!(
        fs::read(install.join("zz-conflict/user-file.txt")).unwrap(),
        b"untouched"
    );
    assert!(!install.join(".update-backup-1.3.1").exists());
}
