use nirmal_studio_lib::bootstrap::{
    check_bootstrap_status, download_and_extract_archive, validate_download_url, ArchiveProgress,
    ArchiveSelection, BootstrapPaths, BootstrapState,
};
use nirmal_studio_lib::inject_managed_ffmpeg_env;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread::{self, JoinHandle};
use uuid::Uuid;
use zip::write::FileOptions;
use zip::ZipWriter;

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("nirmal-bootstrap-e2e-{}", Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create isolated test directory");
        Self(path)
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn serve_zip(bytes: Vec<u8>) -> (String, JoinHandle<()>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback archive server");
    let address = listener.local_addr().expect("read loopback address");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept archive request");
        let mut request = [0_u8; 4096];
        let mut request_bytes = Vec::new();
        loop {
            let read = stream.read(&mut request).expect("read HTTP request");
            if read == 0 {
                break;
            }
            request_bytes.extend_from_slice(&request[..read]);
            if request_bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/zip\r\n\r\n", bytes.len()).expect("write HTTP response headers");
        stream.write_all(&bytes).expect("write archive response");
        stream.flush().expect("flush archive response");
    });
    (
        format!("http://127.0.0.1:{}/archive.zip", address.port()),
        handle,
    )
}

fn archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let cursor = std::io::Cursor::new(Vec::new());
    let mut writer = ZipWriter::new(cursor);
    let options = FileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    for (name, contents) in entries {
        writer.start_file(*name, options).expect("start ZIP entry");
        writer.write_all(contents).expect("write ZIP entry");
    }
    writer.finish().expect("finish ZIP archive").into_inner()
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn component_installed(paths: &BootstrapPaths, id: &str) -> bool {
    check_bootstrap_status(paths, &BootstrapState::default())
        .components
        .iter()
        .find(|component| component.id == id)
        .expect("component is in status response")
        .installed
}

#[test]
fn ffmpeg_archive_download_hash_extract_and_status_use_the_real_loopback_zip() {
    let temp = TestDirectory::new();
    let paths = BootstrapPaths::under(temp.0.join("tools")).with_search_path_dirs(Vec::new());
    assert!(!component_installed(&paths, "ffmpeg"));

    let bytes = archive(&[
        (
            "ffmpeg-7.1-essentials_build/bin/ffmpeg.exe",
            b"real ffmpeg fixture bytes",
        ),
        (
            "ffmpeg-7.1-essentials_build/bin/ffprobe.exe",
            b"real ffprobe fixture bytes",
        ),
        (
            "ffmpeg-7.1-essentials_build/doc/readme.txt",
            b"not selected",
        ),
    ]);
    let (url, server) = serve_zip(bytes.clone());
    let outputs = download_and_extract_archive(
        &url,
        Some(&sha256(&bytes)),
        &paths.ffmpeg_bin_dir,
        ArchiveSelection::FfmpegTools,
        |_progress: ArchiveProgress| {},
    )
    .expect("download and safely extract FFmpeg ZIP");
    server.join().expect("archive server completed");

    assert_eq!(outputs.len(), 2);
    assert_eq!(
        fs::read(paths.ffmpeg_bin_dir.join("ffmpeg.exe")).unwrap(),
        b"real ffmpeg fixture bytes"
    );
    assert_eq!(
        fs::read(paths.ffmpeg_bin_dir.join("ffprobe.exe")).unwrap(),
        b"real ffprobe fixture bytes"
    );
    assert!(component_installed(&paths, "ffmpeg"));
}

#[test]
fn archive_rejects_tampered_hash_zip_slip_symlinks_and_remote_http() {
    let temp = TestDirectory::new();
    let destination = temp.0.join("tools").join("payload");
    let valid = archive(&[("folder/bin/tool.exe", b"tool")]);
    let (url, server) = serve_zip(valid.clone());
    let bad_hash = "00".repeat(32);
    assert!(download_and_extract_archive(
        &url,
        Some(&bad_hash),
        &destination,
        ArchiveSelection::All,
        |_| {}
    )
    .unwrap_err()
    .contains("SHA-256 mismatch"));
    server.join().expect("archive server completed");

    let zip_slip = archive(&[("../escape.exe", b"escape")]);
    let (url, server) = serve_zip(zip_slip);
    assert!(
        download_and_extract_archive(&url, None, &destination, ArchiveSelection::All, |_| {})
            .unwrap_err()
            .to_ascii_lowercase()
            .contains("unsafe")
    );
    server.join().expect("archive server completed");
    assert!(!temp.0.join("escape.exe").exists());

    let symlink_zip = archive(&[("link.exe", b"target")]);
    let central = symlink_zip
        .windows(4)
        .position(|window| window == b"PK\x01\x02")
        .expect("central directory entry");
    let mut symlink_zip = symlink_zip;
    symlink_zip[central + 38..central + 42].copy_from_slice(&(0o120777_u32 << 16).to_le_bytes());
    let (url, server) = serve_zip(symlink_zip);
    assert!(
        download_and_extract_archive(&url, None, &destination, ArchiveSelection::All, |_| {})
            .unwrap_err()
            .contains("symlink")
    );
    server.join().expect("archive server completed");

    assert!(validate_download_url("http://example.com:8080/archive.zip").is_err());
    assert!(download_and_extract_archive(
        "http://example.com:8080/archive.zip",
        None,
        &destination,
        ArchiveSelection::All,
        |_| {},
    )
    .unwrap_err()
    .contains("HTTPS"));
    assert!(validate_download_url("http://localhost:8080/archive.zip").is_ok());
    assert!(validate_download_url("https://downloads.example.com/archive.zip").is_ok());
}

#[test]
fn archive_download_follows_redirect_before_hashing_the_body() {
    let temp = TestDirectory::new();
    let bytes = archive(&[("uv.exe", b"redirected uv")]);
    let (location, server) = serve_zip(bytes.clone());
    let redirect = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/release", redirect.local_addr().unwrap());
    let redirect_server = thread::spawn(move || {
        let (mut stream, _) = redirect.accept().unwrap();
        let mut request = [0; 4096];
        let _ = stream.read(&mut request).unwrap();
        write!(stream, "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
    });
    let destination = temp.0.join("uv");
    download_and_extract_archive(
        &url,
        Some(&sha256(&bytes)),
        &destination,
        ArchiveSelection::Uv,
        |_| {},
    )
    .unwrap();
    redirect_server.join().unwrap();
    server.join().unwrap();
    assert_eq!(
        fs::read(destination.join("uv.exe")).unwrap(),
        b"redirected uv"
    );
}

#[test]
fn interrupted_venv_creation_does_not_mark_ai_packages_installed() {
    let temp = TestDirectory::new();
    let paths = BootstrapPaths::under(temp.0.join("tools")).with_search_path_dirs(Vec::new());
    for venv in [&paths.runtime_venv_dir, &paths.ltx_worker_venv_dir] {
        fs::create_dir_all(venv.join("Scripts")).unwrap();
        fs::write(venv.join("Scripts/python.exe"), b"partial venv").unwrap();
    }
    assert!(!component_installed(&paths, "ai_stack"));
    assert!(!component_installed(&paths, "ltx_worker"));
}

#[test]
fn uv_archive_download_extracts_uv_exe_into_the_managed_tools_directory() {
    let temp = TestDirectory::new();
    let paths = BootstrapPaths::under(temp.0.join("tools")).with_search_path_dirs(Vec::new());
    let bytes = archive(&[("uv-x86_64-pc-windows-msvc/uv.exe", b"uv fixture bytes")]);
    let (url, server) = serve_zip(bytes.clone());
    let uv_dir = paths.uv_executable.parent().expect("uv parent directory");
    download_and_extract_archive(
        &url,
        Some(&sha256(&bytes)),
        uv_dir,
        ArchiveSelection::Uv,
        |_| {},
    )
    .expect("download and extract uv ZIP");
    server.join().expect("archive server completed");
    assert_eq!(fs::read(&paths.uv_executable).unwrap(), b"uv fixture bytes");
}

#[test]
fn managed_ffmpeg_environment_sets_binary_paths_and_prepends_managed_bin() {
    let temp = TestDirectory::new();
    let ffmpeg_bin = temp.0.join("tools").join("ffmpeg").join("bin");
    fs::create_dir_all(&ffmpeg_bin).expect("create ffmpeg bin directory");
    let mut command = Command::new("python.exe");
    inject_managed_ffmpeg_env(&mut command, &ffmpeg_bin);
    let vars: Vec<_> = command.get_envs().collect();
    let value = |key: &str| {
        vars.iter()
            .find(|(name, _)| name.to_string_lossy().eq_ignore_ascii_case(key))
            .and_then(|(_, value)| *value)
            .expect("environment variable")
            .to_string_lossy()
            .into_owned()
    };
    assert_eq!(
        Path::new(&value("NIRMAL_FFMPEG")),
        ffmpeg_bin.join("ffmpeg.exe")
    );
    assert_eq!(
        Path::new(&value("NIRMAL_FFPROBE")),
        ffmpeg_bin.join("ffprobe.exe")
    );
    let path_entries: Vec<_> =
        std::env::split_paths(std::ffi::OsStr::new(&value("PATH"))).collect();
    assert_eq!(path_entries.first(), Some(&ffmpeg_bin));
}
