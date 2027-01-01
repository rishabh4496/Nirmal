from __future__ import annotations

import hashlib
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest

from nirmal.models import downloader
from nirmal.subtitles import engine
from nirmal.subtitles import download
from nirmal.subtitles.download import CheckpointDownloadResult, DownloadTransportError


class _FakeResponse:
    def __init__(
        self,
        body: bytes,
        *,
        url: str,
        declared_length: int | None,
        on_read=None,
        read_error: Exception | None = None,
    ) -> None:
        self._body = body
        self._offset = 0
        self._url = url
        self._on_read = on_read
        self._read_error = read_error
        self.headers = {} if declared_length is None else {"Content-Length": str(declared_length)}
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        if self._on_read is not None:
            self._on_read()
        if self._read_error is not None and self._offset > 0:
            raise self._read_error
        end = len(self._body) if size < 0 else min(len(self._body), self._offset + size)
        chunk = self._body[self._offset : end]
        self._offset = end
        return chunk

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        self.closed = True


class _FakeServer:
    """Stands in for the HTTPS transport; records every URL it is asked to open."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.urls: list[str] = []
        self.timeouts: list[float] = []
        self.on_open = None
        self.on_read = None
        self.read_error: Exception | None = None
        self.final_url_override: str | None = None
        self.declared_length_offset = 0

    def __call__(self, url: str, timeout: float) -> _FakeResponse:
        self.urls.append(url)
        self.timeouts.append(timeout)
        filename = url.rsplit("/", 1)[1]
        if self.on_open is not None:
            self.on_open(filename)
        body = self.files[filename]
        return _FakeResponse(
            body,
            url=self.final_url_override or url,
            declared_length=len(body) + self.declared_length_offset,
            on_read=self.on_read,
            read_error=self.read_error,
        )


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """Replace the upstream pins with small test bytes; the downloader and validator read them at call time."""
    contents = {
        filename: f"pinned test bytes for {filename}".encode("ascii")
        for filename, _ in engine._PINNED_FILE_SHA256
    }
    monkeypatch.setattr(
        engine,
        "_PINNED_FILE_SHA256",
        tuple((filename, hashlib.sha256(data).hexdigest()) for filename, data in contents.items()),
    )
    _pin_sizes(monkeypatch, {name: len(data) for name, data in contents.items()})
    monkeypatch.setattr(downloader, "_RETRY_DELAYS_SECONDS", (0.0, 0.0, 0.0))
    return contents


def _pin_sizes(monkeypatch: pytest.MonkeyPatch, sizes: dict[str, int]) -> None:
    spec = engine._CHECKPOINT_BY_ID[engine.CHECKPOINT]
    monkeypatch.setitem(
        engine._CHECKPOINT_BY_ID, engine.CHECKPOINT, replace(spec, file_sizes=tuple(sizes.items()))
    )


def _checkpoint_dir(model_root: Path) -> Path:
    return model_root / engine.CHECKPOINT


def _entries(path: Path) -> list[str]:
    return sorted(entry.name for entry in path.iterdir())


def test_pinned_source_matches_engine_pins_and_uses_revision_urls() -> None:
    assert download._pinned_url("model.bin") == (
        "https://huggingface.co/Systran/faster-whisper-small/resolve/"
        "536b0662742c02347bc0e980a01041f333bce120/model.bin"
    )
    pins = dict(engine._PINNED_FILE_SHA256)
    assert set(pins) == {"README.md", "config.json", "model.bin", "tokenizer.json", "vocabulary.txt"}
    assert pins["model.bin"] == engine.MODEL_BIN_SHA256
    assert all(len(digest) == 64 for digest in pins.values())
    assert download._validated_pins() == tuple(engine._PINNED_FILE_SHA256)


def test_importing_download_module_loads_no_network_or_hub_stack() -> None:
    code = (
        "import sys\n"
        "import nirmal.subtitles.download\n"
        "banned = [name for name in ('huggingface_hub', 'urllib.request', 'http.client', "
        "'requests', 'httpx') if name in sys.modules]\n"
        "print(','.join(banned))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert completed.stdout.strip() == ""


def test_https_redirect_handler_refuses_plain_http_targets() -> None:
    opener = download._https_only_opener()
    handler = next(h for h in opener.handlers if type(h).__name__ == "_HttpsOnlyRedirects")
    assert isinstance(handler, urllib.request.HTTPRedirectHandler)

    with pytest.raises(DownloadTransportError, match="non-HTTPS"):
        handler.redirect_request(None, None, 302, "Found", {}, "http://cdn.example.invalid/model.bin?token=secret")


def test_transport_refuses_plain_http_url_before_opening(pinned: dict[str, bytes]) -> None:
    server = _FakeServer(pinned)
    with pytest.raises(download._Failure) as error:
        download._open_response(server, "http://huggingface.co/x/resolve/y/model.bin")
    assert error.value.reason_code == "download_failed"
    assert server.urls == []


@pytest.mark.parametrize(
    "bad_filename",
    ["../escape.bin", "nested/model.bin", "..\\escape.bin", ".gitattributes", "nirmal-revision.txt", "a" * 200],
)
def test_pins_with_traversal_or_unplain_names_fail_before_any_request(
    pinned: dict[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_filename: str,
) -> None:
    monkeypatch.setattr(engine, "_PINNED_FILE_SHA256", ((bad_filename, "0" * 64),))
    server = _FakeServer(pinned)

    result = download.download_checkpoint(tmp_path, opener=server)

    assert result.status == "failed"
    assert result.reason_code == "invalid_pin"
    assert server.urls == []
    assert _entries(tmp_path) == []


def test_malformed_pinned_digest_fails_before_any_request(
    pinned: dict[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_PINNED_FILE_SHA256", (("model.bin", "not-a-digest"),))
    server = _FakeServer(pinned)

    result = download.download_checkpoint(tmp_path, opener=server)

    assert result.reason_code == "invalid_pin"
    assert server.urls == []


def test_unsupported_checkpoint_is_rejected_without_request(pinned: dict[str, bytes], tmp_path: Path) -> None:
    server = _FakeServer(pinned)

    result = download.download_checkpoint(tmp_path, checkpoint="faster-whisper-large", opener=server)

    assert result.status == "failed"
    assert result.reason_code == "unknown_checkpoint"
    assert server.urls == []


def test_model_root_that_is_a_file_fails_closed(pinned: dict[str, bytes], tmp_path: Path) -> None:
    not_a_directory = tmp_path / "models"
    not_a_directory.write_text("occupied", encoding="utf-8")
    server = _FakeServer(pinned)

    result = download.download_checkpoint(not_a_directory, opener=server)

    assert result.status == "failed"
    assert result.reason_code == "model_root_unavailable"
    assert server.urls == []


def test_download_installs_checkpoint_that_passes_existing_readiness_validator(
    pinned: dict[str, bytes],
    tmp_path: Path,
) -> None:
    server = _FakeServer(pinned)

    result = download.download_checkpoint(tmp_path, opener=server)

    model_path = _checkpoint_dir(tmp_path)
    assert result.status == "installed"
    assert result.ready
    assert result.reason_code == "installed"
    assert result.model_path == model_path
    assert result.files == tuple(name for name, _ in engine._PINNED_FILE_SHA256)
    assert result.bytes_written == sum(len(data) for data in pinned.values())
    assert server.urls == [download._pinned_url(name) for name, _ in engine._PINNED_FILE_SHA256]
    assert all(timeout == download._TIMEOUT_SECONDS for timeout in server.timeouts)
    assert _entries(model_path) == sorted([*pinned, "nirmal-revision.txt"])
    assert (model_path / "nirmal-revision.txt").read_text(encoding="utf-8") == f"{engine.UPSTREAM_REVISION}\n"
    assert engine._validate_local_checkpoint(model_path) is None
    assert _entries(tmp_path) == [engine.CHECKPOINT]


def test_existing_ready_checkpoint_is_reported_without_any_request(
    pinned: dict[str, bytes],
    tmp_path: Path,
) -> None:
    assert download.download_checkpoint(tmp_path, opener=_FakeServer(pinned)).status == "installed"
    server = _FakeServer(pinned)

    result = download.download_checkpoint(tmp_path, opener=server)

    assert result.status == "already_installed"
    assert result.ready
    assert server.urls == []


def test_mismatched_hash_is_refused_and_leaves_no_staged_or_partial_files(
    pinned: dict[str, bytes],
    tmp_path: Path,
) -> None:
    corrupted = dict(pinned)
    # Match the size pin so this still exercises the SHA-256 check.
    corrupted["model.bin"] = b"!" * len(pinned["model.bin"])
    server = _FakeServer(corrupted)

    result = download.download_checkpoint(tmp_path, opener=server)

    assert result.status == "failed"
    assert result.reason_code == "artifact_hash_mismatch"
    # The per-stream check must reject the file before the readiness validator runs.
    assert "downloaded model.bin" in result.reason
    assert not result.ready
    assert not _checkpoint_dir(tmp_path).exists()
    assert _entries(tmp_path) == []


def test_content_length_mismatch_reports_truncated_transfer(pinned: dict[str, bytes], tmp_path: Path) -> None:
    server = _FakeServer(pinned)
    server.declared_length_offset = 5

    result = download.download_checkpoint(tmp_path, opener=server)

    assert result.status == "failed"
    assert result.reason_code == "size_mismatch"
    assert _entries(tmp_path) == []


def test_content_encoding_disables_content_length_cross_check() -> None:
    response = _FakeResponse(b"abc", url=download._pinned_url("model.bin"), declared_length=99)
    response.headers["Content-Encoding"] = "gzip"

    assert download._content_length(response) is None


def test_redirect_to_http_is_refused_at_response_level(pinned: dict[str, bytes], tmp_path: Path) -> None:
    server = _FakeServer(pinned)
    server.final_url_override = "http://cdn.example.invalid/config.json?signature=abc"

    result = download.download_checkpoint(tmp_path, opener=server)

    assert result.status == "failed"
    assert result.reason_code == "download_failed"
    assert "non-HTTPS" in result.reason
    assert "signature" not in result.reason
    assert _entries(tmp_path) == []


def test_transport_exception_is_reported_and_partial_files_are_removed(
    pinned: dict[str, bytes],
    tmp_path: Path,
) -> None:
    server = _FakeServer(pinned)
    # The first read returns the body; the second read fails mid-transfer.
    server.read_error = ConnectionResetError("connection reset by peer")

    result = download.download_checkpoint(tmp_path, opener=server)

    assert result.status == "failed"
    assert result.reason_code == "download_failed"
    assert "connection reset" in result.reason
    assert _entries(tmp_path) == []


def test_open_failure_is_reported_as_download_failure(pinned: dict[str, bytes], tmp_path: Path) -> None:
    def refuse(url: str, timeout: float):
        raise OSError("name resolution failed")

    result = download.download_checkpoint(tmp_path, opener=refuse)

    assert result.status == "failed"
    assert result.reason_code == "download_failed"
    assert _entries(tmp_path) == []


def test_existing_mismatched_destination_is_never_overwritten(pinned: dict[str, bytes], tmp_path: Path) -> None:
    model_path = _checkpoint_dir(tmp_path)
    model_path.mkdir()
    (model_path / "README.md").write_bytes(b"user-owned, not the pinned file")
    server = _FakeServer(pinned)

    result = download.download_checkpoint(tmp_path, opener=server)

    assert result.status == "failed"
    assert result.reason_code == "revision_marker_missing"
    assert "left unchanged" in result.reason
    assert server.urls == []
    assert (model_path / "README.md").read_bytes() == b"user-owned, not the pinned file"
    assert _entries(model_path) == ["README.md"]
    assert _entries(tmp_path) == [engine.CHECKPOINT]


def test_destination_that_appears_during_download_is_not_replaced(pinned: dict[str, bytes], tmp_path: Path) -> None:
    model_path = _checkpoint_dir(tmp_path)
    last_file = engine._PINNED_FILE_SHA256[-1][0]
    server = _FakeServer(pinned)

    def create_destination(filename: str) -> None:
        if filename == last_file and not model_path.exists():
            model_path.mkdir()
            (model_path / "user-note.txt").write_text("keep me", encoding="utf-8")

    server.on_open = create_destination

    result = download.download_checkpoint(tmp_path, opener=server)

    assert result.status == "failed"
    assert result.reason_code == "destination_appeared"
    assert (model_path / "user-note.txt").read_text(encoding="utf-8") == "keep me"
    assert _entries(model_path) == ["user-note.txt"]
    assert _entries(tmp_path) == [engine.CHECKPOINT]


def test_cancellation_removes_partial_files_and_installs_nothing(pinned: dict[str, bytes], tmp_path: Path) -> None:
    cancel = threading.Event()
    server = _FakeServer(pinned)
    server.on_read = cancel.set

    result = download.download_checkpoint(tmp_path, opener=server, cancel_event=cancel)

    assert result.status == "cancelled"
    assert result.reason_code == "cancelled"
    assert not result.ready
    assert not _checkpoint_dir(tmp_path).exists()
    assert _entries(tmp_path) == []
    assert len(server.urls) == 1


def test_cancellation_before_start_makes_no_request(pinned: dict[str, bytes], tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    server = _FakeServer(pinned)

    result = download.download_checkpoint(tmp_path, opener=server, cancel_event=cancel)

    assert result.status == "cancelled"
    assert server.urls == []
    assert _entries(tmp_path) == []


def test_progress_reports_chunked_bytes_totals_and_stages(
    pinned: dict[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(download, "_TRANSFER_CHUNK_BYTES", 8)
    events: list[download.DownloadProgress] = []

    result = download.download_checkpoint(tmp_path, opener=_FakeServer(pinned), progress=events.append)

    assert result.status == "installed"
    downloading = [event for event in events if event.stage == "downloading"]
    assert {event.file_count for event in events} == {len(pinned)}
    first_file = engine._PINNED_FILE_SHA256[0][0]
    first_events = [event for event in downloading if event.filename == first_file]
    assert [event.bytes_done for event in first_events] == sorted(event.bytes_done for event in first_events)
    assert first_events[-1].bytes_done == len(pinned[first_file])
    assert first_events[-1].bytes_total == len(pinned[first_file])
    assert [event.stage for event in events if event.filename == first_file][-1] == "verifying"
    assert events[-1].stage == "installing"
    assert {event.file_index for event in events} == set(range(1, len(pinned) + 1))


def test_progress_callback_exception_propagates_and_cleans_staging(
    pinned: dict[str, bytes],
    tmp_path: Path,
) -> None:
    def broken(_event: download.DownloadProgress) -> None:
        raise RuntimeError("caller bug")

    with pytest.raises(RuntimeError, match="caller bug"):
        download.download_checkpoint(tmp_path, opener=_FakeServer(pinned), progress=broken)

    assert _entries(tmp_path) == []


def test_result_dataclass_reports_ready_only_for_installed_or_already_installed(tmp_path: Path) -> None:
    def make(status: str) -> CheckpointDownloadResult:
        return CheckpointDownloadResult(
            status=status,  # type: ignore[arg-type]
            reason_code=status,
            reason=status,
            model_path=tmp_path,
        )

    assert make("installed").ready
    assert make("already_installed").ready
    assert not make("cancelled").ready
    assert not make("failed").ready


@pytest.mark.parametrize("raw_length", ["\u00b2", "\u0661\u0662", "12\u00b3", "-5", "12.3", "abc"])
def test_content_length_requires_ascii_digits_only(raw_length: str) -> None:
    response = _FakeResponse(b"abc", url=download._pinned_url("model.bin"), declared_length=None)
    response.headers["Content-Length"] = raw_length
    assert download._content_length(response) is None


def test_streaming_aborts_immediately_when_bytes_exceed_declared_content_length(
    pinned: dict[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(download, "_TRANSFER_CHUNK_BYTES", 4)
    # The declared length must match the pin to reach the streaming check.
    _pin_sizes(monkeypatch, {name: 4 if name == "README.md" else len(data) for name, data in pinned.items()})
    reads = {"count": 0}

    class _OversizedResponse:
        def __init__(self, url: str) -> None:
            self._url = url
            self.headers = {"Content-Length": "4"}
            self.closed = False

        def read(self, size: int = -1) -> bytes:
            reads["count"] += 1
            return b"x" * (size if size > 0 else 4)

        def geturl(self) -> str:
            return self._url

        def close(self) -> None:
            self.closed = True

    def opener(url: str, timeout: float) -> _OversizedResponse:
        return _OversizedResponse(url)

    result = download.download_checkpoint(tmp_path, opener=opener)

    assert result.status == "failed"
    assert result.reason_code == "size_mismatch"
    assert reads["count"] == 2
    assert _entries(tmp_path) == []


def test_streaming_enforces_upper_cap_when_content_length_is_absent(
    pinned: dict[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(download, "_TRANSFER_CHUNK_BYTES", 8)
    monkeypatch.setattr(download, "_MAX_FILE_BYTES", 12)
    reads = {"count": 0}

    class _UnboundedResponse:
        def __init__(self, url: str) -> None:
            self._url = url
            self.headers: dict[str, str] = {}
            self.closed = False

        def read(self, size: int = -1) -> bytes:
            reads["count"] += 1
            return b"z" * (size if size > 0 else 8)

        def geturl(self) -> str:
            return self._url

        def close(self) -> None:
            self.closed = True

    result = download.download_checkpoint(tmp_path, opener=lambda url, _t: _UnboundedResponse(url))

    assert result.status == "failed"
    assert result.reason_code == "size_mismatch"
    assert reads["count"] == 2
    assert _entries(tmp_path) == []


def test_rejected_redirect_closes_fp_and_redacts_query_string() -> None:
    opener = download._https_only_opener()
    handler = next(h for h in opener.handlers if type(h).__name__ == "_HttpsOnlyRedirects")

    class _ClosableFp:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    fp = _ClosableFp()
    with pytest.raises(DownloadTransportError) as exc_info:
        handler.redirect_request(
            None,
            fp,
            302,
            "Found",
            {},
            "http://cdn.example.invalid/model.bin?X-Amz-Signature=supersecret",
        )
    assert fp.closed is True
    assert "non-HTTPS" in str(exc_info.value)
    assert "supersecret" not in str(exc_info.value)
    assert "X-Amz-Signature" not in str(exc_info.value)

    fp2 = _ClosableFp()
    req = urllib.request.Request("https://huggingface.co/repo/file?token=secret123")
    req.redirect_dict = {"https://cdn.example.invalid/target?token=secret456": 99}
    with pytest.raises(DownloadTransportError) as loop_exc:
        handler.http_error_302(
            req,
            fp2,
            302,
            "Found",
            {"location": "https://cdn.example.invalid/target?token=secret456"},
        )
    assert fp2.closed is True
    assert "secret123" not in str(loop_exc.value)
    assert "secret456" not in str(loop_exc.value)


def test_staging_not_removed_if_mkdir_fails_and_cleared_after_rename(
    pinned: dict[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. If staging.mkdir() fails with FileExistsError, pre-existing directory must remain intact.
    monkeypatch.setattr(download.secrets, "token_hex", lambda _n: "deadbeef12345678")
    colliding = tmp_path / f"{download.STAGING_PREFIX}deadbeef12345678"
    colliding.mkdir()
    marker = colliding / "keep.txt"
    marker.write_text("do not delete", encoding="utf-8")

    failed = download.download_checkpoint(tmp_path, opener=_FakeServer(pinned))
    assert failed.status == "failed"
    assert failed.reason_code == "io_error"
    assert marker.read_text(encoding="utf-8") == "do not delete"

    # 2. On successful rename, staging is cleared so rmtree is not invoked in finally.
    colliding_removed_root = tmp_path / "clean"
    rmtree_calls: list[Path] = []
    real_rmtree = download.shutil.rmtree

    def spy_rmtree(path, *args, **kwargs):
        rmtree_calls.append(Path(path))
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(download.shutil, "rmtree", spy_rmtree)
    installed = download.download_checkpoint(colliding_removed_root, opener=_FakeServer(pinned))
    assert installed.status == "installed"
    assert rmtree_calls == []


def test_windows_permission_error_retry_and_file_exists_error_on_rename(
    pinned: dict[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(download, "_RENAME_RETRY_DELAY_SECONDS", 0.0)
    real_rename = download.os.rename

    # Transient PermissionError succeeds on third attempt.
    attempts = {"count": 0}

    def flaky_rename(src, dst):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise PermissionError("transient AV lock")
        return real_rename(src, dst)

    monkeypatch.setattr(download.os, "rename", flaky_rename)
    res_ok = download.download_checkpoint(tmp_path / "retry_ok", opener=_FakeServer(pinned))
    assert res_ok.status == "installed"
    assert attempts["count"] == 3

    # FileExistsError maps cleanly to destination_appeared.
    def race_exists(src, dst):
        raise FileExistsError("already exists")

    monkeypatch.setattr(download.os, "rename", race_exists)
    res_exists = download.download_checkpoint(tmp_path / "race", opener=_FakeServer(pinned))
    assert res_exists.status == "failed"
    assert res_exists.reason_code == "destination_appeared"
    assert _entries(tmp_path / "race") == []


class _RangeServer:
    def __init__(self, files: dict[str, bytes], fault: str = "") -> None:
        self.files = files
        self.fault = fault
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, url: str, timeout: float, *, headers=None) -> _FakeResponse:
        name = url.rsplit("/", 1)[1]
        requested = (headers or {}).get("Range")
        self.calls.append((name, requested))
        data = self.files[name]
        if name == "model.bin" and self.fault in ("drop", "short", "offline"):
            if requested:
                raise TimeoutError("offline")
            error = None if self.fault == "short" else ConnectionResetError("reset")
            if self.fault != "offline":
                self.fault = ""
            return _FakeResponse(data[:8], url=url, declared_length=len(data), read_error=error)
        if requested and self.fault == "reject":
            raise urllib.error.HTTPError(url, 416, "range", {}, None)
        if requested and self.fault == "status416":
            response = _FakeResponse(b"", url=url, declared_length=0)
            response.status = 416
            return response
        if requested and self.fault != "ignore":
            start = int(requested[6:-1])
            response = _FakeResponse(data[start:], url=url, declared_length=len(data) - start)
            response.status = 206
            response.headers["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
            return response
        return _FakeResponse(data, url=url, declared_length=len(data))


@pytest.mark.parametrize("fault", ["drop", "short"])
def test_retry_from_last_checkpoint_byte_in_same_call(pinned, tmp_path, fault):
    server = _RangeServer(pinned, fault)
    events = []
    result = download.download_checkpoint(tmp_path, opener=server, progress=events.append)
    assert result.status == "installed", result.reason
    assert [r for name, r in server.calls if name == "model.bin"] == [None, "bytes=8-"]
    assert engine._validate_local_checkpoint(result.model_path) is None
    samples = [event for event in events if event.filename == "model.bin"]
    assert all(event.bytes_total == len(pinned["model.bin"]) for event in samples)
    assert samples[-1].bytes_done == len(pinned["model.bin"])
    assert _entries(tmp_path) == [engine.CHECKPOINT]


def _leave_partial(pinned, tmp_path):
    server = _RangeServer(pinned, "offline")
    result = download.download_checkpoint(tmp_path, opener=server)
    assert result.reason_code == "download_failed"
    assert [r for name, r in server.calls if name == "model.bin"] == [None] + ["bytes=8-"] * 3
    assert _entries(tmp_path) == [downloader.PARTIAL_DIRNAME]
    parts = list((tmp_path / downloader.PARTIAL_DIRNAME).glob("*.part"))
    assert sorted(p.read_bytes() for p in parts) == sorted(
        [pinned["README.md"], pinned["config.json"], pinned["model.bin"][:8]]
    )


@pytest.mark.parametrize("fault", ["", "ignore", "reject", "status416", "legacy"])
def test_next_call_reuses_verified_files_and_recovers_partial(pinned, tmp_path, fault):
    _leave_partial(pinned, tmp_path)
    server = _RangeServer(pinned, fault)
    opener = (lambda url, timeout: server(url, timeout)) if fault == "legacy" else server
    result = download.download_checkpoint(tmp_path, opener=opener)
    assert result.status == "installed", result.reason
    expected = [("model.bin", None if fault == "legacy" else "bytes=8-")]
    if fault in ("reject", "status416"):
        expected.append(("model.bin", None))
    assert server.calls == expected + [("tokenizer.json", None), ("vocabulary.txt", None)]
    assert engine._validate_local_checkpoint(result.model_path) is None
    assert _entries(tmp_path) == [engine.CHECKPOINT]


@pytest.mark.parametrize("shutdown", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_checkpoint_cancellation_distinguishes_shutdown_from_user_cancel(
    pinned, tmp_path, monkeypatch, shutdown, raises
):
    monkeypatch.setattr(download, "_TRANSFER_CHUNK_BYTES", 8)
    cancel = threading.Event()
    cancel.keep_partial = shutdown

    def stop(event):
        if event.filename == "model.bin":
            cancel.set()
            if raises:
                raise RuntimeError("hub stopped")

    def run():
        return download.download_checkpoint(tmp_path, opener=_RangeServer(pinned), progress=stop, cancel_event=cancel)

    if raises:
        with pytest.raises(RuntimeError, match="hub stopped"):
            run()
    else:
        assert run().status == "cancelled"
    if shutdown:
        assert _entries(tmp_path) == [downloader.PARTIAL_DIRNAME]
        server = _RangeServer(pinned)
        assert download.download_checkpoint(tmp_path, opener=server).ready
        assert server.calls[0] == ("model.bin", "bytes=8-")
    else:
        assert _entries(tmp_path) == []


def test_resume_hashes_entire_file_and_discards_corrupt_checkpoint(pinned, tmp_path):
    _leave_partial(pinned, tmp_path)
    corrupt = {**pinned, "model.bin": b"!" * len(pinned["model.bin"])}
    server = _RangeServer(corrupt)
    result = download.download_checkpoint(tmp_path, opener=server)
    assert result.reason_code == "artifact_hash_mismatch"
    assert server.calls == [("model.bin", "bytes=8-"), ("model.bin", None)]
    assert _entries(tmp_path) == []


def test_wrong_whole_file_size_fails_even_when_hash_matches_without_length(pinned, tmp_path, monkeypatch):
    sizes = {name: len(data) for name, data in pinned.items()}
    sizes["model.bin"] -= 1
    _pin_sizes(monkeypatch, sizes)

    def opener(url, timeout):
        return _FakeResponse(pinned[url.rsplit("/", 1)[1]], url=url, declared_length=None)

    assert download.download_checkpoint(tmp_path, opener=opener).reason_code == "size_mismatch"
    assert _entries(tmp_path) == []


def test_missing_size_pin_fails_before_open(pinned, tmp_path, monkeypatch):
    _pin_sizes(monkeypatch, {"README.md": 4})
    server = _FakeServer(pinned)
    assert download.download_checkpoint(tmp_path, opener=server).reason_code == "invalid_pin"
    assert server.urls == []
    assert _entries(tmp_path) == []


@pytest.mark.parametrize("status", [416, 503])
def test_redirected_range_and_transient_errors_reach_retry_logic(status):
    from io import BytesIO

    opener = download._https_only_opener()
    handler = next(h for h in opener.handlers if type(h).__name__ == "_HttpsOnlyRedirects")
    url = "https://cdn.example.invalid/file"

    def fail(request, **kwargs):
        raise urllib.error.HTTPError(url, status, "error", {}, None)

    opener.open = fail
    req = urllib.request.Request(download._pinned_url("model.bin"))
    req.timeout = 1
    with pytest.raises(urllib.error.HTTPError) as error:
        handler.http_error_302(req, BytesIO(), 302, "Found", {"location": url})
    assert error.value.code == status


def test_no_staging_directory_to_orphan_during_network_transfer(pinned, tmp_path):
    server = _FakeServer(pinned)

    def check(_name):
        assert _entries(tmp_path) == [downloader.PARTIAL_DIRNAME]

    server.on_open = check
    assert download.download_checkpoint(tmp_path, opener=server).ready


def test_shutdown_during_final_validation_resumes_without_requests(pinned, tmp_path, monkeypatch):
    cancel = threading.Event()
    cancel.keep_partial = True
    validate = engine._validate_local_checkpoint

    def stop(*args):
        cancel.set()
        return validate(*args)

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_validate_local_checkpoint", stop)
        result = download.download_checkpoint(tmp_path, opener=_FakeServer(pinned), cancel_event=cancel)
    assert result.status == "cancelled"
    assert _entries(tmp_path) == [downloader.PARTIAL_DIRNAME]
    server = _FakeServer(pinned)
    assert download.download_checkpoint(tmp_path, opener=server).ready
    assert server.urls == []
    assert _entries(tmp_path) == [engine.CHECKPOINT]


def test_ignored_range_with_wrong_full_size_clears_checkpoint(pinned, tmp_path):
    _leave_partial(pinned, tmp_path)
    server = _RangeServer({**pinned, "model.bin": b"bytes that do not match the pinned model.bin hash"}, "ignore")
    result = download.download_checkpoint(tmp_path, opener=server)
    assert result.reason_code == "size_mismatch"
    assert _entries(tmp_path) == []


def test_user_cancel_before_first_request_clears_cached_files(pinned, tmp_path):
    _leave_partial(pinned, tmp_path)
    cancel = threading.Event()
    cancel.set()
    server = _FakeServer(pinned)
    result = download.download_checkpoint(tmp_path, opener=server, cancel_event=cancel)
    assert result.status == "cancelled"
    assert server.urls == []
    assert _entries(tmp_path) == []


def test_checkpoint_installs_when_hard_links_are_unavailable(pinned, tmp_path, monkeypatch):
    def unsupported(*args):
        raise OSError("unsupported")

    monkeypatch.setattr(download.os, "link", unsupported)
    result = download.download_checkpoint(tmp_path, opener=_FakeServer(pinned))
    assert result.status == "installed"
    assert engine._validate_local_checkpoint(result.model_path) is None
    assert _entries(tmp_path) == [engine.CHECKPOINT]


def test_transient_open_failure_retries_legacy_opener(pinned, tmp_path):
    server = _FakeServer(pinned)
    attempts = []

    def flaky(url, timeout):
        attempts.append(url)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(url, 503, "Unavailable", {}, None)
        return server(url, timeout)

    assert download.download_checkpoint(tmp_path, opener=flaky).ready
    assert attempts == [server.urls[0], *server.urls]


def test_killed_download_releases_locks_and_leaves_only_resumable_files(pinned, tmp_path):
    code = f"""
import os, sys
from dataclasses import replace
sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
from nirmal.subtitles import download as d, engine
engine._PINNED_FILE_SHA256 = {engine._PINNED_FILE_SHA256!r}
engine._CHECKPOINT_BY_ID[engine.CHECKPOINT] = replace(
    engine._CHECKPOINT_BY_ID[engine.CHECKPOINT], file_sizes={engine._CHECKPOINT_BY_ID[engine.CHECKPOINT].file_sizes!r}
)
d._TRANSFER_CHUNK_BYTES = 8

def stop(sample):
    if sample.filename == 'model.bin' and sample.bytes_done == 8:
        os._exit(7)

def serve(url, timeout):
    from io import BytesIO
    data = {pinned!r}[url.rsplit('/', 1)[1]]
    response = BytesIO(data)
    response.geturl = lambda: url
    response.headers = {{'Content-Length': str(len(data))}}
    return response

d.download_checkpoint({str(tmp_path)!r}, progress=stop, opener=serve)
"""
    completed = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=60)
    assert completed.returncode == 7, completed.stderr
    assert _entries(tmp_path) == [downloader.PARTIAL_DIRNAME]
    server = _RangeServer(pinned)
    result = download.download_checkpoint(tmp_path, opener=server)
    assert result.status == "installed", result.reason
    assert server.calls[0] == ("model.bin", "bytes=8-")
    assert engine._validate_local_checkpoint(result.model_path) is None
    assert _entries(tmp_path) == [engine.CHECKPOINT]
