from __future__ import annotations

import hashlib
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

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
    return contents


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
    corrupted["model.bin"] = b"bytes that do not match the pinned model.bin hash"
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
