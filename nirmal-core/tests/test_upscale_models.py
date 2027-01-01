"""Tests for pinned upscaler model registry metadata and HTTPS-only downloader."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from nirmal.models import downloader as model_downloader
from nirmal.upscale import download, registry
from nirmal.upscale.download import (
    UpscaleDownloadProgress,
    UpscaleDownloadTransportError,
    download_upscale_model,
)


class _FakeResponse:
    def __init__(
        self,
        body: bytes,
        *,
        url: str,
        declared_length: int | None = None,
        on_read=None,
    ) -> None:
        self._body = body
        self._offset = 0
        self._url = url
        self._on_read = on_read
        self.headers = {} if declared_length is None else {"Content-Length": str(declared_length)}
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        if self._on_read is not None:
            self._on_read()
        end = len(self._body) if size < 0 else min(len(self._body), self._offset + size)
        chunk = self._body[self._offset : end]
        self._offset = end
        return chunk

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        self.closed = True


def test_verified_fast_safetensors_models_have_exact_huggingface_pins() -> None:
    expected = {
        "fast.realesrgan-x4plus": (
            "Comfy-Org/Real-ESRGAN",
            "5fd49b7b278836f48af63ecd314d0f98ab336105",
            "RealESRGAN_x4plus.safetensors",
            66857836,
            "37f9a931c215f040aa6d50f711f2cb115f713c46df1d0d6469a8bd7bfe9a60bb",
            "BSD-3-Clause",
            "BSD-3-Clause",
        ),
        "fast.span": (
            "Phips/4xNomosUni_span_multijpg",
            "eb7c9845fb088203dcc9b5d94735c2a5f6b6213a",
            "4xNomosUni_span_multijpg.safetensors",
            4492232,
            "3bedff643a1ba51b12e0174ebca62649a930ae3e7b0868be9706d8659d4d32a2",
            "Apache-2.0",
            "CC-BY-4.0",
        ),
        "fast.realplksr": (
            "xocialize/4x_webphoto_realplksr",
            "78bd813463479cd151a078d60474ebc11d837cab",
            "4x_webphoto_realplksr.safetensors",
            29590616,
            "6bbd7a8f87f1b3b214b93bbb2d06ea966354342ad10f33295f60bfc8f9c5a47e",
            "Apache-2.0",
            "Apache-2.0",
        ),
    }

    for model_id, (repo, rev, filename, size, sha, code_lic, ckpt_lic) in expected.items():
        spec = registry.get_model(model_id)
        assert spec is not None
        assert spec.source_repository == repo
        assert spec.pinned_revision == rev
        assert spec.artifact_filename == filename
        assert spec.expected_bytes == size
        assert spec.sha256 == sha
        assert spec.code_license == code_lic
        assert spec.checkpoint_license == ckpt_lic
        assert spec.scale_factors == (4.0,)
        assert spec.supported_scales == (1.5, 2.0, 4.0)
        assert spec.tile_support is True
        assert spec.precision_options == ("fp16", "fp32")
        assert spec.temporal_stability_modes == ("off",)
        assert spec.detail_levels == ("conservative", "balanced", "high")
        assert registry.pinned_download_url(spec) == f"https://huggingface.co/{repo}/resolve/{rev}/{filename}"


def test_verified_generative_models_have_exact_huggingface_pins() -> None:
    seedvr2 = registry.get_model("generative.seedvr2-3b")
    assert seedvr2 is not None
    assert seedvr2.source_repository == "ByteDance-Seed/SeedVR2-3B"
    assert seedvr2.pinned_revision == "37255ff8cccfb01071b87f635a5948ca8d53117c"
    assert seedvr2.artifact_filename == "seedvr2_ema_3b.pth"
    assert seedvr2.expected_bytes == 13566090228
    assert seedvr2.sha256 == "6bcc5ac59447e97b100477480aebb01be2ec724c8340bb83faae21f64848604b"
    assert seedvr2.code_license == "Apache-2.0"
    assert seedvr2.checkpoint_license == "Apache-2.0"

    flashvsr = registry.get_model("generative.flashvsr-plus")
    assert flashvsr is not None
    assert flashvsr.source_repository == "ruchangyao/FlashVSR_plus"
    assert flashvsr.pinned_revision == "1168fe35adad72cd7d4d51a0289591d6b0186f3e"
    assert flashvsr.artifact_filename == "turbo/dit.safetensors"
    assert flashvsr.expected_bytes == 5676070392
    assert flashvsr.sha256 == "7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b"
    assert flashvsr.code_license == "Apache-2.0"
    assert flashvsr.checkpoint_license == "Apache-2.0"
    assert registry.engine_status("generative.flashvsr-plus").state == "missing"

    # Unpinned candidates remain fail-closed unverified.
    assert registry.engine_status("temporal.realbasicvsr").state == "unverified"
    assert registry.engine_status("generative.dove").state == "unverified"


def test_importing_upscale_download_loads_no_network_stack() -> None:
    package_root = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys\n"
        f"sys.path.insert(0, {package_root!r})\n"
        "import nirmal.upscale.download\n"
        "banned = [name for name in ('huggingface_hub', 'urllib.request', 'http.client', 'requests', 'httpx') "
        "if name in sys.modules]\n"
        "print(','.join(banned))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert completed.stdout.strip() == ""


def test_download_upscale_model_verifies_hash_places_atomically_and_reports_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"safetensors-verified-upscaler-bytes-1234567890"
    base = registry.get_model("fast.span")
    assert base is not None
    spec = replace(
        base,
        expected_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setitem(registry._MODEL_BY_ID, spec.model_id, spec)
    monkeypatch.setattr(download, "_TRANSFER_CHUNK_BYTES", 8)

    urls: list[str] = []
    events: list[UpscaleDownloadProgress] = []

    def fake_opener(url: str, timeout: float) -> _FakeResponse:
        urls.append(url)
        return _FakeResponse(payload, url=url, declared_length=len(payload))

    res = download_upscale_model(spec.model_id, tmp_path, progress=events.append, opener=fake_opener)

    assert res.status == "installed"
    assert res.ready is True
    assert res.bytes_written == len(payload)
    assert res.artifact_path == tmp_path / spec.artifact_filename
    assert res.artifact_path.read_bytes() == payload
    assert urls == [registry.pinned_download_url(spec)]
    assert [e.stage for e in events][-2:] == ["verifying", "installing"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [spec.artifact_filename]

    # Second call detects exact existing bytes and makes zero requests.
    res_again = download_upscale_model(spec.model_id, tmp_path, opener=fake_opener)
    assert res_again.status == "already_installed"
    assert res_again.ready is True
    assert len(urls) == 1


def test_download_upscale_model_rejects_hash_mismatch_overflow_cancel_and_http_redirect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"expected-good-payload"
    base = registry.get_model("fast.realplksr")
    assert base is not None
    spec = replace(
        base,
        expected_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setitem(registry._MODEL_BY_ID, spec.model_id, spec)

    # 1. Hash mismatch leaves clean directory.
    bad_hash = download_upscale_model(
        spec.model_id,
        tmp_path,
        opener=lambda url, _t: _FakeResponse(b"X" * len(payload), url=url, declared_length=len(payload)),
    )
    assert bad_hash.status == "failed"
    assert bad_hash.reason_code == "artifact_hash_mismatch"
    assert list(tmp_path.iterdir()) == []

    # 2. Streaming overflow aborts immediately.
    overflow = download_upscale_model(
        spec.model_id,
        tmp_path,
        opener=lambda url, _t: _FakeResponse(payload + b"extra", url=url, declared_length=None),
    )
    assert overflow.status == "failed"
    assert overflow.reason_code == "size_mismatch"
    assert list(tmp_path.iterdir()) == []

    # 3. HTTP redirect refused without leaking query string.
    http_redirect = download_upscale_model(
        spec.model_id,
        tmp_path,
        opener=lambda _url, _t: _FakeResponse(
            payload,
            url="http://cdn.example.invalid/model.safetensors?token=topsecret",
            declared_length=len(payload),
        ),
    )
    assert http_redirect.status == "failed"
    assert http_redirect.reason_code == "download_failed"
    assert "non-HTTPS" in http_redirect.reason
    assert "topsecret" not in http_redirect.reason

    # 4. Cancellation removes staged files.
    cancel = threading.Event()
    cancelled = download_upscale_model(
        spec.model_id,
        tmp_path,
        cancel_event=cancel,
        opener=lambda url, _t: _FakeResponse(payload, url=url, declared_length=len(payload), on_read=cancel.set),
    )
    assert cancelled.status == "cancelled"
    assert cancelled.ready is False
    assert list(tmp_path.iterdir()) == []

    # 5. Unverified candidate rejected before any request.
    unverified = download_upscale_model("temporal.realbasicvsr", tmp_path)
    assert unverified.status == "failed"
    assert unverified.reason_code == "unverified"


def test_download_upscale_model_supports_nested_relative_path_and_blocks_existing_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"flashvsr-plus-dit-bytes"
    base = registry.get_model("generative.flashvsr-plus")
    assert base is not None
    spec = replace(
        base,
        expected_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setitem(registry._MODEL_BY_ID, spec.model_id, spec)

    res = download_upscale_model(
        spec.model_id,
        tmp_path,
        opener=lambda url, _t: _FakeResponse(payload, url=url, declared_length=len(payload)),
    )
    assert res.status == "installed"
    assert res.artifact_path == tmp_path / "turbo" / "dit.safetensors"
    assert res.artifact_path.read_bytes() == payload

    # Corrupt existing file -> must fail without overwriting.
    res.artifact_path.write_bytes(b"user-modified-bytes")
    refused = download_upscale_model(
        spec.model_id,
        tmp_path,
        opener=lambda url, _t: _FakeResponse(payload, url=url, declared_length=len(payload)),
    )
    assert refused.status == "failed"
    assert refused.reason_code == "existing_artifact_mismatch"
    assert res.artifact_path.read_bytes() == b"user-modified-bytes"


def test_upscale_redirect_handler_closes_fp_on_rejected_redirect() -> None:
    opener = download._https_only_opener()
    handler = next(h for h in opener.handlers if type(h).__name__ == "_HttpsOnlyRedirects")

    class _Fp:
        closed = False

        def close(self) -> None:
            self.closed = True

    fp = _Fp()
    with pytest.raises(UpscaleDownloadTransportError) as exc_info:
        handler.redirect_request(None, fp, 302, "Found", {}, "http://bad.invalid/file?sig=hidden")
    assert fp.closed is True
    assert "hidden" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Resumable upscaler downloads
# ---------------------------------------------------------------------------

_RESUME_PAYLOAD = bytes(range(64))


class _RangeResponse(_FakeResponse):
    def __init__(self, url: str, requested: str | None, *, drop_after: int | None = None) -> None:
        start = int(requested[len("bytes=") : -1]) if requested else 0
        super().__init__(_RESUME_PAYLOAD[start:], url=url, declared_length=len(_RESUME_PAYLOAD) - start)
        self.status = 206 if start else 200
        if start:
            self.headers["Content-Range"] = f"bytes {start}-63/64"
        self._drop_after = drop_after

    def read(self, size: int = -1) -> bytes:
        if self._drop_after is not None:
            if self._offset >= self._drop_after:
                raise ConnectionResetError("connection dropped")
            size = min(size, self._drop_after - self._offset)
        return super().read(size)


@pytest.fixture
def resume_spec(monkeypatch: pytest.MonkeyPatch) -> registry.ModelSpec:
    base = registry.get_model("fast.span")
    assert base is not None
    spec = replace(base, expected_bytes=64, sha256=hashlib.sha256(_RESUME_PAYLOAD).hexdigest())
    monkeypatch.setitem(registry._MODEL_BY_ID, spec.model_id, spec)
    monkeypatch.setattr(download, "_TRANSFER_CHUNK_BYTES", 8)
    monkeypatch.setattr(model_downloader, "_RETRY_DELAYS_SECONDS", (0.0, 0.0, 0.0), raising=False)
    return spec


def _interrupt_upscale(model_id: str, root: Path) -> Path:
    drops = iter((24, 0, 0, 0))
    result = download_upscale_model(
        model_id,
        root,
        opener=lambda url, _t, headers=None: _RangeResponse(url, (headers or {}).get("Range"), drop_after=next(drops)),
    )
    assert (result.status, result.reason_code) == ("failed", "download_failed")
    (partial,) = (root / ".nirmal-partial").glob("*.part")
    assert partial.stat().st_size == 24
    return partial


def test_upscale_download_resumes_a_kept_partial(tmp_path: Path, resume_spec: registry.ModelSpec) -> None:
    _interrupt_upscale(resume_spec.model_id, tmp_path)
    requested: list[str | None] = []
    events: list[UpscaleDownloadProgress] = []

    def opener(url: str, _timeout: float, headers: dict[str, str] | None = None) -> _RangeResponse:
        requested.append((headers or {}).get("Range"))
        return _RangeResponse(url, requested[-1])

    result = download_upscale_model(resume_spec.model_id, tmp_path, opener=opener, progress=events.append)

    assert result.status == "installed", result.reason
    assert requested == ["bytes=24-"]
    assert events[0].bytes_done == 24
    assert result.bytes_written == 64
    assert result.artifact_path is not None and result.artifact_path.read_bytes() == _RESUME_PAYLOAD
    assert sorted(p.name for p in tmp_path.iterdir()) == [resume_spec.artifact_filename]


def test_upscale_two_argument_opener_restarts_from_zero(tmp_path: Path, resume_spec: registry.ModelSpec) -> None:
    _interrupt_upscale(resume_spec.model_id, tmp_path)

    result = download_upscale_model(resume_spec.model_id, tmp_path, opener=lambda url, _t: _RangeResponse(url, None))

    assert result.status == "installed", result.reason
    assert result.artifact_path is not None and result.artifact_path.read_bytes() == _RESUME_PAYLOAD


def test_upscale_default_opener_sends_the_range_header(
    tmp_path: Path,
    resume_spec: registry.ModelSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt_upscale(resume_spec.model_id, tmp_path)
    requested: list[str | None] = []

    class _Director:
        def open(self, request, timeout):  # type: ignore[no-untyped-def]
            requested.append(request.get_header("Range"))
            return _RangeResponse(request.full_url, requested[-1])

    monkeypatch.setattr(download, "_https_only_opener", _Director)

    result = download_upscale_model(resume_spec.model_id, tmp_path)

    assert result.status == "installed", result.reason
    assert requested == ["bytes=24-"]


def test_upscale_cancel_removes_a_kept_partial(tmp_path: Path, resume_spec: registry.ModelSpec) -> None:
    _interrupt_upscale(resume_spec.model_id, tmp_path)
    cancel = threading.Event()

    result = download_upscale_model(
        resume_spec.model_id,
        tmp_path,
        cancel_event=cancel,
        opener=lambda url, _t: _FakeResponse(_RESUME_PAYLOAD, url=url, declared_length=64, on_read=cancel.set),
    )

    assert result.status == "cancelled"
    assert list(tmp_path.iterdir()) == []
