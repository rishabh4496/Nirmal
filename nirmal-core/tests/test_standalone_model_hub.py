"""Standalone Model Hub tests: Whisper checkpoints, specialists, and generative upscalers.

All tests run strictly offline with in-memory fake HTTP openers (zero network calls).
"""

from __future__ import annotations

import hashlib
import io
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nirmal.api import model_hub as model_hub_module
from nirmal.api import registry
from nirmal.api.model_hub import (
    SUBTITLE_CHECKPOINTS,
    LocalRuntime,
    ModelDownloadManager,
    ModelHub,
    SubtitleStatus,
    UpscaleStatus,
    _DownloadRecord,
)
from nirmal.api.registry import ArtifactLicense, ArtifactSpec, ModelSpec
from nirmal.models import downloader as model_downloader
from nirmal.subtitles import download as subtitle_download
from nirmal.subtitles import engine as subtitle_engine
from nirmal.upscale import download as upscale_download


class _FakeResponse:
    def __init__(self, payload: bytes, url: str, *, content_length: int | None = None) -> None:
        self._stream = io.BytesIO(payload)
        self._url = url
        self.headers: dict[str, str] = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        self.closed = True


def _make_runtime(tmp_path: Path, *, autodiscovery: bool = True) -> LocalRuntime:
    env = {"NIRMAL_MODEL_AUTODISCOVERY": "1" if autodiscovery else "0"}
    return LocalRuntime(environ=env, models_root=tmp_path / "models", cache_seconds=0)


# ---------------------------------------------------------------------------
# 1. All 5 Faster-Whisper checkpoints
# ---------------------------------------------------------------------------


def test_all_five_subtitle_checkpoints_are_download_supported_and_targeted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_hub_module, "DOCUMENTED_KUKKIRI_MODELS_ROOT", tmp_path / "missing-kukkiri")
    hub = ModelHub.for_store_dir(
        tmp_path / "state",
        environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"},
        models_root=tmp_path / "models",
    )
    hub.runtime.subtitle_status = lambda checkpoint="faster-whisper-small", device="auto": SubtitleStatus(  # type: ignore[method-assign]
        False,
        "model_missing",
        str(tmp_path / "models" / "subtitles"),
    )

    items = hub._subtitle_items()
    by_id = {item["model_id"]: item for item in items}

    assert set(by_id) == set(SUBTITLE_CHECKPOINTS)
    assert len(by_id) == 5
    for checkpoint_id in SUBTITLE_CHECKPOINTS:
        assert by_id[checkpoint_id]["download_supported"] is True
        target = hub.downloads.target(checkpoint_id)
        assert target is not None
        assert target.supported is True
        assert target.category == "subtitle"
        assert target.reason_code is None


def test_run_subtitle_passes_selected_checkpoint_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _make_runtime(tmp_path)
    seen: list[str] = []

    def fake_download(root, *, checkpoint, progress, cancel_event, opener=None):  # type: ignore[no-untyped-def]
        seen.append(checkpoint)
        progress(SimpleNamespace(stage="downloading", filename="model.bin", bytes_done=10, bytes_total=10))
        return SimpleNamespace(status="installed", reason_code="installed", reason="ok")

    monkeypatch.setattr(subtitle_download, "download_checkpoint", fake_download)
    manager = ModelDownloadManager(runtime)

    for checkpoint_id in SUBTITLE_CHECKPOINTS:
        record = _DownloadRecord(checkpoint_id)
        assert manager._run_subtitle(record) == ("completed", "installed")

    assert seen == list(SUBTITLE_CHECKPOINTS)


def test_turbo_checkpoint_six_files_are_allowed_and_validated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turbo_spec = next(
        spec
        for spec in subtitle_engine.SUPPORTED_SUBTITLE_CHECKPOINTS
        if spec.checkpoint_id == "faster-whisper-large-v3-turbo"
    )
    turbo_files = [name for name, _ in turbo_spec.file_sha256]
    assert len(turbo_files) == 6
    assert "preprocessor_config.json" in turbo_files
    assert "vocabulary.json" in turbo_files
    assert set(turbo_files) <= subtitle_engine._ALLOWED_CHECKPOINT_ENTRIES

    payloads = {name: f"fixture-{name}".encode("utf-8") for name in turbo_files}
    patched_spec = subtitle_engine.SubtitleCheckpointSpec(
        checkpoint_id=turbo_spec.checkpoint_id,
        source_repository=turbo_spec.source_repository,
        revision=turbo_spec.revision,
        license=turbo_spec.license,
        file_sha256=tuple((name, hashlib.sha256(data).hexdigest()) for name, data in payloads.items()),
        file_sizes=tuple((name, len(data)) for name, data in payloads.items()),
    )
    monkeypatch.setitem(subtitle_engine._CHECKPOINT_BY_ID, turbo_spec.checkpoint_id, patched_spec)

    ckpt_dir = tmp_path / turbo_spec.checkpoint_id
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "nirmal-revision.txt").write_text(turbo_spec.revision, encoding="utf-8")
    for name, data in payloads.items():
        (ckpt_dir / name).write_bytes(data)

    assert subtitle_engine._validate_local_checkpoint(ckpt_dir, patched_spec) is None


# ---------------------------------------------------------------------------
# 2. Specialist path fix + allowlisted HTTPS downloads
# ---------------------------------------------------------------------------


def test_specialist_verification_and_catalog_avoid_doubled_restoration_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_root = tmp_path / "models"
    restoration_root = models_root / "restoration"
    specialists_dir = restoration_root / "specialists"
    specialists_dir.mkdir(parents=True)

    payload = b"yunet-fixture-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    filename = "fixture_yunet.onnx"
    artifact_file = specialists_dir / filename
    artifact_file.write_bytes(payload)

    artifact = ArtifactSpec(
        filename,
        f"restoration/specialists/{filename}",
        len(payload),
        digest,
        ArtifactLicense("MIT", "MIT", "verified", "test fixture provenance"),
        source_repository="opencv/opencv_zoo",
        source_path=f"models/face_detection_yunet/{filename}",
        download_url_override=f"https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/{filename}",
    )
    model = ModelSpec(
        "fixture-yunet",
        "Fixture YuNet",
        "2023mar",
        ("cpu",),
        (artifact,),
        "test fixture",
    )
    monkeypatch.setitem(registry.SPECIALIST_BY_ID, model.model_id, model)
    monkeypatch.setattr(registry, "SPECIALIST_MODELS", (model,))

    # Both the parent models root and the restoration/ root resolve cleanly.
    assert registry.verify_specialist_artifact(model.model_id, models_root) is True
    assert registry.verify_specialist_artifact(model.model_id, restoration_root) is True
    assert not (restoration_root / "restoration").exists()

    runtime = _make_runtime(tmp_path, autodiscovery=True)
    hub = ModelHub(runtime=runtime, downloads=ModelDownloadManager(runtime))
    (item,) = hub._specialist_items()
    assert item["installed"] is True
    assert item["verified"] is True
    assert item["local_path"] == str(artifact_file)
    assert item["download_supported"] is True


def test_all_registered_specialists_report_download_supported(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    manager = ModelDownloadManager(runtime)

    for model in registry.SPECIALIST_MODELS:
        target = manager.target(model.model_id)
        assert target is not None, f"missing target for {model.model_id}"
        assert target.category == "specialist"
        assert target.supported is True, f"expected download_supported for {model.model_id}"
        assert model_downloader.resolve_artifact_url(model.artifacts[0]) is not None


def test_specialist_download_via_manager_installs_without_doubling_and_verifies_sha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"specialist-onnx-payload"
    digest = hashlib.sha256(payload).hexdigest()
    filename = "fixture_specialist.onnx"
    url = f"https://github.com/example-org/example-repo/releases/download/v1.0/{filename}"
    redirect_url = f"https://release-assets.githubusercontent.com/assets/{filename}?sig=redacted"

    artifact = ArtifactSpec(
        filename,
        f"restoration/specialists/{filename}",
        len(payload),
        digest,
        ArtifactLicense("MIT", "MIT", "verified", "test fixture provenance"),
        source_repository="example-org/example-repo",
        source_path=filename,
        download_url_override=url,
    )
    model = ModelSpec("fixture-spec-dl", "Fixture Specialist DL", "1.0", ("cpu",), (artifact,), "test fixture")
    monkeypatch.setitem(registry.SPECIALIST_BY_ID, model.model_id, model)

    seen_urls: list[str] = []

    def fake_opener(req_url: str, timeout: float) -> _FakeResponse:
        seen_urls.append(req_url)
        return _FakeResponse(payload, redirect_url, content_length=len(payload))

    runtime = _make_runtime(tmp_path, autodiscovery=True)
    manager = ModelDownloadManager(runtime, opener=fake_opener)
    record = _DownloadRecord(model.model_id)

    target = manager.target(model.model_id)
    assert target is not None and target.supported is True
    assert manager._run_specialist(model, record) == ("completed", "installed")
    assert seen_urls == [url]

    expected_path = runtime.models_root / "restoration" / "specialists" / filename
    assert expected_path.is_file()
    assert expected_path.read_bytes() == payload
    assert not (runtime.models_root / "restoration" / "restoration").exists()


def test_specialist_download_rejects_sha_mismatch_and_unallowlisted_hosts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_payload = b"expected-bytes"
    bad_payload = b"corrupted-byte"
    assert len(good_payload) == len(bad_payload)

    # 1. Mismatched SHA-256 fails closed and does not install the file.
    good_artifact = ArtifactSpec(
        "bad_sha.onnx",
        "restoration/specialists/bad_sha.onnx",
        len(good_payload),
        hashlib.sha256(good_payload).hexdigest(),
        ArtifactLicense("MIT", "MIT", "verified", "test fixture provenance"),
        source_repository="example-org/example-repo",
        source_path="bad_sha.onnx",
        download_url_override="https://raw.githubusercontent.com/example-org/example-repo/main/bad_sha.onnx",
    )
    bad_sha_model = ModelSpec("fixture-bad-sha", "Bad SHA", "1.0", ("cpu",), (good_artifact,), "test fixture")
    monkeypatch.setitem(registry.SPECIALIST_BY_ID, bad_sha_model.model_id, bad_sha_model)

    res = model_downloader.download_model(
        bad_sha_model.model_id,
        tmp_path / "models",
        opener=lambda url, timeout, headers: _FakeResponse(bad_payload, url, content_length=len(bad_payload)),
    )
    assert res.status == "failed"
    assert res.reason_code == "artifact_hash_mismatch"
    assert not (tmp_path / "models" / "restoration" / "specialists" / "bad_sha.onnx").exists()

    # 2. Unallowlisted initial host fails closed in resolve_artifact_url and ModelDownloadManager.target().
    evil_artifact = ArtifactSpec(
        "evil.onnx",
        "restoration/specialists/evil.onnx",
        len(good_payload),
        hashlib.sha256(good_payload).hexdigest(),
        ArtifactLicense("MIT", "MIT", "verified", "test fixture provenance"),
        download_url_override="https://evil.example.com/evil.onnx",
    )
    evil_model = ModelSpec("fixture-evil-host", "Evil Host", "1.0", ("cpu",), (evil_artifact,), "test fixture")
    monkeypatch.setitem(registry.SPECIALIST_BY_ID, evil_model.model_id, evil_model)
    assert model_downloader.resolve_artifact_url(evil_artifact) is None
    evil_target = ModelDownloadManager(_make_runtime(tmp_path)).target(evil_model.model_id)
    assert evil_target is not None and evil_target.supported is False

    # 3. Redirect to unallowlisted host (or lookalike domain / HTTP) fails closed.
    for bad_redirect in (
        "https://evil.example.com/payload.onnx",
        "https://fakehf.co/payload.onnx",
        "http://github.com/payload.onnx",
    ):
        redir_res = model_downloader.download_model(
            bad_sha_model.model_id,
            tmp_path / "models-redir",
            opener=lambda _u, _t, _h, r=bad_redirect: _FakeResponse(good_payload, r, content_length=len(good_payload)),
        )
        assert redir_res.status == "failed"
        assert redir_res.reason_code == "download_failed"

    # 4. Redirect to Hugging Face CDN (*.hf.co) and media.githubusercontent.com succeed.
    for good_redirect in (
        "https://us.aws.cdn.hf.co/repos/object",
        "https://media.githubusercontent.com/media/example/repo/main/file.onnx",
        "https://objects.githubusercontent.com/github-production-release-asset/1",
    ):
        ok_root = tmp_path / f"models-ok-{hashlib.sha1(good_redirect.encode()).hexdigest()[:6]}"
        ok_res = model_downloader.download_model(
            bad_sha_model.model_id,
            ok_root,
            opener=lambda _u, _t, _h, r=good_redirect: _FakeResponse(good_payload, r, content_length=len(good_payload)),
        )
        assert ok_res.status == "installed"


# ---------------------------------------------------------------------------
# 3. Generative upscaler post-download SHA-256 verification
# ---------------------------------------------------------------------------


def test_non_fast_generative_upscaler_verifies_sha_without_spandrel_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"generative-seedvr2-fixture"
    digest = hashlib.sha256(payload).hexdigest()
    filename = "seedvr2_ema_3b.pth"
    spec = SimpleNamespace(
        model_id="generative.seedvr2-3b",
        display_name="SeedVR2-3B",
        family="generative",
        source_repository="ByteDance-Seed/SeedVR2-3B",
        pinned_revision="37255ff8cccfb01071b87f635a5948ca8d53117c",
        artifact_filename=filename,
        expected_bytes=len(payload),
        sha256=digest,
        code_license="Apache-2.0",
        checkpoint_license="Apache-2.0",
    )
    runtime = _make_runtime(tmp_path, autodiscovery=True)
    runtime.upscale_models = lambda: [spec]  # type: ignore[method-assign]
    runtime.upscale_status = lambda _model_id: UpscaleStatus(  # type: ignore[method-assign]
        spec.model_id,
        "runtime_unavailable",
        False,
        "diffusion_runtime_not_installed",
        "Diffusion runtime is not installed.",
        str(runtime.upscale_download_root()),
    )

    def fake_upscale_dl(model_id, weights_root, *, progress, cancel_event, opener):  # type: ignore[no-untyped-def]
        assert isinstance(cancel_event, threading.Event)
        out = Path(weights_root) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
        progress(SimpleNamespace(stage="downloading", bytes_done=len(payload), bytes_total=len(payload)))
        return SimpleNamespace(status="installed", reason_code="installed", reason="ok", artifact_path=out)

    monkeypatch.setattr(upscale_download, "download_upscale_model", fake_upscale_dl)
    manager = ModelDownloadManager(runtime)
    record = _DownloadRecord(spec.model_id)

    result = manager._run_upscale(spec, record)
    assert result == ("completed", "installed")

    hub = ModelHub(runtime=runtime, downloads=manager)
    (item,) = hub._upscale_items()
    assert item["installed"] is True
    assert item["verified"] is True
    assert item["ready"] is False
    assert item["status_label"] == "Verified (Runtime Needed)"
