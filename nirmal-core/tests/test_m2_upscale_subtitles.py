from __future__ import annotations

import hashlib
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from nirmal.subtitles import download as subtitle_download
from nirmal.subtitles import engine as subtitle_engine
from nirmal.subtitles.engine import generate_subtitles
from nirmal.upscale import loader as upscale_loader
from nirmal.upscale import registry as upscale_registry
from nirmal.upscale import spandrel_adapter
from nirmal.upscale.contract import FrameIdentity, StreamGeometry, WindowSpec


def _geometry(color_range: str = "mpeg") -> StreamGeometry:
    return StreamGeometry(
        width=2,
        height=2,
        pix_fmt="rgb24",
        color_primaries="bt709",
        color_transfer="bt709",
        color_space="bt709",
        color_range=color_range,
        fps_num=24,
        fps_den=1,
        frame_count=1,
        time_base_num=1,
        time_base_den=24,
    )


@pytest.mark.parametrize(
    "model_id",
    ("fast.span", "fast.realplksr", "fast.realesrgan-x4plus"),
)
def test_verified_spandrel_models_advertise_fractional_and_native_scales(model_id: str) -> None:
    spec = upscale_registry.get_model(model_id)
    assert spec is not None
    assert spec.scale_factors == (4.0,)
    assert spec.supported_scales == (1.5, 2.0, 4.0)


def test_spandrel_create_forwards_device_and_fp16_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    spec = upscale_registry.get_model("fast.span")
    assert spec is not None

    class FakeDescriptor:
        scale = 4
        input_channels = 3
        output_channels = 3
        device = torch.device("cuda:1")

        def __init__(self) -> None:
            self.model = torch.nn.Linear(1, 1)

    fake_spandrel = ModuleType("spandrel")
    fake_spandrel.ImageModelDescriptor = FakeDescriptor
    monkeypatch.setitem(sys.modules, "spandrel", fake_spandrel)

    calls: list[tuple[str, Path | None, str | None]] = []

    def fake_load(model_id: str, weights_root: Path | None, device: str | None):
        calls.append((model_id, weights_root, device))
        return SimpleNamespace(
            status=SimpleNamespace(available=True),
            spec=spec,
            descriptor=FakeDescriptor(),
        )

    monkeypatch.setattr(spandrel_adapter, "load_verified_model", fake_load)
    adapter = spandrel_adapter.create_spandrel_adapter(
        "fast.span",
        None,
        _geometry(),
        device="cuda:1",
        precision="fp16",
    )

    assert calls == [("fast.span", None, "cuda:1")]
    assert adapter.capabilities().device == "cuda:1"
    assert adapter.capabilities().precision == "fp16"


def test_spandrel_fp16_autocast_falls_back_and_preserves_limited_color_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    spec = upscale_registry.get_model("fast.span")
    assert spec is not None
    entered: list[tuple[str, object]] = []

    @contextmanager
    def fake_autocast(*, device_type: str, dtype: object):
        entered.append((device_type, dtype))
        yield

    monkeypatch.setattr(torch, "autocast", fake_autocast)

    class DtypeSensitiveDescriptor:
        def __init__(self) -> None:
            self.model = torch.nn.Linear(1, 1)
            self.calls = 0

        def __call__(self, image: object):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("dtype float16 is not supported by this layer")
            return torch.ones((1, 3, 2, 2), dtype=torch.float32)

    adapter = spandrel_adapter._SpandrelFrameAdapter.__new__(spandrel_adapter._SpandrelFrameAdapter)
    adapter._torch = torch
    adapter._spec = spec
    adapter._input_geometry = _geometry("mpeg")
    adapter._device = torch.device("cpu")
    adapter._model_dtype = torch.float32
    adapter._precision = "fp16"
    adapter._autocast_fp16 = True
    adapter._scale = 1
    descriptor = DtypeSensitiveDescriptor()
    adapter._descriptor = descriptor

    output = adapter.process_window(
        [np.zeros((2, 2, 3), dtype=np.uint8)],
        WindowSpec(start=0, end=1, context_before=0, context_after=0),
        [FrameIdentity(index=0, pts=0, time_base_num=1, time_base_den=24)],
    )[0]

    assert entered == [("cuda", torch.float16)]
    assert descriptor.calls == 2
    assert adapter.capabilities().precision == "fp32"
    assert output.geometry.color_range == "mpeg"
    assert output.pixels.dtype == np.uint8


def test_spandrel_loader_respects_explicit_cuda_index(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    spec = upscale_registry.get_model("fast.span")
    assert spec is not None
    class FakeImageModelDescriptor:
        input_channels = 3
        output_channels = 3
        scale = 4

        def __init__(self, device: object) -> None:
            self.device = device
            self.model = torch.nn.Linear(1, 1)

    class FakeModelLoader:
        def __init__(self, *, device: object) -> None:
            self.device = device

        def load_from_file(self, _path: Path) -> object:
            captured.append(self.device)
            return FakeImageModelDescriptor(self.device)

    captured: list[object] = []
    fake_spandrel = ModuleType("spandrel")
    fake_spandrel.ImageModelDescriptor = FakeImageModelDescriptor
    fake_spandrel.ModelLoader = FakeModelLoader
    monkeypatch.setitem(sys.modules, "spandrel", fake_spandrel)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    artifact = upscale_registry._VerifiedArtifact(
        spec,
        tmp_path / "weights.safetensors",
        upscale_registry._VERIFIED_ARTIFACT_SEAL,
    )

    descriptor = upscale_loader.load_model(artifact, device="cuda:1")

    assert captured == [torch.device("cuda:1")]
    assert isinstance(descriptor, FakeImageModelDescriptor)
    assert descriptor.device == torch.device("cuda:1")


def test_subtitle_catalog_exposes_five_mit_checkpoints_and_statuses(tmp_path: Path) -> None:
    expected = (
        "faster-whisper-tiny",
        "faster-whisper-base",
        "faster-whisper-small",
        "faster-whisper-medium",
        "faster-whisper-large-v3-turbo",
    )
    assert tuple(model.checkpoint_id for model in subtitle_engine.SUPPORTED_SUBTITLE_CHECKPOINTS) == expected
    assert all(model.license == "MIT" for model in subtitle_engine.SUPPORTED_SUBTITLE_CHECKPOINTS)
    assert all(not model.needs_pin_verification for model in subtitle_engine.SUPPORTED_SUBTITLE_CHECKPOINTS)
    statuses = subtitle_engine.list_subtitle_model_statuses(model_root=tmp_path)
    assert tuple(status.checkpoint for status in statuses) == expected
    assert all(status.reason_code == "model_missing" for status in statuses)


def test_subtitle_status_cache_rehashes_when_size_or_mtime_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / subtitle_engine.CHECKPOINT
    model_path.mkdir()
    (model_path / "nirmal-revision.txt").write_text(subtitle_engine.UPSTREAM_REVISION, encoding="utf-8")
    artifact = model_path / "model.bin"
    artifact.write_bytes(b"good")
    digest = hashlib.sha256(b"good").hexdigest()
    monkeypatch.setattr(subtitle_engine, "_PINNED_FILE_SHA256", (("model.bin", digest),))
    monkeypatch.setattr(
        subtitle_engine.importlib.metadata,
        "version",
        lambda name: {
            "faster-whisper": subtitle_engine.FASTER_WHISPER_VERSION,
            "ctranslate2": "test-version",
            "av": "test-version",
        }[name],
    )
    monkeypatch.setattr(
        subtitle_engine,
        "_faster_whisper_source_revision",
        lambda: subtitle_engine.FASTER_WHISPER_SOURCE_REVISION,
    )
    subtitle_engine._HASH_CACHE.clear()
    hash_calls: list[Path] = []
    real_sha256 = subtitle_engine._sha256

    def counted_sha256(path: Path) -> str:
        hash_calls.append(path)
        return real_sha256(path)

    monkeypatch.setattr(subtitle_engine, "_sha256", counted_sha256)

    assert subtitle_engine.engine_status(tmp_path, device="cpu", use_cache=True).available
    assert subtitle_engine.engine_status(tmp_path, device="cpu", use_cache=True).available
    assert hash_calls == [artifact]

    initial = artifact.stat()
    artifact.write_bytes(b"evil")
    os.utime(artifact, ns=(initial.st_atime_ns, initial.st_mtime_ns + 5_000_000_000))
    changed_mtime = subtitle_engine.engine_status(tmp_path, device="cpu", use_cache=True)
    assert changed_mtime.reason_code == "artifact_hash_mismatch"
    assert len(hash_calls) == 2

    artifact.write_bytes(b"larger artifact")
    changed_size = subtitle_engine.engine_status(tmp_path, device="cpu", use_cache=True)
    assert changed_size.reason_code == "artifact_hash_mismatch"
    assert len(hash_calls) == 3


@pytest.mark.parametrize("selected_task", ("transcribe", "translate"))
def test_subtitle_generation_forwards_vad_language_task_and_writes_atomic_srt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selected_task: str,
) -> None:
    source = tmp_path / "source.mkv"
    source.write_bytes(b"media stub")
    sidecar = tmp_path / "source.en.srt"
    monkeypatch.setattr(subtitle_engine, "_probe_media", lambda _source: subtitle_engine._MediaStreams(1, 0))
    monkeypatch.setattr(
        subtitle_engine,
        "engine_status",
        lambda **_kwargs: SimpleNamespace(available=True, model_path=tmp_path, device="cpu"),
    )
    detections: list[object] = []
    calls: list[dict[str, object]] = []

    class SpyWhisperModel:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def detect_language(self, *, audio: object):
            detections.append(audio)
            return "de", 0.99, [("de", 0.99)]

        def transcribe(self, _audio: object, **kwargs: object):
            calls.append(kwargs)
            return iter([SimpleNamespace(start=0.0, end=1.25, text=" Hallo ")]), SimpleNamespace()

    fake_runtime = ModuleType("faster_whisper")
    fake_runtime.__path__ = []  # type: ignore[attr-defined]
    fake_runtime.WhisperModel = SpyWhisperModel
    fake_audio = ModuleType("faster_whisper.audio")
    fake_audio.decode_audio = lambda _path: object()
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_runtime)
    monkeypatch.setitem(sys.modules, "faster_whisper.audio", fake_audio)

    result = generate_subtitles(
        source,
        model_root=tmp_path,
        device="cpu",
        vad_filter=True,
        source_language="fr-CA",
        task=selected_task,  # type: ignore[arg-type]
        sidecar_srt_path=sidecar,
    )

    assert detections == []
    assert calls == [{"language": "fr-ca", "task": selected_task, "vad_filter": True}]
    assert result.source_language == "fr-ca"
    assert result.translated_to_english is (selected_task == "translate")
    assert sidecar.read_text(encoding="utf-8") == result.srt
    assert result.srt == "1\n00:00:00,000 --> 00:00:01,250\nHallo\n"
    assert list(tmp_path.glob(".source.en.srt.*.tmp")) == []


def test_checkpoint_downloader_dispatches_all_catalog_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatched: list[tuple[str, tuple[str, ...]]] = []

    @contextmanager
    def fake_stage(
        staging: Path,
        pins: tuple[tuple[str, str], ...],
        *,
        progress: object,
        cancel_event: object,
        opener: object,
        checkpoint_id: str,
    ):
        dispatched.append((checkpoint_id, tuple(name for name, _digest in pins)))
        staging.mkdir()
        for filename, _digest in pins:
            (staging / filename).write_bytes(b"test checkpoint")
        yield sum(len(b"test checkpoint") for _ in pins)

    monkeypatch.setattr(subtitle_download, "_stage_pinned_files", fake_stage)
    monkeypatch.setattr(subtitle_engine, "_validate_local_checkpoint", lambda *_args: None)

    for model in subtitle_engine.SUPPORTED_SUBTITLE_CHECKPOINTS:
        result = subtitle_download.download_checkpoint(tmp_path, checkpoint_id=model.checkpoint_id)
        assert result.status == "installed"
        assert result.model_path == tmp_path / model.checkpoint_id
        assert result.files == tuple(name for name, _digest in model.file_sha256)

    assert tuple(checkpoint_id for checkpoint_id, _names in dispatched) == tuple(
        model.checkpoint_id for model in subtitle_engine.SUPPORTED_SUBTITLE_CHECKPOINTS
    )
    assert all(names for _checkpoint_id, names in dispatched)
