from __future__ import annotations

import builtins
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from nirmal.api import v2_executor
from nirmal.muxer import planner
from nirmal.restore import multi_specialist
from nirmal.scanner.detector import DetectorArtifact, DetectorGateError, RfdetrDetector


def _verified_artifact() -> DetectorArtifact:
    return DetectorArtifact(
        weights_path="verified-detector.safetensors",
        metadata_path="verified-detector.json",
        weights_sha256="a" * 64,
        metadata_sha256="b" * 64,
        class_names=("mosaic", "face_mosaic"),
        resolution=96,
        trained_with_rfdetr="1.14.1",
        license_id="verified-local-test-license",
    )


def _block_host_rfdetr_import(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def import_without_rfdetr(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "rfdetr" or name.startswith("rfdetr."):
            raise ModuleNotFoundError("host RF-DETR is unavailable", name=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_rfdetr)


def test_verified_worker_detector_persists_for_full_clip_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nirmal.scanner.detector.inspect_rfdetr_artifact", lambda *_args, **_kwargs: _verified_artifact())
    monkeypatch.setattr("nirmal.scanner.detector._load_onnx_runner", lambda *_args, **_kwargs: None)
    _block_host_rfdetr_import(monkeypatch)

    calls: list[tuple[int, float]] = []
    lifecycle = {"entered": 0, "exited": 0, "sessions": 0}

    class Daemon:
        def detect_mosaic(self, frame: np.ndarray, *, threshold: float) -> list[dict[str, Any]]:
            calls.append((int(frame[0, 0, 0]), threshold))
            return [{"box": [1, 2, 11, 12], "score": 0.91, "mask": None}]

    daemon = Daemon()

    class Session:
        def __enter__(self) -> Daemon:
            lifecycle["entered"] += 1
            return daemon

        def __exit__(self, *_args: Any) -> None:
            lifecycle["exited"] += 1

    class Client:
        def persistent_session(self) -> Session:
            lifecycle["sessions"] += 1
            return Session()

    client = Client()

    class Runtime:
        def ltx_python(self) -> str:
            return r"F:\local-ltx\python.exe"

        def ltx_client(self, weights_root: str | Path, python_executable: str) -> Client:
            assert weights_root == "weights-root"
            assert python_executable == r"F:\local-ltx\python.exe"
            return client

    detector = RfdetrDetector.load_verified(
        "weights-root",
        device="cuda",
        local_runtime=Runtime(),
    )
    first = np.full((16, 20, 3), 4, dtype=np.uint8)
    second = np.full((16, 20, 3), 9, dtype=np.uint8)

    class CpuTensor:
        def contiguous(self) -> "CpuTensor":
            return self

        def numpy(self) -> np.ndarray:
            return second

    class CudaTensor:
        dtype = "uint8"
        ndim = 3
        shape = (16, 20, 3)
        device = SimpleNamespace(type="cuda")

        def detach(self) -> "CudaTensor":
            return self

        def to(self, *, device: str, non_blocking: bool = False) -> CpuTensor:
            assert device == "cpu"
            assert non_blocking is False
            return CpuTensor()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(uint8="uint8"))

    first_result = detector.detect(14, first, threshold=0.31)
    second_result = detector.detect(15, CudaTensor(), threshold=0.42)

    assert detector.detector_backend == "rfdetr_worker"
    assert [item.kind for item in first_result] == ["mosaic_ltx"]
    assert [item.frame_index for item in first_result] == [14]
    assert [item.frame_index for item in second_result] == [15]
    assert calls == [(4, 0.31), (9, 0.42)]
    assert lifecycle == {"entered": 1, "exited": 0, "sessions": 1}
    detector.close()
    assert lifecycle == {"entered": 1, "exited": 1, "sessions": 1}
    detector.close()
    assert lifecycle == {"entered": 1, "exited": 1, "sessions": 1}


def test_verified_detector_fails_closed_without_onnx_torch_or_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nirmal.scanner.detector.inspect_rfdetr_artifact", lambda *_args, **_kwargs: _verified_artifact())
    monkeypatch.setattr("nirmal.scanner.detector._load_onnx_runner", lambda *_args, **_kwargs: None)
    _block_host_rfdetr_import(monkeypatch)

    with pytest.raises(DetectorGateError, match="no verified local worker backend"):
        RfdetrDetector.load_verified(
            "weights-root",
            device="cuda",
            local_runtime=SimpleNamespace(ltx_python=lambda: None),
        )


def test_v2_default_detector_loader_forwards_local_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict[str, Any] = {}
    runtime = object()

    def fake_load_verified(weights_root: str, **kwargs: Any) -> object:
        observed["weights_root"] = weights_root
        observed.update(kwargs)
        return object()

    monkeypatch.setattr(RfdetrDetector, "load_verified", fake_load_verified)

    v2_executor._default_load_detector("weights-root", "cuda", "temp-root", local_runtime=runtime)

    assert observed == {
        "weights_root": "weights-root",
        "device": "cuda",
        "temp_dir": "temp-root",
        "local_runtime": runtime,
    }


def test_v2_scan_closes_detector_when_scan_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import nirmal.scanner as scanner_module
    import nirmal.api.jobs as jobs_module

    class Detector:
        closed = 0

        def close(self) -> None:
            self.closed += 1

    detector = Detector()
    monkeypatch.setattr(jobs_module, "_resolve_scan_device", lambda _settings: "cpu")
    monkeypatch.setattr(v2_executor, "_release_cuda_memory", lambda: None)
    monkeypatch.setattr(
        scanner_module,
        "probe_media",
        lambda _source: SimpleNamespace(
            frame_count=1,
            video_stream=SimpleNamespace(width=16, height=16),
        ),
    )

    def fail_scan(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("scanner failed after detector startup")

    runtime = SimpleNamespace(
        manifest=SimpleNamespace(non_commercial_accepted=lambda: False),
        restoration_status=lambda _settings: SimpleNamespace(
            ready=True,
            reason_code=None,
            weights_root=str(tmp_path),
            python_executable=None,
        ),
    )
    bindings = v2_executor.V2StageBindings(
        load_detector=lambda *_args, **_kwargs: detector,
        scan_video=fail_scan,
    )
    executor = v2_executor.ProductionV2Executor(SimpleNamespace(), runtime=runtime, bindings=bindings)
    ctx = SimpleNamespace(
        job_id="wave8-detector-close",
        source=tmp_path / "source.mp4",
        workdir=tmp_path,
        request={
            "performance_mode": "balanced",
            "restoration_settings": {"model_id": "kiyo-v4"},
        },
        control=SimpleNamespace(boundary=lambda _stage: None, stop_requested=lambda: False, check=lambda *_a, **_k: None),
        telemetry=SimpleNamespace(report=lambda *_a, **_k: None),
        metrics={},
    )

    with pytest.raises(RuntimeError, match="scanner failed after detector startup"):
        executor._run_restoration(
            ctx,
            SimpleNamespace(frame_count=1, fps=Fraction(24, 1), time_base=Fraction(1, 24)),
        )

    assert detector.closed == 1


def _timeline(
    index: int,
    codec_type: str,
    codec_name: str,
    time_base: Fraction,
    packets: tuple[tuple[int, int, int], ...],
    frame_pts: tuple[int, ...] = (),
    audio_frames: tuple[tuple[int, int], ...] = (),
    sample_rate: int | None = None,
) -> planner._StreamTimeline:
    return planner._StreamTimeline(
        index=index,
        codec_type=codec_type,
        time_base=time_base,
        packets=packets,
        packet_hashes=(),
        frame_pts=frame_pts,
        audio_frames=audio_frames,
        sample_rate=sample_rate,
        codec_name=codec_name,
    )


def _timeline_pair(output_audio_packets: tuple[tuple[int, int, int], ...]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    video_source = _timeline(0, "video", "h264", Fraction(1, 90000), ((0, 0, 3000),), (0, 3000))
    video_output = _timeline(0, "video", "h264", Fraction(1, 90000), ((0, 0, 3000),), (0, 3000))
    source_audio = _timeline(
        1,
        "audio",
        "aac",
        Fraction(1, 48000),
        ((0, 0, 1024), (1024, 1024, 1024)),
        audio_frames=((0, 1024), (1024, 1024)),
        sample_rate=48000,
    )
    output_audio = _timeline(
        1,
        "audio",
        "aac",
        Fraction(1, 48000),
        output_audio_packets,
        audio_frames=((0, 1024), (1024, 1024)),
        sample_rate=48000,
    )
    return (video_source, source_audio), (video_output, output_audio)


def _mock_audio_timeline(
    monkeypatch: pytest.MonkeyPatch,
    source_streams: tuple[Any, ...],
    output_streams: tuple[Any, ...],
    *,
    output_hashes: tuple[str, ...] = ("decoded-0", "decoded-1"),
) -> None:
    monkeypatch.setattr(
        planner,
        "_probe_stream_timelines",
        lambda path, **_kwargs: source_streams if Path(path).name == "source.mkv" else output_streams,
    )
    monkeypatch.setattr(
        planner,
        "_decoded_audio_frame_hashes",
        lambda path, _stream_index: ("decoded-0", "decoded-1")
        if Path(path).name == "source.mkv"
        else output_hashes,
    )


def test_terminal_aac_duration_tolerance_requires_identical_samples_and_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_streams, output_streams = _timeline_pair(((0, 0, 1024), (1024, 1024, 2048)))
    _mock_audio_timeline(monkeypatch, source_streams, output_streams)

    assert planner.verify_full_stream_output(source_path="source.mkv", output_path="output.mkv") == ()


def test_interior_aac_packet_duration_remains_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_streams, output_streams = _timeline_pair(((0, 0, 2048), (1024, 1024, 1024)))
    _mock_audio_timeline(monkeypatch, source_streams, output_streams)

    reasons = planner.verify_full_stream_output(source_path="source.mkv", output_path="output.mkv")

    assert "output_audio_0_duration_exceeds_one_output_tick_at_packet_0" in reasons


def test_terminal_aac_duration_tolerance_rejects_different_decoded_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_streams, output_streams = _timeline_pair(((0, 0, 1024), (1024, 1024, 2048)))
    _mock_audio_timeline(monkeypatch, source_streams, output_streams, output_hashes=("changed-0", "changed-1"))

    reasons = planner.verify_full_stream_output(source_path="source.mkv", output_path="output.mkv")

    assert "output_audio_0_decoded_samples_differ_from_source" in reasons
    assert "output_audio_0_duration_exceeds_one_output_tick_at_packet_1" in reasons


@pytest.mark.parametrize(
    ("vram_tier", "cap_percent", "total_vram", "peak_vram", "expected_cap"),
    [
        ("TIER_12GB_RTX4070", 50, 12 * 1024**3, 7 * 1024**3, 6 * 1024**3),
        ("TIER_6GB_RTX3060", 90, 8 * 1024**3, 6 * 1024**3, int(6 * 1024**3 * 0.9)),
    ],
)
def test_specialist_stage_records_and_logs_vram_cap_exceeded(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    vram_tier: str,
    cap_percent: int,
    total_vram: int,
    peak_vram: int,
    expected_cap: int,
) -> None:
    fake_torch = SimpleNamespace(
        device=lambda _value: SimpleNamespace(type="cuda"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            max_memory_reserved=lambda _device: peak_vram,
            get_device_properties=lambda _device: SimpleNamespace(total_memory=total_vram),
        ),
    )
    monkeypatch.setattr(multi_specialist.importlib, "import_module", lambda _name: fake_torch)
    orchestrator = object.__new__(multi_specialist.MultiSpecialistOrchestrator)
    orchestrator.config = multi_specialist.MultiSpecialistConfig(
        device="cuda:0",
        gpu_memory_cap_percent=cap_percent,
    )
    orchestrator.vram_tier = vram_tier

    with caplog.at_level("WARNING", logger=multi_specialist.__name__):
        metric = orchestrator._stage_metrics("body_mosaic", 1.0, 3)

    assert metric.peak_vram_bytes == peak_vram
    assert metric.vram_cap_exceeded is True
    warning = next(record for record in caplog.records if getattr(record, "vram_cap_exceeded", False))
    assert warning.vram_cap_bytes == expected_cap
