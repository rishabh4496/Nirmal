from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from nirmal.api import v2_executor
from nirmal.core.models_v2 import RestorationSettings
from nirmal.engines.kiyo_v4_engine import _chunk_plan
from nirmal.restore.multi_specialist import FrameRegions, MultiSpecialistConfig, MultiSpecialistOrchestrator
from nirmal.scanner.types import Box, ScanSpan


def test_restoration_trim_fields_validate_strict_ranges_and_keep_defaults_unchanged() -> None:
    defaults = RestorationSettings().model_dump(mode="json")
    assert "trim_range_frames" not in defaults
    assert "excluded_frame_ranges" not in defaults

    parsed = RestorationSettings.model_validate_json(
        '{"trim_range_frames":[2,8],"excluded_frame_ranges":[[4,5]]}'
    )
    assert parsed.trim_range_frames == (2, 8)
    assert parsed.excluded_frame_ranges == [(4, 5)]

    for invalid in (
        '{"trim_range_frames":[true,8]}',
        '{"trim_range_frames":[8,2]}',
        '{"excluded_frame_ranges":[[4,false]]}',
        '{"excluded_frame_ranges":[[5,4]]}',
    ):
        with pytest.raises(ValueError):
            RestorationSettings.model_validate_json(invalid)


def test_trim_and_excluded_ranges_split_target_spans_inclusive() -> None:
    span = ScanSpan(
        span_id="target",
        start_frame=0,
        end_frame=9,
        kind="mosaic_ltx",
        state="detected",
        shot_id=0,
        confidence=0.9,
        rois=tuple((index, Box(1, 2, 8, 9)) for index in range(10)),
    )
    result = v2_executor._filter_target_spans_by_frame_ranges(
        (span,),
        frame_count=10,
        trim_range_frames=(2, 8),
        excluded_frame_ranges=((4, 5),),
    )

    assert [(item.start_frame, item.end_frame) for item in result] == [(2, 3), (6, 8)]
    assert [frame for item in result for frame, _box in item.rois] == [2, 3, 6, 7, 8]


def test_specialist_stream_window_obeys_256_mib_rgb24_cap() -> None:
    window = v2_executor._specialist_stream_window_frames(3840, 2160)
    assert window == 10
    assert window * 3840 * 2160 * 3 <= 256 * 1024 * 1024
    assert v2_executor._specialist_stream_window_frames(1920, 1080) >= 16


def test_kiyo_chunk_plan_scales_budget_by_configured_gpu_fraction() -> None:
    uncapped = _chunk_plan(100, 256, 256, "cuda:0", 12 * 1024**3)
    capped = _chunk_plan(100, 256, 256, "cuda:0", 12 * 1024**3, gpu_memory_cap_percent=50)
    assert capped[0] < uncapped[0]


def test_kiyo_alignment_padding_preserves_native_pixels_without_resampling() -> None:
    from nirmal.engines.kiyo_v4_engine import _fit_to_canvas

    source = np.arange(1 * 259 * 319 * 3, dtype=np.uint8).reshape(1, 259, 319, 3)
    canvas, (source_h, source_w, top, left, canvas_h, canvas_w) = _fit_to_canvas(np, None, source)

    assert canvas.shape == (1, 320, 320, 3)
    assert (source_h, source_w, top, left, canvas_h, canvas_w) == (259, 319, 30, 0, 320, 320)
    np.testing.assert_array_equal(canvas[:, top : top + source_h, left : left + source_w], source)


def test_nvenc_cuda_input_moves_to_the_encoder_ordinal() -> None:
    from nirmal.adapters.gpu_video import NvencCudaEncoder

    transfers: list[tuple[str, bool]] = []

    class FakeTensor:
        def __init__(self, shape: tuple[int, ...], device_index: int) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = "uint8"
            self.device = SimpleNamespace(type="cuda", index=device_index)

        def to(self, device: str, *, non_blocking: bool):
            transfers.append((device, non_blocking))
            return FakeTensor(self.shape, int(device.partition(":")[2]))

        def permute(self, *_dims):
            return self

        def contiguous(self):
            return self

    class FakeTorch:
        float16 = "float16"
        float32 = "float32"
        float64 = "float64"
        uint8 = "uint8"

        @staticmethod
        def is_tensor(value) -> bool:
            return isinstance(value, FakeTensor)

        @staticmethod
        def full(shape, _value, *, dtype, device):
            device_index = device.index if isinstance(device, SimpleNamespace) else int(device.partition(":")[2])
            return FakeTensor(shape, int(device_index))

        @staticmethod
        def cat(_items, *, dim):
            return FakeTensor((2, 2, 4), 1)

    encoder = object.__new__(NvencCudaEncoder)
    encoder._torch = FakeTorch()
    encoder._gpu_id = 1
    encoder.width = 2
    encoder.height = 2

    encoder._argb_cuda(FakeTensor((3, 2, 2), 0))

    assert transfers == [("cuda:1", True)]


def test_multi_specialist_passthrough_does_not_clone_unselected_frames() -> None:
    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]
    regions = tuple(FrameRegions(index, (), 0) for index in range(len(frames)))
    emitted: list[np.ndarray] = []
    orchestrator = MultiSpecialistOrchestrator(
        MultiSpecialistConfig(device="cpu", performance_mode="balanced"),
        memory_cleanup_hook=lambda: None,
    )

    result = orchestrator.restore_frames_to_sink(frames, regions, lambda _index, frame: emitted.append(frame))

    assert result["frames_written"] == 3
    assert all(actual is expected for actual, expected in zip(emitted, frames, strict=True))


@pytest.mark.parametrize(
    ("hinted_frames", "frame_count", "frame_bytes", "width", "height"),
    [(0, 129, 8 * 8 * 3, 8, 8), (2, 2, 200 * 1024 * 1024, 10_000, 6_667)],
)
def test_executor_switches_to_bounded_streaming_on_bad_hint_or_byte_cap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    hinted_frames: int,
    frame_count: int,
    frame_bytes: int,
    width: int,
    height: int,
) -> None:
    monkeypatch.setitem(sys.modules, "av", ModuleType("av"))
    container_calls: list[tuple[int, ...]] = []
    restored_window_sizes: list[int] = []

    class FakeRgb:
        def __init__(self, value: int) -> None:
            self.nbytes = frame_bytes
            self.value = value

    class FakeFrame:
        def __init__(self, value: int) -> None:
            self.value = value

        def to_ndarray(self, *, format: str) -> FakeRgb:
            assert format == "rgb24"
            return FakeRgb(self.value)

    class FakeContainer:
        def __init__(self) -> None:
            codec_context = SimpleNamespace(thread_type=None, width=width, height=height)
            stream = SimpleNamespace(
                codec_context=codec_context,
                frames=hinted_frames,
                width=width,
                height=height,
            )
            self.streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def decode(self, _stream):
            container_calls.append(tuple(range(frame_count)))
            return [FakeFrame(index) for index in range(frame_count)]

    monkeypatch.setattr(v2_executor, "_open_v2_video_container", lambda *_args, **_kwargs: FakeContainer())

    class FakeOrchestrator:
        def __init__(self, *, config, face_identity_refiner, local_runtime=None) -> None:
            assert config.gpu_memory_cap_percent == 60
            assert face_identity_refiner is None

        def restore_frames_to_sink(self, frames, _regions, sink, *, cancel_check=None):
            restored_window_sizes.append(len(frames))
            for index, frame in enumerate(frames):
                sink(index, frame)
            return {"frames_written": len(frames)}

    monkeypatch.setattr(
        "nirmal.restore.multi_specialist.MultiSpecialistOrchestrator", FakeOrchestrator
    )
    roi = SimpleNamespace(frame=0, x0=0, y0=0, x1=2, y1=2)
    manifest = SimpleNamespace(
        spans=(SimpleNamespace(kind="mosaic_ltx", start_frame=0, end_frame=frame_count - 1, rois=(roi,)),)
    )
    emitted: dict[int, FakeRgb] = {}

    result = v2_executor._restore_with_optional_specialist_adapter(
        lambda **_kwargs: pytest.fail("the specialist adapter must process selected spans"),
        restore_kwargs={
            "manifest": manifest,
            "source_path": tmp_path / "source.mkv",
            "device": "cpu",
            "frame_sink": emitted.__setitem__,
            "config": SimpleNamespace(strength=1.0),
        },
        specialist_kwargs={
            "performance_mode": "turbo_trt",
            "restore_general_enabled": True,
            "coverage_mode": "auto_spans",
            "gpu_memory_cap_percent": 60,
        },
    )

    assert result.status == "completed"
    assert len(container_calls) == 2
    assert len(emitted) == frame_count
    assert all(size <= 128 for size in restored_window_sizes)
    if frame_bytes * frame_count > 256 * 1024 * 1024:
        assert restored_window_sizes == [1, 1]


def test_image_restorer_forwards_enabled_loras_to_unified_ltx() -> None:
    from nirmal.restore.image_restorer import ImageRestoreConfig, _multi_specialist_config

    cfg = _multi_specialist_config(
        ImageRestoreConfig(
            restoration_model_id="kiyo-ltx-v1.2",
            lora_modules=(
                {"path": "C:\\models\\verified.safetensors", "enabled": True, "strength": 0.7},
                {"path": "C:\\models\\disabled.safetensors", "enabled": False, "strength": 1.0},
            ),
        )
    )

    assert cfg.unified_ltx_subject is True
    assert cfg.adapter_path == "C:\\models\\verified.safetensors"
    assert cfg.lora_modules == (("C:\\models\\verified.safetensors", 0.7),)


def test_image_restorer_reports_lora_when_kiyo_v4_route_cannot_apply_it(caplog: pytest.LogCaptureFixture) -> None:
    from nirmal.restore.image_restorer import ImageRestoreConfig, _multi_specialist_config

    cfg = _multi_specialist_config(
        ImageRestoreConfig(
            restoration_model_id="kiyo-v4",
            lora_modules=({"path": "C:\\models\\verified.safetensors", "enabled": True, "strength": 0.7},),
        )
    )
    orchestrator = MultiSpecialistOrchestrator(cfg, memory_cleanup_hook=lambda: None)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    orchestrator.restore_frames_to_sink(
        [frame], (FrameRegions(0, (), 0),), lambda *_args: None
    )

    assert "were not applied" in caplog.text
