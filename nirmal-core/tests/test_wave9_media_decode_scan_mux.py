from __future__ import annotations

import importlib
import io
import sys
import types
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from av.video.reformatter import Colorspace
from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc

from nirmal.scanner.detector import DetectorArtifact, _OnnxRfdetrRunner, detect_mosaic_regions_fast
from nirmal.scanner.scan import iter_pyav_rgb_frames
from nirmal.upscale.decode import iter_windows
from nirmal.restore.decode import iter_frame_range
from nirmal.adapters.gpu_video import VideoColorMetadata, VideoStreamMetadata, _iter_pynv, _probe_frame_stamps
from nirmal.muxer import frame_mux
from nirmal.muxer.frame_mux import FrameMuxConfig, FrameMuxStatus, ReplacementFrameStore, mux_video_with_replacements
from nirmal.upscale.media_plumbing import MediaPlumbingError, encode_part
from nirmal.upscale.segmentation import PartSpec


def _write_indexable_clip(
    path: Path,
    frame_count: int = 180,
    gop: int = 12,
    *,
    width: int = 32,
    height: int = 32,
    pixel_format: str = "yuv420p",
    color_tags: tuple[int, int, int, int] = (
        int(ColorPrimaries.BT709),
        int(ColorTrc.BT709),
        int(Colorspace.ITU709),
        int(ColorRange.MPEG),
    ),
) -> None:
    if "libx264" not in av.codecs_available:
        pytest.skip("PyAV libx264 encoder is required for keyframe seek regression fixtures")
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = pixel_format
        (
            stream.codec_context.color_primaries,
            stream.codec_context.color_trc,
            stream.codec_context.colorspace,
            stream.codec_context.color_range,
        ) = color_tags
        stream.codec_context.color_primaries = int(ColorPrimaries.BT709)
        stream.codec_context.color_trc = int(ColorTrc.BT709)
        stream.codec_context.colorspace = int(Colorspace.ITU709)
        stream.codec_context.color_range = int(ColorRange.MPEG)
        stream.codec_context.options = {
            "preset": "ultrafast",
            "crf": "0",
            "x264-params": f"keyint={gop}:min-keyint={gop}:scenecut=0",
        }
        for index in range(frame_count):
            pixels = np.empty((height, width, 3), dtype=np.uint8)
            pixels[..., 0] = (index * 31) % 256
            pixels[..., 1] = (index * 17) % 256
            pixels[..., 2] = (index * 7) % 256
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 24)
            frame.color_primaries, frame.color_trc, frame.colorspace, frame.color_range = color_tags
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def _decoded_rgb(path: Path) -> list[np.ndarray]:
    with av.open(str(path), mode="r") as container:
        stream = container.streams.video[0]
        return [frame.reformat(format="rgb24").to_ndarray() for frame in container.decode(stream)]


def _write_hdr10_clip(path: Path) -> None:
    if "ffv1" not in av.codecs_available:
        pytest.skip("PyAV FFV1 encoder is required for a real 10-bit HDR source fixture")
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("ffv1", rate=24)
        stream.codec_context.width = 64
        stream.codec_context.height = 32
        stream.codec_context.pix_fmt = "yuv420p10le"
        stream.codec_context.color_primaries = int(ColorPrimaries.BT2020)
        stream.codec_context.color_trc = int(ColorTrc.SMPTE2084)
        stream.codec_context.colorspace = int(Colorspace.BT2020)
        stream.codec_context.color_range = int(ColorRange.MPEG)
        for index in range(4):
            pixels = np.full((32, 64, 3), 2000 + index * 100, dtype=np.uint16)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb48le").reformat(format="yuv420p10le")
            frame.pts = index
            frame.time_base = Fraction(1, 24)
            frame.color_primaries = int(ColorPrimaries.BT2020)
            frame.color_trc = int(ColorTrc.SMPTE2084)
            frame.colorspace = int(Colorspace.BT2020)
            frame.color_range = int(ColorRange.MPEG)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


class _DecodeStats:
    def __init__(self, *, fail_nonzero_seek: bool = False) -> None:
        self.decoded = 0
        self.converted = 0
        self.seeks = 0
        self.fail_nonzero_seek = fail_nonzero_seek


class _CountingFrame:
    def __init__(self, frame: object, stats: _DecodeStats) -> None:
        self._frame = frame
        self._stats = stats

    def __getattr__(self, name: str) -> object:
        return getattr(self._frame, name)

    def reformat(self, *args: object, **kwargs: object) -> _CountingFrame:
        reformatted = self._frame.reformat(*args, **kwargs)
        return _CountingFrame(reformatted, self._stats)

    def to_ndarray(self, *args: object, **kwargs: object) -> np.ndarray:
        self._stats.converted += 1
        return self._frame.to_ndarray(*args, **kwargs)


class _CountingContainer:
    def __init__(self, inner: object, stats: _DecodeStats) -> None:
        self._inner = inner
        self._stats = stats

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    def __enter__(self) -> _CountingContainer:
        return self

    def __exit__(self, *_: object) -> None:
        self._inner.close()

    def decode(self, *args: object, **kwargs: object):
        for frame in self._inner.decode(*args, **kwargs):
            self._stats.decoded += 1
            yield _CountingFrame(frame, self._stats)

    def seek(self, *args: object, **kwargs: object) -> object:
        self._stats.seeks += 1
        if self._stats.fail_nonzero_seek and args and int(args[0]) != 0:
            raise OSError("test requested a sequential fallback")
        return self._inner.seek(*args, **kwargs)


def _count_pyav_io(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_nonzero_seek: bool = False,
) -> _DecodeStats:
    stats = _DecodeStats(fail_nonzero_seek=fail_nonzero_seek)
    real_open = av.open

    def counted_open(*args: object, **kwargs: object) -> _CountingContainer:
        return _CountingContainer(real_open(*args, **kwargs), stats)

    monkeypatch.setattr(av, "open", counted_open)
    return stats


class _OnnxSession:
    def get_inputs(self) -> tuple[object, ...]:
        return (SimpleNamespace(name="images"),)

    def get_outputs(self) -> tuple[object, ...]:
        return (SimpleNamespace(name="labels"), SimpleNamespace(name="dets"))

    def run(self, *_: object) -> list[np.ndarray]:
        return [
            np.asarray([[[0.9]]], dtype=np.float32),
            np.asarray([[[0.5, 0.5, 0.5, 0.5]]], dtype=np.float32),
        ]


def test_onnx_runner_accepts_tensor_frames_and_stages_cuda_to_cpu() -> None:
    artifact = DetectorArtifact("w.safetensors", "detector.json", "a", "b", ("mosaic",), 16, None, "test")
    runner = _OnnxRfdetrRunner(artifact, _OnnxSession(), "onnxruntime-cuda")
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")

    for device in devices:
        frame = torch.full((24, 32, 3), 127, dtype=torch.uint8, device=device)
        detections = runner.detect(frame)
        assert len(detections) == 1
        assert detections[0]["class_name"] == "mosaic"
        assert detections[0]["box"] == [8, 6, 24, 18]
        assert detect_mosaic_regions_fast(frame, weights_roots=())["detector_backend"] == "unavailable"


def test_frame_mux_encoder_fallback_422_dimensions_and_hdr_depth_guard() -> None:
    fake_av = SimpleNamespace(
        codecs_available={"h264_nvenc", "h264_mf"},
        codec=SimpleNamespace(Codec=lambda _name, _mode: SimpleNamespace(type="video")),
    )
    assert frame_mux._select_video_encoder(fake_av, "libx264") == "h264_nvenc"
    assert frame_mux._select_video_encoder(fake_av, "hevc") is None
    assert frame_mux._codec_options_for_encoder(
        "h264_nvenc",
        (("preset", "medium"), ("crf", "16")),
    ) == {"preset": "medium", "cq": "16"}

    assert not frame_mux._requires_even_dimensions("yuv422p", 640, 481)
    assert not frame_mux._requires_even_dimensions("yuv422p10le", 640, 481)
    assert frame_mux._requires_even_dimensions("yuv422p10le", 641, 480)
    assert frame_mux._requires_even_dimensions("yuv420p", 640, 481)

    hdr_codec = SimpleNamespace(
        bits_per_raw_sample=10,
        format=SimpleNamespace(name="yuv420p10le", components=()),
        color_trc=16,
    )
    assert frame_mux._hdr_output_error(hdr_codec, "yuv420p") is not None
    assert frame_mux._hdr_output_error(hdr_codec, "yuv420p10le") is None


def test_frame_mux_rejects_real_ten_bit_hdr_before_eight_bit_truncation(tmp_path: Path) -> None:
    source = tmp_path / "hdr10-source.mkv"
    output = tmp_path / "hdr10-8bit-output.mkv"
    _write_hdr10_clip(source)
    with ReplacementFrameStore(expected_hw=(32, 64), expected_frame_count=4) as replacements:
        result = mux_video_with_replacements(
            source_path=source,
            output_path=output,
            replacements=replacements,
            config=FrameMuxConfig(pix_fmt="yuv420p"),
        )
    assert result.status is FrameMuxStatus.FAILED
    assert result.error_code == "hdr_bit_depth_unsupported"
    assert not output.exists()


def test_frame_mux_accepts_even_width_odd_height_yuv422(tmp_path: Path) -> None:
    source = tmp_path / "422-odd-height-source.mkv"
    output = tmp_path / "422-odd-height-output.mkv"
    _write_indexable_clip(source, frame_count=4, width=64, height=33, pixel_format="yuv422p")
    with ReplacementFrameStore(expected_hw=(33, 64), expected_frame_count=4) as replacements:
        result = mux_video_with_replacements(
            source_path=source,
            output_path=output,
            replacements=replacements,
            config=FrameMuxConfig(pix_fmt="yuv422p", codec_options=(("preset", "ultrafast"), ("crf", "0"))),
        )
    assert result.status is FrameMuxStatus.COMPLETED
    assert result.total_video_frames == 4


def test_ffprobe_frame_stamps_parse_compact_streamed_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu_video = importlib.import_module("nirmal.adapters.gpu_video")
    metadata = SimpleNamespace(path="clip.mkv", stream_ordinal=0)
    command_seen: list[str] = []

    class _Process:
        def __init__(self, command: list[str], **_: object) -> None:
            command_seen.extend(command)
            self.stdout = io.StringIO(
                "pts=10|best_effort_timestamp=10|pkt_dts=8|pkt_duration=2|duration=2\n"
                "pts=N/A|best_effort_timestamp=12|pkt_dts=10|pkt_duration=N/A|duration=2\n"
            )

        def wait(self, **_: object) -> int:
            return 0

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(gpu_video, "_tool", lambda *_args: "ffprobe.exe")
    monkeypatch.setattr(gpu_video.subprocess, "Popen", _Process)
    assert _probe_frame_stamps(metadata) == ((10, 8, 2), (12, 10, 2))
    assert "compact=p=0:nk=0" in command_seen
    assert "json" not in command_seen


def test_pynv_video_surfaces_sync_at_batch_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu_video = importlib.import_module("nirmal.adapters.gpu_video")
    sync_calls = 0
    batch_sizes: list[int] = []

    class _Stream:
        def synchronize(self) -> None:
            nonlocal sync_calls
            sync_calls += 1

    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 1

        @staticmethod
        def current_stream(*_: object, **__: object) -> _Stream:
            return _Stream()

    class _Tensor:
        def __init__(self, dtype: object = "uint8") -> None:
            self.device = SimpleNamespace(type="cuda")
            self.dtype = dtype
            self.ndim = 3
            self.shape = (4, 4, 3)

        def permute(self, *_: int) -> _Tensor:
            return self

        def to(self, dtype: object) -> _Tensor:
            return _Tensor(dtype)

        def div_(self, _value: float) -> _Tensor:
            return self

        def record_stream(self, _stream: _Stream) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.uint8 = "uint8"
    fake_torch.float32 = "float32"
    fake_torch.cuda = _Cuda()
    fake_torch.device = lambda *_args: "cuda:0"
    fake_torch.from_dlpack = lambda _value: _Tensor()

    class _Decoded:
        def __init__(self, index: int) -> None:
            self.timestamp = index

    class _Decoder:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.calls = 0

        def get_batch_frames(self, count: int) -> list[_Decoded]:
            batch_sizes.append(count)
            self.calls += 1
            return [_Decoded(0), _Decoded(1), _Decoded(2)] if self.calls == 1 else []

    fake_nvc = types.ModuleType("PyNvVideoCodec")
    fake_nvc.SimpleDecoder = _Decoder
    fake_nvc.OutputColorType = SimpleNamespace(RGB=object())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", fake_nvc)
    monkeypatch.setattr(gpu_video, "_probe_frame_stamps", lambda *_args: ((0, 0, 1), (1, 1, 1), (2, 2, 1)))
    metadata = SimpleNamespace(
        path="clip.mp4",
        stream_ordinal=0,
        time_base=Fraction(1, 24),
        color=VideoColorMetadata(),
    )

    frames = list(_iter_pynv(metadata, device_index=0, ffprobe_path=None, cancel_check=None))
    assert [frame.index for frame in frames] == [0, 1, 2]
    assert batch_sizes == [8, 8]
    assert sync_calls == 1


def test_pynv_high_bit_depth_candidate_routes_to_rgb48_pyav(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu_video = importlib.import_module("nirmal.adapters.gpu_video")
    reader = gpu_video.GpuVideoReader.__new__(gpu_video.GpuVideoReader)
    reader.metadata = SimpleNamespace(bit_depth=10)
    reader.output_device = "cpu"
    reader.device_index = 0
    reader.cancel_check = None
    called: list[str] = []

    def pyav_backend(*_args: object, **_kwargs: object):
        called.append("pyav")
        return iter(())

    monkeypatch.setattr(gpu_video, "_iter_pyav", pyav_backend)
    monkeypatch.setattr(gpu_video, "_iter_pynv", lambda *_args, **_kwargs: pytest.fail("uint8 NVDEC path used"))
    assert list(reader._iter_candidate("pynvcodec")) == []
    assert called == ["pyav"]


def test_pynv_metadata_infers_ten_bit_from_yuv420p10le() -> None:
    gpu_video = importlib.import_module("nirmal.adapters.gpu_video")
    metadata = gpu_video.parse_stream_metadata(
        "clip.mkv",
        [
            {
                "index": 0,
                "codec_type": "video",
                "width": 64,
                "height": 48,
                "pix_fmt": "yuv420p10le",
                "time_base": "1/90000",
                "avg_frame_rate": "24/1",
            }
        ],
    )
    assert metadata.bit_depth == 10


def test_upscale_window_seek_is_bit_exact_and_skips_prefix_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "upscale-seek.mkv"
    _write_indexable_clip(clip)
    with av.open(str(clip), mode="r") as container:
        stream = container.streams.video[0]
        expected_window = [
            frame.reformat(
                format="rgb24",
                src_colorspace=Colorspace.ITU709,
                dst_colorspace=Colorspace.ITU709,
            ).to_ndarray()
            for frame_index, frame in enumerate(container.decode(stream))
            if 78 <= frame_index < 85
        ]
    stats = _count_pyav_io(monkeypatch)

    windows = iter_windows(str(clip), window_size=3, context=2, start_frame=80)
    window, identities, frames = next(windows)
    windows.close()

    assert window.start == 80
    assert window.end == 83
    assert [identity.index for identity in identities] == list(range(78, 85))
    assert all(np.array_equal(actual, reference) for actual, reference in zip(frames, expected_window, strict=True))
    assert stats.seeks >= 1
    assert stats.decoded < 180 // 4


def test_encode_part_passes_its_owned_start_frame_into_the_seekable_decoder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "encode-part-seek.mkv"
    _write_indexable_clip(clip)
    with av.open(str(clip), mode="r") as container:
        stream = container.streams.video[0]
        pts = [int(frame.pts) for frame in container.decode(stream)]
        assert stream.time_base is not None
        spec = PartSpec(
            start_frame=80,
            end_frame=82,
            first_pts=pts[80],
            last_pts=pts[82],
            time_base_num=stream.time_base.numerator,
            time_base_den=stream.time_base.denominator,
            context_before=2,
            context_after=2,
        )
    media_plumbing = importlib.import_module("nirmal.upscale.media_plumbing")
    calls: list[dict[str, object]] = []

    def no_windows(_path: str, **kwargs: object):
        calls.append(dict(kwargs))
        return iter(())

    class _Adapter:
        def capabilities(self) -> SimpleNamespace:
            return SimpleNamespace(temporal_context=0)

    monkeypatch.setattr(media_plumbing, "iter_windows", no_windows)
    with pytest.raises(MediaPlumbingError, match="Encoded 0 frames"):
        encode_part(clip, spec, tmp_path / "empty-part.mkv", adapter=_Adapter())
    assert calls[0]["start_frame"] == 80


def test_restore_range_seek_is_bit_exact_and_skips_prefix_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "restore-seek.mkv"
    _write_indexable_clip(clip)
    expected = _decoded_rgb(clip)
    stats = _count_pyav_io(monkeypatch)

    decoded = list(iter_frame_range(clip, 80, 83))

    assert [index for index, _ in decoded] == [80, 81, 82, 83]
    assert all(np.array_equal(frame, expected[index]) for index, frame in decoded)
    assert stats.seeks >= 1
    assert stats.decoded < len(expected) // 4


def test_restore_range_falls_back_to_sequential_decode_when_seek_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "restore-seek-fallback.mkv"
    _write_indexable_clip(clip)
    expected = _decoded_rgb(clip)
    stats = _count_pyav_io(monkeypatch, fail_nonzero_seek=True)

    decoded = list(iter_frame_range(clip, 80, 83))

    assert [index for index, _ in decoded] == [80, 81, 82, 83]
    assert all(np.array_equal(frame, expected[index]) for index, frame in decoded)
    assert stats.seeks >= 2
    assert stats.decoded > 80


def test_scanner_fine_pass_skips_rgb_conversion_and_seeks_large_gaps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "fine-scan-selective.mkv"
    _write_indexable_clip(clip)
    expected = _decoded_rgb(clip)
    stats = _count_pyav_io(monkeypatch)

    samples = {2, 140, 145}
    decoded = list(
        iter_pyav_rgb_frames(
            clip,
            0,
            rgb_frame_indices=samples,
            expected_frame_count=len(expected),
        )
    )

    assert [index for index, _ in decoded] == list(range(len(expected)))
    assert [index for index, frame in decoded if frame is not None] == sorted(samples)
    assert all(
        np.array_equal(frame, expected[index])
        for index, frame in decoded
        if frame is not None
    )
    assert stats.converted == len(samples)
    assert stats.seeks >= 1
    assert stats.decoded < len(expected) // 4
