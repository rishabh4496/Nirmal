from __future__ import annotations

import json
import os
import statistics
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nirmal.core.models_v2 import ConvertSettings
from nirmal.convert import encoder
from nirmal.engines.blur_restorer import (
    BlurRestoreConfig,
    BlurRestorerClient,
    _accumulate_weighted_tile,
    _cosine_axis_weights,
    _resolve_checkpoint,
    _tile_starts,
)
from nirmal.model_paths import default_models_root
from nirmal.upscale.contract import FrameIdentity, StreamGeometry, WindowSpec
from nirmal.upscale.spandrel_adapter import create_spandrel_adapter


def benchmark_wave8_gpu_hotpaths() -> None:
    """Run the reproducible interleaved RTX 4070 before/after hot-path timing."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Wave 8 GPU benchmark")
    source_path = Path(r"F:\sample mosaic\First video mosaic revised.mp4")
    ffmpeg = Path(r"D:\ffmpeg\bin\ffmpeg.exe")
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-vf",
        r"select=eq(n\,30),scale=1280:720",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    raw = subprocess.run(command, check=True, capture_output=True, timeout=120).stdout
    frame = np.frombuffer(raw, dtype=np.uint8).reshape(720, 1280, 3).copy()

    def measure(callable_) -> tuple[list[float], np.ndarray]:
        callable_()
        torch.cuda.synchronize()
        durations: list[float] = []
        result: np.ndarray | None = None
        for _ in range(5):
            started = time.perf_counter()
            result = callable_()
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - started)
        assert result is not None
        return durations, result

    restorer = BlurRestorerClient(
        BlurRestoreConfig(
            backend="restormer_defocus",
            passes=1,
            detail_enhance_strength=0.0,
            tile_size=384,
            tile_overlap=32,
            tile_batch_size=4,
            heavy_blur_multiscale=False,
            device="cuda",
        ),
        model_path=_resolve_checkpoint("restormer_defocus"),
    )
    try:
        restormer_before, before_pixels = measure(lambda: _cpu_blended_restormer_reference(restorer, frame))
        restormer_after, after_pixels = measure(lambda: restorer._infer_tiled(frame))
    finally:
        restorer.close()

    geometry = StreamGeometry(
        width=1280,
        height=720,
        pix_fmt="rgb24",
        color_primaries="bt709",
        color_transfer="bt709",
        color_space="bt709",
        color_range="jpeg",
        fps_num=24,
        fps_den=1,
        frame_count=1,
        time_base_num=1,
        time_base_den=24,
    )
    adapter = create_spandrel_adapter(
        "fast.span", default_models_root() / "upscale", geometry, device="cuda", precision="auto"
    )
    identity = FrameIdentity(index=0, pts=0, time_base_num=1, time_base_den=24)
    window = WindowSpec(start=0, end=1, context_before=0, context_after=0)

    def old_spandrel_path() -> np.ndarray:
        image = torch.from_numpy(frame.copy()).permute(2, 0, 1).unsqueeze(0).to(device="cuda", dtype=torch.float32)
        result = adapter.restore_tensor_batch(image.div(255.0))
        return (
            result[0]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .permute(1, 2, 0)
            .numpy()
        )

    def new_spandrel_path() -> np.ndarray:
        return adapter.process_window([frame], window, [identity])[0].pixels

    span_before, span_before_pixels = measure(old_spandrel_path)
    span_after, span_after_pixels = measure(new_spandrel_path)

    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "frame": {"index": 30, "shape": list(frame.shape)},
                "restormer": {
                    "before_seconds": restormer_before,
                    "before_median_seconds": statistics.median(restormer_before),
                    "after_seconds": restormer_after,
                    "after_median_seconds": statistics.median(restormer_after),
                    "max_diff": int(np.abs(after_pixels.astype(np.int16) - before_pixels.astype(np.int16)).max()),
                },
                "spandrel_4x": {
                    "before_seconds": span_before,
                    "before_median_seconds": statistics.median(span_before),
                    "after_seconds": span_after,
                    "after_median_seconds": statistics.median(span_after),
                    "max_diff": int(np.abs(span_after_pixels.astype(np.int16) - span_before_pixels.astype(np.int16)).max()),
                    "output_shape": list(span_after_pixels.shape),
                },
            },
            indent=2,
        )
    )


def _cpu_blended_restormer_reference(client: BlurRestorerClient, image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    tile_height = min(client.config.tile_size, height)
    tile_width = min(client.config.tile_size, width)
    y_starts = _tile_starts(height, tile_height, min(client.config.tile_overlap, tile_height - 1))
    x_starts = _tile_starts(width, tile_width, min(client.config.tile_overlap, tile_width - 1))
    tiles: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for yi, top in enumerate(y_starts):
        y_weights = _cosine_axis_weights(top, tile_height, y_starts, yi)
        for xi, left in enumerate(x_starts):
            x_weights = _cosine_axis_weights(left, tile_width, x_starts, xi)
            tiles.append((top, left, y_weights, x_weights, image[top : top + tile_height, left : left + tile_width]))

    accumulation = np.zeros((height, width, 3), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    batch_size = client.config.tile_batch_size
    for start in range(0, len(tiles), batch_size):
        tile_batch = tiles[start : start + batch_size]
        predictions = client._infer_tiles([tile[4] for tile in tile_batch])
        for (top, left, y_weights, x_weights, _source), prediction in zip(tile_batch, predictions):
            _accumulate_weighted_tile(
                accumulation,
                weight_sum,
                prediction,
                top,
                left,
                y_weights,
                x_weights,
            )
    return np.rint(np.clip(accumulation / weight_sum[..., None], 0.0, 255.0)).astype(np.uint8)


def test_restormer_cuda_overlap_blend_matches_cpu_reference() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the Restormer hot-path comparison")
    try:
        checkpoint = _resolve_checkpoint("restormer_defocus")
    except FileNotFoundError:
        pytest.skip("single_image_defocus_deblurring.pth is not installed locally")

    client = BlurRestorerClient(
        BlurRestoreConfig(
            backend="restormer_defocus",
            passes=1,
            detail_enhance_strength=0.0,
            tile_size=128,
            tile_overlap=32,
            tile_batch_size=2,
            heavy_blur_multiscale=False,
            device="cuda",
        ),
        model_path=checkpoint,
    )
    try:
        rng = np.random.default_rng(813)
        image = rng.integers(0, 256, size=(160, 192, 3), dtype=np.uint8)
        expected = _cpu_blended_restormer_reference(client, image)
        actual = client._infer_tiled(image)
        max_diff = int(np.abs(actual.astype(np.int16) - expected.astype(np.int16)).max())
        assert max_diff <= 1
    finally:
        client.close()


def test_spandrel_gpu_quantization_matches_cpu_reference() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the Spandrel hot-path comparison")

    geometry = StreamGeometry(
        width=96,
        height=64,
        pix_fmt="rgb24",
        color_primaries="bt709",
        color_transfer="bt709",
        color_space="bt709",
        color_range="jpeg",
        fps_num=24,
        fps_den=1,
        frame_count=1,
        time_base_num=1,
        time_base_den=24,
    )
    adapter = create_spandrel_adapter(
        "fast.span",
        default_models_root() / "upscale",
        geometry,
        device="cuda",
        precision="auto",
    )
    rng = np.random.default_rng(814)
    frame = rng.integers(0, 256, size=(geometry.height, geometry.width, 3), dtype=np.uint8)
    image = torch.from_numpy(frame.copy()).permute(2, 0, 1).unsqueeze(0).to(device="cuda", dtype=torch.float32)
    image = image.div(255.0).contiguous(memory_format=torch.channels_last)
    float_output = adapter.restore_tensor_batch(image)
    expected = (
        float_output[0]
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )
    identity = FrameIdentity(index=0, pts=0, time_base_num=1, time_base_den=24)
    output = adapter.process_window(
        [frame],
        WindowSpec(start=0, end=1, context_before=0, context_after=0),
        [identity],
    )[0].pixels
    max_diff = int(np.abs(output.astype(np.int16) - expected.astype(np.int16)).max())
    assert max_diff <= 1


def test_preview_model_cache_reuses_across_clip_resolutions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nirmal.api import preview

    created: list[object] = []

    class Adapter:
        def __init__(self, geometry: StreamGeometry) -> None:
            self.geometry = geometry

        def set_input_geometry(self, geometry: StreamGeometry) -> None:
            self.geometry = geometry

    def create_adapter(_model_id: str, _root: Path, geometry: StreamGeometry) -> Adapter:
        adapter = Adapter(geometry)
        created.append(adapter)
        return adapter

    monkeypatch.setattr("nirmal.upscale.spandrel_adapter.create_spandrel_adapter", create_adapter)
    cache = preview._PreviewCache()
    first_geometry = StreamGeometry(
        width=320,
        height=180,
        pix_fmt="rgb24",
        color_primaries=None,
        color_transfer=None,
        color_space=None,
        color_range="jpeg",
        fps_num=1,
        fps_den=1,
        frame_count=1,
        time_base_num=1,
        time_base_den=1,
    )
    second_geometry = replace(first_geometry, width=1280, height=720)
    first = cache.adapter("fast.span", tmp_path, 320, 180, first_geometry)
    second = cache.adapter("fast.span", tmp_path, 1280, 720, second_geometry)

    assert first is second
    assert len(created) == 1
    assert first.geometry is second_geometry


@pytest.mark.parametrize(
    ("codec", "encoder_name", "pixel_format"),
    [("hevc", "libkvazaar", "yuv420p"), ("h264", "libopenh264", "yuv420p")],
)
def test_lgpl_cpu_encoder_fallback_writes_real_mp4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    codec: str,
    encoder_name: str,
    pixel_format: str,
) -> None:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        pytest.skip("Nirmal Studio's managed FFmpeg runtime is not configured")
    tool_root = Path(local_app_data) / "Nirmal Studio" / "tools" / "ffmpeg" / "bin"
    tools = {"ffmpeg": tool_root / "ffmpeg.exe", "ffprobe": tool_root / "ffprobe.exe"}
    if not all(path.is_file() for path in tools.values()):
        pytest.skip("Nirmal Studio's managed LGPL FFmpeg runtime is not installed")
    monkeypatch.setattr(encoder, "_tool", lambda name: str(tools[name]))
    ffmpeg = encoder._tool("ffmpeg")
    ffprobe = encoder._tool("ffprobe")
    source = tmp_path / "source.mkv"
    create_source = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x72:rate=12:duration=1",
            "-frames:v",
            "12",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert create_source.returncode == 0, create_source.stderr
    monkeypatch.setattr(
        encoder,
        "_available_encoders",
        lambda: {"libkvazaar", "libopenh264", "aac", "libopus", "libsvtav1"},
    )
    settings = ConvertSettings(
        preset="custom",
        codec=codec,
        bit_depth=10 if codec == "hevc" else 8,
        rate_mode="crf",
        crf=24,
        audio_mode="copy",
        encoder_preference="cpu",
    )
    output = tmp_path / f"{codec}.mp4"
    outcome = encoder.run_convert_encode(
        source,
        output,
        settings,
        container="mp4",
        color_policy="preserve_source",
        workdir=tmp_path,
    )
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(output)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )
    video = next(item for item in json.loads(probe.stdout)["streams"] if item["codec_type"] == "video")
    assert outcome.encoder == encoder_name
    assert video["codec_name"] == codec
    assert video["pix_fmt"] == pixel_format
    assert video["codec_tag_string"] == ("hvc1" if codec == "hevc" else "avc1")
    assert output.is_file() and output.stat().st_size > 0


def test_lgpl_encoder_plans_use_supported_rate_control_and_pixel_formats() -> None:
    hevc = encoder.resolve_convert_plan(
        ConvertSettings(preset="custom", codec="hevc", bit_depth=10, encoder_preference="cpu"),
        available_encoders={"libkvazaar", "hevc_nvenc"},
        available_filters=set(),
    )
    h264 = encoder.resolve_convert_plan(
        ConvertSettings(preset="custom", codec="h264", bit_depth=8, encoder_preference="cpu"),
        available_encoders={"libopenh264", "h264_nvenc"},
        available_filters=set(),
    )
    assert (hevc.encoder, hevc.bit_depth, hevc.pixel_format, hevc.profile) == (
        "libkvazaar",
        8,
        "yuv420p",
        None,
    )
    assert encoder._quality_args(hevc.encoder, 24) == ["-kvazaar-params", "qp=24"]
    assert (h264.encoder, h264.pixel_format) == ("libopenh264", "yuv420p")
    assert encoder._quality_args(h264.encoder, 24)[0] == "-b:v"


@pytest.mark.parametrize(
    ("codec", "expected"),
    [("av1", "av1_nvenc"), ("hevc", "hevc_nvenc"), ("h264", "h264_nvenc")],
)
def test_nvenc_encoder_selection_remains_available(codec: str, expected: str) -> None:
    plan = encoder.resolve_convert_plan(
        ConvertSettings(
            preset="custom",
            codec=codec,
            bit_depth=8 if codec == "h264" else 10,
            encoder_preference="nvenc",
        ),
        available_encoders={"av1_nvenc", "hevc_nvenc", "h264_nvenc"},
        available_filters=set(),
    )
    assert plan.encoder == expected
