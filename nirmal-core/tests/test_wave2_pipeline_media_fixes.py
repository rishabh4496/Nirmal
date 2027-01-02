from __future__ import annotations

import logging
import sys
from types import ModuleType
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nirmal.convert import encoder
from nirmal.core.models_v2 import ConvertSettings
from nirmal.muxer import subtitles as subtitle_mux
from nirmal.restore.roi import _pad_and_snap_1d
from nirmal.scanner import gpu_kernels, multi_pattern
from nirmal.scanner.grouping import manual_brush_strokes_to_spans, _track_patch_sad
from nirmal.scanner.types import Box
from nirmal.subtitles import engine as subtitle_engine


def test_kiyo_canvas_padding_preserves_native_pixels() -> None:
    torch = pytest.importorskip("torch")
    from nirmal.engines.kiyo_v4_engine import _fit_to_canvas, _unfit_from_canvas

    source = np.arange(1 * 300 * 520 * 3, dtype=np.uint32).reshape(1, 300, 520, 3).astype(np.uint8)
    canvas, geometry = _fit_to_canvas(np, torch, source)
    src_h, src_w, top, left, canvas_h, canvas_w = geometry
    assert (canvas_h, canvas_w) == (320, 576)
    assert np.array_equal(canvas[:, top : top + src_h, left : left + src_w], source)
    recovered = _unfit_from_canvas(torch, torch.from_numpy(canvas).permute(0, 3, 1, 2).float() / 255, geometry)
    assert tuple(recovered.shape) == (1, 3, 300, 520)
    assert torch.equal(recovered.permute(0, 2, 3, 1).mul(255).round().byte(), torch.from_numpy(source))


def test_kiyo_uses_tiles_only_after_cuda_oom() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA OOM recovery is verified on the Windows CUDA host")
    from nirmal.engines.kiyo_v4_engine import _infer_with_cuda_oom_tiles

    calls = 0

    def model(tensor):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise torch.cuda.OutOfMemoryError("simulated CUDA out of memory")
        return tensor

    tensor = torch.rand((1, 1, 3, 640, 640), device="cuda")
    result = _infer_with_cuda_oom_tiles(torch, model, tensor)
    assert calls > 1
    assert torch.allclose(result, tensor)


def test_manual_bbox_track_groups_anchors_and_applies_strokes_in_order() -> None:
    tracked = manual_brush_strokes_to_spans(
        [
            {"stroke_id": "track", "frame_index": 0, "start_frame": 0, "end_frame": 4, "propagate_mode": "bbox_track", "points": [(0.2, 0.5)], "radius_px": 8},
            {"stroke_id": "track", "frame_index": 4, "start_frame": 0, "end_frame": 4, "propagate_mode": "bbox_track", "points": [(0.8, 0.5)], "radius_px": 8},
        ],
        frame_count=5,
        frame_width=200,
        frame_height=100,
        include_clean_spans=False,
    )
    assert len(tracked) == 1
    assert len(tracked[0].rois) == 5
    centers = [(box.x0 + box.x1) / 2 for _frame, box in tracked[0].rois]
    assert centers == pytest.approx([40, 70, 100, 130, 160], abs=1.0)

    ordered = manual_brush_strokes_to_spans(
        [
            {"stroke_id": "add", "frame_index": 1, "points": [(0.2, 0.5)], "radius_px": 8},
            {"stroke_id": "erase", "frame_index": 1, "points": [(0.2, 0.5)], "radius_px": 8, "erase": True},
            {"stroke_id": "add-again", "frame_index": 1, "points": [(0.8, 0.5)], "radius_px": 8},
        ],
        frame_count=3,
        frame_width=200,
        frame_height=100,
        include_clean_spans=False,
    )
    assert len(ordered) == 1
    assert len(ordered[0].rois) == 1
    assert ordered[0].rois[0][0] == 1
    assert (ordered[0].rois[0][1].x0 + ordered[0].rois[0][1].x1) / 2 > 150


def test_track_patch_sad_accepts_last_sample_on_frame_edge() -> None:
    rng = np.random.default_rng(17)
    previous = np.zeros((150, 150), dtype=np.float32)
    next_frame = np.zeros_like(previous)
    patch = rng.normal(128.0, 40.0, (65, 65)).astype(np.float32)
    previous[40:105, 80:145] = patch
    next_frame[40:105, 85:150] = patch
    dx, dy = _track_patch_sad(previous, next_frame, Box(80, 40, 145, 105), search_radius=8)
    assert dx == pytest.approx(5.0, abs=1.0)
    assert dy == pytest.approx(0.0, abs=1.0)


def test_yunet_decode_uses_dynamic_input_shape() -> None:
    router = multi_pattern.YuNetFaceRouter(model_path=Path("Z:/not-installed/yunet.onnx"))
    target_h, target_w, stride = 320, 512, 8
    rows, cols = target_h // stride, target_w // stride
    cls = np.zeros((1, 1, rows, cols), dtype=np.float32)
    cls[0, 0, 0, 0] = 1.0
    obj = np.ones_like(cls)
    boxes = np.zeros((1, 4, rows, cols), dtype=np.float32)
    landmarks = np.zeros((1, 10, rows, cols), dtype=np.float32)
    decoded = router._decode_outputs_with_landmarks(
        [cls, obj, boxes, landmarks],
        ["cls_8", "obj_8", "bbox_8", "kps_8"],
        300 / target_w,
        200 / target_h,
        300,
        200,
        score_threshold=0.5,
    )
    assert decoded
    assert decoded[0].box.x0 == 0
    assert decoded[0].box.y0 == 0


def test_gpu_scan_transient_errors_warn_without_disabling_gpu(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(gpu_kernels, "gpu_scanner_available", lambda: True)
    monkeypatch.setattr(gpu_kernels, "detect_mosaic_blocks_gpu", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("transient")))
    monkeypatch.setattr(gpu_kernels, "detect_localized_blur_gpu", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("transient")))
    monkeypatch.setattr(gpu_kernels, "detect_subject_torso_blur_gpu", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("transient")))
    monkeypatch.setattr(multi_pattern, "detect_mosaic_blocks", lambda *_a, **_k: [])
    monkeypatch.setattr(multi_pattern, "detect_localized_blur", lambda *_a, **_k: [])
    monkeypatch.setattr(multi_pattern, "detect_subject_torso_blur", lambda *_a, **_k: [])
    router = SimpleNamespace(detect_faces=lambda *_a, **_k: ())
    scanner = multi_pattern.MultiPatternScanner(face_router=router, use_gpu=True)
    with caplog.at_level(logging.WARNING):
        scanner.detect(0, np.zeros((64, 64, 3), dtype=np.uint8))
    assert scanner.use_gpu is True
    assert "CUDA mosaic scan failed" in caplog.text


def test_yunet_default_path_has_no_developer_checkout_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("NIRMAL_YUNET_MODEL", raising=False)
    monkeypatch.setattr(multi_pattern, "default_models_root", lambda: tmp_path)
    assert multi_pattern.YuNetFaceRouter._default_model_path() == tmp_path / "restoration" / "specialists" / "face_detection_yunet_2023mar.onnx"


def test_roi_snap_keeps_unpadded_roi_at_frame_edge() -> None:
    lo, hi = _pad_and_snap_1d(90, 99, 100, pad_px=10, snap=64)
    assert lo <= 90
    assert hi >= 99


def test_torch_composite_can_validate_explicit_bad_masks() -> None:
    torch = pytest.importorskip("torch")
    from nirmal.restore.roi import CropRect, RestoreContractError, composite_crop_into_frame_torch

    original = torch.zeros((3, 16, 16), dtype=torch.float32)
    restored = torch.ones((3, 8, 8), dtype=torch.float32)
    bad_mask = torch.full((8, 8), float("nan"))
    with pytest.raises(RestoreContractError, match="non-finite"):
        composite_crop_into_frame_torch(original, restored, CropRect(4, 4, 12, 12), bad_mask, validate_mask=True)


@pytest.mark.parametrize("pixel_format", ["yuv420p", "yuv420p10le", "yuv422p", "nv12", "p010le", "yuvj420p"])
def test_subsampled_converter_formats_pad_odd_dimensions(pixel_format: str) -> None:
    chain = encoder._pad_subsampled_odd_dimensions("format=gray", pixel_format, 641, 479)
    assert chain.startswith("pad=ceil(iw/2)*2:ceil(ih/2)*2,")
    assert encoder._pad_subsampled_odd_dimensions("format=gray", pixel_format, 640, 480) == "format=gray"


def test_converter_preserves_hdr10_tags_without_conversion() -> None:
    source = encoder._MediaProbe(
        duration=2.0,
        size_bytes=100,
        pixel_format="yuv420p10le",
        audio_streams=0,
        audio_bitrate=0,
        color={"color_primaries": "bt2020", "color_transfer": "smpte2084", "color_space": "bt2020nc", "color_range": "tv"},
    )
    assert encoder._color_params_for_policy(source, "bt709") == source.color


def test_converter_nvenc_fallback_options_and_error_markers() -> None:
    settings = ConvertSettings(preset="custom", codec="hevc", bit_depth=10, encoder_preference="nvenc")
    plan = encoder.resolve_convert_plan(settings, available_encoders={"hevc_nvenc"}, available_filters=set())
    simplified = encoder._without_nvenc_uhq_options(plan)
    assert "uhq" not in simplified.video_args
    assert "middle" not in simplified.video_args
    assert encoder._is_nvenc_unsupported_error(encoder.ConvertExecutionError("Error initializing output stream"))


def test_conversion_failure_preserves_existing_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    output = tmp_path / "result.mp4"
    output.write_bytes(b"existing user output")
    source = encoder._MediaProbe(2.0, 500, "yuv420p", 0, 0, {})
    monkeypatch.setattr(encoder, "_available_encoders", lambda: {"libx264"})
    monkeypatch.setattr(encoder, "_available_filters", lambda: set())
    monkeypatch.setattr(encoder, "_probe", lambda *_a, **_k: source)
    monkeypatch.setattr(encoder, "_execute_convert_encode", lambda **_k: (_ for _ in ()).throw(encoder.ConvertExecutionError("injected encode failure")))
    settings = ConvertSettings(preset="custom", codec="h264", bit_depth=8, encoder_preference="cpu", rate_mode="crf", crf=22)
    with pytest.raises(encoder.ConvertExecutionError, match="injected"):
        encoder.run_convert_encode(
            tmp_path / "source.mkv", output, settings, container="mp4", color_policy="bt709", workdir=tmp_path
        )
    assert output.read_bytes() == b"existing user output"
    assert not list(tmp_path.glob(".result.partial.*.mp4"))


def test_subtitle_model_root_resolves_at_call_time(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(subtitle_engine, "default_models_root", lambda: tmp_path)
    status = subtitle_engine.engine_status(model_root=None, checkpoint="faster-whisper-small", device="cpu")
    assert status.model_path == tmp_path / "subtitles" / "faster-whisper-small"


def test_empty_subtitle_generation_does_not_write_zero_byte_sidecar(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.write_bytes(b"media")
    sidecar = tmp_path / "generated.srt"
    monkeypatch.setattr(subtitle_engine, "_probe_media", lambda _p: subtitle_engine._MediaStreams(1, 0))
    monkeypatch.setattr(subtitle_engine, "engine_status", lambda **_k: SimpleNamespace(available=True, model_path=tmp_path, device="cpu"))

    class EmptyModel:
        def __init__(self, *_a, **_k):
            pass

        def transcribe(self, *_a, **_k):
            return iter(()), SimpleNamespace(language="en")

    fake_runtime = ModuleType("faster_whisper")
    fake_runtime.__path__ = []
    fake_runtime.WhisperModel = EmptyModel
    fake_audio = ModuleType("faster_whisper.audio")
    fake_audio.decode_audio = lambda _p: np.zeros(100, dtype=np.float32)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_runtime)
    monkeypatch.setitem(sys.modules, "faster_whisper.audio", fake_audio)
    result = subtitle_engine.generate_subtitles(
        source, model_root=tmp_path, device="cpu", source_language="en", task="transcribe", sidecar_srt_path=sidecar
    )
    assert result.srt == ""
    assert not sidecar.exists()


def test_mp4_generated_subtitle_mux_ignores_data_streams_and_uses_explicit_maps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "source.mp4"
    srt = tmp_path / "captions.srt"
    output = tmp_path / "output.mp4"
    source.write_bytes(b"source")
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n", encoding="utf-8")
    source_streams = [
        {"index": 0, "codec_type": "video", "codec_name": "h264"},
        {"index": 1, "codec_type": "audio", "codec_name": "aac"},
        {"index": 2, "codec_type": "data", "codec_name": "tmcd"},
    ]
    output_streams = [
        {"codec_type": "video", "codec_name": "h264"},
        {"codec_type": "audio", "codec_name": "aac"},
        {"codec_type": "subtitle", "codec_name": "mov_text", "tags": {"language": "eng"}},
    ]
    monkeypatch.setattr(subtitle_mux, "_executable", lambda *_a: "ffmpeg")
    monkeypatch.setattr(subtitle_mux, "_probe_streams", lambda path, *_a: source_streams if Path(path) == source else output_streams)
    captured: list[str] = []

    def run_ffmpeg(command: list[str], _timeout: float) -> None:
        captured.extend(command)
        Path(command[-1]).write_bytes(b"complete mux")

    monkeypatch.setattr(subtitle_mux, "_run_ffmpeg", run_ffmpeg)
    result = subtitle_mux.mux_generated_english_subtitles(
        video_path=source, subtitle_path=srt, output_path=output, timeout_seconds=1, overwrite=True
    )
    assert result.generated_subtitle_codec == "mov_text"
    assert ["-map", "0:v:0"] == captured[captured.index("-map") : captured.index("-map") + 2]
    assert "0:a?" in captured and "0:s?" in captured
    assert "-map" in captured
    assert captured[captured.index("-map") + 1] == "0:v:0"
    assert output.read_bytes() == b"complete mux"
