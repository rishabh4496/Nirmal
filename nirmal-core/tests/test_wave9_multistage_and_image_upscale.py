from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from nirmal.api import preview, v2_executor
from nirmal.api.model_hub import LocalRuntime
from nirmal.core import gpu_preflight
from nirmal.core.models_v2 import BatchCreateRequest, ConvertSettings
from nirmal.restore import image_restorer as ir
from nirmal.restore.image_restorer import ImageRestoreConfig, restore_image
from nirmal.restore.multi_specialist import MultiSpecialistOrchestrator
from nirmal.scanner.types import Box, Detection


class _FixedScanner:
    def __init__(self, detections: tuple[Detection, ...] = ()) -> None:
        self.detections = detections
        self.calls: list[float] = []

    def detect(self, _frame_index, _image_rgb, *, threshold: float = 0.35):
        self.calls.append(threshold)
        return self.detections


class _RecordingRestorer:
    def __init__(self) -> None:
        self.kinds: list[str] = []

    def restore_batch(self, frames, *, regions, kind, cancel_check=None):
        self.kinds.append(kind)
        output = []
        for frame in frames:
            result = np.array(frame, copy=True)
            result[..., 0] = np.minimum(result[..., 0].astype(np.uint16) + 40, 255).astype(np.uint8)
            output.append(result)
        return output


class _ExplodingOrchestrator:
    def restore_frames_to_sink(self, *_args, **_kwargs):
        raise AssertionError("threshold-filtered clean image reached restoration")


def _save_image(path: Path, *, width: int = 40, height: int = 32) -> np.ndarray:
    rng = np.random.default_rng(117)
    pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return pixels


def test_image_upscale_runs_real_verified_spandrel_model_and_writes_target_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id = "fast.span"
    from nirmal.model_paths import default_models_root

    model_root = default_models_root() / "upscale"
    if not model_root.is_dir():
        pytest.skip("No installed local upscale model root is configured")
    monkeypatch.setenv("NIRMAL_UPSCALE_MODEL_ROOT", str(model_root))
    status = LocalRuntime(cache_seconds=0).upscale_status(model_id)
    if not status.available:
        pytest.skip(f"{model_id} is not installed as a verified local model")

    source = tmp_path / "source.png"
    output = tmp_path / "upscaled.png"
    _save_image(source)
    result = restore_image(
        source,
        output,
        config=ImageRestoreConfig(
            performance_mode="balanced",
            face_enhancement_enabled=False,
            blur_rescue_enabled=False,
            restore_general_enabled=False,
            upscale_enabled=True,
            upscale_model_id=model_id,
            scale_factor=2.0,
        ),
        scanner=_FixedScanner(),
    )

    with Image.open(output) as written:
        assert written.size == (80, 64)
        assert written.mode == "RGB"
    assert (result.width, result.height) == (80, 64)
    assert "upscale" in result.stage_timings
    assert result.outside_mask_exact_verified is False


def test_image_deblur_only_restores_blur_regions_without_general_mosaics(tmp_path: Path) -> None:
    source = tmp_path / "deblur.png"
    _save_image(source)
    detections = (
        Detection(0, "mosaic_ltx", 0.99, Box(2.0, 2.0, 38.0, 30.0)),
        Detection(0, "localized_blur", 0.95, Box(12.0, 8.0, 26.0, 20.0)),
    )
    config = ImageRestoreConfig(
        performance_mode="balanced",
        restore_general_enabled=False,
        face_enhancement_enabled=False,
        blur_rescue_enabled=True,
        blur_backend="restormer_defocus",
    )
    body, blur = _RecordingRestorer(), _RecordingRestorer()
    orchestrator = MultiSpecialistOrchestrator(
        ir._multi_specialist_config(config),
        body_restorer=body,
        blur_restorer=blur,
        memory_cleanup_hook=lambda: None,
    )

    result = restore_image(
        source,
        tmp_path / "deblurred.png",
        config=config,
        scanner=_FixedScanner(detections),
        orchestrator=orchestrator,
    )

    assert [region.kind for region in result.regions] == ["localized_blur"]
    assert body.kinds == []
    assert blur.kinds == ["localized_blur"]


def test_image_detect_threshold_filters_low_confidence_regions(tmp_path: Path) -> None:
    source = tmp_path / "threshold.png"
    pixels = _save_image(source)
    scanner = _FixedScanner((Detection(0, "mosaic_ltx", 0.5, Box(4.0, 4.0, 30.0, 24.0)),))

    result = restore_image(
        source,
        tmp_path / "threshold-output.png",
        config=ImageRestoreConfig(
            detect_threshold=0.8,
            face_enhancement_enabled=False,
            blur_rescue_enabled=False,
        ),
        scanner=scanner,
        orchestrator=_ExplodingOrchestrator(),
    )

    assert scanner.calls == [0.8]
    assert result.clean_passthrough is True
    with Image.open(result.output_path) as written:
        np.testing.assert_array_equal(np.asarray(written), pixels)


def test_instant_frame_multi_can_skip_demosaic_and_still_run_deblur_and_upscale(monkeypatch: pytest.MonkeyPatch) -> None:
    request = preview._InstantFrameWsRequest.model_validate(
        {
            "type": "preview.request",
            "request_seq": 1,
            "path": "source.mp4",
            "media_kind": "video",
            "frame_index": 0,
            "render_mode": "multi",
            "coverage_mode": "full_frame",
            "restore_general_enabled": True,
            "demosaic_enabled": False,
            "blur_backend": "restormer_defocus",
            "upscale_model_id": "fast.span",
            "scale_factor": 2.0,
        }
    )
    frame = np.full((4, 5, 3), 80, dtype=np.uint8)
    calls: list[str] = []

    def forbidden_demosaic(*_args, **_kwargs):
        raise AssertionError("demosaic ran while demosaic_enabled was false")

    def deblur(pixels, **_kwargs):
        calls.append("deblur")
        return pixels + 1, "restormer_defocus"

    def upscale(pixels, *_args, **_kwargs):
        calls.append("upscale")
        return np.repeat(np.repeat(pixels, 2, axis=0), 2, axis=1)

    monkeypatch.setattr(preview, "_demosaic", forbidden_demosaic)
    monkeypatch.setattr(preview, "_deblur_frame", deblur)
    monkeypatch.setattr(preview, "_require_av", lambda: object())
    monkeypatch.setattr(preview, "_selected_upscale_model", lambda *_args, **_kwargs: "fast.span")
    monkeypatch.setattr(preview, "_upscale", upscale)
    monkeypatch.setattr(preview, "_resize_lanczos", lambda pixels, *_args, **_kwargs: pixels)

    rendered, _temporal_used = preview._run_native_ws_specialist_pass(
        tier=2,
        center_frame=frame,
        window_frames=[frame],
        window_indices=[0],
        center_pos=0,
        selected_index=0,
        request=request,
        manifest_path=None,
        runtime=None,
        cancel_event=threading.Event(),
        cancel_check=lambda: None,
        use_cuda=False,
        precomputed_coverage=([], [], None, "none"),
    )

    assert calls == ["deblur", "upscale"]
    assert rendered.shape == (8, 10, 3)
    assert _ws_request_default_demosaic_enabled() is None


def _ws_request_default_demosaic_enabled() -> bool | None:
    request = preview._InstantFrameWsRequest.model_validate(
        {
            "type": "preview.request",
            "request_seq": 1,
            "path": "source.png",
            "media_kind": "image",
            "render_mode": "original",
            "coverage_mode": "full_frame",
        }
    )
    return request.demosaic_enabled


@pytest.mark.parametrize(
    ("source_space", "expected"),
    [
        ("smpte170m", "ITU601"),
        ("bt709", "ITU709"),
        ("bt2020nc", "BT2020"),
    ],
)
def test_upscale_matrix_follows_preserved_source_metadata(source_space: str, expected: str) -> None:
    from av.video.reformatter import Colorspace

    source_info = SimpleNamespace(color={"color_space": source_space})
    assert v2_executor._upscale_color_matrix(source_info, preserve_source=True) == getattr(Colorspace, expected)
    assert v2_executor._upscale_color_matrix(source_info, preserve_source=False) == Colorspace.ITU709


class _Control:
    def boundary(self, _stage: str) -> None:
        return None

    def check(self, _stage: str, **_kwargs) -> None:
        return None

    def stop_requested(self) -> bool:
        return False


class _Telemetry:
    skipped_frames = 0
    reconstructed_frames = 0

    def report(self, *_args, **_kwargs) -> None:
        return None

    def finish_stage(self, *_args, **_kwargs) -> None:
        return None


class _Store:
    def __init__(self) -> None:
        self.metrics = None

    def complete_v2_stage(self, *_args, **_kwargs) -> None:
        return None

    def commit_v2_output(self, _job_id, *, publish, metrics, **_kwargs):
        self.metrics = metrics
        publish()
        return "completed"


def _write_av_source(path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required to exercise the real conversion stage")
    subtitles = path.with_suffix(".srt")
    subtitles.write_text(
        "1\n00:00:00,000 --> 00:00:00,800\nWave 9 conversion test\n",
        encoding="utf-8",
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=96x64:rate=8:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=1",
        "-i",
        str(subtitles),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:s:0",
        "-c:v",
        "mpeg4",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-c:s",
        "mov_text",
        "-shortest",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    if result.returncode != 0:
        pytest.skip(f"Local FFmpeg could not create the conversion fixture: {result.stderr[-500:]}")


def test_v2_runs_real_convert_encoder_after_assembled_restoration_and_records_stage_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.mp4"
    _write_av_source(source)
    source_info = v2_executor._media_info(source)
    assert source_info.audio_stream_count == 1
    assert source_info.subtitle_codecs

    store = _Store()
    executor = v2_executor.ProductionV2Executor(store)  # type: ignore[arg-type]
    assembled_inputs: list[Path] = []

    def assemble(_ctx, _info, _restore, destination, **_kwargs):
        assembled = Path(destination)
        shutil.copy2(source, assembled)
        assembled_inputs.append(assembled)
        return {}

    monkeypatch.setattr(executor, "_assemble_restored", assemble)
    monkeypatch.setattr(
        executor,
        "_verify_output",
        lambda *_args, **_kwargs: {"verdict": "pass", "checks": []},
    )

    settings = ConvertSettings(
        preset="custom",
        codec="h264",
        bit_depth=8,
        rate_mode="crf",
        crf=24,
        encoder_preference="cpu",
        audio_mode="copy",
    )
    workdir = tmp_path / "work"
    workdir.mkdir()
    output = tmp_path / "converted.mp4"
    request = {
        "convert": settings.model_dump(mode="json"),
        "input_identity": {"size_bytes": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns},
        "output": {"container": "mp4", "color_policy": "preserve_source", "overwrite": "replace"},
    }
    context = v2_executor._JobContext(
        job_id="wave9-convert-chain",
        request=request,
        mode="restore_only",
        source=source,
        output=output,
        workdir=workdir,
        control=_Control(),  # type: ignore[arg-type]
        telemetry=_Telemetry(),  # type: ignore[arg-type]
        stages=("assemble", "output_verify"),
    )
    restore = v2_executor._RestoreOutcome(
        replacements=SimpleNamespace(frame_indices=(0,)),
    )

    executor._execute_pipeline_after_restoration(context, source_info, restore)

    assert assembled_inputs == [workdir / "video.mp4"]
    assert output.is_file()
    output_info = v2_executor._media_info(output)
    assert output_info.audio_stream_count == source_info.audio_stream_count
    assert output_info.subtitle_codecs == source_info.subtitle_codecs
    assert store.metrics is not None
    assert store.metrics["convert"]["input_bytes"] == assembled_inputs[0].stat().st_size
    assert store.metrics["convert"]["output_bytes"] == output.stat().st_size


def test_v2_restore_batch_accepts_optional_post_assembly_convert_settings(tmp_path: Path) -> None:
    settings = ConvertSettings(
        preset="custom",
        codec="h264",
        bit_depth=8,
        rate_mode="crf",
        crf=24,
        encoder_preference="cpu",
        audio_mode="copy",
    )
    request = BatchCreateRequest.model_validate_json(
        json.dumps(
            {
                "sources": [{"kind": "file", "path": str(tmp_path / "source.mp4")}],
                "recursive": False,
                "on_error": "continue",
                "mode": "restore_only",
                "profile_id": None,
                "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
                "upscale": None,
                "convert": settings.model_dump(mode="json"),
                "output": {
                    "output_root": str(tmp_path / "out"),
                    "temp_root": None,
                    "container": "mp4",
                    "codec": "h264",
                    "quality": "same_as_source",
                    "overwrite": "reject",
                    "color_policy": "preserve_source",
                },
            }
        )
    )

    assert request.mode == "restore_only"
    assert request.convert == settings


def test_gpu_preflight_does_not_claim_tensorrt_rtx_when_installed_runtime_fails_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Logger:
        ERROR = 1

        def __init__(self, _level: int) -> None:
            pass

    class _Runtime:
        def __init__(self, _logger: _Logger) -> None:
            raise RuntimeError("runtime failed to initialize")

    monkeypatch.setattr(gpu_preflight, "_available_module", lambda name: name == "tensorrt_rtx")
    monkeypatch.setattr(
        gpu_preflight.importlib,
        "import_module",
        lambda _name: SimpleNamespace(Logger=_Logger, Runtime=_Runtime),
    )

    assert gpu_preflight._probe_trt_rtx_runtime() == (True, False)

    probe = gpu_preflight._Probe(
        nvidia_gpu_detected=True,
        cuda_available=True,
        device_name="NVIDIA GeForce RTX 4070",
        driver_version="621.47",
        vram_total_mb=12288.0,
        vram_free_mb=8000.0,
        compute_capability=(8, 9),
        wddm_mode="WDDM",
        tensorrt_available=True,
        trt_rtx_available=False,
        tensorrt_installed=True,
        trt_rtx_installed=True,
        ort_cuda_available=False,
        torch_compile_available=False,
        torch_sdpa_available=True,
        pynv_codec_available=False,
    )
    monkeypatch.setattr(gpu_preflight, "_probe", lambda: probe)
    status = gpu_preflight.probe_gpu_preflight(allow_diagnostic_cpu_fallback=False)
    assert status["active_rung"] == gpu_preflight.RUNG_3
    assert status["trt_rtx_available"] is False
