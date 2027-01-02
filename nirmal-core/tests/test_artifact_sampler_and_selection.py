from __future__ import annotations

import base64
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter
from pydantic import ValidationError

from nirmal.api import v2_executor as executor_module
from nirmal.api.app import create_app
from nirmal.core import JobStore
from nirmal.core.models import (
    SourceMedia,
    SpanKind,
    SpanManifest as CoreSpanManifest,
    SpanROI,
    SpanRecord,
)
from nirmal.core.models_v2 import RestorationSettings
from nirmal.scanner import artifact_sampler
from nirmal.scanner.journal import ScanJournalError
from nirmal.scanner.probe import MediaProbe, MediaStream
from nirmal.scanner.scan import scan_video
from nirmal.scanner.types import Box, Detection, FrameStamp, ManualROI


TOKEN = "artifact-sampler-test-token"


def _synthetic_frame() -> np.ndarray:
    """Build real pixelated, blurred, smeared, and flat-band image regions."""

    rng = np.random.default_rng(42)
    height, width = 240, 400
    base = rng.integers(20, 236, (height, width, 3), dtype=np.uint8)
    image = base.copy()

    def mosaic(rect: tuple[int, int, int, int], block: int) -> None:
        x0, y0, x1, y1 = rect
        source = Image.fromarray(base[y0:y1, x0:x1])
        small = source.resize(((x1 - x0) // block, (y1 - y0) // block), Image.Resampling.BOX)
        image[y0:y1, x0:x1] = np.asarray(
            small.resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )

    mosaic((12, 18, 110, 100), 4)
    mosaic((135, 18, 250, 110), 12)
    image[125:220, 15:120] = np.asarray(
        Image.fromarray(base[125:220, 15:120]).filter(ImageFilter.GaussianBlur(7)),
        dtype=np.uint8,
    )
    motion_patch = base[125:220, 135:250].astype(np.float32)
    image[125:220, 135:250] = np.clip(
        sum(np.roll(motion_patch, offset, axis=1) for offset in range(-8, 9)) / 17.0,
        0,
        255,
    ).astype(np.uint8)
    smear_source = Image.fromarray(base[125:220, 265:385])
    smear_low = smear_source.resize((9, 8), Image.Resampling.BOX)
    image[125:220, 265:385] = np.asarray(
        smear_low.resize((120, 95), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(2)),
        dtype=np.uint8,
    )
    image[97:145, 20:250] = 32
    return image


def _fine_and_coarse_mosaic_frame() -> np.ndarray:
    rng = np.random.default_rng(917)
    frame = rng.integers(20, 236, (240, 320, 3), dtype=np.uint8)

    def mosaic(rect: tuple[int, int, int, int], block: int) -> None:
        x0, y0, x1, y1 = rect
        source = Image.fromarray(frame[y0:y1, x0:x1])
        small = source.resize(((x1 - x0) // block, (y1 - y0) // block), Image.Resampling.BOX)
        frame[y0:y1, x0:x1] = np.asarray(
            small.resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )

    mosaic((12, 16, 132, 136), 6)
    mosaic((160, 24, 304, 168), 24)
    return frame


def _write_synthetic_video(path: Path, frame: np.ndarray, count: int = 8) -> Path:
    container = av.open(str(path), mode="w", format="mp4")
    stream = container.add_stream("mpeg4", rate=8)
    stream.codec_context.width = int(frame.shape[1])
    stream.codec_context.height = int(frame.shape[0])
    stream.codec_context.pix_fmt = "yuv420p"
    for index in range(count):
        pixels = frame.copy()
        pixels[:, :, 0] = np.clip(pixels[:, :, 0].astype(np.int16) + index, 0, 255).astype(np.uint8)
        video_frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        for packet in stream.encode(video_frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return path


def _fake_probe(path: Path, frame_count: int = 2) -> MediaProbe:
    time_base = Fraction(1, 24)
    stream = MediaStream(
        index=0,
        codec_type="video",
        codec_name="test",
        time_base=time_base,
        width=320,
        height=240,
        average_frame_rate=Fraction(24, 1),
        frame_count=frame_count,
    )
    return MediaProbe(
        path=str(path.resolve()),
        format_name="test",
        duration=Fraction(frame_count, 24),
        streams=(stream,),
        video_stream_index=0,
        frame_rate=Fraction(24, 1),
        frame_count=frame_count,
        frame_stamps=tuple(FrameStamp(index, index, time_base, 1, index == 0) for index in range(frame_count)),
        timeline_source="pyav",
        variable_frame_rate=False,
        timestamp_discontinuity=False,
        fallback_reasons=(),
    )


def test_sampler_seeks_deterministic_video_samples_and_returns_real_png_crops(tmp_path: Path) -> None:
    frame = _synthetic_frame()
    source = _write_synthetic_video(tmp_path / "artifacts.mp4", frame)

    result = artifact_sampler.sample_video_artifacts(source, num_samples=3, seed=19, max_samples_per_type=2)
    repeated = artifact_sampler.sample_video_artifacts(source, num_samples=3, seed=19, max_samples_per_type=2)

    assert result["duration_sec"] > 0
    assert result["fps"] == pytest.approx(8.0)
    assert result["width"] == 400 and result["height"] == 240
    assert result["sampled_frame_count"] == 3
    assert result["sampled_indices"] == repeated["sampled_indices"]
    assert {item["id"] for item in result["detected_types"]} >= {
        "mosaic_coarse",
        "localized_censor_blur",
        "motion_blur",
        "censor_bar",
    }
    first = result["detected_types"][0]["detections"][0]
    assert first["timestamp_sec"] >= 0
    assert first["frame_index"] in result["sampled_indices"]
    assert first["crop_data_url"].startswith("data:image/png;base64,")
    crop_bytes = base64.b64decode(first["crop_data_url"].split(",", 1)[1])
    assert crop_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert first["box"][2] > first["box"][0]


def test_still_image_is_sampled_once_and_classifier_uses_shared_catalog(tmp_path: Path) -> None:
    still_path = tmp_path / "artifact.png"
    Image.fromarray(_synthetic_frame()).save(still_path)

    result = artifact_sampler.sample_video_artifacts(still_path, seed=10)
    assert result["sampled_indices"] == [0]
    assert result["sampled_frame_count"] == 1
    assert result["fps"] is None
    assert all(detection["timestamp_sec"] == 0.0 for item in result["detected_types"] for detection in item["detections"])
    assert {item["id"] for item in result["detected_types"]} >= {
        "mosaic_fine",
        "mosaic_coarse",
        "localized_censor_blur",
        "motion_blur",
        "prior_demosaic_smear",
        "censor_bar",
    }
    assert artifact_sampler.classify_candidate_artifact_type("mosaic_ltx", block_w=8, block_h=6) == "mosaic_fine"
    assert artifact_sampler.classify_candidate_artifact_type("mosaic_ltx", block_w=12, block_h=10) == "mosaic_coarse"
    assert artifact_sampler.classify_candidate_artifact_type(
        "localized_blur", prior_demosaic=True
    ) == "prior_demosaic_smear"
    assert artifact_sampler.classify_candidate_artifact_type(
        "localized_blur", motion_blur=True
    ) == "motion_blur"
    assert artifact_sampler.classify_candidate_artifact_type(
        "localized_blur", frosted_glass_blur=True
    ) == "frosted_glass_blur"
    assert artifact_sampler.classify_candidate_artifact_type(
        "localized_blur",
        box=Box(0, 0, 20, 20),
        face_boxes=(Box(10, 10, 30, 30),),
    ) == "face_blur"
    assert artifact_sampler.allowed_span_kinds_for_artifacts(["mosaic_fine", "prior_demosaic_smear"]) == frozenset(
        {"mosaic_ltx", "prior_demosaic_rescue"}
    )
    assert artifact_sampler.allowed_span_kinds_for_artifacts(["codec_blocking"]) == frozenset()
    assert artifact_sampler.allowed_span_kinds_for_artifacts(None) is None


def test_sample_artifacts_endpoint_uses_bearer_auth_and_probe_path_validation(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "still.png"
    Image.fromarray(np.zeros((24, 24, 3), dtype=np.uint8)).save(source)
    seen: list[dict[str, object]] = []

    def sample(path: Path, *, num_samples: int, seed: int):
        seen.append({"path": path, "num_samples": num_samples, "seed": seed})
        return {"source_path": str(path), "sampled_frame_count": 0, "detected_types": []}

    monkeypatch.setattr(artifact_sampler, "sample_video_artifacts", sample)
    store = JobStore(tmp_path / "api.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45271,
        session_id="artifact-sample-test",
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url="http://127.0.0.1:45271") as client:
        endpoint = "/api/v1/preview/sample-artifacts"
        unauthorized = client.post(endpoint, json={"source_path": str(source)})
        assert unauthorized.status_code == 401
        headers = {"Authorization": f"Bearer {TOKEN}"}
        valid = client.post(endpoint, headers=headers, json={"source_path": str(source), "num_samples": 99, "seed": 7})
        assert valid.status_code == 200, valid.text
        assert valid.json()["source_path"] == str(source.resolve())
        studio_payload = client.post(endpoint, headers=headers, json={"path": str(source), "num_samples": 3, "seed": 11})
        assert studio_payload.status_code == 200, studio_payload.text
        assert seen == [
            {"path": source.resolve(), "num_samples": 24, "seed": 7},
            {"path": source.resolve(), "num_samples": 3, "seed": 11},
        ]
        missing = client.post(endpoint, headers=headers, json={})
        unsafe = client.post(endpoint, headers=headers, json={"source_path": "\\\\server\\share\\clip.mkv"})
        assert missing.status_code == 400
        assert unsafe.status_code == 400
        assert unsafe.json()["error"]["code"] == "invalid_path"
    store.close()


def test_identify_artifact_endpoint_uses_bearer_auth_keyframe_decode_and_path_alias(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = _write_synthetic_video(tmp_path / "identify.mp4", _synthetic_frame(), count=3)
    monkeypatch.setattr(
        artifact_sampler,
        "_detect_frame",
        lambda image, _face_router: [("mosaic_coarse", Box(96, 24, 152, 92), 0.91)],
    )
    store = JobStore(tmp_path / "identify-api.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45272,
        session_id="artifact-identify-test",
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url="http://127.0.0.1:45272") as client:
        endpoint = "/api/v1/preview/identify-artifact"
        request = {"path": str(source), "frame_index": 1, "x_norm": 0.3, "y_norm": 0.2}
        assert client.post(endpoint, json=request).status_code == 401
        headers = {"Authorization": f"Bearer {TOKEN}"}
        identified = client.post(endpoint, headers=headers, json=request)
        assert identified.status_code == 200, identified.text
        payload = identified.json()
        assert payload["matched"] is True
        assert payload["artifact_type"] == "mosaic_coarse"
        assert payload["target_span_kind"] == "mosaic_ltx"
        assert payload["frame_index"] == 1
        assert payload["frame_width"] == 400 and payload["frame_height"] == 240
        assert payload["box"] == [96.0, 24.0, 152.0, 92.0]
        assert payload["crop_data_url"].startswith("data:image/png;base64,")
        unsafe = client.post(
            endpoint,
            headers=headers,
            json={**request, "path": "\\\\server\\share\\clip.mkv"},
        )
        assert unsafe.status_code == 400
        assert unsafe.json()["error"]["code"] == "invalid_path"
    store.close()


def test_restoration_selection_validation_keeps_v1_settings_subset_compatible() -> None:
    settings = RestorationSettings.model_validate({
        "selected_artifact_types": ["motion_blur", "mosaic_fine", "motion_blur"],
        "blur_backend": "restormer_motion",
    })
    assert settings.selected_artifact_types == ["motion_blur", "mosaic_fine"]
    assert settings.blur_backend == "restormer_motion"
    assert RestorationSettings().selected_artifact_types is None
    with pytest.raises(ValidationError, match="unknown selected artifact type"):
        RestorationSettings.model_validate({"selected_artifact_types": ["made_up_artifact"]})


def test_scan_filters_detections_before_grouping_keeps_manual_rois_and_invalidates_journal(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"source identity")
    probe = _fake_probe(source)
    frame = _synthetic_frame()
    monkeypatch.setattr("nirmal.scanner.scan.probe_media", lambda _path: probe)
    monkeypatch.setattr(
        "nirmal.scanner.scan.iter_pyav_rgb_frames",
        lambda *_args, **_kwargs: iter(((0, frame), (1, frame))),
    )

    class Detector:
        class_to_kind = {"mosaic": "mosaic_ltx"}

        def detect(self, frame_index, _image, **_kwargs):
            return (
                Detection(frame_index, "mosaic_ltx", 0.9, Box(10, 10, 60, 50)),
                Detection(frame_index, "prior_demosaic_rescue", 0.8, Box(100, 40, 160, 100)),
            )

    journal = tmp_path / "scan.sqlite3"
    job_id = str(uuid4())
    result = scan_video(
        source,
        job_id=job_id,
        detector=Detector(),  # type: ignore[arg-type]
        selected_artifact_types=["prior_demosaic_smear"],
        journal_path=journal,
        coarse_stride=1,
    )
    active_kinds = {span.kind for span in result.manifest.spans if span.kind != "clean_passthrough"}
    assert active_kinds == {"prior_demosaic_rescue"}
    assert result.filtered_detection_count == 2

    manual = ManualROI(0, 1, "localized_blur", Box(180, 50, 230, 110))
    with_manual = scan_video(
        source,
        job_id=str(uuid4()),
        detector=Detector(),  # type: ignore[arg-type]
        selected_artifact_types=["prior_demosaic_smear"],
        manual_rois=(manual,),
        coarse_stride=1,
    )
    assert "localized_blur" in {span.kind for span in with_manual.manifest.spans}
    with pytest.raises(ScanJournalError, match="identity changed"):
        scan_video(
            source,
            job_id=job_id,
            detector=Detector(),  # type: ignore[arg-type]
            selected_artifact_types=["mosaic_fine"],
            journal_path=journal,
            coarse_stride=1,
        )


def test_scan_skips_prior_demosaic_frequency_check_when_not_selected(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"source identity")
    probe = _fake_probe(source, frame_count=1)
    frame = _synthetic_frame()
    monkeypatch.setattr("nirmal.scanner.scan.probe_media", lambda _path: probe)
    monkeypatch.setattr(
        "nirmal.scanner.scan.iter_pyav_rgb_frames",
        lambda *_args, **_kwargs: iter(((0, frame),)),
    )

    class Prediction:
        def __init__(self, name: str, kind: str | None):
            self.class_name = name
            self.score = 0.9
            self.box = Box(20, 20, 80, 90)
            self.kind = kind

    class Detector:
        class_to_kind = {"mosaic": "mosaic_ltx"}

        def predict_raw(self, frame_index, _image, *, threshold):
            assert frame_index == 0 and threshold == 0.35
            return (Prediction("genital", None), Prediction("mosaic", "mosaic_ltx"))

        def detect(self, *_args, **_kwargs):
            raise AssertionError("the full frequency-checking detector path should not run")

    result = scan_video(
        source,
        job_id=str(uuid4()),
        detector=Detector(),  # type: ignore[arg-type]
        selected_artifact_types=["mosaic_fine", "mosaic_coarse", "censor_bar"],
        coarse_stride=1,
    )
    assert result.filtered_detection_count == 0
    assert "mosaic_ltx" in {span.kind for span in result.manifest.spans}


def test_scan_filters_exact_mosaic_subtypes_across_every_detected_video_frame(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "two-mosaic-video.bin"
    source.write_bytes(b"source identity")
    probe = _fake_probe(source, frame_count=4)
    frame = _fine_and_coarse_mosaic_frame()
    monkeypatch.setattr("nirmal.scanner.scan.probe_media", lambda _path: probe)
    monkeypatch.setattr(
        "nirmal.scanner.scan.iter_pyav_rgb_frames",
        lambda *_args, **_kwargs: iter((index, frame) for index in range(4)),
    )

    class Detector:
        class_to_kind = {"mosaic": "mosaic_ltx"}

        def detect(self, frame_index, _image, **_kwargs):
            return (
                Detection(frame_index, "mosaic_ltx", 0.92, Box(12, 16, 132, 136)),
                Detection(frame_index, "mosaic_ltx", 0.94, Box(160, 24, 304, 168)),
            )

    result = scan_video(
        source,
        job_id=str(uuid4()),
        detector=Detector(),  # type: ignore[arg-type]
        selected_artifact_types=["mosaic_coarse"],
        coarse_stride=1,
        journal_path=tmp_path / "subtype-scan.sqlite3",
    )

    active = [span for span in result.manifest.spans if span.kind == "mosaic_ltx"]
    assert len(active) == 1
    assert result.filtered_detection_count == 4
    assert all(box.x0 >= 150 for _frame, box in active[0].rois)
    assert {frame_index for frame_index, _box in active[0].rois} == {0, 1, 2, 3}


def test_exact_subtype_filter_skips_classification_when_every_kind_subtype_is_selected(monkeypatch) -> None:
    detection = Detection(0, "mosaic_ltx", 0.9, Box(10, 10, 40, 40))
    monkeypatch.setattr(
        artifact_sampler,
        "classify_candidate_artifact_type",
        lambda *_args, **_kwargs: pytest.fail("all-subtypes selection must skip per-box classification"),
    )

    retained, filtered = artifact_sampler.filter_detections_by_artifact_selection(
        (detection,),
        np.zeros((64, 64, 3), dtype=np.uint8),
        ["mosaic_fine", "mosaic_coarse", "censor_bar"],
    )
    assert retained == (detection,)
    assert filtered == 0


def _core_manifest(*kinds: SpanKind) -> CoreSpanManifest:
    records = [
        SpanRecord(
            span_id=str(uuid4()),
            start_frame=index,
            end_frame=index,
            kind=kind,
            rois=[SpanROI(frame=index, x0=2, y0=3, x1=20, y1=22)],
        )
        for index, kind in enumerate(kinds)
    ]
    source = SourceMedia(
        path="C:\\media\\source.mkv",
        sha256="a" * 64,
        width=64,
        height=48,
        fps_num=24,
        fps_den=1,
        time_base_num=1,
        time_base_den=24,
    )
    return CoreSpanManifest(job_id=str(uuid4()), source=source, spans=records)


def test_executor_filters_unselected_spans_and_disables_unselected_blur_backend(tmp_path: Path, monkeypatch) -> None:
    manifest = _core_manifest(SpanKind.MOSAIC_LTX, SpanKind.LOCALIZED_BLUR)
    captured: dict[str, object] = {}

    class FakeFrame:
        def to_ndarray(self, *, format: str):
            assert format == "rgb24"
            return np.zeros((48, 64, 3), dtype=np.uint8)

    class FakeContainer:
        def __init__(self):
            stream = SimpleNamespace(codec_context=SimpleNamespace(thread_type=None))
            self.streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, _stream):
            return [FakeFrame(), FakeFrame()]

    monkeypatch.setattr(executor_module, "_open_v2_video_container", lambda *_args, **_kwargs: FakeContainer())
    from nirmal.restore import multi_specialist

    class FakeOrchestrator:
        def __init__(self, *, config, face_identity_refiner, local_runtime=None):
            captured["config"] = config
            captured["local_runtime"] = local_runtime

        def restore_frames_to_sink(self, frames, regions, sink, *, cancel_check=None):
            captured["regions"] = regions
            sink(0, frames[0])
            sink(1, frames[1])
            return {"frames_written": len(frames)}

    monkeypatch.setattr(multi_specialist, "MultiSpecialistOrchestrator", FakeOrchestrator)
    saved: dict[int, np.ndarray] = {}
    result = executor_module._restore_with_optional_specialist_adapter(
        lambda **_kwargs: pytest.fail("filtered specialist spans must bypass the legacy restorer"),
        restore_kwargs={
            "manifest": manifest,
            "source_path": tmp_path / "unused.mkv",
            "device": "cpu",
            "frame_sink": saved.__setitem__,
            "config": SimpleNamespace(strength=1.0),
        },
        specialist_kwargs={
            "selected_artifact_types": ["mosaic_fine"],
            "restore_general_enabled": False,
            "performance_mode": "balanced",
            "blur_backend": "restormer_motion",
        },
    )

    assert result.status == "completed"
    assert tuple(saved) == (0,)
    config = captured["config"]
    assert config.blur_backend == "off"
    regions = captured["regions"]
    assert [item.kind for item in regions[0].regions] == ["mosaic_ltx"]
    assert regions[1].regions == ()


def test_executor_skip_bypass_reason_and_upfront_sidecar_collision(tmp_path: Path, monkeypatch) -> None:
    bypass = executor_module._scan_skip_bypass_payload(frame_count=120, filtered_detection_count=3)
    assert bypass == {
        "skip_bypass": True,
        "reason": "artifact_types_not_selected",
        "passthrough_frames": 120,
        "filtered_detection_count": 3,
    }

    output = tmp_path / "final.mkv"
    sidecar = output.with_suffix(".srt")
    sidecar.write_text("existing sidecar", encoding="utf-8")
    ctx = SimpleNamespace(
        control=SimpleNamespace(boundary=lambda _stage: None, stop_requested=lambda: False),
        stages=("scan", "assemble"),
        mode="restore_only_and_subtitle",
        request={
            "subtitle": {"sidecar_srt": True},
            "output": {"overwrite": "reject"},
        },
        output=output,
        source=tmp_path / "source.mkv",
    )
    monkeypatch.setattr(
        executor_module,
        "_media_info",
        lambda *_args, **_kwargs: pytest.fail("sidecar collision must be found before media rendering"),
    )
    with pytest.raises(executor_module._ExecutionError, match="sidecar already exists") as exc_info:
        executor_module.ProductionV2Executor._execute_pipeline(object.__new__(executor_module.ProductionV2Executor), ctx)
    assert exc_info.value.code == "output_collision"


def test_turbo_av1_falls_back_before_constructing_frame_mux_config(monkeypatch, tmp_path: Path) -> None:
    from nirmal.muxer.frame_mux import FrameMuxStatus

    captured: dict[str, object] = {}
    monkeypatch.setattr(executor_module, "_available_frame_mux_encoders", lambda: frozenset({"libsvtav1", "hevc_nvenc"}))

    class Bindings:
        def assemble_verified_output(self, *_args, config, **_kwargs):
            captured["config"] = config
            return SimpleNamespace(
                ok=True,
                status=FrameMuxStatus.COMPLETED,
                total_video_frames=2,
                replaced_frame_count=1,
                passthrough_frame_count=1,
                audio_streams_copied=1,
                timeline_verified=True,
                clean_passthrough_packet_copied=True,
                packet_copied_frame_count=0,
                reencoded_frame_count=2,
                fallback_reasons=(),
                details={},
            )

    executor = object.__new__(executor_module.ProductionV2Executor)
    executor._bindings = Bindings()
    executor._turbo_gpu_required = lambda _ctx: True
    ctx = SimpleNamespace(
        request={"output": {"codec": "av1", "quality": "same_as_source"}},
        mode="restore_only",
        source=tmp_path / "source.mkv",
        metrics={},
        control=SimpleNamespace(stop_requested=lambda: False),
        telemetry=SimpleNamespace(report=lambda *_args, **_kwargs: None),
    )
    source_info = SimpleNamespace(frame_count=2)
    restore = SimpleNamespace(
        clean_ranges=(),
        replacements=object(),
        results=object(),
        source_sha256="b" * 64,
        replacement_sha256={},
    )

    result = executor._assemble_restored(
        ctx,
        source_info,
        restore,
        tmp_path / "output.mkv",
        intermediate_output=False,
        stage="assemble",
    )
    assert result["total_video_frames"] == 2
    assert captured["config"].video_codec == "libsvtav1"
    assert ctx.metrics["assembly_encoder_fallback"] == {
        "requested_codec": "av1",
        "encoder": "libsvtav1",
        "reason": "av1_nvenc_unavailable",
    }
