from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

av = pytest.importorskip("av")

from nirmal.restore.multi_specialist import (  # noqa: E402
    FrameRegions,
    MultiSpecialistConfig,
    MultiSpecialistOrchestrator,
    RegionPlan,
    _clamped_aligned_dims,
    _effective_union_mask_for_frame,
    _effective_expanded_box,
    _partition_tier_regions,
    _select_ltx_seam_cut,
    union_mask_for_frame,
)
from nirmal.restore import multi_specialist as multi_specialist_module  # noqa: E402


def _make_clip(path: Path, *, frame_count: int = 6, with_audio: bool = False) -> list[np.ndarray]:
    width, height = 64, 48
    originals: list[np.ndarray] = []
    with av.open(str(path), mode="w", format="mp4") as container:
        video = container.add_stream(
            "libx264", rate=Fraction(6, 1), options={"preset": "ultrafast", "crf": "16"}
        )
        video.codec_context.width = width
        video.codec_context.height = height
        video.codec_context.pix_fmt = "yuv420p"
        video.time_base = Fraction(1, 6)
        video.codec_context.colorspace = 5  # SMPTE 170M / BT.601
        video.codec_context.color_primaries = 6
        video.codec_context.color_trc = 6
        audio = None
        if with_audio:
            audio = container.add_stream("aac", rate=48_000)
            audio.codec_context.layout = "mono"
        pending_packets = []
        for index in range(frame_count):
            y, x = np.indices((height, width))
            image = np.stack(
                (
                    ((x * 3 + index * 17) % 256),
                    ((y * 5 + index * 11) % 256),
                    ((x + y * 2 + index * 23) % 256),
                ),
                axis=-1,
            ).astype(np.uint8)
            originals.append(image)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 6)
            for packet in video.encode(frame):
                pending_packets.append(packet)
        for packet in video.encode(None):
            pending_packets.append(packet)

        if audio is not None:
            for offset in range(0, 4096, 1024):
                samples = np.full((1, 1024), 0.15 * np.sin(offset / 110.0), dtype=np.float32)
                frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
                frame.sample_rate = 48_000
                frame.pts = offset
                frame.time_base = Fraction(1, 48_000)
                for packet in audio.encode(frame):
                    pending_packets.append(packet)
            for packet in audio.encode(None):
                pending_packets.append(packet)
        pending_packets.sort(
            key=lambda packet: Fraction(
                int(packet.dts if packet.dts is not None else packet.pts or 0) * packet.time_base
            )
        )
        for packet in pending_packets:
            container.mux(packet)
    return originals


def _decode_rgb(path: Path) -> tuple[list[np.ndarray], list[Fraction | None]]:
    frames: list[np.ndarray] = []
    pts: list[Fraction | None] = []
    with av.open(str(path), mode="r") as container:
        video = next(stream for stream in container.streams if stream.type == "video")
        for frame in container.decode(video=video.index):
            frames.append(frame.to_ndarray(format="rgb24"))
            pts.append(
                Fraction(int(frame.pts) * frame.time_base)
                if frame.pts is not None and frame.time_base is not None
                else None
            )
    return frames, pts


def _audio_payload_digest(path: Path) -> tuple[int, str]:
    count = 0
    digest = hashlib.sha256()
    with av.open(str(path), mode="r") as container:
        audio_streams = [stream for stream in container.streams if stream.type == "audio"]
        if not audio_streams:
            return 0, digest.hexdigest()
        for packet in container.demux(audio_streams):
            if packet.size:
                digest.update(bytes(packet))
                count += 1
    return count, digest.hexdigest()


def _plans(frame_count: int, by_frame: dict[int, tuple[RegionPlan, ...]]) -> tuple[FrameRegions, ...]:
    return tuple(FrameRegions(i, by_frame.get(i, ())) for i in range(frame_count))


def test_v2_adapter_streams_pre_scanned_frames_to_sink_without_mux() -> None:
    config = MultiSpecialistConfig(performance_mode="turbo_trt", restore_general_enabled=True)
    orchestrator = MultiSpecialistOrchestrator(config, body_restorer=_KiyoCropClient())
    restore_to_sink = getattr(orchestrator, "restore_frames_to_sink", None)
    assert callable(restore_to_sink), "v2 needs a no-mux frame sink adapter"

    frames = [np.zeros((8, 8, 3), dtype=np.uint8), np.full((8, 8, 3), 20, dtype=np.uint8)]
    regions = _plans(2, {0: (RegionPlan("mosaic_ltx", (2, 2, 6, 6)),)})
    output: list[tuple[int, np.ndarray]] = []
    restore_to_sink(frames, regions, lambda index, frame: output.append((index, frame.copy())))

    assert [index for index, _ in output] == [0, 1]
    assert np.all(output[0][1][3, 3] == 200)
    assert np.all(output[0][1][0, 0] == 0)
    assert np.array_equal(output[1][1], frames[1])


def test_performance_modes_default_and_balanced_selective_ltx_route() -> None:
    default = MultiSpecialistConfig()
    assert default.performance_mode == "cinema"
    assert default.restore_general_enabled is True
    assert default.use_ltx_daemon is True
    assert default.reference_face_path is None

    regions = _plans(
        4,
        {
            0: (RegionPlan("mosaic_ltx", (2, 2, 18, 18)),),
            1: (RegionPlan("localized_blur", (2, 2, 22, 22)),),
            2: (RegionPlan("localized_blur", (0, 0, 60, 60)),),
            3: (RegionPlan("face_mosaic", (8, 8, 24, 24)),),
        },
    )
    ltx_regions, specialist_regions = _partition_tier_regions(
        regions,
        width=64,
        height=48,
        performance_mode="balanced",
        restore_general_enabled=True,
    )
    assert [tuple(item.kind for item in frame.regions) for frame in ltx_regions] == [
        (), (), ("localized_blur",), ("face_mosaic",)
    ]
    assert [tuple(item.kind for item in frame.regions) for frame in specialist_regions] == [
        ("mosaic_ltx",), ("localized_blur",), (), ()
    ]


def test_general_toggle_keeps_face_lane_and_forwards_reference_face() -> None:
    calls: list[tuple[str, tuple[int, ...]]] = []

    class _IdentityRefiner:
        def __init__(self) -> None:
            self.reference_face_path = None
            self.kinds: tuple[tuple[str, ...], ...] = ()

        def refine(self, frames, regions, *, reference_face_path=None, **_):
            self.reference_face_path = reference_face_path
            self.kinds = tuple(tuple(region.kind for region in frame.regions) for frame in regions)
            return frames

    refiner = _IdentityRefiner()
    config = MultiSpecialistConfig(
        performance_mode="turbo_trt",
        restore_general_enabled=False,
        enable_face_identity_lock=True,
        reference_face_path="reference.png",
    )
    orchestrator = MultiSpecialistOrchestrator(
        config,
        body_restorer=_PaintRestorer("body", calls),
        face_restorer=_PaintRestorer("face", calls),
        blur_restorer=_PaintRestorer("blur", calls),
        face_identity_refiner=refiner,
    )
    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]
    regions = _plans(
        3,
        {
            0: (RegionPlan("mosaic_ltx", (2, 2, 6, 6)),),
            1: (RegionPlan("face_mosaic", (2, 2, 6, 6)),),
            2: (RegionPlan("localized_blur", (2, 2, 6, 6)),),
        },
    )
    output: list[tuple[int, np.ndarray]] = []
    orchestrator.restore_frames_to_sink(frames, regions, lambda index, frame: output.append((index, frame)))

    assert [name for name, _ in calls] == ["face"]
    assert refiner.reference_face_path == "reference.png"
    assert refiner.kinds == ((), ("face_mosaic",), ())
    assert len(output) == 3


class _PaintRestorer:
    def __init__(self, name: str, calls: list[tuple[str, tuple[int, ...]]]) -> None:
        self.name = name
        self.calls = calls

    def restore_batch(self, frames, regions, *, kind, cancel_check=None):
        self.calls.append((self.name, tuple(item.frame_index for item in regions)))
        return [np.full_like(frame, 255) for frame in frames]


class _KiyoCropClient:
    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def restore(self, crops, *, crops_shape, crops_dtype, input_color_order, output_color_order):
        self.shapes.append(tuple(crops_shape))
        assert crops_dtype == "uint8"
        assert input_color_order == output_color_order == "RGB"
        return np.full_like(crops, 200)


def test_sequential_dispatch_and_gpu_cleanup_between_stages(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _make_clip(source, frame_count=4)
    plans = _plans(
        4,
        {
            0: (RegionPlan("mosaic_ltx", (4, 5, 18, 22)),),
            1: (RegionPlan("face_mosaic", (20, 8, 40, 32)),),
            2: (RegionPlan("localized_blur", (8, 20, 35, 42)),),
        },
    )
    calls: list[tuple[str, tuple[int, ...]]] = []
    cleanups: list[str] = []
    orchestrator = MultiSpecialistOrchestrator(
        body_restorer=_PaintRestorer("body", calls),
        face_restorer=_PaintRestorer("face", calls),
        blur_restorer=_PaintRestorer("blur", calls),
        memory_cleanup_hook=lambda: cleanups.append("cleanup"),
    )

    report = orchestrator.run(source, tmp_path / "out.mp4", regions=plans)

    assert [name for name, _ in calls] == ["body", "face", "blur"]
    assert calls == [("body", (0,)), ("face", (1,)), ("blur", (2,))]
    assert len(cleanups) == 4  # after detection, body, face, and blur
    assert [stage.name for stage in report.stages] == [
        "scan_route", "body_mosaic", "face_mosaic", "localized_blur", "verified_mux"
    ]
    assert report.face_mosaic_frames == 1
    assert report.localized_blur_frames == 1
    assert report.mosaic_ltx_frames == 1
    assert report.clean_passthrough_frames == 1
    assert set(report.stage_elapsed_seconds) == {
        "scan_route", "body_mosaic", "face_mosaic", "localized_blur", "verified_mux"
    }
    assert set(report.stage_fps) == set(report.stage_peak_vram_bytes)


def test_temporal_batches_split_strictly_at_hard_cut(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _make_clip(source, frame_count=4)
    plans = _plans(
        4,
        {index: (RegionPlan("mosaic_ltx", (8, 8, 24, 24)),) for index in range(4)},
    )
    calls: list[tuple[str, tuple[int, ...]]] = []
    orchestrator = MultiSpecialistOrchestrator(
        MultiSpecialistConfig(temporal_batch_frames=8),
        body_restorer=_PaintRestorer("body", calls),
        memory_cleanup_hook=lambda: None,
    )

    orchestrator.run(source, tmp_path / "out.mp4", regions=plans, hard_cut_frames=(2,))

    assert calls == [("body", (0, 1)), ("body", (2, 3))]


def test_kiyo_client_receives_native_rgb_crop_batches(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _make_clip(source, frame_count=2)
    client = _KiyoCropClient()
    plans = _plans(2, {0: (RegionPlan("mosaic_ltx", (8, 7, 25, 26)),)})

    report = MultiSpecialistOrchestrator(
        body_restorer=client, memory_cleanup_hook=lambda: None
    ).run(source, tmp_path / "out.mp4", regions=plans)

    assert client.shapes == [(1, 19, 17, 3)]
    assert report.outside_mask_max_abs_diff == 0


def test_default_kiyo_client_keeps_model_loaded_for_body_stage_and_releases_in_finally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, object] = {"release_calls": 0}
    native_crops: list[np.ndarray] = []

    class NativeKiyoClient:
        def __init__(self, *, device: str, keep_loaded: bool) -> None:
            observed["device"] = device
            observed["keep_loaded"] = keep_loaded

        def restore(
            self,
            crops,
            *,
            crops_shape,
            crops_dtype,
            input_color_order,
            output_color_order,
            **_kwargs,
        ):
            assert crops_dtype == "uint8"
            assert input_color_order == output_color_order == "RGB"
            assert tuple(crops_shape) == tuple(crops.shape)
            native_crops.append(np.asarray(crops).copy())
            return np.asarray(crops).copy()

        def release(self) -> None:
            observed["release_calls"] = int(observed["release_calls"]) + 1

    original_import = multi_specialist_module.importlib.import_module

    def import_module(name: str):
        if name == "nirmal.engines.kiyo_v4_engine":
            return SimpleNamespace(KiyoV4WorkerClient=NativeKiyoClient)
        return original_import(name)

    monkeypatch.setattr(multi_specialist_module.importlib, "import_module", import_module)
    config = MultiSpecialistConfig(
        device="cpu", performance_mode="turbo_trt", unified_ltx_subject=False
    )
    client = multi_specialist_module._load_default_body_restorer(config, force_kiyo=True)
    frames = [np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)]
    regions = (FrameRegions(0, (RegionPlan("mosaic_ltx", (10, 8, 40, 28)),)),)
    output: list[np.ndarray] = []
    orchestrator = MultiSpecialistOrchestrator(
        config,
        body_restorer=client,
        memory_cleanup_hook=lambda: None,
    )

    orchestrator.restore_frames_to_sink(frames, regions, lambda _index, frame: output.append(frame))

    assert observed["keep_loaded"] is True
    assert observed["device"] == "cpu"
    assert native_crops[0].shape == (1, 20, 30, 3)
    assert np.array_equal(native_crops[0][0], frames[0][8:28, 10:40])
    assert np.array_equal(output[0], frames[0])
    assert observed["release_calls"] == 1

    class FailingClient(NativeKiyoClient):
        def restore(self, *args, **kwargs):
            raise RuntimeError("synthetic body restore failure")

    failing_client = FailingClient(device="cpu", keep_loaded=True)
    failing = MultiSpecialistOrchestrator(
        config,
        body_restorer=failing_client,
        memory_cleanup_hook=lambda: None,
    )
    with pytest.raises(RuntimeError, match="synthetic body restore failure"):
        failing.restore_frames_to_sink(frames, regions, lambda *_args: None)
    assert observed["release_calls"] == 2


def test_kiyo_crop_output_keeps_cosine_feathered_roi_edges() -> None:
    source = np.zeros((12, 12, 3), dtype=np.uint8)
    region = RegionPlan("mosaic_ltx", (2, 2, 10, 10), feather_px=3)

    def restore(crops, *, crops_shape, crops_dtype, input_color_order, output_color_order):
        assert tuple(crops_shape) == (1, 8, 8, 3)
        return np.full_like(crops, 240)

    result = multi_specialist_module._restore_kiyo_crops(
        restore,
        [source],
        (FrameRegions(0, (region,)),),
        "mosaic_ltx",
        None,
    )[0]

    assert np.array_equal(result[2, 2], source[2, 2])
    assert 0 < int(result[3, 5, 0]) < 240
    assert np.array_equal(result[5, 5], np.full((3,), 240, dtype=np.uint8))


def test_kiyo_groups_contiguous_crops_with_growing_boxes_into_one_batch() -> None:
    widths = (100, 102, 104, 106, 108, 110)
    frames = [
        np.full((40, 180, 3), index + 1, dtype=np.uint8)
        for index in range(len(widths))
    ]
    regions = tuple(
        FrameRegions(
            index,
            (RegionPlan("mosaic_ltx", (30, 10, 30 + width, 22)),),
        )
        for index, width in enumerate(widths)
    )
    calls: list[tuple[int, ...]] = []

    def restore(crops, *, crops_shape, crops_dtype, input_color_order, output_color_order):
        calls.append(tuple(crops_shape))
        assert crops_dtype == "uint8"
        assert input_color_order == output_color_order == "RGB"
        return np.stack(
            [np.full_like(crop, 80 + index) for index, crop in enumerate(crops)]
        )

    output = multi_specialist_module._restore_kiyo_crops(
        restore, frames, regions, "mosaic_ltx", None
    )

    assert calls == [(6, 12, 110, 3)]
    for index, (frame, restored, width) in enumerate(zip(frames, output, widths, strict=True)):
        mask = np.zeros(frame.shape[:2], dtype=bool)
        mask[10:22, 30 : 30 + width] = True
        assert np.array_equal(restored[10:22, 30 : 30 + width], np.full((12, width, 3), 80 + index))
        assert np.array_equal(restored[~mask], frame[~mask])


def test_localized_blur_coalesces_overlaps_but_keeps_distant_boxes_separate() -> None:
    frame = np.zeros((800, 1200, 3), dtype=np.uint8)
    boxes = (
        (400, 200, 700, 600),
        (420, 250, 720, 650),
        (410, 300, 680, 700),
        (50, 50, 150, 150),
        (900, 500, 1050, 650),
    )
    regions = (
        FrameRegions(
            0,
            tuple(RegionPlan("localized_blur", box) for box in boxes),
        ),
    )

    class BlurClient:
        def __init__(self) -> None:
            self.calls: list[tuple[tuple[int, int, int, int], ...]] = []

        def restore_blur_sequence(self, frames, frame_boxes):
            self.calls.append(tuple(frame_boxes))
            return [image.copy() for image in frames]

    client = BlurClient()

    multi_specialist_module._restore_batch(
        client, [frame], regions, kind="localized_blur", cancel_check=None
    )

    assert client.calls == [
        ((400, 200, 720, 700),),
        ((50, 50, 150, 150),),
        ((900, 500, 1050, 650),),
    ]


def test_injected_kiyo_client_is_kept_loaded_only_for_body_stage() -> None:
    class InjectedKiyoClient:
        def __init__(self) -> None:
            self.keep_loaded = False
            self.restore_keep_loaded: list[bool] = []
            self.release_keep_loaded: list[bool] = []

        def restore(
            self,
            crops,
            *,
            crops_shape,
            crops_dtype,
            input_color_order,
            output_color_order,
        ):
            self.restore_keep_loaded.append(self.keep_loaded)
            return np.asarray(crops).copy()

        def release(self) -> None:
            self.release_keep_loaded.append(self.keep_loaded)

    client = InjectedKiyoClient()
    frames = [np.zeros((32, 40, 3), dtype=np.uint8)]
    regions = (FrameRegions(0, (RegionPlan("mosaic_ltx", (4, 5, 20, 22)),)),)
    output: list[np.ndarray] = []
    orchestrator = MultiSpecialistOrchestrator(
        MultiSpecialistConfig(
            performance_mode="turbo_trt",
            unified_ltx_subject=False,
        ),
        body_restorer=client,
        memory_cleanup_hook=lambda: None,
    )

    orchestrator.restore_frames_to_sink(
        frames, regions, lambda _index, image: output.append(image.copy())
    )

    assert client.restore_keep_loaded == [True]
    assert client.keep_loaded is False
    assert client.release_keep_loaded == [False]
    assert np.array_equal(output[0], frames[0])


@pytest.mark.parametrize(
    ("kind", "config", "stage_name"),
    [
        (
            "face_mosaic",
            MultiSpecialistConfig(
                face_backend="off",
                performance_mode="turbo_trt",
                unified_ltx_subject=False,
            ),
            "face_mosaic",
        ),
        (
            "localized_blur",
            MultiSpecialistConfig(
                restore_general_enabled=False,
                performance_mode="turbo_trt",
                unified_ltx_subject=False,
            ),
            "localized_blur",
        ),
    ],
)
def test_disabled_specialist_regions_are_counted_as_skipped_in_report_and_sidecar(
    tmp_path: Path,
    kind: str,
    config: MultiSpecialistConfig,
    stage_name: str,
) -> None:
    source = tmp_path / f"{kind}.mp4"
    _make_clip(source, frame_count=1)
    plans = _plans(1, {0: (RegionPlan(kind, (8, 8, 28, 28)),)})

    report = MultiSpecialistOrchestrator(
        config,
        memory_cleanup_hook=lambda: None,
    ).run(source, tmp_path / f"{kind}-out.mp4", regions=plans)

    assert report.stage_counts[stage_name] == {
        "detected_frames": 1,
        "restored_frames": 0,
        "skipped_frames": 1,
    }
    proof = json.loads(Path(report.sidecar_path or "").read_text(encoding="utf-8"))
    assert proof["stage_counts"][stage_name] == {
        "detected_frames": 1,
        "restored_frames": 0,
        "skipped_frames": 1,
    }


def test_exact_outside_mask_pixels_and_clean_skip_bypass(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _make_clip(source, frame_count=3)
    originals, _ = _decode_rgb(source)
    plans = _plans(
        3,
        {0: (RegionPlan("mosaic_ltx", (10, 9, 30, 31), feather_px=2),)},
    )
    orchestrator = MultiSpecialistOrchestrator(
        body_restorer=_PaintRestorer("body", []), memory_cleanup_hook=lambda: None
    )

    report = orchestrator.run(source, tmp_path / "out.mp4", regions=plans)
    rendered, _ = _decode_rgb(tmp_path / "out.mp4")
    mask = union_mask_for_frame(64, 48, plans[0])

    assert report.outside_mask_max_abs_diff == 0
    assert np.array_equal(rendered[0][~mask], originals[0][~mask])
    assert np.array_equal(rendered[1], originals[1])
    assert np.array_equal(rendered[2], originals[2])
    assert report.clean_passthrough_frames == 2


def test_sidecar_contains_face_blur_and_body_boxes(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _make_clip(source, frame_count=3)
    scan_result = SimpleNamespace(
        hard_cut_frames=(),
        manifest=SimpleNamespace(
            spans=(
                SimpleNamespace(
                    kind="face_mosaic", start_frame=0, end_frame=0, confidence=0.91,
                    rois=((0, SimpleNamespace(x0=3, y0=4, x1=18, y1=20)),),
                ),
                SimpleNamespace(
                    kind="localized_blur", start_frame=1, end_frame=1, confidence=0.87,
                    rois=((1, SimpleNamespace(x0=21, y0=8, x1=45, y1=34)),),
                ),
                SimpleNamespace(
                    kind="mosaic_ltx", start_frame=2, end_frame=2, confidence=0.99,
                    rois=((2, SimpleNamespace(x0=30, y0=20, x1=58, y1=42)),),
                ),
            )
        ),
    )
    report = MultiSpecialistOrchestrator(
        body_restorer=_PaintRestorer("body", []),
        face_restorer=_PaintRestorer("face", []),
        blur_restorer=_PaintRestorer("blur", []),
        memory_cleanup_hook=lambda: None,
    ).run(source, tmp_path / "out.mp4", scan_result=scan_result)

    sidecar_path = Path(report.sidecar_path or "")
    proof = json.loads(sidecar_path.read_text(encoding="utf-8"))
    flat = [region for frame in proof["frames"] for region in frame["regions"]]
    assert [(item["kind"], item["box"]) for item in flat] == [
        ("face_mosaic", [3, 4, 18, 20]),
        ("localized_blur", [21, 8, 45, 34]),
        ("mosaic_ltx", [30, 20, 58, 42]),
    ]
    assert [item["confidence"] for item in flat] == [0.91, 0.87, 0.99]
    assert proof["counts"] == {
        "clean_passthrough": 0,
        "face_mosaic": 1,
        "localized_blur": 1,
        "mosaic_ltx": 1,
        "prior_demosaic_rescue": 0,
    }
    assert proof["performance_mode"] == "cinema"
    assert proof["ltx_daemon_reused"] is False
    assert proof["ltx_model_load_seconds"] == 0.0
    assert proof["ltx_inference_seconds"] == 0.0
    assert proof["resolved_resident_blocks"] is None
    assert {stage["name"] for stage in proof["stages"]} == {
        "scan_route", "body_mosaic", "face_mosaic", "localized_blur", "verified_mux"
    }


def test_pyav_mp4_preserves_bt601_pts_and_bit_exact_aac_packets(tmp_path: Path) -> None:
    source = tmp_path / "source-av.mp4"
    _make_clip(source, frame_count=6, with_audio=True)
    output = tmp_path / "restored-av.mp4"
    plans = _plans(6, {})

    report = MultiSpecialistOrchestrator(memory_cleanup_hook=lambda: None).run(
        source, output, regions=plans
    )

    source_frames, source_pts = _decode_rgb(source)
    output_frames, output_pts = _decode_rgb(output)
    source_audio = _audio_payload_digest(source)
    output_audio = _audio_payload_digest(output)
    with av.open(str(output), mode="r") as container:
        audio_stream = next(stream for stream in container.streams if stream.type == "audio")
        assert audio_stream.codec_context.name == "aac"

    assert report.frame_count == 6
    assert len(output_frames) == len(source_frames) == 6
    assert output_pts == source_pts
    assert report.frame_pts_preserved is True
    assert report.color_metadata_preserved is True
    assert report.color_matrix_adapted_for_rgb is True
    assert report.audio_packet_digest_equal is True
    assert output_audio == source_audio
    assert report.outside_mask_max_abs_diff == 0
    proof = json.loads(Path(report.sidecar_path or "").read_text(encoding="utf-8"))
    assert proof["verification"]["outside_mask_exact_verified"] is True
    assert proof["verification"]["outside_mask_max_abs_diff"] == 0
    assert proof["verification"]["source_color_metadata"]["colorspace"] == 5
    assert proof["verification"]["output_color_metadata"]["colorspace"] == 0


def test_union_mask_clips_feathered_roi_to_source_geometry() -> None:
    mask = union_mask_for_frame(
        8,
        6,
        (RegionPlan("face_mosaic", (0, 1, 3, 4), feather_px=2),),
    )

    assert mask.dtype == np.bool_
    assert mask.shape == (6, 8)
    assert mask[:, :5].all()
    assert not mask[:, 5:].any()
    grouped = union_mask_for_frame(
        8,
        6,
        {"face_mosaic": (RegionPlan("face_mosaic", (6, 1, 8, 4)),)},
    )
    assert grouped[:, 6:].any()


class _FakeUnifiedLtxClient:
    def __init__(self, colors: tuple[int, ...] = (180,), events: list[str] | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self.colors = colors
        self.events = events

    def restore(
        self,
        crops,
        *,
        crops_shape=None,
        crops_dtype="uint8",
        input_color_order="RGB",
        lead=None,
        lead_shape=None,
        lead_dtype=None,
        lead_color_order=None,
        output_color_order="RGB",
        strength=1.05,
    ):
        if self.events is not None:
            self.events.append("ltx")
        call_index = len(self.calls)
        self.calls.append(
            {
                "shape": tuple(crops.shape),
                "has_lead": lead is not None,
                "lead_shape": tuple(lead.shape) if lead is not None else None,
                "lead": np.asarray(lead).copy() if lead is not None else None,
                "strength": strength,
            }
        )
        return np.full_like(crops, self.colors[min(call_index, len(self.colors) - 1)])


class _PersistentFakeLtxClient(_FakeUnifiedLtxClient):
    @contextmanager
    def persistent_session(self):
        assert self.events is not None
        self.events.append("daemon_enter")
        try:
            yield self
        finally:
            self.events.append("daemon_exit")


def test_ltx_seam_cut_uses_midpoint_for_short_overlaps_and_minimum_score() -> None:
    source = np.zeros((6, 2, 2, 3), dtype=np.uint8)
    source[1:] = 80
    previous = {index: np.zeros((2, 2, 3), dtype=np.uint8) for index in range(1, 5)}
    current = {index: np.full((2, 2, 3), 20, dtype=np.uint8) for index in range(1, 5)}
    current[3].fill(0)

    assert _select_ltx_seam_cut(
        (1, 2), source_frames=source, previous_restored=previous, current_restored=current
    ) == 2
    assert _select_ltx_seam_cut(
        (1, 2, 3, 4),
        source_frames=source,
        previous_restored=previous,
        current_restored=current,
    ) == 3


def test_ltx_crop_dims_preserve_native_size_and_downscale_to_even_dimensions() -> None:
    assert MultiSpecialistConfig().ltx_max_crop_dim == 832
    assert MultiSpecialistConfig().ltx_seam_mode == "single_owner"
    assert _clamped_aligned_dims(720, 736, max_dim=832) == (720, 736)
    height, width = _clamped_aligned_dims(900, 1200, max_dim=832)
    assert (height, width) == (624, 832)
    assert height % 2 == width % 2 == 0


def test_effective_expanded_box_clips_padding_and_feather() -> None:
    assert _effective_expanded_box((4, 8, 20, 24), 32, 30, 12, 6) == (0, 0, 32, 30)


def test_unified_ltx_subject_windows_respect_hard_cuts_lead_and_playable_h264(tmp_path: Path) -> None:
    source = tmp_path / "source-ltx.mp4"
    _make_clip(source, frame_count=16, with_audio=True)
    plans = _plans(
        16,
        {
            i: (
                RegionPlan("face_mosaic", (16, 4, 36, 20)),
                RegionPlan("localized_blur", (14, 20, 42, 40)),
            )
            for i in range(16)
        },
    )
    client = _FakeUnifiedLtxClient()
    cfg = MultiSpecialistConfig(
        body_mosaic_model="kiyo-ltx-v1.2",
        unified_ltx_subject=True,
        ltx_window_frames=10,
        ltx_overlap_frames=2,
        ltx_crop_margin_px=8,
        ltx_feather_px=4,
        output_encoding="playable_h264",
    )
    output = tmp_path / "restored-ltx.mp4"
    report = MultiSpecialistOrchestrator(
        cfg,
        body_restorer=client,
        memory_cleanup_hook=lambda: None,
    ).run(source, output, regions=plans, hard_cut_frames=(12,))

    # Shot 0 (0..11, 12 frames) -> window 1 (0..9, no lead) + window 2 (8..11, with 2-frame lead)
    # Shot 1 (12..15, 4 frames) -> window 3 (12..15, NO lead across hard cut!)
    assert len(client.calls) == 3
    assert client.calls[0]["has_lead"] is False
    assert client.calls[1]["has_lead"] is True
    assert client.calls[1]["lead_shape"][0] == 2
    assert client.calls[2]["has_lead"] is False
    # The worker pads and trims internally, so native crop pixels stay unresampled.
    assert client.calls[0]["shape"][1:3] == (48, 64)
    assert np.array_equal(client.calls[1]["lead"], np.full((2, 48, 64, 3), 180, dtype=np.uint8))

    assert report.frame_count == 16
    assert report.audio_packet_digest_equal is True
    assert report.color_metadata_preserved is True
    assert report.frame_pts_preserved is True
    assert report.outside_mask_max_abs_diff is None
    proof = json.loads(Path(report.sidecar_path or "").read_text(encoding="utf-8"))
    assert proof["verification"]["outside_mask_exact_verified"] is False
    assert proof["verification"]["outside_mask_max_abs_diff"] is None
    assert "face_mosaic" in proof["regions"]
    assert "torso_blur" in proof["regions"]
    assert proof["expected_color"] == "bt601"
    assert proof["effective_mask_expand_px"] == 16
    assert len(proof["ltx_windows"]) == 3
    assert proof["ltx_windows"][0]["crop_box"] == [0, 0, 64, 48]
    assert proof["ltx_windows"][0]["scale_hw"] == [48, 64]
    assert proof["ltx_windows"][0]["scale_x"] == proof["ltx_windows"][0]["scale_y"] == 1.0
    assert proof["ltx_windows"][0]["cutover_frame"] is None
    assert proof["ltx_windows"][1]["cutover_frame"] in (8, 9)
    assert proof["regions"]["face_mosaic"]["kind"] == "mosaic"
    assert proof["regions"]["torso_blur"]["kind"] == "blur"
    assert len(proof["regions"]["face_mosaic"]["per_frame"]) == 16
    assert len(proof["regions"]["torso_blur"]["per_frame"]) == 16
    assert all(b is not None for b in proof["regions"]["face_mosaic"]["per_frame"])
    assert all(b is not None for b in proof["regions"]["torso_blur"]["per_frame"])
    # Verify proof_real sidecar discovery & normalize_regions accept our emitted sidecar directly!
    from scripts.proof.detectors import normalize_regions
    from scripts.proof.proof_real import resolve_sidecar

    assert resolve_sidecar(output, None) == Path(report.sidecar_path or "")
    norm = normalize_regions(proof["regions"])
    assert norm["face_mosaic"]["kind"] == "mosaic"
    assert norm["torso_blur"]["kind"] == "blur"


def test_balanced_ltx_preserves_feather_halo_and_sidecar_mask_parity(tmp_path: Path) -> None:
    source = tmp_path / "balanced-ltx-source.mp4"
    _make_clip(source, frame_count=2)
    originals, _ = _decode_rgb(source)
    plans = _plans(
        2,
        {0: (RegionPlan("face_mosaic", (20, 14, 40, 30), feather_px=4),)},
    )
    client = _FakeUnifiedLtxClient(colors=(220,))
    output = tmp_path / "balanced-ltx-output.mp4"
    config = MultiSpecialistConfig(performance_mode="balanced", ltx_feather_px=4)

    report = MultiSpecialistOrchestrator(
        config,
        body_restorer=client,
        memory_cleanup_hook=lambda: None,
    ).run(source, output, regions=plans)

    rendered, _ = _decode_rgb(output)
    expected_mask = _effective_union_mask_for_frame(
        np=np,
        width=64,
        height=48,
        frame_regions=plans[0],
        expand_px=12,
        feather_px=4,
    )
    proof = json.loads(Path(report.sidecar_path or "").read_text(encoding="utf-8"))
    frame_proof = next(frame for frame in proof["frames"] if frame["frame_index"] == 0)

    # x=5 is inside the LTX feather halo and outside the raw face ROI.
    assert not np.array_equal(rendered[0][22, 5], originals[0][22, 5])
    assert np.array_equal(rendered[0][~expected_mask], originals[0][~expected_mask])
    assert frame_proof["mosaic_mask_sha256"] == hashlib.sha256(expected_mask.tobytes()).hexdigest()


def test_unified_ltx_single_owner_cut_has_no_blended_overlap_frames(tmp_path: Path) -> None:
    source = tmp_path / "source-seam.mp4"
    _make_clip(source, frame_count=12)
    plans = _plans(
        12,
        {i: (RegionPlan("mosaic_ltx", (16, 4, 36, 20)),) for i in range(12)},
    )
    client = _FakeUnifiedLtxClient(colors=(100, 200))
    cfg = MultiSpecialistConfig(
        body_mosaic_model="kiyo-ltx-v1.2",
        ltx_window_frames=9,
        ltx_overlap_frames=3,
        ltx_crop_margin_px=8,
        ltx_feather_px=4,
    )
    output = tmp_path / "restored-seam.mp4"
    report = MultiSpecialistOrchestrator(
        cfg, body_restorer=client, memory_cleanup_hook=lambda: None
    ).run(source, output, regions=plans)

    rendered, _ = _decode_rgb(output)
    proof = json.loads(Path(report.sidecar_path or "").read_text(encoding="utf-8"))
    cutover = proof["ltx_windows"][1]["cutover_frame"]
    assert cutover in (6, 7, 8)
    for frame_index in (6, 7, 8):
        value = int(rendered[frame_index][10, 24, 0])
        assert value in (100, 200)
        assert value == (100 if frame_index < cutover else 200)


def test_face_identity_lock_runs_after_ltx_cleanup_and_releases_refiner(tmp_path: Path) -> None:
    source = tmp_path / "source-identity.mp4"
    _make_clip(source, frame_count=4)
    plans = _plans(4, {i: (RegionPlan("face_mosaic", (16, 4, 36, 20)),) for i in range(4)})
    events: list[str] = []
    client = _PersistentFakeLtxClient(events=events)

    class _Refiner:
        def refine(self, frames, regions, *, hard_cut_frames, cancel_check=None):
            events.append("refine")
            self.received = (len(frames), regions, tuple(hard_cut_frames), cancel_check)
            return [np.asarray(frame).copy() for frame in frames]

        def release(self):
            events.append("release")

    refiner = _Refiner()
    report = MultiSpecialistOrchestrator(
        MultiSpecialistConfig(
            body_mosaic_model="kiyo-ltx-v1.2",
            enable_face_identity_lock=True,
            ltx_window_frames=9,
            ltx_overlap_frames=2,
            ltx_crop_margin_px=8,
            ltx_feather_px=4,
        ),
        body_restorer=client,
        face_identity_refiner=refiner,
        memory_cleanup_hook=lambda: events.append("cleanup"),
    ).run(source, tmp_path / "restored-identity.mp4", regions=plans, hard_cut_frames=(2,))

    assert [stage.name for stage in report.stages][-2:] == [
        "face_identity_lock", "verified_mux"
    ]
    assert refiner.received[0] == 4
    assert tuple(item.frame_index for item in refiner.received[1]) == (0, 1, 2, 3)
    assert refiner.received[2] == (2,)
    ltx_index = events.index("ltx")
    refine_index = events.index("refine")
    release_index = events.index("release")
    daemon_exit_index = events.index("daemon_exit")
    assert events.index("daemon_enter") < ltx_index < daemon_exit_index < refine_index
    assert events.index("cleanup", ltx_index) < refine_index < release_index
    assert events.index("cleanup", release_index) > release_index
