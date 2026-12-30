from __future__ import annotations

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
    union_mask_for_frame,
)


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


def test_kiyo_client_receives_fixed_rgb_256_crop_batches(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _make_clip(source, frame_count=2)
    client = _KiyoCropClient()
    plans = _plans(2, {0: (RegionPlan("mosaic_ltx", (8, 7, 25, 26)),)})

    report = MultiSpecialistOrchestrator(
        body_restorer=client, memory_cleanup_hook=lambda: None
    ).run(source, tmp_path / "out.mp4", regions=plans)

    assert client.shapes == [(1, 256, 256, 3)]
    assert report.outside_mask_max_abs_diff == 0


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
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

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
        self.calls.append(
            {
                "shape": tuple(crops.shape),
                "has_lead": lead is not None,
                "lead_shape": tuple(lead.shape) if lead is not None else None,
                "strength": strength,
            }
        )
        return np.full_like(crops, 180)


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
    # All crops are 32px-aligned spatially
    for call in client.calls:
        _, ch, cw, _ = call["shape"]
        assert ch % 32 == 0 and cw % 32 == 0

    assert report.frame_count == 16
    assert report.audio_packet_digest_equal is True
    assert report.color_metadata_preserved is True
    assert report.frame_pts_preserved is True
    proof = json.loads(Path(report.sidecar_path or "").read_text(encoding="utf-8"))
    assert "face_mosaic" in proof["regions"]
    assert "torso_blur" in proof["regions"]
    assert proof["expected_color"] == "bt601"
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
