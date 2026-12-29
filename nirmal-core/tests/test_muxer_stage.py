"""Focused tests for nirmal.muxer.frame_mux (bounded-memory Stage 2 muxer slice).

Tests exercise real PyAV/FFmpeg encoding, decoding, stream-copying, and
verification only. No test performs or claims real Kukkiri LTX model inference.
API/SQLite job orchestration and persisted restore checkpoint/resume wiring are
outside this slice.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from nirmal.muxer.frame_mux import (
    FrameMuxConfig,
    FrameMuxContractError,
    FrameMuxStatus,
    ReplacementFrameStore,
    mux_video_with_replacements,
)


def _require_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        pytest.skip("FFmpeg is required to construct real multimedia test fixtures")
    return exe


def _solid_rgb(color: tuple[int, int, int], h: int = 32, w: int = 48) -> np.ndarray:
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    return arr


def _write_vfr_mkv(path: Path, colors: list[tuple[int, int, int]], pts_ms: list[int], *, title: str = "nirmal-vfr") -> None:
    h, w = 32, 48
    with av.open(str(path), mode="w") as oc:
        oc.metadata["title"] = title
        vs = oc.add_stream("libx264", rate=24)
        vs.cctx.width = w
        vs.cctx.height = h
        vs.cctx.pix_fmt = "yuv420p"
        vs.cctx.options = {"preset": "ultrafast", "crf": "0"}
        vs.cctx.time_base = Fraction(1, 1000)
        for color, pts in zip(colors, pts_ms):
            frame = av.VideoFrame.from_ndarray(_solid_rgb(color, h=h, w=w), format="rgb24")
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            for pkt in vs.encode(frame):
                oc.mux(pkt)
        for pkt in vs.encode():
            oc.mux(pkt)


def _decode_frames_and_times(path: Path) -> tuple[list[np.ndarray], list[Fraction], dict[str, str]]:
    frames: list[np.ndarray] = []
    times: list[Fraction] = []
    with av.open(str(path), mode="r") as ic:
        meta = dict(ic.metadata)
        vs = ic.streams.video[0]
        tb = Fraction(int(vs.time_base.numerator), int(vs.time_base.denominator))
        for pkt in ic.demux(vs):
            for frame in pkt.decode():
                frames.append(frame.reformat(format="rgb24").to_ndarray())
                ftb = Fraction(int(frame.time_base.numerator), int(frame.time_base.denominator)) if frame.time_base else tb
                times.append(int(frame.pts) * ftb)
    return frames, times, meta


def _write_av_sub_mkv(path: Path, tmp_path: Path) -> None:
    ffmpeg = _require_ffmpeg()
    srt = tmp_path / "fixture.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nSample subtitle\n", encoding="utf-8")
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=blue:s=64x48:r=24:d=1",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=1",
            "-i", str(srt),
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:s:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "2", "-g", "12",
            "-c:a", "aac", "-b:a", "64k",
            "-c:s", "srt",
            "-metadata", "title=av-sub-demo",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _write_odd_rgb_avi(path: Path) -> None:
    ffmpeg = _require_ffmpeg()
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=red:s=33x31:r=10:d=0.3",
            "-c:v", "rawvideo", "-pix_fmt", "bgr24",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


# ---------------------------------------------------------------------------
# ReplacementFrameStore validation and bounded memory spill behavior
# ---------------------------------------------------------------------------


def test_replacement_store_spills_with_integrity_and_validates_contracts(tmp_path: Path) -> None:
    spill_dir = tmp_path / "spill"
    with ReplacementFrameStore(
        expected_hw=(32, 48),
        expected_frame_count=10,
        max_memory_frames=2,
        spill_dir=spill_dir,
    ) as store:
        for idx, val in ((0, 10), (2, 80), (4, 150), (6, 220)):
            store.frame_sink(idx, _solid_rgb((val, val, val), h=32, w=48))
        assert store.memory_frame_count == 2
        assert store.spilled_active_count == 2
        assert store.spilled_frame_count == 2
        assert store.frame_indices == (0, 2, 4, 6)

        # Pop spilled frame 0 and verify exact round-trip + file removal.
        f0 = store.pop(0)
        assert f0.shape == (32, 48, 3)
        assert f0.dtype == np.uint8
        assert int(f0[0, 0, 0]) == 10
        assert not (spill_dir / "frame_00000000.rgb").exists()

        # Shape, dtype, duplicate, and range checks.
        with pytest.raises(FrameMuxContractError):
            store.frame_sink(1, _solid_rgb((0, 0, 0), h=16, w=48))
        with pytest.raises(FrameMuxContractError):
            store.frame_sink(1, np.zeros((32, 48, 3), dtype=np.float32))
        with pytest.raises(FrameMuxContractError):
            store.frame_sink(2, _solid_rgb((1, 2, 3), h=32, w=48))
        with pytest.raises(FrameMuxContractError):
            store.frame_sink(10, _solid_rgb((1, 2, 3), h=32, w=48))
        with pytest.raises(FrameMuxContractError):
            store.frame_sink(-1, _solid_rgb((1, 2, 3), h=32, w=48))

        # Corrupt a remaining spilled file and confirm SHA-256 tamper rejection.
        spilled_2 = spill_dir / "frame_00000002.rgb"
        assert spilled_2.is_file()
        raw = bytearray(spilled_2.read_bytes())
        raw[0] ^= 0xFF
        spilled_2.write_bytes(bytes(raw))
        with pytest.raises(FrameMuxContractError, match="sha256"):
            store.get(2)


# ---------------------------------------------------------------------------
# Timestamp preservation, frame ordering, replacement alignment, metadata
# ---------------------------------------------------------------------------


def test_vfr_mux_preserves_timestamps_metadata_and_exact_replacement_alignment(tmp_path: Path) -> None:
    src = tmp_path / "source_vfr.mkv"
    out = tmp_path / "muxed_vfr.mkv"
    src_colors = [(20, 20, 200), (20, 180, 20), (200, 20, 20), (220, 220, 20), (20, 200, 200), (120, 120, 120)]
    pts_ms = [0, 42, 83, 167, 250, 333]
    _write_vfr_mkv(src, src_colors, pts_ms, title="nirmal-vfr-test")

    sentinel = (240, 20, 240)
    with ReplacementFrameStore(expected_hw=(32, 48), max_memory_frames=1, spill_dir=tmp_path / "spill") as store:
        store.frame_sink(1, _solid_rgb(sentinel, h=32, w=48))
        store.frame_sink(4, _solid_rgb((10, 240, 10), h=32, w=48))

        res = mux_video_with_replacements(
            source_path=src,
            output_path=out,
            replacements=store,
            config=FrameMuxConfig(
                video_codec="libx264",
                codec_options=(("preset", "ultrafast"), ("crf", "0")),
                expected_clean_ranges=((0, 0), (2, 3), (5, 5)),
                consume_replacements=True,
            ),
        )

    assert res.ok is True
    assert res.status is FrameMuxStatus.COMPLETED
    assert res.total_video_frames == 6
    assert res.replaced_frame_count == 2
    assert res.passthrough_frame_count == 4
    # Truthful provenance: RGB splicing re-encodes video, never falsely claims packet-level copy.
    assert res.video_reencoded is True
    assert res.clean_passthrough_packet_copied is False
    assert res.timeline_verified is True
    assert res.metadata_preserved is True

    out_frames, out_times, out_meta = _decode_frames_and_times(out)
    assert len(out_frames) == 6
    assert [int(t * 1000) for t in out_times] == pts_ms
    assert {k.casefold(): v for k, v in out_meta.items()}.get("title") == "nirmal-vfr-test"

    # Replaced frames reflect exact sentinel colors; passthrough frames match source colors.
    assert np.abs(out_frames[1].mean(axis=(0, 1)) - np.array(sentinel)).max() < 8.0
    assert np.abs(out_frames[4].mean(axis=(0, 1)) - np.array((10, 240, 10))).max() < 8.0
    for idx in (0, 2, 3, 5):
        assert np.abs(out_frames[idx].mean(axis=(0, 1)) - np.array(src_colors[idx])).max() < 8.0


def test_bframes_with_audio_and_srt_subtitles_preserved_in_mkv(tmp_path: Path) -> None:
    src = tmp_path / "av_sub.mkv"
    out = tmp_path / "out_av_sub.mkv"
    _write_av_sub_mkv(src, tmp_path)

    src_frames, src_times, _ = _decode_frames_and_times(src)
    with av.open(str(src), mode="r") as ic:
        src_audio_pkts = sum(1 for p in ic.demux(ic.streams.audio[0]) if p.dts is not None or p.pts is not None)
    with av.open(str(src), mode="r") as ic:
        src_sub_payloads = [bytes(p) for p in ic.demux(ic.streams.subtitles[0]) if p.dts is not None or p.pts is not None]

    with ReplacementFrameStore(expected_hw=(48, 64)) as store:
        store.frame_sink(5, _solid_rgb((230, 30, 30), h=48, w=64))
        store.frame_sink(15, _solid_rgb((30, 230, 30), h=48, w=64))
        res = mux_video_with_replacements(
            source_path=src,
            output_path=out,
            replacements=store,
            config=FrameMuxConfig(
                video_codec="libx264",
                codec_options=(("preset", "ultrafast"), ("crf", "0")),
            ),
        )

    assert res.ok is True
    assert res.total_video_frames == len(src_frames) == 24
    assert res.replaced_frame_count == 2
    assert res.passthrough_frame_count == 22
    assert res.audio_streams_copied == 1
    assert res.subtitle_streams_copied == 1
    assert res.timeline_verified is True

    out_frames, out_times, _ = _decode_frames_and_times(out)
    assert out_times == src_times
    assert np.abs(out_frames[5].mean(axis=(0, 1)) - np.array((230, 30, 30))).max() < 8.0
    assert np.abs(out_frames[15].mean(axis=(0, 1)) - np.array((30, 230, 30))).max() < 8.0
    assert np.abs(out_frames[0].mean(axis=(0, 1)) - np.array((0, 0, 255))).max() < 12.0

    with av.open(str(out), mode="r") as vc:
        out_audio_pkts = sum(1 for p in vc.demux(vc.streams.audio[0]) if p.dts is not None or p.pts is not None)
    with av.open(str(out), mode="r") as vc:
        out_sub_payloads = [bytes(p) for p in vc.demux(vc.streams.subtitles[0]) if p.dts is not None or p.pts is not None]
    assert out_audio_pkts == src_audio_pkts
    assert out_sub_payloads == src_sub_payloads


def test_nonzero_start_pts_and_zero_replacement_passthrough_and_mid_cancel(tmp_path: Path) -> None:
    src = tmp_path / "offset_vfr.mkv"
    out = tmp_path / "offset_out.mkv"
    colors = [(30, 60, 180), (60, 180, 60), (180, 60, 60), (180, 180, 60)]
    pts_ms = [1000, 1042, 1083, 1167]
    _write_vfr_mkv(src, colors, pts_ms, title="nonzero-start")

    with ReplacementFrameStore(expected_hw=(32, 48)) as empty_store:
        res = mux_video_with_replacements(
            source_path=src,
            output_path=out,
            replacements=empty_store,
            config=FrameMuxConfig(
                video_codec="libx264",
                codec_options=(("preset", "ultrafast"), ("crf", "0")),
            ),
        )
    assert res.ok is True
    assert res.replaced_frame_count == 0
    assert res.passthrough_frame_count == 4
    assert res.video_reencoded is True
    assert res.clean_passthrough_packet_copied is False
    _, out_times, _ = _decode_frames_and_times(out)
    assert [int(t * 1000) for t in out_times] == pts_ms

    # Mid-mux cancellation cleans up partial output and leaves no published file.
    cancel_out = tmp_path / "mid_cancel.mkv"
    checks = {"n": 0}

    def cancel_midway() -> bool:
        checks["n"] += 1
        return checks["n"] > 3

    with ReplacementFrameStore(expected_hw=(32, 48)) as empty_store:
        res_cancel = mux_video_with_replacements(
            source_path=src,
            output_path=cancel_out,
            replacements=empty_store,
            config=FrameMuxConfig(codec_options=(("preset", "ultrafast"), ("crf", "0"))),
            cancel_check=cancel_midway,
        )
    assert res_cancel.status is FrameMuxStatus.CANCELLED
    assert not cancel_out.exists()
    assert not list(tmp_path.glob("*.partial*"))


def test_cancel_that_arrives_during_output_verification_prevents_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nirmal.muxer.frame_mux as frame_mux

    src = tmp_path / "pre_publish_src.mkv"
    out = tmp_path / "pre_publish_out.mkv"
    _write_vfr_mkv(src, [(30, 60, 180), (60, 180, 60)], [0, 42], title="pre-publish-cancel")

    cancel_event = threading.Event()
    original_verify = frame_mux._verify_muxed_output

    def verify_then_receive_cancel(*args, **kwargs):
        result = original_verify(*args, **kwargs)
        # A pause or cancel lands while the complete partial output is being verified.
        cancel_event.set()
        return result

    monkeypatch.setattr(frame_mux, "_verify_muxed_output", verify_then_receive_cancel)
    with ReplacementFrameStore(expected_hw=(32, 48)) as empty_store:
        res = mux_video_with_replacements(
            source_path=src,
            output_path=out,
            replacements=empty_store,
            config=FrameMuxConfig(codec_options=(("preset", "ultrafast"), ("crf", "0"))),
            cancel_event=cancel_event,
        )

    assert res.status is FrameMuxStatus.CANCELLED
    assert not out.exists()
    assert not list(tmp_path.glob("*.partial*"))


# ---------------------------------------------------------------------------
# Clean passthrough constraints, range/shape validation, unsupported/cancel
# ---------------------------------------------------------------------------


def test_clean_passthrough_violation_and_out_of_range_and_shape_mismatch_fail(tmp_path: Path) -> None:
    src = tmp_path / "src.mkv"
    out = tmp_path / "out.mkv"
    _write_vfr_mkv(src, [(10, 10, 10)] * 4, [0, 40, 80, 120])

    # Violation of declared clean passthrough range.
    with ReplacementFrameStore(expected_hw=(32, 48)) as store_clean:
        store_clean.frame_sink(2, _solid_rgb((200, 0, 0), h=32, w=48))
        res_clean = mux_video_with_replacements(
            source_path=src,
            output_path=out,
            replacements=store_clean,
            config=FrameMuxConfig(expected_clean_ranges=((1, 3),)),
        )
    assert res_clean.status is FrameMuxStatus.FAILED
    assert res_clean.error_code == "clean_passthrough_violation"
    assert not out.exists()

    # Replacement frame index beyond source frame count.
    with ReplacementFrameStore(expected_hw=(32, 48)) as store_oob:
        store_oob.frame_sink(9, _solid_rgb((200, 0, 0), h=32, w=48))
        res_oob = mux_video_with_replacements(
            source_path=src,
            output_path=out,
            replacements=store_oob,
            config=FrameMuxConfig(codec_options=(("preset", "ultrafast"), ("crf", "0"))),
        )
    assert res_oob.status is FrameMuxStatus.FAILED
    assert res_oob.error_code == "replacement_out_of_range"
    assert not out.exists()

    # Spatial shape mismatch against source video.
    with ReplacementFrameStore(expected_hw=(16, 16)) as store_shape:
        store_shape.frame_sink(0, _solid_rgb((200, 0, 0), h=16, w=16))
        res_shape = mux_video_with_replacements(
            source_path=src,
            output_path=out,
            replacements=store_shape,
        )
    assert res_shape.status is FrameMuxStatus.FAILED
    assert res_shape.error_code == "replacement_shape_mismatch"
    assert not out.exists()


def test_unsupported_container_codec_odd_dimensions_overwrite_and_cancel(tmp_path: Path) -> None:
    # SRT subtitle stream cannot be stream-copied into MP4 -> explicit UNAVAILABLE.
    src_sub = tmp_path / "av_sub.mkv"
    out_mp4 = tmp_path / "bad_out.mp4"
    _write_av_sub_mkv(src_sub, tmp_path)
    with ReplacementFrameStore(expected_hw=(48, 64)) as store:
        res_codec = mux_video_with_replacements(
            source_path=src_sub,
            output_path=out_mp4,
            replacements=store,
        )
    assert res_codec.status is FrameMuxStatus.UNAVAILABLE
    assert res_codec.error_code == "codec_container_unsupported"
    assert not out_mp4.exists()

    # Unavailable encoder name -> explicit UNAVAILABLE.
    with ReplacementFrameStore() as empty_store:
        res_enc = mux_video_with_replacements(
            source_path=src_sub,
            output_path=tmp_path / "no_enc.mkv",
            replacements=empty_store,
            config=FrameMuxConfig(video_codec="nonexistent_codec_xyz"),
        )
    assert res_enc.status is FrameMuxStatus.UNAVAILABLE
    assert res_enc.error_code == "encoder_unavailable"

    # Odd dimensions with yuv420p -> explicit FAILED instead of silently cropping/resizing.
    odd_src = tmp_path / "odd.avi"
    odd_out = tmp_path / "odd_out.mkv"
    _write_odd_rgb_avi(odd_src)
    with ReplacementFrameStore() as empty_store:
        res_odd = mux_video_with_replacements(
            source_path=odd_src,
            output_path=odd_out,
            replacements=empty_store,
            config=FrameMuxConfig(video_codec="libx264", pix_fmt="yuv420p"),
        )
    assert res_odd.status is FrameMuxStatus.FAILED
    assert res_odd.error_code == "unsupported_dimensions"
    assert not odd_out.exists()

    # Refuse overwriting existing output by default and refuse in-place overwrite.
    existing = tmp_path / "existing.mkv"
    existing.write_bytes(b"keep-me")
    with ReplacementFrameStore() as empty_store:
        res_exists = mux_video_with_replacements(
            source_path=src_sub,
            output_path=existing,
            replacements=empty_store,
        )
        res_inplace = mux_video_with_replacements(
            source_path=src_sub,
            output_path=src_sub,
            replacements=empty_store,
        )
    assert res_exists.status is FrameMuxStatus.FAILED
    assert res_exists.error_code == "output_exists"
    assert existing.read_bytes() == b"keep-me"
    assert res_inplace.status is FrameMuxStatus.FAILED
    assert res_inplace.error_code == "in_place_overwrite_forbidden"

    # Cancellation leaves no partial or published output file.
    cancel_event = threading.Event()
    cancel_event.set()
    cancel_out = tmp_path / "cancelled.mkv"
    with ReplacementFrameStore() as empty_store:
        res_cancel = mux_video_with_replacements(
            source_path=src_sub,
            output_path=cancel_out,
            replacements=empty_store,
            cancel_event=cancel_event,
        )
    assert res_cancel.status is FrameMuxStatus.CANCELLED
    assert not cancel_out.exists()
