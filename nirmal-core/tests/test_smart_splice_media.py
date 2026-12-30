from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from nirmal.muxer.frame_mux import FrameMuxConfig, FrameMuxStatus, ReplacementFrameStore, mux_video_with_replacements


def _ffmpeg(*args: str) -> str:
    executable = shutil.which("ffmpeg")
    assert executable is not None, "FFmpeg is required for the real SmartSplice media tests"
    result = subprocess.run(
        [executable, "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return executable


def _h264_source(path: Path, *, frames: int = 240, fps: int = 30, gop: int = 24, open_gop: bool = False, audio: bool = True) -> None:
    duration = frames / fps
    args = [
        "-f", "lavfi", "-i", f"testsrc2=size=128x72:rate={fps}:duration={duration}",
    ]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}"]
    args += ["-map", "0:v:0"]
    if audio:
        args += ["-map", "1:a:0"]
    args += [
        "-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
        "-bf", "3" if open_gop else "2", "-x264-params",
        f"open-gop={1 if open_gop else 0}:bframes={3 if open_gop else 2}:keyint={gop}:min-keyint={gop}:scenecut=0",
        "-video_track_timescale", "90000",
    ]
    if audio:
        args += ["-c:a", "aac", "-b:a", "96k", "-shortest"]
    args.append(str(path))
    _ffmpeg(*args)


def _hevc_source(path: Path, *, frames: int = 48, gop: int = 24) -> None:
    _ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=size=128x72:rate=24:duration={frames / 24}",
        "-frames:v", str(frames), "-an", "-c:v", "libx265", "-pix_fmt", "yuv420p",
        "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "0",
        "-x265-params", f"keyint={gop}:min-keyint={gop}:scenecut=0:open-gop=0:repeat-headers=1:bframes=0:pools=1:frame-threads=1",
        str(path),
    )


def _decoded_rgb(path: Path) -> tuple[list[np.ndarray], list[Fraction]]:
    frames: list[np.ndarray] = []
    times: list[Fraction] = []
    with av.open(str(path), mode="r") as container:
        stream = next(stream for stream in container.streams if stream.type == "video")
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
            assert frame.pts is not None
            times.append(Fraction(frame.pts) * Fraction(stream.time_base))
    return frames, times


def _audio_packet_payloads(path: Path) -> list[bytes]:
    payloads: list[bytes] = []
    with av.open(str(path), mode="r") as container:
        audio_indexes = {stream.index for stream in container.streams if stream.type == "audio"}
        for packet in container.demux():
            if packet.stream.index in audio_indexes and packet.size:
                payloads.append(bytes(packet))
    return payloads


def _assert_ffmpeg_decode_clean(executable: str, path: Path) -> None:
    result = subprocess.run(
        [executable, "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def _replacements(indices: range | tuple[int, ...], *, width: int = 128, height: int = 72) -> ReplacementFrameStore:
    store = ReplacementFrameStore(expected_hw=(height, width), expected_frame_count=max(indices, default=-1) + 1)
    for index in indices:
        color = np.array([(index * 17) % 256, (index * 43 + 32) % 256, (index * 71 + 64) % 256], dtype=np.uint8)
        store.put(index, np.broadcast_to(color, (height, width, 3)).copy())
    return store


def test_r1_h264_b_frames_copy_clean_gops_and_verify_dirty_seams(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    output = tmp_path / "smart.mp4"
    _h264_source(source)
    dirty = tuple(range(48, 72)) + tuple(range(168, 192))
    replacements = _replacements(dirty)
    result = mux_video_with_replacements(
        source_path=source,
        output_path=output,
        replacements=replacements,
        config=FrameMuxConfig(splice_mode="auto", video_codec="libx264", pix_fmt="yuv420p"),
    )

    assert result.status is FrameMuxStatus.COMPLETED
    assert result.clean_passthrough_packet_copied is True
    assert result.packet_copied_frame_count == 192
    assert result.reencoded_frame_count == 48
    assert result.packet_copied_frame_count + result.reencoded_frame_count == result.total_video_frames == 240
    smart = result.details["smart_splice"]
    assert 0 <= smart["clean_packet_raw_match_count"] < 192
    assert smart["clean_packet_normalized_match_count"] == 192
    assert smart["seam_count"] == 4
    assert smart["seam_decode_verified"] is True

    source_frames, source_times = _decoded_rgb(source)
    output_frames, output_times = _decoded_rgb(output)
    assert len(source_frames) == len(output_frames) == 240
    assert all(right > left for left, right in zip(output_times, output_times[1:]))
    assert all(abs(left - right) <= Fraction(1, 90000) for left, right in zip(source_times, output_times))
    for index in set(range(240)) - set(dirty):
        assert np.array_equal(source_frames[index], output_frames[index]), f"clean frame {index} changed"
    for index in dirty:
        mean_error = np.abs(output_frames[index].astype(np.int16) - np.broadcast_to(
            np.array([(index * 17) % 256, (index * 43 + 32) % 256, (index * 71 + 64) % 256], dtype=np.uint8),
            output_frames[index].shape,
        ).astype(np.int16)).mean()
        assert mean_error < 8.0, f"replacement frame {index} mean RGB error {mean_error:.2f}"
    assert _audio_packet_payloads(source) == _audio_packet_payloads(output)
    _assert_ffmpeg_decode_clean(shutil.which("ffmpeg") or "ffmpeg", output)


def test_r2_open_gop_auto_falls_back_and_smart_mode_fails_closed(tmp_path: Path) -> None:
    source = tmp_path / "open-gop.mp4"
    auto_output = tmp_path / "auto.mp4"
    smart_output = tmp_path / "smart.mp4"
    _h264_source(source, frames=96, open_gop=True, audio=False)
    replacements = _replacements((25,))

    auto_result = mux_video_with_replacements(
        source_path=source,
        output_path=auto_output,
        replacements=replacements,
        config=FrameMuxConfig(splice_mode="auto", video_codec="libx264"),
    )
    assert auto_result.status is FrameMuxStatus.COMPLETED
    assert "open_gop_not_closed_idr" in auto_result.fallback_reasons
    assert auto_result.packet_copied_frame_count == 0
    assert auto_result.reencoded_frame_count == auto_result.total_video_frames == 96
    assert auto_result.clean_passthrough_packet_copied is False
    _assert_ffmpeg_decode_clean(shutil.which("ffmpeg") or "ffmpeg", auto_output)

    smart_result = mux_video_with_replacements(
        source_path=source,
        output_path=smart_output,
        replacements=replacements,
        config=FrameMuxConfig(splice_mode="smart_gop", video_codec="libx264"),
    )
    assert smart_result.status is FrameMuxStatus.FAILED
    assert smart_result.error_code == "smart_splice_ineligible"
    assert "open_gop_not_closed_idr" in smart_result.fallback_reasons
    assert smart_result.details["fallback_reasons"] == list(smart_result.fallback_reasons)
    assert not smart_output.exists()


def test_r3_hevc_closed_gops_splice_in_mp4_and_mkv(tmp_path: Path) -> None:
    executable = shutil.which("ffmpeg") or "ffmpeg"
    for suffix in ("mp4", "mkv"):
        source = tmp_path / f"source.{suffix}"
        output = tmp_path / f"smart.{suffix}"
        _hevc_source(source)
        replacements = _replacements(tuple(range(24)), width=128, height=72)
        result = mux_video_with_replacements(
            source_path=source,
            output_path=output,
            replacements=replacements,
            config=FrameMuxConfig(splice_mode="auto", video_codec="libx265", pix_fmt="yuv420p"),
        )
        assert result.status is FrameMuxStatus.COMPLETED
        assert result.packet_copied_frame_count == 24
        assert result.reencoded_frame_count == 24
        assert result.details["smart_splice"]["clean_packet_normalized_match_count"] == 24
        assert result.details["smart_splice"]["seam_decode_verified"] is True
        _assert_ffmpeg_decode_clean(executable, output)


def test_r4_vfr_and_h264_to_av1_fall_back_to_verified_full_encode(tmp_path: Path) -> None:
    executable = shutil.which("ffmpeg") or "ffmpeg"
    vfr_source = tmp_path / "vfr.mp4"
    vfr_output = tmp_path / "vfr-full.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30:duration=2.4",
        "-vf", "select='not(eq(mod(n,11),4))'", "-fps_mode", "vfr", "-an", "-c:v", "libx264",
        "-g", "24", "-keyint_min", "24", "-sc_threshold", "0", "-bf", "2", str(vfr_source),
    )
    vfr_replacements = _replacements((20,))
    vfr_result = mux_video_with_replacements(
        source_path=vfr_source,
        output_path=vfr_output,
        replacements=vfr_replacements,
        config=FrameMuxConfig(splice_mode="auto", video_codec="libx264"),
    )
    assert vfr_result.status is FrameMuxStatus.COMPLETED
    assert "variable_frame_rate" in vfr_result.fallback_reasons
    assert vfr_result.packet_copied_frame_count == 0
    assert vfr_result.reencoded_frame_count == vfr_result.total_video_frames
    _assert_ffmpeg_decode_clean(executable, vfr_output)

    h264_source = tmp_path / "h264.mp4"
    av1_output = tmp_path / "av1.mp4"
    _h264_source(h264_source, frames=24, fps=12, gop=12, audio=False)
    av1_replacements = _replacements((4,))
    av1_result = mux_video_with_replacements(
        source_path=h264_source,
        output_path=av1_output,
        replacements=av1_replacements,
        config=FrameMuxConfig(
            splice_mode="auto", video_codec="libsvtav1", pix_fmt="yuv420p",
            codec_options=(("preset", "12"), ("crf", "40")),
        ),
    )
    assert av1_result.status is FrameMuxStatus.COMPLETED
    assert "codec_mismatch" in av1_result.fallback_reasons
    assert av1_result.packet_copied_frame_count == 0
    assert av1_result.reencoded_frame_count == av1_result.total_video_frames == 24
    _assert_ffmpeg_decode_clean(executable, av1_output)


def test_r5_zero_dirty_frames_are_pure_packet_copy(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    output = tmp_path / "copy.mp4"
    _h264_source(source, frames=48, audio=False)
    replacements = ReplacementFrameStore(expected_hw=(72, 128), expected_frame_count=48)
    publish_checks: list[str] = []

    def pre_publish_check() -> None:
        publish_checks.append("checked")

    result = mux_video_with_replacements(
        source_path=source,
        output_path=output,
        replacements=replacements,
        config=FrameMuxConfig(splice_mode="auto", video_codec="libx264"),
        pre_publish_check=pre_publish_check,
    )
    assert result.status is FrameMuxStatus.COMPLETED
    assert result.packet_copied_frame_count == result.total_video_frames == 48
    assert result.reencoded_frame_count == 0
    assert result.video_reencoded is False
    assert result.clean_passthrough_packet_copied is True
    assert result.fallback_reasons == ()
    assert publish_checks == ["checked"]

\n