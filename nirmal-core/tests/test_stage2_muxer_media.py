from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import av
import pytest

from nirmal.muxer import (
    MuxExecutionError,
    MuxStrategy,
    build_full_stream_nvenc_command,
    probe_mux_segment,
    run_mux,
    verify_full_stream_output,
    verify_full_timeline_video,
    verify_stream_copy_video_content,
)
from nirmal.scanner import probe_media


def _ffmpeg(*args: str) -> None:
    executable = shutil.which("ffmpeg")
    if executable is None:
        pytest.skip("FFmpeg is required to generate real Stage 2 media fixtures")
    subprocess.run(
        [executable, "-hide_banner", "-loglevel", "error", "-y", *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _av_mp4(path: Path) -> None:
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "30", "-keyint_min", "30",
        "-sc_threshold", "0", "-x264-params", "open-gop=0", "-bf", "0",
        "-video_track_timescale", "90000", "-c:a", "aac", "-b:a", "96k", "-shortest",
        str(path),
    )


def _ts(path: Path) -> None:
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30:duration=2.4",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.4",
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-bf", "2",
        "-c:a", "aac", "-b:a", "96k", "-shortest", "-f", "mpegts", str(path),
    )


def test_real_vfr_composition_keeps_source_frame_times_for_fallback(tmp_path: Path) -> None:
    source = tmp_path / "source-vfr.mkv"
    composed = tmp_path / "composed-vfr.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30:duration=2.4",
        "-vf", "select='not(eq(mod(n,12),5))'", "-fps_mode", "vfr",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "30", "-bf", "2", str(source),
    )
    _ffmpeg(
        "-copyts", "-i", str(source), "-map", "0:v:0", "-an", "-c:v", "libx264",
        "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-bf", "0", "-fps_mode", "passthrough",
        "-enc_time_base:v", "-1", "-video_track_timescale", "90000", str(composed),
    )

    source_probe = probe_media(source)
    composed_probe = probe_media(composed)
    command = build_full_stream_nvenc_command(
        composed_video_path=composed,
        source_path=source,
        output_path=tmp_path / "fallback.mkv",
    )

    assert source_probe.variable_frame_rate
    assert composed_probe.frame_count == source_probe.frame_count
    assert verify_full_timeline_video(source_probe, composed_probe) == ()
    assert command[command.index("-enc_time_base:v") + 1] == "-1"


def test_real_closed_idr_media_runs_stream_copy_and_checks_decoded_identity(tmp_path: Path) -> None:
    source = tmp_path / "clean.mp4"
    output = tmp_path / "assembled.mp4"
    _av_mp4(source)
    probe = probe_media(source)
    segment = probe_mux_segment(source, start_frame=0, end_frame=probe.frame_count - 1)

    assert segment.starts_with_keyframe
    assert segment.closed_gop_verified
    execution = run_mux(
        source_path=source,
        segments=(segment,),
        output_path=output,
        source_probe=probe,
    )

    assert execution.strategy is MuxStrategy.STREAM_COPY_CONCAT
    assert output.is_file() and output.stat().st_size > 0
    assert verify_stream_copy_video_content(source_path=source, output_path=output, segments=(segment,)) == ()
    assert verify_full_stream_output(source_path=source, output_path=output) == ()


def test_real_mixed_render_keeps_clean_frames_bit_exact(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    clean_pattern = tmp_path / "clean-%02d.mp4"
    restored = tmp_path / "restored.mp4"
    output = tmp_path / "mixed.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "ultrafast",
        "-crf", "23", "-pix_fmt", "yuv420p", "-g", "30", "-keyint_min", "30",
        "-sc_threshold", "0", "-x264-params", "open-gop=0", "-bf", "0",
        "-video_track_timescale", "90000", "-c:a", "aac", "-b:a", "96k", "-shortest", str(source),
    )
    _ffmpeg(
        "-i", str(source), "-map", "0:v:0", "-c:v", "copy", "-f", "segment",
        "-segment_time", "1", "-segment_format", "mp4", "-reset_timestamps", "0", str(clean_pattern),
    )
    _ffmpeg(
        "-copyts", "-i", str(source), "-vf", "select='gte(n,30)*lte(n,59)',eq=brightness=0.08",
        "-fps_mode", "vfr", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-g", "30", "-keyint_min", "30", "-sc_threshold", "0",
        "-x264-params", "open-gop=0", "-bf", "0", "-video_track_timescale", "90000", str(restored),
    )
    source_probe = probe_media(source)
    segments = (
        probe_mux_segment(tmp_path / "clean-00.mp4", start_frame=0, end_frame=29),
        probe_mux_segment(restored, start_frame=30, end_frame=59, source_passthrough=False),
    )

    execution = run_mux(
        source_path=source,
        segments=segments,
        output_path=output,
        source_probe=source_probe,
    )

    assert execution.strategy is MuxStrategy.STREAM_COPY_CONCAT
    with av.open(str(source)) as container:
        stream = next(item for item in container.streams if item.type == "video")
        source_frames = tuple(frame.to_ndarray().tobytes() for frame in container.decode(streams=stream.index))
    with av.open(str(output)) as container:
        stream = next(item for item in container.streams if item.type == "video")
        output_frames = tuple(frame.to_ndarray().tobytes() for frame in container.decode(streams=stream.index))
    assert len(source_frames) == len(output_frames) == 60
    assert source_frames[:30] == output_frames[:30]
    assert any(left != right for left, right in zip(source_frames[30:], output_frames[30:]))


def test_real_ts_is_rejected_for_copy_and_dispatch_requires_full_timeline_fallback(tmp_path: Path) -> None:
    source = tmp_path / "source.ts"
    output = tmp_path / "never-created.ts"
    _ts(source)
    probe = probe_media(source)

    with pytest.raises(MuxExecutionError, match="full-stream NVDEC/NVENC fallback"):
        run_mux(source_path=source, segments=(), output_path=output, source_probe=probe)

    assert not output.exists()


def test_real_ts_remux_preserves_packet_timing_and_relative_av_offset(tmp_path: Path) -> None:
    source = tmp_path / "source.ts"
    output = tmp_path / "remux.ts"
    _ts(source)
    _ffmpeg(
        "-copyts", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
        "-mpegts_copyts", "1", str(output),
    )

    assert verify_full_stream_output(source_path=source, output_path=output) == ()


def test_real_ts_verifier_rejects_audio_offset_drift(tmp_path: Path) -> None:
    source = tmp_path / "source.ts"
    shifted = tmp_path / "audio-shifted.ts"
    _ts(source)
    _ffmpeg(
        "-copyts", "-i", str(source), "-itsoffset", "0.1", "-copyts", "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-mpegts_copyts", "1", str(shifted),
    )

    problems = verify_full_stream_output(source_path=source, output_path=shifted)

    assert "output_audio_video_start_offset_differs_by_more_than_one_output_tick" in problems
