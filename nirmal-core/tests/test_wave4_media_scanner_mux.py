from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from nirmal import model_paths
from nirmal.muxer import frame_mux
from nirmal.muxer import subtitles
from nirmal.upscale import media_plumbing


def _media_executable(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        pytest.skip(f"{name} is unavailable")
    return executable


def _write_audio_first_mp4(path: Path, ffmpeg: str) -> None:
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x48:r=12:d=1",
            "-map",
            "0:a:0",
            "-map",
            "1:v:0",
            "-c:a",
            "aac",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_generated_mp4_subtitles_verify_audio_first_source_in_mapping_order(tmp_path: Path) -> None:
    ffmpeg = _media_executable("ffmpeg")
    ffprobe = _media_executable("ffprobe")
    source = tmp_path / "audio-first.mp4"
    subtitle = tmp_path / "english.srt"
    output = tmp_path / "with-subtitles.mp4"
    _write_audio_first_mp4(source, ffmpeg)
    subtitle.write_text("1\n00:00:00,000 --> 00:00:00,500\nHello\n", encoding="utf-8")

    source_streams = subtitles._probe_streams(source, ffprobe, 30.0)
    assert [item["codec_type"] for item in source_streams[:2]] == ["audio", "video"]

    result = subtitles.mux_generated_english_subtitles(
        video_path=source,
        subtitle_path=subtitle,
        output_path=output,
        ffmpeg_path=ffmpeg,
        ffprobe_path=ffprobe,
    )

    assert result.generated_subtitle_codec == "mov_text"
    assert output.is_file()


def test_models_path_points_to_an_existing_local_model_directory(tmp_path: Path) -> None:
    local_app_data = tmp_path / "local-app-data"
    app_data = local_app_data / "Nirmal"
    selected = tmp_path / "weights-on-secondary-drive"
    app_data.mkdir(parents=True)
    selected.mkdir()
    (app_data / "models.path").write_text(str(selected), encoding="utf-8")

    root = model_paths.default_models_root(
        core_root=tmp_path / "site-packages" / "nirmal",
        environ={"LOCALAPPDATA": str(local_app_data)},
    )

    assert root == selected


def test_publish_succeeds_when_temp_unlink_is_temporarily_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary = tmp_path / "stage.tmp.mp4"
    final = tmp_path / "published.mp4"
    temporary.write_bytes(b"closed media payload")
    original_unlink = Path.unlink

    def unlink_with_transient_lock(path: Path, *args: object, **kwargs: object) -> None:
        if path == temporary:
            raise PermissionError("injected transient Windows handle")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink_with_transient_lock)

    media_plumbing._publish_no_overwrite(temporary, final)

    assert final.read_bytes() == b"closed media payload"
    assert temporary.exists()


def test_vfr_part_boundary_uses_the_planned_source_pts_sequence() -> None:
    time_base = Fraction(1, 1000)
    stats = (
        SimpleNamespace(
            width=64,
            height=48,
            fps_num=24,
            fps_den=1,
            time_base=time_base,
            frame_count=2,
            first_pts=0,
            last_pts=40,
            frame_pts=(0, 40),
        ),
        SimpleNamespace(
            width=64,
            height=48,
            fps_num=24,
            fps_den=1,
            time_base=time_base,
            frame_count=2,
            first_pts=90,
            last_pts=130,
            frame_pts=(90, 130),
        ),
    )

    validate_boundaries = getattr(media_plumbing, "_validate_part_boundaries", None)
    assert callable(validate_boundaries)
    validate_boundaries(stats, source_frame_pts=(0, 40, 90, 130))


def test_frame_mux_verifies_copied_audio_timeline_and_explicit_color_tags(tmp_path: Path) -> None:
    ffmpeg = _media_executable("ffmpeg")
    try:
        import av
    except ImportError:
        pytest.skip("PyAV is unavailable")
    source = tmp_path / "tagged-source.mp4"
    output = tmp_path / "tagged-output.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=12:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with av.open(str(source), mode="r") as container:
        source_tags = frame_mux._specified_color_tags(container.streams.video[0].codec_context)
    assert source_tags

    with frame_mux.ReplacementFrameStore(expected_hw=(48, 64)) as replacements:
        result = frame_mux.mux_video_with_replacements(
            source_path=source,
            output_path=output,
            replacements=replacements,
            config=frame_mux.FrameMuxConfig(
                video_codec="libx264",
                codec_options=(("preset", "ultrafast"), ("crf", "0")),
            ),
        )

    assert result.ok, result.error_message
    assert result.audio_streams_copied == 1
    assert result.timeline_verified is True
    with av.open(str(output), mode="r") as container:
        output_tags = frame_mux._specified_color_tags(container.streams.video[0].codec_context)
    assert output_tags == source_tags
    assert frame_mux._normalize_color_tag("color_primaries", "bt709") == frame_mux._normalize_color_tag(
        "color_primaries", 1
    )


def test_audio_timeline_verifier_rejects_first_last_and_duration_drift() -> None:
    time_base = Fraction(1, 1000)
    expected = frame_mux._AudioTimeline(
        first_timestamp=Fraction(0),
        last_timestamp=Fraction(900, 1000),
        packet_end_timestamp=Fraction(1000, 1000),
        stream_duration=Fraction(1),
        time_base=time_base,
    )
    actual = frame_mux._AudioTimeline(
        first_timestamp=Fraction(10, 1000),
        last_timestamp=Fraction(880, 1000),
        packet_end_timestamp=Fraction(980, 1000),
        stream_duration=Fraction(980, 1000),
        time_base=time_base,
    )

    problems = frame_mux._audio_timeline_problems(expected, actual)

    assert len(problems) == 3
    assert any("first packet timestamp" in item for item in problems)
    assert any("last packet timestamp" in item for item in problems)
    assert any("audio duration" in item for item in problems)

