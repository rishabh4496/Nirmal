from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import av
import pytest

from nirmal.muxer import SubtitleMuxError, mux_generated_english_subtitles


def _tools() -> tuple[str, str]:
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("FFmpeg and ffprobe are required for subtitle mux integration tests")
    return ffmpeg, ffprobe


def _run(args: list[str]) -> None:
    subprocess.run(args, check=True, capture_output=True, text=True, timeout=60)


def _write_source(path: Path, tmp_path: Path, *, with_existing_subtitle: bool) -> None:
    ffmpeg, _ = _tools()
    inputs = [
        "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=10:duration=1",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
    ]
    maps = ["-map", "0:v:0", "-map", "1:a:0"]
    codecs = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"]
    if with_existing_subtitle:
        original = tmp_path / "original.srt"
        original.write_text("1\n00:00:00,100 --> 00:00:00,500\nOriginal track\n", encoding="utf-8")
        inputs.extend(["-i", str(original)])
        maps.extend(["-map", "2:s:0"])
        codecs.extend(["-c:s", "srt", "-metadata:s:s:0", "language=jpn"])
    _run([ffmpeg, "-hide_banner", "-nostdin", "-y", *inputs, *maps, *codecs, str(path)])


def _packet_digests(path: Path, stream_type: str) -> list[str]:
    digests: list[str] = []
    with av.open(str(path), mode="r") as container:
        streams = [stream for stream in container.streams if stream.type == stream_type]
        assert streams
        for packet in container.demux(streams):
            if packet.pts is not None or packet.dts is not None:
                digests.append(hashlib.sha256(bytes(packet)).hexdigest())
    return digests


def _probe(ffprobe: str, path: Path) -> list[dict]:
    completed = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=index,codec_type,codec_name:stream_tags=language,title", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return json.loads(completed.stdout)["streams"]


def test_mkv_mux_preserves_source_video_audio_and_subtitle_packets_and_adds_english(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _tools()
    source = tmp_path / "source.mkv"
    generated = tmp_path / "generated.srt"
    output = tmp_path / "final.mkv"
    _write_source(source, tmp_path, with_existing_subtitle=True)
    generated.write_text("1\n00:00:00,200 --> 00:00:00,700\nGenerated English\n", encoding="utf-8")

    source_streams = _probe(ffprobe, source)
    source_payloads = {
        stream_type: _packet_digests(source, stream_type)
        for stream_type in ("video", "audio", "subtitle")
    }
    result = mux_generated_english_subtitles(
        video_path=source,
        subtitle_path=generated,
        output_path=output,
        ffmpeg_path=ffmpeg,
        ffprobe_path=ffprobe,
    )

    output_streams = _probe(ffprobe, output)
    assert result.video_reencoded is False
    assert result.source_subtitle_streams_preserved == 1
    assert [(s["codec_type"], s["codec_name"]) for s in output_streams[: len(source_streams)]] == [
        (s["codec_type"], s["codec_name"]) for s in source_streams
    ]
    assert _packet_digests(output, "video") == source_payloads["video"]
    assert _packet_digests(output, "audio") == source_payloads["audio"]
    # The source subtitle is the first subtitle packet sequence. The second
    # subtitle track is the generated English SRT.
    with av.open(str(output), mode="r") as container:
        subtitle_streams = list(container.streams.subtitles)
        assert len(subtitle_streams) == 2
        original_packets = [
            hashlib.sha256(bytes(packet)).hexdigest()
            for packet in container.demux(subtitle_streams[0])
            if packet.pts is not None or packet.dts is not None
        ]
    assert original_packets == source_payloads["subtitle"]
    assert output_streams[2].get("tags", {}).get("language") == "jpn"
    assert output_streams[-1]["codec_name"] == "subrip"
    assert output_streams[-1].get("tags", {}).get("language") == "eng"
    assert output_streams[-1].get("tags", {}).get("title") == "English (generated)"
    extracted = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-i", str(output), "-map", "0:s:1", "-f", "srt", "-"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "Generated English" in extracted.stdout


def test_mp4_mux_converts_only_generated_srt_to_mov_text(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _tools()
    source = tmp_path / "source-no-subtitles.mkv"
    generated = tmp_path / "generated.srt"
    output = tmp_path / "final.mp4"
    _write_source(source, tmp_path, with_existing_subtitle=False)
    generated.write_text("1\n00:00:00,100 --> 00:00:00,600\nEnglish cue\n", encoding="utf-8")

    source_video_payloads = _packet_digests(source, "video")
    result = mux_generated_english_subtitles(
        video_path=source,
        subtitle_path=generated,
        output_path=output,
        ffmpeg_path=ffmpeg,
        ffprobe_path=ffprobe,
    )
    output_streams = _probe(ffprobe, output)
    assert result.generated_subtitle_codec == "mov_text"
    assert result.video_reencoded is False
    assert _packet_digests(output, "video") == source_video_payloads
    assert output_streams[-1]["codec_type"] == "subtitle"
    assert output_streams[-1]["codec_name"] == "mov_text"
    assert output_streams[-1].get("tags", {}).get("language") == "eng"


def test_subtitle_mux_rejects_existing_destination_without_replacing_it(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _tools()
    source = tmp_path / "source.mkv"
    generated = tmp_path / "generated.srt"
    output = tmp_path / "final.mkv"
    _write_source(source, tmp_path, with_existing_subtitle=False)
    generated.write_text("1\n00:00:00,100 --> 00:00:00,600\nEnglish cue\n", encoding="utf-8")
    output.write_bytes(b"keep existing output")

    with pytest.raises(SubtitleMuxError, match="already exists"):
        mux_generated_english_subtitles(
            video_path=source,
            subtitle_path=generated,
            output_path=output,
            ffmpeg_path=ffmpeg,
            ffprobe_path=ffprobe,
        )
    assert output.read_bytes() == b"keep existing output"


def test_subtitle_mux_rejects_empty_generated_artifact_before_running_ffmpeg(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _tools()
    source = tmp_path / "source.mkv"
    generated = tmp_path / "empty.srt"
    output = tmp_path / "final.mkv"
    _write_source(source, tmp_path, with_existing_subtitle=False)
    generated.write_bytes(b"")

    with pytest.raises(SubtitleMuxError, match="empty"):
        mux_generated_english_subtitles(
            video_path=source,
            subtitle_path=generated,
            output_path=output,
            ffmpeg_path=ffmpeg,
            ffprobe_path=ffprobe,
        )
    assert not output.exists()


def test_mp4_mux_fails_closed_instead_of_dropping_an_unsupported_existing_track(tmp_path: Path) -> None:
    # SubRip cannot be stream-copied into MP4. The mux must fail and publish nothing.
    ffmpeg, ffprobe = _tools()
    source = tmp_path / "source-with-srt.mkv"
    generated = tmp_path / "generated.srt"
    output = tmp_path / "final.mp4"
    _write_source(source, tmp_path, with_existing_subtitle=True)
    generated.write_text("1\n00:00:00,100 --> 00:00:00,600\nEnglish cue\n", encoding="utf-8")

    with pytest.raises(SubtitleMuxError):
        mux_generated_english_subtitles(
            video_path=source,
            subtitle_path=generated,
            output_path=output,
            ffmpeg_path=ffmpeg,
            ffprobe_path=ffprobe,
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".final.nirmal-*.partial.mp4"))
