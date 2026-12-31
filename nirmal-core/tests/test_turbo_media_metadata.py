from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

av = pytest.importorskip("av")

from nirmal.restore.multi_specialist import (  # noqa: E402
    FrameRegions,
    _mux_and_verify,
    _probe_video,
)


_EXPECTED_TAGS = {
    "width": 64,
    "height": 48,
    "pix_fmt": "yuv420p",
    "color_range": "tv",
    "color_space": "smpte170m",
    "color_primaries": "bt470bg",
    "color_transfer": "smpte170m",
}


def _media_tools() -> tuple[str, str]:
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("FFmpeg and ffprobe are required for the real mux metadata test")
    return ffmpeg, ffprobe


def _probe_video_tags(ffprobe: str, path: Path) -> dict[str, object]:
    completed = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries",
            "stream=width,height,pix_fmt,color_range,color_space,color_primaries,color_transfer",
            "-of", "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    streams = json.loads(completed.stdout).get("streams", [])
    assert len(streams) == 1, f"expected one video stream in {path.name}"
    return {key: streams[0].get(key) for key in _EXPECTED_TAGS}


def _decode_frames(path: Path) -> tuple[list[np.ndarray], tuple[Fraction | None, ...]]:
    frames: list[np.ndarray] = []
    pts: list[Fraction | None] = []
    with av.open(str(path), mode="r") as container:
        stream = next(item for item in container.streams if item.type == "video")
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
            pts.append(
                Fraction(int(frame.pts) * frame.time_base)
                if frame.pts is not None and frame.time_base is not None
                else None
            )
    return frames, tuple(pts)


def test_playable_mux_preserves_actual_input_color_metadata(tmp_path: Path) -> None:
    ffmpeg, ffprobe = _media_tools()
    source = tmp_path / "source-non-default-color.mp4"
    output = tmp_path / "muxed-non-default-color.mp4"
    generated = subprocess.run(
        [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=6:duration=0.5",
            "-frames:v", "3", "-an",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-x264-params", "colorprim=bt470bg:transfer=smpte170m:colormatrix=smpte170m",
            "-color_range", "tv",
            "-colorspace", "smpte170m",
            "-color_primaries", "bt470bg",
            "-color_trc", "smpte170m",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert generated.returncode == 0

    source_tags = _probe_video_tags(ffprobe, source)
    assert source_tags == _EXPECTED_TAGS
    media_info = _probe_video(av, source)
    assert {
        "colorspace": int(media_info.color_metadata["colorspace"]),
        "color_primaries": int(media_info.color_metadata["color_primaries"]),
        "color_trc": int(media_info.color_metadata["color_trc"]),
        "color_range": int(media_info.color_metadata["color_range"]),
    } == {"colorspace": 6, "color_primaries": 5, "color_trc": 6, "color_range": 1}

    frames, expected_pts = _decode_frames(source)
    assert len(frames) == 3
    proof = _mux_and_verify(
        av=av,
        source=source,
        temp_output=output,
        media_info=media_info,
        restored_frames=frames,
        original_frames=frames,
        frame_regions=tuple(FrameRegions(index) for index in range(len(frames))),
        expected_pts=expected_pts,
        preserve_exact=False,
        ltx_frame_indices=set(),
        output_encoding="playable_h264",
        cancel_check=None,
    )

    output_tags = _probe_video_tags(ffprobe, output)
    assert proof["color_metadata_preserved"] is True
    assert output_tags == source_tags
    assert proof["source_color_metadata"]["colorspace"] == 6
    assert proof["source_color_metadata"]["color_primaries"] == 5
    assert proof["source_color_metadata"]["color_trc"] == 6
    assert proof["source_color_metadata"]["color_range"] == 1
