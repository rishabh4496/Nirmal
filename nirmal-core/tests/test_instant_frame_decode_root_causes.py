"""Root-cause regression tests for Instant Frame native decode window & persistent decoder.

Covers every real-world media failure mode that previously raised
``_PreviewFault(400, "frame_out_of_range", "No frames could be decoded in the requested window.")``:
1. MPEG-TS / interlaced TS forward seek overshoot past ``end_idx + 2``.
2. VFR / sparse timestamp gaps skipping completely over ``[start_idx, end_idx]``.
3. Container duration longer than the video stream (trailing audio / delayed video track).
4. Embedded cover-art (``attached_pic`` / 1-frame MJPEG) placed at ``streams.video[0]``.
5. Unset ``stream.start_time`` with positive first-frame PTS at frame 0.
6. Persistent multi-threaded decoder Tier 1 -> Tier 2 lookback reuse, scrub bit-exactness,
   and Windows ``FILE_SHARE_DELETE`` cleanup safety.
7. Bit-exactness of fast lossless WebP Tier 2 encoding.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from PIL import Image

from nirmal.api import preview as preview_api


def _ffmpeg_path() -> str | None:
    return preview_api._find_ffmpeg() or shutil.which("ffmpeg")


def _h264_encoder_args(ffmpeg: str, *, gop: int | None = None, bframes: int | None = None) -> list[str]:
    res = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False)
    text = (res.stdout or "") + "\n" + (res.stderr or "")
    if "libx264" in text:
        args = ["-c:v", "libx264"]
        if gop is not None:
            args.extend(["-g", str(gop)])
        if bframes is not None:
            args.extend(["-bf", str(bframes)])
        return args
    args = ["-c:v", "libopenh264"]
    if gop is not None:
        args.extend(["-g", str(gop)])
    return args


def _run_ffmpeg(args: list[str]) -> None:
    ffmpeg = _ffmpeg_path()
    if ffmpeg is None:
        pytest.skip("ffmpeg is not available in this test environment")
    resolved: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "__H264__":
            resolved.extend(_h264_encoder_args(ffmpeg))
            i += 1
        elif args[i] == "__H264_G30__":
            resolved.extend(_h264_encoder_args(ffmpeg, gop=30))
            i += 1
        elif args[i] == "__H264_G60__":
            resolved.extend(_h264_encoder_args(ffmpeg, gop=60))
            i += 1
        elif args[i] == "__H264_G90_BF3__":
            resolved.extend(_h264_encoder_args(ffmpeg, gop=90, bframes=3))
            i += 1
        else:
            resolved.append(args[i])
            i += 1
    subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", *resolved], check=True)


@pytest.fixture(autouse=True)
def _clean_warm_session():
    preview_api._WARM_SESSION.unload()
    yield
    preview_api._WARM_SESSION.unload()


def test_mpegts_and_interlaced_ts_recover_from_forward_seek_overshoot(tmp_path: Path) -> None:
    ts_path = tmp_path / "clip.ts"
    _run_ffmpeg([
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=29.97:duration=4",
        "__H264_G30__", "-pix_fmt", "yuv420p", "-f", "mpegts", str(ts_path),
    ])
    for frame_index in (0, 15, 30, 60, 115):
        preview_api._WARM_SESSION.ring_buffer.clear()
        center, win, pos, sel, _ts, idxs, hit = preview_api._WARM_SESSION.ring_buffer.decode_window(
            ts_path,
            media_kind="video",
            frame_index=frame_index,
            timestamp_seconds=None,
            temporal_window_frames=3,
            cancel_check=lambda: None,
        )
        assert center.shape == (180, 320, 3)
        assert len(win) == 3
        assert sel == frame_index
        assert idxs[pos] == frame_index
        assert hit is False

    # HTTP fallback (_decode_near_timestamp) must also recover from MPEG-TS seek overshoot.
    target, ctx, sel_idx, sec = preview_api._decode_near_timestamp(ts_path, 1.0, frame_index=30)
    assert target is not None
    assert len(ctx) == 3
    assert sec is not None and abs(sec - 1.0) < 0.2
    assert abs(sel_idx - 30) <= 5

    # Second MPEG-TS with 60-frame GOP
    its_path = tmp_path / "long_gop.ts"
    _run_ffmpeg([
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=29.97:duration=4",
        "__H264_G60__", "-pix_fmt", "yuv420p", "-f", "mpegts", str(its_path),
    ])
    for frame_index in (0, 15, 30, 60, 115):
        preview_api._WARM_SESSION.ring_buffer.clear()
        center, win, *_ = preview_api._WARM_SESSION.ring_buffer.decode_window(
            its_path,
            media_kind="video",
            frame_index=frame_index,
            timestamp_seconds=None,
            temporal_window_frames=3,
            cancel_check=lambda: None,
        )
        assert center.shape == (180, 320, 3)
        assert len(win) == 3


def test_vfr_sparse_gap_brackets_nearest_real_frame(tmp_path: Path) -> None:
    vfr_path = tmp_path / "vfr_sparse.mkv"
    _run_ffmpeg([
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=3",
        "-vf", "setpts=if(lt(N\\,5)\\,N*0.2/TB\\,PTS)",
        "-fps_mode", "vfr", "__H264__", "-pix_fmt", "yuv420p", str(vfr_path),
    ])
    # At frame 10 (window [9, 11]), real frames sit at idx=6 (0.2s) and idx=12 (0.4s).
    for frame_index in (0, 10, 15, 50):
        preview_api._WARM_SESSION.ring_buffer.clear()
        center, win, pos, sel, _ts, _idxs, _hit = preview_api._WARM_SESSION.ring_buffer.decode_window(
            vfr_path,
            media_kind="video",
            frame_index=frame_index,
            timestamp_seconds=None,
            temporal_window_frames=3,
            cancel_check=lambda: None,
        )
        assert center.shape == (180, 320, 3)
        assert len(win) == 3
        assert sel == frame_index
        assert np.array_equal(win[pos], center)


def test_overestimated_container_duration_past_video_eof_recovers(tmp_path: Path) -> None:
    aud_mkv = tmp_path / "long_audio.mkv"
    _run_ffmpeg([
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
        "__H264__", "-pix_fmt", "yuv420p", "-c:a", "aac", str(aud_mkv),
    ])
    meta = preview_api._MEDIA_TICKETS.metadata_for(aud_mkv)
    tail_frame = int(meta["frame_count"]) - 1
    assert tail_frame > 60
    center, win, *_ = preview_api._WARM_SESSION.ring_buffer.decode_window(
        aud_mkv,
        media_kind="video",
        frame_index=tail_frame,
        timestamp_seconds=None,
        temporal_window_frames=3,
        cancel_check=lambda: None,
    )
    assert center.shape == (180, 320, 3)
    assert len(win) == 3


def test_attached_pic_cover_art_stream_is_skipped(tmp_path: Path) -> None:
    base_mp4 = tmp_path / "base.mp4"
    cover_jpg = tmp_path / "cover.jpg"
    cov_mkv = tmp_path / "with_cover.mkv"
    _run_ffmpeg([
        "-f", "lavfi", "-i", "testsrc2=size=480x270:rate=30:duration=2",
        "__H264__", "-pix_fmt", "yuv420p", str(base_mp4),
    ])
    _run_ffmpeg([
        "-f", "lavfi", "-i", "color=c=blue:s=160x90:d=0.1", "-frames:v", "1", str(cover_jpg),
    ])
    _run_ffmpeg([
        "-i", str(cover_jpg), "-i", str(base_mp4),
        "-map", "0:v", "-map", "1:v",
        "-c:v:0", "mjpeg", "-disposition:v:0", "attached_pic",
        "-c:v:1", "copy", str(cov_mkv),
    ])

    meta = preview_api._MEDIA_TICKETS.metadata_for(cov_mkv)
    assert (meta["width"], meta["height"]) == (480, 270)
    center, win, *_ = preview_api._WARM_SESSION.ring_buffer.decode_window(
        cov_mkv,
        media_kind="video",
        frame_index=30,
        timestamp_seconds=None,
        temporal_window_frames=3,
        cancel_check=lambda: None,
    )
    assert center.shape == (270, 480, 3)
    assert len(win) == 3


def test_rate_ignores_absurd_container_timebase_base_rate() -> None:
    stream = SimpleNamespace(
        average_rate=None,
        guessed_rate=None,
        base_rate=Fraction(1000, 1),
        frames=300,
        duration=10_000,
        time_base=Fraction(1, 1000),
    )
    assert preview_api._rate(stream) == pytest.approx(30.0)


def test_unset_stream_start_time_with_positive_first_pts_calibrates_frame_zero(tmp_path: Path, monkeypatch) -> None:
    dummy = tmp_path / "offset_pts.mp4"
    dummy.write_bytes(b"fake-video-bytes")

    class _FakeFrame:
        def __init__(self, pts: int, fill: int) -> None:
            self.pts = pts
            self.time_base = Fraction(1, 90000)
            self._arr = np.full((32, 48, 3), fill, dtype=np.uint8)

        def reformat(self, format: str = "rgb24"):
            return self

        def to_ndarray(self):
            return self._arr

    class _FakeStream:
        disposition = 1
        start_time = None
        time_base = Fraction(1, 90000)
        average_rate = Fraction(30, 1)
        guessed_rate = Fraction(30, 1)
        base_rate = Fraction(30, 1)
        frames = 10
        duration = 30000
        width = 48
        height = 32
        codec_context = SimpleNamespace(name="h264", width=48, height=32, format=SimpleNamespace(name="yuv420p"))

    class _FakeContainer:
        start_time = None
        duration = 333333
        streams = SimpleNamespace(video=[_FakeStream()], audio=[])

        def decode(self, _stream):
            # First frame starts at PTS = 450000 (5.0s) while stream.start_time is None!
            for i in range(10):
                yield _FakeFrame(450000 + i * 3000, fill=20 + i * 10)

        def seek(self, *_args, **_kwargs):
            return None

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    fake_av = SimpleNamespace(open=lambda *_a, **_kw: _FakeContainer(), time_base=1_000_000)
    monkeypatch.setattr(preview_api, "_require_av", lambda: fake_av)
    monkeypatch.setattr(
        preview_api._MEDIA_TICKETS,
        "metadata_for",
        lambda _p: {"frame_count": 10, "fps": 30.0, "duration_seconds": 10 / 30.0},
    )

    center, win, pos, sel, _ts, idxs, _hit = preview_api._WARM_SESSION.ring_buffer.decode_window(
        dummy,
        media_kind="video",
        frame_index=0,
        timestamp_seconds=None,
        temporal_window_frames=3,
        cancel_check=lambda: None,
    )
    assert sel == 0
    assert idxs == [0, 1, 2]
    assert int(center[0, 0, 0]) == 20
    assert [int(f[0, 0, 0]) for f in win] == [20, 30, 40]


def test_persistent_decoder_bit_exactness_and_windows_tempdir_cleanup() -> None:
    # Verifies both sequential/Tier2 pixel exactness and FILE_SHARE_DELETE cleanup without calling unload().
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "long_gop.mp4"
        _run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=4",
            "__H264_G90_BF3__", "-pix_fmt", "yuv420p", str(p),
        ])
        # Ground truth via fresh sequential decode
        gt: dict[int, np.ndarray] = {}
        with av.open(str(p), mode="r") as c:
            s = c.streams.video[0]
            for f in c.decode(s):
                idx = int(round(float((f.pts - (s.start_time or 0)) * s.time_base) * 30))
                gt[idx] = f.reformat(format="rgb24").to_ndarray()

        rb = preview_api._WARM_SESSION.ring_buffer
        # Tier 1 at frame 60, then Tier 2 (w=11), then forward scrub 61..63, then backward scrub 62..60
        c1, w1, *_ = rb.decode_window(p, media_kind="video", frame_index=60, timestamp_seconds=None, temporal_window_frames=3, cancel_check=lambda: None)
        assert np.array_equal(c1, gt[60])
        c2, w2, _, _, _, idxs2, _ = rb.decode_window(p, media_kind="video", frame_index=60, timestamp_seconds=None, temporal_window_frames=11, cancel_check=lambda: None)
        assert np.array_equal(c2, gt[60])
        for idx, frame in zip(idxs2, w2):
            assert np.array_equal(frame, gt[idx])
        for fi in (61, 62, 63, 62, 61, 60):
            cf, *_ = rb.decode_window(p, media_kind="video", frame_index=fi, timestamp_seconds=None, temporal_window_frames=3, cancel_check=lambda: None)
            assert np.array_equal(cf, gt[fi])
        # Exiting TemporaryDirectory WITHOUT calling rb.clear() must succeed cleanly on Windows!


def test_fast_lossless_webp_tier2_is_bit_exact() -> None:
    rng = np.random.default_rng(77)
    original = rng.integers(0, 256, (256, 384, 3), dtype=np.uint8)
    raw_bytes, mime = preview_api._encode_instant_frame_image(original, prefer_webp=True, lossless=True)
    assert mime in ("image/webp", "image/png")
    decoded = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"), dtype=np.uint8)
    assert np.array_equal(original, decoded)
