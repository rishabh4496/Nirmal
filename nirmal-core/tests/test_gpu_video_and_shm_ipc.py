from __future__ import annotations

import multiprocessing
import shutil
import subprocess
from pathlib import Path

import pytest

from nirmal.adapters.gpu_video import (
    GpuVideoReader,
    NvencCudaEncoder,
    VideoColorMetadata,
    _probe_frame_stamps,
    decode_backend_candidates,
    parse_stream_metadata,
    probe_video_stream,
)
from nirmal.engines.ltx_protocol import (
    LtxWorkerError,
    SharedFrameRing,
    SharedFrameSlotDescriptor,
)


def _read_shared_frame_child(descriptor: dict[str, object], output_path: str) -> None:
    attached = SharedFrameRing.attach(descriptor)
    try:
        Path(output_path).write_bytes(attached.read(descriptor))
    finally:
        attached.close()


def _tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path("D:/ffmpeg/bin") / f"{name}.exe"
    return str(candidate) if candidate.is_file() else None


def test_video_probe_keeps_hdr10_color_metadata_and_exact_frame_stamps(tmp_path: Path) -> None:
    metadata = parse_stream_metadata(
        tmp_path / "probe.mp4",
        [
            {
                "index": 2,
                "codec_type": "video",
                "codec_name": "hevc",
                "profile": "Main 10",
                "level": "153",
                "width": 1920,
                "height": 1080,
                "pix_fmt": "yuv420p10le",
                "bits_per_raw_sample": "10",
                "time_base": "1/90000",
                "avg_frame_rate": "30000/1001",
                "sample_aspect_ratio": "1:1",
                "nb_frames": "120",
                "color_primaries": "bt2020",
                "color_transfer": "smpte2084",
                "color_space": "bt2020nc",
                "color_range": "tv",
                "chroma_location": "left",
            }
        ],
    )
    assert metadata.stream_index == 2
    assert metadata.time_base.numerator == 1 and metadata.time_base.denominator == 90000
    assert metadata.color == VideoColorMetadata("bt2020", "smpte2084", "bt2020nc", "tv", "left")

    ffmpeg, ffprobe = _tool("ffmpeg"), _tool("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("local FFmpeg and ffprobe are unavailable")
    source = tmp_path / "vfr.mp4"
    generated = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x72:rate=10:duration=0.6",
            "-vf",
            "select='not(eq(n,2))'",
            "-fps_mode",
            "vfr",
            "-frames:v",
            "5",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "90000",
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert generated.returncode == 0, generated.stderr
    probed = probe_video_stream(source, ffprobe_path=ffprobe)
    stamps = _probe_frame_stamps(probed, ffprobe)
    assert len(stamps) == 5
    pts = [stamp[0] for stamp in stamps]
    assert all(value is not None for value in pts)
    assert len({right - left for left, right in zip(pts, pts[1:])}) > 1


def test_decode_backend_order_reports_hardware_and_software_fallbacks() -> None:
    candidates = decode_backend_candidates(
        output_device="cuda",
        platform_name="nt",
        cuda_available=True,
        pynv_available=False,
        ffmpeg_hwaccels=("cuda", "d3d11va"),
    )
    assert candidates == (
        "ffmpeg_cuda_pinned",
        "ffmpeg_d3d11va_pinned",
        "pyav_cpu_to_cuda",
    )
    assert decode_backend_candidates(
        output_device="cpu",
        cuda_available=False,
        pynv_available=False,
        ffmpeg_hwaccels=(),
    ) == ("pyav_cpu",)


def test_pynv_dlpacks_cuda_rgb_and_nvenc_returns_source_pts_packets(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("PyNvVideoCodec")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is unavailable")
    ffmpeg, ffprobe = _tool("ffmpeg"), _tool("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("local FFmpeg and ffprobe are unavailable")
    source = tmp_path / "nvidia-path.mp4"
    generated = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x64:rate=8:duration=0.5",
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert generated.returncode == 0, generated.stderr
    reader = GpuVideoReader(source, output_device="cuda", backend="pynvcodec", ffprobe_path=ffprobe)
    frames = list(reader)
    stamps = _probe_frame_stamps(reader.metadata, ffprobe)
    expected_pts = [stamp[0] for stamp in stamps]
    assert reader.io_backend == "pynvcodec"
    assert len(frames) == 4
    assert [frame.pts for frame in frames] == expected_pts
    assert [frame.dts for frame in frames] == [stamp[1] for stamp in stamps]
    assert [frame.duration for frame in frames] == [stamp[2] for stamp in stamps]
    for frame in frames:
        assert torch.is_tensor(frame.pixels)
        assert frame.pixels.device.type == "cuda"
        assert frame.pixels.dtype == torch.float32
        assert tuple(frame.pixels.shape) == (3, 64, 160)
        assert float(frame.pixels.min()) >= 0.0
        assert float(frame.pixels.max()) <= 1.0

    with NvencCudaEncoder(160, 64, codec="h264", fps=8, time_base=reader.metadata.time_base) as encoder:
        packets = []
        for frame, stamp in zip(frames, stamps):
            packets.extend(encoder.encode(frame.pixels, pts=frame.pts, duration=stamp[2]))
        packets.extend(encoder.flush())
    assert packets
    assert all(packet.io_backend == "pynvcodec_nvenc_cuda" for packet in packets)
    assert sorted(packet.pts for packet in packets if packet.pts is not None) == expected_pts
    assert all(packet.dts == packet.pts for packet in packets)


def test_shared_frame_ring_round_trip_spawn_attach_and_cleanup(tmp_path: Path) -> None:
    payload = bytes(range(48))
    ring = SharedFrameRing(slot_count=2, slot_capacity=64)
    name = ring.name
    try:
        descriptor = ring.publish(0, payload, shape=(1, 2, 8, 3), dtype="uint8")
        assert SharedFrameSlotDescriptor.from_dict(descriptor.to_dict()) == descriptor
        child_output = tmp_path / "child-frame.bin"
        context = multiprocessing.get_context("spawn")
        worker = context.Process(target=_read_shared_frame_child, args=(descriptor.to_dict(), str(child_output)))
        worker.start()
        worker.join(30)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
        assert worker.exitcode == 0
        assert child_output.read_bytes() == payload
        assert ring.read(descriptor) == payload

        stale = descriptor
        ring.publish(0, bytes(reversed(payload)), shape=(1, 2, 8, 3), dtype="uint8")
        with pytest.raises(LtxWorkerError, match="generation"):
            ring.read(stale)
    finally:
        ring.cleanup()
    with pytest.raises(FileNotFoundError):
        multiprocessing.shared_memory.SharedMemory(name=name, create=False)


def test_ltx_entry_has_freeze_support_guard() -> None:
    entry = Path(__file__).parents[1] / "nirmal" / "engines" / "ltx_subprocess_entry.py"
    source = entry.read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in source
    assert "multiprocessing.freeze_support()" in source


def test_smart_gop_splice_plan_keeps_packet_aligned_clean_ranges(tmp_path: Path) -> None:
    pytest.importorskip("av")
    from nirmal.muxer.frame_mux import FrameMuxConfig
    from nirmal.muxer.smart_splice import plan_gop_splice

    ffmpeg = _tool("ffmpeg")
    if not ffmpeg:
        pytest.skip("local FFmpeg is unavailable")
    source = tmp_path / "closed-gop.mp4"
    generated = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x72:rate=8:duration=2",
            "-frames:v",
            "16",
            "-an",
            "-c:v",
            "libx264",
            "-g",
            "4",
            "-keyint_min",
            "4",
            "-sc_threshold",
            "0",
            "-bf",
            "2",
            "-x264-params",
            "open-gop=0",
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert generated.returncode == 0, generated.stderr
    plan = plan_gop_splice(source, [5], target_codec="h264")
    assert plan.eligible
    assert plan.dirty_gop_ranges == ((4, 7),)
    assert plan.clean_gop_ranges == ((0, 3), (8, 15))
    assert plan.copied_gop_count == 3
    assert plan.reencoded_gop_count == 1
    assert plan.seam_count == 2
    assert FrameMuxConfig(splice_mode="full_reencode").splice_mode == "full_reencode"
