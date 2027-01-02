from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import av
import numpy as np
import pytest

from nirmal.core import gpu_preflight, log_buffer
from nirmal.models import downloader
from nirmal.muxer import frame_mux, planner, smart_splice
from nirmal.scanner import frequency, manifest, probe as scanner_probe
from nirmal.scanner.types import Box, POSITIVE_SPAN_KINDS
from nirmal.upscale import decode as upscale_decode
from nirmal.upscale import registry as upscale_registry
from nirmal.upscale.contract import StreamGeometry
from nirmal.upscale.spandrel_adapter import _SpandrelFrameAdapter


def _make_h264_mp4(path: Path, *, frames: int = 48, fps: int = 24, gop: int = 24) -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "ffmpeg is required"
    result = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=size=128x72:rate={fps}:duration={frames / fps}",
            "-frames:v", str(frames), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "0",
            "-x264-params", f"open-gop=0:keyint={gop}:min-keyint={gop}:scenecut=0",
            "-video_track_timescale", "90000",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def _make_hevc_mp4(path: Path, *, frames: int = 48, gop: int = 24) -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "ffmpeg is required"
    result = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=size=128x72:rate=24:duration={frames / 24}",
            "-frames:v", str(frames), "-an", "-c:v", "libx265", "-pix_fmt", "yuv420p",
            "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "0",
            "-x265-params", f"keyint={gop}:min-keyint={gop}:scenecut=0:open-gop=0:repeat-headers=1:bframes=0:pools=1:frame-threads=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def _geometry(width: int = 4, height: int = 4) -> StreamGeometry:
    return StreamGeometry(
        width=width,
        height=height,
        pix_fmt="rgb24",
        color_primaries="bt709",
        color_transfer="bt709",
        color_space="bt709",
        color_range="jpeg",
        fps_num=24,
        fps_den=1,
        frame_count=1,
        time_base_num=1,
        time_base_den=24,
    )


def test_w6_spl_01_publish_failure_does_not_consume_replacements(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mp4"
    output = tmp_path / "out.mp4"
    _make_h264_mp4(source, frames=48, gop=24)
    replacements = frame_mux.ReplacementFrameStore(expected_hw=(72, 128), expected_frame_count=48)
    replacements.put(5, np.full((72, 128, 3), 200, dtype=np.uint8))

    def boom_publish(*_args: Any, **_kwargs: Any) -> None:
        raise PermissionError("simulated locked output")

    monkeypatch.setattr(frame_mux, "_publish_output", boom_publish)
    result, reasons = smart_splice.execute_smart_gop_splice(
        source_path=source,
        output_path=output,
        replacements=replacements,
        config=frame_mux.FrameMuxConfig(splice_mode="auto", video_codec="libx264", consume_replacements=True),
    )

    assert result is None
    assert any("PermissionError" in reason for reason in reasons)
    assert 5 in replacements
    assert not output.exists()
    assert list(tmp_path.glob("*partial*")) == []


def test_w6_spl_02_pre_publish_check_exception_cleans_partial_and_propagates(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    output = tmp_path / "out.mp4"
    _make_h264_mp4(source, frames=48, gop=24)
    replacements = frame_mux.ReplacementFrameStore(expected_hw=(72, 128), expected_frame_count=48)
    replacements.put(5, np.full((72, 128, 3), 123, dtype=np.uint8))
    seen_partial_during_check: list[list[Path]] = []

    def reject() -> None:
        seen_partial_during_check.append(list(tmp_path.glob("*partial*")))
        raise RuntimeError("source mutated before publish")

    with pytest.raises(RuntimeError, match="source mutated before publish"):
        smart_splice.execute_smart_gop_splice(
            source_path=source,
            output_path=output,
            replacements=replacements,
            config=frame_mux.FrameMuxConfig(splice_mode="auto", video_codec="libx264", consume_replacements=True),
            pre_publish_check=reject,
        )

    assert len(seen_partial_during_check) == 1 and len(seen_partial_during_check[0]) == 1
    assert list(tmp_path.glob("*partial*")) == []
    assert not output.exists()
    assert 5 in replacements


def test_w6_spl_03_hevc_idr_w_radl_and_idr_n_lp_treated_as_dirty_idrs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source.mp4"
    output = tmp_path / "out.mp4"
    _make_hevc_mp4(source, frames=48, gop=24)
    replacements = frame_mux.ReplacementFrameStore(expected_hw=(72, 128), expected_frame_count=48)
    replacements.put(2, np.full((72, 128, 3), 64, dtype=np.uint8))

    inspection = smart_splice._scan_video_gops(source)
    assert inspection.gops
    dirty_span = inspection.gops[0]
    original_encode = smart_splice._encode_dirty_gop

    def fake_encode_with_idr_w_radl(*args: Any, **kwargs: Any):
        encoded, extradata, param_sets = original_encode(*args, **kwargs)
        rewritten = []
        nal_len = smart_splice._nal_config(extradata, "hevc")[0]
        for slot, (pts, dts, payload) in enumerate(encoded):
            if slot == 0:
                annexb = smart_splice._payload_is_annexb(payload, nal_len)
                nals = list(smart_splice._split_nal_units(payload, is_annexb=annexb, nal_length_size=nal_len))
                # Rewrite the first IDR slice NAL type to 19 (IDR_W_RADL).
                updated = []
                for nal in nals:
                    nal_type = (nal[0] >> 1) & 0x3F
                    if nal_type in {19, 20}:
                        nal = bytes([(19 << 1) | (nal[0] & 1)]) + nal[1:]
                    updated.append(nal)
                payload = smart_splice._pack_nal_units(updated, is_annexb=annexb, nal_length_size=nal_len)
            rewritten.append((pts, dts, payload))
        return tuple(rewritten), extradata, param_sets

    muxed_flags: list[bool] = []
    real_av_open = av.open

    class _RecordingMuxContainer:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def mux(self, packet: Any) -> Any:
            if packet.stream.type == "video" and packet.pts == inspection.display_pts[dirty_span.start_display_idx]:
                muxed_flags.append(bool(packet.is_keyframe))
            return self._inner.mux(packet)

        def __enter__(self) -> "_RecordingMuxContainer":
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

    def wrapped_open(path_arg: Any, *args: Any, **kwargs: Any) -> Any:
        container = real_av_open(path_arg, *args, **kwargs)
        if kwargs.get("mode") == "w":
            return _RecordingMuxContainer(container)
        return container

    monkeypatch.setattr(smart_splice, "_encode_dirty_gop", fake_encode_with_idr_w_radl)
    monkeypatch.setattr(av, "open", wrapped_open)
    monkeypatch.setattr(
        smart_splice,
        "_verify_spliced_output",
        lambda *_a, **_k: ((), 24, 24, 0, 0, True),
    )

    result, reasons = smart_splice.execute_smart_gop_splice(
        source_path=source,
        output_path=output,
        replacements=replacements,
        config=frame_mux.FrameMuxConfig(splice_mode="auto", video_codec="libx265"),
    )
    assert result is not None, reasons
    assert muxed_flags == [True]


@pytest.mark.parametrize("nal_type,expected", [(16, False), (17, True), (18, True), (19, True), (20, True)])
def test_w6_spl_04_planner_rejects_hevc_bla_w_lp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nal_type: int,
    expected: bool,
) -> None:
    dummy = tmp_path / "clip.mkv"
    dummy.write_bytes(b"placeholder")
    # Annex-B start code + HEVC NAL header for nal_type.
    nal_packet = b"\x00\x00\x00\x01" + bytes([(nal_type << 1) & 0x7E, 0x01, 0x80])

    class _FakePacket:
        size = len(nal_packet)
        is_keyframe = True

        def __bytes__(self) -> bytes:
            return nal_packet

    class _FakeStream:
        type = "video"
        codec_context = SimpleNamespace(extradata=b"")

    class _FakeContainer:
        streams = [_FakeStream()]

        def __enter__(self) -> "_FakeContainer":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def demux(self, _stream: Any):
            return [_FakePacket()]

    monkeypatch.setattr(av, "open", lambda *_a, **_k: _FakeContainer())
    assert planner._has_independent_random_access_start(dummy, "hevc") is expected


def test_w6_spl_05_quote_concat_path_apostrophe_and_crlf(tmp_path: Path) -> None:
    apostrophe_file = tmp_path / "O'Brien clip.mp4"
    apostrophe_file.write_bytes(b"x")
    quoted = planner._quote_concat_path(apostrophe_file)
    assert "O'\\''Brien clip.mp4" in quoted
    assert "\\\\" not in quoted
    line = planner.concat_manifest_text([
        planner.MuxSegment(
            path=str(apostrophe_file),
            start_frame=0,
            end_frame=0,
            first_pts=0,
            last_pts=0,
            time_base=Fraction(1, 24),
            codec_signature_sha256="a" * 64,
            starts_with_keyframe=True,
            closed_gop_verified=True,
        )
    ])
    assert line.startswith("file '") and line.endswith("'\n")
    assert "O'\\''Brien clip.mp4" in line

    class _FakePath:
        def __init__(self, _value: str) -> None:
            pass

        def resolve(self, strict: bool = True) -> "_FakePath":
            return self

        def as_posix(self) -> str:
            return "C:/bad\npath.mp4"

    original_path = planner.Path
    try:
        planner.Path = _FakePath  # type: ignore[misc]
        with pytest.raises(ValueError, match="CR or LF"):
            planner._quote_concat_path("bad")
    finally:
        planner.Path = original_path  # type: ignore[misc]


def test_w6_spl_06_probe_stream_timelines_pts_fallback_and_bounds_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = tmp_path / "clip.mp4"
    dummy.write_bytes(b"x")
    seen_kwargs: dict[str, Any] = {}
    seen_cmd: list[str] = []

    payload = {
        "streams": [{"index": 0, "codec_type": "video", "time_base": "1/24"}],
        "packets": [
            {"stream_index": 0, "pts": "0", "dts": "0", "duration": "1"},
            {"stream_index": 0, "pts": "1", "dts": "1", "duration": "1"},
            {"stream_index": 0, "pts": "2", "dts": "2", "duration": "1"},
        ],
        "frames": [
            {"stream_index": 0, "media_type": "video", "best_effort_timestamp": "N/A", "pts": "0"},
            {"stream_index": 0, "media_type": "video", "best_effort_timestamp": None, "pts": "", "pkt_pts": "1"},
            {"stream_index": 0, "media_type": "video", "best_effort_timestamp": "", "pts": "2"},
        ],
    }

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        seen_cmd.extend(cmd)
        seen_kwargs.update(kwargs)
        return SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0)

    monkeypatch.setattr(planner.subprocess, "run", fake_run)
    timelines = planner._probe_stream_timelines(dummy, ffprobe_path="ffprobe")
    assert timelines[0].frame_pts == (0, 1, 2)
    assert any("best_effort_timestamp,pts,pkt_pts" in arg for arg in seen_cmd)
    assert seen_kwargs["stdin"] is subprocess.DEVNULL
    assert seen_kwargs["encoding"] == "utf-8"
    assert seen_kwargs["errors"] == "replace"
    assert "creationflags" in seen_kwargs

    def bad_decode(*_a: Any, **_k: Any) -> Any:
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte")

    monkeypatch.setattr(planner.subprocess, "run", bad_decode)
    with pytest.raises(ValueError, match="UnicodeDecodeError"):
        planner._probe_stream_timelines(dummy, ffprobe_path="ffprobe")

    fake_timeline = (
        planner._StreamTimeline(
            index=0,
            codec_type="video",
            time_base=Fraction(1, 24),
            packets=((0, 0, 1),),
            packet_hashes=(None,),
            frame_pts=(0,),
            audio_frames=(),
            sample_rate=None,
        ),
    )
    monkeypatch.setattr(planner, "_probe_stream_timelines", lambda *_a, **_k: fake_timeline)
    monkeypatch.setattr(planner, "_decoded_video_frame_hashes", lambda *_a, **_k: ("h0",))
    reasons = planner.verify_stream_copy_video_content(
        source_path=dummy,
        output_path=dummy,
        segments=[
            planner.MuxSegment(
                path=str(dummy),
                start_frame=0,
                end_frame=5,
                first_pts=0,
                last_pts=0,
                time_base=Fraction(1, 24),
                codec_signature_sha256="a" * 64,
                starts_with_keyframe=True,
                closed_gop_verified=True,
                source_passthrough=True,
            )
        ],
    )
    assert reasons == ("stream-copy segment frame range [0, 5] is out of bounds",)


@pytest.mark.parametrize("kind", sorted(POSITIVE_SPAN_KINDS))
def test_w6_spl_07_manifest_round_trips_all_positive_span_kinds(tmp_path: Path, kind: str) -> None:
    raw_span = {
        "span_id": f"span-{kind}",
        "start_frame": 0,
        "end_frame": 1,
        "kind": kind,
        "state": "detected",
        "shot_id": 0,
        "confidence": 0.9,
        "rois": [{"frame": 0, "x0": 0.0, "y0": 0.0, "x1": 10.0, "y1": 10.0}],
    }
    parsed = manifest._span_from_dict(raw_span)
    assert parsed.kind == kind

    with pytest.raises(ValueError, match="unsupported span kind"):
        manifest._span_from_dict({**raw_span, "kind": "unknown_kind"})

    manifest_doc = manifest.SpanManifest(
        job_id="12345678-1234-4234-8234-123456789012",
        source_path=str(tmp_path / "source.mp4"),
        source_sha256="a" * 64,
        width=64,
        height=64,
        frame_count=2,
        fps=Fraction(24, 1),
        time_base=Fraction(1, 24),
        revision=1,
        spans=(parsed,),
        frame_stamps=(
            manifest.FrameStamp(0, 0, Fraction(1, 24), 1, True),
            manifest.FrameStamp(1, 1, Fraction(1, 24), 1, False),
        ),
    )
    manifest_path = tmp_path / "manifest.json"
    checkpoint_path = tmp_path / "checkpoint.json"
    manifest.save_manifest(manifest_path, manifest_doc)
    reloaded = manifest.load_manifest(manifest_path)
    assert reloaded.spans[0].kind == kind

    checkpoint = manifest.ScanCheckpoint.create(
        manifest_doc,
        coarse_stride=1,
        coarse_completed_through=1,
        positive_coarse_frames=(0,),
    )
    manifest.save_checkpoint(checkpoint_path, checkpoint)
    reloaded_cp = manifest.load_checkpoint(
        checkpoint_path,
        expected_job_id=manifest_doc.job_id,
        expected_source_sha256=manifest_doc.source_sha256,
    )
    assert reloaded_cp.manifest.spans[0].kind == kind


def test_w6_spl_08_scanner_probe_ffmpeg8_fields_and_tool_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = tmp_path / "clip.mp4"
    dummy.write_bytes(b"x")
    seen_cmd: list[str] = []
    seen_kwargs: dict[str, Any] = {}

    payload = {
        "format": {"format_name": "mov,mp4", "duration": "0.083333"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "width": 64,
                "height": 64,
                "time_base": "1/24",
                "avg_frame_rate": "24/1",
                "r_frame_rate": "24/1",
                "nb_frames": "2",
            }
        ],
        "frames": [
            {"media_type": "video", "stream_index": 0, "key_frame": 1, "pts": "0", "duration": "1"},
            {"media_type": "video", "stream_index": 0, "key_frame": 0, "pts": "1", "duration": "1"},
        ],
    }

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        seen_cmd.extend(cmd)
        seen_kwargs.update(kwargs)
        return SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0)

    monkeypatch.setattr(scanner_probe, "resolve_media_tool", lambda name: "/managed/ffprobe" if name == "ffprobe" else None)
    monkeypatch.setattr(scanner_probe.subprocess, "run", fake_run)
    result = scanner_probe.probe_media(dummy)
    assert seen_cmd[0] == "/managed/ffprobe"
    assert any("pts,pkt_pts,duration,pkt_duration" in arg for arg in seen_cmd)
    assert seen_kwargs["stdin"] is subprocess.DEVNULL
    assert seen_kwargs["encoding"] == "utf-8"
    assert seen_kwargs["errors"] == "replace"
    assert "creationflags" in seen_kwargs
    assert [(s.pts, s.duration) for s in result.frame_stamps] == [(0, 1), (1, 1)]


def test_w6_spl_09_spandrel_adapter_normalizes_cuda_device() -> None:
    torch = pytest.importorskip("torch")
    from spandrel import ImageModelDescriptor

    spec = upscale_registry.get_model("fast.span")
    assert spec is not None

    class _FakeModel:
        def parameters(self):
            return iter([SimpleNamespace(dtype=torch.float32)])

        def to(self, **_kwargs: Any) -> "_FakeModel":
            return self

    class _FakeDescriptor(ImageModelDescriptor):  # type: ignore[misc]
        def __init__(self) -> None:
            self._scale = 4
            self._input_channels = 3
            self._output_channels = 3
            self._device = torch.device("cuda:0")
            self._model = _FakeModel()

        @property
        def scale(self) -> int:
            return self._scale

        @property
        def input_channels(self) -> int:
            return self._input_channels

        @property
        def output_channels(self) -> int:
            return self._output_channels

        @property
        def model(self) -> Any:
            return self._model

        @property
        def device(self) -> Any:
            return self._device

        def __call__(self, x: Any) -> Any:
            return x

    descriptor = _FakeDescriptor()
    adapter = _SpandrelFrameAdapter(spec, descriptor, _geometry(4, 4), device="cuda", precision="fp32")
    assert adapter._device == torch.device("cuda:0")
    assert adapter._same_device(torch.device("cuda:0"), torch.device("cuda"))
    assert adapter._same_device(torch.device("cuda"), torch.device("cuda:0"))
    assert not adapter._same_device(torch.device("cuda:1"), torch.device("cuda:0"))
    assert not adapter._same_device(torch.device("cuda:1"), torch.device("cuda"))
    if torch.cuda.is_available():
        batch = torch.zeros((1, 3, 4, 4), dtype=torch.float32, device="cuda:0")
        out = adapter.restore_tensor_batch(batch)
        assert out.device == torch.device("cuda:0")


def test_w6_spl_10_load_verified_model_rejects_before_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = upscale_registry.get_model("fast.span")
    assert base is not None

    def fail_tempdir(*_a: Any, **_k: Any) -> None:
        raise AssertionError("TemporaryDirectory must not be created before pre-checks")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", fail_tempdir)

    # 1. Non-FAST / temporal_context > 0
    temporal_spec = replace(base, temporal_context=4, artifact_filename="model.safetensors", expected_bytes=16, sha256="a" * 64)
    (tmp_path / "model.safetensors").write_bytes(b"x" * 16)
    monkeypatch.setitem(upscale_registry._MODEL_BY_ID, temporal_spec.model_id, temporal_spec)
    res_temporal = upscale_registry.load_verified_model(temporal_spec.model_id, tmp_path)
    assert res_temporal.status.state == "invalid_weights"

    # 2. Non-.safetensors suffix
    pth_spec = replace(base, temporal_context=0, artifact_filename="model.pth", expected_bytes=16, sha256="a" * 64)
    (tmp_path / "model.pth").write_bytes(b"x" * 16)
    monkeypatch.setitem(upscale_registry._MODEL_BY_ID, pth_spec.model_id, pth_spec)
    res_pth = upscale_registry.load_verified_model(pth_spec.model_id, tmp_path)
    assert res_pth.status.state == "format_failed"

    # 3. Mismatched st_size
    size_spec = replace(base, temporal_context=0, artifact_filename="size.safetensors", expected_bytes=32, sha256="a" * 64)
    (tmp_path / "size.safetensors").write_bytes(b"x" * 16)
    monkeypatch.setitem(upscale_registry._MODEL_BY_ID, size_spec.model_id, size_spec)
    res_size = upscale_registry.load_verified_model(size_spec.model_id, tmp_path)
    assert res_size.status.state == "size_failed"


def test_w6_spl_11_12_log_buffer_does_not_shadow_buffer_and_handles_none_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ring = log_buffer.LogRingBuffer()
    raw_bytes = io.BytesIO()
    wrapper = io.TextIOWrapper(raw_bytes, encoding="utf-8", newline="\n")
    tee = log_buffer._TeeTextIO(wrapper, ring, "stdout")
    assert tee.buffer is raw_bytes
    assert tee._log_buffer is ring
    tee.write("hello\n")
    tee.flush()
    assert raw_bytes.getvalue() == b"hello\n"
    assert any(entry["message"] == "hello" for entry in ring.snapshot()["entries"])

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    orig_excepthook = sys.excepthook
    orig_thread_hook = getattr(threading := __import__("threading"), "excepthook", None)
    orig_handlers = list(__import__("logging").getLogger().handlers)
    orig_process_buffer = log_buffer._PROCESS_BUFFER
    try:
        monkeypatch.setattr(sys, "__stdout__", None)
        monkeypatch.setattr(sys, "__stderr__", None)
        sys.stdout = None  # type: ignore[assignment]
        sys.stderr = None  # type: ignore[assignment]
        ring2 = log_buffer.LogRingBuffer()
        log_buffer.install_process_logging(ring2)
        sys.stdout.write("noconsole line\n")
        sys.stdout.write("partial")
        sys.stdout.flush()
        # Re-install must update _log_buffer without clobbering .buffer.
        ring3 = log_buffer.LogRingBuffer()
        log_buffer.install_process_logging(ring3)
        assert sys.stdout._log_buffer is ring3  # type: ignore[attr-defined]
        assert sys.stderr._log_buffer is ring3  # type: ignore[attr-defined]
        log_buffer._record_uncaught(ring3, RuntimeError("boom"), None, "main")
        assert any("noconsole line" in e["message"] for e in ring2.snapshot()["entries"])
        assert any("partial" in e["message"] for e in ring2.snapshot()["entries"])
        assert any("boom" in e["message"] for e in ring3.snapshot()["entries"])
    finally:
        log_buffer._PROCESS_BUFFER = orig_process_buffer
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        sys.excepthook = orig_excepthook
        if orig_thread_hook is not None:
            threading.excepthook = orig_thread_hook
        root = __import__("logging").getLogger()
        root.handlers[:] = orig_handlers


def test_w6_spl_13_gpu_preflight_subprocess_flags_and_cuda_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_kwargs: dict[str, Any] = {}

    def fake_run(*_args: Any, **kwargs: Any) -> SimpleNamespace:
        seen_kwargs.update(kwargs)
        return SimpleNamespace(returncode=0, stdout="NVIDIA RTX 4090, 560.10, 24564, 24000\n")

    monkeypatch.setattr(gpu_preflight.subprocess, "run", fake_run)
    row = gpu_preflight._run_nvidia_smi("name,driver_version,memory.total,memory.free")
    assert row is not None
    assert seen_kwargs["stdin"] is subprocess.DEVNULL
    assert seen_kwargs["encoding"] == "utf-8"
    assert seen_kwargs["errors"] == "replace"
    assert "creationflags" in seen_kwargs

    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda _idx: SimpleNamespace(
            name="NVIDIA GeForce RTX 3060 Laptop GPU",
            total_memory=6 * 1024 * 1024 * 1024,
            major=8,
            minor=6,
        ),
        mem_get_info=lambda _idx: (5 * 1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024),
    )
    fake_torch = SimpleNamespace(cuda=fake_cuda, nn=SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=None)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(gpu_preflight, "_available_module", lambda _name: False)

    probed = gpu_preflight._probe()
    assert probed.device_name == "NVIDIA GeForce RTX 3060 Laptop GPU"
    assert probed.vram_total_mb == pytest.approx(6144.0)
    assert probed.vram_free_mb == pytest.approx(5120.0)
    assert probed.driver_version == "560.10"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abcdef01-2345-6789-abcd-ef0123456789")
    probed_uuid = gpu_preflight._probe()
    assert probed_uuid.device_name == "NVIDIA GeForce RTX 3060 Laptop GPU"
    assert probed_uuid.vram_total_mb == pytest.approx(6144.0)


def test_w6_spl_14_downloader_only_sends_hf_token_to_hf_origin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nirmal.api.registry import ArtifactLicense

    payload = b"verified gated weights"
    sha = hashlib.sha256(payload).hexdigest()

    def _run_download(url: str) -> dict[str, str]:
        artifact = SimpleNamespace(
            name="weights.safetensors",
            relative_path="weights.safetensors",
            source_repository="org/repo",
            pinned_revision="a" * 40,
            resolved_source_path="weights.safetensors",
            expected_bytes=len(payload),
            sha256=sha,
            license=ArtifactLicense(
                status="verified",
                license_id="Apache-2.0",
                license_label="Apache 2.0",
                evidence="https://huggingface.co/org/repo/blob/" + "a" * 40 + "/LICENSE",
            ),
            gated=True,
            download_url_override=url,
        )
        model = SimpleNamespace(
            model_id="test.gated",
            display_name="Test Gated",
            artifacts=(artifact,),
        )
        monkeypatch.setitem(downloader.BY_ID, "test.gated", model)
        captured_headers: dict[str, str] = {}

        class _FakeResponse:
            status = 200
            headers = {"Content-Length": str(len(payload))}

            def __init__(self) -> None:
                self._buf = io.BytesIO(payload)

            def read(self, n: int = -1) -> bytes:
                return self._buf.read(n)

            def geturl(self) -> str:
                return url

            def close(self) -> None:
                pass

        def fake_opener(_url: str, _timeout: float, headers: dict[str, str]) -> _FakeResponse:
            captured_headers.update(headers)
            return _FakeResponse()

        root = tmp_path / ("hf" if "huggingface.co" in url else "gh")
        result = downloader.download_model(
            "test.gated",
            root,
            hf_token="hf_secret_token_123456",
            read_env_token=False,
            opener=fake_opener,
        )
        assert result.ready, result
        return captured_headers

    hf_headers = _run_download("https://huggingface.co/org/repo/resolve/" + "a" * 40 + "/weights.safetensors")
    assert hf_headers.get("Authorization") == "Bearer hf_secret_token_123456"

    gh_headers = _run_download("https://github.com/org/repo/releases/download/v1/weights.safetensors")
    assert "Authorization" not in gh_headers


def test_w6_spl_15_frequency_cuda_median_matches_cpu_on_even_ring_count() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required to verify exact CUDA even-length median parity")

    rng = np.random.default_rng(7)
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    # Build strongly textured asymmetric ring around a smooth center box so all 4
    # ring patches have distinct Laplacian/HF energies.
    image[:50, :, :] = rng.integers(0, 255, size=(50, 160, 3), dtype=np.uint8)
    image[110:, :, :] = (rng.integers(0, 255, size=(50, 160, 3), dtype=np.uint8) // 2)
    image[50:110, :50, :] = (rng.integers(0, 255, size=(60, 50, 3), dtype=np.uint8) // 3)
    image[50:110, 110:, :] = (rng.integers(0, 255, size=(60, 50, 3), dtype=np.uint8) // 4)
    box = Box(50.0, 50.0, 110.0, 110.0)

    cpu_ev = frequency.assess_prior_demosaic(image, box, sensitivity="aggressive")
    cuda_ev = frequency.assess_prior_demosaic(torch.from_numpy(image).to("cuda"), box, sensitivity="aggressive")
    assert cpu_ev is not None and cuda_ev is not None
    assert cuda_ev.surrounding_laplacian_variance == pytest.approx(cpu_ev.surrounding_laplacian_variance, rel=1e-4)
    assert cuda_ev.surrounding_high_frequency_energy == pytest.approx(cpu_ev.surrounding_high_frequency_energy, rel=1e-4)


def test_w6_spl_16_cpu_decode_calls_cancel_check(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _make_h264_mp4(source, frames=12, gop=12)
    calls = 0

    def cancel_after_two() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2

    with pytest.raises(upscale_decode.DecodeError, match="cancelled"):
        list(
            upscale_decode.iter_windows(
                str(source),
                window_size=4,
                context=0,
                output_device="cpu",
                cancel_check=cancel_after_two,
            )
        )
    assert calls >= 2
