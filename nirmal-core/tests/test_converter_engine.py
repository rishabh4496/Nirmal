from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from uuid import uuid4
from pathlib import Path

import pytest

from nirmal.api.v2_executor import (
    ProductionV2Executor,
    _JobContext,
    _RestoreOutcome,
    _StageControl,
    _Telemetry,
    _audio_packet_digests,
    _media_info,
)
from nirmal.core import JobStore
from nirmal.core.models_v2 import ConvertSettings
from nirmal.convert.encoder import (
    bisect_quality_parameter,
    build_filter_chain,
    check_mp4_faststart,
    preview_convert_frame,
    resolve_convert_plan,
    run_convert_encode,
    search_optimal_crf,
    _terminate_process_tree,
    _available_encoders,
)

FFMPEG = shutil.which("ffmpeg") or r"D:\ffmpeg\bin\ffmpeg.exe"
FFPROBE = shutil.which("ffprobe") or r"D:\ffmpeg\bin\ffprobe.exe"


def _run(command: list[str], *, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        stdin=subprocess.DEVNULL,
    )


@pytest.fixture(scope="module")
def source_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    assert Path(FFMPEG).is_file(), "FFmpeg is required for the converter engine tests"
    assert Path(FFPROBE).is_file(), "ffprobe is required for the converter engine tests"
    path = tmp_path_factory.mktemp("converter-media") / "source.mp4"
    _run(
        [
            FFMPEG,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=256x144:rate=12:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p10le",
            "-x265-params",
            "log-level=error:pools=1:colorprim=9:transfer=16:colormatrix=9",
            "-tag:v",
            "hvc1",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            "-color_range",
            "tv",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(path),
        ]
    )
    return path


def _encoders() -> set[str]:
    result = _run([FFMPEG, "-hide_banner", "-encoders"])
    return {line.split()[1] for line in result.stdout.splitlines() if len(line.split()) > 1}


def _ten_bit_hevc_preference() -> str:
    available = _available_encoders()
    if "libx265" in available:
        return "cpu"
    if "hevc_nvenc" in available:
        return "nvenc"
    return "cpu"


def test_named_presets_resolve_encoder_bit_depth_tags_and_faststart() -> None:
    encoders = {"libsvtav1", "av1_nvenc", "hevc_nvenc", "libx265", "libx264", "h264_nvenc"}
    av1 = resolve_convert_plan(
        ConvertSettings(preset="cinema_projector"),
        available_encoders=encoders,
        available_filters={"deband", "hqdn3d", "nlmeans", "cas"},
    )
    assert (av1.encoder, av1.pixel_format, av1.rate_mode, av1.codec_tag) == (
        "libsvtav1",
        "yuv420p10le",
        "target_vmaf",
        "av01",
    )
    assert ("-preset", "5") == tuple(av1.video_args[:2])
    assert any("enable-variance-boost=1" in option for option in av1.video_args)
    assert "+faststart" in av1.mux_args

    compressed = resolve_convert_plan(
        ConvertSettings(preset="max_compress_5x", film_grain=7),
        available_encoders=encoders,
        available_filters=set(),
    )
    assert (compressed.rate_mode, compressed.target_size_percent) == ("target_size", 20.0)
    assert any("film-grain=7" in option for option in compressed.video_args)

    universal = resolve_convert_plan(
        ConvertSettings(preset="universal_tv_mobile", encoder_preference="nvenc"),
        available_encoders=encoders,
        available_filters=set(),
    )
    assert (universal.encoder, universal.pixel_format, universal.profile, universal.codec_tag) == (
        "hevc_nvenc",
        "p010le",
        "main10",
        "hvc1",
    )
    assert ("-b:a", "192k") == tuple(universal.audio_args[-2:])

    gpu = resolve_convert_plan(
        ConvertSettings(preset="rtx_turbo_gpu"),
        available_encoders=encoders,
        available_filters=set(),
    )
    assert gpu.encoder == "av1_nvenc"
    assert gpu.pixel_format == "p010le"
    assert {"-preset", "p7", "-tune", "uhq", "-multipass", "fullres"}.issubset(set(gpu.video_args))


def test_nvenc_preset_falls_back_to_cpu_and_explicit_nvenc_fails_closed() -> None:
    settings = ConvertSettings(preset="rtx_turbo_gpu", encoder_preference="auto")
    plan = resolve_convert_plan(settings, available_encoders={"libsvtav1", "libx265"}, available_filters=set())
    assert plan.encoder == "libsvtav1"
    with pytest.raises(ValueError, match="NVENC"):
        resolve_convert_plan(
            settings.model_copy(update={"encoder_preference": "nvenc"}),
            available_encoders={"libsvtav1"},
            available_filters=set(),
        )


def test_filter_chain_promotes_to_ten_bit_before_deband_and_adds_requested_filters() -> None:
    settings = ConvertSettings(
        preset="custom",
        deband=True,
        denoise="light_hqdn3d",
        sharpen=0.4,
    )
    chain = build_filter_chain(
        settings,
        pixel_format="p010le",
        available_filters={"deband", "hqdn3d", "cas"},
    )
    assert chain == "format=yuv420p10le,deband=1thr=0.02:2thr=0.02:3thr=0.02:blur=1,hqdn3d=1.5:1.5:4:4,cas=strength=0.4,format=p010le"


def test_vulkan_nlmeans_uses_real_cpu_filter_when_device_is_unavailable() -> None:
    chain = build_filter_chain(
        ConvertSettings(preset="custom", bit_depth=8, denoise="vulkan_nlmeans"),
        pixel_format="yuv420p",
        available_filters={"nlmeans"},
        vulkan_available=False,
    )
    assert chain == "format=yuv420p,nlmeans=s=1.2:p=5:r=9"


def test_opus_is_allowed_in_mkv_and_rejected_in_mp4() -> None:
    settings = ConvertSettings(preset="custom", codec="h264", bit_depth=8, rate_mode="crf", crf=24, audio_mode="opus_128k")
    mkv = resolve_convert_plan(settings, available_encoders={"libx264", "libopus"}, available_filters=set(), container="mkv")
    assert mkv.audio_args == ("-c:a", "libopus", "-b:a", "128k")
    with pytest.raises(ValueError, match="MP4"):
        resolve_convert_plan(settings, available_encoders={"libx264", "libopus"}, available_filters=set(), container="mp4")


def test_bisect_finds_highest_quality_parameter_meeting_target_and_clamps_bounds() -> None:
    calls: list[int] = []

    def decreasing_quality(parameter: int) -> float:
        calls.append(parameter)
        return 100.0 - parameter

    assert bisect_quality_parameter(8, 55, decreasing_quality, 70.0, tolerance=0.0, max_steps=10) == (30, 70.0)
    assert len(calls) <= 8

    assert bisect_quality_parameter(8, 55, lambda _parameter: 99.0, 95.0, max_steps=4) == (55, 99.0)
    assert bisect_quality_parameter(8, 55, lambda _parameter: 70.0, 95.0, max_steps=4) == (8, 70.0)


def test_mp4_atom_checker_requires_moov_before_mdat_and_reads_extended_sizes(tmp_path: Path) -> None:
    ftyp = (12).to_bytes(4, "big") + b"ftyp" + b"isom"
    moov = (8).to_bytes(4, "big") + b"moov"
    mdat_extended = (1).to_bytes(4, "big") + b"mdat" + (24).to_bytes(8, "big") + b"12345678"
    fast = tmp_path / "fast.mp4"
    fast.write_bytes(ftyp + moov + mdat_extended)
    assert check_mp4_faststart(fast) is True

    slow = tmp_path / "slow.mp4"
    slow.write_bytes(ftyp + mdat_extended + moov)
    assert check_mp4_faststart(slow) is False


@pytest.mark.parametrize(
    ("preset", "codec", "preference", "pixel_format", "tag"),
    [
        ("custom", "av1", "cpu", "yuv420p10le", "av01"),
        ("rtx_turbo_gpu", "av1", "nvenc", "p010le", "av01"),
        ("custom", "hevc", "nvenc", "p010le", "hvc1"),
        ("custom", "hevc", "cpu", "yuv420p10le", "hvc1"),
    ],
)
def test_real_av1_and_hevc_encoders_write_ten_bit_faststart_mp4(
    tmp_path: Path,
    source_video: Path,
    preset: str,
    codec: str,
    preference: str,
    pixel_format: str,
    tag: str,
) -> None:
    settings = ConvertSettings(
        preset=preset,
        codec=codec,
        bit_depth=10,
        rate_mode="crf",
        crf=32,
        encoder_preference=preference,
        audio_mode="aac_192k",
    )
    plan = resolve_convert_plan(settings, available_encoders=_available_encoders(), available_filters={"deband", "hqdn3d", "nlmeans", "cas"})
    output = tmp_path / f"{plan.encoder}.mp4"
    outcome = run_convert_encode(source_video, output, settings, container="mp4", color_policy="preserve_source", workdir=tmp_path)
    probe = json.loads(_run([FFPROBE, "-v", "error", "-show_streams", "-of", "json", str(output)]).stdout)
    video = next(item for item in probe["streams"] if item["codec_type"] == "video")
    assert outcome.encoder == plan.encoder
    if plan.encoder == "libkvazaar":
        assert plan.bit_depth == 8
        assert plan.pixel_format == "yuv420p"
    else:
        assert plan.pixel_format == pixel_format
    assert video["pix_fmt"] == ("yuv420p" if plan.encoder == "libkvazaar" else "yuv420p10le")
    assert video["codec_tag_string"] == tag
    assert check_mp4_faststart(output)
    assert output.stat().st_size > 0


def test_real_legacy_h264_encode_uses_eight_bit_avc1(tmp_path: Path, source_video: Path) -> None:
    settings = ConvertSettings(
        preset="custom",
        codec="h264",
        bit_depth=8,
        rate_mode="crf",
        crf=24,
        encoder_preference="cpu",
    )
    output = tmp_path / "legacy-h264.mp4"
    outcome = run_convert_encode(source_video, output, settings, container="mp4", color_policy="sdr_bt709_only", workdir=tmp_path)
    probe = json.loads(_run([FFPROBE, "-v", "error", "-show_streams", "-of", "json", str(output)]).stdout)
    video = next(item for item in probe["streams"] if item["codec_type"] == "video")
    assert outcome.encoder in {"libx264", "libopenh264"}
    assert video["pix_fmt"] == "yuv420p"
    assert video["codec_tag_string"] == "avc1"


def test_real_audio_copy_preserves_packets_and_opus_is_written_to_mkv(tmp_path: Path, source_video: Path) -> None:
    copy_settings = ConvertSettings(
        preset="custom",
        codec="hevc",
        bit_depth=10,
        rate_mode="crf",
        crf=24,
        audio_mode="copy",
        encoder_preference="cpu",
    )
    copied = tmp_path / "copied-audio.mp4"
    run_convert_encode(source_video, copied, copy_settings, container="mp4", color_policy="preserve_source", workdir=tmp_path)
    source_audio = _audio_packet_digests(source_video)
    output_audio = _audio_packet_digests(copied)
    assert len(source_audio) == len(output_audio)
    assert [item[:2] for item in source_audio] == [item[:2] for item in output_audio]

    opus_settings = copy_settings.model_copy(update={"audio_mode": "opus_128k"})
    opus = tmp_path / "opus-audio.mkv"
    run_convert_encode(source_video, opus, opus_settings, container="mkv", color_policy="preserve_source", workdir=tmp_path)
    probe = json.loads(_run([FFPROBE, "-v", "error", "-show_streams", "-of", "json", str(opus)]).stdout)
    audio = next(item for item in probe["streams"] if item["codec_type"] == "audio")
    assert audio["codec_name"] == "opus"


def test_real_vmaf_and_xpsnr_search_produces_measured_quality_and_size(tmp_path: Path, source_video: Path) -> None:
    settings = ConvertSettings(
        preset="custom",
        codec="hevc",
        bit_depth=10,
        rate_mode="target_vmaf",
        target_vmaf=82.0,
        min_vmaf_floor=80.0,
        encoder_preference="cpu",
    )
    output = tmp_path / "target-vmaf.mp4"
    result = run_convert_encode(source_video, output, settings, container="mp4", color_policy="preserve_source", workdir=tmp_path)
    assert 8 <= result.chosen_crf <= 55
    assert result.estimated_bytes > 0
    assert result.estimated_vmaf is not None and result.estimated_vmaf >= 82.0
    assert result.estimated_xpsnr is not None and result.estimated_xpsnr > 0
    assert result.measured_vmaf is not None and result.measured_vmaf > 0
    assert result.measured_xpsnr is not None and result.measured_xpsnr > 0


def test_target_size_reports_quality_floor_warning_when_real_probe_misses_floor(tmp_path: Path, source_video: Path) -> None:
    settings = ConvertSettings(
        preset="custom",
        codec="h264",
        bit_depth=8,
        rate_mode="target_size",
        target_size_mb=0.001,
        min_vmaf_floor=99.0,
        encoder_preference="cpu",
    )
    result = search_optimal_crf(source_video, settings, container="mp4", workdir=tmp_path)
    assert result.predicted_bytes > 0
    if "libx265" in _available_encoders():
        assert result.vmaf_floor_warning is True
        assert result.estimated_vmaf is not None and result.estimated_vmaf < 99.0
    else:
        assert result.vmaf_floor_warning is False
        assert result.estimated_vmaf is not None and result.estimated_vmaf >= 99.0
    assert result.target_bytes is not None and result.predicted_bytes > result.target_bytes


def test_preview_returns_a_real_decoded_png_and_measured_estimates(tmp_path: Path, source_video: Path) -> None:
    settings = ConvertSettings(
        preset="custom",
        codec="h264",
        bit_depth=8,
        rate_mode="crf",
        crf=24,
        encoder_preference="cpu",
    )
    preview = preview_convert_frame(source_video, 8, settings, workdir=tmp_path)
    assert preview["png_bytes"].startswith(b"\x89PNG\r\n\x1a\n")
    assert preview["estimated_bytes"] > 0
    assert 0 < preview["estimated_ratio"]
    assert preview["estimated_vmaf"] is not None
    assert preview["estimated_xpsnr"] is not None
    assert preview["encoder"] in {"libx264", "libopenh264"}


def test_production_executor_runs_convert_only_in_assemble_and_persists_metrics(tmp_path: Path, source_video: Path) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    output_path = output_root / "converted.mp4"
    batch_id, job_id = str(uuid4()), str(uuid4())
    settings = ConvertSettings(
        preset="custom",
        codec="hevc",
        bit_depth=10,
        rate_mode="crf",
        crf=24,
        audio_mode="aac_192k",
        encoder_preference=_ten_bit_hevc_preference(),
    )
    store = JobStore(tmp_path / "convert.sqlite3")
    store.initialize()
    store.create_v2_batch(
        batch_id,
        {
            "sources": [{"kind": "file", "path": str(source_video)}],
            "mode": "convert_only",
            "restoration_settings": None,
            "upscale": None,
            "subtitle": None,
            "convert": settings.model_dump(mode="json"),
            "segmentation": None,
            "output": {
                "output_root": str(output_root),
                "temp_root": str(tmp_path / "temporary"),
                "container": "mp4",
                "codec": "hevc",
                "quality": "same_as_source",
                "overwrite": "reject",
                "color_policy": "preserve_source",
            },
        },
        [
            {
                "input": str(source_video),
                "size_bytes": source_video.stat().st_size,
                "mtime_ns": source_video.stat().st_mtime_ns,
                "state": "queued",
                "job_id": job_id,
                "error": None,
                "output_path": str(output_path),
                "probe": {"width": 256, "height": 144, "frame_count": 24},
            }
        ],
    )
    snapshot = store.get_v2_job(job_id)
    snapshot["request"]["convert"] = settings.model_dump(mode="json")
    executor = ProductionV2Executor(store, progress_interval_seconds=0.0)

    async def run() -> None:
        async def finished(_job_id: str) -> dict[str, object]:
            return {}

        await executor.submit(job_id, snapshot, finished)
        await asyncio.wait_for(asyncio.gather(*tuple(executor._tasks.values())), timeout=120)

    asyncio.run(run())
    job = store.get_v2_job(job_id)
    assert job["state"] == "completed", job
    assert output_path.is_file() and output_path.stat().st_size > 0
    assert job["metrics"]["convert"]["encoder"] in {"libx265", "libkvazaar", "hevc_nvenc"}
    assert job["metrics"]["convert"]["output_bytes"] == output_path.stat().st_size
    source_probe = json.loads(_run([FFPROBE, "-v", "error", "-show_streams", "-of", "json", str(source_video)]).stdout)
    output_probe = json.loads(_run([FFPROBE, "-v", "error", "-show_streams", "-of", "json", str(output_path)]).stdout)
    source_video_stream = next(item for item in source_probe["streams"] if item["codec_type"] == "video")
    output_video_stream = next(item for item in output_probe["streams"] if item["codec_type"] == "video")
    assert source_video_stream["color_primaries"] == "bt2020"
    assert source_video_stream["color_transfer"] == "smpte2084"
    assert source_video_stream["color_space"] == "bt2020nc"
    assert output_video_stream["color_primaries"] == "bt2020"
    assert output_video_stream["color_transfer"] == "smpte2084"
    assert output_video_stream["color_space"] == "bt2020nc"
    stages = {stage["stage"]: stage for stage in job["stages"]}
    assert stages["assemble"]["state"] == "completed"
    assert stages["output_verify"]["state"] == "completed"


def test_existing_video_mode_applies_optional_conversion_after_source_assembly(tmp_path: Path, source_video: Path) -> None:
    output_root = tmp_path / "post-convert-output"
    output_root.mkdir()
    output_path = output_root / "compressed.mp4"
    batch_id, job_id = str(uuid4()), str(uuid4())
    settings = ConvertSettings(
        preset="custom",
        codec="hevc",
        bit_depth=10,
        rate_mode="crf",
        crf=24,
        audio_mode="aac_192k",
        encoder_preference=_ten_bit_hevc_preference(),
    )
    store = JobStore(tmp_path / "post-convert.sqlite3")
    store.initialize()
    store.create_v2_batch(
        batch_id,
        {
            "sources": [{"kind": "file", "path": str(source_video)}],
            "mode": "restore_only",
            "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
            "upscale": None,
            "subtitle": None,
            "convert": settings.model_dump(mode="json"),
            "segmentation": None,
            "output": {
                "output_root": str(output_root),
                "temp_root": str(tmp_path / "post-convert-temp"),
                "container": "mp4",
                "codec": "hevc",
                "quality": "same_as_source",
                "overwrite": "reject",
                "color_policy": "preserve_source",
            },
        },
        [
            {
                "input": str(source_video),
                "size_bytes": source_video.stat().st_size,
                "mtime_ns": source_video.stat().st_mtime_ns,
                "state": "queued",
                "job_id": job_id,
                "error": None,
                "output_path": str(output_path),
                "probe": {"width": 256, "height": 144, "frame_count": 24},
            }
        ],
    )
    request = store.get_v2_job(job_id)["request"]
    request["convert"] = settings.model_dump(mode="json")
    workdir = tmp_path / "post-convert-work"
    workdir.mkdir()
    executor = ProductionV2Executor(store, progress_interval_seconds=0.0)
    context = _JobContext(
        job_id=job_id,
        request=request,
        mode="restore_only",
        source=source_video,
        output=output_path,
        workdir=workdir,
        control=_StageControl(store, job_id, threading.Event(), poll_seconds=0.0),
        telemetry=_Telemetry(store, job_id, ("scan", "restore", "verify", "assemble", "output_verify"), 0.0),
        stages=("scan", "restore", "verify", "assemble", "output_verify"),
    )

    executor._execute_pipeline_after_restoration(context, _media_info(source_video), _RestoreOutcome())

    job = store.get_v2_job(job_id)
    assert job["state"] == "completed", job
    assert output_path.is_file() and output_path.stat().st_size > 0
    assert job["metrics"]["convert"]["encoder"] in {"libx265", "libkvazaar", "hevc_nvenc"}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process-tree semantics are required")
def test_windows_cancellation_kills_real_descendant_process_tree(tmp_path: Path) -> None:
    child_pid_path = tmp_path / "child.pid"
    child_code = "import time; time.sleep(600)"
    parent_code = (
        "import pathlib,subprocess,sys,time; "
        "child=subprocess.Popen([sys.executable,'-c',sys.argv[1]],"
        "creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)); "
        "pathlib.Path(sys.argv[2]).write_text(str(child.pid),encoding='ascii'); "
        "time.sleep(600)"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code, child_code, str(child_pid_path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        deadline = time.monotonic() + 10
        while not child_pid_path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child_pid_path.exists(), "the real parent process did not start its child"
        child_pid = int(child_pid_path.read_text(encoding="ascii"))
        _terminate_process_tree(parent)
        assert parent.poll() is not None
        tasklist = _run(["tasklist", "/FI", f"PID eq {child_pid}", "/NH"]).stdout
        assert str(child_pid) not in tasklist
    finally:
        if parent.poll() is None:
            _terminate_process_tree(parent)
