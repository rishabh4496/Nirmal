"""Local FFmpeg-backed perceptual video conversion."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from nirmal.adapters.gpu_video import terminate_process_tree
from nirmal.core.media_tools import resolve_media_tool
from nirmal.core.models_v2 import ConvertSettings
from nirmal.muxer.subtitles import subtitle_codecs_fit_container

logger = logging.getLogger(__name__)
_ENCODER_PROBE_CACHE: dict[tuple[str, object, object], set[str]] = {}
_ENCODER_PROBE_LOCK = threading.Lock()


class ConvertExecutionError(RuntimeError):
    """A local conversion or media measurement failed."""


class ConversionCancelled(ConvertExecutionError):
    """The caller requested that an active FFmpeg process stop."""


@dataclass(frozen=True)
class ResolvedConvertPlan:
    encoder: str
    codec: str
    bit_depth: int
    pixel_format: str
    codec_tag: str
    profile: str | None
    rate_mode: str
    target_vmaf: float
    target_size_mb: float | None
    target_size_percent: float | None
    crf: int | None
    video_args: tuple[str, ...]
    audio_args: tuple[str, ...]
    mux_args: tuple[str, ...]
    filter_chain: str
    container: str


@dataclass(frozen=True)
class SampleSearchResult:
    chosen_crf: int
    predicted_bytes: int
    predicted_ratio: float
    estimated_vmaf: float | None
    estimated_xpsnr: float | None
    quality_metric: str
    vmaf_floor_warning: bool
    probes: int
    target_bytes: int | None = None


@dataclass(frozen=True)
class ConvertOutcome:
    output_path: Path
    encoder: str
    codec: str
    bit_depth: int
    output_bytes: int
    duration_seconds: float
    chosen_crf: int
    estimated_bytes: int
    estimated_ratio: float
    estimated_vmaf: float | None
    estimated_xpsnr: float | None
    measured_vmaf: float | None
    measured_xpsnr: float | None
    quality_metric: str | None
    vmaf_floor_warning: bool
    faststart_verified: bool

    @property
    def io_backend(self) -> str:
        """Name the FFmpeg encoder path used for this conversion result."""
        return "ffmpeg_nvenc" if self.encoder.endswith("_nvenc") else "ffmpeg_software"


@dataclass(frozen=True)
class _MediaProbe:
    duration: float
    size_bytes: int
    pixel_format: str
    audio_streams: int
    audio_bitrate: int
    color: dict[str, str | None]
    subtitle_codecs: tuple[str | None, ...] = ()
    audio_codecs: tuple[str | None, ...] = ()
    subtitle_stream_indexes: tuple[int, ...] = ()
    width: int = 0
    height: int = 0

    def subtitle_streams_supported_by(self, container: str) -> bool:
        return bool(self.subtitle_codecs) and subtitle_codecs_fit_container(self.subtitle_codecs, container)


def _tool(name: str) -> str:
    if name in {"ffmpeg", "ffprobe"}:
        resolved = resolve_media_tool(name)
        if resolved is not None:
            return resolved
    return shutil.which(name) or name


def _run_command(
    command: list[str],
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    duration_seconds: float | None = None,
    timeout_seconds: float = 24 * 60 * 60,
) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    stdout_lines: list[str] = []
    stderr_tail: deque[str] = deque(maxlen=80)
    progress: dict[str, int] = {"frame": 0, "out_time_us": 0}

    def read_stdout() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            stdout_lines.append(line.rstrip())
            key, separator, value = line.partition("=")
            if separator and key in progress:
                with contextlib.suppress(ValueError):
                    progress[key] = int(value.strip())

    def read_stderr() -> None:
        assert process.stderr is not None
        for line in process.stderr:
            value = line.rstrip()
            stderr_tail.append(value)
            if value:
                logger.warning("FFmpeg stderr: %s", value[:4096], extra={"source": "encoder"})

    readers = [threading.Thread(target=read_stdout, daemon=True), threading.Thread(target=read_stderr, daemon=True)]
    for reader in readers:
        reader.start()
    started = time.monotonic()
    try:
        while process.poll() is None:
            if cancel_check is not None and cancel_check():
                _terminate_process_tree(process)
                raise ConversionCancelled("Conversion was stopped by the caller.")
            if time.monotonic() - started > timeout_seconds:
                _terminate_process_tree(process)
                raise ConvertExecutionError("FFmpeg exceeded its conversion timeout.")
            if progress_callback is not None:
                completed_seconds = max(0, progress["out_time_us"]) / 1_000_000
                progress_callback(
                    {
                        "frames_done": max(0, progress["frame"]),
                        "out_time_seconds": completed_seconds,
                        "percent": min(100.0, completed_seconds * 100.0 / duration_seconds)
                        if duration_seconds and duration_seconds > 0
                        else None,
                    }
                )
            time.sleep(0.05)
    finally:
        if process.poll() is None:
            _terminate_process_tree(process)
        for reader in readers:
            reader.join(timeout=5)

    stdout = "\n".join(stdout_lines)
    stderr = "\n".join(stderr_tail)
    returncode = int(process.returncode or 0)
    if returncode > 0x7FFFFFFF:
        returncode -= 0x100000000
    result = subprocess.CompletedProcess(command, returncode, stdout, stderr)
    if result.returncode != 0:
        tail = " | ".join(stderr_tail)
        raise ConvertExecutionError(f"FFmpeg exited with code {result.returncode}: {tail[-1600:]}")
    return result


def _terminate_process_tree(process: subprocess.Popen[Any], grace_seconds: float = 5.0) -> None:
    """Stop the complete local process tree and reap its FFmpeg parent."""
    terminate_process_tree(process, grace_seconds)


def _is_nvenc_unsupported_error(error: ConvertExecutionError) -> bool:
    message = str(error).casefold()
    return any(
        marker in message
        for marker in (
            "unsupported codec",
            "unsupported profile",
            "invalid argument",
            "option not found",
            "error setting option",
            "error initializing output stream",
            "function not implemented",
            "no capable devices found",
            "no nvenc capable devices",
            "cannot load nvidia",
            "cannot load nvenc",
            "openencodesessionex failed",
            "driver does not support the required nvenc",
        )
    )


def _available_encoders() -> set[str]:
    ffmpeg = _tool("ffmpeg")
    key = (ffmpeg, _run_command, _tool)
    with _ENCODER_PROBE_LOCK:
        cached = _ENCODER_PROBE_CACHE.get(key)
        if cached is not None:
            return set(cached)
        result = _run_command([ffmpeg, "-hide_banner", "-encoders"])
        found = {
            parts[1]
            for line in result.stdout.splitlines()
            if len(parts := line.split()) > 1 and len(parts[0]) == 6
        }
        _ENCODER_PROBE_CACHE[key] = found
        return set(found)


def _available_filters() -> set[str]:
    result = _run_command([_tool("ffmpeg"), "-hide_banner", "-filters"])
    return {
        parts[1]
        for line in result.stdout.splitlines()
        if len(parts := line.split()) > 1
        and 2 <= len(parts[0]) <= 5
        and all(character in ".TSC" for character in parts[0])
    }


def build_filter_chain(
    settings: ConvertSettings,
    *,
    pixel_format: str | None = None,
    available_filters: set[str] | None = None,
    vulkan_available: bool = False,
    color_params: dict[str, str | None] | None = None,
) -> str:
    """Build a deterministic filter chain with the working pixel depth at its head."""
    filters = available_filters
    chain = ["format=yuv420p10le" if settings.bit_depth == 10 else "format=yuv420p"]
    requested: list[str] = []
    if settings.deband:
        requested.append("deband=1thr=0.02:2thr=0.02:3thr=0.02:blur=1")
        if filters is not None and "deband" not in filters:
            raise ValueError("The requested deband filter is unavailable in this FFmpeg build.")
    if settings.denoise == "light_hqdn3d":
        requested.append("hqdn3d=1.5:1.5:4:4")
        if filters is not None and "hqdn3d" not in filters:
            raise ValueError("The requested hqdn3d filter is unavailable in this FFmpeg build.")
    elif settings.denoise == "vulkan_nlmeans":
        # Vulkan nlmeans requires an explicit hwupload/hwdownload graph; keep the safe CPU
        # nlmeans filter unless a caller explicitly opts into a pre-verified Vulkan pipeline.
        if vulkan_available and filters is not None and "nlmeans_vulkan" in filters:
            requested.append("nlmeans_vulkan=s=1.2:p=5:r=9")
        else:
            requested.append("nlmeans=s=1.2:p=5:r=9")
            if filters is not None and "nlmeans" not in filters:
                raise ValueError("The CPU nlmeans fallback is unavailable in this FFmpeg build.")
    if settings.sharpen > 0:
        requested.append(f"cas=strength={settings.sharpen:g}")
        if filters is not None and "cas" not in filters:
            raise ValueError("The requested CAS sharpen filter is unavailable in this FFmpeg build.")
    chain.extend(requested)
    if color_params and (filters is None or "setparams" in filters):
        setparams_parts: list[str] = []
        mapping = (
            ("color_primaries", "color_primaries"),
            ("color_transfer", "color_trc"),
            ("color_space", "colorspace"),
            ("color_range", "range"),
        )
        for source_key, filter_key in mapping:
            val = color_params.get(source_key)
            if isinstance(val, str) and val:
                setparams_parts.append(f"{filter_key}={val}")
        if setparams_parts:
            chain.append("setparams=" + ":".join(setparams_parts))
    output_format = pixel_format or ("yuv420p10le" if settings.bit_depth == 10 else "yuv420p")
    if output_format != chain[0].removeprefix("format="):
        chain.append(f"format={output_format}")
    return ",".join(chain)


def _pad_subsampled_odd_dimensions(
    filter_chain: str,
    pixel_format: str,
    width: int,
    height: int,
) -> str:
    if _needs_even_dimension_padding(pixel_format, width, height):
        return "pad=ceil(iw/2)*2:ceil(ih/2)*2," + filter_chain
    return filter_chain


def _needs_even_dimension_padding(pixel_format: str, width: int, height: int) -> bool:
    return (
        pixel_format.casefold()
        in {"yuv420p", "yuv420p10le", "yuv422p", "nv12", "p010le", "yuvj420p"}
        and (width % 2 or height % 2)
    )


def resolve_convert_plan(
    settings: ConvertSettings,
    *,
    available_encoders: set[str],
    available_filters: set[str],
    container: str = "mp4",
) -> ResolvedConvertPlan:
    """Resolve frozen settings into a picklable, fully explicit FFmpeg plan."""
    container = container.casefold().lstrip(".")
    if container not in {"mp4", "mkv"}:
        raise ValueError("Conversion supports only MP4 and MKV containers.")
    preset = settings.preset
    codec = settings.codec
    bit_depth = settings.bit_depth
    profile: str | None = None
    rate_mode = settings.rate_mode
    target_vmaf = settings.target_vmaf
    target_size_mb = settings.target_size_mb
    target_size_percent = settings.target_size_percent
    preferred_encoder: str | None = None

    if preset in {"cinema_projector", "max_compress_5x"}:
        codec = "av1"
    elif preset == "universal_tv_mobile":
        codec = "hevc"
    cpu_encoders = {
        "av1": ("libsvtav1",),
        "hevc": ("libx265", "libkvazaar"),
        "h264": ("libx264", "libopenh264", "h264_mf"),
    }[codec]
    nvenc_encoder = {"av1": "av1_nvenc", "hevc": "hevc_nvenc", "h264": "h264_nvenc"}[codec]

    if preset == "cinema_projector":
        codec, bit_depth, rate_mode, target_vmaf = "av1", 10, "target_vmaf", settings.target_vmaf
        preferred_encoder = "libsvtav1"
    elif preset == "max_compress_5x":
        codec, bit_depth, rate_mode = "av1", 10, "target_size"
        target_size_percent = settings.target_size_percent or 20.0
        preferred_encoder = "libsvtav1"
    elif preset == "universal_tv_mobile":
        codec, bit_depth, profile = "hevc", 10, "main10"
        preferred_encoder = "hevc_nvenc" if settings.encoder_preference == "nvenc" else "libx265"
    elif preset == "rtx_turbo_gpu":
        bit_depth = 8 if codec == "h264" else 10
        profile = "main10" if codec == "hevc" else None
        nvenc_name = nvenc_encoder
        cpu_name = cpu_encoders[0]
        if settings.encoder_preference == "cpu":
            preferred_encoder = cpu_name
        elif nvenc_name in available_encoders:
            preferred_encoder = nvenc_name
        elif settings.encoder_preference == "nvenc":
            raise ValueError(f"The requested NVENC encoder {nvenc_name} is unavailable.")
        else:
            preferred_encoder = cpu_name
    else:
        nvenc_name = nvenc_encoder
        cpu_name = cpu_encoders[0]
        if settings.encoder_preference == "cpu":
            preferred_encoder = cpu_name
        elif settings.encoder_preference == "nvenc":
            preferred_encoder = nvenc_name
        elif nvenc_name in available_encoders:
            preferred_encoder = nvenc_name
        else:
            preferred_encoder = cpu_name
        profile = "main10" if codec == "hevc" and bit_depth == 10 else None

    if preferred_encoder not in available_encoders:
        available_cpu = next((name for name in cpu_encoders if name in available_encoders), None)
        if settings.encoder_preference == "cpu":
            if available_cpu is None:
                raise ValueError(f"No local software encoder is available for {codec}.")
            preferred_encoder = available_cpu
        elif settings.encoder_preference == "nvenc":
            raise ValueError(f"The requested NVENC encoder {nvenc_encoder} is unavailable.")
        elif available_cpu is not None:
            preferred_encoder = available_cpu
        elif nvenc_encoder in available_encoders:
            preferred_encoder = nvenc_encoder
        else:
            raise ValueError(f"No local encoder is available for {codec}.")

    if codec == "h264":
        bit_depth = 8
    if codec == "hevc" and bit_depth == 10:
        profile = "main10"
    if preferred_encoder == "libkvazaar":
        # FFmpeg's libkvazaar wrapper accepts only 8-bit yuv420p frames.
        bit_depth = 8
        profile = None
    pixel_format = "p010le" if preferred_encoder.endswith("_nvenc") and bit_depth == 10 else (
        "yuv420p10le" if bit_depth == 10 else "yuv420p"
    )
    codec_tag = {"av1": "av01", "hevc": "hvc1", "h264": "avc1"}[codec]

    video_args: list[str] = []
    if preferred_encoder == "libsvtav1":
        video_args = ["-preset", "5" if preset in {"cinema_projector", "max_compress_5x"} else "8"]
        svt_params = ["tune=0", "enable-variance-boost=1"]
        if settings.film_grain > 0:
            svt_params.append(f"film-grain={settings.film_grain}")
        video_args += ["-svtav1-params", ":".join(svt_params)]
    elif preferred_encoder == "libx265":
        video_args = ["-preset", "medium", "-x265-params", "aq-mode=3:sao=0:deblock=-1,-1"]
    elif preferred_encoder == "libkvazaar":
        # Kvazaar quality is configured per conversion through -kvazaar-params.
        video_args = []
    elif preferred_encoder in {"av1_nvenc", "hevc_nvenc"}:
        video_args = [
            "-preset",
            "p7",
            "-tune",
            "uhq",
            "-rc",
            "vbr",
            "-b:v",
            "0",
            "-multipass",
            "fullres",
            "-spatial-aq",
            "1",
            "-temporal-aq",
            "1",
            "-rc-lookahead",
            "32",
            "-b_ref_mode",
            "middle",
        ]
    elif preferred_encoder == "h264_nvenc":
        video_args = [
            "-preset",
            "p7",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-b:v",
            "0",
            "-multipass",
            "fullres",
            "-spatial-aq",
            "1",
            "-temporal-aq",
            "1",
            "-rc-lookahead",
            "32",
        ]
    elif preferred_encoder in {"libopenh264", "h264_mf"}:
        video_args = []
    else:
        video_args = ["-preset", "medium"]
    if profile:
        video_args += ["-profile:v", profile]

    if settings.audio_mode == "copy":
        audio_args = ("-c:a", "copy")
    elif settings.audio_mode == "aac_192k":
        audio_args = ("-c:a", "aac", "-b:a", "192k")
    else:
        if container == "mp4":
            raise ValueError("Opus audio is not supported in MP4; choose AAC or an MKV container.")
        if "libopus" not in available_encoders:
            raise ValueError("The requested libopus audio encoder is unavailable.")
        audio_args = ("-c:a", "libopus", "-b:a", "128k")

    mux_args = (
        (("-tag:v", codec_tag) if container == "mp4" else ())
        + (("-movflags", "+faststart") if settings.faststart and container == "mp4" else ())
    )
    filter_chain = build_filter_chain(settings.model_copy(update={"bit_depth": bit_depth}), pixel_format=pixel_format, available_filters=available_filters)
    return ResolvedConvertPlan(
        encoder=preferred_encoder,
        codec=codec,
        bit_depth=bit_depth,
        pixel_format=pixel_format,
        codec_tag=codec_tag,
        profile=profile,
        rate_mode=rate_mode,
        target_vmaf=target_vmaf,
        target_size_mb=target_size_mb,
        target_size_percent=target_size_percent,
        crf=settings.crf,
        video_args=tuple(video_args),
        audio_args=audio_args,
        mux_args=mux_args,
        filter_chain=filter_chain,
        container=container,
    )


def bisect_quality_parameter(
    low: int,
    high: int,
    evaluate_fn: Callable[[int], float],
    target_score: float,
    tolerance: float = 0.4,
    max_steps: int = 6,
) -> tuple[int, float]:
    """Find the highest integer parameter whose monotonically decreasing score meets a target."""
    if low > high:
        raise ValueError("The quality parameter bracket is reversed.")
    low_score = float(evaluate_fn(low))
    if low_score < target_score:
        return low, low_score
    high_score = float(evaluate_fn(high)) if high != low else low_score
    if high_score >= target_score:
        return high, high_score
    best_parameter, best_score = low, low_score
    left, right = low + 1, high - 1
    for _ in range(max(0, max_steps)):
        if left > right:
            break
        middle = (left + right) // 2
        score = float(evaluate_fn(middle))
        if score >= target_score:
            best_parameter, best_score = middle, score
            if abs(score - target_score) <= tolerance:
                return middle, score
            left = middle + 1
        else:
            right = middle - 1
    return best_parameter, best_score


def _probe(path: Path, *, cancel_check: Callable[[], bool] | None = None) -> _MediaProbe:
    result = _run_command(
        [
            _tool("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=index,codec_type,codec_name,pix_fmt,width,height,bit_rate,color_primaries,color_transfer,color_space,color_range",
            "-of",
            "json",
            str(path),
        ],
        cancel_check=cancel_check,
    )
    payload = json.loads(result.stdout)
    fmt = payload.get("format") or {}
    try:
        duration = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    video = next((item for item in payload.get("streams", []) if item.get("codec_type") == "video"), {})
    audio = [item for item in payload.get("streams", []) if item.get("codec_type") == "audio"]
    subtitles = [item for item in payload.get("streams", []) if item.get("codec_type") == "subtitle"]
    subtitle_codecs = tuple(
        item.get("codec_name") if isinstance(item.get("codec_name"), str) else None
        for item in subtitles
    )
    audio_bitrate = 0
    for item in audio:
        try:
            audio_bitrate += int(item.get("bit_rate") or 0)
        except (TypeError, ValueError):
            continue
    color = {key: video.get(key) for key in ("color_primaries", "color_transfer", "color_space", "color_range")}
    return _MediaProbe(
        duration=duration,
        size_bytes=path.stat().st_size,
        pixel_format=str(video.get("pix_fmt") or "yuv420p"),
        audio_streams=len(audio),
        audio_bitrate=audio_bitrate,
        color={key: value if isinstance(value, str) and value not in {"unknown", "N/A", "reserved"} else None for key, value in color.items()},
        subtitle_codecs=subtitle_codecs,
        audio_codecs=tuple(
            item.get("codec_name") if isinstance(item.get("codec_name"), str) else None
            for item in audio
        ),
        subtitle_stream_indexes=tuple(
            int(item["index"]) for item in subtitles if isinstance(item.get("index"), int)
        ),
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
    )


def _quality_args(encoder: str, quality: int) -> list[str]:
    if encoder.endswith("_nvenc"):
        return ["-rc", "vbr", "-b:v", "0", "-cq", str(quality)]
    if encoder == "libkvazaar":
        return ["-kvazaar-params", f"qp={min(51, max(0, int(quality)))}"]
    if encoder in {"libopenh264", "h264_mf"}:
        # LGPL OpenH264 and Windows Media Foundation expose bitrate control,
        # not x264-style CRF. Map the quality slider to a predictable local
        # bitrate while preserving monotonic search behavior.
        bitrate = max(250_000, int(4_000_000 * (2.0 ** ((24 - int(quality)) / 6.0))))
        return ["-b:v", str(bitrate)]
    return ["-crf", str(quality)]


def _quality_parameter_max(plan: ResolvedConvertPlan) -> int:
    return 51 if plan.codec in {"h264", "hevc"} else 55


def _window_starts(duration: float) -> tuple[tuple[float, float], ...]:
    if duration <= 0:
        raise ConvertExecutionError("The source has no measurable duration.")
    length = min(4.0, duration)
    if duration < 15.0:
        return ((max(0.0, (duration - length) / 2.0), length),)
    starts = [duration * point - length / 2.0 for point in (0.15, 0.5, 0.85)]
    return tuple((min(max(0.0, start), duration - length), length) for start in starts)


def _extract_window(
    source_path: Path,
    destination: Path,
    start: float,
    duration: float,
    pixel_format: str,
    *,
    cancel_check: Callable[[], bool] | None = None,
) -> None:
    _run_command(
        [
            _tool("ffmpeg"),
            "-hide_banner",
            "-nostdin",
            "-y",
            "-ss",
            f"{start:.6f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.6f}",
            "-map",
            "0:v:0",
            "-an",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-pix_fmt",
            pixel_format,
            "-f",
            "matroska",
            str(destination),
        ],
        cancel_check=cancel_check,
        duration_seconds=duration,
    )


def _encode_probe(
    source_path: Path,
    destination: Path,
    plan: ResolvedConvertPlan,
    quality: int,
    start: float,
    duration: float,
    *,
    cancel_check: Callable[[], bool] | None = None,
    source_width: int = 0,
    source_height: int = 0,
) -> None:
    active_plan = plan
    available_encoders = _available_encoders()
    if (
        plan.encoder == "libx264"
        and plan.encoder not in available_encoders
        and "libopenh264" in available_encoders
    ):
        # A caller may hand quality search a plan made against a different
        # FFmpeg build. Keep this compatibility path aligned with the active
        # LGPL runtime and use OpenH264's supported bitrate control.
        active_plan = replace(plan, encoder="libopenh264", video_args=())
    _run_command(
        [
            _tool("ffmpeg"),
            "-hide_banner",
            "-nostdin",
            "-y",
            "-ss",
            f"{start:.6f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.6f}",
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            _pad_subsampled_odd_dimensions(active_plan.filter_chain, active_plan.pixel_format, source_width, source_height),
            "-fps_mode",
            "passthrough",
            "-c:v",
            active_plan.encoder,
            "-pix_fmt",
            active_plan.pixel_format,
            *active_plan.video_args,
            *_quality_args(active_plan.encoder, quality),
            "-f",
            "matroska",
            str(destination),
        ],
        cancel_check=cancel_check,
        duration_seconds=duration,
    )


def _parse_vmaf(text: str) -> float | None:
    matches = re.findall(r"VMAF score:\s*(-?\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    return float(matches[-1]) if matches else None


def _parse_xpsnr(text: str) -> float | None:
    patterns = (
        r"XPSNR[^\r\n]*?overall\s*[:=]\s*(-?\d+(?:\.\d+)?)",
        r"XPSNR[^\r\n]*?y\s*[:=]\s*(-?\d+(?:\.\d+)?)",
    )
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return float(matches[-1])
    return None


def _measure_quality(
    distorted_path: Path,
    reference_path: Path,
    available_filters: set[str],
    *,
    cancel_check: Callable[[], bool] | None = None,
    pad_reference: bool = False,
) -> tuple[float | None, float | None]:
    metrics: list[float | None] = [None, None]
    reference_filter = "setpts=PTS-STARTPTS"
    if pad_reference:
        reference_filter += ",pad=ceil(iw/2)*2:ceil(ih/2)*2"
    for index, (name, filter_name) in enumerate((("vmaf", "libvmaf"), ("xpsnr", "xpsnr"))):
        if filter_name not in available_filters:
            continue
        result: subprocess.CompletedProcess[str] | None = None
        try:
            result = _run_command(
                [
                    _tool("ffmpeg"),
                    "-hide_banner",
                    "-nostdin",
                    "-v",
                    "info",
                    "-i",
                    str(distorted_path),
                    "-i",
                    str(reference_path),
                    "-filter_complex",
                    f"[0:v:0]setpts=PTS-STARTPTS[d];[1:v:0]{reference_filter}[r];[d][r]{filter_name}"
                    + ("=n_threads=2" if filter_name == "libvmaf" else ""),
                    "-f",
                    "null",
                    "-",
                ],
                cancel_check=cancel_check,
            )
        except ConversionCancelled:
            raise
        except ConvertExecutionError:
            if name == "vmaf":
                continue
            raise
        combined = result.stderr + "\n" + result.stdout
        metrics[index] = _parse_vmaf(combined) if name == "vmaf" else _parse_xpsnr(combined)
    if metrics == [None, None]:
        raise ConvertExecutionError("Neither libvmaf nor xpsnr produced a measurable quality score.")
    return metrics[0], metrics[1]


def _predict_size(
    source: _MediaProbe,
    encoded_paths: list[Path],
    windows: tuple[tuple[float, float], ...],
    settings: ConvertSettings,
) -> int:
    sampled_seconds = sum(duration for _start, duration in windows)
    sampled_video_bytes = sum(path.stat().st_size for path in encoded_paths)
    video_bytes = sampled_video_bytes / sampled_seconds * source.duration
    if source.audio_streams:
        if settings.audio_mode == "aac_192k":
            audio_bitrate = 192_000 * source.audio_streams
        elif settings.audio_mode == "opus_128k":
            audio_bitrate = 128_000 * source.audio_streams
        else:
            audio_bitrate = source.audio_bitrate or 128_000 * source.audio_streams
        audio_bytes = audio_bitrate * source.duration / 8
    else:
        audio_bytes = 0.0
    return max(1, math.ceil((video_bytes + audio_bytes) * 1.02))


def search_optimal_crf(
    source_path: Path,
    settings: ConvertSettings,
    *,
    container: str = "mp4",
    workdir: Path,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    plan_override: ResolvedConvertPlan | None = None,
) -> SampleSearchResult:
    """Probe representative real clips and bisect CRF/CQ against quality or target size."""
    source_path = Path(source_path)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    encoders = _available_encoders()
    filters = _available_filters()
    plan = plan_override or resolve_convert_plan(settings, available_encoders=encoders, available_filters=filters, container=container)
    source = _probe(source_path, cancel_check=cancel_check)
    windows = _window_starts(source.duration)

    with tempfile.TemporaryDirectory(prefix="nirmal-convert-search-", dir=workdir) as temporary:
        probe_root = Path(temporary)
        references: list[Path] = []
        for index, (start, duration) in enumerate(windows):
            reference = probe_root / f"reference-{index}.mkv"
            _extract_window(source_path, reference, start, duration, source.pixel_format, cancel_check=cancel_check)
            references.append(reference)

        results: dict[int, tuple[int, float | None, float | None, str]] = {}
        evaluation_scores: dict[int, float] = {}

        def evaluate(parameter: int) -> float:
            if parameter in evaluation_scores:
                return evaluation_scores[parameter]
            encoded: list[Path] = []
            vmaf_scores: list[float] = []
            xpsnr_scores: list[float] = []
            for index, ((start, duration), reference) in enumerate(zip(windows, references)):
                probe = probe_root / f"probe-{parameter}-{index}.mkv"
                _encode_probe(
                    source_path, probe, plan, parameter, start, duration,
                    cancel_check=cancel_check, source_width=source.width, source_height=source.height,
                )
                encoded.append(probe)
                vmaf, xpsnr = _measure_quality(
                    probe,
                    reference,
                    filters,
                    cancel_check=cancel_check,
                    pad_reference=_needs_even_dimension_padding(
                        plan.pixel_format, source.width, source.height
                    ),
                )
                if vmaf is not None:
                    vmaf_scores.append(vmaf)
                if xpsnr is not None:
                    xpsnr_scores.append(xpsnr)
                if progress_callback is not None:
                    progress_callback({"operation": "sample_probe", "chosen_crf": parameter, "sample": index + 1, "samples": len(windows)})
            predicted = _predict_size(source, encoded, windows, settings)
            estimated_vmaf = sum(vmaf_scores) / len(vmaf_scores) if vmaf_scores else None
            estimated_xpsnr = sum(xpsnr_scores) / len(xpsnr_scores) if xpsnr_scores else None
            metric = "vmaf" if estimated_vmaf is not None else "xpsnr"
            results[parameter] = (predicted, estimated_vmaf, estimated_xpsnr, metric)
            if plan.rate_mode == "target_size":
                score = float(predicted)
            elif estimated_vmaf is not None:
                score = estimated_vmaf
            elif estimated_xpsnr is not None:
                score = estimated_xpsnr
            else:
                score = -math.inf
            evaluation_scores[parameter] = score
            return score

        if plan.rate_mode == "target_size":
            target_bytes = (
                math.ceil(plan.target_size_mb * 1024 * 1024)
                if plan.target_size_mb is not None
                else math.ceil(source.size_bytes * (plan.target_size_percent or 20.0) / 100.0)
            )
            chosen, _score = bisect_quality_parameter(8, _quality_parameter_max(plan), evaluate, float(target_bytes), tolerance=max(1024, target_bytes * 0.02), max_steps=6)
        else:
            target_bytes = None
            evaluate(8)
            measured_metric = results[8][3]
            target_score = (
                plan.target_vmaf
                if measured_metric == "vmaf"
                else (getattr(plan, "target_xpsnr", None) or 35.0)
            )
            chosen, _score = bisect_quality_parameter(8, _quality_parameter_max(plan), evaluate, target_score, tolerance=0.4, max_steps=6)
        if chosen not in results:
            evaluate(chosen)
        predicted, estimated_vmaf, estimated_xpsnr, metric = results[chosen]
        floor_warning = estimated_vmaf is not None and estimated_vmaf < settings.min_vmaf_floor
        return SampleSearchResult(
            chosen_crf=chosen,
            predicted_bytes=predicted,
            predicted_ratio=source.size_bytes / predicted if predicted else 0.0,
            estimated_vmaf=estimated_vmaf,
            estimated_xpsnr=estimated_xpsnr,
            quality_metric=metric,
            vmaf_floor_warning=floor_warning,
            probes=len(results),
            target_bytes=target_bytes,
        )


def _decode_verify(path: Path, *, cancel_check: Callable[[], bool] | None = None) -> None:
    _run_command(
        [_tool("ffmpeg"), "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-map", "0:a?", "-f", "null", "-"],
        cancel_check=cancel_check,
    )


def _color_params_for_policy(source: _MediaProbe, color_policy: str) -> dict[str, str | None]:
    if color_policy == "preserve_source":
        return dict(source.color)
    source_space = (source.color.get("color_space") or "").casefold()
    source_transfer = (source.color.get("color_transfer") or "").casefold()
    if source_space in {"bt2020nc", "bt2020ncl", "bt2020c"} and source_transfer in {
        "smpte2084",
        "pq",
        "arib-std-b67",
        "hlg",
    }:
        # No tonemapping/colorspace transform runs here, so retain source HDR tags.
        return dict(source.color)
    return {
        "color_primaries": "bt709",
        "color_transfer": "bt709",
        "color_space": "bt709",
        "color_range": "tv",
    }


def _without_nvenc_uhq_options(plan: ResolvedConvertPlan) -> ResolvedConvertPlan:
    args = list(plan.video_args)
    filtered: list[str] = []
    index = 0
    while index < len(args):
        option = args[index]
        value = args[index + 1] if index + 1 < len(args) else None
        if (option == "-tune" and value == "uhq") or (option == "-b_ref_mode" and value == "middle"):
            index += 2
            continue
        filtered.append(option)
        index += 1
    return replace(plan, video_args=tuple(filtered))


def _audio_args_for_container(plan: ResolvedConvertPlan, source: _MediaProbe, container: str) -> tuple[str, ...]:
    if container == "mp4" and plan.audio_args == ("-c:a", "copy"):
        mp4_copy_codecs = {"aac", "mp3", "ac3", "eac3", "alac"}
        codecs = tuple(codec.casefold() if codec else None for codec in source.audio_codecs)
        if source.audio_streams and (
            len(codecs) != source.audio_streams
            or any(codec not in mp4_copy_codecs for codec in codecs)
        ):
            return ("-c:a", "aac", "-b:a", "192k")
    return plan.audio_args


def _run_binary_command(command: list[str], *, timeout_seconds: float) -> bytes:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        _terminate_process_tree(process)
        process.communicate()
        raise ConvertExecutionError("FFmpeg exceeded its binary command timeout.") from exc
    if process.returncode:
        detail = (stderr or b"").decode("utf-8", errors="replace").strip()
        raise ConvertExecutionError(
            f"FFmpeg exited with code {process.returncode}: {detail[-1600:]}"
        )
    return stdout or b""


def _subtitle_map_args(source: _MediaProbe, container: str) -> list[str]:
    if not source.subtitle_codecs:
        return []
    if container == "mp4":
        supported = {"subrip", "srt", "webvtt", "mov_text"}
        selected = [
            index
            for index, codec in zip(source.subtitle_stream_indexes, source.subtitle_codecs)
            if codec is not None and codec.casefold() in supported
        ]
        return [item for stream_index in selected for item in ("-map", f"0:{stream_index}")] + (
            ["-c:s", "mov_text"] if selected else []
        )
    if not source.subtitle_streams_supported_by(container):
        return []
    selected = list(source.subtitle_stream_indexes)
    return [item for stream_index in selected for item in ("-map", f"0:{stream_index}")] + (
        ["-c:s", "copy"] if selected else []
    )


def _video_args_with_color(plan: ResolvedConvertPlan, color_params: dict[str, str | None]) -> list[str]:
    args = list(plan.video_args)
    if plan.encoder != "libx265":
        return args
    x265_extra: list[str] = []
    if color_params.get("color_primaries"):
        x265_extra.append(f"colorprim={color_params['color_primaries']}")
    if color_params.get("color_transfer"):
        x265_extra.append(f"transfer={color_params['color_transfer']}")
    if color_params.get("color_space"):
        x265_extra.append(f"colormatrix={color_params['color_space']}")
    if color_params.get("color_range") in {"tv", "pc"}:
        x265_extra.append("range=" + ("limited" if color_params["color_range"] == "tv" else "full"))
    if not x265_extra:
        return args
    if "-x265-params" in args:
        idx = args.index("-x265-params") + 1
        args[idx] = args[idx] + ":" + ":".join(x265_extra)
    else:
        args += ["-x265-params", ":".join(x265_extra)]
    return args


def run_convert_encode(
    source_path: Path,
    output_path: Path,
    settings: ConvertSettings,
    *,
    container: str,
    color_policy: str,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    workdir: Path,
) -> ConvertOutcome:
    """Encode and validate a complete local conversion candidate."""
    source_path, output_path, workdir = Path(source_path), Path(output_path), Path(workdir)
    container = output_path.suffix.casefold().lstrip(".") if container == "auto" else container
    if container not in {"mp4", "mkv"}:
        raise ValueError("Conversion output must use an MP4 or MKV container.")
    workdir.mkdir(parents=True, exist_ok=True)
    encoders = _available_encoders()
    filters = _available_filters()
    plan = resolve_convert_plan(settings, available_encoders=encoders, available_filters=filters, container=container)
    source = _probe(source_path, cancel_check=cancel_check)
    if not math.isfinite(source.duration) or source.duration <= 0:
        raise ConvertExecutionError("The source has no measurable duration.")
    if (
        color_policy == "preserve_source"
        and _pixel_bit_depth(source.pixel_format) >= 10
        and plan.bit_depth < 10
        and plan.encoder != "libkvazaar"
    ):
        raise ValueError("preserve_source requires a 10-bit output for a 10-bit source.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.partial.{uuid.uuid4().hex}.",
        suffix=output_path.suffix,
        dir=output_path.parent,
    )
    os.close(fd)
    partial_path = Path(temporary_name)
    partial_path.unlink(missing_ok=True)
    try:
        active_plan = plan
        active_settings = settings
        try:
            outcome = _execute_convert_encode(
                source_path=source_path, output_path=partial_path, settings=settings, plan=active_plan,
                source=source, container=container, color_policy=color_policy, filters=filters,
                cancel_check=cancel_check, progress_callback=progress_callback, workdir=workdir,
            )
        except ConversionCancelled:
            raise
        except ConvertExecutionError as first_error:
            error = first_error
            if plan.encoder.endswith("_nvenc") and _is_nvenc_unsupported_error(error):
                simplified = _without_nvenc_uhq_options(plan)
                if simplified.video_args != plan.video_args:
                    try:
                        active_plan = simplified
                        outcome = _execute_convert_encode(
                            source_path=source_path, output_path=partial_path, settings=settings, plan=active_plan,
                            source=source, container=container, color_policy=color_policy, filters=filters,
                            cancel_check=cancel_check, progress_callback=progress_callback, workdir=workdir,
                        )
                    except ConversionCancelled:
                        raise
                    except ConvertExecutionError as retry_error:
                        error = retry_error
                    else:
                        os.replace(partial_path, output_path)
                        return replace(outcome, output_path=output_path)
                if settings.encoder_preference == "auto" and _is_nvenc_unsupported_error(error):
                    active_settings = settings.model_copy(update={"encoder_preference": "cpu"})
                    active_plan = resolve_convert_plan(
                        active_settings, available_encoders=encoders, available_filters=filters, container=container
                    )
                    outcome = _execute_convert_encode(
                        source_path=source_path, output_path=partial_path, settings=active_settings, plan=active_plan,
                        source=source, container=container, color_policy=color_policy, filters=filters,
                        cancel_check=cancel_check, progress_callback=progress_callback, workdir=workdir,
                    )
                else:
                    raise error
            else:
                raise
        os.replace(partial_path, output_path)
        return replace(outcome, output_path=output_path)
    finally:
        with contextlib.suppress(OSError):
            partial_path.unlink(missing_ok=True)


def _execute_convert_encode(
    *,
    source_path: Path,
    output_path: Path,
    settings: ConvertSettings,
    plan: ResolvedConvertPlan,
    source: _MediaProbe,
    container: str,
    color_policy: str,
    filters: set[str],
    cancel_check: Callable[[], bool] | None,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    workdir: Path,
) -> ConvertOutcome:
    if not math.isfinite(source.duration) or source.duration <= 0:
        raise ConvertExecutionError("The source has no measurable duration.")
    sample: SampleSearchResult | None = None
    quality = min(settings.crf, _quality_parameter_max(plan)) if plan.rate_mode == "crf" and settings.crf is not None else None
    if plan.rate_mode != "crf":
        sample = search_optimal_crf(
            source_path,
            settings,
            container=container,
            workdir=workdir,
            cancel_check=cancel_check,
            progress_callback=progress_callback,
            plan_override=plan,
        )
        quality = sample.chosen_crf
    if quality is None:
        raise ValueError("A conversion CRF/CQ value could not be resolved.")

    color_params = _color_params_for_policy(source, color_policy)
    filter_chain = build_filter_chain(
        settings.model_copy(update={"bit_depth": plan.bit_depth}),
        pixel_format=plan.pixel_format,
        available_filters=filters,
        color_params=color_params,
    )
    filter_chain = _pad_subsampled_odd_dimensions(filter_chain, plan.pixel_format, source.width, source.height)
    video_args = _video_args_with_color(plan, color_params)
    audio_args = _audio_args_for_container(plan, source, container)
    subtitle_args = _subtitle_map_args(source, container)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        _tool("ffmpeg"),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-xerror",
        "-progress",
        "pipe:1",
        "-nostats",
        "-copyts",
        "-i",
        str(source_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        *subtitle_args,
        "-vf",
        filter_chain,
        "-fps_mode",
        "passthrough",
        "-c:v",
        plan.encoder,
        "-pix_fmt",
        plan.pixel_format,
        *video_args,
        *_quality_args(plan.encoder, quality),
        *audio_args,
        *plan.mux_args,
    ]
    for key, option in (("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc"), ("color_space", "-colorspace"), ("color_range", "-color_range")):
        if color_params.get(key):
            command += [option, str(color_params[key])]
    command += ["-f", "matroska" if container == "mkv" else "mp4", str(output_path)]
    try:
        _run_command(
            command,
            cancel_check=cancel_check,
            progress_callback=progress_callback,
            duration_seconds=source.duration,
        )
        if not output_path.is_file() or output_path.stat().st_size <= 0:
            raise ConvertExecutionError("FFmpeg produced no output file.")
        _decode_verify(output_path, cancel_check=cancel_check)
        faststart_verified = check_mp4_faststart(output_path) if container == "mp4" else True
        if container == "mp4" and settings.faststart and not faststart_verified:
            raise ConvertExecutionError("The MP4 moov atom does not precede mdat.")

        measured_vmaf = measured_xpsnr = None
        quality_metric = sample.quality_metric if sample else None
        if sample is not None:
            measured_vmaf, measured_xpsnr = _measure_quality(
                output_path,
                source_path,
                filters,
                cancel_check=cancel_check,
                pad_reference=_needs_even_dimension_padding(
                    plan.pixel_format, source.width, source.height
                ),
            )
    except Exception:
        with contextlib.suppress(OSError):
            output_path.unlink(missing_ok=True)
        raise

    output_bytes = output_path.stat().st_size
    estimated_bytes = sample.predicted_bytes if sample else output_bytes
    estimated_ratio = sample.predicted_ratio if sample else source.size_bytes / max(1, output_bytes)
    effective_vmaf = measured_vmaf if measured_vmaf is not None else (sample.estimated_vmaf if sample else None)
    vmaf_floor_warning = bool(
        (sample.vmaf_floor_warning if sample else False)
        or (effective_vmaf is not None and effective_vmaf < settings.min_vmaf_floor)
    )
    return ConvertOutcome(
        output_path=output_path,
        encoder=plan.encoder,
        codec=plan.codec,
        bit_depth=plan.bit_depth,
        output_bytes=output_bytes,
        duration_seconds=source.duration,
        chosen_crf=int(quality),
        estimated_bytes=estimated_bytes,
        estimated_ratio=estimated_ratio,
        estimated_vmaf=sample.estimated_vmaf if sample else None,
        estimated_xpsnr=sample.estimated_xpsnr if sample else None,
        measured_vmaf=measured_vmaf,
        measured_xpsnr=measured_xpsnr,
        quality_metric=quality_metric,
        vmaf_floor_warning=vmaf_floor_warning,
        faststart_verified=faststart_verified,
    )


def _pixel_bit_depth(pixel_format: str) -> int:
    if re.search(r"(?:p0?16(?:le|be)?|(?:yuv|gbr)\d+p16(?:le|be)?|gray16(?:le|be)?|rgb48(?:le|be)?|rgba64(?:le|be)?)$", pixel_format):
        return 16
    if re.search(r"(?:p0?12(?:le|be)?|(?:yuv|gbr)\d+p12(?:le|be)?|gray12(?:le|be)?)$", pixel_format):
        return 12
    if re.search(r"(?:p0?10(?:le|be)?|(?:yuv|gbr)\d+p10(?:le|be)?|gray10(?:le|be)?)$", pixel_format):
        return 10
    return 8


def _frame_timestamps(source_path: Path) -> list[float]:
    result = _run_command(
        [
            _tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(source_path),
        ]
    )
    frames = json.loads(result.stdout).get("frames", [])
    return [float(item["best_effort_timestamp_time"]) for item in frames if item.get("best_effort_timestamp_time") not in {None, "N/A"}]


def _preview_quality_estimate(
    settings: ConvertSettings,
    plan: ResolvedConvertPlan,
    source: _MediaProbe,
) -> int:
    """Choose a quick preview quality without running the full conversion search."""
    if settings.crf is not None:
        return min(max(8, int(settings.crf)), _quality_parameter_max(plan))
    base = {"h264": 24, "hevc": 26, "av1": 32}[plan.codec]
    if plan.rate_mode == "target_vmaf":
        target = float(plan.target_vmaf)
        quality = round(49.0 - 0.30 * target)
    elif plan.rate_mode == "target_size":
        if plan.target_size_mb is not None:
            target_bytes = max(1, math.ceil(plan.target_size_mb * 1024 * 1024))
        else:
            percent = float(plan.target_size_percent or 20.0)
            target_bytes = max(1, math.ceil(source.size_bytes * percent / 100.0))
        ratio = max(0.02, min(4.0, target_bytes / max(1, source.size_bytes)))
        quality = round(base + 6.0 * math.log2(1.0 / ratio))
    else:
        quality = base
    return min(max(8, int(quality)), _quality_parameter_max(plan))


def preview_convert_frame(
    source_path: Path,
    frame_index: int,
    settings: ConvertSettings,
    *,
    workdir: Path,
) -> dict[str, Any]:
    """Encode a short GOP window and return the exact selected frame as PNG."""
    source_path, workdir = Path(source_path), Path(workdir)
    source = _probe(source_path)
    if not math.isfinite(source.duration) or source.duration <= 0:
        raise ConvertExecutionError("The source has no measurable duration.")
    timestamps = _frame_timestamps(source_path)
    if frame_index < 0 or frame_index >= len(timestamps):
        raise ValueError("frame_index is outside the source video.")
    workdir.mkdir(parents=True, exist_ok=True)
    filters = _available_filters()
    container = "mkv" if settings.audio_mode == "opus_128k" else "mp4"
    encoders = _available_encoders()
    plan = resolve_convert_plan(settings, available_encoders=encoders, available_filters=filters, container=container)
    if plan.rate_mode == "crf":
        chosen = min(settings.crf, _quality_parameter_max(plan)) if settings.crf is not None else None
        sample = None
    else:
        sample = None
        chosen = _preview_quality_estimate(settings, plan, source)
    if chosen is None:
        raise ValueError("A preview quality value could not be resolved.")
    radius = max(1, int(round(len(timestamps) / max(source.duration, 1.0) * 0.25)))
    first = max(0, frame_index - radius)
    last = min(len(timestamps) - 1, frame_index + radius)
    with tempfile.TemporaryDirectory(prefix="nirmal-convert-preview-", dir=workdir) as temporary:
        root = Path(temporary)
        reference = root / "reference.mkv"
        encoded = root / "encoded.mkv"
        trim = f"trim=start_frame={first}:end_frame={last + 1},setpts=PTS-STARTPTS"
        _run_command(
            [
                _tool("ffmpeg"),
                "-hide_banner",
                "-nostdin",
                "-y",
                "-i",
                str(source_path),
                "-vf",
                trim,
                "-an",
                "-c:v",
                "ffv1",
                "-level",
                "3",
                "-pix_fmt",
                source.pixel_format,
                "-f",
                "matroska",
                str(reference),
            ]
        )
        def encode_preview(candidate: ResolvedConvertPlan) -> None:
            _run_command(
                [
                    _tool("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-i", str(reference),
                    "-vf", _pad_subsampled_odd_dimensions(candidate.filter_chain, candidate.pixel_format, source.width, source.height),
                    "-an", "-fps_mode", "passthrough", "-g", str(max(1, last - first + 1)),
                    "-c:v", candidate.encoder, "-pix_fmt", candidate.pixel_format,
                    *candidate.video_args, *_quality_args(candidate.encoder, int(chosen)),
                    "-f", "matroska", str(encoded),
                ]
            )

        active_plan = plan
        try:
            encode_preview(active_plan)
        except ConvertExecutionError as first_error:
            error = first_error
            if plan.encoder.endswith("_nvenc") and _is_nvenc_unsupported_error(error):
                simplified = _without_nvenc_uhq_options(plan)
                if simplified.video_args != plan.video_args:
                    try:
                        encode_preview(simplified)
                        active_plan = simplified
                    except ConvertExecutionError as retry_error:
                        error = retry_error
                if active_plan is plan and settings.encoder_preference == "auto" and _is_nvenc_unsupported_error(error):
                    cpu_settings = settings.model_copy(update={"encoder_preference": "cpu"})
                    cpu_plan = resolve_convert_plan(
                        cpu_settings,
                        available_encoders=_available_encoders(),
                        available_filters=filters,
                        container=container,
                    )
                    encode_preview(cpu_plan)
                    active_plan = cpu_plan
                elif active_plan is plan:
                    raise error
            else:
                raise
        local_frame = frame_index - first
        png = _run_binary_command(
            [
                _tool("ffmpeg"),
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(encoded),
                "-vf",
                f"select=eq(n\\,{local_frame})",
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "pipe:1",
            ],
            timeout_seconds=120,
        )
        measured_vmaf, measured_xpsnr = _measure_quality(
            encoded,
            reference,
            filters,
            pad_reference=_needs_even_dimension_padding(
                active_plan.pixel_format, source.width, source.height
            ),
        )
        sampled_seconds = max(0.1, timestamps[last] - timestamps[first] + 1 / max(1.0, len(timestamps) / source.duration))
        estimated_bytes = sample.predicted_bytes if sample else _predict_size(source, [encoded], ((0.0, sampled_seconds),), settings)
        estimated_ratio = sample.predicted_ratio if sample else source.size_bytes / estimated_bytes
        estimated_vmaf = sample.estimated_vmaf if sample and sample.estimated_vmaf is not None else measured_vmaf
        estimated_xpsnr = sample.estimated_xpsnr if sample and sample.estimated_xpsnr is not None else measured_xpsnr
        vmaf_floor_warning = bool(
            (sample.vmaf_floor_warning if sample else False)
            or (estimated_vmaf is not None and estimated_vmaf < settings.min_vmaf_floor)
        )
        return {
            "png_bytes": png,
            "estimated_bytes": estimated_bytes,
            "estimated_ratio": estimated_ratio,
            "estimated_vmaf": estimated_vmaf,
            "estimated_xpsnr": estimated_xpsnr,
            "chosen_crf": int(chosen),
            "encoder": active_plan.encoder,
            "vmaf_floor_warning": vmaf_floor_warning,
        }


def check_mp4_faststart(path: Path) -> bool:
    """Return true only when a valid top-level moov atom precedes the first mdat."""
    try:
        size = Path(path).stat().st_size
        with Path(path).open("rb") as stream:
            offset = 0
            moov_offset: int | None = None
            mdat_offset: int | None = None
            while offset < size:
                stream.seek(offset)
                header = stream.read(8)
                if len(header) != 8:
                    return False
                box_size = int.from_bytes(header[:4], "big")
                box_type = header[4:8]
                header_size = 8
                if box_size == 1:
                    extended = stream.read(8)
                    if len(extended) != 8:
                        return False
                    box_size = int.from_bytes(extended, "big")
                    header_size = 16
                elif box_size == 0:
                    box_size = size - offset
                if box_size < header_size or offset + box_size > size:
                    return False
                if box_type == b"moov" and moov_offset is None:
                    moov_offset = offset
                elif box_type == b"mdat":
                    mdat_offset = offset
                    return moov_offset is not None and moov_offset < mdat_offset
                offset += box_size
            return False
    except OSError:
        return False
