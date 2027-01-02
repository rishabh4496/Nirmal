"""GPU-aware video decoding and encoding primitives.

The optional NVIDIA and PyTorch imports stay inside the paths that need them so
the CPU-only service can still import its media adapters. Every frame reports the
backend that actually produced it; callers can therefore surface a fallback
instead of assuming CUDA was used.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal


class GpuVideoIOError(RuntimeError):
    """Media I/O failed or the selected hardware backend is unavailable."""


class NvencUnsupportedError(GpuVideoIOError):
    """The selected GPU does not support the requested NVENC codec/profile."""


@dataclass(frozen=True, slots=True)
class VideoColorMetadata:
    primaries: str | None = None
    transfer: str | None = None
    matrix: str | None = None
    range: str | None = None
    chroma_location: str | None = None


@dataclass(frozen=True, slots=True)
class VideoStreamMetadata:
    path: str
    stream_index: int
    stream_ordinal: int
    width: int
    height: int
    codec_name: str | None
    profile: str | None
    level: int | None
    pixel_format: str | None
    bit_depth: int
    time_base: Fraction
    frame_rate: Fraction | None
    sample_aspect_ratio: str | None
    frame_count: int | None
    color: VideoColorMetadata


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """One presentation-order RGB frame and its source timestamps."""

    index: int
    pixels: Any
    pts: int | None
    dts: int | None
    duration: int | None
    time_base: Fraction
    color: VideoColorMetadata
    io_backend: str


@dataclass(frozen=True, slots=True)
class EncodedVideoPacket:
    data: bytes
    pts: int | None
    dts: int | None
    duration: int | None
    time_base: Fraction
    io_backend: str


def _fraction(value: object) -> Fraction | None:
    if not isinstance(value, str) or "/" not in value:
        return None
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None
    return result if result.denominator else None


def _optional_int(value: object) -> int | None:
    if value is None or value == "N/A":
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def parse_stream_metadata(
    path: str | Path,
    streams: Sequence[Mapping[str, Any]],
    *,
    stream_index: int | None = None,
) -> VideoStreamMetadata:
    """Parse one ffprobe stream without changing timestamp or color values."""
    video = [item for item in streams if item.get("codec_type") == "video"]
    if stream_index is not None:
        selected = next((item for item in video if _optional_int(item.get("index")) == stream_index), None)
        if selected is None:
            raise GpuVideoIOError(f"Video stream index {stream_index} was not found")
    elif video:
        selected = video[0]
    else:
        raise GpuVideoIOError("Input has no video stream")

    raw_index = _optional_int(selected.get("index"))
    width = _optional_int(selected.get("width")) or 0
    height = _optional_int(selected.get("height")) or 0
    tb = _fraction(selected.get("time_base"))
    if width <= 0 or height <= 0 or raw_index is None or tb is None:
        raise GpuVideoIOError("Video stream has invalid dimensions, index, or time base")
    rate = _fraction(selected.get("avg_frame_rate")) or _fraction(selected.get("r_frame_rate"))
    pix_fmt = selected.get("pix_fmt") if isinstance(selected.get("pix_fmt"), str) else None
    bit_depth = _optional_int(selected.get("bits_per_raw_sample")) or 0
    if bit_depth <= 0 and pix_fmt:
        import re

        if pix_fmt.casefold() in {"p010le", "p010be", "p210le", "p210be", "nv20le"}:
            bit_depth = 10
        elif pix_fmt.casefold() in {"p016le", "p016be", "p216le", "p216be"}:
            bit_depth = 16
        else:
            match = re.search(
                r"yuv\d*p(10|12|14|16)|(?:gbrp|gbrap|p|rgb|bgr|gray)(10|12|14|16)",
                pix_fmt.casefold(),
            )
            if pix_fmt.casefold() in {"rgb48le", "rgb48be", "bgr48le", "bgr48be"}:
                bit_depth = 16
            else:
                bit_depth = int(next(value for value in match.groups() if value)) if match else 8
    color = VideoColorMetadata(
        primaries=_string_or_none(selected.get("color_primaries")),
        transfer=_string_or_none(selected.get("color_transfer")),
        matrix=_string_or_none(selected.get("color_space")),
        range=_string_or_none(selected.get("color_range")),
        chroma_location=_string_or_none(selected.get("chroma_location")),
    )
    return VideoStreamMetadata(
        path=str(Path(path).resolve()),
        stream_index=raw_index,
        stream_ordinal=video.index(selected),
        width=width,
        height=height,
        codec_name=_string_or_none(selected.get("codec_name")),
        profile=_string_or_none(selected.get("profile")),
        level=_optional_int(selected.get("level")),
        pixel_format=pix_fmt,
        bit_depth=bit_depth,
        time_base=tb,
        frame_rate=rate,
        sample_aspect_ratio=_string_or_none(selected.get("sample_aspect_ratio")),
        frame_count=_optional_int(selected.get("nb_frames")),
        color=color,
    )


def _string_or_none(value: object) -> str | None:
    if not isinstance(value, str) or value in {"", "unknown", "unspecified", "N/A"}:
        return None
    return value


def _tool(name: str, explicit: str | Path | None = None) -> str:
    if explicit is not None:
        path = str(explicit)
        if not Path(path).is_file():
            raise GpuVideoIOError(f"Configured {name} executable does not exist: {path}")
        return path
    from nirmal.core.media_tools import resolve_media_tool

    found = resolve_media_tool(name) if name in {"ffmpeg", "ffprobe"} else None
    if not found:
        found = shutil.which(name)
    if found:
        return found
    windows_path = Path("D:/ffmpeg/bin") / f"{name}.exe"
    if os.name == "nt" and windows_path.is_file():
        return str(windows_path)
    raise GpuVideoIOError(f"{name} is not available on PATH")


def probe_video_stream(
    path: str | Path,
    *,
    stream_index: int | None = None,
    ffprobe_path: str | Path | None = None,
    timeout_seconds: float = 30.0,
) -> VideoStreamMetadata:
    source = Path(path).resolve(strict=True)
    command = [
        _tool("ffprobe", ffprobe_path), "-v", "error", "-show_streams",
        "-show_entries",
        "stream=index,codec_type,codec_name,profile,level,width,height,pix_fmt,bits_per_raw_sample,time_base,avg_frame_rate,r_frame_rate,sample_aspect_ratio,nb_frames,color_primaries,color_transfer,color_space,color_range,chroma_location",
        "-of", "json", str(source),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuVideoIOError(f"ffprobe failed ({type(exc).__name__}): {exc}") from exc
    if result.returncode:
        raise GpuVideoIOError(f"ffprobe failed with exit code {result.returncode}: {result.stderr[-2048:]}")
    try:
        payload = json.loads(result.stdout)
        streams = payload.get("streams")
        if not isinstance(streams, list):
            raise ValueError("streams is missing")
        return parse_stream_metadata(source, streams, stream_index=stream_index)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise GpuVideoIOError(f"ffprobe returned invalid stream metadata: {exc}") from exc


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except (ImportError, AttributeError, RuntimeError):
        return False


def _pynv_available() -> bool:
    try:
        import PyNvVideoCodec  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


def _ffmpeg_hwaccels(ffmpeg_path: str | Path | None = None) -> frozenset[str]:
    try:
        result = subprocess.run(
            [_tool("ffmpeg", ffmpeg_path), "-hide_banner", "-hwaccels"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (GpuVideoIOError, OSError, subprocess.SubprocessError):
        return frozenset()
    lines = result.stdout.splitlines() if result.returncode == 0 else ()
    return frozenset(line.strip().casefold() for line in lines if line.strip() and "acceleration methods" not in line.casefold())


def decode_backend_candidates(
    *,
    output_device: str,
    platform_name: str | None = None,
    cuda_available: bool | None = None,
    pynv_available: bool | None = None,
    ffmpeg_hwaccels: Sequence[str] | None = None,
    allow_software_decode: bool = True,
) -> tuple[str, ...]:
    """Return backend order explicitly so selection can be shown and tested."""
    if output_device not in {"cpu", "cuda"}:
        raise ValueError("output_device must be 'cpu' or 'cuda'")
    platform_value = os.name if platform_name is None else platform_name
    cuda = _cuda_available() if cuda_available is None else bool(cuda_available)
    pynv = _pynv_available() if pynv_available is None else bool(pynv_available)
    hwaccels = {item.casefold() for item in (_ffmpeg_hwaccels() if ffmpeg_hwaccels is None else ffmpeg_hwaccels)}
    choices: list[str] = []
    if output_device == "cuda" and cuda and pynv:
        choices.append("pynvcodec")
    if output_device == "cuda" and cuda and "cuda" in hwaccels:
        choices.append("ffmpeg_cuda_pinned")
    if output_device == "cuda" and cuda and platform_value in {"nt", "win32"} and "d3d11va" in hwaccels:
        choices.append("ffmpeg_d3d11va_pinned")
    if allow_software_decode:
        choices.append("pyav_cpu_to_cuda" if output_device == "cuda" else "pyav_cpu")
    if not choices:
        raise GpuVideoIOError("No permitted video decode backend is available")
    return tuple(choices)


def _fraction_from_av(value: Any, fallback: Fraction) -> Fraction:
    try:
        return Fraction(int(value.numerator), int(value.denominator)) if value and value.denominator else fallback
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return fallback


def _to_device_pixels(np: Any, pixels: Any, *, output_device: str, device_index: int) -> Any:
    if output_device == "cpu":
        return pixels
    try:
        import torch
    except ImportError as exc:
        raise GpuVideoIOError("CUDA output was requested but PyTorch is not installed") from exc
    array = np.ascontiguousarray(pixels)
    cpu = torch.from_numpy(array)
    if torch.cuda.is_available():
        device = torch.device("cuda", device_index)
        if not cpu.is_pinned():
            cpu = cpu.pin_memory()
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            tensor = cpu.to(device=device, non_blocking=True)
            maximum = 65535.0 if tensor.dtype == torch.uint16 else 255.0
            tensor = tensor.permute(2, 0, 1).to(torch.float32).div_(maximum)
        torch.cuda.current_stream(device).wait_stream(stream)
        tensor.record_stream(torch.cuda.current_stream(device))
        return tensor
    raise GpuVideoIOError("CUDA output was requested but CUDA is unavailable")


def _iter_pyav(
    metadata: VideoStreamMetadata,
    *,
    output_device: str,
    device_index: int,
    cancel_check: Callable[[], bool] | None,
) -> Iterator[VideoFrame]:
    try:
        import av
        import numpy as np
    except ImportError as exc:
        raise GpuVideoIOError("PyAV and numpy are required for software decode") from exc
    try:
        with av.open(metadata.path, mode="r") as container:
            stream = next((item for item in container.streams if item.index == metadata.stream_index), None)
            if stream is None or stream.type != "video":
                raise GpuVideoIOError(f"Video stream {metadata.stream_index} is not available")
            for index, frame in enumerate(container.decode(stream)):
                if cancel_check is not None and cancel_check():
                    raise GpuVideoIOError("Video decode cancelled")
                pixel_format = "rgb48le" if metadata.bit_depth > 8 else "rgb24"
                rgb = frame.reformat(format=pixel_format)
                pixels = np.ascontiguousarray(rgb.to_ndarray())
                yield VideoFrame(
                    index=index,
                    pixels=_to_device_pixels(np, pixels, output_device=output_device, device_index=device_index),
                    pts=int(frame.pts) if frame.pts is not None else None,
                    dts=_optional_int(getattr(frame, "pkt_dts", None)),
                    duration=_optional_int(getattr(frame, "duration", None)),
                    time_base=_fraction_from_av(frame.time_base or stream.time_base, metadata.time_base),
                    color=metadata.color,
                    io_backend="pyav_cpu_to_cuda" if output_device == "cuda" else "pyav_cpu",
                )
    except GpuVideoIOError:
        raise
    except Exception as exc:
        raise GpuVideoIOError(f"PyAV decode failed ({type(exc).__name__}): {exc}") from exc


def _iter_pynv(
    metadata: VideoStreamMetadata,
    *,
    device_index: int,
    ffprobe_path: str | Path | None,
    cancel_check: Callable[[], bool] | None,
) -> Iterator[VideoFrame]:
    try:
        import PyNvVideoCodec as nvc
        import torch
    except (ImportError, OSError) as exc:
        raise GpuVideoIOError("PyNvVideoCodec is unavailable") from exc
    if not torch.cuda.is_available() or not 0 <= device_index < torch.cuda.device_count():
        raise GpuVideoIOError(f"CUDA device {device_index} is unavailable")
    if metadata.stream_ordinal != 0:
        raise GpuVideoIOError("PyNvVideoCodec SimpleDecoder only addresses the first video stream")
    stamps = _probe_frame_stamps(metadata, ffprobe_path)
    try:
        decoder = nvc.SimpleDecoder(
            metadata.path,
            gpu_id=device_index,
            use_device_memory=True,
            output_color_type=nvc.OutputColorType.RGB,
            need_scanned_stream_metadata=True,
        )
    except Exception as exc:
        raise GpuVideoIOError(f"PyNvVideoCodec NVDEC initialization failed ({type(exc).__name__}): {exc}") from exc
    device = torch.device("cuda", device_index)
    current_stream = torch.cuda.current_stream(device=device)
    index = 0
    batch_size = 8
    pending_gpu_work = False
    try:
        while True:
            if cancel_check is not None and cancel_check():
                raise GpuVideoIOError("PyNvVideoCodec decode cancelled")
            batch = decoder.get_batch_frames(batch_size)
            if not batch:
                break
            for decoded in batch:
                try:
                    rgb = torch.from_dlpack(decoded)
                except Exception as exc:
                    raise GpuVideoIOError(f"PyNvVideoCodec DLPack export failed: {exc}") from exc
                if rgb.device.type != "cuda" or rgb.dtype != torch.uint8 or rgb.ndim != 3:
                    raise GpuVideoIOError("PyNvVideoCodec returned an unsupported CUDA RGB surface")
                if rgb.shape[-1] == 3:
                    chw = rgb.permute(2, 0, 1)
                elif rgb.shape[0] == 3:
                    chw = rgb
                else:
                    raise GpuVideoIOError(f"PyNvVideoCodec RGB surface has unexpected shape {tuple(rgb.shape)}")
                normalized = chw.to(torch.float32).div_(255.0)
                pts_value = getattr(decoded, "timestamp", None)
                if pts_value is None:
                    get_pts = getattr(decoded, "getPTS", None)
                    pts_value = get_pts() if callable(get_pts) else None
                if index >= len(stamps):
                    raise GpuVideoIOError("PyNvVideoCodec emitted more frames than the probed PTS table")
                stamp_pts, stamp_dts, duration = stamps[index]
                if pts_value is None:
                    pts_value = stamp_pts
                if pts_value is None:
                    raise GpuVideoIOError("PyNvVideoCodec and ffprobe did not return a presentation timestamp")
                if stamp_pts is not None and int(pts_value) != stamp_pts:
                    raise GpuVideoIOError("PyNvVideoCodec PTS differs from the source ffprobe timeline")
                # The decoder batch retains its surfaces while consumer work is
                # queued. Synchronize only before that batch can be recycled.
                pending_gpu_work = True
                yield VideoFrame(
                    index=index,
                    pixels=normalized,
                    pts=int(pts_value),
                    dts=stamp_dts,
                    duration=duration,
                    time_base=metadata.time_base,
                    color=metadata.color,
                    io_backend="pynvcodec",
                )
                index += 1
            if pending_gpu_work:
                current_stream.synchronize()
                pending_gpu_work = False
        if index != len(stamps):
            raise GpuVideoIOError(f"PyNvVideoCodec emitted {index} frames but ffprobe found {len(stamps)}")
    finally:
        del decoder
        if pending_gpu_work:
            current_stream.synchronize()


def _terminate_process_tree(process: subprocess.Popen[bytes], grace_seconds: float = 2.0) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=max(1.0, grace_seconds),
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            pass
        if process.poll() is None:
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                process.terminate()
                process.wait(timeout=max(0.2, grace_seconds))
            if process.poll() is None:
                with contextlib.suppress(OSError):
                    process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            with contextlib.suppress(OSError):
                process.terminate()
        try:
            process.wait(timeout=grace_seconds)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            with contextlib.suppress(OSError):
                process.kill()
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        process.wait(timeout=2.0)


def terminate_process_tree(process: subprocess.Popen[Any], grace_seconds: float = 2.0) -> None:
    """Terminate an FFmpeg process and every Windows descendant it started."""
    _terminate_process_tree(process, grace_seconds)


@dataclass(slots=True)
class _PinnedHostSlot:
    tensor: Any
    completion: Any = None


class PinnedHostRing:
    """Bounded pinned host buffers for FFmpeg-to-CUDA asynchronous copies."""

    def __init__(self, shape: tuple[int, ...], *, dtype: Any, device: Any, slots: int = 3) -> None:
        if slots < 2:
            raise ValueError("pinned host ring must have at least two slots")
        try:
            import torch
        except ImportError as exc:
            raise GpuVideoIOError("Pinned CUDA transfers require PyTorch") from exc
        self._torch = torch
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device)
        self._slots = [_PinnedHostSlot(torch.empty(shape, dtype=dtype, pin_memory=True)) for _ in range(slots)]
        self._cursor = 0

    def next_host_buffer(self) -> tuple[int, Any]:
        slot_index = self._cursor
        self._cursor = (self._cursor + 1) % len(self._slots)
        slot = self._slots[slot_index]
        if slot.completion is not None:
            slot.completion.synchronize()
            slot.completion = None
        return slot_index, slot.tensor

    def transfer(self, slot_index: int) -> Any:
        slot = self._slots[slot_index]
        with self._torch.cuda.stream(self.stream):
            device_tensor = slot.tensor.to(device=self.device, non_blocking=True)
            maximum = 65535.0 if device_tensor.dtype == self._torch.uint16 else 255.0
            normalized = device_tensor.permute(2, 0, 1).to(self._torch.float32).div_(maximum)
            event = self._torch.cuda.Event()
            event.record(self.stream)
            slot.completion = event
        consumer_stream = self._torch.cuda.current_stream(self.device)
        consumer_stream.wait_stream(self.stream)
        normalized.record_stream(consumer_stream)
        return normalized

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.stream.synchronize()
        self._slots.clear()


class _FfmpegRawReader:
    def __init__(
        self,
        metadata: VideoStreamMetadata,
        *,
        backend: str,
        ffmpeg_path: str | Path | None,
    ) -> None:
        ffmpeg = _tool("ffmpeg", ffmpeg_path)
        hwaccel = "cuda" if backend == "ffmpeg_cuda_pinned" else "d3d11va"
        hw_output = "cuda" if hwaccel == "cuda" else "d3d11"
        surface = "p010le" if metadata.bit_depth > 8 else "nv12"
        output_fmt = "rgb48le" if metadata.bit_depth > 8 else "rgb24"
        vf = f"hwdownload,format={surface}"
        command = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-hwaccel", hwaccel, "-hwaccel_output_format", hw_output,
            "-i", metadata.path, "-map", f"0:v:{metadata.stream_ordinal}",
            "-an", "-sn", "-dn", "-vf", vf,
            "-fps_mode", "passthrough", "-pix_fmt", output_fmt,
            "-f", "rawvideo", "pipe:1",
        ]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                creationflags=flags if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
            )
        except OSError as exc:
            raise GpuVideoIOError(f"Could not start FFmpeg hardware decode: {exc}") from exc
        self.metadata = metadata
        self.backend = backend
        self.output_format = output_fmt
        self._stderr_tail = bytearray()
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        stream = self.process.stderr
        if stream is None:
            return
        try:
            while chunk := stream.read(4096):
                self._stderr_tail.extend(chunk)
                if len(self._stderr_tail) > 8192:
                    del self._stderr_tail[:-8192]
        except OSError:
            pass

    def read_frame(self, destination: Any) -> bool:
        stream = self.process.stdout
        if stream is None:
            raise GpuVideoIOError("FFmpeg frame pipe is closed")
        view = memoryview(destination).cast("B")
        offset = 0
        while offset < len(view):
            read = stream.readinto(view[offset:])
            if not read:
                if offset:
                    raise GpuVideoIOError("FFmpeg returned a truncated raw video frame")
                return False
            offset += read
        return True

    def close(self) -> None:
        if self.process.poll() is None:
            _terminate_process_tree(self.process)
        for stream in (self.process.stdout, self.process.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        self._stderr_thread.join(timeout=2.0)

    def wait(self) -> None:
        code = self.process.wait()
        self._stderr_thread.join(timeout=2.0)
        if code:
            detail = bytes(self._stderr_tail).decode("utf-8", errors="replace")[-2048:]
            raise GpuVideoIOError(f"FFmpeg hardware decode exited {code}: {detail}")


def _probe_frame_stamps(
    metadata: VideoStreamMetadata,
    ffprobe_path: str | Path | None = None,
) -> tuple[tuple[int | None, int | None, int | None], ...]:
    """Read source frame PTS/DTS without deriving a constant-rate timeline."""
    command = [
        _tool("ffprobe", ffprobe_path), "-v", "error", "-select_streams", f"v:{metadata.stream_ordinal}",
        "-show_frames", "-show_entries", "frame=pts,best_effort_timestamp,pkt_dts,pkt_duration,duration",
        "-of", "compact=p=0:nk=0", metadata.path,
    ]
    process: subprocess.Popen[str] | None = None
    stamps: list[tuple[int | None, int | None, int | None]] = []
    output_queue: queue.Queue[str | None] = queue.Queue(maxsize=16)
    reader_thread: threading.Thread | None = None
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        def read_stdout() -> None:
            assert process is not None and process.stdout is not None
            try:
                for line in process.stdout:
                    output_queue.put(line)
            finally:
                output_queue.put(None)

        reader_thread = threading.Thread(target=read_stdout, name="nirmal-ffprobe-stamps", daemon=True)
        reader_thread.start()
        deadline = time.monotonic() + 120.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, 120)
            try:
                line = output_queue.get(timeout=remaining)
            except queue.Empty as exc:
                raise subprocess.TimeoutExpired(command, 120) from exc
            if line is None:
                break
            fields: dict[str, str] = {}
            for item in line.strip().split("|"):
                key, separator, value = item.partition("=")
                if separator:
                    fields[key] = value
            if not fields:
                continue
            pts = _optional_int(fields.get("pts"))
            if pts is None:
                pts = _optional_int(fields.get("best_effort_timestamp"))
            duration = _optional_int(fields.get("pkt_duration"))
            if duration is None:
                duration = _optional_int(fields.get("duration"))
            stamps.append((pts, _optional_int(fields.get("pkt_dts")), duration))
        return_code = process.wait(timeout=max(0.1, deadline - time.monotonic()))
        reader_thread.join(timeout=1.0)
    except (OSError, subprocess.SubprocessError) as exc:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        if reader_thread is not None:
            reader_thread.join(timeout=1.0)
        raise GpuVideoIOError(f"Could not probe frame timestamps ({type(exc).__name__}): {exc}") from exc
    finally:
        if process is not None and process.stdout is not None:
            process.stdout.close()
    if return_code:
        raise GpuVideoIOError(f"ffprobe frame timestamp query failed ({return_code})")
    if not stamps:
        raise GpuVideoIOError("ffprobe returned no frame timestamp list")
    return tuple(stamps)


def _iter_ffmpeg_hardware(
    metadata: VideoStreamMetadata,
    *,
    backend: str,
    output_device: str,
    device_index: int,
    ffmpeg_path: str | Path | None,
    ffprobe_path: str | Path | None,
    cancel_check: Callable[[], bool] | None,
) -> Iterator[VideoFrame]:
    try:
        import numpy as np
    except ImportError as exc:
        raise GpuVideoIOError("numpy is required for FFmpeg hardware decode") from exc
    stamps = _probe_frame_stamps(metadata, ffprobe_path)
    reader = _FfmpegRawReader(metadata, backend=backend, ffmpeg_path=ffmpeg_path)
    height, width = metadata.height, metadata.width
    dtype = np.uint16 if metadata.bit_depth > 8 else np.uint8
    channels = 3
    frame_bytes = height * width * channels * np.dtype(dtype).itemsize
    pinned_ring: PinnedHostRing | None = None
    try:
        if output_device == "cuda":
            try:
                import torch
            except ImportError as exc:
                raise GpuVideoIOError("CUDA output requires PyTorch") from exc
            if not torch.cuda.is_available() or not 0 <= device_index < torch.cuda.device_count():
                raise GpuVideoIOError(f"CUDA output device {device_index} is unavailable")
            pinned_ring = PinnedHostRing(
                (height, width, channels),
                dtype=torch.uint16 if dtype == np.uint16 else torch.uint8,
                device=torch.device("cuda", device_index),
            )
        index = 0
        while True:
            if cancel_check is not None and cancel_check():
                raise GpuVideoIOError("FFmpeg hardware decode cancelled")
            if output_device == "cuda":
                assert pinned_ring is not None
                slot_index, host = pinned_ring.next_host_buffer()
                raw_view = host.numpy()
                if not reader.read_frame(memoryview(raw_view)):
                    break
                pixels = pinned_ring.transfer(slot_index)
            else:
                raw = bytearray(frame_bytes)
                if not reader.read_frame(raw):
                    break
                pixels = np.frombuffer(raw, dtype=dtype).reshape(height, width, channels).copy()
            if index >= len(stamps):
                raise GpuVideoIOError("FFmpeg emitted more frames than the probed PTS table")
            pts, dts, duration = stamps[index]
            yield VideoFrame(
                index=index,
                pixels=pixels,
                pts=pts,
                dts=dts,
                duration=duration,
                time_base=metadata.time_base,
                color=metadata.color,
                io_backend=backend,
            )
            index += 1
        if index != len(stamps):
            raise GpuVideoIOError(f"FFmpeg emitted {index} frames but ffprobe found {len(stamps)}")
        reader.wait()
    finally:
        if pinned_ring is not None:
            pinned_ring.close()
        reader.close()


class GpuVideoReader:
    """Backend-selecting video reader with deterministic close/cancel cleanup."""

    def __init__(
        self,
        path: str | Path,
        *,
        stream_index: int | None = None,
        output_device: Literal["cpu", "cuda"] = "cuda",
        device_index: int = 0,
        backend: str = "auto",
        allow_software_decode: bool = True,
        ffmpeg_path: str | Path | None = None,
        ffprobe_path: str | Path | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        self.metadata = probe_video_stream(path, stream_index=stream_index, ffprobe_path=ffprobe_path)
        self.output_device = output_device
        self.device_index = device_index
        self.ffmpeg_path = ffmpeg_path
        self.ffprobe_path = ffprobe_path
        self.cancel_check = cancel_check
        self.backend = backend
        if backend == "auto":
            self.candidates = decode_backend_candidates(
                output_device=output_device,
                allow_software_decode=allow_software_decode,
            )
        elif backend in {"pynvcodec", "ffmpeg_cuda_pinned", "ffmpeg_d3d11va_pinned", "pyav_cpu", "pyav_cpu_to_cuda"}:
            self.candidates = (backend,)
        else:
            raise ValueError(f"unsupported video decode backend: {backend}")
        self.io_backend: str | None = None
        self.fallback_reasons: list[str] = []
        self._active: Iterator[VideoFrame] | None = None
        self._closed = False

    def __iter__(self) -> Iterator[VideoFrame]:
        if self._closed:
            raise GpuVideoIOError("Video reader is closed")
        for candidate in self.candidates:
            if self._closed:
                break
            iterator = self._iter_candidate(candidate)
            self._active = iterator
            yielded = False
            try:
                for frame in iterator:
                    yielded = True
                    self.io_backend = frame.io_backend
                    yield frame
                if not yielded:
                    raise GpuVideoIOError(f"{candidate} returned no frames")
                return
            except (GpuVideoIOError, OSError, RuntimeError) as exc:
                if yielded or self.backend != "auto":
                    raise
                self.fallback_reasons.append(f"{candidate}: {type(exc).__name__}: {exc}")
            finally:
                close = getattr(iterator, "close", None)
                if callable(close):
                    close()
                self._active = None
        raise GpuVideoIOError("All video decode backends failed: " + "; ".join(self.fallback_reasons))

    def _iter_candidate(self, candidate: str) -> Iterator[VideoFrame]:
        if candidate == "pynvcodec":
            if self.metadata.bit_depth > 8:
                # SimpleDecoder's RGB output is uint8. Preserve HDR/high-bit-depth
                # input through PyAV's rgb48le conversion instead of truncating it.
                return _iter_pyav(
                    self.metadata,
                    output_device=self.output_device,
                    device_index=self.device_index,
                    cancel_check=self.cancel_check,
                )
            return _iter_pynv(
                self.metadata,
                device_index=self.device_index,
                ffprobe_path=self.ffprobe_path,
                cancel_check=self.cancel_check,
            )
        if candidate in {"ffmpeg_cuda_pinned", "ffmpeg_d3d11va_pinned"}:
            return _iter_ffmpeg_hardware(
                self.metadata,
                backend=candidate,
                output_device=self.output_device,
                device_index=self.device_index,
                ffmpeg_path=self.ffmpeg_path,
                ffprobe_path=self.ffprobe_path,
                cancel_check=self.cancel_check,
            )
        return _iter_pyav(
            self.metadata,
            output_device=self.output_device,
            device_index=self.device_index,
            cancel_check=self.cancel_check,
        )
    def close(self) -> None:
        self._closed = True
        if self._active is not None:
            close = getattr(self._active, "close", None)
            if callable(close):
                close()
            self._active = None

    def __enter__(self) -> "GpuVideoReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def iter_video_frames(
    path: str | Path,
    *,
    stream_index: int | None = None,
    output_device: Literal["cpu", "cuda"] = "cuda",
    device_index: int = 0,
    backend: str = "auto",
    allow_software_decode: bool = True,
    ffmpeg_path: str | Path | None = None,
    ffprobe_path: str | Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Iterator[VideoFrame]:
    reader = GpuVideoReader(
        path,
        stream_index=stream_index,
        output_device=output_device,
        device_index=device_index,
        backend=backend,
        allow_software_decode=allow_software_decode,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        cancel_check=cancel_check,
    )
    try:
        yield from reader
    finally:
        reader.close()


class NvencCudaEncoder:
    """Encode RGB float CUDA frames through PyNvVideoCodec without host copies.

    Returned packet timestamps are mapped back to the caller's source PTS. The
    caller owns container muxing so it can retain the original audio/subtitle
    streams and stream time base.
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        codec: Literal["h264", "hevc", "av1"] = "h264",
        profile: str | None = None,
        fps: int = 30,
        gpu_id: int = 0,
        preset: str = "p4",
        time_base: Fraction = Fraction(1, 30),
    ) -> None:
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("width, height, and fps must be positive")
        try:
            import PyNvVideoCodec as nvc
            import torch
        except (ImportError, OSError) as exc:
            raise GpuVideoIOError("PyNvVideoCodec and CUDA PyTorch are required for zero-copy NVENC") from exc
        if not torch.cuda.is_available() or not 0 <= gpu_id < torch.cuda.device_count():
            raise GpuVideoIOError(f"CUDA encoder device {gpu_id} is unavailable")
        try:
            caps = nvc.GetEncoderCaps(gpuid=gpu_id, codec=codec)
        except Exception as exc:
            raise GpuVideoIOError(f"Could not query NVENC capabilities: {exc}") from exc
        max_width = int(caps.get("width_max", width)) if isinstance(caps, Mapping) else width
        max_height = int(caps.get("height_max", height)) if isinstance(caps, Mapping) else height
        if width > max_width or height > max_height:
            raise NvencUnsupportedError(f"NVENC {codec} does not support {width}x{height} on GPU {gpu_id}")
        min_width = int(caps.get("width_min", 1)) if isinstance(caps, Mapping) else 1
        min_height = int(caps.get("height_min", 1)) if isinstance(caps, Mapping) else 1
        if width < min_width or height < min_height:
            raise NvencUnsupportedError(
                f"NVENC {codec} requires at least {min_width}x{min_height} on GPU {gpu_id}"
            )
        self._nvc = nvc
        self._torch = torch
        self._gpu_id = int(gpu_id)
        self.width = width
        self.height = height
        self.codec = codec
        self.time_base = time_base
        self.io_backend = "pynvcodec_nvenc_cuda"
        params: dict[str, Any] = {
            "width": width,
            "height": height,
            "fmt": "ARGB",
            "usecpuinputbuffer": False,
            "codec": codec,
            "gpu_id": gpu_id,
            "preset": preset,
            "fps": fps,
            "bf": 0,
            "extra_output_delay": 0,
        }
        if profile:
            params["profile"] = profile
        try:
            self._encoder = nvc.CreateEncoder(**params)
        except Exception as exc:
            text = str(exc).casefold()
            if any(token in text for token in ("unsupported codec", "unsupported profile", "not supported", "capability")):
                raise NvencUnsupportedError(f"NVENC does not support {codec}/{profile or 'default'}: {exc}") from exc
            raise GpuVideoIOError(f"NVENC initialization failed ({type(exc).__name__}): {exc}") from exc
        self._next_index = 0
        self._pending_pts: dict[int, tuple[int | None, int | None]] = {}
        self._closed = False

    def _argb_cuda(self, frame: Any) -> Any:
        torch = self._torch
        if not torch.is_tensor(frame) or frame.device.type != "cuda":
            raise GpuVideoIOError("NVENC input must be a CUDA torch.Tensor")
        if frame.device.index is not None and frame.device.index != self._gpu_id:
            frame = frame.to(f"cuda:{self._gpu_id}", non_blocking=True)
        if frame.ndim == 4:
            if frame.shape[0] != 1:
                raise GpuVideoIOError("NVENC accepts one frame per encode call")
            frame = frame[0]
        if tuple(frame.shape) != (3, self.height, self.width):
            raise GpuVideoIOError(f"NVENC expected RGB [3,{self.height},{self.width}], got {tuple(frame.shape)}")
        if frame.dtype not in {torch.float16, torch.float32, torch.float64, torch.uint8}:
            raise GpuVideoIOError(f"NVENC does not accept input dtype {frame.dtype}")
        if frame.dtype == torch.uint8:
            rgb = frame
        else:
            rgb = frame.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        alpha = torch.full((1, self.height, self.width), 255, dtype=torch.uint8, device=frame.device)
        # PyNvVideoCodec accepts a torch CUDA tensor through its CUDA array
        # interface directly, so no Python wrapper or CPU staging buffer is used.
        argb = torch.cat((alpha, rgb), dim=0).permute(1, 2, 0).contiguous()
        return argb

    def encode(self, frame: Any, *, pts: int | None, duration: int | None = None) -> tuple[EncodedVideoPacket, ...]:
        if self._closed:
            raise GpuVideoIOError("NVENC encoder is closed")
        argb = self._argb_cuda(frame)
        index = self._next_index
        self._next_index += 1
        self._pending_pts[index] = (pts, duration)
        try:
            params_type = getattr(self._nvc, "NV_ENC_PIC_PARAMS", None)
            if params_type is None:
                packets = self._encoder.Encode(argb)
            else:
                params = params_type()
                params.frameIdx = index
                params.inputTimeStamp = max(0, int(pts)) if pts is not None else index
                params.inputDuration = max(0, int(duration)) if duration is not None else 0
                packets = self._encoder.Encode(argb, params)
        except Exception as exc:
            raise GpuVideoIOError(f"NVENC encode failed ({type(exc).__name__}): {exc}") from exc
        return self._packets(packets)

    def _packets(self, packets: Sequence[Mapping[str, Any]]) -> tuple[EncodedVideoPacket, ...]:
        output: list[EncodedVideoPacket] = []
        for packet in packets:
            stats = packet.get("stats")
            frame_index = None
            if isinstance(stats, Mapping):
                frame_index = _optional_int(stats.get("frameIdxDisplay"))
            if frame_index is None:
                frame_index = min(self._pending_pts, default=None)
            pts, duration = self._pending_pts.pop(frame_index, (None, None)) if frame_index is not None else (None, None)
            raw = packet.get("data")
            if not isinstance(raw, (bytes, bytearray, memoryview)):
                raise GpuVideoIOError("NVENC returned a packet without encoded bytes")
            output.append(EncodedVideoPacket(bytes(raw), pts, pts, duration, self.time_base, self.io_backend))
        return tuple(output)

    def flush(self) -> tuple[EncodedVideoPacket, ...]:
        if self._closed:
            return ()
        try:
            packets = self._encoder.EndEncode()
        except Exception as exc:
            raise GpuVideoIOError(f"NVENC flush failed ({type(exc).__name__}): {exc}") from exc
        return self._packets(packets)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._encoder = None

    def __enter__(self) -> "NvencCudaEncoder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def mux_preserving_source_streams(
    video_path: str | Path,
    source_path: str | Path,
    output_path: str | Path,
    *,
    ffmpeg_path: str | Path | None = None,
    overwrite: bool = False,
    color: VideoColorMetadata | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> None:
    """Mux a prepared video stream with lossless source audio and subtitles."""
    command = [
        _tool("ffmpeg", ffmpeg_path), "-nostdin", "-hide_banner", "-loglevel", "error",
        "-copyts", "-i", str(video_path), "-i", str(source_path),
        "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?", "-map_metadata", "1",
        "-c:v", "copy", "-c:a", "copy", "-c:s", "copy", "-copy_unknown",
    ]
    if color is not None:
        for value, option in (
            (color.primaries, "-color_primaries"),
            (color.transfer, "-color_trc"),
            (color.matrix, "-colorspace"),
            (color.range, "-color_range"),
        ):
            if value:
                command.extend((option, value))
    command.extend(("-y" if overwrite else "-n", str(output_path)))
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=flags if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
    except OSError as exc:
        raise GpuVideoIOError(f"Could not start FFmpeg stream-copy mux: {exc}") from exc
    stderr = ""
    try:
        while True:
            try:
                _, stderr = process.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if cancel_check is not None and cancel_check():
                    _terminate_process_tree(process)
                    process.communicate()
                    raise GpuVideoIOError("FFmpeg stream-copy mux cancelled")
    except BaseException:
        if process.poll() is None:
            _terminate_process_tree(process)
        raise
    if process.returncode:
        raise GpuVideoIOError(
            f"FFmpeg stream-copy mux failed with exit code {process.returncode}: {str(stderr)[-4096:]}"
        )
