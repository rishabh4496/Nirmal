"""Bounded PyAV frame-range probe and exact 0-based RGB24 decode helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from nirmal.adapters.gpu_video import VideoFrame

from .types import RestoreCancelledError, RestoreContractError, RestoreUnavailableError


class DecodeRangeError(RestoreContractError):
    """Raised when bounded frame-range decoding fails or violates range bounds."""

    code = "decode_range_error"


@dataclass(frozen=True, slots=True)
class VideoStreamInfo:
    """Minimal video stream metadata probed via PyAV."""

    path: str
    stream_index: int
    width: int
    height: int
    frame_rate: Fraction | None
    time_base: Fraction | None
    reported_frame_count: int | None


def _require_av_and_numpy() -> tuple[Any, Any]:
    try:
        import av
    except ImportError as exc:
        raise RestoreUnavailableError(
            "PyAV is required for Stage 2 frame-range decoding",
            code="runtime_unavailable",
        ) from exc
    try:
        import numpy as np
    except ImportError as exc:
        raise RestoreUnavailableError(
            "numpy is required for Stage 2 frame-range decoding",
            code="runtime_unavailable",
        ) from exc
    return av, np


def probe_video_stream(
    path: str | Path,
    *,
    video_stream_index: int | None = None,
) -> VideoStreamInfo:
    """Probe the target video stream dimensions and timing metadata via PyAV."""
    av, _ = _require_av_and_numpy()
    source = Path(path)
    if not source.is_file():
        raise DecodeRangeError(f"Source video does not exist or is not a file: {source}")
    try:
        with av.open(str(source), mode="r") as container:
            video_streams = list(container.streams.video)
            if not video_streams:
                raise DecodeRangeError(f"Source container has no video stream: {source}")
            if video_stream_index is None:
                stream = video_streams[0]
            else:
                stream = next((item for item in video_streams if item.index == video_stream_index), None)
                if stream is None:
                    raise DecodeRangeError(f"Video stream index {video_stream_index} not found in {source}")
            codec = stream.codec_context
            width = int(codec.width or 0)
            height = int(codec.height or 0)
            if width <= 0 or height <= 0:
                raise DecodeRangeError(f"Video stream {stream.index} has invalid dimensions ({width}x{height})")
            rate = stream.average_rate or stream.guessed_rate
            frame_rate = Fraction(int(rate.numerator), int(rate.denominator)) if rate and rate.denominator else None
            tb = stream.time_base
            time_base = Fraction(int(tb.numerator), int(tb.denominator)) if tb and tb.denominator else None
            reported = int(stream.frames) if stream.frames and stream.frames > 0 else None
            return VideoStreamInfo(
                path=str(source.resolve()),
                stream_index=int(stream.index),
                width=width,
                height=height,
                frame_rate=frame_rate,
                time_base=time_base,
                reported_frame_count=reported,
            )
    except (DecodeRangeError, RestoreUnavailableError):
        raise
    except Exception as exc:
        raise DecodeRangeError(f"PyAV probe failed ({type(exc).__name__}): {exc}") from exc


def iter_frame_range(
    path: str | Path,
    start_frame: int,
    end_frame: int,
    *,
    video_stream_index: int | None = None,
    expected_width: int | None = None,
    expected_height: int | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Iterator[tuple[int, Any]]:
    """Yield exact 0-based presentation-order RGB24 uint8 frames in ``[start_frame, end_frame]``.

    Skips RGB conversion and pixel allocation outside the requested range and
    stops decoding immediately after ``end_frame``. Raises ``DecodeRangeError``
    if the container ends before ``end_frame`` or frame dimensions disagree with
    expectations.
    """
    if isinstance(start_frame, bool) or not isinstance(start_frame, int) or start_frame < 0:
        raise DecodeRangeError("start_frame must be a non-negative integer")
    if isinstance(end_frame, bool) or not isinstance(end_frame, int) or end_frame < start_frame:
        raise DecodeRangeError("end_frame must be an integer >= start_frame")

    av, np = _require_av_and_numpy()
    source = Path(path)
    if not source.is_file():
        raise DecodeRangeError(f"Source video does not exist or is not a file: {source}")

    yielded_count = 0
    decoded_count = 0
    expected_count = end_frame - start_frame + 1

    try:
        with av.open(str(source), mode="r") as container:
            video_streams = list(container.streams.video)
            if not video_streams:
                raise DecodeRangeError(f"Source container has no video stream: {source}")
            if video_stream_index is None:
                stream = video_streams[0]
            else:
                stream = next((item for item in video_streams if item.index == video_stream_index), None)
                if stream is None:
                    raise DecodeRangeError(f"Video stream index {video_stream_index} not found in {source}")

            for frame_index, frame in enumerate(container.decode(streams=stream.index)):
                if cancel_check is not None and cancel_check():
                    raise RestoreCancelledError("frame decode cancelled at safe frame boundary")
                decoded_count = frame_index + 1
                if frame_index < start_frame:
                    continue
                if frame_index > end_frame:
                    break
                rgb_frame = frame.reformat(format="rgb24")
                arr = np.ascontiguousarray(rgb_frame.to_ndarray(), dtype=np.uint8)
                if arr.ndim != 3 or arr.shape[2] != 3:
                    raise DecodeRangeError(
                        f"Decoded frame {frame_index} has unexpected shape {arr.shape}"
                    )
                if expected_height is not None and arr.shape[0] != expected_height:
                    raise DecodeRangeError(
                        f"Decoded frame {frame_index} height {arr.shape[0]} != expected {expected_height}"
                    )
                if expected_width is not None and arr.shape[1] != expected_width:
                    raise DecodeRangeError(
                        f"Decoded frame {frame_index} width {arr.shape[1]} != expected {expected_width}"
                    )
                yielded_count += 1
                yield frame_index, arr
    except (DecodeRangeError, RestoreCancelledError, RestoreUnavailableError):
        raise
    except Exception as exc:
        raise DecodeRangeError(f"PyAV bounded frame decode failed ({type(exc).__name__}): {exc}") from exc

    if yielded_count != expected_count:
        raise DecodeRangeError(
            f"Requested inclusive frame range [{start_frame}, {end_frame}] "
            f"({expected_count} frames) exceeds decoded frame count ({decoded_count})"
        )


def decode_frame_range(
    path: str | Path,
    start_frame: int,
    end_frame: int,
    *,
    video_stream_index: int | None = None,
    expected_width: int | None = None,
    expected_height: int | None = None,
    max_frames: int = 256,
    cancel_check: Callable[[], bool] | None = None,
) -> list[Any]:
    """Bounded eager convenience wrapper returning RGB24 uint8 frames for ``[start_frame, end_frame]``."""
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
        raise DecodeRangeError("max_frames must be a positive integer")
    if end_frame >= start_frame and (end_frame - start_frame + 1) > max_frames:
        raise DecodeRangeError(
            f"Requested range [{start_frame}, {end_frame}] ({end_frame - start_frame + 1} frames) "
            f"exceeds max_frames ({max_frames})"
        )
    return [
        frame
        for _, frame in iter_frame_range(
            path,
            start_frame,
            end_frame,
            video_stream_index=video_stream_index,
            expected_width=expected_width,
            expected_height=expected_height,
            cancel_check=cancel_check,
        )
    ]


def iter_device_frame_range(
    path: str | Path,
    start_frame: int,
    end_frame: int,
    *,
    video_stream_index: int | None = None,
    device_index: int = 0,
    backend: str = "auto",
    cancel_check: Callable[[], bool] | None = None,
) -> Iterator[VideoFrame]:
    """Yield CUDA RGB frames with exact source timestamps for one inclusive range.

    The legacy ``iter_frame_range`` remains an RGB24 CPU API. GPU callers opt in
    here so existing restoration clients keep their current dtype and shape.
    """
    if isinstance(start_frame, bool) or not isinstance(start_frame, int) or start_frame < 0:
        raise DecodeRangeError("start_frame must be a non-negative integer")
    if isinstance(end_frame, bool) or not isinstance(end_frame, int) or end_frame < start_frame:
        raise DecodeRangeError("end_frame must be an integer >= start_frame")
    try:
        from nirmal.adapters.gpu_video import iter_video_frames

        count = 0
        frames = iter_video_frames(
            path,
            stream_index=video_stream_index,
            output_device="cuda",
            device_index=device_index,
            backend=backend,
            cancel_check=cancel_check,
        )
        try:
            for item in frames:
                if item.index < start_frame:
                    continue
                if item.index > end_frame:
                    break
                pixels = item.pixels
                if getattr(pixels, "device", None) is None or pixels.device.type != "cuda":
                    raise DecodeRangeError("GPU decode backend did not return a CUDA tensor")
                count += 1
                yield item
        finally:
            frames.close()
        if count != end_frame - start_frame + 1:
            raise DecodeRangeError(
                f"Requested inclusive frame range [{start_frame}, {end_frame}] "
                f"but received {count} frames"
            )
    except DecodeRangeError:
        raise
    except Exception as exc:
        if isinstance(exc, RestoreCancelledError):
            raise
        if type(exc).__name__ == "GpuVideoIOError":
            raise DecodeRangeError(f"GPU frame decode failed: {exc}") from exc
        raise DecodeRangeError(f"GPU frame decode failed ({type(exc).__name__}): {exc}") from exc
