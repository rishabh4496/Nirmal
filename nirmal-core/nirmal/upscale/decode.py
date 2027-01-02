"""Real PyAV frame decoding and bounded window/context assembly."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from typing import Any, Literal
from fractions import Fraction

import av
import numpy as np
from av.video.reformatter import Colorspace

from nirmal.upscale.contract import FrameIdentity, WindowSpec
from nirmal.upscale.probe import ProbeError, probe_video


class DecodeError(ValueError):
    """Raised when decoded frames violate count or timestamp integrity."""


def _frame_index_from_pts(frame: Any, stream: Any, rate: Fraction) -> int | None:
    pts = getattr(frame, "pts", None)
    time_base = getattr(stream, "time_base", None)
    start_pts = getattr(stream, "start_time", None)
    if pts is None or time_base is None or start_pts is None:
        return None
    position = Fraction(int(pts) - int(start_pts)) * Fraction(time_base) * rate
    frame_index = round(position)
    return frame_index if abs(position - frame_index) <= Fraction(1, 8) else None


def _seek_offset_for_frame(stream: Any, frame_index: int, rate: Fraction) -> int | None:
    time_base = getattr(stream, "time_base", None)
    start_pts = getattr(stream, "start_time", None)
    if time_base is None or start_pts is None:
        return None
    offset = Fraction(frame_index, 1) / rate / Fraction(time_base)
    return int(start_pts) + round(offset)


def iter_windows(
    path: str,
    *,
    window_size: int,
    context: int,
    output_device: Literal["cpu", "cuda"] = "cpu",
    device_index: int = 0,
    io_backend: str = "auto",
    cancel_check: Callable[[], bool] | None = None,
    start_frame: int = 0,
) -> Iterator[tuple[WindowSpec, list[FrameIdentity], list[Any]]]:
    """Decode RGB uint8 frames into core windows plus clipped context frames.

    Each core window has at most ``window_size`` frames. Context frames before
    and after it are included in model input but identified separately in the
    ``WindowSpec`` so the adapter can discard them. The final core window is
    shorter when the remaining decoded frame count is below ``window_size``;
    it includes whatever trailing context exists, which is normally none.
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if context < 0:
        raise ValueError("context must be non-negative")
    if isinstance(start_frame, bool) or not isinstance(start_frame, int) or start_frame < 0:
        raise ValueError("start_frame must be a non-negative integer")

    probe = probe_video(path)
    if output_device not in {"cpu", "cuda"}:
        raise ValueError("output_device must be 'cpu' or 'cuda'")
    buffered: deque[tuple[FrameIdentity, Any]] = deque()
    context_start = max(0, start_frame - context)
    buffer_start = context_start
    decoded_count = 0
    core_start = start_frame
    previous_pts: int | None = None
    reached_eof = False
    decoded_frames: Any = None
    seek_active = False
    seek_rate: Fraction | None = None
    last_seek_index: int | None = None
    yielded_any_window = False

    try:
        if output_device == "cuda":
            from nirmal.adapters.gpu_video import iter_video_frames

            decoded_frames = iter(
                iter_video_frames(
                    path,
                    output_device="cuda",
                    device_index=device_index,
                    backend=io_backend,
                    cancel_check=cancel_check,
                )
            )
            stream_time_base = probe.time_base or Fraction(1, 1)
            tb_num, tb_den = int(stream_time_base.numerator), int(stream_time_base.denominator)
        else:
            container = av.open(path, mode="r")
            stream = container.streams.video[0]
            stream_time_base = stream.time_base or Fraction(1, 1)
            tb_num, tb_den = int(stream_time_base.numerator), int(stream_time_base.denominator)
            if start_frame > 0:
                raw_rate = stream.average_rate or stream.guessed_rate
                raw_base_rate = getattr(stream, "base_rate", None)
                if raw_rate is not None and raw_rate.numerator > 0 and raw_rate.denominator > 0:
                    candidate_rate = Fraction(int(raw_rate.numerator), int(raw_rate.denominator))
                    base_rate = (
                        Fraction(int(raw_base_rate.numerator), int(raw_base_rate.denominator))
                        if raw_base_rate is not None and raw_base_rate.denominator
                        else candidate_rate
                    )
                    offset = _seek_offset_for_frame(stream, context_start, candidate_rate)
                    if base_rate == candidate_rate and offset is not None:
                        try:
                            container.seek(offset, stream=stream, backward=True, any_frame=False)
                            seek_active = True
                            seek_rate = candidate_rate
                            decoded_count = context_start
                        except (av.error.FFmpegError, OSError, ValueError):
                            seek_active = False
                            try:
                                container.seek(0, stream=stream, backward=True, any_frame=False)
                            except (av.error.FFmpegError, OSError, ValueError):
                                pass
            decoded_frames = iter(container.decode(stream))

        with container if output_device == "cpu" else _NullContext():

            def append_next_frame() -> bool:
                nonlocal decoded_count, previous_pts, decoded_frames, seek_active, seek_rate, last_seek_index
                if output_device == "cpu" and cancel_check is not None and cancel_check():
                    raise DecodeError("Video decode cancelled.")
                try:
                    frame = next(decoded_frames)
                except StopIteration:
                    return False
                first_seek_frame = False
                if output_device == "cuda":
                    pts = frame.pts
                    pixels = frame.pixels
                    frame_index = frame.index
                    frame_time_base = frame.time_base
                else:
                    pts = frame.pts
                    if seek_active:
                        first_seek_frame = last_seek_index is None
                        mapped_index = _frame_index_from_pts(frame, stream, seek_rate) if seek_rate is not None else None
                        if (
                            mapped_index is None
                            or (last_seek_index is not None and mapped_index != last_seek_index + 1)
                            or (last_seek_index is None and mapped_index > context_start)
                        ):
                            if yielded_any_window:
                                raise DecodeError("Keyframe seek no longer maps to continuous source frame indices.")
                            try:
                                container.seek(0, stream=stream, backward=True, any_frame=False)
                                decoded_frames = iter(container.decode(stream))
                            except (av.error.FFmpegError, OSError, ValueError) as exc:
                                raise DecodeError("Could not safely fall back to sequential source decode.") from exc
                            seek_active = False
                            last_seek_index = None
                            decoded_count = 0
                            previous_pts = None
                            buffered.clear()
                            buffer_start = context_start
                            return append_next_frame()
                        frame_index = mapped_index
                        last_seek_index = mapped_index
                    else:
                        frame_index = decoded_count
                    frame_time_base = frame.time_base
                    pixels = None
                    if frame_index >= context_start:
                        raw_colorspace = getattr(frame, "colorspace", None)
                        if raw_colorspace in (None, 0, 2):
                            raw_colorspace = getattr(stream.codec_context, "colorspace", None)
                        if raw_colorspace in (None, 0, 2):
                            source_colorspace = Colorspace.ITU709
                        else:
                            try:
                                source_colorspace = Colorspace(raw_colorspace)
                            except (TypeError, ValueError):
                                source_colorspace = Colorspace.ITU709
                        rgb_frame = frame.reformat(
                            format="rgb24",
                            src_colorspace=source_colorspace,
                            dst_colorspace=source_colorspace,
                        )
                        pixels = np.asarray(rgb_frame.to_ndarray(), dtype=np.uint8)
                if seek_active and first_seek_frame:
                    decoded_count = frame_index
                elif seek_active:
                    if frame_index != decoded_count:
                        raise DecodeError("Keyframe seek returned a discontinuous source frame index.")
                elif frame_index != decoded_count:
                    raise DecodeError("Decoder returned a discontinuous presentation frame index.")
                if pts is not None and previous_pts is not None and pts <= previous_pts:
                    raise DecodeError(
                        f"Video PTS is not strictly increasing at decoded frame {decoded_count}."
                    )
                if pts is not None:
                    previous_pts = int(pts)
                if frame_index >= context_start:
                    identity = FrameIdentity(
                        frame_index,
                        int(pts) if pts is not None else None,
                        int(frame_time_base.numerator) if frame_time_base else tb_num,
                        int(frame_time_base.denominator) if frame_time_base else tb_den,
                    )
                    buffered.append((identity, pixels))
                if seek_active and frame_index == context_start:
                    seek_active = False
                    seek_rate = None
                    last_seek_index = None
                decoded_count = frame_index + 1
                return True

            while True:
                target_core_end = core_start + window_size
                need_through = target_core_end + context
                while decoded_count < need_through and not reached_eof:
                    reached_eof = not append_next_frame()

                if reached_eof and probe.frame_count is not None and decoded_count != probe.frame_count:
                    raise DecodeError(
                        f"Decoded {decoded_count} frames but the probe reported {probe.frame_count}."
                    )
                if core_start >= decoded_count:
                    break

                core_end = min(target_core_end, decoded_count)
                window_start = max(0, core_start - context)
                window_end = min(decoded_count, core_end + context)
                identities: list[FrameIdentity] = []
                pixels: list[Any] = []
                for index in range(window_start, window_end):
                    offset = index - buffer_start
                    if offset < 0 or offset >= len(buffered):
                        raise DecodeError("Window context fell outside the retained decode buffer.")
                    identity, frame_pixels = buffered[offset]
                    identities.append(identity)
                    pixels.append(frame_pixels)

                yield (
                    WindowSpec(
                        start=core_start,
                        end=core_end,
                        context_before=core_start - window_start,
                        context_after=window_end - core_end,
                    ),
                    identities,
                    pixels,
                )
                yielded_any_window = True

                core_start = core_end
                discard_before = max(0, core_start - context)
                while buffer_start < discard_before and buffered:
                    buffered.popleft()
                    buffer_start += 1

                if reached_eof and core_start >= decoded_count:
                    break
    except (ProbeError, DecodeError):
        raise
    except Exception as exc:
        raise DecodeError(f"Could not decode video {path}: {exc}") from exc
    finally:
        close = getattr(decoded_frames, "close", None)
        if callable(close):
            close()


class _NullContext:
    """Context manager used when the GPU iterator owns its decoder lifetime."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None
