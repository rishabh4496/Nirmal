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


def iter_windows(
    path: str,
    *,
    window_size: int,
    context: int,
    output_device: Literal["cpu", "cuda"] = "cpu",
    device_index: int = 0,
    io_backend: str = "auto",
    cancel_check: Callable[[], bool] | None = None,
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

    probe = probe_video(path)
    if output_device not in {"cpu", "cuda"}:
        raise ValueError("output_device must be 'cpu' or 'cuda'")
    buffered: deque[tuple[FrameIdentity, Any]] = deque()
    buffer_start = 0
    decoded_count = 0
    core_start = 0
    previous_pts: int | None = None
    reached_eof = False
    decoded_frames: Any = None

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
            decoded_frames = iter(container.decode(stream))

        with container if output_device == "cpu" else _NullContext():

            def append_next_frame() -> bool:
                nonlocal decoded_count, previous_pts
                if output_device == "cpu" and cancel_check is not None and cancel_check():
                    raise DecodeError("Video decode cancelled.")
                try:
                    frame = next(decoded_frames)
                except StopIteration:
                    return False
                if output_device == "cuda":
                    pts = frame.pts
                    pixels = frame.pixels
                    frame_index = frame.index
                    frame_time_base = frame.time_base
                else:
                    pts = frame.pts
                    frame_index = decoded_count
                    frame_time_base = frame.time_base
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
                if frame_index != decoded_count:
                    raise DecodeError("Decoder returned a discontinuous presentation frame index.")
                if pts is not None and previous_pts is not None and pts <= previous_pts:
                    raise DecodeError(
                        f"Video PTS is not strictly increasing at decoded frame {decoded_count}."
                    )
                if pts is not None:
                    previous_pts = int(pts)
                identity = FrameIdentity(
                    decoded_count,
                    int(pts) if pts is not None else None,
                    int(frame_time_base.numerator) if frame_time_base else tb_num,
                    int(frame_time_base.denominator) if frame_time_base else tb_den,
                )
                buffered.append((identity, pixels))
                decoded_count += 1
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
