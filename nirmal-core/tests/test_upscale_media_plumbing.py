from __future__ import annotations

import asyncio
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from av.video.reformatter import ColorPrimaries, ColorRange, Colorspace, ColorTrc

import nirmal.upscale as upscale
from nirmal.upscale import media_plumbing
from nirmal.upscale.contract import AdapterCapabilities, FrameIdentity, FrameOutput, WindowSpec
from nirmal.upscale import (
    MediaPlumbingError,
    PartSpec,
    StreamGeometry,
    encode_part,
    engine_status,
    finalize_part,
    list_models,
    merge_parts,
    probe_video,
    publish_verified_spandrel_part,
    verify_output,
    verify_part,
)
from nirmal.upscale.loader import ModelLoadError


class _IdentityTestAdapter:
    """Test-only adapter for exercising PyAV window and publication plumbing."""

    def __init__(self, geometry: StreamGeometry) -> None:
        self._geometry = geometry
        self._input_frame_count = 0
        self._core_frame_count = 0

    @property
    def context_frames_seen(self) -> int:
        return self._input_frame_count - self._core_frame_count

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            adapter_version="test-identity/0.1",
            scale_factors=(1.0,),
            temporal_context=0,
            tile_support=False,
            precision="uint8",
            device="cpu",
            generative=False,
            peak_memory_bytes_measured=None,
        )

    def process_window(
        self,
        frames: Sequence[np.ndarray],
        window: WindowSpec,
        identities: Sequence[FrameIdentity],
    ) -> list[FrameOutput]:
        if len(frames) != len(identities):
            raise ValueError("frames and identities must have the same length.")
        self._input_frame_count += len(frames)
        core = [
            (identity, pixels)
            for identity, pixels in zip(identities, frames)
            if window.start <= identity.index < window.end
        ]
        if [identity.index for identity, _ in core] != list(range(window.start, window.end)):
            raise ValueError("Window input identities must contain every core frame in order.")
        outputs = []
        for identity, pixels in core:
            array = np.asarray(pixels)
            if array.dtype != np.uint8 or array.shape != (
                self._geometry.height,
                self._geometry.width,
                3,
            ):
                raise ValueError("Test identity adapter expects uint8 HWC RGB source frames.")
            outputs.append(FrameOutput(identity, array, self._geometry))
        self._core_frame_count += len(outputs)
        return outputs


def _write_ten_second_clip(path: Path) -> tuple[list[int], Fraction]:
    """Encode 240 real BT.709 frames with an installed PyAV encoder."""
    encoder = next(
        (name for name in ("libx264", "mpeg4") if name in av.codecs_available),
        None,
    )
    if encoder is None:
        pytest.skip("no supported PyAV video encoder is available")

    container = av.open(str(path), mode="w", format="mp4")
    stream = container.add_stream(encoder, rate=24)
    codec = stream.codec_context
    codec.width = 32
    codec.height = 24
    codec.pix_fmt = "yuv420p"
    codec.color_primaries = int(ColorPrimaries.BT709)
    codec.color_trc = int(ColorTrc.BT709)
    codec.colorspace = int(Colorspace.ITU709)
    codec.color_range = int(ColorRange.MPEG)
    if encoder == "libx264":
        codec.options = {"preset": "ultrafast", "crf": "0", "bf": "0"}

    try:
        for index in range(240):
            pixels = np.empty((24, 32, 3), dtype=np.uint8)
            pixels[:] = (index % 256, (index * 3) % 256, (index * 7) % 256)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1,  24)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    finally:
        container.close()

    with av.open(str(path), mode="r") as decoded:
        video_stream = decoded.streams.video[0]
        time_base = video_stream.time_base
        assert time_base is not None
        pts = [int(frame.pts) for frame in decoded.decode(video_stream) if frame.pts is not None]
    return pts, Fraction(time_base.numerator, time_base.denominator)


def _make_parts(pts: list[int], time_base: Fraction) -> list[PartSpec]:
    ranges = ((0, 79), (80, 159), (160, 239))
    return [
        PartSpec(
            start_frame=start,
            end_frame=end,
            first_pts=pts[start],
            last_pts=pts[end],
            time_base_num=time_base.numerator,
            time_base_den=time_base.denominator,
            context_before=min(24, start),
            context_after=min(24, len(pts) - end - 1),
        )
        for start, end in ranges
    ]


def test_real_decode_encode_merge_round_trip_and_partial_output(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    source_pts, time_base = _write_ten_second_clip(source)
    source_probe = probe_video(str(source))
    assert source_probe.frame_count == 240
    assert source_probe.color_primaries == "bt709"
    assert source_probe.color_transfer == "bt709"
    assert source_probe.color_space == "bt709"

    geometry = StreamGeometry(
        width=source_probe.width,
        height=source_probe.height,
        pix_fmt="rgb24",
        color_primaries=source_probe.color_primaries,
        color_transfer=source_probe.color_transfer,
        color_space=source_probe.color_space,
        color_range=source_probe.color_range,
        fps_num=source_probe.fps_num,
        fps_den=source_probe.fps_den,
        frame_count=source_probe.frame_count,
        time_base_num=time_base.numerator,
        time_base_den=time_base.denominator,
    )
    adapter = _IdentityTestAdapter(geometry)
    specs = _make_parts(source_pts, time_base)
    temporary_parts: list[Path] = []
    final_parts: list[Path] = []

    for index, spec in enumerate(specs):
        temporary = tmp_path / f"part-{index}.tmp.mp4"
        final = tmp_path / f"part-{index}.mp4"
        result = encode_part(source, spec, temporary, adapter=adapter)
        assert result.frame_count == spec.frame_count == 80
        assert (result.first_pts, result.last_pts, result.time_base) == (
            spec.first_pts,
            spec.last_pts,
            time_base,
        )
        assert temporary.is_file()
        assert not final.exists()
        temporary_parts.append(temporary)
        final_parts.append(final)
        finalize_part(temporary, final)
        assert not temporary.exists()
        assert verify_part(final, spec).verified

    assert adapter.context_frames_seen > 0
    assert adapter.capabilities().adapter_version == "test-identity/0.1"
    assert all(model.model_id != "test-identity/0.1" for model in list_models())
    assert engine_status("test-identity/0.1").reason_code == "unknown_model"
    assert not hasattr(upscale, "PlumbingPassthroughAdapter")

    full_output = tmp_path / "full.mp4"
    merged = merge_parts(final_parts, full_output)
    assert merged.frame_count == source_probe.frame_count
    assert merged.first_pts == source_pts[0]
    assert merged.last_pts == source_pts[-1]
    full_verdict = verify_output(
        full_output,
        expected_frame_count=len(source_pts),
        expected_first_pts=source_pts[0],
        expected_last_pts=source_pts[-1],
        time_base=merged.time_base,
    )
    assert full_verdict.verified
    assert full_verdict.frame_count == source_probe.frame_count

    partial_output = tmp_path / "partial.mp4"
    partial = merge_parts(final_parts[:2], partial_output)
    partial_verdict = verify_output(
        partial_output,
        expected_frame_count=160,
        expected_first_pts=source_pts[0],
        expected_last_pts=source_pts[159],
        time_base=partial.time_base,
    )
    assert partial_verdict.verified
    assert partial_verdict.frame_count == 160


def test_verified_spandrel_publish_refuses_unverified_candidate(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    source_pts, time_base = _write_ten_second_clip(source)
    spec = _make_parts(source_pts, time_base)[0]
    temporary = tmp_path / "part.tmp.mp4"
    published = tmp_path / "part.mp4"

    with pytest.raises(ModelLoadError) as error:
        publish_verified_spandrel_part(
            source,
            spec,
            temporary,
            published,
            model_id="temporal.realbasicvsr",
            weights_root=tmp_path,
        )

    assert error.value.reason_code == "unverified"
    assert not temporary.exists()
    assert not published.exists()

    with pytest.raises(ModelLoadError) as missing_error:
        publish_verified_spandrel_part(
            source,
            spec,
            temporary,
            published,
            model_id="fast.realesrgan-x4plus",
            weights_root=tmp_path,
        )

    assert missing_error.value.reason_code == "missing"
    assert not temporary.exists()
    assert not published.exists()


def test_encode_part_cleans_container_and_temp_on_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mp4"
    pts, time_base = _write_ten_second_clip(source)
    probe = probe_video(str(source))
    geometry = StreamGeometry(
        width=probe.width,
        height=probe.height,
        pix_fmt="rgb24",
        color_primaries=probe.color_primaries,
        color_transfer=probe.color_transfer,
        color_space=probe.color_space,
        color_range=probe.color_range,
        fps_num=probe.fps_num,
        fps_den=probe.fps_den,
        frame_count=probe.frame_count,
        time_base_num=time_base.numerator,
        time_base_den=time_base.denominator,
    )
    temporary = tmp_path / "cancelled.tmp.mp4"
    output_containers: list[object] = []
    real_open = av.open

    class _TrackedContainer:
        def __init__(self, wrapped: object) -> None:
            self.wrapped = wrapped
            self.closed = False

        def close(self) -> None:
            self.closed = True
            self.wrapped.close()

        def __getattr__(self, name: str) -> object:
            return getattr(self.wrapped, name)

    def tracked_open(*args: object, **kwargs: object) -> object:
        container = real_open(*args, **kwargs)
        if kwargs.get("mode") == "w":
            tracked = _TrackedContainer(container)
            output_containers.append(tracked)
            return tracked
        return container

    def cancel_encoding(*_args: object, **_kwargs: object) -> None:
        raise asyncio.CancelledError("injected frame encoding cancellation")

    monkeypatch.setattr(media_plumbing.av, "open", tracked_open)
    monkeypatch.setattr(media_plumbing, "_encode_rgb_frame", cancel_encoding)
    with pytest.raises(asyncio.CancelledError, match="injected frame encoding cancellation"):
        encode_part(source, _make_parts(pts, time_base)[0], temporary, adapter=_IdentityTestAdapter(geometry))

    assert len(output_containers) == 1
    assert output_containers[0].closed is True
    assert not temporary.exists()


def test_corrupted_part_and_output_are_rejected(tmp_path: Path) -> None:
    corrupted = tmp_path / "corrupted.mp4"
    corrupted.write_bytes(b"not a video container")
    spec = PartSpec(
        start_frame=0,
        end_frame=1,
        first_pts=0,
        last_pts=1,
        time_base_num=1,
        time_base_den=24,
        context_before=0,
        context_after=0,
    )

    assert not verify_part(corrupted, spec).verified
    verdict = verify_output(corrupted, 2, 0, 1, Fraction(1, 24))
    assert not verdict.verified
    assert verdict.reason_code == "decode_failed"


def test_merge_refuses_noncontiguous_parts_and_finalize_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mp4"
    pts, time_base = _write_ten_second_clip(source)
    geometry_probe = probe_video(str(source))
    geometry = StreamGeometry(
        width=geometry_probe.width,
        height=geometry_probe.height,
        pix_fmt="rgb24",
        color_primaries=geometry_probe.color_primaries,
        color_transfer=geometry_probe.color_transfer,
        color_space=geometry_probe.color_space,
        color_range=geometry_probe.color_range,
        fps_num=geometry_probe.fps_num,
        fps_den=geometry_probe.fps_den,
        frame_count=geometry_probe.frame_count,
        time_base_num=time_base.numerator,
        time_base_den=time_base.denominator,
    )
    specs = _make_parts(pts, time_base)
    ready_paths: list[Path] = []
    adapter = _IdentityTestAdapter(geometry)
    for index in (0, 2):
        temporary = tmp_path / f"gap-{index}.tmp.mp4"
        ready = tmp_path / f"gap-{index}.mp4"
        encode_part(source, specs[index], temporary, adapter=adapter)
        finalize_part(temporary, ready)
        ready_paths.append(ready)

    with pytest.raises(MediaPlumbingError, match="not contiguous"):
        merge_parts(ready_paths, tmp_path / "gap-output.mp4")

    collision_tmp = tmp_path / "collision.tmp"
    collision_final = tmp_path / "collision.mp4"
    collision_tmp.write_bytes(b"temporary")
    collision_final.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        finalize_part(collision_tmp, collision_final)
    assert collision_final.read_bytes() == b"existing"
    finalize_part(collision_tmp, collision_final, overwrite=True)
    assert collision_final.read_bytes() == b"temporary"

    raced_tmp = tmp_path / "raced.tmp"
    raced_final = tmp_path / "raced.mp4"
    raced_tmp.write_bytes(b"temporary race bytes")
    real_link = media_plumbing.os.link

    def create_destination_race(source_path: Path, destination_path: Path, *args: object, **kwargs: object) -> None:
        Path(destination_path).write_bytes(b"destination created concurrently")
        real_link(source_path, destination_path, *args, **kwargs)

    monkeypatch.setattr(media_plumbing.os, "link", create_destination_race)
    with pytest.raises(FileExistsError):
        finalize_part(raced_tmp, raced_final)
    assert raced_final.read_bytes() == b"destination created concurrently"
    assert raced_tmp.read_bytes() == b"temporary race bytes"

