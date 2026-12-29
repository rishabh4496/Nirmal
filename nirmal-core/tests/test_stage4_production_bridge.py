"""Regression coverage for the Stage 4 verified production bridge.

These tests exercise the publication boundary only. They do not claim to run
Stage 2 inference or produce restored frame artifacts.
"""

from __future__ import annotations

import hashlib
from fractions import Fraction
from pathlib import Path

import pytest

from nirmal.muxer import verified as gate
from nirmal.muxer.frame_mux import (
    FrameMuxConfig,
    FrameMuxContractError,
    FrameMuxResult,
    FrameMuxStatus,
    ReplacementFrameStore,
    mux_video_with_replacements,
)
from nirmal.muxer.verified import VerifiedAssemblyRejectedError
from nirmal.verifier import (
    CheckStatus,
    MetricCheck,
    RetryRecommendation,
    VerificationResult,
    VerificationStatus,
)


class _IndexedStore(ReplacementFrameStore):
    """Expose replacement coverage without fabricating restored frame data."""

    @property
    def frame_indices(self) -> tuple[int, ...]:
        return (0, 1)


def _passing_verification(source_sha256: str) -> VerificationResult:
    metrics = {
        name: MetricCheck(CheckStatus.PASS, value=0.0, threshold=1.0)
        for name in gate.REQUIRED_VERIFICATION_METRICS
    }
    return VerificationResult(
        status=VerificationStatus.PASS,
        metrics=metrics,
        frame_count=2,
        retry=RetryRecommendation(
            recommended=False,
            retries_used=0,
            max_retries=0,
            reason="no retry needed",
        ),
        start_frame=0,
        source_sha256=source_sha256,
    )


def test_source_change_during_mux_blocks_stage4_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mkv"
    source.write_bytes(b"verified source bytes")
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path / "restored.mkv"
    observed_configs: list[FrameMuxConfig] = []
    observed_outputs: list[str] = []

    def change_source_while_muxing(**kwargs: object) -> FrameMuxResult:
        observed_configs.append(kwargs["config"])  # type: ignore[arg-type]
        observed_outputs.append(str(kwargs["output_path"]))
        source.write_bytes(b"source changed after verification")
        pre_publish_check = kwargs["pre_publish_check"]
        assert callable(pre_publish_check)
        try:
            pre_publish_check()
        except VerifiedAssemblyRejectedError as exc:
            return FrameMuxResult(
                status=FrameMuxStatus.FAILED,
                output_path=None,
                source_path=str(source),
                total_video_frames=2,
                replaced_frame_count=2,
                passthrough_frame_count=0,
                video_reencoded=True,
                clean_passthrough_packet_copied=False,
                source_video_codec="h264",
                output_video_codec="h264",
                audio_streams_copied=1,
                subtitle_streams_copied=0,
                metadata_preserved=True,
                timeline_verified=True,
                error_code=exc.code,
                error_message=exc.message,
            )
        raise AssertionError("source identity mismatch must stop publication")

    monkeypatch.setattr(gate, "mux_video_with_replacements", change_source_while_muxing)
    config = FrameMuxConfig(
        preserve_audio=True,
        preserve_subtitles=True,
        expected_clean_ranges=((2, 4),),
    )

    with pytest.raises(VerifiedAssemblyRejectedError) as exc_info:
        gate.assemble_verified_output(
            source,
            output,
            _IndexedStore(),
            _passing_verification(source_sha256),
            source_sha256=source_sha256,
            config=config,
        )

    assert exc_info.value.code == "verification_source_mismatch"
    assert not output.exists()
    assert observed_outputs == [str(output)]
    assert observed_configs == [config]
    assert observed_configs[0].preserve_audio is True
    assert observed_configs[0].expected_clean_ranges == ((2, 4),)


def test_gate_passes_resolved_source_path_to_mux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "real-source.mkv"
    target.write_bytes(b"verified source bytes")
    nested = tmp_path / "nested"
    nested.mkdir()
    alias = nested / ".." / target.name

    observed: list[Path] = []

    def record_source(**kwargs: object) -> FrameMuxResult:
        observed.append(Path(kwargs["source_path"]))
        return FrameMuxResult(
            status=FrameMuxStatus.COMPLETED,
            output_path=str(kwargs["output_path"]),
            source_path=str(kwargs["source_path"]),
            total_video_frames=2,
            replaced_frame_count=2,
            passthrough_frame_count=0,
            video_reencoded=True,
            clean_passthrough_packet_copied=False,
            source_video_codec="h264",
            output_video_codec="h264",
            audio_streams_copied=0,
            subtitle_streams_copied=0,
            metadata_preserved=True,
            timeline_verified=True,
        )

    monkeypatch.setattr(gate, "mux_video_with_replacements", record_source)
    source_digest = hashlib.sha256(target.read_bytes()).hexdigest()
    gate.assemble_verified_output(
        alias,
        tmp_path / "out.mkv",
        _IndexedStore(),
        _passing_verification(source_digest),
        source_sha256=source_digest,
        config=FrameMuxConfig(),
    )

    assert observed == [target.resolve()]


def test_muxer_runs_pre_publish_check_before_atomic_publication(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    source = tmp_path / "source-vfr.mkv"
    target = tmp_path / "output-vfr.mkv"

    with av.open(str(source), mode="w") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.cctx.width = 48
        stream.cctx.height = 32
        stream.cctx.pix_fmt = "yuv420p"
        stream.cctx.options = {"preset": "ultrafast", "crf": "0"}
        stream.cctx.time_base = Fraction(1, 1000)
        for index, pts in enumerate((0, 40, 120)):
            pixels = np.full((32, 48, 3), 48 + index * 32, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    checks: list[str] = []
    progress: list[int] = []

    def reject_before_publish() -> None:
        assert progress == [1, 2, 3]
        checks.append("called")
        raise FrameMuxContractError("test publication guard", code="test_publication_guard")

    def record_progress(total: int, _replaced: int) -> None:
        progress.append(total)

    with ReplacementFrameStore(expected_hw=(32, 48)) as replacements:
        result = mux_video_with_replacements(
            source_path=source,
            output_path=target,
            replacements=replacements,
            config=FrameMuxConfig(codec_options=(("preset", "ultrafast"), ("crf", "0"))),
            pre_publish_check=reject_before_publish,
            progress_callback=record_progress,
        )

    assert result.status is FrameMuxStatus.FAILED
    assert result.error_code == "test_publication_guard"
    assert checks == ["called"]
    assert progress == [1, 2, 3]
    assert result.total_video_frames == 3
    assert result.replaced_frame_count == 0
    assert not target.exists()
    assert list(tmp_path.glob(".*.partial.mkv")) == []
