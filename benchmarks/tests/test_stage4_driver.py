"""Fixture-only coverage for the Stage 4 benchmark adapter, not media evidence."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import benchmark_schema

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
NIRMAL_CORE = REPOSITORY_ROOT / "nirmal-core"
if str(NIRMAL_CORE) not in sys.path:
    sys.path.insert(0, str(NIRMAL_CORE))

import run_stage4_assembly as driver
from nirmal.muxer.frame_mux import FrameMuxContractError, FrameMuxResult, FrameMuxStatus
from nirmal.muxer import verified


FIXTURE_FRAME = bytes((12, 34, 56) * 4)
FIXTURE_METRICS = {
    "residual_mosaic_fraction": {"status": "pass", "value": 0.0, "threshold": 0.05, "reason": None},
    "sharpness_gain": {"status": "pass", "value": 0.4, "threshold": 0.2, "reason": None},
    "temporal_excess": {"status": "pass", "value": 0.01, "threshold": 0.05, "reason": None},
    "seam_edge_excess": {"status": "pass", "value": 0.01, "threshold": 0.05, "reason": None},
}


def _write_fixture_checkpoint(source: Path, frame_dir: Path, *, frame: bytes = FIXTURE_FRAME) -> Path:
    """Write synthetic test-only inputs; never used as a benchmark record."""
    frame_dir.mkdir()
    frame_path = frame_dir / "frame_00000000.rgb"
    frame_path.write_bytes(frame)
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    checkpoint = {
        "checkpoint_version": 1,
        "complete": True,
        "span_count": 1,
        "verified_span_count": 1,
        "verified_frame_count": 1,
        "source_sha256": source_sha256,
        "replacement_sha256_by_frame": {"0": hashlib.sha256(frame).hexdigest()},
        "thresholds_calibrated": False,
        "results": [
            {
                "status": "pass",
                "frame_count": 1,
                "start_frame": 0,
                "end_frame": 0,
                "source_sha256": source_sha256,
                "thresholds_calibrated": False,
                "metrics": FIXTURE_METRICS,
                "retry": {
                    "recommended": False,
                    "retries_used": 0,
                    "max_retries": 2,
                    "reason": "fixture report: no retry recommended",
                },
            }
        ],
    }
    report = frame_dir.parent / "fixture-stage3-checkpoint.json"
    report.write_text(json.dumps(checkpoint), encoding="utf-8")
    return report


def _completed_mux(source: Path, output: Path) -> FrameMuxResult:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"fixture mux output")
    return FrameMuxResult(
        status=FrameMuxStatus.COMPLETED,
        output_path=str(output),
        source_path=str(source),
        total_video_frames=4,
        replaced_frame_count=1,
        passthrough_frame_count=3,
        video_reencoded=True,
        clean_passthrough_packet_copied=False,
        source_video_codec="fixture-codec",
        output_video_codec="fixture-output-codec",
        audio_streams_copied=0,
        subtitle_streams_copied=0,
        metadata_preserved=False,
        timeline_verified=True,
    )


def _write_synthetic_mp4(path: Path) -> None:
    """Generate synthetic test media for the unattested-checkpoint adversarial case."""
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    with av.open(str(path), mode="w") as container:
        video = container.add_stream("libx264", rate=25)
        video.codec_context.width = 16
        video.codec_context.height = 16
        video.codec_context.pix_fmt = "yuv420p"
        video.codec_context.options = {"preset": "ultrafast", "crf": "23"}
        video.codec_context.time_base = Fraction(1, 1000)
        for index in range(3):
            frame = av.VideoFrame.from_ndarray(
                np.full((16, 16, 3), 40 + index * 20, dtype=np.uint8),
                format="rgb24",
            )
            frame.pts = index * 40
            frame.time_base = Fraction(1, 1000)
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)


def test_no_inputs_emits_only_a_gated_not_run_record(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert driver.main([]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["case_id"] == driver.CASE_ID
    assert payload["status"] == "not_run"
    assert payload["execution_state"] == "gated"
    assert "--stage3-report" in payload["notes"][0]
    assert not list(tmp_path.iterdir())


def test_fixture_checkpoint_and_stage2_spill_call_verified_assembly_and_preserve_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This uses explicitly synthetic, noncanonical files and a stub muxer. It
    # exercises the real Stage 4 verification gate without claiming a media run.
    source = tmp_path / "fixture-source.bin"
    source.write_bytes(b"synthetic source fixture")
    frame_dir = tmp_path / "fixture-stage2-spills"
    report = _write_fixture_checkpoint(source, frame_dir)
    checkpoint = json.loads(report.read_text(encoding="utf-8"))
    assert "span_id" not in checkpoint["results"][0]
    output = tmp_path / "fixture-output.mkv"
    monkeypatch.setattr(driver, "probe_video_stream", lambda _source: SimpleNamespace(width=2, height=2))
    calls: list[dict[str, object]] = []

    def fixture_mux(**kwargs):
        calls.append({
            "config": kwargs["config"],
            "replacement_sha256": kwargs["replacements"].frame_sha256(0),
            "source_path": kwargs["source_path"],
            "output_path": kwargs["output_path"],
        })
        return _completed_mux(Path(kwargs["source_path"]), Path(kwargs["output_path"]))

    monkeypatch.setattr(verified, "mux_video_with_replacements", fixture_mux)
    payload, result = driver.run_stage4_assembly(
        source_path=source,
        replacement_dir=frame_dir,
        stage3_report=report,
        output_path=output,
    )

    assert result.ok
    assert len(calls) == 1
    assert calls[0]["config"] == driver.FrameMuxConfig()
    assert calls[0]["replacement_sha256"] == hashlib.sha256(FIXTURE_FRAME).hexdigest()
    assert payload["status"] == "completed"
    assert payload["total_video_frames"] == 4
    assert payload["replaced_frame_count"] == 1
    assert payload["timing"]["stage4_assembly_seconds"] >= 0
    assert payload["settings"]["stage3_thresholds_calibrated"] is False
    assert payload["settings"]["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert payload["settings"]["stage3_report_sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert payload["settings"]["stage3_span_ranges"] == [[0, 0]]
    assert payload["measurement_scope"] == driver.STAGE4_DIAGNOSTIC_SCOPE
    with pytest.raises(
        benchmark_schema.BenchmarkValidationError,
        match="cannot be reported as measured product performance",
    ):
        benchmark_schema.parse_stage_result("stage4_assemble", payload)
    assert (frame_dir / "frame_00000000.rgb").read_bytes() == FIXTURE_FRAME


def test_handwritten_pass_checkpoint_can_only_emit_diagnostic_scope(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A synthetic MP4 plus a hand-written PASS checkpoint exercises the actual
    # Stage 4 mux path. It is test input only and does not represent Stage 2/3
    # output or product performance.
    source = tmp_path / "synthetic-source.mp4"
    _write_synthetic_mp4(source)
    frame = bytes((80, 90, 100) * (16 * 16))
    frame_dir = tmp_path / "handwritten-stage2-spills"
    report = _write_fixture_checkpoint(source, frame_dir, frame=frame)
    output = tmp_path / "synthetic-output.mkv"
    result_json = tmp_path / "diagnostic-result.json"

    assert driver.main([
        "--source", str(source),
        "--replacement-dir", str(frame_dir),
        "--stage3-report", str(report),
        "--output", str(output),
        "--result-json", str(result_json),
    ]) == 0

    cli_result = json.loads(capsys.readouterr().out)
    payload = json.loads(result_json.read_text(encoding="utf-8"))
    assert output.is_file()
    assert payload["status"] == "completed"
    assert cli_result["execution_state"] == "diagnostic_only"
    assert cli_result["measurement_scope"] == driver.STAGE4_DIAGNOSTIC_SCOPE
    assert "execution_state" not in payload
    with pytest.raises(
        benchmark_schema.BenchmarkValidationError,
        match="cannot be reported as measured product performance",
    ):
        benchmark_schema.parse_stage_result("stage4_assemble", payload)


def test_source_hash_mismatch_is_gated_before_mux(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Synthetic test evidence intentionally carries another source's digest.
    source = tmp_path / "fixture-source.bin"
    source.write_bytes(b"synthetic source fixture")
    frame_dir = tmp_path / "fixture-stage2-spills"
    report = _write_fixture_checkpoint(source, frame_dir)
    checkpoint = json.loads(report.read_text(encoding="utf-8"))
    checkpoint["source_sha256"] = "b" * 64
    checkpoint["results"][0]["source_sha256"] = "b" * 64
    report.write_text(json.dumps(checkpoint), encoding="utf-8")
    monkeypatch.setattr(driver, "probe_video_stream", lambda _source: SimpleNamespace(width=2, height=2))
    monkeypatch.setattr(verified, "mux_video_with_replacements", lambda **_kwargs: pytest.fail("mux must not run"))

    with pytest.raises(driver.Stage4BenchmarkPrerequisiteError, match="does not match"):
        driver.run_stage4_assembly(
            source_path=source,
            replacement_dir=frame_dir,
            stage3_report=report,
            output_path=tmp_path / "fixture-output.mkv",
        )


def test_fixture_replacement_digest_mismatch_is_gated_before_mux(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Synthetic report and spill bytes disagree, so the safe assembly API is never reached.
    source = tmp_path / "fixture-source.bin"
    source.write_bytes(b"synthetic source fixture")
    frame_dir = tmp_path / "fixture-stage2-spills"
    report = _write_fixture_checkpoint(source, frame_dir)
    (frame_dir / "frame_00000000.rgb").write_bytes(bytes((99, 98, 97) * 4))
    monkeypatch.setattr(driver, "probe_video_stream", lambda _source: SimpleNamespace(width=2, height=2))
    monkeypatch.setattr(verified, "mux_video_with_replacements", lambda **_kwargs: pytest.fail("mux must not run"))

    with pytest.raises(FrameMuxContractError, match="sha256 does not match"):
        driver.run_stage4_assembly(
            source_path=source,
            replacement_dir=frame_dir,
            stage3_report=report,
            output_path=tmp_path / "fixture-output.mkv",
        )


def test_stage3_digest_indices_must_match_the_explicit_span_ranges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "fixture-source.bin"
    source.write_bytes(b"synthetic source fixture")
    frame_dir = tmp_path / "fixture-stage2-spills"
    report = _write_fixture_checkpoint(source, frame_dir)
    checkpoint = json.loads(report.read_text(encoding="utf-8"))
    checkpoint["replacement_sha256_by_frame"] = {"1": "a" * 64}
    report.write_text(json.dumps(checkpoint), encoding="utf-8")
    monkeypatch.setattr(verified, "mux_video_with_replacements", lambda **_kwargs: pytest.fail("mux must not run"))

    with pytest.raises(driver.Stage4BenchmarkPrerequisiteError, match="exactly match verified span coverage"):
        driver.run_stage4_assembly(
            source_path=source,
            replacement_dir=frame_dir,
            stage3_report=report,
            output_path=tmp_path / "fixture-output.mkv",
        )


@pytest.mark.parametrize("remove_value", [False, True], ids=["null-value", "missing-value"])
def test_pass_metric_requires_a_numeric_value(
    tmp_path: Path,
    remove_value: bool,
) -> None:
    source = tmp_path / "fixture-source.bin"
    source.write_bytes(b"synthetic source fixture")
    frame_dir = tmp_path / "fixture-stage2-spills"
    report = _write_fixture_checkpoint(source, frame_dir)
    checkpoint = json.loads(report.read_text(encoding="utf-8"))
    metric = checkpoint["results"][0]["metrics"]["sharpness_gain"]
    if remove_value:
        del metric["value"]
    else:
        metric["value"] = None
    report.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(driver.Stage4BenchmarkPrerequisiteError, match="must have a value"):
        driver._load_stage3_checkpoint(
            report,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        )


def test_stage3_retry_count_cannot_exceed_max_retries(tmp_path: Path) -> None:
    source = tmp_path / "fixture-source.bin"
    source.write_bytes(b"synthetic source fixture")
    frame_dir = tmp_path / "fixture-stage2-spills"
    report = _write_fixture_checkpoint(source, frame_dir)
    checkpoint = json.loads(report.read_text(encoding="utf-8"))
    checkpoint["results"][0]["retry"]["retries_used"] = 3
    report.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(driver.Stage4BenchmarkPrerequisiteError, match="must not exceed max_retries"):
        driver._load_stage3_checkpoint(
            report,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        )


def test_stage3_pass_with_retry_recommended_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "fixture-source.bin"
    source.write_bytes(b"synthetic source fixture")
    frame_dir = tmp_path / "fixture-stage2-spills"
    report = _write_fixture_checkpoint(source, frame_dir)
    checkpoint = json.loads(report.read_text(encoding="utf-8"))
    checkpoint["results"][0]["retry"]["recommended"] = True
    report.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(driver.Stage4BenchmarkPrerequisiteError, match="PASS while retry is recommended"):
        driver._load_stage3_checkpoint(
            report,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        )
