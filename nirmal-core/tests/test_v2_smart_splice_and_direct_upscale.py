from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nirmal.api import v2_executor as executor_module
from nirmal.api.v2_executor import ProductionV2Executor, _ExecutionError, _media_info
from nirmal.core.models import Quality
from nirmal.core.models_v2 import OutputSettings
from nirmal.muxer.frame_mux import FrameMuxConfig, ReplacementFrameStore
from nirmal.muxer.verified import VerifiedAssemblyRejectedError
from nirmal.verifier import CheckStatus, MetricCheck, RetryRecommendation, VerificationResult, VerificationStatus


def _output_settings(root: Path, **extra: object) -> OutputSettings:
    return OutputSettings.model_validate({
        "output_root": str(root),
        "container": "auto",
        "codec": "h264",
        "quality": Quality.SAME_AS_SOURCE,
        "color_policy": "sdr_bt709_only",
        **extra,
    })


@pytest.mark.parametrize("splice_mode", ["auto", "smart_gop", "full_reencode"])
def test_output_settings_round_trip_splice_modes_without_changing_auto_snapshot(tmp_path: Path, splice_mode: str) -> None:
    settings = _output_settings(tmp_path, splice_mode=splice_mode)
    dumped = settings.model_dump()

    assert settings.splice_mode == splice_mode
    assert ("splice_mode" not in dumped) is (splice_mode == "auto")
    if splice_mode != "auto":
        assert dumped["splice_mode"] == splice_mode


def test_output_settings_defaults_splice_mode_to_auto_and_rejects_unknown_modes(tmp_path: Path) -> None:
    assert _output_settings(tmp_path).splice_mode == "auto"
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _output_settings(tmp_path, splice_mode="copy_whatever")


@pytest.mark.parametrize("clean_packets_copied, expect_nvenc", [(True, False), (False, True)])
def test_assemble_restored_preserves_packet_copy_and_reports_splice_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clean_packets_copied: bool,
    expect_nvenc: bool,
) -> None:
    from nirmal.muxer import frame_mux

    @dataclass(frozen=True, slots=True)
    class SpliceFrameMuxConfig(FrameMuxConfig):
        splice_mode: str = "auto"

    monkeypatch.setattr(frame_mux, "FrameMuxConfig", SpliceFrameMuxConfig)
    seen: dict[str, object] = {}
    encoded: list[Path] = []

    def assemble(_source, destination, _replacements, _results, **kwargs):
        seen["config"] = kwargs["config"]
        Path(destination).write_bytes(b"muxed")
        return SimpleNamespace(
            ok=True,
            total_video_frames=4,
            replaced_frame_count=1,
            passthrough_frame_count=3,
            audio_streams_copied=1,
            timeline_verified=True,
            clean_passthrough_packet_copied=clean_packets_copied,
            packet_copied_frame_count=3,
            reencoded_frame_count=1,
            fallback_reasons=("test fallback",),
            details={"smart_splice": {"clean_gop_ranges": ((0, 2),)}},
        )

    class Store:
        assemble_verified_output = staticmethod(assemble)

    executor = object.__new__(ProductionV2Executor)
    executor._bindings = Store()
    executor._encoder_args = lambda _ctx, *, stage: ["-c:v", "h264_nvenc"]  # type: ignore[method-assign]
    executor._color_args = lambda _info: []  # type: ignore[method-assign]

    def fake_ffmpeg(_ctx, command, **_kwargs):
        path = Path(command[-1])
        path.write_bytes(b"encoded")
        encoded.append(path)

    executor._run_ffmpeg_with_encoder_fallback = fake_ffmpeg  # type: ignore[method-assign]
    ctx = SimpleNamespace(
        request={"output": {"codec": "h264", "quality": "same_as_source", "splice_mode": "smart_gop"}},
        mode="restore_only",
        source=tmp_path / "source.mp4",
        control=SimpleNamespace(stop_requested=lambda: False),
        telemetry=SimpleNamespace(report=lambda *_args, **_kwargs: None),
        metrics={},
    )
    source_info = SimpleNamespace(frame_count=4, color={})
    restore = SimpleNamespace(replacements=None, results=(), source_sha256="a" * 64, replacement_sha256={}, clean_ranges=())
    destination = tmp_path / "output.mp4"

    assembly = executor._assemble_restored(ctx, source_info, restore, destination, intermediate_output=False, stage="assemble")

    config = seen["config"]
    assert isinstance(config, SpliceFrameMuxConfig)
    assert config.splice_mode == "smart_gop"
    assert bool(encoded) is expect_nvenc
    assert assembly["clean_passthrough_packet_copied"] is clean_packets_copied
    assert assembly["packet_copied_frame_count"] == 3
    assert assembly["reencoded_frame_count"] == 1
    assert assembly["fallback_reasons"] == ("test fallback",)
    assert assembly["smart_splice"]["clean_gop_ranges"] == ((0, 2),)
    assert ctx.metrics["assembly"] == assembly


def _write_clip(path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y", "-f", "lavfi", "-i",
            "testsrc2=size=16x16:rate=2:duration=2", "-frames:v", "4", "-c:v", "libx264",
            "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _passing_verification(source_sha256: str, start: int = 1) -> VerificationResult:
    metrics = {
        name: MetricCheck(CheckStatus.PASS, value=0.0, threshold=1.0)
        for name in ("residual_mosaic_fraction", "sharpness_gain", "temporal_excess", "seam_edge_excess")
    }
    return VerificationResult(
        status=VerificationStatus.PASS,
        metrics=metrics,
        frame_count=1,
        retry=RetryRecommendation(recommended=False, retries_used=0, max_retries=0, reason="test pass"),
        start_frame=start,
        source_sha256=source_sha256,
    )


class _PipelineStore:
    def __init__(self) -> None:
        self.stage_metadata: list[dict[str, object]] = []
        self.job_metrics: dict[str, object] | None = None

    def complete_v2_stage(self, _job_id, _stage, metadata):
        self.stage_metadata.append(metadata)

    def commit_v2_output(self, _job_id, *, verification, publish, metrics):
        self.job_metrics = metrics
        return "completed"


class _Telemetry:
    skipped_frames = 0
    reconstructed_frames = 1

    def report(self, *_args, **_kwargs):
        return None

    def finish_stage(self, *_args, **_kwargs):
        return None


def _pipeline_context(tmp_path: Path, source: Path, mode: str = "restore_then_upscale") -> SimpleNamespace:
    return SimpleNamespace(
        job_id="direct-upscale-test",
        request={
            "mode": mode,
            "input_identity": {},
            "upscale": {"model_id": "fast.span", "scale": {"kind": "factor", "value": 2.0}},
            "output": {"overwrite": "reject"},
        },
        mode=mode,
        source=source,
        output=tmp_path / "final.mp4",
        workdir=tmp_path / "work",
        control=SimpleNamespace(stop_requested=lambda: False, boundary=lambda *_args: None, check=lambda *_args, **_kwargs: None),
        telemetry=_Telemetry(),
        stages=("scan", "restore", "verify", "upscale", "assemble", "output_verify"),
        candidates=[],
        metrics={},
    )


def _restore_outcome(source: Path, replacement_index: int = 1, *, clean_ranges=(), digest_override: str | None = None):
    info = _media_info(source)
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    replacements = ReplacementFrameStore(
        expected_hw=(info.height, info.width),
        expected_frame_count=info.frame_count,
        max_memory_frames=0,
        max_memory_bytes=0,
    )
    pixels = np.full((info.height, info.width, 3), 173, dtype=np.uint8)
    replacements.put(replacement_index, pixels)
    replacement_sha = replacements.frame_sha256(replacement_index)
    return executor_module._RestoreOutcome(
        replacements=replacements,
        results=(_passing_verification(source_sha256, replacement_index),),
        source_sha256=source_sha256,
        replacement_sha256={replacement_index: digest_override or replacement_sha},
        clean_ranges=tuple(clean_ranges),
    )


def _pipeline_executor(restore, run_upscale, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = _PipelineStore()
    executor = object.__new__(ProductionV2Executor)
    executor._store = store
    executor._run_restoration = lambda _ctx, _info: restore  # type: ignore[method-assign]
    executor._run_upscale = run_upscale  # type: ignore[method-assign]
    executor._verify_input_identity = lambda *_args: None  # type: ignore[method-assign]
    def final_mux(_ctx, _upscaled, _source_info, destination, **_kwargs):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(b"upscaled")

    def apply_subtitles(_ctx, _video, destination):
        Path(destination).write_bytes(b"subtitled")
        return {"generated_subtitle_codec": "srt"}

    executor._final_mux_upscaled = final_mux  # type: ignore[method-assign]
    executor._apply_subtitles = apply_subtitles  # type: ignore[method-assign]
    executor._verify_output = lambda *_args, **_kwargs: {"verdict": "pass", "checks": []}  # type: ignore[method-assign]
    return executor, store


@pytest.mark.parametrize("mode", ["restore_then_upscale", "restore_then_upscale_and_subtitle"])
def test_combined_restore_upscale_feeds_source_directly_and_releases_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    source = tmp_path / "source.mp4"
    _write_clip(source)
    restore = _restore_outcome(source)
    replacement_store = restore.replacements
    observed: dict[str, object] = {}

    def run_upscale(_ctx, input_path, source_info, **kwargs):
        observed.update(input_path=input_path, source_info=source_info, kwargs=kwargs)
        return SimpleNamespace(width=source_info.width * 2, height=source_info.height * 2)

    executor, _store = _pipeline_executor(restore, run_upscale, tmp_path, monkeypatch)
    ctx = _pipeline_context(tmp_path, source, mode)

    executor._execute_pipeline(ctx)

    assert observed["input_path"] == source
    assert observed["source_info"] is not None
    assert observed["kwargs"]["restore_replacements"] is replacement_store
    assert observed["kwargs"]["restore_replacement_sha256"] == restore.replacement_sha256
    assert observed["kwargs"]["source_sha256"] == restore.source_sha256
    assert not (ctx.workdir / "restored-intermediate.mp4").exists()
    assert replacement_store._closed is True


def test_splice_metrics_reach_completion_metadata_and_job_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source.mp4"
    _write_clip(source)
    restore = _restore_outcome(source)
    assembly = {
        "clean_passthrough_packet_copied": True,
        "packet_copied_frame_count": 3,
        "reencoded_frame_count": 1,
        "fallback_reasons": (),
        "smart_splice": {"clean_gop_ranges": ((0, 2),), "clean_passthrough_packet_copied": True},
    }
    executor, store = _pipeline_executor(restore, lambda *_args, **_kwargs: None, tmp_path, monkeypatch)

    def assemble(_ctx, _info, _restore, destination, **_kwargs):
        Path(destination).write_bytes(b"assembled")
        _ctx.metrics["assembly"] = assembly
        return assembly

    executor._assemble_restored = assemble  # type: ignore[method-assign]
    ctx = _pipeline_context(tmp_path, source, "restore_only")
    ctx.stages = ("scan", "restore", "verify", "assemble", "output_verify")

    executor._execute_pipeline(ctx)

    assert store.stage_metadata[-1]["assembly"] == assembly
    assert store.job_metrics["assembly"] == assembly


@pytest.mark.parametrize("invalid_case", ["unverified", "tampered", "source_changed", "clean_range"])
def test_direct_upscale_blocks_unverified_or_tampered_restoration_and_releases_spills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_case: str,
) -> None:
    source = tmp_path / "source.mp4"
    _write_clip(source)
    restore = _restore_outcome(
        source,
        clean_ranges=((1, 1),) if invalid_case == "clean_range" else (),
        digest_override="0" * 64 if invalid_case == "tampered" else None,
    )
    replacement_store = restore.replacements
    if invalid_case == "unverified":
        restore.results = ()
    if invalid_case == "source_changed":
        restore.source_sha256 = "0" * 64
        restore.results = (_passing_verification(restore.source_sha256),)
    called = False

    def run_upscale(*_args, **_kwargs):
        nonlocal called
        called = True
        return SimpleNamespace(width=32, height=32)

    executor, _store = _pipeline_executor(restore, run_upscale, tmp_path, monkeypatch)
    ctx = _pipeline_context(tmp_path, source)

    with pytest.raises((VerifiedAssemblyRejectedError, _ExecutionError)):
        executor._execute_pipeline(ctx)

    assert called is False
    assert replacement_store._closed is True


def test_direct_upscale_uses_exact_rgb_replacements_and_reclaims_spills_after_each_part(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nirmal.upscale.contract import FrameOutput

    source = tmp_path / "source.mp4"
    _write_clip(source)
    info = _media_info(source)
    replacements = ReplacementFrameStore(
        expected_hw=(info.height, info.width),
        expected_frame_count=info.frame_count,
        max_memory_frames=0,
        max_memory_bytes=0,
        spill_dir=tmp_path / "restore-spills",
    )
    dirty_pixels = {
        1: np.full((info.height, info.width, 3), 211, dtype=np.uint8),
        3: np.full((info.height, info.width, 3), 37, dtype=np.uint8),
    }
    for frame_index, pixels in dirty_pixels.items():
        replacements.put(frame_index, pixels)
    spill_paths = {index: entry.path for index, entry in replacements._spilled.items()}
    seen: dict[int, np.ndarray] = {}
    finish_spill_snapshots: list[dict[int, bool]] = []

    class Adapter:
        def __init__(self, geometry):
            self.geometry = geometry

        def capabilities(self):
            return SimpleNamespace(scale_factors=(2.0,), device="cpu", precision="fp32")

        def process_window(self, frames, _window, identities):
            identity = identities[0]
            seen[identity.index] = np.array(frames[0], copy=True)
            scaled = np.repeat(np.repeat(frames[0], 2, axis=0), 2, axis=1)
            return [FrameOutput(identity, scaled, self.geometry)]

    class Encoder:
        def __init__(self, path, *_args):
            self.path = path
            self.encoded = []

        def encode(self, pixels, _pts):
            self.encoded.append(np.array(pixels, copy=True))

        def close(self):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(b"part")

        def abort(self):
            self.path.unlink(missing_ok=True)

    monkeypatch.setattr(executor_module, "_PartEncoder", Encoder)
    runtime = SimpleNamespace(upscale_status=lambda _model_id: SimpleNamespace(available=True, weights_root=None))
    bindings = SimpleNamespace(create_upscaler=lambda _model_id, _weights_root, geometry, **_kwargs: Adapter(geometry))
    executor = object.__new__(ProductionV2Executor)
    executor._runtime = runtime
    executor._bindings = bindings
    fingerprints: list[str] = []

    def prepare_parts(_ctx, ranges, _info, fingerprint, _root):
        fingerprints.append(fingerprint)
        return [{"reused": False, "part": None} for _ in ranges]

    def start_part(_ctx, index, start, end, _info, _prepared):
        return {"part_index": index, "start_frame": start, "end_frame": end, "part_id": f"part-{index}", "output_relpath": f"part-{index}.mp4"}

    def finish_part(_ctx, encoder, part, root, *_args):
        encoder.close()
        finish_spill_snapshots.append({index: path.exists() for index, path in spill_paths.items()})
        return root / part["output_relpath"]

    executor._prepare_parts = prepare_parts  # type: ignore[method-assign]
    executor._start_part = start_part  # type: ignore[method-assign]
    executor._finish_part = finish_part  # type: ignore[method-assign]
    executor._store = SimpleNamespace(complete_v2_stage=lambda *_args, **_kwargs: None)
    request = {
        "upscale": {"model_id": "fast.span", "scale": {"kind": "factor", "value": 2.0}},
        "segmentation": {"enabled": True, "target_part_duration_seconds": 1},
        "output": {"temp_root": str(tmp_path / "parts")},
    }
    ctx = SimpleNamespace(
        request=request,
        job_id="upscale-parts",
        source=source,
        output=tmp_path / "out.mp4",
        control=SimpleNamespace(stop_requested=lambda: False, boundary=lambda *_args: None, check=lambda *_args, **_kwargs: None),
        telemetry=_Telemetry(),
        workdir=tmp_path / "work",
        metrics={},
    )
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    replacement_hashes = {index: replacements.frame_sha256(index) for index in dirty_pixels}
    monkeypatch.setattr(executor_module, "_sha256_file", lambda *_args, **_kwargs: pytest.fail("direct upscale rehashed the source"))
    monkeypatch.setattr(executor_module, "_media_info", lambda *_args, **_kwargs: pytest.fail("direct upscale reprobed the source"))

    executor._run_upscale(
        ctx,
        source,
        info,
        restore_replacements=replacements,
        restore_replacement_sha256=replacement_hashes,
        source_sha256=source_sha256,
    )

    import av
    from av.video.reformatter import Colorspace

    with av.open(str(source), mode="r") as container:
        source_frames = [
            frame.reformat(format="rgb24", src_colorspace=Colorspace.ITU709, dst_colorspace=Colorspace.ITU709).to_ndarray()
            for frame in container.decode(video=0)
        ]
    assert np.array_equal(seen[0], source_frames[0])
    assert np.array_equal(seen[1], dirty_pixels[1])
    assert np.array_equal(seen[2], source_frames[2])
    assert np.array_equal(seen[3], dirty_pixels[3])
    assert finish_spill_snapshots == [{1: True, 3: True}, {1: False, 3: True}]
    assert all(not path.exists() for path in spill_paths.values())
    replacements.close()

    def replay(replacement_hashes: dict[int, str]) -> None:
        replay_store = ReplacementFrameStore(
            expected_hw=(info.height, info.width),
            expected_frame_count=info.frame_count,
            max_memory_frames=2,
        )
        for frame_index, pixels in dirty_pixels.items():
            replay_store.put(frame_index, pixels)
        executor._run_upscale(
            ctx,
            source,
            info,
            restore_replacements=replay_store,
            restore_replacement_sha256=replacement_hashes,
            source_sha256=source_sha256,
        )
        replay_store.close()

    replay({3: replacement_hashes[3], 1: replacement_hashes[1]})
    replay({1: replacement_hashes[1], 3: replacement_hashes[3]})
    replay({1: replacement_hashes[1], 3: "c" * 64})
    assert len(fingerprints) == 4
    assert fingerprints[1] == fingerprints[2]
    assert fingerprints[1] != fingerprints[3]


def test_direct_replacement_fingerprint_sorts_indices_and_changes_with_any_digest() -> None:
    digest_a = "a" * 64
    digest_b = "b" * 64

    first = executor_module._replacement_digest_fingerprint({3: digest_b, 1: digest_a})
    reordered = executor_module._replacement_digest_fingerprint({1: digest_a, 3: digest_b})
    changed = executor_module._replacement_digest_fingerprint({1: digest_a, 3: "c" * 64})

    assert first == reordered
    assert first != changed


def test_output_verification_detects_clean_gop_packet_loss_after_mux_or_subtitle_remux(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.mp4"
    copied = tmp_path / "copied.mp4"
    reencoded = tmp_path / "reencoded.mp4"
    _write_clip(source)
    subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(source), "-c", "copy", str(copied)], check=True, capture_output=True, text=True, timeout=60)
    subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(source), "-c:v", "libx264", "-crf", "35", "-an", str(reencoded)], check=True, capture_output=True, text=True, timeout=60)
    source_info = _media_info(source)
    executor = object.__new__(ProductionV2Executor)
    ctx = SimpleNamespace(
        source=source,
        output=tmp_path / "final.mp4",
        control=SimpleNamespace(stop_requested=lambda: False),
        telemetry=_Telemetry(),
    )
    splice_details = {"clean_passthrough_packet_copied": True, "clean_gop_ranges": ((0, source_info.frame_count - 1),)}

    copied_result = executor._verify_output(ctx, copied, source_info, (source_info.width, source_info.height), None, smart_splice_details=splice_details)
    reencoded_result = executor._verify_output(ctx, reencoded, source_info, (source_info.width, source_info.height), None, smart_splice_details=splice_details)

    copied_check = next(item for item in copied_result["checks"] if item["name"] == "clean_gop_packets_preserved")
    reencoded_check = next(item for item in reencoded_result["checks"] if item["name"] == "clean_gop_packets_preserved")
    assert copied_check["verdict"] == "pass"
    assert reencoded_check["verdict"] == "fail"
    assert reencoded_result["verdict"] == "fail"


def test_packet_payload_normalizer_falls_back_when_smart_splice_helper_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    annex_b = b"\x00\x00\x00\x01\x65abc\x00\x00\x01\x41xyz"
    avcc = b"\x00\x00\x00\x04\x65abc\x00\x00\x00\x04\x41xyz"

    def missing_helper(module: str):
        if module == "nirmal.muxer.smart_splice":
            raise ImportError("lane 1 helper has not merged")
        return __import__(module)

    monkeypatch.setattr(executor_module.importlib, "import_module", missing_helper)

    assert executor_module._normalized_packet_payload_sha256(annex_b, is_annexb=True) == executor_module._normalized_packet_payload_sha256(avcc)


def test_packet_payload_normalizer_uses_smart_splice_helper_when_importable(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def normalize(codec_name, payload, *, is_annexb, nal_length_size):
        seen.update(codec_name=codec_name, payload=payload, is_annexb=is_annexb, nal_length_size=nal_length_size)
        return "normalized-hash"

    monkeypatch.setattr(
        executor_module.importlib,
        "import_module",
        lambda _module: SimpleNamespace(normalize_packet_payload_sha256=normalize),
    )

    result = executor_module._normalized_packet_payload_sha256(b"packet", "hevc", is_annexb=True, nal_length_size=2)

    assert result == "normalized-hash"
    assert seen == {"codec_name": "hevc", "payload": b"packet", "is_annexb": True, "nal_length_size": 2}
