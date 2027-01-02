from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import nirmal.adapters.video as video_adapter
import nirmal.api.lora as lora_module
import nirmal.convert.encoder as encoder
import nirmal.subtitles.download as download
from nirmal.adapters.video import UnsafeAdapterFormatError
from nirmal.api.jobs import GpuWorkGate
from nirmal.api.lora import NemoRunManager, create_lora_router
from nirmal.core.models_v2 import ConvertSettings
from nirmal.nemo_lora import NeMoBackend, NeMoRunRequest, NeMoWorkflow
from nirmal.subtitles import SubtitleCue, SubtitleEngineError, engine, format_srt
from nirmal.subtitles.download import DownloadTransportError


def _nemo_request() -> NeMoRunRequest:
    return NeMoRunRequest(
        workflow=NeMoWorkflow.SFT,
        backend=NeMoBackend.AUTOMODEL,
        model_id="Qwen/Qwen3-8B",
    )


def test_format_srt_collapses_internal_blank_lines_without_merging_cues() -> None:
    value = format_srt(
        [
            SubtitleCue(0.0, 1.0, "first\n\n\nsecond\r\rthird"),
            SubtitleCue(1.0, 2.0, "next cue"),
        ]
    )

    assert value == (
        "1\n00:00:00,000 --> 00:00:01,000\nfirst\nsecond\nthird\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nnext cue\n"
    )
    assert "\n\n\n" not in value


def test_subtitle_status_list_defaults_to_hashing_checkpoint_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[bool] = []

    def status(*, model_root, checkpoint, use_cache):
        seen.append(use_cache)
        return SimpleNamespace(checkpoint=checkpoint)

    monkeypatch.setattr(engine, "engine_status", status)

    statuses = engine.list_subtitle_model_statuses(model_root=tmp_path)

    assert len(statuses) == len(engine.SUPPORTED_SUBTITLE_CHECKPOINTS)
    assert seen == [False] * len(engine.SUPPORTED_SUBTITLE_CHECKPOINTS)


def test_download_checkpoint_resolves_default_model_root_at_call_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_root = tmp_path / "runtime-model-root"
    checkpoint_path = model_root / engine.CHECKPOINT
    checkpoint_path.mkdir(parents=True)
    monkeypatch.setattr(engine, "_default_subtitles_root", lambda: model_root)
    monkeypatch.setattr(engine, "_validate_local_checkpoint", lambda *_args, **_kwargs: None)

    result = download.download_checkpoint()

    assert result.status == "already_installed"
    assert result.model_path == checkpoint_path


@pytest.mark.parametrize(
    "url",
    [
        "https://user:secret@example.com/model.bin",
        "https://example.com/model.bin#fragment",
        "https://example.com/model.bin#",
        "https://example.com:8443/model.bin",
        "https://example.com:not-a-port/model.bin",
        "https://[::1/model.bin",
    ],
)
def test_require_https_rejects_credentials_fragments_and_invalid_ports(url: str) -> None:
    with pytest.raises(DownloadTransportError):
        download._require_https(url)


@pytest.mark.parametrize("url", ["https://example.com/model.bin", "https://example.com:443/model.bin"])
def test_require_https_accepts_only_default_or_explicit_443(url: str) -> None:
    download._require_https(url)


def test_checkpoint_validator_rejects_model_directory_junction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_path = tmp_path / engine.CHECKPOINT
    model_path.mkdir()
    monkeypatch.setattr(
        engine.os.path,
        "isjunction",
        lambda value: Path(value) == model_path,
        raising=False,
    )

    error = engine._validate_local_checkpoint(model_path)

    assert error is not None
    assert error[0] == "model_missing"


def test_checkpoint_validator_rejects_junction_for_a_pinned_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_path = tmp_path / engine.CHECKPOINT
    model_path.mkdir()
    spec = engine._CHECKPOINT_BY_ID[engine.CHECKPOINT]
    marker = model_path / "nirmal-revision.txt"
    marker.write_text(spec.revision, encoding="utf-8")
    artifact = model_path / "README.md"
    artifact.write_bytes(b"pinned contents")
    digest = hashlib.sha256(b"pinned contents").hexdigest()
    monkeypatch.setattr(engine, "_PINNED_FILE_SHA256", (("README.md", digest),))
    monkeypatch.setattr(
        engine.os.path,
        "isjunction",
        lambda value: Path(value) == artifact,
        raising=False,
    )

    error = engine._validate_local_checkpoint(model_path)

    assert error is not None
    assert error[0] == "artifact_missing"


def test_generate_subtitles_validates_sidecar_before_source_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        engine,
        "_probe_media",
        lambda _path: pytest.fail("media probe ran before sidecar validation"),
    )

    with pytest.raises(SubtitleEngineError) as exc_info:
        engine.generate_subtitles(
            tmp_path / "missing-source.mkv",
            sidecar_srt_path=tmp_path / "captions.txt",
        )

    assert exc_info.value.reason_code == "invalid_sidecar_path"


def test_generate_subtitles_rejects_sidecar_parent_junction_up_front(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        engine.os.path,
        "isjunction",
        lambda value: Path(value) == tmp_path,
        raising=False,
    )
    monkeypatch.setattr(
        engine,
        "_probe_media",
        lambda _path: pytest.fail("media probe ran before sidecar validation"),
    )

    with pytest.raises(SubtitleEngineError) as exc_info:
        engine.generate_subtitles(
            tmp_path / "missing-source.mkv",
            sidecar_srt_path=tmp_path / "captions.srt",
        )

    assert exc_info.value.reason_code == "unsafe_sidecar_path"


def test_probe_ignores_unparseable_ffprobe_audio_bitrates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "input.mkv"
    source.write_bytes(b"media")
    payload = {
        "format": {"duration": "1.0"},
        "streams": [
            {"codec_type": "video", "pix_fmt": "yuv420p", "width": 4, "height": 4},
            {"codec_type": "audio", "codec_name": "flac", "bit_rate": "N/A"},
            {"codec_type": "audio", "codec_name": "aac", "bit_rate": "128000"},
        ],
    }
    result = subprocess.CompletedProcess([], 0, json.dumps(payload), "")
    monkeypatch.setattr(encoder, "_run_command", lambda *_args, **_kwargs: result)

    probed = encoder._probe(source)

    assert probed.audio_bitrate == 128_000


@pytest.mark.parametrize("transfer", ["arib-std-b67", "hlg"])
def test_sdr_bt709_policy_preserves_hlg_source_tags(transfer: str) -> None:
    source = SimpleNamespace(
        color={
            "color_primaries": "bt2020",
            "color_transfer": transfer,
            "color_space": "bt2020nc",
            "color_range": "tv",
        }
    )

    assert encoder._color_params_for_policy(source, "sdr_bt709_only") == source.color


def test_quality_measurement_pads_odd_reference_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "VMAF score: 95.0", "")

    monkeypatch.setattr(encoder, "_run_command", run)

    vmaf, xpsnr = encoder._measure_quality(
        Path("encoded.mkv"),
        Path("reference.mkv"),
        {"libvmaf"},
        pad_reference=True,
    )

    assert vmaf == 95.0
    assert xpsnr is None
    filter_complex = commands[0][commands[0].index("-filter_complex") + 1]
    assert "[1:v:0]setpts=PTS-STARTPTS,pad=ceil(iw/2)*2:ceil(ih/2)*2[r]" in filter_complex


def test_real_xpsnr_measurement_accepts_odd_source_dimensions(tmp_path: Path) -> None:
    source_path = tmp_path / "odd-source.mkv"
    reference_path = tmp_path / "odd-reference.mkv"
    encoded_path = tmp_path / "odd-encoded.mkv"
    encoder._run_command(
        [
            encoder._tool("ffmpeg"),
            "-hide_banner",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=65x47:rate=2:duration=1,format=yuv444p",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "yuv444p",
            "-an",
            "-f",
            "matroska",
            str(source_path),
        ]
    )
    source = encoder._probe(source_path)
    plan = encoder.resolve_convert_plan(
        ConvertSettings(
            preset="custom",
            codec="h264",
            bit_depth=8,
            rate_mode="crf",
            crf=24,
            encoder_preference="cpu",
        ),
        available_encoders={"libx264"},
        available_filters={"xpsnr"},
        container="mkv",
    )

    encoder._extract_window(source_path, reference_path, 0.0, 1.0, source.pixel_format)
    encoder._encode_probe(
        source_path,
        encoded_path,
        plan,
        24,
        0.0,
        1.0,
        source_width=source.width,
        source_height=source.height,
    )
    _vmaf, xpsnr = encoder._measure_quality(
        encoded_path,
        reference_path,
        {"xpsnr"},
        pad_reference=encoder._needs_even_dimension_padding(
            plan.pixel_format, source.width, source.height
        ),
    )

    assert (source.width, source.height) == (65, 47)
    assert encoded_path.is_file()
    assert xpsnr is not None


def test_quality_search_uses_xpsnr_target_when_libvmaf_runtime_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source_path = tmp_path / "source.mkv"
    source_path.write_bytes(b"source")
    source = SimpleNamespace(
        duration=1.0,
        size_bytes=100,
        audio_streams=0,
        audio_bitrate=0,
        width=3,
        height=3,
        pixel_format="yuv420p",
    )
    monkeypatch.setattr(encoder, "_available_filters", lambda: {"libvmaf", "xpsnr"})
    monkeypatch.setattr(encoder, "_probe", lambda *_args, **_kwargs: source)
    monkeypatch.setattr(encoder, "_window_starts", lambda _duration: ((0.0, 1.0),))
    monkeypatch.setattr(
        encoder,
        "_extract_window",
        lambda _source, destination, *_args, **_kwargs: destination.write_bytes(b"reference"),
    )
    monkeypatch.setattr(
        encoder,
        "_encode_probe",
        lambda _source, destination, *_args, **_kwargs: destination.write_bytes(b"encoded"),
    )
    padding: list[bool] = []
    monkeypatch.setattr(
        encoder,
        "_measure_quality",
        lambda *_args, pad_reference=False, **_kwargs: (
            padding.append(pad_reference) or None,
            42.0,
        ),
    )
    targets: list[float] = []

    def bisect(low, _high, evaluate, target, **_kwargs):
        targets.append(target)
        return low, evaluate(low)

    monkeypatch.setattr(encoder, "bisect_quality_parameter", bisect)
    plan = SimpleNamespace(
        rate_mode="target_vmaf",
        target_vmaf=95.0,
        pixel_format="yuv420p",
        codec="h264",
        encoder="libx264",
    )

    result = encoder.search_optimal_crf(
        source_path,
        ConvertSettings(codec="h264", bit_depth=8, rate_mode="target_vmaf", encoder_preference="cpu"),
        workdir=tmp_path,
        plan_override=plan,
    )

    assert targets == [35.0]
    assert result.quality_metric == "xpsnr"
    assert result.estimated_xpsnr == 42.0
    assert padding == [True]


@pytest.mark.parametrize("codec", ["aac", "mp3", "ac3", "eac3", "alac"])
def test_mp4_copy_keeps_explicitly_allowlisted_audio_codecs(codec: str) -> None:
    plan = SimpleNamespace(audio_args=("-c:a", "copy"))
    source = SimpleNamespace(audio_streams=1, audio_codecs=(codec,))

    assert encoder._audio_args_for_container(plan, source, "mp4") == ("-c:a", "copy")


@pytest.mark.parametrize(
    "codec",
    [
        "wmav1",
        "wmav2",
        "adpcm_ima_wav",
        "speex",
        "mlp",
        "flac",
        "opus",
        "vorbis",
        "pcm_s16le",
        None,
    ],
)
def test_mp4_copy_transcodes_codecs_outside_the_audio_allowlist(codec: str | None) -> None:
    plan = SimpleNamespace(audio_args=("-c:a", "copy"))
    source = SimpleNamespace(audio_streams=1, audio_codecs=(codec,))

    assert encoder._audio_args_for_container(plan, source, "mp4") == (
        "-c:a",
        "aac",
        "-b:a",
        "192k",
    )


def test_binary_ffmpeg_helper_preserves_png_stdout_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    png_bytes = b"\x89PNG\r\n\x1a\nmock-png-bytes"

    class Process:
        returncode = 0
        pid = 123

        def __init__(self, *_args, **_kwargs) -> None:
            self.calls = 0

        def communicate(self, timeout=None):
            self.calls += 1
            return png_bytes, b""

    monkeypatch.setattr(encoder.subprocess, "Popen", Process)

    assert encoder._run_binary_command(["ffmpeg"], timeout_seconds=1) == png_bytes


def test_binary_ffmpeg_timeout_terminates_and_reaps_process_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminated: list[object] = []

    class Process:
        returncode = None
        pid = 123

        def __init__(self, *_args, **_kwargs) -> None:
            self.calls = 0

        def communicate(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("ffmpeg", timeout)
            return b"", b""

    def terminate(process) -> None:
        terminated.append(process)
        process.returncode = -9

    monkeypatch.setattr(encoder.subprocess, "Popen", Process)
    monkeypatch.setattr(encoder, "_terminate_process_tree", terminate)

    with pytest.raises(encoder.ConvertExecutionError, match="binary command timeout"):
        encoder._run_binary_command(["ffmpeg"], timeout_seconds=0.01)

    assert len(terminated) == 1
    assert terminated[0].calls == 2


def test_lora_run_manager_removes_record_when_executor_submit_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = SimpleNamespace(
        blockers=(),
        container_ready=True,
        nemo_rl_image=SimpleNamespace(available=True, reason=None),
        docker_cli=SimpleNamespace(path="docker"),
    )
    plan = SimpleNamespace(can_execute_locally=True, execution_blockers=(), plan_sha256="a" * 64)
    calls: list[dict[str, object]] = []

    def probe(**kwargs):
        calls.append(kwargs)
        return report

    monkeypatch.setattr(lora_module, "build_nemo_rl_plan", lambda *_args, **_kwargs: plan)

    class BrokenExecutor:
        def submit(self, *_args, **_kwargs):
            raise RuntimeError("executor rejected submission")

        def shutdown(self, **_kwargs) -> None:
            return None

    gate = GpuWorkGate()
    manager = NemoRunManager(probe=probe, gpu_gate=gate)
    manager._executor = BrokenExecutor()
    try:
        with pytest.raises(RuntimeError, match="rejected submission"):
            manager.submit(_nemo_request())
        assert manager._runs == {}
        assert calls and "container_image" in calls[0]
        assert gate.try_acquire("after-submit-failure") is True
        assert gate.release("after-submit-failure") is True
    finally:
        manager.close()


def test_create_lora_router_forwards_probe_to_run_manager() -> None:
    def probe(**_kwargs):
        raise AssertionError("probe should not run during construction")

    _router, manager = create_lora_router(probe=probe)
    try:
        assert manager._probe is probe
    finally:
        manager.close()


def test_video_adapter_path_check_rejects_parent_junction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parent = tmp_path / "junction-parent"
    parent.mkdir()
    path = parent / "adapter.safetensors"
    monkeypatch.setattr(
        video_adapter.os.path,
        "isjunction",
        lambda value: Path(value) == parent,
        raising=False,
    )

    with pytest.raises(UnsafeAdapterFormatError, match="junction"):
        video_adapter._check_not_symlink(path, allow_symlinks=False, field="adapter.path")
