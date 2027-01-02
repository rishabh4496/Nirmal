from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
import uuid
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from nirmal.api import app as api_app
from nirmal.api import capabilities
from nirmal.api import v2_executor as executor_module
from nirmal.api.jobs import GpuWorkGate
from nirmal.api.model_hub import ModelHub, create_model_hub_router
from nirmal.api.v2_executor import ProductionV2Executor, V2StageBindings, _ExecutionError
from nirmal.core.models_v2 import (
    FactorScale,
    RestorationSettings,
    SubtitleSettings,
    UpscaleSettings,
    validate_upscale_against_model,
)
from nirmal.scanner.manifest import SpanManifest
from nirmal.scanner.types import Box, FrameStamp, ScanSpan
from nirmal.verifier.stage import RetryRecommendation, VerificationResult, VerificationStatus


def _upscale_settings(*, model_id: str = "auto", scale: float = 2.0) -> UpscaleSettings:
    return UpscaleSettings.model_validate({
        "family": "fast",
        "model_id": model_id,
        "scale": {"kind": "factor", "value": scale},
        "temporal_stability": "off",
        "detail_synthesis": "balanced",
        "device_policy": "auto",
    })


def test_null_ltx_fields_are_ignored_for_both_restoration_pipelines() -> None:
    fields = {
        "ltx_strength": None,
        "ltx_window_frames": None,
        "ltx_overlap_frames": None,
        "tail_reflect_pad_frames": None,
    }
    for model_id in ("kiyo-v4", "kiyo-ltx-v1.2"):
        settings = RestorationSettings.model_validate({"model_id": model_id, **fields})
        assert settings.model_id == model_id


def test_auto_upscale_selects_first_ready_fast_model_and_allows_target_resampling(monkeypatch) -> None:
    model = SimpleNamespace(
        family="fast",
        supported_scales=(4.0,),
        temporal_stability_modes=("off",),
        detail_levels=("conservative", "balanced", "high"),
        tile_support=True,
    )

    class Package:
        def get_model(self, model_id: str):
            return model if model_id in {"fast.span", "fast.realplksr", "fast.realesrgan-x4plus"} else None

    monkeypatch.setattr(api_app, "_load_upscale_api", lambda: Package())
    available = {"fast.span": False, "fast.realplksr": True, "fast.realesrgan-x4plus": True}
    checked: list[str] = []

    def status(model_id: str):
        checked.append(model_id)
        return SimpleNamespace(state="available" if available[model_id] else "missing", available=available[model_id])

    resolved = api_app._resolve_auto_upscale(_upscale_settings(), status)
    assert resolved.model_id == "fast.realplksr"
    assert checked == ["fast.span", "fast.realplksr"]
    validate_upscale_against_model(resolved, model)
    validate_upscale_against_model(_upscale_settings(model_id="fast.span", scale=1.5), model)
    validate_upscale_against_model(_upscale_settings(model_id="fast.span", scale=2.0), model)
    assert isinstance(resolved.scale, FactorScale)

    plan = executor_module._scale_plan({"kind": "factor", "value": 2.0}, "preserve_aspect", 100, 60, 4)
    assert (plan.output_width, plan.output_height) == (200, 120)
    assert plan.output_width < 100 * 4


def test_upscaler_forwards_device_policy_ids_and_precision_when_supported() -> None:
    seen: dict[str, object] = {}

    class Adapter:
        def capabilities(self):
            return SimpleNamespace(scale_factors=(4.0,), device="cuda:0", precision="fp16")

    def create(model_id, weights_root, geometry, *, device_policy, device_ids, precision):
        seen.update(model_id=model_id, device_policy=device_policy, device_ids=device_ids, precision=precision)
        return Adapter()

    adapter = executor_module._FrameUpscaler(
        create,
        "fast.span",
        None,
        SimpleNamespace(width=320, height=180),
        None,
        None,
        device_policy="explicit",
        device_ids=["GPU-abcd"],
        precision="fp32",
    )
    assert adapter.device == "cuda:0"
    assert seen == {
        "model_id": "fast.span",
        "device_policy": "explicit",
        "device_ids": ["GPU-abcd"],
        "precision": "fp32",
    }


def test_cuda_subtitle_jobs_serialize_on_gpu_gate_and_can_publish_srt_sidecars(tmp_path: Path, monkeypatch) -> None:
    active = 0
    maximum_active = 0
    lock = threading.Lock()
    observed: list[dict[str, object]] = []

    def generate_subtitles(source: Path, **kwargs):
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
            observed.append(kwargs)
        time.sleep(0.05)
        with lock:
            active -= 1
        return SimpleNamespace(status="generated", srt="1\n00:00:00,000 --> 00:00:01,000\nhello\n")

    def mux(*, video_path: Path, subtitle_path: Path, output_path: Path, overwrite: bool):
        output_path.write_bytes(b"muxed video")
        return SimpleNamespace(
            source_video_codec="h264",
            generated_subtitle_codec="srt",
            source_subtitle_streams_preserved=True,
            video_reencoded=False,
        )

    class Store:
        def begin_v2_subtitle_execution(self, job_id: str) -> bool:
            return True

        def get_v2_job(self, job_id: str):
            return {"state": "running"}

        def commit_v2_subtitle_output(self, job_id: str, *, verification, publish):
            publish()
            return "completed"

        def fail_v2_subtitle_execution(self, job_id: str, code: str) -> None:
            raise AssertionError(f"unexpected subtitle failure: {code}")

    monkeypatch.setattr(executor_module, "mux_generated_english_subtitles", mux)
    source = tmp_path / "source.mkv"
    source.write_bytes(b"local test source")
    runtime = SimpleNamespace(subtitle_model_root=lambda: None)
    gate = GpuWorkGate()
    executor = ProductionV2Executor(Store(), runtime=runtime, gpu_gate=gate, bindings=V2StageBindings(generate_subtitles=generate_subtitles))
    executor._verify_input_identity = lambda source_path, identity: None

    async def at_boundary(job_id: str, stop_event: threading.Event) -> bool:
        return True

    executor._at_work_boundary = at_boundary

    def snapshot(name: str, device: str, sidecar: bool) -> dict:
        output = tmp_path / name
        return {
            "output_path": str(output),
            "request": {
                "source": {"path": str(source)},
                "input_identity": {},
                "subtitle_action": "generate",
                "subtitle": {
                    "checkpoint": "faster-whisper-small",
                    "device": device,
                    "vad_filter": True,
                    "source_language": "ja",
                    "task": "translate",
                    "sidecar_srt": sidecar,
                },
                "output": {"overwrite": "reject"},
            },
        }

    async def run() -> None:
        await asyncio.gather(
            executor._run_subtitle_only("one", snapshot("one.mp4", "auto", True), threading.Event()),
            executor._run_subtitle_only("two", snapshot("two.mp4", "cuda", False), threading.Event()),
        )
        assert gate.try_acquire("cpu-test-blocker")
        await executor._run_subtitle_only("cpu", snapshot("cpu.mp4", "cpu", False), threading.Event())
        assert gate.release("cpu-test-blocker")

    asyncio.run(run())
    assert maximum_active == 1
    assert len(observed) == 3
    assert observed[0]["vad_filter"] is True
    assert observed[0]["source_language"] == "ja"
    assert observed[0]["task"] == "translate"
    assert (tmp_path / "one.mp4").is_file() and (tmp_path / "two.mp4").is_file()
    assert (tmp_path / "one.srt").read_text(encoding="utf-8").startswith("1\n")
    assert (tmp_path / "cpu.mp4").is_file()


def test_stage3_retry_escalates_strength_rescue_mode_and_reports_uncalibrated(monkeypatch, tmp_path: Path) -> None:
    import numpy as np

    from nirmal.api import jobs as jobs_module
    from nirmal.core.models import SpanKind
    import nirmal.scanner as scanner_module

    source = tmp_path / "source.bin"
    source.write_bytes(b"source")
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    job_id = str(uuid.uuid4())
    box = Box(1, 1, 7, 7)
    scan_manifest = SpanManifest(
        job_id=job_id,
        source_path=str(source),
        source_sha256=source_sha,
        width=8,
        height=8,
        frame_count=1,
        fps=Fraction(30, 1),
        time_base=Fraction(1, 30),
        revision=0,
        spans=(ScanSpan("scan-span", 0, 0, "mosaic_ltx", "detected", 0, 0.9, ((0, box),)),),
        frame_stamps=(FrameStamp(0, 0, Fraction(1, 30), 1),),
    )
    monkeypatch.setattr(scanner_module, "probe_media", lambda _source: object())
    monkeypatch.setattr(jobs_module, "_resolve_scan_device", lambda _settings: "cpu")
    monkeypatch.setattr(
        "nirmal.restore.iter_frame_range",
        lambda *_args, **_kwargs: iter([(0, np.zeros((8, 8, 3), dtype=np.uint8))]),
    )

    restore_calls: list[dict[str, object]] = []
    verification_calls: list[bool] = []
    verify_attempt = 0

    def restore_manifest(**kwargs):
        restore_calls.append({
            "strength": kwargs["config"].strength,
            "rescue_mode": kwargs["rescue_mode"],
            "tail_reflect_pad_frames": kwargs["tail_reflect_pad_frames"],
        })
        kwargs["frame_sink"](0, np.full((8, 8, 3), len(restore_calls), dtype=np.uint8))
        return SimpleNamespace(
            status="completed",
            span_results=(SimpleNamespace(status=SimpleNamespace(value="restored")),),
            total_inference_calls=1,
        )

    def verify_frame_pairs(source_frames, restored_frames, **kwargs):
        nonlocal verify_attempt
        verify_attempt += 1
        verification_calls.append(kwargs["calibrated"])
        status = VerificationStatus.FAIL if verify_attempt == 1 else VerificationStatus.PASS
        retry = RetryRecommendation(
            recommended=status is not VerificationStatus.PASS,
            retries_used=verify_attempt - 1,
            max_retries=1,
            reason="test result",
        )
        return VerificationResult(
            status=status,
            metrics={},
            frame_count=1,
            retry=retry,
            thresholds_calibrated=kwargs["calibrated"],
            start_frame=0,
            source_sha256=source_sha,
        )

    class Store:
        def __init__(self) -> None:
            self.completed: list[tuple[str, dict]] = []

        def complete_v2_stage(self, job_id: str, stage: str, details: dict) -> None:
            self.completed.append((stage, details))

    class Control:
        def boundary(self, stage: str) -> None:
            return None

        def check(self, stage: str, *, force: bool = False) -> None:
            return None

        def stop_requested(self) -> bool:
            return False

    class Telemetry:
        reconstructed_frames = 0
        skipped_frames = 0

        def report(self, *args, **kwargs) -> None:
            return None

        def finish_stage(self, *args, **kwargs) -> None:
            return None

    status = SimpleNamespace(ready=True, reason_code=None, weights_root=str(tmp_path), python_executable=None)
    runtime = SimpleNamespace(
        manifest=SimpleNamespace(non_commercial_accepted=lambda: False),
        restoration_status=lambda _settings: status,
        ltx_client=lambda *args, **kwargs: object(),
    )
    bindings = V2StageBindings(
        load_detector=lambda *_args: object(),
        scan_video=lambda *_args, **_kwargs: SimpleNamespace(manifest=scan_manifest, hard_cut_frames=()),
        load_verification_detector=lambda *_args: object(),
        create_restore_worker=lambda *_args, **_kwargs: object(),
        restore_manifest=restore_manifest,
        verify_frame_pairs=verify_frame_pairs,
    )
    store = Store()
    executor = ProductionV2Executor(store, runtime=runtime, bindings=bindings)
    workdir = tmp_path / "work"
    workdir.mkdir()
    ctx = SimpleNamespace(
        job_id=job_id,
        source=source,
        workdir=workdir,
        request={
            "restoration_settings": {
                "model_id": "kiyo-v4",
                "rescue_mode": "direct_diffusion",
                "ltx_strength": 1.05,
                "tail_reflect_pad_frames": 8,
                "strict_auto_revert": True,
                "verification": {"max_retries": 1},
            },
        },
        control=Control(),
        telemetry=Telemetry(),
        metrics={},
    )
    outcome = executor._run_restoration(ctx, SimpleNamespace(frame_count=1, fps=Fraction(30, 1), time_base=Fraction(1, 30)))
    assert outcome.results[0].status is VerificationStatus.PASS
    assert restore_calls == [
        {"strength": 1.05, "rescue_mode": "direct_diffusion", "tail_reflect_pad_frames": 8},
        {"strength": 1.15, "rescue_mode": "guided_reanchor_ltx", "tail_reflect_pad_frames": 8},
    ]
    assert verification_calls == [False, False]
    assert ctx.metrics["restore"]["verification_retries"] == 1


def test_nvenc_runtime_failure_falls_back_to_cpu_and_encoder_preference_is_honored(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(executor_module, "_ffmpeg_encoders", lambda: frozenset({"h264_nvenc", "libx264"}))
    executor = ProductionV2Executor(SimpleNamespace())
    ctx = SimpleNamespace(request={"output": {"codec": "h264", "quality": "same_as_source", "encoder_preference": "auto"}}, metrics={})
    nvenc_args = executor._encoder_args(ctx, stage="assemble")
    assert nvenc_args[:2] == ["-c:v", "h264_nvenc"]
    assert ["-preset", "p4", "-rc", "vbr"] == nvenc_args[2:6]
    assert "-cq" in nvenc_args

    calls: list[list[str]] = []

    def fake_ffmpeg(ctx_arg, command, *, stage: str, total_frames: int, label: str) -> None:
        calls.append(command)
        output = Path(command[-1])
        if len(calls) == 1:
            output.write_bytes(b"partial nvenc")
            raise _ExecutionError("ffmpeg_failed", "hardware init failed", stage=stage)
        output.write_bytes(b"cpu output")

    executor._run_ffmpeg = fake_ffmpeg
    target = tmp_path / "encoded.mp4"
    command = ["ffmpeg", "-i", "input.mp4", *nvenc_args, str(target)]
    executor._run_ffmpeg_with_encoder_fallback(
        ctx,
        command,
        encoder_args=nvenc_args,
        stage="assemble",
        total_frames=1,
        label="final mux",
    )
    assert len(calls) == 2
    assert "h264_nvenc" in calls[0]
    assert "libx264" in calls[1]
    assert target.read_bytes() == b"cpu output"
    assert ctx.metrics["assembly_encoder"] == {"encoder": "libx264", "nvenc_fallback": True}

    cpu_ctx = SimpleNamespace(request={"output": {"codec": "h264", "encoder_preference": "cpu"}}, metrics={})
    assert executor._encoder_args(cpu_ctx, stage="assemble")[1] == "libx264"
    monkeypatch.setattr(executor_module, "_ffmpeg_encoders", lambda: frozenset({"libx264"}))
    assert executor._encoder_args(ctx, stage="assemble")[1] == "libx264"


def test_concat_manifest_uses_posix_paths_and_escapes_single_quotes() -> None:
    line = ProductionV2Executor._concat_file_line(Path("C:/media/a'b.mp4"))
    assert line == "file 'C:/media/a'\\''b.mp4'\n"


def test_license_acceptance_is_persisted_and_model_hub_exposes_truthful_catalog(tmp_path: Path) -> None:
    store_dir = tmp_path / "hub-state"
    hub = ModelHub.for_store_dir(store_dir, environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"}, models_root=tmp_path / "models")
    assert hub.manifest.non_commercial_accepted() is False
    app = FastAPI()
    app.include_router(create_model_hub_router(hub=hub, list_stored_artifacts=lambda: []))
    with TestClient(app) as client:
        response = client.put("/api/v1/models/license-acceptance", json={"non_commercial_accepted": True})
        assert response.status_code == 200
        assert response.json() == {"non_commercial_accepted": True}
        catalog = client.get("/api/v1/models/hub")
        assert catalog.status_code == 200
        assert catalog.json()["non_commercial_accepted"] is True
        items = {item["model_id"]: item for item in catalog.json()["items"]}
        assert items["kiyo-ltx-v1.2"]["license_tier"] == "non_commercial_opt_in"
        assert items["flashvsr-plus"]["experimental"] is True
        assert items["flashvsr-plus"]["reason_code"] == "diffusion_runtime_not_installed"
        assert items["flashvsr-plus"]["vram_tier"] == "TIER_12GB_RTX4070"
        assert items["seedvr2-3b"]["experimental"] is True
        assert items["seedvr2-3b"]["minimum_vram_gb"] == 24
        assert items["open-jasna-ltx"]["runnable_default"] is False
        assert items["ltx-2.5-ic-loras"]["runnable_default"] is False
        assert {
            "faster-whisper-tiny",
            "faster-whisper-base",
            "faster-whisper-small",
            "faster-whisper-medium",
            "faster-whisper-large-v3-turbo",
        } <= set(items)
    hub.close()

    restored = ModelHub.for_store_dir(store_dir, environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"}, models_root=tmp_path / "models")
    assert restored.manifest.non_commercial_accepted() is True
    payload = json.loads((store_dir / "model-hub.json").read_text(encoding="utf-8"))
    assert payload["non_commercial_accepted"] is True
    restored.close()


def test_capabilities_advertise_nvenc_and_subtitle_checkpoint_catalog(monkeypatch) -> None:
    monkeypatch.setattr(capabilities, "_tool_version", lambda name: {"available": True, "path": f"C:/tools/{name}.exe"})
    monkeypatch.setattr(capabilities, "_run", lambda _command, timeout=capabilities.PROBE_TIMEOUT_SECONDS: SimpleNamespace(
        returncode=0,
        stdout="Hardware acceleration methods:\ncuda\n V....D h264_nvenc NVIDIA NVENC H.264 encoder\n V....D libx264 libx264 H.264 encoder\n",
    ))
    monkeypatch.setattr(capabilities, "_gpu_probe", lambda: ([], {"available": False, "reason": "not probed"}))
    monkeypatch.setattr(capabilities, "_host_memory", lambda: {"total_bytes": None, "available_bytes": None})
    monkeypatch.setattr(capabilities, "_pipeline_readiness", lambda *_args, **_kwargs: {})
    payload = capabilities.probe_capabilities()
    assert payload["nvenc_available"] is True
    assert payload["subtitle_checkpoints"] == capabilities.SUBTITLE_CHECKPOINTS
    assert all(SubtitleSettings(checkpoint=checkpoint).checkpoint == checkpoint for checkpoint in capabilities.SUBTITLE_CHECKPOINTS)
    assert capabilities.SUBTITLE_CHECKPOINTS == [
        "faster-whisper-tiny",
        "faster-whisper-base",
        "faster-whisper-small",
        "faster-whisper-medium",
        "faster-whisper-large-v3-turbo",
    ]
    assert all(SubtitleSettings(checkpoint=checkpoint).checkpoint == checkpoint for checkpoint in capabilities.SUBTITLE_CHECKPOINTS)
