from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import nirmal.api.app as app_module
import nirmal.api.capabilities as capabilities
from nirmal.api.app import _build_v2_manifest, create_app
from nirmal.api.v2_dispatch import V2JobDispatcher
from nirmal.core import JobStore
from nirmal.core.models_v2 import BatchCreateRequest, ConvertSettings
from nirmal.convert import encoder


TOKEN = "converter-cr-regression-test-token"


def _test_probe(*, audio_stream_count: int = 1, subtitle_stream_count: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        audio_stream_count=audio_stream_count,
        subtitle_stream_count=subtitle_stream_count,
    )


def _package_stub(*, audio_stream_count: int = 1, subtitle_stream_count: int = 0) -> SimpleNamespace:
    probe = _test_probe(audio_stream_count=audio_stream_count, subtitle_stream_count=subtitle_stream_count)
    return SimpleNamespace(probe_video=lambda _path: probe)


def _convert_batch(source: Path, output_root: Path, *, mode: str = "convert_only", container: str = "auto") -> dict:
    return {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": mode,
        "profile_id": None,
        "restoration_settings": None,
        "upscale": None,
        "subtitle": (
            {"checkpoint": "faster-whisper-small", "device": "cpu"}
            if mode == "convert_and_subtitle"
            else None
        ),
        "convert": {"preset": "custom", "codec": "av1", "bit_depth": 10},
        "output": {
            "output_root": str(output_root),
            "temp_root": None,
            "container": container,
            "codec": "av1",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "preserve_source",
        },
    }


def test_measure_quality_propagates_libvmaf_cancellation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def cancel(*_args, **_kwargs):
        raise encoder.ConversionCancelled("cancelled during libvmaf")

    monkeypatch.setattr(encoder, "_run_command", cancel)

    with pytest.raises(encoder.ConversionCancelled, match="cancelled during libvmaf"):
        encoder._measure_quality(tmp_path / "distorted.mp4", tmp_path / "reference.mp4", {"libvmaf"})


def test_resolve_convert_plan_encoder_film_grain_and_container_args() -> None:
    h264 = ConvertSettings(
        preset="custom",
        codec="h264",
        bit_depth=8,
        encoder_preference="nvenc",
    )
    nvenc_plan = encoder.resolve_convert_plan(
        h264,
        available_encoders={"h264_nvenc", "libx264"},
        available_filters=set(),
    )
    assert nvenc_plan.encoder == "h264_nvenc"
    assert nvenc_plan.video_args[nvenc_plan.video_args.index("-tune") + 1] == "hq"

    auto_settings = h264.model_copy(update={"encoder_preference": "auto"})
    assert encoder.resolve_convert_plan(
        auto_settings,
        available_encoders={"h264_nvenc"},
        available_filters=set(),
    ).encoder == "h264_nvenc"
    assert encoder.resolve_convert_plan(
        auto_settings,
        available_encoders={"libx264"},
        available_filters=set(),
    ).encoder == "libx264"

    film_grain = ConvertSettings(preset="custom", codec="av1", bit_depth=10, film_grain=9)
    svt_plan = encoder.resolve_convert_plan(
        film_grain,
        available_encoders={"libsvtav1"},
        available_filters=set(),
    )
    assert any("film-grain=9" in arg for arg in svt_plan.video_args)

    mp4_plan = encoder.resolve_convert_plan(
        film_grain,
        available_encoders={"libsvtav1"},
        available_filters=set(),
        container="mp4",
    )
    mkv_plan = encoder.resolve_convert_plan(
        film_grain,
        available_encoders={"libsvtav1"},
        available_filters=set(),
        container="mkv",
    )
    assert "-tag:v" in mp4_plan.mux_args
    assert "av01" in mp4_plan.mux_args
    assert "-tag:v" not in mkv_plan.mux_args


def test_filter_chain_applies_color_params_and_pixel_depth_detection() -> None:
    chain = encoder.build_filter_chain(
        ConvertSettings(preset="custom", codec="av1", bit_depth=10),
        available_filters={"setparams"},
        color_params={
            "color_primaries": "bt709",
            "color_transfer": "bt709",
            "color_space": "bt709",
            "color_range": "tv",
        },
    )
    assert "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv" in chain

    for pixel_format, expected_depth in (
        ("yuv420p", 8),
        ("yuv420p10le", 10),
        ("yuv420p12le", 12),
        ("yuv420p16le", 16),
    ):
        assert encoder._pixel_bit_depth(pixel_format) == expected_depth


@pytest.mark.parametrize(
    ("container", "expected_state", "expected_suffix"),
    (("auto", "queued", ".mkv"), ("mp4", "rejected", None)),
)
def test_restore_manifest_enforces_opus_mkv_container(
    tmp_path: Path,
    container: str,
    expected_state: str,
    expected_suffix: str | None,
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"local test input")
    payload = _convert_batch(source, tmp_path / "out", container=container)
    payload["convert"]["audio_mode"] = "opus_128k"
    body = BatchCreateRequest.model_validate_json(json.dumps(payload)).model_copy(update={"mode": "restore_only"})

    manifest, excluded = _build_v2_manifest(body, _package_stub())

    assert excluded == []
    assert manifest[0]["state"] == expected_state
    if expected_suffix is not None:
        assert manifest[0]["output_path"].endswith(expected_suffix)
    else:
        assert manifest[0]["error"]["code"] == "audio_container_incompatible"


class _RecordingExecutor:
    async def submit(self, _job_id, _snapshot, _on_finished) -> None:
        return None

    async def request_stop(self, _job_id) -> None:
        return None


def test_convert_and_subtitle_reports_workers_not_ready_without_muxer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"local test input")
    store = JobStore(tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(app_module, "_load_upscale_api", lambda: _package_stub())
    # Keep this check focused on muxer readiness; the selected subtitle engine is ready.
    monkeypatch.setattr(app_module, "_subtitle_worker_reason", lambda _settings: None)
    monkeypatch.setattr(V2JobDispatcher, "_muxer_ready", staticmethod(lambda: False))
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=43142,
        session_id=str(uuid4()),
        on_shutdown=lambda: None,
        v2_executor=_RecordingExecutor(),
        v2_model_is_selectable=lambda: False,
    )

    try:
        with TestClient(app, base_url="http://127.0.0.1:43142") as client:
            response = client.post(
                "/api/v2/batches",
                headers={"Authorization": f"Bearer {TOKEN}"},
                json=_convert_batch(source, tmp_path / "out", mode="convert_and_subtitle"),
            )

        assert response.status_code == 503, response.text
        assert response.json()["error"]["code"] == "workers_not_ready"
    finally:
        store.close()


def test_capabilities_observe_h264_nvenc_and_fail_closed_without_converter_encoders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        capabilities,
        "_tool_version",
        lambda name: {"available": True, "path": f"C:/tools/{name}.exe", "version": "test"},
    )
    monkeypatch.setattr(capabilities, "_gpu_probe", lambda: ([], {"available": False, "reason": "not probed"}))
    monkeypatch.setattr(capabilities, "_host_memory", lambda: {"total_bytes": None, "available_bytes": None})
    monkeypatch.setattr(capabilities, "_pipeline_readiness", lambda *_args, **_kwargs: {})

    def run_with_encoders(encoder_output: str):
        def run(command: list[str], timeout: float = capabilities.PROBE_TIMEOUT_SECONDS) -> subprocess.CompletedProcess[str]:
            del timeout
            output = (
                "Hardware acceleration methods:\nCUDA\n"
                if "-hwaccels" in command
                else encoder_output
                if "-encoders" in command
                else "TSC setparams V->V\n"
            )
            return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

        return run

    monkeypatch.setattr(capabilities, "_run", run_with_encoders("V..... h264_nvenc\n"))
    with_nvenc = capabilities.probe_capabilities()["media_tools"]["ffmpeg_features"]
    assert "h264_nvenc" in with_nvenc["video_encoders"]
    assert "h264_nvenc" in with_nvenc["converter_encoders"]

    monkeypatch.setattr(capabilities, "_run", run_with_encoders("V..... prores_ks\nA..... aac\n"))
    without_converter = capabilities.probe_capabilities()["media_tools"]["ffmpeg_features"]
    assert without_converter["converter_encoders"] == []
    assert without_converter["converter_ready"] is False
