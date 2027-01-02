from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

import nirmal.api.capabilities as capabilities
from nirmal.api.app import _build_v2_manifest, create_app
from nirmal.core import JobStore
from nirmal.core.models_v2 import BatchCreateRequest


TOKEN = "convert-api-test-token"


@pytest.fixture
def api(tmp_path: Path):
    store = JobStore(tmp_path / "preview.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=43139,
        session_id=str(uuid4()),
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url="http://127.0.0.1:43139") as client:
        yield client
    store.close()


@pytest.fixture(scope="module")
def generated_videos(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("convert-preview-media")
    path = root / "sample.mp4"
    _write_video(path)
    return {"mp4": path}


class _RecordingExecutor:
    def __init__(self) -> None:
        self.submitted: list[tuple[str, dict]] = []

    async def submit(self, job_id, snapshot, _on_finished) -> None:
        self.submitted.append((job_id, snapshot))

    async def request_stop(self, _job_id) -> None:
        return None


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


def _output(root: Path, *, color_policy: str = "preserve_source") -> dict:
    return {
        "output_root": str(root),
        "temp_root": None,
        "container": "auto",
        "codec": "av1",
        "quality": "same_as_source",
        "overwrite": "reject",
        "color_policy": color_policy,
    }


def _convert_batch(source: Path, output_root: Path, *, mode: str = "convert_only", color_policy: str = "preserve_source") -> dict:
    payload = {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": mode,
        "profile_id": None,
        "restoration_settings": None,
        "upscale": None,
        "convert": {"preset": "custom", "codec": "av1", "bit_depth": 10},
        "output": _output(output_root, color_policy=color_policy),
    }
    if mode == "convert_and_subtitle":
        payload["subtitle"] = {"checkpoint": "faster-whisper-small", "device": "cpu"}
    else:
        payload["subtitle"] = None
    return payload


def _write_video(path: Path, *, hdr_10bit: bool = False, audio: bool = True) -> None:
    ffmpeg = "ffmpeg"
    args = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=96x64:rate=8:duration=1",
    ]
    if audio:
        args.extend(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1"])
        args.extend(["-map", "0:v:0", "-map", "1:a:0"])
    else:
        args.extend(["-map", "0:v:0"])
    if hdr_10bit:
        args.extend([
            "-vf",
            "format=yuv420p10le",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "yuv420p10le",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
        ])
    else:
        args.extend([
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
        ])
    if audio:
        args.extend(["-c:a", "aac"])
    subprocess.run([*args, str(path)], check=True, capture_output=True, text=True, timeout=60)


def _app(tmp_path: Path, *, model_ready: bool = False) -> tuple[TestClient, _RecordingExecutor, JobStore]:
    store = JobStore(tmp_path / "convert.sqlite3")
    executor = _RecordingExecutor()
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=43137,
        session_id=str(uuid4()),
        on_shutdown=lambda: None,
        v2_executor=executor,
        v2_model_is_selectable=lambda: model_ready,
    )
    return TestClient(app, base_url="http://127.0.0.1:43137"), executor, store


def test_convert_only_batch_and_single_job_do_not_require_ai_models(tmp_path: Path) -> None:
    batch_source = tmp_path / "batch.mp4"
    job_source = tmp_path / "job.mp4"
    _write_video(batch_source)
    _write_video(job_source)
    client, executor, store = _app(tmp_path)
    try:
        with client:
            batch = client.post(
                "/api/v2/batches",
                headers=_auth(),
                json=_convert_batch(batch_source, tmp_path / "batch-out"),
            )
            assert batch.status_code == 202, batch.text
            assert batch.json()["accepted_count"] == 1

            job_payload = _convert_batch(job_source, tmp_path / "job-out")
            single_job = {
                "source": job_payload["sources"][0],
                "mode": job_payload["mode"],
                "restoration_settings": None,
                "upscale": None,
                "subtitle": None,
                "convert": job_payload["convert"],
                "output": job_payload["output"],
            }
            job = client.post("/api/v2/jobs", headers=_auth(), json=single_job)
            assert job.status_code == 202, job.text
            assert len(executor.submitted) == 2
            assert store._require_connection().execute("SELECT COUNT(*) FROM v2_jobs").fetchone()[0] == 2
    finally:
        client.close()
        store.close()


def test_convert_and_subtitle_fails_closed_when_selected_subtitle_model_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "no-subtitle-model.mp4"
    _write_video(source)
    monkeypatch.setattr("nirmal.api.app._subtitle_worker_reason", lambda _settings: "subtitle_checkpoint_missing")
    client, _executor, store = _app(tmp_path)
    try:
        with client:
            response = client.post(
                "/api/v2/batches",
                headers=_auth(),
                json=_convert_batch(source, tmp_path / "out", mode="convert_and_subtitle"),
            )
            assert response.status_code == 409, response.text
            assert response.json()["error"]["code"] == "subtitle_engine_not_available"
            assert response.json()["error"]["details"]["reason_code"] == "subtitle_checkpoint_missing"
            assert store._require_connection().execute("SELECT COUNT(*) FROM v2_jobs").fetchone()[0] == 0
    finally:
        client.close()
        store.close()


def test_preserve_source_accepts_real_10bit_hdr_while_sdr_policy_rejects_it(tmp_path: Path) -> None:
    import nirmal.upscale as upscale_api

    source = tmp_path / "bt2020-10bit.mkv"
    _write_video(source, hdr_10bit=True, audio=False)
    probe = upscale_api.probe_video(str(source))
    assert probe.bit_depth == 10
    assert upscale_api.classify_color(probe).accepted is False

    strict_payload = _convert_batch(source, tmp_path / "strict-out", color_policy="sdr_bt709_only")
    strict_body = BatchCreateRequest.model_validate_json(json.dumps(strict_payload))
    strict_manifest, _ = _build_v2_manifest(strict_body, upscale_api)
    assert strict_manifest[0]["state"] == "rejected"
    assert strict_manifest[0]["error"]["code"] == "unsupported_color_profile"

    preserve_payload = _convert_batch(source, tmp_path / "preserve-out", color_policy="preserve_source")
    preserve_body = BatchCreateRequest.model_validate_json(json.dumps(preserve_payload))
    preserve_manifest, _ = _build_v2_manifest(preserve_body, upscale_api)
    assert preserve_manifest[0]["state"] == "queued"


def test_convert_manifest_preserves_opus_subtitle_container_and_overwrite_rules(tmp_path: Path) -> None:
    import nirmal.upscale as upscale_api

    source = tmp_path / "source.mp4"
    _write_video(source)
    opus_auto = _convert_batch(source, tmp_path / "opus-auto-out")
    opus_auto["convert"]["audio_mode"] = "opus_128k"
    opus_body = BatchCreateRequest.model_validate_json(json.dumps(opus_auto))
    opus_manifest, _ = _build_v2_manifest(opus_body, upscale_api)
    assert opus_manifest[0]["state"] == "queued"
    assert opus_manifest[0]["output_path"].endswith("source.converted.mkv")

    opus_mp4 = _convert_batch(source, tmp_path / "opus-mp4-out")
    opus_mp4["convert"]["audio_mode"] = "opus_128k"
    opus_mp4["output"]["container"] = "mp4"
    opus_mp4_manifest, _ = _build_v2_manifest(BatchCreateRequest.model_validate_json(json.dumps(opus_mp4)), upscale_api)
    assert opus_mp4_manifest[0]["state"] == "rejected"
    assert opus_mp4_manifest[0]["error"]["code"] == "audio_container_incompatible"

    subtitle = tmp_path / "source.srt"
    subtitle.write_text("1\n00:00:00,100 --> 00:00:00,500\nExisting subtitle\n", encoding="utf-8")
    subbed_source = tmp_path / "source-with-subtitles.mkv"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source), "-i", str(subtitle),
            "-map", "0:v:0", "-map", "0:a:0", "-map", "1:s:0",
            "-c:v", "copy", "-c:a", "copy", "-c:s", "srt", str(subbed_source),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    convert_subtitle_mp4 = _convert_batch(subbed_source, tmp_path / "convert-subtitle-mp4-out")
    convert_subtitle_mp4["output"]["container"] = "mp4"
    convert_subtitle_mp4_manifest, _ = _build_v2_manifest(
        BatchCreateRequest.model_validate_json(json.dumps(convert_subtitle_mp4)),
        upscale_api,
    )
    assert convert_subtitle_mp4_manifest[0]["state"] == "rejected"
    assert convert_subtitle_mp4_manifest[0]["error"]["code"] == "subtitle_container_incompatible"

    opus_with_subtitles = _convert_batch(subbed_source, tmp_path / "opus-subtitle-out")
    opus_with_subtitles["convert"]["audio_mode"] = "opus_128k"
    opus_with_subtitles_manifest, _ = _build_v2_manifest(
        BatchCreateRequest.model_validate_json(json.dumps(opus_with_subtitles)),
        upscale_api,
    )
    assert opus_with_subtitles_manifest[0]["state"] == "queued"
    assert opus_with_subtitles_manifest[0]["output_path"].endswith("source-with-subtitles.converted.mkv")

    subtitle_mp4 = _convert_batch(subbed_source, tmp_path / "subtitle-mp4-out", mode="convert_and_subtitle")
    subtitle_mp4["output"]["container"] = "mp4"
    subtitle_mp4_manifest, _ = _build_v2_manifest(BatchCreateRequest.model_validate_json(json.dumps(subtitle_mp4)), upscale_api)
    assert subtitle_mp4_manifest[0]["state"] == "rejected"
    assert subtitle_mp4_manifest[0]["error"]["code"] == "subtitle_container_incompatible"

    overwrite_payload = _convert_batch(source, tmp_path / "overwrite-out")
    overwrite_path = Path(overwrite_payload["output"]["output_root"]) / "source.converted.mp4"
    overwrite_path.parent.mkdir()
    overwrite_path.write_bytes(b"existing user output")
    overwrite_manifest, _ = _build_v2_manifest(BatchCreateRequest.model_validate_json(json.dumps(overwrite_payload)), upscale_api)
    assert overwrite_manifest[0]["state"] == "rejected"
    assert overwrite_manifest[0]["error"]["code"] == "output_collision"
    overwrite_payload["output"]["overwrite"] = "replace"
    replace_manifest, _ = _build_v2_manifest(BatchCreateRequest.model_validate_json(json.dumps(overwrite_payload)), upscale_api)
    assert replace_manifest[0]["state"] == "queued"
    assert replace_manifest[0]["overwrite_existing"] is True


def test_capabilities_report_convert_modes_and_observed_converter_features(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def tool_version(name: str) -> dict:
        return {"available": True, "path": f"C:/tools/{name}.exe", "version": "test"}

    def run(command: list[str], timeout: float = 1.5) -> subprocess.CompletedProcess[str]:
        del timeout
        if "-hwaccels" in command:
            output = "Hardware acceleration methods:\nCUDA\n"
        elif "-encoders" in command:
            output = "V..... libsvtav1\nV..... av1_nvenc\nV..... hevc_nvenc\nV..... libx265\nV..... libx264\nA..... libopus\nA..... aac\n"
        elif "-filters" in command:
            output = "TSC deband V->V\nTSC nlmeans_vulkan V->V\n..C libvmaf VV->V\n..C xpsnr VV->V\n"
        else:
            raise AssertionError(command)
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(capabilities, "_tool_version", tool_version)
    monkeypatch.setattr(capabilities, "_run", run)
    monkeypatch.setattr(capabilities, "_gpu_probe", lambda: ([], {"available": False}))
    store = JobStore(tmp_path / "capabilities.sqlite3")
    production_app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=43138,
        session_id=str(uuid4()),
        on_shutdown=lambda: None,
    )
    try:
        with TestClient(production_app, base_url="http://127.0.0.1:43138") as production_client:
            response = production_client.get("/api/v2/capabilities", headers=_auth())
        assert response.status_code == 200, response.text
        body = response.json()
        modes = body["pipeline"]["modes"]
        assert modes["convert_only"]["available"] is True
        assert modes["convert_and_subtitle"]["available"] is False
        features = body["media_tools"]["ffmpeg_features"]
        assert features["converter_ready"] is True
        assert {"libsvtav1", "av1_nvenc", "hevc_nvenc", "libx265", "libx264"} <= set(features["converter_encoders"])
        assert {"libopus", "aac"} <= set(features["converter_audio_encoders"])
        assert {"libvmaf", "xpsnr", "deband", "nlmeans_vulkan"} <= set(features["converter_filters"])
        assert "video_encoders" in features and "nvenc_encoders" in features
    finally:
        store.close()


def test_convert_preview_validates_settings_before_engine_delegation(api, generated_videos) -> None:
    response = api.post(
        "/api/v1/preview/frame",
        headers=_auth(),
        json={
            "path": str(generated_videos["mp4"]),
            "frame_index": 1,
            "render_mode": "convert",
            "convert_settings": {"codec": "invalid-codec"},
        },
    )
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "validation_error"


def test_convert_preview_delegates_and_returns_png_and_estimate(api, generated_videos, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def preview_convert_frame(source_path, frame_index, settings, *, workdir):
        captured.update(
            source_path=source_path,
            frame_index=frame_index,
            settings=settings,
            workdir=workdir,
            workdir_exists=workdir.is_dir(),
        )
        return {
            "png_bytes": b"\x89PNG\r\n\x1a\nfake-png-payload",
            "estimated_bytes": 1200,
            "estimated_ratio": 2.5,
            "estimated_vmaf": 96.1,
            "estimated_xpsnr": 42.5,
            "chosen_crf": 24,
            "encoder": "libsvtav1",
            "vmaf_floor_warning": False,
        }

    convert_package = ModuleType("nirmal.convert")
    convert_package.__path__ = []
    encoder_module = ModuleType("nirmal.convert.encoder")
    encoder_module.preview_convert_frame = preview_convert_frame
    monkeypatch.setitem(sys.modules, "nirmal.convert", convert_package)
    monkeypatch.setitem(sys.modules, "nirmal.convert.encoder", encoder_module)
    response = api.post(
        "/api/v1/preview/frame",
        headers=_auth(),
        json={
            "path": str(generated_videos["mp4"]),
            "frame_index": 2,
            "render_mode": "convert",
            "convert_settings": {"codec": "av1", "bit_depth": 10},
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["image_data_url"].startswith("data:image/png;base64,")
    assert body["convert_estimate"] == {
        "estimated_bytes": 1200,
        "estimated_ratio": 2.5,
        "estimated_vmaf": 96.1,
        "estimated_xpsnr": 42.5,
        "chosen_crf": 24,
        "encoder": "libsvtav1",
        "vmaf_floor_warning": False,
    }
    assert captured["source_path"] == generated_videos["mp4"].resolve()
    assert captured["frame_index"] == 2
    assert captured["settings"].codec == "av1"
    assert captured["workdir_exists"] is True


def test_convert_preview_real_end_to_end_route(api, generated_videos) -> None:
    """Hit /api/v1/preview/frame with the real nirmal.convert.encoder (no mocks)."""
    response = api.post(
        "/api/v1/preview/frame",
        headers=_auth(),
        json={
            "path": str(generated_videos["mp4"]),
            "frame_index": 2,
            "render_mode": "convert",
            "convert_settings": {
                "preset": "custom",
                "codec": "h264",
                "bit_depth": 8,
                "rate_mode": "crf",
                "crf": 24,
                "encoder_preference": "cpu",
            },
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["render_available"] is True
    assert body["rendered_data_url"].startswith("data:image/png;base64,")
    assert body["image_data_url"] == body["rendered_data_url"]
    est = body["convert_estimate"]
    assert est["encoder"] in {"libx264", "libopenh264"}
    assert est["estimated_bytes"] > 0
    assert est["estimated_ratio"] > 0
    assert isinstance(est["vmaf_floor_warning"], bool)


def test_convert_preview_returns_typed_503_when_engine_is_missing(api, generated_videos, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "nirmal.convert.encoder", None)
    response = api.post(
        "/api/v1/preview/frame",
        headers=_auth(),
        json={
            "path": str(generated_videos["mp4"]),
            "frame_index": 2,
            "render_mode": "convert",
        },
    )
    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "convert_engine_unavailable"
