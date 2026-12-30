"""Integration checks for the default production API v2 executor."""

from __future__ import annotations

import asyncio
import os
import shutil
import sqlite3
import subprocess
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nirmal.api.app import create_app
from nirmal.api.v2_dispatch import V2WorkerUnavailable
from nirmal.api.v2_executor import ProductionV2Executor, _media_info
from nirmal.core import JobStore
from nirmal.core.models_v2 import ALL_V2_MODES, RESTORATION_MODES, SUBTITLE_MODES, UPSCALE_MODES, V2_MODE_STAGES, SubtitleSettings
from nirmal.subtitles.engine import engine_status

TOKEN = "production-v2-executor-integration-token"


def _write_audio_video(path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required to create a real media input")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=10:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _subtitle_batch(source: Path, output_root: Path) -> dict:
    return {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "subtitle_only",
        "profile_id": None,
        "restoration_settings": None,
        "upscale": None,
        "subtitle": {"checkpoint": "faster-whisper-small", "device": "cpu"},
        "output": {
            "output_root": str(output_root),
            "temp_root": None,
            "container": "auto",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }


def test_default_executor_advertises_all_seven_modes_and_rejects_incomplete_snapshots(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "blocked.sqlite3")
    store.initialize()
    executor = ProductionV2Executor(store)

    async def reject_modes() -> None:
        assert executor.supported_modes == ALL_V2_MODES
        assert set(V2_MODE_STAGES) == set(ALL_V2_MODES)
        for mode in ALL_V2_MODES:
            assert "assemble" in V2_MODE_STAGES[mode]
            assert "output_verify" in V2_MODE_STAGES[mode]
            with pytest.raises(V2WorkerUnavailable):
                await executor.submit(
                    str(uuid.uuid4()),
                    {
                        "request": {
                            "mode": mode,
                            "source": {"path": str(tmp_path / "source.mkv")},
                            "subtitle_action": "generate",
                        },
                        "output_path": str(tmp_path / "out.mkv"),
                    },
                    lambda _job_id: asyncio.sleep(0),
                )

    try:
        asyncio.run(reject_modes())

        async def reject_subtitle_missing_output() -> None:
            with pytest.raises(V2WorkerUnavailable, match="output path"):
                await executor.submit(
                    str(uuid.uuid4()),
                    {
                        "request": {
                            "mode": "subtitle_only",
                            "source": {"path": str(tmp_path / "source.mkv")},
                            "subtitle": {"checkpoint": "faster-whisper-small", "device": "cpu"},
                            "subtitle_action": "generate",
                        }
                    },
                    lambda _job_id: asyncio.sleep(0),
                )

        asyncio.run(reject_subtitle_missing_output())
    finally:
        store.close()


def test_executor_accepts_complete_snapshots_for_all_seven_modes(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "accepted.sqlite3")
    store.initialize()
    executor = ProductionV2Executor(store)
    accepted: list[str] = []

    async def capture_run(job_id, snapshot, on_finished, stop_event) -> None:  # type: ignore[no-untyped-def]
        accepted.append(snapshot["request"]["mode"])

    executor._run = capture_run  # type: ignore[method-assign]

    async def submit_all() -> None:
        for mode in ALL_V2_MODES:
            request = {"mode": mode, "source": {"path": str(tmp_path / "source.mkv")}}
            if mode in RESTORATION_MODES:
                request["restoration_settings"] = {"model_id": "kiyo-ltx-v1.2"}
            if mode in UPSCALE_MODES:
                request["upscale"] = {"model_id": "fast.span"}
            if mode in SUBTITLE_MODES:
                request["subtitle"] = {"checkpoint": "faster-whisper-small", "device": "cpu"}
                request["subtitle_action"] = "generate"
            if mode in {"convert_only", "convert_and_subtitle"}:
                request["convert"] = {"preset": "cinema_projector", "codec": "av1", "bit_depth": 10}
            await executor.submit(
                str(uuid.uuid4()),
                {"request": request, "output_path": str(tmp_path / f"{mode}.mkv")},
                lambda _job_id: asyncio.sleep(0),
            )
        await asyncio.gather(*tuple(executor._tasks.values()))

    try:
        asyncio.run(submit_all())
        assert set(accepted) == set(ALL_V2_MODES)
    finally:
        store.close()


def test_default_api_blocks_subtitles_without_a_pinned_local_checkpoint(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("av")
    source = tmp_path / "source.mkv"
    _write_audio_video(source)
    empty_model_root = tmp_path / "empty-subtitle-models"
    empty_model_root.mkdir()
    monkeypatch.setenv("NIRMAL_SUBTITLE_MODEL_ROOT", str(empty_model_root))

    store = JobStore(tmp_path / "default-executor.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=46731,
        session_id="production-v2-subtitle-blocked",
        on_shutdown=lambda: None,
    )
    headers = {"Authorization": f"Bearer {TOKEN}"}
    with TestClient(app, base_url="http://127.0.0.1:46731") as client:
        health = client.get("/api/v2/health", headers=headers)
        assert health.status_code == 200
        assert health.json()["processing_workers_ready"] is False

        response = client.post(
            "/api/v2/batches",
            headers=headers,
            json=_subtitle_batch(source, tmp_path / "output"),
        )
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "subtitle_engine_not_available"
        assert response.json()["error"]["details"]["reason_code"] == "model_missing"
        assert store.queued_v2_job_ids() == []
        with sqlite3.connect(store.db_path) as connection:
            assert connection.execute("SELECT COUNT(*) FROM v2_batches").fetchone()[0] == 0
            assert connection.execute("SELECT COUNT(*) FROM v2_jobs").fetchone()[0] == 0

    store.close()


def test_output_verification_checks_real_frame_timestamps_audio_duration_and_color_metadata(tmp_path: Path) -> None:
    pytest.importorskip("av")
    source = tmp_path / "measured-source.mkv"
    _write_audio_video(source)
    info = _media_info(source)

    class _Control:
        @staticmethod
        def stop_requested() -> bool:
            return False

    class _Telemetry:
        @staticmethod
        def report(*_args, **_kwargs) -> None:  # type: ignore[no-untyped-def]
            return None

    executor = ProductionV2Executor(None)  # type: ignore[arg-type]
    context = type("Context", (), {
        "control": _Control(),
        "telemetry": _Telemetry(),
        "source": source,
        "output": source,
        "request": {},
    })()
    result = executor._verify_output(context, source, info, (info.width, info.height), None)

    assert result["verdict"] == "pass", result
    checks = {item["name"]: item for item in result["checks"]}
    assert checks["video_timestamps"]["verdict"] == "pass"
    assert checks["audio_bitexact"]["verdict"] == "pass"
    assert checks["audio_duration"]["verdict"] == "pass"
    assert checks["color_range"]["verdict"] == "pass"


@pytest.mark.skipif(
    not os.environ.get("NIRMAL_SUBTITLE_INTEGRATION_MEDIA"),
    reason="requires a real speech media fixture and the pinned local subtitle checkpoint",
)
def test_real_subtitle_engine_and_muxer_complete_a_v2_job(tmp_path: Path) -> None:
    pytest.importorskip("av")
    source = Path(os.environ["NIRMAL_SUBTITLE_INTEGRATION_MEDIA"]).resolve(strict=True)
    settings = SubtitleSettings(checkpoint="faster-whisper-small", device="cpu")
    model_root = os.environ.get("NIRMAL_SUBTITLE_MODEL_ROOT")
    status = engine_status(
        **({"model_root": Path(model_root)} if model_root else {}),
        checkpoint=settings.checkpoint,
        device=settings.device,
    )
    if not status.available:
        pytest.skip(f"pinned local subtitle engine unavailable: {status.reason_code}")
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        pytest.skip("ffprobe is required by the real subtitle muxer")

    store = JobStore(tmp_path / "real-subtitle-v2.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=46732,
        session_id="production-v2-subtitle-real",
        on_shutdown=lambda: None,
    )
    headers = {"Authorization": f"Bearer {TOKEN}"}
    with TestClient(app, base_url="http://127.0.0.1:46732") as client:
        response = client.post(
            "/api/v2/batches",
            headers=headers,
            json=_subtitle_batch(source, tmp_path / "output"),
        )
        assert response.status_code == 202, response.text
        job_id = response.json()["items"][0]["job_id"]
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            job = store.get_v2_job(job_id)
            if job["state"] in {"completed", "failed", "stopped"}:
                break
            time.sleep(0.1)
        assert job["state"] == "completed", job
        output = Path(job["output_path"])
        assert output.is_file() and output.stat().st_size > 0
        stages = {stage["stage"]: stage for stage in job["stages"]}
        assert stages["assemble"]["state"] == "completed"
        assert stages["output_verify"]["state"] == "completed"
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(output)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert '"codec_type": "subtitle"' in probe.stdout

