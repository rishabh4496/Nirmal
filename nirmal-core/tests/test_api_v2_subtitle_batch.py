"""API v2 subtitle batch contract tests.

Tests that need an "available" subtitle engine stub ``engine_status`` only to
exercise the route contract; they never run ASR and never claim the engine is
ready. Restoration and upscale readiness are stubbed the same way only where a
test is about the subtitle contract, never to claim inference works.
"""

from __future__ import annotations

import importlib.util
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import nirmal.api.app as api_app
import nirmal.upscale as upscale_api
from nirmal.api.app import create_app
from nirmal.core import JobStore
from nirmal.core.models_v2 import RestorationSettings

TOKEN = "subtitle-batch-test-token"
NIR_013_PRESENT = importlib.util.find_spec("nirmal.subtitles") is not None


class _RecordingExecutor:
    """Route-contract fixture: records hand-off and performs no processing."""

    def __init__(self) -> None:
        self.submitted: list[tuple[str, dict]] = []

    async def submit(self, job_id, snapshot, _on_finished) -> None:
        self.submitted.append((job_id, snapshot))

    async def request_stop(self, _job_id) -> None:
        return None


def _ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required for the real API media fixture")
    return ffmpeg


def _write_clip(path: Path, tmp_path: Path, *, audio: bool, existing_subtitle: bool = False) -> None:
    args = [
        _ffmpeg(), "-hide_banner", "-nostdin", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=10:duration=1",
    ]
    maps = ["-map", "0:v:0"]
    codecs = [
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
    ]
    if audio:
        args.extend(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1"])
        maps.extend(["-map", "1:a:0"])
        codecs.extend(["-c:a", "aac"])
    if existing_subtitle:
        subtitle = tmp_path / f"{path.stem}-existing.srt"
        subtitle.write_text("1\n00:00:00,100 --> 00:00:00,500\nExisting subtitle\n", encoding="utf-8")
        args.extend(["-i", str(subtitle)])
        subtitle_input = 2 if audio else 1  # video is input 0; audio (when present) is input 1
        maps.extend(["-map", f"{subtitle_input}:s:0"])
        codecs.extend(["-c:s", "srt", "-metadata:s:s:0", "language=jpn"])
    args.extend(["-vf", "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"])
    subprocess.run([*args, *maps, *codecs, str(path)], check=True, capture_output=True, text=True, timeout=60)


def _write_mov_text_clip(path: Path, tmp_path: Path, *, audio: bool) -> None:
    """MP4 source whose existing subtitle track is mov_text, the only track MP4 can hold."""
    subtitle = tmp_path / f"{path.stem}-mov.srt"
    subtitle.write_text("1\n00:00:00,100 --> 00:00:00,500\nMov text track\n", encoding="utf-8")
    args = [_ffmpeg(), "-hide_banner", "-nostdin", "-y", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=10:duration=1"]
    maps = ["-map", "0:v:0"]
    codecs = [
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
    ]
    if audio:
        args.extend(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1"])
        maps.extend(["-map", "1:a:0"])
        codecs.extend(["-c:a", "aac"])
    args.extend(["-i", str(subtitle)])
    maps.extend(["-map", f"{2 if audio else 1}:s:0"])
    codecs.extend(["-c:s", "mov_text", "-metadata:s:s:0", "language=jpn"])
    args.extend(["-vf", "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"])
    subprocess.run([*args, *maps, *codecs, str(path)], check=True, capture_output=True, text=True, timeout=60)


def _output(tmp_path: Path, name: str) -> dict:
    return {
        "output_root": str(tmp_path / name),
        "temp_root": str(tmp_path / f"{name}-tmp"),
        "container": "auto",
        "codec": "h264",
        "quality": "same_as_source",
        "overwrite": "reject",
        "color_policy": "sdr_bt709_only",
    }


def _subtitle_body(source: Path, tmp_path: Path, *, subtitle: dict | None = None) -> dict:
    return {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "subtitle_only",
        "profile_id": None,
        "restoration_settings": None,
        "upscale": None,
        "subtitle": subtitle if subtitle is not None else {"checkpoint": "faster-whisper-small", "device": "cpu"},
        "output": _output(tmp_path, "out"),
    }


def _restore_subtitle_body(source: Path, tmp_path: Path, *, output_name: str = "restore-sub-out", container: str = "auto") -> dict:
    output = _output(tmp_path, output_name)
    output["container"] = container
    return {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_only_and_subtitle",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": None,
        "subtitle": {"checkpoint": "faster-whisper-small", "device": "auto"},
        "output": output,
    }


def _upscale_subtitle_body(source: Path, tmp_path: Path, *, output_name: str = "upscale-sub-out", container: str = "auto") -> dict:
    output = _output(tmp_path, output_name)
    output["container"] = container
    return {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "upscale_only_and_subtitle",
        "profile_id": None,
        "restoration_settings": None,
        "upscale": _upscale_settings(),
        "subtitle": {"checkpoint": "faster-whisper-small", "device": "auto"},
        "output": output,
    }


def _combined_body(source: Path, tmp_path: Path, *, output_name: str = "combined-out", container: str = "auto") -> dict:
    output = _output(tmp_path, output_name)
    output["container"] = container
    return {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_then_upscale_and_subtitle",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": _upscale_settings(),
        "subtitle": {"checkpoint": "faster-whisper-small", "device": "auto"},
        "output": output,
    }


def _upscale_settings() -> dict:
    return {
        "family": "fast",
        "model_id": "route-test-model",
        "scale": {"kind": "target", "width": 192, "height": 128},
        "temporal_stability": "off",
        "detail_synthesis": "balanced",
        "device_policy": "auto",
        "device_ids": [],
        "tile_size": None,
        "tile_overlap": None,
    }


def _fake_engine_available(monkeypatch) -> None:
    """Route-contract fixture only: reports the engine as available. Runs no ASR."""
    monkeypatch.setattr(
        api_app,
        "_subtitle_engine_status",
        lambda _settings: SimpleNamespace(available=True, reason_code="ready"),
    )


def _route_fixtures_for_combined(monkeypatch) -> None:
    """Route-contract fixture: restoration and upscale readiness are stubbed so only the subtitle contract decides."""
    monkeypatch.setattr(api_app, "_restoration_engine_reason", lambda _settings: None)
    monkeypatch.setattr(api_app, "_validate_upscale_engine", lambda _settings, _provider: upscale_api)


def _app(store: JobStore, *, port: int, executor=None, selectable: bool = True, **extra):
    return create_app(
        store=store,
        session_token=TOKEN,
        bound_port=port,
        session_id=f"subtitle-api-{port}",
        on_shutdown=lambda: None,
        v2_executor=executor,
        # Route fixture: stubs worker readiness so the subtitle engine gate is what decides.
        v2_model_is_selectable=(lambda: True) if selectable else None,
        **extra,
    )


def _count(db_path: Path, table: str) -> int:
    with sqlite3.connect(db_path) as connection:
        return int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _combined_app(store: JobStore, executor: _RecordingExecutor, port: int):
    return _app(
        store,
        port=port,
        executor=executor,
        engine_status_provider=lambda _model_id: SimpleNamespace(state="available", available=True, reason_code="ready"),
    )


@pytest.mark.skipif(NIR_013_PRESENT, reason="NIR-013 is installed; the absent-engine path is not applicable")
def test_absent_subtitle_engine_fails_closed_and_persists_nothing(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _write_clip(source, tmp_path, audio=True)
    store = JobStore(tmp_path / "absent-engine.sqlite3")
    executor = _RecordingExecutor()
    app = _app(store, port=45130, executor=executor)
    with TestClient(app, base_url="http://127.0.0.1:45130") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_subtitle_body(source, tmp_path),
        )
    assert response.status_code == 409, response.text
    error = response.json()["error"]
    assert error["code"] == "subtitle_engine_not_available"
    assert error["details"] == {"reason_code": "engine_not_installed"}
    assert executor.submitted == []
    assert _count(store.db_path, "v2_batches") == 0
    assert _count(store.db_path, "v2_jobs") == 0
    assert not (tmp_path / "out").exists()


def test_engine_reason_code_is_reported_and_never_reported_ready(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.mkv"
    _write_clip(source, tmp_path, audio=True)
    monkeypatch.setattr(
        api_app,
        "_subtitle_engine_status",
        lambda _settings: SimpleNamespace(available=False, reason_code="checkpoint_missing"),
    )
    store = JobStore(tmp_path / "reason.sqlite3")
    app = _app(store, port=45131, executor=_RecordingExecutor())
    with TestClient(app, base_url="http://127.0.0.1:45131") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_subtitle_body(source, tmp_path),
        )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["details"] == {"reason_code": "checkpoint_missing"}
    assert _count(store.db_path, "v2_batches") == 0


def test_engine_status_exception_fails_closed_without_leaking_detail(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.mkv"
    _write_clip(source, tmp_path, audio=True)

    def _raise(_settings):
        raise RuntimeError("C:\\private\\model-root path detail")

    monkeypatch.setattr(api_app, "_subtitle_engine_status", _raise)
    store = JobStore(tmp_path / "exception.sqlite3")
    app = _app(store, port=45132, executor=_RecordingExecutor())
    with TestClient(app, base_url="http://127.0.0.1:45132") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_subtitle_body(source, tmp_path),
        )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["details"] == {"reason_code": "subtitle_engine_unavailable"}
    assert "private" not in response.text
    assert _count(store.db_path, "v2_batches") == 0


def test_subtitle_only_batch_persists_frozen_settings_with_fixture_engine(tmp_path: Path, monkeypatch) -> None:
    # Source without subtitle streams: subtitle_only generates one English track into MP4.
    source = tmp_path / "source.mkv"
    _write_clip(source, tmp_path, audio=True)
    _fake_engine_available(monkeypatch)
    store = JobStore(tmp_path / "subtitle-api.sqlite3")
    executor = _RecordingExecutor()
    app = _app(store, port=45128, executor=executor)
    with TestClient(app, base_url="http://127.0.0.1:45128") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_subtitle_body(source, tmp_path),
        )
        assert response.status_code == 202, response.text
        payload = response.json()
        item = payload["items"][0]
        assert item["state"] == "queued"
        job = store.get_v2_job(item["job_id"])
        batch = store.get_v2_batch(payload["batch_id"])
        assert batch["settings"]["mode"] == "subtitle_only"
        assert batch["settings"]["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "cpu"}
        assert job["request"]["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "cpu"}
        assert job["request"]["subtitle_action"] == "generate"
        assert job["request"]["upscale"] is None
        assert job["request"]["restoration_settings"] is None
        assert Path(job["output_path"]).name == "source.subtitled.mp4"
        assert executor.submitted[0][0] == item["job_id"]
        assert executor.submitted[0][1]["request"]["mode"] == "subtitle_only"


@pytest.mark.skipif(not NIR_013_PRESENT, reason="requires integrated NIR-013 subtitle engine")
def test_real_nir013_engine_accepts_contract_checkpoint_and_reports_model_missing(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "real-engine.mkv"
    _write_clip(source, tmp_path, audio=True)
    missing_root = tmp_path / "empty-subtitle-models"
    missing_root.mkdir()
    monkeypatch.setenv("NIRMAL_SUBTITLE_MODEL_ROOT", str(missing_root))
    store = JobStore(tmp_path / "real-engine.sqlite3")
    executor = _RecordingExecutor()
    app = _app(store, port=45142, executor=executor, selectable=False)
    with TestClient(app, base_url="http://127.0.0.1:45142") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_subtitle_body(source, tmp_path, subtitle={"checkpoint": "faster-whisper-small", "device": "auto"}),
        )
    assert response.status_code == 409, response.text
    error = response.json()["error"]
    assert error["code"] == "subtitle_engine_not_available"
    assert error["details"]["reason_code"] == "model_missing"
    assert executor.submitted == []
    assert _count(store.db_path, "v2_batches") == 0


@pytest.mark.skipif(not NIR_013_PRESENT, reason="requires integrated NIR-013 subtitle engine")
def test_real_nir013_engine_uses_default_root_when_env_unset(monkeypatch) -> None:
    monkeypatch.delenv("NIRMAL_SUBTITLE_MODEL_ROOT", raising=False)
    status = api_app._subtitle_engine_status(None)
    assert status is not None
    assert status.checkpoint == "faster-whisper-small"
    assert status.reason_code != "unknown_checkpoint"
    assert status.reason_code != "invalid_model_root"


def test_subtitle_ready_alone_does_not_authorize_restore_only_or_health(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "gate.mkv"
    _write_clip(source, tmp_path, audio=True)
    _fake_engine_available(monkeypatch)
    _route_fixtures_for_combined(monkeypatch)
    store = JobStore(tmp_path / "subtitle-only-gate.sqlite3")
    executor = _RecordingExecutor()
    # selectable=False uses the production default video selector (no video engine ready).
    app = _app(store, port=45143, executor=executor, selectable=False)
    with TestClient(app, base_url="http://127.0.0.1:45143") as client:
        health = client.get("/api/v2/health", headers={"Authorization": f"Bearer {TOKEN}"})
        assert health.status_code == 200
        assert health.json()["processing_workers_ready"] is False

        restore_response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={
                "sources": [{"kind": "file", "path": str(source)}],
                "recursive": False,
                "on_error": "continue",
                "mode": "restore_only",
                "profile_id": None,
                "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
                "upscale": None,
                "output": _output(tmp_path, "restore-blocked"),
            },
        )
        assert restore_response.status_code == 503, restore_response.text
        assert restore_response.json()["error"]["code"] == "workers_not_ready"

        for blocked_body in (
            _restore_subtitle_body(source, tmp_path, output_name="rsub-blocked"),
            _upscale_subtitle_body(source, tmp_path, output_name="usub-blocked"),
        ):
            blocked = client.post(
                "/api/v2/batches",
                headers={"Authorization": f"Bearer {TOKEN}"},
                json=blocked_body,
            )
            assert blocked.status_code == 503, blocked.text
            assert blocked.json()["error"]["code"] == "workers_not_ready"

        combined_blocked = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_combined_body(source, tmp_path, output_name="comb-blocked"),
        )
        assert combined_blocked.status_code == 503, combined_blocked.text
        assert combined_blocked.json()["error"]["code"] == "workers_not_ready"

        assert executor.submitted == []
        assert _count(store.db_path, "v2_batches") == 0
        assert _count(store.db_path, "v2_jobs") == 0

        # subtitle_only IS accepted when executor is bound and subtitle engine is ready,
        # without flipping processing_workers_ready to True.
        sub_response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_subtitle_body(source, tmp_path),
        )
        assert sub_response.status_code == 202, sub_response.text
        assert len(executor.submitted) == 1
        assert executor.submitted[0][1]["request"]["mode"] == "subtitle_only"


def test_subtitle_only_source_with_existing_subtitles_is_an_explicit_skip(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "already-subtitled.mkv"
    _write_clip(source, tmp_path, audio=True, existing_subtitle=True)
    _fake_engine_available(monkeypatch)
    store = JobStore(tmp_path / "skip.sqlite3")
    executor = _RecordingExecutor()
    app = _app(store, port=45135, executor=executor)
    with TestClient(app, base_url="http://127.0.0.1:45135") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_subtitle_body(source, tmp_path),
        )
        assert response.status_code == 202, response.text
        payload = response.json()
        item = payload["items"][0]
        assert payload["state"] == "no_work"
        assert store.get_v2_batch(payload["batch_id"])["state"] == "no_work"
    assert item["state"] == "skipped"
    assert item["job_id"] is None
    assert item["error"] is None
    assert item["reason"] == "subtitle_stream_present"
    assert payload["accepted_count"] == 0
    assert payload["rejected_count"] == 0
    assert payload["skipped_count"] == 1
    # The batch is recorded as no_work: no job, no hand-off, and no output file.
    assert _count(store.db_path, "v2_batches") == 1
    assert _count(store.db_path, "v2_jobs") == 0
    assert executor.submitted == []
    assert not (tmp_path / "out").exists()


def test_subtitle_job_route_reports_existing_subtitles_as_skipped_without_a_job(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "single-subtitled.mkv"
    _write_clip(source, tmp_path, audio=True, existing_subtitle=True)
    _fake_engine_available(monkeypatch)
    store = JobStore(tmp_path / "skip-job-route.sqlite3")
    executor = _RecordingExecutor()
    app = _app(store, port=45136, executor=executor)
    body = {
        "source": {"kind": "file", "path": str(source)},
        "restoration_settings": None,
        "upscale": None,
        "subtitle": {"checkpoint": "faster-whisper-small", "device": "cpu"},
        "output": _output(tmp_path, "skip-job-out"),
        "mode": "subtitle_only",
    }
    with TestClient(app, base_url="http://127.0.0.1:45136") as client:
        response = client.post("/api/v2/jobs", headers={"Authorization": f"Bearer {TOKEN}"}, json=body)
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "subtitle_already_present"
    assert error["details"] == {"reason_code": "subtitle_stream_present"}
    assert _count(store.db_path, "v2_batches") == 0
    assert _count(store.db_path, "v2_jobs") == 0
    assert _count(store.db_path, "v2_events") == 0
    assert executor.submitted == []
    assert not (tmp_path / "skip-job-out").exists()


def test_subtitle_job_route_carries_subtitle_settings(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "single.mkv"
    _write_clip(source, tmp_path, audio=True)
    _fake_engine_available(monkeypatch)
    store = JobStore(tmp_path / "job-route.sqlite3")
    executor = _RecordingExecutor()
    app = _app(store, port=45133, executor=executor)
    body = {
        "source": {"kind": "file", "path": str(source)},
        "restoration_settings": None,
        "upscale": None,
        "subtitle": {"checkpoint": "faster-whisper-small", "device": "auto"},
        "output": _output(tmp_path, "job-out"),
        "mode": "subtitle_only",
    }
    with TestClient(app, base_url="http://127.0.0.1:45133") as client:
        response = client.post("/api/v2/jobs", headers={"Authorization": f"Bearer {TOKEN}"}, json=body)
        assert response.status_code == 202, response.text
        job = store.get_v2_job(response.json()["job_id"])
    assert job["request"]["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "auto"}
    assert Path(job["output_path"]).name == "single.subtitled.mp4"


def test_subtitle_mode_rejects_source_without_audio_at_preflight(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "silent.mkv"
    _write_clip(source, tmp_path, audio=False)
    _fake_engine_available(monkeypatch)
    store = JobStore(tmp_path / "no-audio.sqlite3")
    app = _app(store, port=45134, executor=_RecordingExecutor())
    body = {
        "source": {"kind": "file", "path": str(source)},
        "restoration_settings": None,
        "upscale": None,
        "subtitle": {"checkpoint": "faster-whisper-small", "device": "cpu"},
        "output": _output(tmp_path, "silent-out"),
        "mode": "subtitle_only",
    }
    with TestClient(app, base_url="http://127.0.0.1:45134") as client:
        response = client.post("/api/v2/jobs", headers={"Authorization": f"Bearer {TOKEN}"}, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "subtitle_audio_missing"
    assert _count(store.db_path, "v2_batches") == 0
    assert _count(store.db_path, "v2_jobs") == 0


def test_restore_and_upscale_subtitle_modes_persist_frozen_settings(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "single-stage.mkv"
    _write_clip(source, tmp_path, audio=True)
    _fake_engine_available(monkeypatch)
    _route_fixtures_for_combined(monkeypatch)
    store = JobStore(tmp_path / "single-stage-sub.sqlite3")
    executor = _RecordingExecutor()
    app = _combined_app(store, executor, port=45144)
    with TestClient(app, base_url="http://127.0.0.1:45144") as client:
        restore_resp = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_restore_subtitle_body(source, tmp_path),
        )
        assert restore_resp.status_code == 202, restore_resp.text
        restore_job = store.get_v2_job(restore_resp.json()["items"][0]["job_id"])
        assert restore_job["request"]["mode"] == "restore_only_and_subtitle"
        assert restore_job["request"]["upscale"] is None
        assert restore_job["request"]["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "auto"}
        assert restore_job["request"]["subtitle_action"] == "generate"
        assert Path(restore_job["output_path"]).name == "single-stage.restored-subtitled.mp4"

        upscale_resp = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_upscale_subtitle_body(source, tmp_path),
        )
        assert upscale_resp.status_code == 202, upscale_resp.text
        upscale_job = store.get_v2_job(upscale_resp.json()["items"][0]["job_id"])
        assert upscale_job["request"]["mode"] == "upscale_only_and_subtitle"
        assert upscale_job["request"]["restoration_settings"] is None
        assert upscale_job["request"]["upscale"]["model_id"] == "route-test-model"
        assert upscale_job["request"]["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "auto"}
        assert upscale_job["request"]["subtitle_action"] == "generate"
        assert Path(upscale_job["output_path"]).name == "single-stage.upscaled-subtitled.mp4"


def test_restore_only_and_subtitle_fails_closed_when_restoration_unavailable(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "no-restore-single.mkv"
    _write_clip(source, tmp_path, audio=True)
    _fake_engine_available(monkeypatch)
    monkeypatch.delenv("NIRMAL_LTX_WORKER_PYTHON", raising=False)
    monkeypatch.delenv("KUKKIRI_WEIGHTS_ROOT", raising=False)
    monkeypatch.delenv("NIRMAL_WEIGHTS_ROOTS", raising=False)
    store = JobStore(tmp_path / "no-restore-single.sqlite3")
    executor = _RecordingExecutor()
    app = _app(store, port=45145, executor=executor)
    with TestClient(app, base_url="http://127.0.0.1:45145") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_restore_subtitle_body(source, tmp_path, output_name="no-restore-single-out"),
        )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "engine_not_available"
    assert response.json()["error"]["details"] == {"model_id": "kiyo-ltx-v1.2", "reason_code": "worker_disabled"}
    assert executor.submitted == []
    assert _count(store.db_path, "v2_batches") == 0


def test_combined_restore_then_upscale_and_subtitle_is_accepted_when_ready(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "combined-source.mkv"
    _write_clip(source, tmp_path, audio=True)
    _fake_engine_available(monkeypatch)
    _route_fixtures_for_combined(monkeypatch)
    store = JobStore(tmp_path / "combined-subtitle-api.sqlite3")
    executor = _RecordingExecutor()
    app = _combined_app(store, executor, port=45129)
    with TestClient(app, base_url="http://127.0.0.1:45129") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_combined_body(source, tmp_path),
        )
        assert response.status_code == 202, response.text
        batch_job = store.get_v2_job(response.json()["items"][0]["job_id"])
        assert batch_job["request"]["mode"] == "restore_then_upscale_and_subtitle"
        assert batch_job["request"]["subtitle"]["checkpoint"] == "faster-whisper-small"

        job_body = {
            "source": {"kind": "file", "path": str(source)},
            "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
            "upscale": _upscale_settings(),
            "subtitle": {"checkpoint": "faster-whisper-small", "device": "auto"},
            "output": _output(tmp_path, "combined-job-out"),
            "mode": "restore_then_upscale_and_subtitle",
        }
        job_response = client.post(
            "/api/v2/jobs",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=job_body,
        )
        assert job_response.status_code == 202, job_response.text
        direct_job = store.get_v2_job(job_response.json()["job_id"])
        assert direct_job["request"]["mode"] == "restore_then_upscale_and_subtitle"
    assert len(executor.submitted) == 2
    assert _count(store.db_path, "v2_batches") == 2
    assert _count(store.db_path, "v2_jobs") == 2


def test_post_create_handoff_worker_unavailable_preserves_queued_state(tmp_path: Path, monkeypatch) -> None:
    first_source = tmp_path / "a-ready.mkv"
    second_source = tmp_path / "b-deferred.mkv"
    _write_clip(first_source, tmp_path, audio=True)
    _write_clip(second_source, tmp_path, audio=True)
    _fake_engine_available(monkeypatch)

    class _FlakyExecutor:
        def __init__(self) -> None:
            self.submitted: list[str] = []

        async def submit(self, job_id: str, snapshot: dict, _on_finished) -> None:
            if Path(snapshot["request"]["source"]["path"]).name == "b-deferred.mkv":
                raise api_app.V2WorkerUnavailable("engine went unavailable during handoff")
            self.submitted.append(job_id)

        async def request_stop(self, _job_id: str) -> None:
            return None

    store = JobStore(tmp_path / "handoff-deferred.sqlite3")
    executor = _FlakyExecutor()
    app = _app(store, port=45146, executor=executor)
    body = _subtitle_body(first_source, tmp_path)
    body["sources"] = [{"kind": "file", "path": str(first_source)}, {"kind": "file", "path": str(second_source)}]
    body["output"] = _output(tmp_path, "handoff-out")
    with TestClient(app, base_url="http://127.0.0.1:45146") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=body,
        )
        assert response.status_code == 202, response.text
        payload = response.json()
        assert payload["state"] == "queued"
        assert payload["accepted_count"] == 2
        assert [item["state"] for item in payload["items"]] == ["queued", "queued"]
        assert all(item["error"] is None for item in payload["items"])
        assert len(executor.submitted) == 1
        deferred_job = store.get_v2_job(payload["items"][1]["job_id"])
        assert deferred_job["state"] == "queued"
        assert deferred_job["error"] is None


def test_combined_mode_fails_closed_when_restoration_engine_is_unavailable(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "no-restore.mkv"
    _write_clip(source, tmp_path, audio=True)
    _fake_engine_available(monkeypatch)
    # No LTX worker interpreter and no weights root: the restoration engine is not available.
    monkeypatch.delenv("NIRMAL_LTX_WORKER_PYTHON", raising=False)
    monkeypatch.delenv("KUKKIRI_WEIGHTS_ROOT", raising=False)
    monkeypatch.delenv("NIRMAL_WEIGHTS_ROOTS", raising=False)
    store = JobStore(tmp_path / "no-restore.sqlite3")
    executor = _RecordingExecutor()
    app = _app(store, port=45137, executor=executor)
    with TestClient(app, base_url="http://127.0.0.1:45137") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_restore_subtitle_body(source, tmp_path, output_name="no-restore-out"),
        )
    assert response.status_code == 409, response.text
    error = response.json()["error"]
    assert error["code"] == "engine_not_available"
    assert error["details"] == {"model_id": "kiyo-ltx-v1.2", "reason_code": "worker_disabled"}
    assert executor.submitted == []
    assert _count(store.db_path, "v2_batches") == 0
    assert _count(store.db_path, "v2_jobs") == 0
    assert not (tmp_path / "no-restore-out").exists()


def test_restoration_readiness_reports_missing_weights_without_running_inference(tmp_path: Path, monkeypatch) -> None:
    weights = tmp_path / "empty-weights"
    weights.mkdir()
    monkeypatch.setenv("NIRMAL_LTX_WORKER_PYTHON", sys.executable)
    monkeypatch.setenv("NIRMAL_WEIGHTS_ROOTS", str(weights))
    monkeypatch.delenv("KUKKIRI_WEIGHTS_ROOT", raising=False)
    # Read-only readiness: the worker interpreter is configured, but the pinned weights are absent.
    assert api_app._restoration_engine_reason(RestorationSettings()) == "weights_unavailable"


def test_combined_mode_preserves_existing_mov_text_track_and_skips_generation(tmp_path: Path, monkeypatch) -> None:
    # Silent source: skipping generation means no audio is required.
    source = tmp_path / "combined-mov.mp4"
    _write_mov_text_clip(source, tmp_path, audio=False)
    _fake_engine_available(monkeypatch)
    _route_fixtures_for_combined(monkeypatch)
    store = JobStore(tmp_path / "combined-preserve.sqlite3")
    executor = _RecordingExecutor()
    app = _combined_app(store, executor, port=45138)
    with TestClient(app, base_url="http://127.0.0.1:45138") as client:
        response = client.post("/api/v2/batches", headers={"Authorization": f"Bearer {TOKEN}"}, json=_restore_subtitle_body(source, tmp_path))
        assert response.status_code == 202, response.text
        item = response.json()["items"][0]
        assert item["state"] == "queued"
        job = store.get_v2_job(item["job_id"])
    assert job["request"]["subtitle_action"] == "preserve_existing"
    # auto selects MP4 because mov_text is the MP4-safe track; no new subtitle is generated.
    assert Path(job["output_path"]).name == "combined-mov.restored-subtitled.mp4"


def test_combined_mode_preserves_existing_track_without_subtitle_engine(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "combined-no-engine.mp4"
    _write_mov_text_clip(source, tmp_path, audio=False)
    monkeypatch.setattr(
        api_app,
        "_subtitle_engine_status",
        lambda _settings: SimpleNamespace(available=False, reason_code="checkpoint_missing"),
    )
    _route_fixtures_for_combined(monkeypatch)
    store = JobStore(tmp_path / "combined-no-engine.sqlite3")
    executor = _RecordingExecutor()
    app = _combined_app(store, executor, port=45148)
    with TestClient(app, base_url="http://127.0.0.1:45148") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_restore_subtitle_body(source, tmp_path),
        )
        assert response.status_code == 202, response.text
        item = response.json()["items"][0]
        job = store.get_v2_job(item["job_id"])
        assert job["request"]["subtitle_action"] == "preserve_existing"
        assert executor.submitted
        assert _count(store.db_path, "v2_jobs") == 1


def test_combined_mode_auto_keeps_srt_source_in_mkv(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "combined-srt.mkv"
    _write_clip(source, tmp_path, audio=True, existing_subtitle=True)
    _fake_engine_available(monkeypatch)
    _route_fixtures_for_combined(monkeypatch)
    store = JobStore(tmp_path / "combined-srt.sqlite3")
    executor = _RecordingExecutor()
    app = _combined_app(store, executor, port=45139)
    with TestClient(app, base_url="http://127.0.0.1:45139") as client:
        response = client.post("/api/v2/batches", headers={"Authorization": f"Bearer {TOKEN}"}, json=_restore_subtitle_body(source, tmp_path))
        assert response.status_code == 202, response.text
        item = response.json()["items"][0]
        assert item["state"] == "queued"
        job = store.get_v2_job(item["job_id"])
    assert job["request"]["subtitle_action"] == "preserve_existing"
    assert Path(job["output_path"]).name == "combined-srt.restored-subtitled.mkv"


def test_combined_mode_rejects_existing_track_that_the_requested_container_cannot_hold(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "explicit-mp4.mkv"
    _write_clip(source, tmp_path, audio=True, existing_subtitle=True)  # SubRip cannot be stream-copied into MP4
    _fake_engine_available(monkeypatch)
    _route_fixtures_for_combined(monkeypatch)
    store = JobStore(tmp_path / "incompatible-batch.sqlite3")
    executor = _RecordingExecutor()
    app = _combined_app(store, executor, port=45140)
    with TestClient(app, base_url="http://127.0.0.1:45140") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_upscale_subtitle_body(source, tmp_path, output_name="incompatible-out", container="mp4"),
        )
    assert response.status_code == 202, response.text
    payload = response.json()
    item = payload["items"][0]
    assert item["state"] == "rejected"
    assert item["job_id"] is None
    assert item["error"]["code"] == "subtitle_container_incompatible"
    assert item["error"]["details"] == {"reason_code": "subtitle_container_incompatible", "codecs": ["subrip"], "container": "mp4"}
    assert payload["accepted_count"] == 0
    assert payload["rejected_count"] == 1
    assert _count(store.db_path, "v2_jobs") == 0
    assert executor.submitted == []


def test_combined_job_route_turns_container_incompatibility_into_a_422(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "job-incompatible.mkv"
    _write_clip(source, tmp_path, audio=True, existing_subtitle=True)
    _fake_engine_available(monkeypatch)
    _route_fixtures_for_combined(monkeypatch)
    store = JobStore(tmp_path / "incompatible-job.sqlite3")
    executor = _RecordingExecutor()
    app = _combined_app(store, executor, port=45141)
    body = {
        "source": {"kind": "file", "path": str(source)},
        "restoration_settings": None,
        "upscale": _upscale_settings(),
        "subtitle": {"checkpoint": "faster-whisper-small", "device": "auto"},
        "output": {**_output(tmp_path, "job-incompatible-out"), "container": "mp4"},
        "mode": "upscale_only_and_subtitle",
    }
    with TestClient(app, base_url="http://127.0.0.1:45141") as client:
        response = client.post("/api/v2/jobs", headers={"Authorization": f"Bearer {TOKEN}"}, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "subtitle_container_incompatible"
    assert _count(store.db_path, "v2_batches") == 0
    assert _count(store.db_path, "v2_jobs") == 0
    assert executor.submitted == []
