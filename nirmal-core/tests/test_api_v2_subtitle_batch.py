"""API v2 subtitle batch contract tests.

NIR-013 (the offline subtitle engine) is not present in this build. Tests that run
without it prove fail-closed behavior. Tests that need an "available" engine stub
``engine_status`` only to exercise the route contract; they never run ASR and never
claim the engine is ready.
"""

from __future__ import annotations

import importlib.util
import shutil
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import nirmal.api.app as api_app
import nirmal.upscale as upscale_api
from nirmal.api.app import create_app
from nirmal.core import JobStore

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
        "subtitle": subtitle if subtitle is not None else {"checkpoint": "tiny", "device": "cpu"},
        "output": _output(tmp_path, "out"),
    }


def _fake_engine_available(monkeypatch) -> None:
    """Route-contract fixture only: reports the engine as available. Runs no ASR."""
    monkeypatch.setattr(
        api_app,
        "_subtitle_engine_status",
        lambda _settings: SimpleNamespace(available=True, reason_code="ready"),
    )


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
    # Source already has a subtitle stream: output is MKV and generation would be skipped by the engine.
    source = tmp_path / "source.mkv"
    _write_clip(source, tmp_path, audio=True, existing_subtitle=True)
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
        assert batch["settings"]["subtitle"] == {"checkpoint": "tiny", "device": "cpu"}
        assert job["request"]["subtitle"] == {"checkpoint": "tiny", "device": "cpu"}
        assert job["request"]["upscale"] is None
        assert job["request"]["restoration_settings"] is None
        assert Path(job["output_path"]).name == "source.subtitled.mkv"
        assert executor.submitted[0][0] == item["job_id"]
        assert executor.submitted[0][1]["request"]["mode"] == "subtitle_only"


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
        "subtitle": {"checkpoint": "medium", "device": "auto"},
        "output": _output(tmp_path, "job-out"),
        "mode": "subtitle_only",
    }
    with TestClient(app, base_url="http://127.0.0.1:45133") as client:
        response = client.post("/api/v2/jobs", headers={"Authorization": f"Bearer {TOKEN}"}, json=body)
        assert response.status_code == 202, response.text
        job = store.get_v2_job(response.json()["job_id"])
    assert job["request"]["subtitle"] == {"checkpoint": "medium", "device": "auto"}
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
        "subtitle": {"checkpoint": "tiny", "device": "cpu"},
        "output": _output(tmp_path, "silent-out"),
        "mode": "subtitle_only",
    }
    with TestClient(app, base_url="http://127.0.0.1:45134") as client:
        response = client.post("/api/v2/jobs", headers={"Authorization": f"Bearer {TOKEN}"}, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "subtitle_audio_missing"
    assert _count(store.db_path, "v2_jobs") == 0


def test_combined_batch_persists_frozen_settings_with_fixture_engine(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "combined-source.mkv"
    _write_clip(source, tmp_path, audio=True)
    _fake_engine_available(monkeypatch)
    # The shipped registry has no selectable inference model; this route fixture only
    # checks request persistence and executor hand-off. Real mux is in test_muxer_subtitles.py.
    model_id = "route-test-model"
    monkeypatch.setattr(api_app, "_validate_upscale_engine", lambda _settings, _provider: upscale_api)
    upscale = {
        "family": "fast",
        "model_id": model_id,
        "scale": {"kind": "target", "width": 192, "height": 128},
        "temporal_stability": "off",
        "detail_synthesis": "balanced",
        "device_policy": "auto",
        "device_ids": [],
        "tile_size": None,
        "tile_overlap": None,
    }
    store = JobStore(tmp_path / "combined-subtitle-api.sqlite3")
    executor = _RecordingExecutor()
    app = _app(
        store,
        port=45129,
        executor=executor,
        engine_status_provider=lambda _model_id: SimpleNamespace(state="available", available=True, reason_code="ready"),
    )
    body = {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_then_upscale_and_subtitle",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": upscale,
        "subtitle": {"checkpoint": "medium", "device": "auto"},
        "output": _output(tmp_path, "combined-out"),
    }
    with TestClient(app, base_url="http://127.0.0.1:45129") as client:
        response = client.post("/api/v2/batches", headers={"Authorization": f"Bearer {TOKEN}"}, json=body)
        assert response.status_code == 202, response.text
        payload = response.json()
        item = payload["items"][0]
        job = store.get_v2_job(item["job_id"])
        batch = store.get_v2_batch(payload["batch_id"])
        assert batch["settings"]["mode"] == "restore_then_upscale_and_subtitle"
        assert batch["settings"]["subtitle"] == {"checkpoint": "medium", "device": "auto"}
        assert job["request"]["restoration_settings"]["model_id"] == "kiyo-ltx-v1.2"
        assert job["request"]["upscale"]["model_id"] == model_id
        assert job["request"]["subtitle"] == {"checkpoint": "medium", "device": "auto"}
        assert Path(job["output_path"]).name == "combined-source.restored-upscaled-subtitled.mp4"
        assert executor.submitted[0][1]["request"]["mode"] == "restore_then_upscale_and_subtitle"
