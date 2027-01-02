from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import stat
import struct
import threading
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

import nirmal.api.app as app_module
import nirmal.api.model_hub as model_hub_module
import nirmal.core.checkpoints as checkpoints_module
import nirmal.core.log_buffer as log_buffer_module
import nirmal.core.models_v2 as models_v2_module
import nirmal.core.store as store_module
import nirmal.models.downloader as model_downloader
import nirmal.nemo_lora.runner as nemo_runner
import nirmal.subtitles.download as subtitle_download
import nirmal.subtitles.engine as subtitle_engine
from nirmal.api.lora import _resolved_local_directory
from nirmal.api.model_hub import (
    DownloadTarget,
    LocalRuntime,
    ModelDownloadManager,
    ModelHub,
    ModelHubError,
    download_pinned_file,
)
from nirmal.core import JobStore
from nirmal.core.errors import NotFoundError, ValidationFailure
from nirmal.core.paths import is_safe_local_path
from nirmal.core.models import _valid_local_absolute_path
from nirmal.nemo_lora.models import NeMoMountRole, NeMoMountSpec
from nirmal.nemo_lora.validation import validate_host_path


def _request(root: Path, sources: list[Path]) -> dict:
    return {
        "sources": [{"kind": "file", "path": str(source)} for source in sources],
        "recursive": False,
        "on_error": "continue",
        "mode": "upscale_only",
        "profile_id": None,
        "restoration_settings": None,
        "upscale": {
            "family": "fast",
            "model_id": "wave9-test-model",
            "quality_preset": "balanced",
            "scale": {"kind": "factor", "value": 2.0},
            "target_policy": "preserve_aspect",
            "temporal_stability": "off",
            "detail_synthesis": "balanced",
            "device_policy": "auto",
            "device_ids": [],
            "tile_size": None,
            "tile_overlap": None,
            "segmentation": {"enabled": "auto", "target_part_duration_seconds": 300, "hard_cut_snap_tolerance_seconds": 30, "keep_parts": True},
        },
        "subtitle": None,
        "segmentation": {"enabled": "auto", "target_part_duration_seconds": 300, "hard_cut_snap_tolerance_seconds": 30, "keep_parts": True},
        "output": {
            "output_root": str(root),
            "temp_root": str(root),
            "container": "auto",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }


def _create_batch(store: JobStore, root: Path, *, count: int = 1) -> tuple[str, list[str]]:
    if store._connection is None:
        store.initialize()
    batch_id = str(uuid.uuid4())
    sources = [root / f"source-{index}.mkv" for index in range(count)]
    request = _request(root, sources)
    probe = {"width": 16, "height": 16, "fps_num": 25, "fps_den": 1, "frame_count": 4, "duration_seconds": 0.16}
    job_ids = [str(uuid.uuid4()) for _ in sources]
    manifest = [
        {
            "input": str(source),
            "size_bytes": 100,
            "mtime_ns": 200,
            "state": "queued",
            "job_id": job_id,
            "error": None,
            "output_path": str(root / f"output-{index}.mkv"),
            "probe": probe,
        }
        for index, (source, job_id) in enumerate(zip(sources, job_ids, strict=True))
    ]
    store.create_v2_batch(batch_id, request, manifest)
    return batch_id, job_ids


class _NoopExecutor:
    supported_modes = {"upscale_only"}

    async def submit(self, job_id, snapshot, on_finished) -> None:
        return None

    async def request_stop(self, job_id: str) -> None:
        return None


@pytest.mark.parametrize(
    "value",
    [
        r"\\server\share\file.png",
        "//server/share/file.png",
        r"\/server/share/file.png",
        r"/\server\share\file.png",
        r"\\?\C:\device\file.png",
        r"\\.\C:\device\file.png",
        r"C:relative\file.png",
    ],
)
def test_shared_local_path_guard_rejects_unc_device_and_drive_relative_forms(value: str) -> None:
    assert not is_safe_local_path(value)
    assert not _valid_local_absolute_path(value)
    assert not model_hub_module._absolute_local(value)
    with pytest.raises(ValidationFailure):
        validate_host_path(value)
    with pytest.raises(ValidationFailure):
        _resolved_local_directory(value, field="path")
    with pytest.raises(ValueError):
        models_v2_module._absolute_local_path(value, "path")
    with pytest.raises(ValueError):
        app_module._validate_still_image_paths(value, r"C:\local\out.png")


def test_shared_local_path_guard_accepts_local_absolute_forms() -> None:
    assert is_safe_local_path(r"C:\models\weight.bin")
    assert is_safe_local_path("/tmp/models/weight.bin")


def test_reference_face_path_is_bounded_local_and_checked_before_reparse_walk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reference = tmp_path / "reference.png"
    reference.write_bytes(b"png")
    assert app_module._validate_reference_face_file(str(reference)) == str(reference.resolve())
    with pytest.raises(ValueError, match="4096"):
        app_module._validate_reference_face_file("x" * 4097)
    with pytest.raises(ValueError, match="absolute local"):
        app_module._validate_reference_face_file(r"\/host/share/ref.png")
    monkeypatch.setattr(app_module, "_has_reparse_component", lambda *_args: pytest.fail("path guard must run before the reparse walk"))
    with pytest.raises(ValueError):
        app_module._validate_reference_face_file(r"\\server\share\ref.png")
    with pytest.raises(ValueError):
        app_module._validate_reference_face_file("x" * 4097)

    with pytest.raises(Exception):
        app_module.StillImageRestoreRequest.model_validate({
            "input_path": "C:\\in.png",
            "output_path": "C:\\out.png",
            "reference_face_path": "x" * 4097,
        })


def test_restore_image_returns_conflict_when_gpu_gate_is_busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source.png"
    output = tmp_path / "output.png"
    from PIL import Image

    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(source)
    gate = app_module.GpuWorkGate()
    assert gate.try_acquire("existing")
    monkeypatch.setattr(app_module, "GpuWorkGate", lambda: gate)
    app = app_module.create_app(
        store=JobStore(tmp_path / "restore-busy.sqlite3"),
        session_token="wave9-token",
        bound_port=45678,
        session_id="wave9-restore-busy",
        on_shutdown=lambda: None,
        v2_executor=_NoopExecutor(),
    )
    with TestClient(app, base_url="http://127.0.0.1:45678") as client:
        response = client.post(
            "/api/v2/restore/image",
            headers={"Authorization": "Bearer wave9-token"},
            json={"input_path": str(source), "output_path": str(output)},
        )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"
    assert not output.exists()


@pytest.mark.parametrize("relpath", ["", "../outside.mkv", "parts//part.mkv", r"C:relative.mkv", r"C:\outside.mkv", r"\rooted.mkv"])
def test_checkpoint_and_store_reject_unsafe_relative_paths(tmp_path: Path, relpath: str) -> None:
    identity = {"model": "test"}
    stored = {
        "identity_json": checkpoints_module.canonical_json(identity),
        "identity_fingerprint": checkpoints_module.identity_fingerprint(identity),
        "output_relpath": relpath,
        "output_sha256": "0" * 64,
    }
    assert not checkpoints_module.evaluate_checkpoint(stored, identity, tmp_path).accepted
    with JobStore(tmp_path / "unsafe-relative.sqlite3") as store:
        batch_id, (job_id,) = _create_batch(store, tmp_path / "out")
        with pytest.raises(ValidationFailure):
            store.save_upscale_checkpoint(
                job_id,
                attempt=1,
                window_index=0,
                window_start=0,
                window_end=0,
                pts=0,
                time_base_num=1,
                time_base_den=25,
                identity=identity,
                output_relpath=relpath,
                output_sha256="0" * 64,
            )
        with pytest.raises(ValidationFailure):
            store.create_job_part(job_id, 0, 0, 0, 0, 0, 1, 25, 0, 0, relpath)


def test_reparse_walk_uses_lexists_for_dangling_link(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dangling = tmp_path / "dangling-link"
    monkeypatch.setattr(store_module.os.path, "lexists", lambda path: Path(path) == dangling)
    monkeypatch.setattr(store_module.os, "lstat", lambda path: SimpleNamespace(st_mode=stat.S_IFLNK, st_file_attributes=0))
    assert store_module._has_reparse_component(dangling)


def test_v2_event_cursor_requires_existing_batch(tmp_path: Path) -> None:
    with JobStore(tmp_path / "event-cursor.sqlite3") as store:
        with pytest.raises(NotFoundError):
            store.v2_event_cursor(str(uuid.uuid4()))


def test_has_active_video_work_includes_v2_jobs(tmp_path: Path) -> None:
    with JobStore(tmp_path / "active-v2.sqlite3") as store:
        _batch_id, (job_id,) = _create_batch(store, tmp_path / "out")
        assert store.has_active_video_work()
        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state='completed' WHERE job_id=?", (job_id,))
        assert not store.has_active_video_work()


def test_queued_v2_stop_preserves_resume_eligibility_from_checkpoint(tmp_path: Path) -> None:
    with JobStore(tmp_path / "queued-stop.sqlite3") as store:
        _batch_id, (job_id,) = _create_batch(store, tmp_path / "out")
        store.save_upscale_checkpoint(
            job_id,
            attempt=1,
            window_index=0,
            window_start=0,
            window_end=0,
            pts=0,
            time_base_num=1,
            time_base_den=25,
            identity={"model": "test"},
            output_relpath="parts/checkpoint.bin",
            output_sha256="0" * 64,
        )
        result = store.request_v2_stop(job_id)
        assert result["snapshot"]["state"] == "stopped"
        assert result["snapshot"]["resume_eligible"] is True


@pytest.mark.parametrize("sibling_state,expected_batch_state", [("paused", "queued"), ("completed", "completed")])
def test_stop_refreshes_batch_aggregate_without_marking_siblings_stopped(
    tmp_path: Path,
    sibling_state: str,
    expected_batch_state: str,
) -> None:
    with JobStore(tmp_path / f"stop-sibling-{sibling_state}.sqlite3") as store:
        batch_id, (stopped_job, sibling_job) = _create_batch(store, tmp_path / "out", count=2)
        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state=? WHERE job_id=?", (sibling_state, sibling_job))
            store._write_v2_manifest_item(connection, sibling_job, sibling_state)
        store.request_v2_stop(stopped_job)
        assert store.get_v2_job(stopped_job)["state"] == "stopped"
        assert store.get_v2_batch(batch_id)["state"] == expected_batch_state


def test_complete_v2_stop_verifies_partial_media_outside_write_transaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "out"
    root.mkdir()
    with JobStore(tmp_path / "stop-verify.sqlite3") as store:
        batch_id, (job_id,) = _create_batch(store, root)
        part = store.create_job_part(job_id, 0, 0, 0, 0, 0, 1, 25, 0, 0, ".nirmal-parts/part.mkv")
        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state='stopping' WHERE job_id=?", (job_id,))
            connection.execute(
                "UPDATE job_parts SET state='ready',sha256=?,frame_count=1,verification_result_json=? WHERE part_id=?",
                ("0" * 64, json.dumps({"verdict": "pass"}), part["part_id"]),
            )
            store._write_v2_manifest_item(connection, job_id, "stopping")
        observed: list[bool] = []

        def verify(*_args) -> bool:
            observed.append(store._lock._is_owned())
            return True

        monkeypatch.setattr(store_module, "_verify_partial_media", verify)
        partial = root / "source-0.partial.mkv"
        partial.write_bytes(b"verified by test seam")
        stopped = store.complete_v2_stop(job_id, partial_output_path=str(partial), assembly_verified=True)
        assert observed == [False]
        assert stopped["state"] == "stopped"
        assert store.get_v2_batch(batch_id)["state"] == "stopped"


def test_fail_submission_refreshes_batch_and_emits_state(tmp_path: Path) -> None:
    with JobStore(tmp_path / "fail-submission.sqlite3") as store:
        batch_id, (failed_job, queued_job) = _create_batch(store, tmp_path / "out", count=2)
        store.fail_v2_submission(failed_job)
        batch_events = [event for event in store.v2_events_after(batch_id, 0) if event["type"] == "batch.snapshot"]
        assert batch_events[-1]["data"]["state"] == "queued"
        assert batch_events[-1]["data"]["counts"]["queued"] == 1
        assert store.get_v2_job(queued_job)["state"] == "queued"


def test_publish_job_part_rejects_reparse_and_renames_inside_transaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "out"
    parts_dir = root / "parts"
    parts_dir.mkdir(parents=True)
    temporary = parts_dir / "part.tmp.mkv"
    destination = parts_dir / "part-0000.mkv"
    with av.open(str(temporary), mode="w") as output:
        stream = output.add_stream("mpeg4", rate=4)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for frame_index in range(3):
            frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), frame_index * 20, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    with av.open(str(temporary), mode="r") as media:
        stream = media.streams.video[0]
        frames = list(media.decode(video=0))
        first_pts, last_pts = frames[0].pts, frames[-1].pts
        time_base_num, time_base_den = stream.time_base.numerator, stream.time_base.denominator

    with JobStore(tmp_path / "publish-part.sqlite3") as store:
        _batch_id, (job_id,) = _create_batch(store, root)
        part = store.create_job_part(job_id, 0, 0, len(frames) - 1, first_pts, last_pts, time_base_num, time_base_den, 0, len(frames) - 1, "parts/part-0000.mkv")
        store.transition_job_part(part["part_id"], "processing")
        real_rename = os.rename
        rename_owned: list[bool] = []

        def observe_rename(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
            rename_owned.append(store._lock._is_owned())
            return real_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

        monkeypatch.setattr(store_module.os, "rename", observe_rename)
        published = store.publish_job_part(part["part_id"], temporary, destination, frame_count=len(frames))
        assert published["state"] == "ready"
        assert rename_owned == [True]
        assert destination.is_file()


def test_model_and_subtitle_downloads_fail_with_typed_disk_space_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_downloader.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0, total=1, used=1))
    model = next(model for model in model_downloader.BY_ID.values() if model.artifacts)
    model_result = model_downloader.download_model(model.model_id, tmp_path / "model-root", hf_token="test-token", opener=lambda *_args: pytest.fail("network opener must not be called"))
    assert model_result.status == "failed"
    assert model_result.reason_code == "insufficient_disk_space"

    monkeypatch.setattr(subtitle_download.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0, total=1, used=1))
    subtitle_result = subtitle_download.download_checkpoint(tmp_path / "subtitle-root", opener=lambda *_args: pytest.fail("network opener must not be called"))
    assert subtitle_result.status == "failed"
    assert subtitle_result.reason_code == "insufficient_disk_space"


def test_subtitle_exfat_copy_fallback_checks_additional_free_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = subtitle_engine._CHECKPOINT_BY_ID[subtitle_engine.CHECKPOINT]
    tiny_spec = replace(spec, file_sizes=(("model.bin", 1),), file_sha256=(("model.bin", "0" * 64),))
    monkeypatch.setitem(subtitle_engine._CHECKPOINT_BY_ID, subtitle_engine.CHECKPOINT, tiny_spec)

    def fake_fetch(self, _open_response, **_kwargs):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(b"x")

    monkeypatch.setattr(model_downloader.PartialDownload, "fetch", fake_fetch)
    monkeypatch.setattr(subtitle_download.os, "link", lambda *_args: (_ for _ in ()).throw(OSError("hard links unsupported")))
    monkeypatch.setattr(subtitle_download.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0, total=1, used=1))
    staging = tmp_path / "subtitle-root" / ".download-test"
    staging.parent.mkdir(parents=True)
    with pytest.raises(model_downloader._Failure) as error:
        with subtitle_download._stage_pinned_files(
            staging,
            (("model.bin", "0" * 64),),
            progress=None,
            cancel_event=None,
            opener=lambda *_args: None,
        ):
            pass
    assert error.value.reason_code == "insufficient_disk_space"


def test_download_pinned_file_rejects_reparse_destination_before_open(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    destination = tmp_path / "artifact.bin"
    called = False
    monkeypatch.setattr(model_hub_module, "_has_reparse_component", lambda _path: True)

    def opener(*_args):
        nonlocal called
        called = True
        return None

    with pytest.raises(model_hub_module._DownloadFailed) as error:
        download_pinned_file("https://huggingface.co/example/model", destination, expected_bytes=1, sha256=hashlib.sha256(b"x").hexdigest(), opener=opener)
    assert error.value.code == "reparse_point"
    assert not called


def test_model_hub_subtitle_download_root_excludes_adopted_roots_and_status_uses_explicit_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_root = tmp_path / "managed-models"
    adopted = tmp_path / "adopted"
    adopted.mkdir()
    explicit_a, explicit_b = tmp_path / "subtitle-a", tmp_path / "subtitle-b"
    runtime = LocalRuntime(environ={"NIRMAL_MODEL_AUTODISCOVERY": "0", "NIRMAL_SUBTITLE_MODEL_ROOT": f"{explicit_a}{os.pathsep}{explicit_b}"}, models_root=models_root)
    runtime.manifest.adopt(adopted, None)
    assert runtime.subtitle_download_root() == explicit_a
    observed: list[object] = []

    def engine_status(model_root=None, **_kwargs):
        observed.append(model_root)
        return SimpleNamespace(available=False, reason_code="model_missing", model_path=None)

    monkeypatch.setattr(subtitle_engine, "engine_status", engine_status)
    runtime.subtitle_status()
    assert observed == [(explicit_a, explicit_b)]

    default_runtime = LocalRuntime(environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"}, models_root=models_root)
    default_runtime.manifest.adopt(adopted, None)
    assert default_runtime.subtitle_download_root() == models_root / "subtitles"
    observed.clear()
    default_runtime.subtitle_status()
    assert observed == [None]


def test_model_hub_factory_can_defer_resume_until_app_startup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []
    monkeypatch.setattr(ModelDownloadManager, "resume_pending", lambda _self: calls.append("resume"))
    hub = ModelHub.for_store_dir(tmp_path / "state", environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"}, models_root=tmp_path / "models", resume_pending=False)
    assert calls == []
    app = app_module.create_app(
        store=JobStore(tmp_path / "app-startup" / "jobs.sqlite3"),
        session_token="wave9-token",
        bound_port=45681,
        session_id="wave9-resume-startup",
        on_shutdown=lambda: None,
        v2_executor=_NoopExecutor(),
    )
    with TestClient(app, base_url="http://127.0.0.1:45681"):
        pass
    assert calls == ["resume"]
    hub.close()


def test_model_hub_remember_calls_are_outside_manager_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = LocalRuntime(environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"}, models_root=tmp_path / "models")
    manager = ModelDownloadManager(runtime)
    target = DownloadTarget("test-model", "subtitle", True, None, lambda _record: ("completed", "installed"))
    monkeypatch.setattr(manager, "target", lambda _model_id: target)
    original_remember = manager._remember
    checks: list[bool] = []

    def observe_remember(model_id: str, pending: bool) -> None:
        checks.append(manager._lock.locked())
        original_remember(model_id, pending)

    monkeypatch.setattr(manager, "_remember", observe_remember)
    result = manager.start("test-model")
    assert result["download_state"]["state"] == "downloading"
    record = manager._records["test-model"]
    assert record.thread is not None
    record.thread.join(timeout=2)
    assert checks and not any(checks)
    manager.close()


def test_safetensors_header_catches_recursion_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "nested.safetensors"
    path.write_bytes(struct.pack("<Q", 2) + b"{}")
    monkeypatch.setattr(model_hub_module.json, "loads", lambda *_args, **_kwargs: (_ for _ in ()).throw(RecursionError()))
    with pytest.raises(ValueError, match="nesting"):
        model_hub_module._safetensors_header(path)


def test_kukkiri_root_and_interpreter_are_checked_before_adoption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "kukkiri" / "models"
    root.mkdir(parents=True)
    hub = ModelHub.for_store_dir(tmp_path / "state", environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"}, models_root=tmp_path / "models")
    monkeypatch.setattr(model_hub_module, "_has_reparse_component", lambda path: Path(path) == root)
    with pytest.raises(ModelHubError) as error:
        hub.import_kukkiri(str(root))
    assert error.value.code == "validation_error"

    interpreter = root.parent / "python.exe"
    interpreter.write_bytes(b"python")
    monkeypatch.setattr(model_hub_module, "_has_reparse_component", lambda path: Path(path) == interpreter)
    hub.runtime.restoration_status = lambda *_args, **_kwargs: SimpleNamespace(ready=False, reason_code="runtime_missing")
    result = hub.import_kukkiri(str(root))
    assert result["ltx_worker_python"] is None
    hub.close()


def test_kukkiri_hashing_uses_open_file_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "weights.bin"
    path.write_bytes(b"pinned local bytes")
    assert model_hub_module._sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    original_fstat = model_hub_module.os.fstat
    fstat_calls: list[int] = []

    def observe_fstat(descriptor: int):
        fstat_calls.append(descriptor)
        return original_fstat(descriptor)

    monkeypatch.setattr(model_hub_module.os, "fstat", observe_fstat)
    model_hub_module._sha256_file(path)
    assert len(fstat_calls) == 2


def test_model_hub_catalog_skips_candidate_when_stat_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nirmal.api import registry

    model = registry.SPECIALIST_MODELS[0]
    root = tmp_path / "specialists"
    root.mkdir()
    candidate = root / model.artifacts[0].relative_path
    runtime = LocalRuntime(environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"}, models_root=tmp_path / "models")
    monkeypatch.setattr(runtime, "restoration_roots", lambda: [root])
    manager = ModelDownloadManager(runtime)
    hub = ModelHub(runtime, manager)
    monkeypatch.setattr(registry, "SPECIALIST_MODELS", (model,))
    monkeypatch.setattr(registry, "specialist_artifact_candidates", lambda *_args: iter((candidate,)))
    monkeypatch.setattr(registry, "verify_specialist_artifact", lambda *_args: False)
    original_stat = Path.stat

    def fail_candidate_stat(path: Path, *args, **kwargs):
        if path == candidate:
            raise OSError("file disappeared during catalog scan")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fail_candidate_stat)
    items = hub._specialist_items()
    assert len(items) == 1
    assert items[0]["installed"] is False
    hub.close()


def test_stderr_filter_and_uncaught_traceback_scrub_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = log_buffer_module.LogRingBuffer()
    buffer.add_secret("private-secret-value")
    scrub_filter = log_buffer_module._StderrScrubFilter(buffer)
    record = logging.LogRecord("nirmal.test", logging.ERROR, __file__, 1, "token=%s", ("private-secret-value",), None)
    assert scrub_filter.filter(record)
    assert "private-secret-value" not in record.getMessage()

    stderr = io.StringIO()
    monkeypatch.setattr(log_buffer_module.sys, "__stderr__", stderr)
    try:
        raise RuntimeError("uncaught private-secret-value")
    except RuntimeError as exc:
        log_buffer_module._record_uncaught(buffer, exc, exc.__traceback__, "test")
    assert "private-secret-value" not in stderr.getvalue()
    assert "private-secret-value" not in json.dumps(buffer.snapshot())


def test_nemo_drain_is_bounded_and_windows_termination_uses_taskkill_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks: list[str] = []
    nemo_runner._drain_stream(io.StringIO("x" * 100_000), chunks)
    assert len("".join(chunks)) <= nemo_runner._OUTPUT_TAIL_CHARS

    calls: list[list[str]] = []

    def fake_run(argv, **_kwargs):
        calls.append(list(argv))
        return SimpleNamespace(returncode=0)

    class Proc:
        pid = 456789

        def __init__(self) -> None:
            self.killed = False

        def poll(self):
            return None

        def terminate(self):
            raise AssertionError("Windows cleanup should use taskkill")

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            return 0

    proc = Proc()
    monkeypatch.setattr(nemo_runner.subprocess, "run", fake_run)
    nemo_runner._terminate_process(proc)
    assert calls == [["taskkill", "/T", "/F", "/PID", "456789"]]
    assert not proc.killed


def test_nemo_cancel_container_removal_retries_after_stop(tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def runner(argv, _timeout):
        commands.append(list(argv))
        if len(commands) == 2:
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)

    nemo_runner._stop_container_best_effort(docker_executable="docker", container_name="nirmal-nemo-012345abcdef", control_runner=runner)
    nemo_runner._remove_container_best_effort(docker_executable="docker", container_name="nirmal-nemo-012345abcdef", control_runner=runner)
    assert commands == [
        ["docker", "stop", "--time", "5", "nirmal-nemo-012345abcdef"],
        ["docker", "rm", "-f", "nirmal-nemo-012345abcdef"],
        ["docker", "rm", "-f", "nirmal-nemo-012345abcdef"],
    ]


def test_nemo_mount_validation_rechecks_resolved_path_and_reparse_components(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mount_path = tmp_path / "mount"
    mount_path.mkdir()
    mount = NeMoMountSpec(source=str(mount_path), target="/data/wave9", role=NeMoMountRole.DATASET, readonly=True)
    observed: list[str] = []
    real_validate = nemo_runner.validate_host_path

    def observe_validate(path: str, *, label: str = "host_path") -> str:
        observed.append(path)
        return real_validate(path, label=label)

    monkeypatch.setattr(nemo_runner, "validate_host_path", observe_validate)
    nemo_runner._validate_runtime_mounts([mount], create_output_dirs=False)
    assert observed[-1] == str(mount_path.resolve())

    monkeypatch.setattr(nemo_runner, "_has_reparse_component", lambda _path: True)
    with pytest.raises(ValidationFailure, match="reparse"):
        nemo_runner._validate_runtime_mounts([mount], create_output_dirs=False)


def test_subtitle_engine_reparse_attribute_and_raw_root_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "junction"
    monkeypatch.setattr(subtitle_engine.os, "lstat", lambda _path: SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400))
    assert subtitle_engine._path_is_link_or_junction(path)

    raw_root = tmp_path / "raw-root"
    seen: list[Path] = []
    monkeypatch.setattr(subtitle_engine, "_has_reparse_component", lambda candidate: seen.append(Path(candidate)) or True)
    status = subtitle_engine.engine_status(model_root=raw_root)
    assert status.reason_code == "invalid_model_root"
    assert seen[0] == raw_root


@pytest.mark.parametrize("language", ["", "english", "en-US", "a", "123"])
def test_subtitle_source_language_rejects_non_iso_bounded_values(language: str) -> None:
    with pytest.raises(ValueError):
        models_v2_module.SubtitleSettings(source_language=language)


def test_subtitle_source_language_accepts_auto_and_two_or_three_letter_codes() -> None:
    assert models_v2_module.SubtitleSettings(source_language="AUTO").source_language == "auto"
    assert models_v2_module.SubtitleSettings(source_language="en").source_language == "en"
    assert models_v2_module.SubtitleSettings(source_language="zho").source_language == "zho"


@pytest.mark.parametrize("relpath", [r"C:relative.mkv", r"C:\outside.mkv", r"\rooted.mkv", "../outside.mkv", "parts//part.mkv"])
def test_discard_route_rejects_unsafe_artifact_path(tmp_path: Path, relpath: str) -> None:
    root = tmp_path / "out"
    root.mkdir()
    store = JobStore(tmp_path / "discard-path.sqlite3")
    _batch_id, (job_id,) = _create_batch(store, root)
    part = store.create_job_part(job_id, 0, 0, 0, 0, 0, 1, 25, 0, 0, ".nirmal-parts/part.mkv")
    with store._tx() as (connection, _events):
        connection.execute("UPDATE v2_jobs SET state='stopped' WHERE job_id=?", (job_id,))
        connection.execute("UPDATE job_parts SET state='failed',output_relpath=? WHERE part_id=?", (relpath, part["part_id"]))
        store._write_v2_manifest_item(connection, job_id, "stopped")
    app = app_module.create_app(
        store=store,
        session_token="wave9-token",
        bound_port=45679,
        session_id="wave9-discard-test",
        on_shutdown=lambda: None,
        v2_executor=_NoopExecutor(),
    )
    with TestClient(app, base_url="http://127.0.0.1:45679") as client:
        response = client.post(
            f"/api/v2/jobs/{job_id}/discard",
            headers={"Authorization": "Bearer wave9-token"},
            json={"artifact_ids": [part["part_id"]]},
        )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


def test_v2_event_subscription_validates_all_batch_ids_before_replay(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "events-ws.sqlite3")
    store.initialize()
    batch_id = str(uuid.uuid4())
    request = _request(tmp_path / "out", [])
    store.create_v2_batch(batch_id, request, [{"input": "local-input", "size_bytes": 1, "mtime_ns": 1, "state": "skipped", "job_id": None, "error": None}])
    app = app_module.create_app(
        store=store,
        session_token="wave9-token",
        bound_port=45680,
        session_id="wave9-events-test",
        on_shutdown=lambda: None,
        v2_executor=_NoopExecutor(),
    )
    with TestClient(app, base_url="http://127.0.0.1:45680") as client:
        with client.websocket_connect("/api/v2/events", headers={"host": "127.0.0.1:45680"}) as socket:
            socket.send_json({"type": "auth", "protocol_version": 2, "token": "wave9-token"})
            assert socket.receive_json()["type"] == "auth.ok"
            socket.send_json({"type": "subscribe", "batch_ids": [batch_id, str(uuid.uuid4())], "after_seq": 0})
            response = socket.receive_json()
            assert response["type"] == "error"
            assert response["error"]["code"] == "not_found"


def test_v2_event_subscription_drains_more_than_one_page(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "events-drain.sqlite3")
    store.initialize()
    batch_id = str(uuid.uuid4())
    store.create_v2_batch(batch_id, _request(tmp_path / "out", []), [{"input": "local-input", "size_bytes": 1, "mtime_ns": 1, "state": "skipped", "job_id": None, "error": None}])
    with store._tx() as (connection, _events):
        for index in range(501):
            store._v2_emit(connection, batch_id, "upscale.progress", {"index": index})
    app = app_module.create_app(
        store=store,
        session_token="wave9-token",
        bound_port=45683,
        session_id="wave9-events-drain",
        on_shutdown=lambda: None,
        v2_executor=_NoopExecutor(),
    )
    with TestClient(app, base_url="http://127.0.0.1:45683") as client:
        with client.websocket_connect("/api/v2/events", headers={"host": "127.0.0.1:45683"}) as socket:
            socket.send_json({"type": "auth", "protocol_version": 2, "token": "wave9-token"})
            assert socket.receive_json()["type"] == "auth.ok"
            socket.send_json({"type": "subscribe", "batch_ids": [batch_id], "after_seq": 0})
            events = [socket.receive_json() for _ in range(501)]
    assert events[-1]["batch_seq"] == 501


def test_discard_restores_staged_file_if_database_transaction_fails(tmp_path: Path) -> None:
    root = tmp_path / "out"
    root.mkdir()
    store = JobStore(tmp_path / "discard-rollback.sqlite3")
    _batch_id, (job_id,) = _create_batch(store, root)
    part = store.create_job_part(job_id, 0, 0, 0, 0, 0, 1, 25, 0, 0, ".nirmal-parts/part.mkv")
    with store._tx() as (connection, _events):
        connection.execute("UPDATE v2_jobs SET state='stopped' WHERE job_id=?", (job_id,))
        connection.execute("UPDATE job_parts SET state='failed' WHERE part_id=?", (part["part_id"],))
    artifact = root / ".nirmal-parts" / "part.mkv"
    artifact.parent.mkdir()
    artifact.write_bytes(b"part")
    with store._lock:
        store._require_connection().execute(
            "CREATE TRIGGER force_discard_rollback BEFORE DELETE ON job_parts BEGIN SELECT RAISE(ABORT, 'forced rollback'); END"
        )
    app = app_module.create_app(
        store=store,
        session_token="wave9-token",
        bound_port=45682,
        session_id="wave9-discard-rollback",
        on_shutdown=lambda: None,
        v2_executor=_NoopExecutor(),
    )
    with TestClient(app, base_url="http://127.0.0.1:45682", raise_server_exceptions=False) as client:
        response = client.post(
            f"/api/v2/jobs/{job_id}/discard",
            headers={"Authorization": "Bearer wave9-token"},
            json={"artifact_ids": [part["part_id"]]},
        )
    assert response.status_code == 500
    assert artifact.read_bytes() == b"part"
    with JobStore(store.db_path) as verify_store:
        assert verify_store.get_job_part(part["part_id"])["state"] == "failed"
