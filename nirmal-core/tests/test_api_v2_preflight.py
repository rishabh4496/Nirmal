from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import av
import numpy as np
import pytest
from av.video.reformatter import ColorPrimaries, Colorspace, ColorTrc
from fastapi.testclient import TestClient
from nirmal.api.app import _ApiFault, _build_v2_manifest, create_app
from nirmal.core import JobStore
from nirmal.core.models_v2 import BatchCreateRequest

pytest.importorskip("nirmal.upscale", reason="upscale package not yet integrated")
import nirmal.upscale as upscale_api

TOKEN = "preflight-test-token"


class _RouteTestExecutor:
    """Test-only readiness hook for exercising v2 HTTP preflight routes."""

    async def submit(self, _job_id, _snapshot, _on_finished) -> None:
        raise AssertionError("invalid directory requests must fail before executor submission")

    async def request_stop(self, _job_id) -> None:
        return None


def _model_settings():
    models = upscale_api.list_models()
    if not models:
        pytest.skip("upscale registry has no entries")
    model = models[0]
    if not model.temporal_stability_modes or not model.detail_levels:
        pytest.skip("upscale registry descriptor has no verified-compatible temporal/detail options")
    return model, {
        "family": model.family,
        "model_id": model.model_id,
        "quality_preset": "balanced",
        "scale": {"kind": "target", "width": 32, "height": 24},
        "target_policy": "preserve_aspect",
        "temporal_stability": model.temporal_stability_modes[0],
        "detail_synthesis": model.detail_levels[0],
        "device_policy": "auto",
        "device_ids": [],
        "tile_size": None,
        "tile_overlap": None,
    }


def _write_clip(path: Path, *, primaries=None, transfer=None, matrix=None) -> None:
    if "ffv1" not in av.codecs_available:
        pytest.skip("PyAV FFV1 encoder is unavailable")
    with av.open(path, mode="w", format="matroska") as output:
        stream = output.add_stream("ffv1", rate=25)
        stream.width = 32
        stream.height = 24
        stream.pix_fmt = "yuv420p"
        if primaries is not None:
            stream.codec_context.color_primaries = primaries
        if transfer is not None:
            stream.codec_context.color_trc = transfer
        if matrix is not None:
            stream.codec_context.colorspace = matrix
        for index in range(4):
            rgb = np.full((24, 32, 3), (index * 12) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 25)
            if primaries is not None:
                frame.color_primaries = primaries
            if transfer is not None:
                frame.color_trc = transfer
            if matrix is not None:
                frame.colorspace = matrix
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)


def _write_pyav_container_clip(path: Path, *, container: str, codec: str) -> None:
    if codec not in av.codecs_available:
        pytest.skip(f"PyAV {codec} encoder is unavailable")
    with av.open(path, mode="w", format=container) as output:
        stream = output.add_stream(codec, rate=25)
        stream.width = 64
        stream.height = 48
        stream.pix_fmt = "yuv420p"
        stream.codec_context.color_primaries = ColorPrimaries.BT709
        stream.codec_context.color_trc = ColorTrc.BT709
        stream.codec_context.colorspace = Colorspace.ITU709
        for index in range(32):
            rgb = np.full((48, 64, 3), (index * 12) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 25)
            frame.color_primaries = ColorPrimaries.BT709
            frame.color_trc = ColorTrc.BT709
            frame.colorspace = Colorspace.ITU709
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)


def _request(files: list[Path], output_root: Path, upscale: dict) -> dict:
    return {
        "sources": [{"kind": "file", "path": str(path)} for path in files],
        "recursive": False,
        "on_error": "continue",
        "mode": "upscale_only",
        "profile_id": None,
        "restoration_settings": None,
        "upscale": upscale,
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


def _restore_only_request(sources: list[dict], output_root: Path) -> dict:
    return {
        "sources": sources,
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_only",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": None,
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


def _manifest(request: dict, package=upscale_api):
    body = BatchCreateRequest.model_validate_json(json.dumps(request))
    return body, _build_v2_manifest(body, package)


def _persist_manifest(store: JobStore, body: BatchCreateRequest, manifest, excluded=()):
    store.initialize()
    return store.create_v2_batch(str(uuid4()), body.model_dump(mode="json"), manifest, excluded=list(excluded))


def test_mixed_media_batch_isolates_probe_color_and_extension_errors(tmp_path):
    _model, settings = _model_settings()
    clean = tmp_path / "clean.mkv"
    hdr = tmp_path / "hdr.mkv"
    untagged = tmp_path / "untagged.mkv"
    corrupt = tmp_path / "corrupt.mkv"
    non_video = tmp_path / "notes.txt"
    _write_clip(clean, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    _write_clip(hdr, primaries=ColorPrimaries.BT2020, transfer=ColorTrc.SMPTE2084, matrix=Colorspace.BT2020)
    _write_clip(untagged)
    corrupt.write_bytes(b"random bytes are not a video")
    non_video.write_text("not a video", encoding="utf-8")
    store = JobStore(tmp_path / "mixed.sqlite3")
    body, (manifest, excluded) = _manifest(_request([clean, hdr, untagged, corrupt, non_video], tmp_path / "out", settings))
    assert excluded == []
    assert sum(item["state"] == "queued" for item in manifest) == 1
    assert sum(item["state"] == "rejected" for item in manifest) == 4
    assert next(item for item in manifest if item["input"].endswith("clean.mkv"))["state"] == "queued"
    errors = {Path(item["input"]).name: item["error"]["code"] for item in manifest if item["state"] == "rejected"}
    assert errors == {
        "corrupt.mkv": "validation_error",
        "hdr.mkv": "unsupported_color_profile",
        "notes.txt": "validation_error",
        "untagged.mkv": "unsupported_color_profile",
    }
    _persist_manifest(store, body, manifest, excluded)
    assert store._require_connection().execute("SELECT COUNT(*) FROM v2_jobs").fetchone()[0] == 1
    store.close()


def test_mpegts_m2ts_and_avi_candidates_are_probed_in_directories_and_explicit_jobs(tmp_path, monkeypatch):
    _model, settings = _model_settings()
    ts_root = tmp_path / "ts-folder"
    m2ts_root = tmp_path / "m2ts-folder"
    avi_root = tmp_path / "avi-folder"
    ts_root.mkdir()
    m2ts_root.mkdir()
    avi_root.mkdir()
    ts_file = ts_root / "clip.ts"
    m2ts_file = m2ts_root / "clip.m2ts"
    avi_file = avi_root / "clip.avi"
    bad_ts = ts_root / "bad.ts"
    notes = ts_root / "notes.txt"
    _write_pyav_container_clip(ts_file, container="mpegts", codec="mpeg2video")
    _write_pyav_container_clip(m2ts_file, container="mpegts", codec="mpeg2video")
    _write_pyav_container_clip(avi_file, container="avi", codec="mpeg4")
    bad_ts.write_bytes(b"random bytes, not an MPEG-TS stream")
    notes.write_text("not a supported video source", encoding="utf-8")

    store = JobStore(tmp_path / "containers.sqlite3")
    for index, (root, expected_name, expected_accepted, expected_rejected) in enumerate(
        ((ts_root, "clip.ts", 1, 1), (m2ts_root, "clip.m2ts", 1, 0), (avi_root, "clip.avi", 1, 0))
    ):
        directory_request = _request([], tmp_path / f"directory-output-{index}", settings)
        directory_request["sources"] = [{"kind": "directory", "path": str(root)}]
        directory_request["recursive"] = True
        if root == avi_root:
            avi_probe = upscale_api.probe_video(str(avi_file))
            assert avi_probe.video_codec == "mpeg4"
            # FFmpeg's AVI demuxer does not expose the requested color tags
            # for MPEG-4 Part 2. Isolate suffix routing with a positive
            # classifier verdict after checking the real PyAV probe above.
            assert upscale_api.classify_color(avi_probe).reason_code == "unknown_color_metadata"
            with monkeypatch.context() as patcher:
                patcher.setattr(
                    upscale_api,
                    "classify_color",
                    lambda _probe: SimpleNamespace(accepted=True, reason_code="test_sdr", detail="extension routing seam"),
                )
                _body, (manifest, excluded) = _manifest(directory_request)
        else:
            _body, (manifest, excluded) = _manifest(directory_request)
        assert sum(item["state"] == "queued" for item in manifest) == expected_accepted
        assert sum(item["state"] == "rejected" for item in manifest) == expected_rejected
        assert next(item for item in manifest if item["input"].endswith(expected_name))["state"] == "queued"
        if root == ts_root:
            rejected = next(item for item in manifest if item["input"].endswith("bad.ts"))
            assert rejected["state"] == "rejected"
            assert rejected["error"]["code"] == "validation_error"
            assert [Path(item["input"]).name for item in excluded] == ["notes.txt"]
        _persist_manifest(store, _body, manifest, excluded)

    for index, source in enumerate((ts_file, m2ts_file)):
        request = _request([source], tmp_path / f"explicit-output-{index}", settings)
        _body, (manifest, _) = _manifest(request)
        assert manifest[0]["state"] == "queued"

    avi_request = _request([avi_file], tmp_path / "explicit-output-avi", settings)
    with monkeypatch.context() as patcher:
        patcher.setattr(
            upscale_api,
            "classify_color",
            lambda _probe: SimpleNamespace(accepted=True, reason_code="test_sdr", detail="extension routing seam"),
        )
        _body, (manifest, _) = _manifest(avi_request)
    assert manifest[0]["state"] == "queued"
    store.close()


def test_real_unverified_model_rejects_batch_before_any_rows(tmp_path):
    models = upscale_api.list_models()
    if not models:
        pytest.skip("upscale registry has no entries")
    model = models[0]
    if not model.temporal_stability_modes or not model.detail_levels:
        pytest.skip("upscale registry descriptor has no selectable validation settings")
    source = tmp_path / "clean.mkv"
    _write_clip(source, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    _, settings = _model_settings()
    store = JobStore(tmp_path / "unverified.sqlite3")
    app = create_app(store=store, session_token=TOKEN, bound_port=45125, session_id="session", on_shutdown=lambda: None)
    with TestClient(app, base_url="http://127.0.0.1:45125") as client:
        response = client.post("/api/v2/batches", headers={"Authorization": f"Bearer {TOKEN}"}, json=_request([source], tmp_path / "out", settings))
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "model_unverified"
        assert store._require_connection().execute("SELECT COUNT(*) FROM v2_batches").fetchone()[0] == 0
        assert store._require_connection().execute("SELECT COUNT(*) FROM v2_jobs").fetchone()[0] == 0
    store.close()


def test_batch_is_not_accepted_without_a_connected_processing_worker(tmp_path):
    source = tmp_path / "clean.mkv"
    _write_clip(source, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    _, settings = _model_settings()
    store = JobStore(tmp_path / "worker-unavailable.sqlite3")
    app = create_app(store=store, session_token=TOKEN, bound_port=45126, session_id="session", on_shutdown=lambda: None)
    with TestClient(app, base_url="http://127.0.0.1:45126") as client:
        health = client.get("/api/v2/health", headers={"Authorization": f"Bearer {TOKEN}"})
        assert health.json()["processing_workers_ready"] is False
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_request([source], tmp_path / "out", settings),
        )
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "workers_not_ready"
        assert store._require_connection().execute("SELECT COUNT(*) FROM v2_batches").fetchone()[0] == 0
        assert store._require_connection().execute("SELECT COUNT(*) FROM v2_jobs").fetchone()[0] == 0
    store.close()


def test_restore_only_job_with_omitted_ltx_fields_reaches_workers_not_ready(tmp_path):
    source = tmp_path / "clean.mkv"
    _write_clip(source, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    store = JobStore(tmp_path / "restore-only-worker.sqlite3")
    app = create_app(store=store, session_token=TOKEN, bound_port=45127, session_id="session", on_shutdown=lambda: None)
    with TestClient(app, base_url="http://127.0.0.1:45127") as client:
        health = client.get("/api/v2/health", headers={"Authorization": f"Bearer {TOKEN}"})
        assert health.json()["processing_workers_ready"] is False
        response = client.post(
            "/api/v2/jobs",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={
                "source": {"kind": "file", "path": str(source)},
                "mode": "restore_only",
                "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
                "upscale": None,
                "output": {
                    "output_root": str(tmp_path / "out"),
                    "temp_root": None,
                    "container": "auto",
                    "codec": "h264",
                    "quality": "same_as_source",
                    "overwrite": "reject",
                    "color_policy": "sdr_bt709_only",
                },
            },
        )
        assert response.status_code == 503, response.text
        assert response.json()["error"]["code"] == "workers_not_ready"
        assert store._require_connection().execute("SELECT COUNT(*) FROM v2_jobs").fetchone()[0] == 0
    store.close()


def test_v2_manifest_rejects_file_and_directory_sources_under_a_parent_symlink(tmp_path):
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    linked_parent = tmp_path / "linked-parent"
    try:
        linked_parent.symlink_to(real_parent, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks are unavailable on this host: {exc}")
    source = real_parent / "clean.mkv"
    _write_clip(source, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)

    _body, (manifest, _) = _manifest(
        _restore_only_request([{"kind": "file", "path": str(linked_parent / source.name)}], tmp_path / "file-output")
    )
    assert manifest[0]["state"] == "rejected"
    assert manifest[0]["error"]["code"] == "validation_error"

    directory_request = _restore_only_request([{"kind": "directory", "path": str(linked_parent)}], tmp_path / "directory-output")
    with pytest.raises(_ApiFault) as fault:
        _manifest(directory_request)
    assert fault.value.status == 422
    assert fault.value.code == "validation_error"


def test_v2_manifest_rejects_file_and_directory_sources_under_a_parent_junction(tmp_path):
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    junction_parent = tmp_path / "junction-parent"
    try:
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction_parent), str(real_parent)],
            check=True,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        pytest.skip(str(exc))
    except subprocess.CalledProcessError as exc:
        pytest.skip(exc.stderr.strip() or exc.stdout.strip() or str(exc))
    source = real_parent / "clean.mkv"
    _write_clip(source, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)

    _body, (manifest, _) = _manifest(
        _restore_only_request([{"kind": "file", "path": str(junction_parent / source.name)}], tmp_path / "file-output")
    )
    assert manifest[0]["state"] == "rejected"
    assert manifest[0]["error"]["code"] == "validation_error"

    directory_request = _restore_only_request([{"kind": "directory", "path": str(junction_parent)}], tmp_path / "directory-output")
    with pytest.raises(_ApiFault) as fault:
        _manifest(directory_request)
    assert fault.value.status == 422
    assert fault.value.code == "validation_error"


def _assert_invalid_directory_link_rejected_by_http_route(link: Path, output_root: Path, database: Path) -> None:
    store = JobStore(database)
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45126,
        session_id="preflight-route-test",
        on_shutdown=lambda: None,
        v2_executor=_RouteTestExecutor(),
        # Explicit test-only selector lets this request reach preflight. The
        # request must still fail before any batch, job, or event is persisted.
        v2_model_is_selectable=lambda: True,
    )
    request = _restore_only_request([{"kind": "directory", "path": str(link)}], output_root)
    with TestClient(app, base_url="http://127.0.0.1:45126") as client:
        response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=request,
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"
        connection = store._require_connection()
        assert connection.execute("SELECT COUNT(*) FROM v2_batches").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM v2_jobs").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM v2_events").fetchone()[0] == 0


def test_v2_http_route_rejects_directory_symlink_without_persisting_rows(tmp_path):
    target = tmp_path / "real-directory"
    target.mkdir()
    link = tmp_path / "linked-directory"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks are unavailable on this host: {exc}")
    _assert_invalid_directory_link_rejected_by_http_route(link, tmp_path / "out", tmp_path / "route-symlink.sqlite3")


def test_v2_http_route_rejects_directory_junction_without_persisting_rows(tmp_path):
    target = tmp_path / "real-directory"
    target.mkdir()
    link = tmp_path / "junction-directory"
    try:
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            check=True,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        pytest.skip(str(exc))
    except subprocess.CalledProcessError as exc:
        pytest.skip(exc.stderr.strip() or exc.stdout.strip() or str(exc))
    _assert_invalid_directory_link_rejected_by_http_route(link, tmp_path / "out", tmp_path / "route-junction.sqlite3")


def test_directory_manifest_is_frozen_after_creation(tmp_path):
    _model, settings = _model_settings()
    source_root = tmp_path / "sources"
    source_root.mkdir()
    first = source_root / "first.mkv"
    _write_clip(first, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    request = _request([], tmp_path / "out", settings)
    request["sources"] = [{"kind": "directory", "path": str(source_root)}]
    request["recursive"] = True
    body, (manifest, excluded) = _manifest(request)
    store = JobStore(tmp_path / "immutable.sqlite3")
    created = _persist_manifest(store, body, manifest, excluded)
    before = store.get_v2_batch(created["batch_id"])
    second = source_root / "second.mkv"
    _write_clip(second, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    first.write_bytes(b"changed after preflight")
    after = store.get_v2_batch(created["batch_id"])
    assert after["manifest"] == before["manifest"]
    assert [Path(item["input"]).name for item in after["manifest"]] == ["first.mkv"]
    store.close()


def test_output_collisions_reject_later_siblings_and_replace_records_existing_files(tmp_path):
    _model, settings = _model_settings()
    left = tmp_path / "left"
    right = tmp_path / "right"
    left.mkdir()
    right.mkdir()
    first = left / "same.mkv"
    second = right / "same.mkv"
    _write_clip(first, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    _write_clip(second, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    collision_body, (collision_manifest, _) = _manifest(_request([first, second], tmp_path / "out", settings))
    assert sum(item["state"] == "queued" for item in collision_manifest) == 1
    assert sum(item["state"] == "rejected" for item in collision_manifest) == 1
    rejected = next(item for item in collision_manifest if item["state"] == "rejected")
    assert rejected["error"]["code"] == "output_collision"
    store = JobStore(tmp_path / "collisions.sqlite3")
    _persist_manifest(store, collision_body, collision_manifest)
    store.close()

    existing_root = tmp_path / "existing"
    existing_root.mkdir()
    source = tmp_path / "source.mkv"
    _write_clip(source, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    existing_output = existing_root / "source.upscaled.mp4"
    existing_output.write_bytes(b"old output")
    existing_store = JobStore(tmp_path / "existing-collisions.sqlite3")
    rejected_request = _request([source], existing_root, settings)
    rejected_body, (rejected_manifest, _) = _manifest(rejected_request)
    assert rejected_manifest[0]["error"]["code"] == "output_collision"
    _persist_manifest(existing_store, rejected_body, rejected_manifest)

    rejected_request["output"]["overwrite"] = "replace"
    replace_body, (replace_manifest, _) = _manifest(rejected_request)
    accepted_item = replace_manifest[0]
    assert accepted_item["state"] == "queued"
    assert accepted_item["overwrite_existing"] is True
    replace_batch = _persist_manifest(existing_store, replace_body, replace_manifest)
    replace_job_id = replace_batch["manifest"][0]["job_id"]
    assert existing_store.get_v2_job(replace_job_id)["request"]["overwrite_existing"] is True
    existing_store.close()
