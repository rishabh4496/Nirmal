from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from av.video.reformatter import ColorPrimaries, Colorspace, ColorTrc
from fastapi.testclient import TestClient
from nirmal.api.app import create_app
from nirmal.core import JobStore

pytest.importorskip("nirmal.upscale", reason="upscale package not yet integrated")
import nirmal.upscale as upscale_api

TOKEN = "preflight-test-token"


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


def _client(store: JobStore):
    # This test seam enables manifest/store contract tests only; it does not run
    # or mock inference. The production server leaves worker readiness disabled.
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45124,
        session_id="session",
        on_shutdown=lambda: None,
        engine_status_provider=lambda _: SimpleNamespace(state="available", available=True),
        processing_workers_ready=True,
    )
    return TestClient(app, base_url="http://127.0.0.1:45124")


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
    with _client(store) as client:
        response = client.post("/api/v2/batches", headers={"Authorization": f"Bearer {TOKEN}"}, json=_request([clean, hdr, untagged, corrupt, non_video], tmp_path / "out", settings))
        assert response.status_code == 202, response.text
        body = response.json()
        assert body["accepted_count"] == 1
        assert body["rejected_count"] == 4
        assert next(item for item in body["items"] if item["input"].endswith("clean.mkv"))["state"] == "queued"
        errors = {Path(item["input"]).name: item["error"]["code"] for item in body["items"] if item["state"] == "rejected"}
        assert errors == {
            "corrupt.mkv": "validation_error",
            "hdr.mkv": "unsupported_color_profile",
            "notes.txt": "validation_error",
            "untagged.mkv": "unsupported_color_profile",
        }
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
    with _client(store) as client:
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
                    response = client.post(
                        "/api/v2/batches",
                        headers={"Authorization": f"Bearer {TOKEN}"},
                        json=directory_request,
                    )
            else:
                response = client.post(
                    "/api/v2/batches",
                    headers={"Authorization": f"Bearer {TOKEN}"},
                    json=directory_request,
                )
            assert response.status_code == 202, response.text
            body = response.json()
            assert body["accepted_count"] == expected_accepted, body
            assert body["rejected_count"] == expected_rejected
            assert next(item for item in body["items"] if item["input"].endswith(expected_name))["state"] == "queued"
            if root == ts_root:
                rejected = next(item for item in body["items"] if item["input"].endswith("bad.ts"))
                assert rejected["state"] == "rejected"
                assert rejected["error"]["code"] == "validation_error"
                snapshot = store.get_v2_batch(body["batch_id"])
                assert [Path(item["input"]).name for item in snapshot["expansion"]["excluded"]] == ["notes.txt"]
        for index, source in enumerate((ts_file, m2ts_file)):
            output = {
                "output_root": str(tmp_path / f"explicit-output-{index}"),
                "container": "auto",
                "codec": "h264",
                "quality": "same_as_source",
                "color_policy": "sdr_bt709_only",
            }
            job_request = {
                "source": {"kind": "file", "path": str(source)},
                "mode": "upscale_only",
                "restoration_settings": None,
                "upscale": settings,
                "output": output,
            }
            response = client.post(
                "/api/v2/jobs",
                headers={"Authorization": f"Bearer {TOKEN}"},
                json=job_request,
            )
            assert response.status_code == 202, response.text
            assert response.json()["state"] == "queued"
        avi_request = {
            "source": {"kind": "file", "path": str(avi_file)},
            "mode": "upscale_only",
            "restoration_settings": None,
            "upscale": settings,
            "output": {
                "output_root": str(tmp_path / "explicit-output-avi"),
                "container": "auto",
                "codec": "h264",
                "quality": "same_as_source",
                "color_policy": "sdr_bt709_only",
            },
        }
        with monkeypatch.context() as patcher:
            patcher.setattr(
                upscale_api,
                "classify_color",
                lambda _probe: SimpleNamespace(accepted=True, reason_code="test_sdr", detail="extension routing seam"),
            )
            response = client.post(
                "/api/v2/jobs",
                headers={"Authorization": f"Bearer {TOKEN}"},
                json=avi_request,
            )
        assert response.status_code == 202, response.text
        assert response.json()["state"] == "queued"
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

    store = JobStore(tmp_path / "parent-symlink.sqlite3")
    with _client(store) as client:
        file_response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_restore_only_request([{"kind": "file", "path": str(linked_parent / source.name)}], tmp_path / "file-output"),
        )
        assert file_response.status_code == 202, file_response.text
        file_body = file_response.json()
        assert file_body["accepted_count"] == 0
        assert file_body["rejected_count"] == 1
        rejected = file_body["items"][0]
        assert rejected["state"] == "rejected"
        assert rejected["error"]["code"] == "validation_error"

        directory_request = _restore_only_request([{"kind": "directory", "path": str(linked_parent)}], tmp_path / "directory-output")
        directory_response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=directory_request,
        )
        assert directory_response.status_code == 422, directory_response.text
        assert directory_response.json()["error"]["code"] == "validation_error"
        assert store._require_connection().execute("SELECT COUNT(*) FROM v2_jobs").fetchone()[0] == 0
    store.close()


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

    store = JobStore(tmp_path / "parent-junction.sqlite3")
    with _client(store) as client:
        file_response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=_restore_only_request([{"kind": "file", "path": str(junction_parent / source.name)}], tmp_path / "file-output"),
        )
        assert file_response.status_code == 202, file_response.text
        file_body = file_response.json()
        assert file_body["accepted_count"] == 0
        assert file_body["rejected_count"] == 1
        assert file_body["items"][0]["error"]["code"] == "validation_error"

        directory_request = _restore_only_request([{"kind": "directory", "path": str(junction_parent)}], tmp_path / "directory-output")
        directory_response = client.post(
            "/api/v2/batches",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=directory_request,
        )
        assert directory_response.status_code == 422, directory_response.text
        assert directory_response.json()["error"]["code"] == "validation_error"
        assert store._require_connection().execute("SELECT COUNT(*) FROM v2_jobs").fetchone()[0] == 0
    store.close()


def test_directory_manifest_is_frozen_after_creation(tmp_path):
    _model, settings = _model_settings()
    source_root = tmp_path / "sources"
    source_root.mkdir()
    first = source_root / "first.mkv"
    _write_clip(first, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    request = _request([], tmp_path / "out", settings)
    request["sources"] = [{"kind": "directory", "path": str(source_root)}]
    request["recursive"] = True
    store = JobStore(tmp_path / "immutable.sqlite3")
    with _client(store) as client:
        response = client.post("/api/v2/batches", headers={"Authorization": f"Bearer {TOKEN}"}, json=request)
        assert response.status_code == 202, response.text
        batch_id = response.json()["batch_id"]
        before = store.get_v2_batch(batch_id)
        second = source_root / "second.mkv"
        _write_clip(second, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
        first.write_bytes(b"changed after preflight")
        after = store.get_v2_batch(batch_id)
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
    store = JobStore(tmp_path / "collisions.sqlite3")
    with _client(store) as client:
        response = client.post("/api/v2/batches", headers={"Authorization": f"Bearer {TOKEN}"}, json=_request([first, second], tmp_path / "out", settings))
        assert response.status_code == 202, response.text
        body = response.json()
        assert body["accepted_count"] == 1
        assert body["rejected_count"] == 1
        rejected = next(item for item in body["items"] if item["state"] == "rejected")
        assert rejected["error"]["code"] == "output_collision"

    existing_root = tmp_path / "existing"
    existing_root.mkdir()
    source = tmp_path / "source.mkv"
    _write_clip(source, primaries=ColorPrimaries.BT709, transfer=ColorTrc.BT709, matrix=Colorspace.ITU709)
    existing_output = existing_root / "source.upscaled.mp4"
    existing_output.write_bytes(b"old output")
    existing_store = JobStore(tmp_path / "existing-collisions.sqlite3")
    with _client(existing_store) as client:
        rejected_request = _request([source], existing_root, settings)
        rejected_response = client.post("/api/v2/batches", headers={"Authorization": f"Bearer {TOKEN}"}, json=rejected_request)
        assert rejected_response.status_code == 202
        assert rejected_response.json()["items"][0]["error"]["code"] == "output_collision"

        rejected_request["output"]["overwrite"] = "replace"
        replace_response = client.post("/api/v2/batches", headers={"Authorization": f"Bearer {TOKEN}"}, json=rejected_request)
        assert replace_response.status_code == 202
        accepted_item = replace_response.json()["items"][0]
        assert accepted_item["state"] == "queued"
        assert existing_store.get_v2_job(accepted_item["job_id"])["request"]["overwrite_existing"] is True
    existing_store.close()
