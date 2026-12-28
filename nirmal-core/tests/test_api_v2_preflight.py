from __future__ import annotations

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


def _client(store: JobStore):
    app = create_app(store=store, session_token=TOKEN, bound_port=45124, session_id="session", on_shutdown=lambda: None, engine_status_provider=lambda _: SimpleNamespace(state="available", available=True))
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
