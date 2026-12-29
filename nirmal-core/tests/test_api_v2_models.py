from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from nirmal.api.app import create_app
from nirmal.core import JobStore
from nirmal.core.models_v2 import BatchCreateRequest, JobCreateV2Request
from pydantic import ValidationError

TOKEN = "v2-test-session-token"


def _restore_only_body() -> dict:
    return {
        "sources": [{"kind": "file", "path": "C:\\media\\clip.mkv"}],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_only",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": None,
        "output": {
            "output_root": "C:\\out",
            "temp_root": None,
            "container": "auto",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }


def _upscale_settings() -> dict:
    return {
        "family": "fast",
        "model_id": "fast-model",
        "scale": {"kind": "factor", "value": 2.0},
        "temporal_stability": "off",
        "detail_synthesis": "balanced",
        "device_policy": "auto",
        "device_ids": [],
        "tile_size": None,
        "tile_overlap": None,
    }


def _parse_batch(data: dict) -> BatchCreateRequest:
    return BatchCreateRequest.model_validate_json(json.dumps(data))


def test_v2_mode_models_are_strict_for_all_three_modes():
    restore = _restore_only_body()
    assert _parse_batch(restore).mode == "restore_only"

    upscale = _restore_only_body()
    upscale.update(mode="upscale_only", restoration_settings=None, upscale=_upscale_settings())
    assert _parse_batch(upscale).mode == "upscale_only"

    combined = _restore_only_body()
    combined.update(mode="restore_then_upscale", upscale=_upscale_settings())
    assert _parse_batch(combined).mode == "restore_then_upscale"

    missing_restoration = dict(restore, restoration_settings=None)
    with pytest.raises(ValidationError, match="restore_only requires"):
        _parse_batch(missing_restoration)
    non_null_upscale = dict(restore, upscale=_upscale_settings())
    with pytest.raises(ValidationError, match="restore_only requires"):
        _parse_batch(non_null_upscale)
    unknown_restoration = dict(restore, restoration_settings={"model_id": "kiyo-ltx-v1.2", "mystery": True})
    with pytest.raises(ValidationError):
        _parse_batch(unknown_restoration)


def test_v2_subtitle_modes_require_the_documented_settings_shape():
    subtitle = {"checkpoint": "faster-whisper-small", "device": "cpu"}
    subtitle_only = _restore_only_body()
    subtitle_only.update(mode="subtitle_only", restoration_settings=None, upscale=None, subtitle=subtitle)
    assert _parse_batch(subtitle_only).subtitle.model_dump(mode="json") == subtitle

    restore_sub = _restore_only_body()
    restore_sub.update(mode="restore_only_and_subtitle", upscale=None, subtitle=subtitle)
    assert _parse_batch(restore_sub).mode == "restore_only_and_subtitle"

    upscale_sub = _restore_only_body()
    upscale_sub.update(
        mode="upscale_only_and_subtitle",
        restoration_settings=None,
        upscale=_upscale_settings(),
        subtitle=subtitle,
    )
    assert _parse_batch(upscale_sub).mode == "upscale_only_and_subtitle"

    combined = _restore_only_body()
    combined.update(
        mode="restore_then_upscale_and_subtitle",
        upscale=_upscale_settings(),
        subtitle=subtitle,
    )
    assert _parse_batch(combined).mode == "restore_then_upscale_and_subtitle"

    # Default subtitle settings align strictly with the NIR-013 pinned checkpoint.
    default_subtitle_only = {**subtitle_only, "subtitle": {}}
    assert _parse_batch(default_subtitle_only).subtitle.model_dump(mode="json") == {
        "checkpoint": "faster-whisper-small",
        "device": "auto",
    }

    single_job = {
        "source": {"kind": "file", "path": "C:\\media\\clip.mkv"},
        "restoration_settings": None,
        "upscale": None,
        "subtitle": subtitle,
        "output": _restore_only_body()["output"],
        "mode": "subtitle_only",
    }
    assert JobCreateV2Request.model_validate_json(json.dumps(single_job)).subtitle.device == "cpu"

    assert JobCreateV2Request.model_validate_json(json.dumps({
        **single_job,
        "mode": "restore_only_and_subtitle",
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
    })).mode == "restore_only_and_subtitle"
    assert JobCreateV2Request.model_validate_json(json.dumps({
        **single_job,
        "mode": "upscale_only_and_subtitle",
        "upscale": _upscale_settings(),
    })).mode == "upscale_only_and_subtitle"

    with pytest.raises(ValidationError, match="subtitle_only requires"):
        _parse_batch({**subtitle_only, "subtitle": None})
    with pytest.raises(ValidationError, match="subtitle_only requires profile_id=null"):
        _parse_batch({**subtitle_only, "profile_id": "unused-profile"})
    with pytest.raises(ValidationError, match="restore_only_and_subtitle requires profile_id=null"):
        _parse_batch({**restore_sub, "profile_id": "unused-profile"})
    with pytest.raises(ValidationError, match="upscale_only_and_subtitle requires profile_id=null"):
        _parse_batch({**upscale_sub, "profile_id": "unused-profile"})
    with pytest.raises(ValidationError, match="restore_then_upscale_and_subtitle requires profile_id=null"):
        _parse_batch({**combined, "profile_id": "unused-profile"})
    with pytest.raises(ValidationError, match="restore_only requires profile_id=null"):
        _parse_batch({**_restore_only_body(), "subtitle": subtitle, "profile_id": "unused-profile"})
    with pytest.raises(ValidationError, match="upscale_only requires profile_id=null"):
        _parse_batch({
            **_restore_only_body(),
            "mode": "upscale_only",
            "restoration_settings": None,
            "upscale": _upscale_settings(),
            "subtitle": subtitle,
            "profile_id": "unused-profile",
        })
    with pytest.raises(ValidationError, match="restore_only_and_subtitle requires"):
        _parse_batch({**restore_sub, "upscale": _upscale_settings()})
    with pytest.raises(ValidationError, match="restore_only_and_subtitle requires"):
        _parse_batch({**restore_sub, "subtitle": None})
    with pytest.raises(ValidationError, match="upscale_only_and_subtitle requires"):
        _parse_batch({**upscale_sub, "restoration_settings": {"model_id": "kiyo-ltx-v1.2"}})
    with pytest.raises(ValidationError, match="upscale_only_and_subtitle requires"):
        _parse_batch({**upscale_sub, "subtitle": None})
    with pytest.raises(ValidationError, match="restore_then_upscale_and_subtitle requires"):
        _parse_batch({**combined, "upscale": None})
    # Old draft checkpoint names and unknown checkpoints are rejected.
    for rejected_checkpoint in ("auto", "tiny", "medium", "large-v3", "turbo"):
        with pytest.raises(ValidationError):
            _parse_batch({**subtitle_only, "subtitle": {"checkpoint": rejected_checkpoint, "device": "cpu"}})
    with pytest.raises(ValidationError, match="only valid for subtitle modes"):
        _parse_batch({**_restore_only_body(), "subtitle": subtitle})
    # Unaligned Studio wire names must be rejected explicitly (no silent aliasing).
    for unaligned_mode in ("restore_and_subtitle", "upscale_and_subtitle"):
        with pytest.raises(ValidationError):
            _parse_batch({**subtitle_only, "mode": unaligned_mode})


def test_v2_upscale_scale_device_path_and_segmentation_validation():
    body = _restore_only_body()
    body.update(mode="upscale_only", restoration_settings=None, upscale=_upscale_settings())
    unknown = dict(body, surprise=True)
    with pytest.raises(ValidationError):
        _parse_batch(unknown)
    invalid_scale = dict(body)
    invalid_scale["upscale"] = dict(body["upscale"], scale={"kind": "factor", "value": 3.0})
    with pytest.raises(ValidationError):
        _parse_batch(invalid_scale)
    explicit_without_ids = dict(body)
    explicit_without_ids["upscale"] = dict(body["upscale"], device_policy="explicit")
    with pytest.raises(ValidationError, match="device_id"):
        _parse_batch(explicit_without_ids)
    relative_path = dict(body)
    relative_path["sources"] = [{"kind": "file", "path": "media/clip.mkv"}]
    with pytest.raises(ValidationError, match="absolute"):
        _parse_batch(relative_path)
    traversal = dict(body)
    traversal["sources"] = [{"kind": "file", "path": "C:\\media\\..\\clip.mkv"}]
    with pytest.raises(ValidationError, match="parent traversal"):
        _parse_batch(traversal)
    bad_segmentation = dict(body, segmentation={"enabled": "auto", "target_part_duration_seconds": 59})
    with pytest.raises(ValidationError):
        _parse_batch(bad_segmentation)


def test_v2_http_validation_is_422_and_does_not_reach_engine(tmp_path):
    store = JobStore(tmp_path / "api.sqlite3")
    app = create_app(store=store, session_token=TOKEN, bound_port=45123, session_id="session", on_shutdown=lambda: None)
    with TestClient(app, base_url="http://127.0.0.1:45123") as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        response = client.post("/api/v2/batches", headers=headers, json=dict(_restore_only_body(), unexpected="no"))
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"
        assert response.json()["error"]["details"]["field"] == "unexpected"

        response = client.post("/api/v2/batches", headers=headers, json=dict(_restore_only_body(), restoration_settings=None))
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"

        response = client.post("/api/v2/batches", headers=headers, json={**_restore_only_body(), "mode": "restore_then_upscale", "upscale": _upscale_settings()})
        # Combined mode is structurally valid and reaches the explicit slice gate.
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "unsupported_mode"
        assert response.json()["error"]["details"] == {"field": "mode"}

        subtitle = {"checkpoint": "faster-whisper-small", "device": "cpu"}
        combined_sub_batch = {
            **_restore_only_body(),
            "mode": "restore_then_upscale_and_subtitle",
            "upscale": _upscale_settings(),
            "subtitle": subtitle,
        }
        response = client.post("/api/v2/batches", headers=headers, json=combined_sub_batch)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "unsupported_mode"
        assert response.json()["error"]["details"] == {"field": "mode"}

        combined_sub_job = {
            "source": {"kind": "file", "path": "C:\\media\\clip.mkv"},
            "mode": "restore_then_upscale_and_subtitle",
            "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
            "upscale": _upscale_settings(),
            "subtitle": subtitle,
            "output": _restore_only_body()["output"],
        }
        response = client.post("/api/v2/jobs", headers=headers, json=combined_sub_job)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "unsupported_mode"
        assert response.json()["error"]["details"] == {"field": "mode"}

        # Subtitle modes with profile_id fail with 422 and report field=profile_id.
        for payload in (
            {**_restore_only_body(), "mode": "subtitle_only", "restoration_settings": None, "subtitle": subtitle, "profile_id": "p1"},
            {**_restore_only_body(), "mode": "restore_only_and_subtitle", "subtitle": subtitle, "profile_id": "p1"},
            {**_restore_only_body(), "mode": "upscale_only_and_subtitle", "restoration_settings": None, "upscale": _upscale_settings(), "subtitle": subtitle, "profile_id": "p1"},
            {**_restore_only_body(), "mode": "restore_only", "subtitle": subtitle, "profile_id": "p1"},
            {**_restore_only_body(), "mode": "upscale_only", "restoration_settings": None, "upscale": _upscale_settings(), "subtitle": subtitle, "profile_id": "p1"},
        ):
            res = client.post("/api/v2/batches", headers=headers, json=payload)
            assert res.status_code == 422, res.text
            assert res.json()["error"]["code"] == "validation_error"
            assert res.json()["error"]["details"]["field"] == "profile_id"

        # Mode-shape mismatches attribute the actual offending field, not always restoration_settings.
        for expected_field, payload in (
            ("subtitle", {**_restore_only_body(), "mode": "subtitle_only", "restoration_settings": None, "upscale": None, "subtitle": None}),
            ("upscale", {**_restore_only_body(), "mode": "subtitle_only", "restoration_settings": None, "upscale": _upscale_settings(), "subtitle": subtitle}),
            ("restoration_settings", {**_restore_only_body(), "mode": "subtitle_only", "upscale": None, "subtitle": subtitle}),
            ("subtitle", {**_restore_only_body(), "mode": "restore_only_and_subtitle", "upscale": None, "subtitle": None}),
            ("upscale", {**_restore_only_body(), "mode": "restore_only_and_subtitle", "upscale": _upscale_settings(), "subtitle": subtitle}),
            ("subtitle", {**_restore_only_body(), "mode": "upscale_only_and_subtitle", "restoration_settings": None, "upscale": _upscale_settings(), "subtitle": None}),
            ("restoration_settings", {**_restore_only_body(), "mode": "upscale_only_and_subtitle", "upscale": _upscale_settings(), "subtitle": subtitle}),
            ("subtitle", {**_restore_only_body(), "mode": "restore_then_upscale_and_subtitle", "upscale": _upscale_settings(), "subtitle": None}),
            ("upscale", {**_restore_only_body(), "mode": "restore_then_upscale_and_subtitle", "upscale": None, "subtitle": subtitle}),
            ("upscale", {**_restore_only_body(), "mode": "restore_only", "upscale": _upscale_settings()}),
        ):
            res = client.post("/api/v2/batches", headers=headers, json=payload)
            assert res.status_code == 422, res.text
            assert res.json()["error"]["code"] == "validation_error"
            assert res.json()["error"]["details"]["field"] == expected_field, (expected_field, payload["mode"], res.json())

        single_missing_subtitle = client.post(
            "/api/v2/jobs",
            headers=headers,
            json={
                "source": {"kind": "file", "path": "C:\\media\\clip.mkv"},
                "mode": "subtitle_only",
                "restoration_settings": None,
                "upscale": None,
                "subtitle": None,
                "output": _restore_only_body()["output"],
            },
        )
        assert single_missing_subtitle.status_code == 422
        assert single_missing_subtitle.json()["error"]["details"]["field"] == "subtitle"


def test_single_job_request_requires_file_and_the_same_mode_settings():
    data = {
        "source": {"kind": "file", "path": "C:\\media\\clip.mkv"},
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": None,
        "segmentation": {"enabled": "auto", "target_part_duration_seconds": 300, "hard_cut_snap_tolerance_seconds": 30, "keep_parts": True},
        "output": _restore_only_body()["output"],
        "mode": "restore_only",
    }
    assert JobCreateV2Request.model_validate_json(json.dumps(data)).mode == "restore_only"
    with pytest.raises(ValidationError):
        JobCreateV2Request.model_validate_json(json.dumps({**data, "source": {"kind": "directory", "path": "C:\\media"}}))
