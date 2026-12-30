from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import pytest

import nirmal.api.app as api_module
from nirmal.core import JobCreateRequest, JobSettings, JobStore, WholeSelection


class _FixedCapabilities:
    def __init__(self, runtime=None, *, executor_bound: bool = True) -> None:
        self.runtime = runtime
        self.executor_bound = executor_bound

    async def get(self, huggingface_token_configured: bool) -> dict[str, object]:
        return {
            "gpus": [
                {"capability_id": "cuda:0"},
            ],
            "credentials": {"huggingface_token_configured": huggingface_token_configured},
        }


def _create_app(store: JobStore, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(api_module, "CapabilityCache", _FixedCapabilities)
    return api_module.create_app(
        store=store,
        session_token="s" * 64,
        bound_port=43123,
        session_id="profile-validation-test",
        on_shutdown=lambda: None,
    )


def _create_request(root: Path, profile_id: str) -> JobCreateRequest:
    source = root / "source.mkv"
    source.write_bytes(b"source")
    return JobCreateRequest(
        input=str(source),
        output=str(root / "restored.mkv"),
        selection=WholeSelection(kind="whole"),
        profile_id=profile_id,
        # These fields are deliberately omitted so values in the profile win.
        settings=JobSettings(weights_root=str(root), output_root=str(root)),
    )


def _create_job_endpoint(app):
    return next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/v1/jobs")


def _profile_settings(root: Path, **overrides: object) -> dict[str, object]:
    return {
        "weights_root": str(root),
        "output_root": str(root),
        **overrides,
    }


@pytest.mark.parametrize(
    ("profile_settings", "expected_status", "expected_field"),
    [
        (_profile_settings(Path("."), model_id="unknown-model"), 400, "settings.model_id"),
        (
            _profile_settings(Path("."), device_policy="explicit", device_ids=["cuda:1"]),
            409,
            "settings.device_ids",
        ),
    ],
)
def test_create_job_rejects_invalid_effective_profile_settings_before_inserting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile_settings: dict[str, object],
    expected_status: int,
    expected_field: str,
) -> None:
    # Rebase root-valued settings onto this test directory.
    profile_settings = {**profile_settings, "weights_root": str(tmp_path), "output_root": str(tmp_path)}
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    profile_id = str(uuid.uuid4())
    store.upsert_settings_profile(profile_id, "API profile", profile_settings)
    app = _create_app(store, monkeypatch)

    async def submit() -> None:
        await _create_job_endpoint(app)(_create_request(tmp_path, profile_id))

    try:
        with pytest.raises(api_module._ApiFault) as caught:
            asyncio.run(submit())
        assert caught.value.status == expected_status
        assert caught.value.details["field"] == expected_field
        assert store.list_jobs() == []
    finally:
        store.close()


def test_store_validator_receives_merged_settings_before_job_insert(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    profile_id = str(uuid.uuid4())
    store.upsert_settings_profile(
        profile_id,
        "Merged profile",
        _profile_settings(tmp_path, model_id="kiyo-v4", gap_bridge_frames=7),
    )
    request = _create_request(tmp_path, profile_id)
    observed: list[tuple[str, int]] = []

    try:
        snapshot = store.create_job(
            request,
            effective_settings_validator=lambda settings: observed.append(
                (settings.model_id, settings.gap_bridge_frames)
            ),
        )
        assert observed == [("kiyo-v4", 7)]
        assert snapshot.request["settings"]["model_id"] == "kiyo-v4"
        assert len(store.list_jobs()) == 1
    finally:
        store.close()

