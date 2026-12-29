from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient
from nirmal.api.app import create_app
from nirmal.api.jobs import ScanJobDispatcher
from nirmal.core import JobStore, schema

# Frozen copy of fe44858's v1 DDL. Migration tests intentionally don't read Git.
V1_DDL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('queued','probing','scanning','restoring','verifying','assembling','paused','cancelling','completed','failed','cancelled')),
    stage TEXT CHECK(stage IS NULL OR stage IN ('scan','restore','verify','assemble')),
    request_json TEXT NOT NULL,
    resolved_media_json TEXT,
    output_path TEXT NOT NULL,
    error_json TEXT,
    event_seq INTEGER NOT NULL DEFAULT 0 CHECK(event_seq >= 0),
    requested_action TEXT CHECK(requested_action IS NULL OR requested_action IN ('pause','cancel')),
    paused_from_state TEXT,
    progress_json TEXT NOT NULL DEFAULT '{}',
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK(retry_count >= 0),
    span_revision INTEGER NOT NULL DEFAULT 0 CHECK(span_revision >= 0)
);
CREATE INDEX IF NOT EXISTS jobs_state_created_idx ON jobs(state, created_at, job_id);
CREATE TABLE IF NOT EXISTS stage_runs (
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    stage TEXT NOT NULL CHECK(stage IN ('scan','restore','verify','assemble')),
    attempt INTEGER NOT NULL CHECK(attempt > 0),
    state TEXT NOT NULL CHECK(state IN ('running','paused','completed','failed','skipped')),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    checkpoint_json TEXT,
    error_json TEXT,
    PRIMARY KEY(job_id, stage, attempt)
);
CREATE INDEX IF NOT EXISTS stage_runs_latest_idx ON stage_runs(job_id, stage, attempt DESC);
CREATE TABLE IF NOT EXISTS spans (
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    span_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK(revision >= 0),
    start_frame INTEGER NOT NULL CHECK(start_frame >= 0),
    end_frame INTEGER NOT NULL CHECK(end_frame >= start_frame),
    kind TEXT NOT NULL CHECK(kind IN ('clean_passthrough','mosaic_ltx','prior_demosaic_rescue')),
    state TEXT NOT NULL CHECK(state IN ('detected','restoring','verifying','verified','retry_pending','flagged','disabled','failed')),
    roi_json TEXT NOT NULL DEFAULT '[]',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK(retry_count >= 0),
    output_ref TEXT,
    shot_id INTEGER,
    confidence REAL,
    context_start_frame INTEGER,
    context_end_frame INTEGER,
    manual_rois_json TEXT NOT NULL DEFAULT '[]',
    stage2_started INTEGER NOT NULL DEFAULT 0 CHECK(stage2_started IN (0,1)),
    stage2_result_json TEXT,
    PRIMARY KEY(job_id, span_id)
);
CREATE INDEX IF NOT EXISTS spans_order_idx ON spans(job_id, start_frame, end_frame, span_id);
CREATE TABLE IF NOT EXISTS events (
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL CHECK(seq > 0),
    at TEXT NOT NULL,
    type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY(job_id, seq)
);
CREATE INDEX IF NOT EXISTS events_job_seq_idx ON events(job_id, seq);
CREATE TABLE IF NOT EXISTS settings_profiles (
    profile_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    profile_kind TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1 CHECK(revision > 0),
    settings_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_artifacts (
    model_id TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    expected_bytes INTEGER CHECK(expected_bytes IS NULL OR expected_bytes >= 0),
    observed_bytes INTEGER CHECK(observed_bytes IS NULL OR observed_bytes >= 0),
    sha256 TEXT,
    license_id TEXT,
    verification_state TEXT NOT NULL CHECK(verification_state IN ('verified','unverified','mismatch','missing')),
    verified_at TEXT,
    PRIMARY KEY(model_id, artifact_path)
);
CREATE TABLE IF NOT EXISTS model_downloads (
    download_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    state TEXT NOT NULL,
    downloaded_bytes INTEGER NOT NULL DEFAULT 0 CHECK(downloaded_bytes >= 0),
    total_bytes INTEGER CHECK(total_bytes IS NULL OR total_bytes >= 0),
    created_at TEXT NOT NULL,
    finished_at TEXT,
    error_json TEXT
);
PRAGMA user_version=1;
"""

V1_TABLES = ("jobs", "stage_runs", "spans", "events", "settings_profiles", "model_artifacts", "model_downloads")
JOB_ID = "00000000-0000-4000-8000-000000000001"
CREATED = "2026-12-01T12:00:00.000Z"


def _seed_v1(path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(V1_DDL)
    request = {
        "input": "C:\\source.mkv",
        "output": "C:\\out.mkv",
        "selection": {"kind": "whole"},
        "profile_id": None,
        "settings": {"model_id": "kiyo-ltx-v1.2"},
    }
    request_json = json.dumps(request, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    connection.execute(
        "INSERT INTO jobs(job_id,created_at,updated_at,state,stage,request_json,output_path,event_seq) VALUES(?,?,?,?,?,?,?,?)",
        (JOB_ID, CREATED, CREATED, "queued", None, request_json, request["output"], 1),
    )
    connection.execute(
        "INSERT INTO stage_runs(job_id,stage,attempt,state,started_at,finished_at) VALUES(?,?,?,?,?,?)",
        (JOB_ID, "scan", 1, "skipped", CREATED, CREATED),
    )
    connection.execute("INSERT INTO events(job_id,seq,at,type,payload_json) VALUES(?,?,?,?,?)", (JOB_ID, 1, CREATED, "job.snapshot", "{}"))
    connection.execute(
        "INSERT INTO settings_profiles(profile_id,name,profile_kind,revision,settings_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
        ("profile-1", "old", "user", 2, "{\"unchanged\":true}", CREATED, CREATED),
    )
    connection.execute(
        "INSERT INTO model_artifacts(model_id,artifact_path,expected_bytes,observed_bytes,sha256,license_id,verification_state) VALUES(?,?,?,?,?,?,?)",
        ("model-x", "weights.bin", 5, 5, "a" * 64, "MIT", "unverified"),
    )
    connection.execute(
        "INSERT INTO model_downloads(download_id,model_id,state,downloaded_bytes,created_at) VALUES(?,?,?,?,?)",
        ("download-1", "model-x", "queued", 0, CREATED),
    )
    connection.commit()
    connection.close()


def _v1_checksum(path) -> str:
    connection = sqlite3.connect(path)
    digest = hashlib.sha256()
    for table in V1_TABLES:
        for row in connection.execute(f"SELECT * FROM {table} ORDER BY rowid"):
            digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode())
    connection.close()
    return digest.hexdigest()


def test_v1_database_migrates_additively_without_changing_v1_rows(tmp_path, monkeypatch):
    database = tmp_path / "legacy.sqlite3"
    _seed_v1(database)
    before = _v1_checksum(database)

    with JobStore(database) as store:
        assert store._require_connection().execute("PRAGMA user_version").fetchone()[0] == schema.SCHEMA_VERSION
        assert store.get_job(JOB_ID).job_id == JOB_ID
        assert [stage.stage.value for stage in store.get_job(JOB_ID).stage_runs] == ["scan"]
        assert store._require_connection().execute("SELECT stage FROM stage_runs WHERE job_id=?", (JOB_ID,)).fetchone()[0] == "scan"
        assert store._require_connection().execute("SELECT stage FROM jobs WHERE job_id=?", (JOB_ID,)).fetchone()[0] is None
        assert store._require_connection().execute("SELECT request_json FROM jobs WHERE job_id=?", (JOB_ID,)).fetchone()[0].startswith('{"input":')

    assert _v1_checksum(database) == before

    store = JobStore(database)
    store.initialize()
    expected = store.get_job(JOB_ID).model_dump(mode="json")

    async def ignore_scan_submission(self: ScanJobDispatcher, job_id: str) -> None:
        return None

    monkeypatch.setattr(ScanJobDispatcher, "submit", ignore_scan_submission)
    app = create_app(store=store, session_token="migration-test-token", bound_port=45126, session_id="migration-session", on_shutdown=lambda: None)
    with TestClient(app, base_url="http://127.0.0.1:45126") as client:
        response = client.get(f"/api/v1/jobs/{JOB_ID}", headers={"Authorization": "Bearer migration-test-token"})
        assert response.status_code == 200
        assert response.json() == expected


def test_v1_to_v2_migration_failure_rolls_back_all_ddl_and_version(tmp_path, monkeypatch):
    database = tmp_path / "broken-migration.sqlite3"
    _seed_v1(database)
    before = _v1_checksum(database)
    monkeypatch.setattr(schema, "V2_MIGRATION_STATEMENTS", schema.V2_MIGRATION_STATEMENTS + ("CREATE TABLE migration_probe(id INTEGER)", "INVALID SQL"))

    store = JobStore(database)
    with pytest.raises(sqlite3.OperationalError):
        store.initialize()
    store.close()

    connection = sqlite3.connect(database)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
    assert connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_batches'").fetchone() is None
    assert connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='migration_probe'").fetchone() is None
    connection.close()
    assert _v1_checksum(database) == before


def test_v2_database_migrates_to_v3_allowing_no_work_without_losing_rows(tmp_path):
    database = tmp_path / "v2-existing.sqlite3"
    _seed_v1(database)
    connection = sqlite3.connect(database, isolation_level=None)
    connection.execute("PRAGMA foreign_keys=ON")
    schema.migrate_v1_to_v2(connection)
    batch_id = "00000000-0000-4000-8000-000000000010"
    job_id = "00000000-0000-4000-8000-000000000011"
    connection.execute(
        "INSERT INTO v2_batches(batch_id,created_at,settings_revision,settings_json,output_json,sources_json,expansion_json,manifest_json,counts_json,state) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)",
        (batch_id, CREATED, 1, "{}", "{}", "[]", "{}", "[]", "{}", "queued"),
    )
    connection.execute(
        "INSERT INTO v2_jobs(job_id,batch_id,item_ordinal,created_at,updated_at,state,stage,request_json,input_path,output_path,segment_plan_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (job_id, batch_id, 0, CREATED, CREATED, "queued", None, "{}", "C:\\in.mkv", "C:\\out.mkv", "[]"),
    )
    connection.execute(
        "INSERT INTO v2_events(batch_id,job_id,batch_seq,job_seq,at,type,payload_json) VALUES(?,?,?,?,?,?,?)",
        (batch_id, job_id, 1, 1, CREATED, "batch.snapshot", "{}"),
    )
    assert int(connection.execute("PRAGMA user_version").fetchone()[0]) == 2
    connection.close()

    with JobStore(database) as store:
        assert store._require_connection().execute("PRAGMA user_version").fetchone()[0] == 3
        assert store.get_v2_batch(batch_id)["state"] == "queued"
        assert store.get_v2_job(job_id)["job_id"] == job_id
        assert len(store.v2_events_after(batch_id, 0)) == 1
        no_work = store.create_v2_batch(
            "00000000-0000-4000-8000-000000000012",
            {"mode": "subtitle_only", "sources": [], "output": {}},
            [{"input": "C:\\skipped.mkv", "size_bytes": 1, "mtime_ns": 1, "state": "skipped", "job_id": None, "error": None, "reason": "subtitle_stream_present"}],
        )
        assert no_work["state"] == "no_work"
