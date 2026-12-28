"""Versioned SQLite schema for the core store."""

SCHEMA_VERSION = 1

SCHEMA_SQL = """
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
