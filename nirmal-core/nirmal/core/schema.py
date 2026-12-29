"""Versioned SQLite schema for the core store."""

import sqlite3

SCHEMA_VERSION = 3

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

# API v2 owns additive tables. In particular, it does not broaden the v1 jobs or
# stage_runs CHECK constraints, so old rows keep their original interpretation.
V2_MIGRATION_STATEMENTS = (
    """CREATE TABLE v2_batches (
        batch_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        settings_revision INTEGER NOT NULL CHECK(settings_revision > 0),
        settings_json TEXT NOT NULL,
        output_json TEXT NOT NULL,
        sources_json TEXT NOT NULL,
        expansion_json TEXT NOT NULL,
        manifest_json TEXT NOT NULL,
        counts_json TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('queued','paused','stopping','stopped','completed','failed','cancelled'))
    )""",
    """CREATE TABLE v2_jobs (
        job_id TEXT PRIMARY KEY,
        batch_id TEXT NOT NULL REFERENCES v2_batches(batch_id) ON DELETE CASCADE,
        item_ordinal INTEGER NOT NULL CHECK(item_ordinal >= 0),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('queued','probing','scanning','restoring','verifying','upscaling','output_verifying','assembling','paused','stopping','stopped','cancelling','completed','failed','cancelled')),
        stage TEXT CHECK(stage IS NULL OR stage IN ('scan','restore','verify','upscale','output_verify','assemble')),
        request_json TEXT NOT NULL,
        input_path TEXT NOT NULL,
        output_path TEXT NOT NULL,
        error_json TEXT,
        requested_action TEXT CHECK(requested_action IS NULL OR requested_action IN ('pause','stop','cancel')),
        paused_from_state TEXT,
        progress_json TEXT NOT NULL DEFAULT '{}',
        metrics_json TEXT,
        segment_plan_json TEXT NOT NULL DEFAULT '[]',
        partial_output_path TEXT,
        resume_eligible INTEGER NOT NULL DEFAULT 1 CHECK(resume_eligible IN (0,1)),
        event_seq INTEGER NOT NULL DEFAULT 0 CHECK(event_seq >= 0),
        UNIQUE(batch_id, item_ordinal)
    )""",
    "CREATE INDEX v2_jobs_batch_order_idx ON v2_jobs(batch_id,item_ordinal)",
    "CREATE INDEX v2_jobs_state_created_idx ON v2_jobs(state,created_at,job_id)",
    """CREATE TABLE v2_stage_runs (
        job_id TEXT NOT NULL REFERENCES v2_jobs(job_id) ON DELETE CASCADE,
        stage TEXT NOT NULL CHECK(stage IN ('scan','restore','verify','upscale','output_verify','assemble')),
        attempt INTEGER NOT NULL CHECK(attempt > 0),
        state TEXT NOT NULL CHECK(state IN ('queued','running','paused','completed','failed','skipped')),
        created_at TEXT NOT NULL,
        finished_at TEXT,
        reason TEXT,
        checkpoint_json TEXT,
        error_json TEXT,
        PRIMARY KEY(job_id,stage,attempt)
    )""",
    "CREATE INDEX v2_stage_runs_latest_idx ON v2_stage_runs(job_id,stage,attempt DESC)",
    """CREATE TABLE v2_events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id TEXT NOT NULL REFERENCES v2_batches(batch_id) ON DELETE CASCADE,
        job_id TEXT REFERENCES v2_jobs(job_id) ON DELETE CASCADE,
        batch_seq INTEGER NOT NULL CHECK(batch_seq > 0),
        job_seq INTEGER,
        at TEXT NOT NULL,
        type TEXT NOT NULL CHECK(type IN ('batch.snapshot','batch.item','upscale.progress','upscale.profile','output_verification.result','part.progress','part.ready','output.partial_ready','job.stopping','job.stopped','job.state','job.snapshot')),
        payload_json TEXT NOT NULL,
        UNIQUE(batch_id,batch_seq)
    )""",
    "CREATE INDEX v2_events_batch_seq_idx ON v2_events(batch_id,batch_seq)",
    "CREATE INDEX v2_events_job_seq_idx ON v2_events(job_id,job_seq)",
    """CREATE TABLE job_parts (
        part_id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL,
        part_index INTEGER NOT NULL CHECK(part_index >= 0),
        start_frame INTEGER NOT NULL CHECK(start_frame >= 0),
        end_frame INTEGER NOT NULL CHECK(end_frame >= start_frame),
        first_pts INTEGER NOT NULL,
        last_pts INTEGER NOT NULL,
        time_base_num INTEGER NOT NULL CHECK(time_base_num > 0),
        time_base_den INTEGER NOT NULL CHECK(time_base_den > 0),
        engine_context_start INTEGER NOT NULL CHECK(engine_context_start >= 0),
        engine_context_end INTEGER NOT NULL CHECK(engine_context_end >= engine_context_start),
        output_relpath TEXT NOT NULL,
        sha256 TEXT,
        state TEXT NOT NULL CHECK(state IN ('queued','processing','finalizing','ready','partial_ready','failed')),
        frame_count INTEGER CHECK(frame_count IS NULL OR frame_count >= 0),
        verification_result_json TEXT,
        failure_details_json TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE(job_id,part_index),
        CHECK((state IN ('ready','partial_ready') AND sha256 IS NOT NULL AND frame_count IS NOT NULL AND verification_result_json IS NOT NULL) OR state NOT IN ('ready','partial_ready'))
    )""",
    "CREATE INDEX job_parts_state_idx ON job_parts(job_id,state,part_index)",
    """CREATE TABLE upscale_checkpoints (
        job_id TEXT NOT NULL REFERENCES v2_jobs(job_id) ON DELETE CASCADE,
        attempt INTEGER NOT NULL CHECK(attempt > 0),
        window_index INTEGER NOT NULL CHECK(window_index >= 0),
        window_start INTEGER NOT NULL CHECK(window_start >= 0),
        window_end INTEGER NOT NULL CHECK(window_end >= window_start),
        pts INTEGER NOT NULL,
        time_base_num INTEGER NOT NULL CHECK(time_base_num > 0),
        time_base_den INTEGER NOT NULL CHECK(time_base_den > 0),
        identity_json TEXT NOT NULL,
        identity_fingerprint TEXT NOT NULL,
        output_relpath TEXT NOT NULL,
        output_sha256 TEXT NOT NULL,
        rng_state_json TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY(job_id,attempt,window_index)
    )""",
    "PRAGMA user_version=2",
)


def migrate_v1_to_v2(connection: sqlite3.Connection) -> None:
    """Apply the additive v1→v2 migration atomically on an open SQLite connection."""
    connection.execute("BEGIN IMMEDIATE")
    try:
        for statement in V2_MIGRATION_STATEMENTS:
            connection.execute(statement)
        connection.commit()
    except BaseException:
        connection.rollback()
        raise


V3_V2_BATCHES_DDL = """CREATE TABLE v2_batches_new (
    batch_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    settings_revision INTEGER NOT NULL CHECK(settings_revision > 0),
    settings_json TEXT NOT NULL,
    output_json TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    expansion_json TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    counts_json TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('queued','paused','stopping','stopped','completed','failed','cancelled','no_work'))
)"""


def migrate_v2_to_v3(connection: sqlite3.Connection) -> None:
    """Allow ``no_work`` in ``v2_batches.state`` without losing existing v2 rows."""
    fk_was_on = int(connection.execute("PRAGMA foreign_keys").fetchone()[0])
    if fk_was_on:
        connection.execute("PRAGMA foreign_keys=OFF")
    try:
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(V3_V2_BATCHES_DDL)
            connection.execute(
                "INSERT INTO v2_batches_new(batch_id,created_at,settings_revision,settings_json,output_json,sources_json,expansion_json,manifest_json,counts_json,state) "
                "SELECT batch_id,created_at,settings_revision,settings_json,output_json,sources_json,expansion_json,manifest_json,counts_json,state FROM v2_batches"
            )
            connection.execute("DROP TABLE v2_batches")
            connection.execute("ALTER TABLE v2_batches_new RENAME TO v2_batches")
            violations = connection.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise sqlite3.IntegrityError(f"Foreign key check failed during v2->v3 migration: {violations}")
            connection.execute("PRAGMA user_version=3")
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
    finally:
        if fk_was_on:
            connection.execute("PRAGMA foreign_keys=ON")
