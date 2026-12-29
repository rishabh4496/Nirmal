"""Thread-safe SQLite persistence for Nirmal jobs, spans, and events."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import threading
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator

from pydantic import BaseModel, ValidationError

from .errors import ConflictError, NotFoundError, RevisionConflictError, ValidationFailure
from .models import (
    ControlResult,
    EventEnvelope,
    EventType,
    JobCreateRequest,
    JobSettings,
    JobSnapshot,
    JobState,
    ManualRoi,
    ModelArtifactRecord,
    ResolvedMedia,
    SourceMedia,
    SpanManifest,
    SpanPatch,
    SpanRecord,
    SpanState,
    Stage,
    StageRunRecord,
    StageRunState,
    VerificationVerdict,
)
from .paths import resolve_temp_root, validate_job_paths
from .schema import SCHEMA_SQL, SCHEMA_VERSION

_ACTIVE_STATES = {
    JobState.PROBING.value,
    JobState.SCANNING.value,
    JobState.RESTORING.value,
    JobState.VERIFYING.value,
    JobState.ASSEMBLING.value,
}
_STATE_STAGE = {
    JobState.SCANNING.value: Stage.SCAN.value,
    JobState.RESTORING.value: Stage.RESTORE.value,
    JobState.VERIFYING.value: Stage.VERIFY.value,
    JobState.ASSEMBLING.value: Stage.ASSEMBLE.value,
}
_STAGE_STATE = {value: key for key, value in _STATE_STAGE.items()}
_NEXT = {
    JobState.QUEUED.value: {JobState.PROBING.value, JobState.CANCELLED.value},
    JobState.PROBING.value: {JobState.SCANNING.value, JobState.PAUSED.value, JobState.CANCELLING.value, JobState.FAILED.value},
    JobState.SCANNING.value: {JobState.RESTORING.value, JobState.ASSEMBLING.value, JobState.PAUSED.value, JobState.CANCELLING.value, JobState.FAILED.value},
    JobState.RESTORING.value: {JobState.VERIFYING.value, JobState.PAUSED.value, JobState.CANCELLING.value, JobState.FAILED.value},
    JobState.VERIFYING.value: {JobState.ASSEMBLING.value, JobState.PAUSED.value, JobState.CANCELLING.value, JobState.FAILED.value},
    JobState.ASSEMBLING.value: {JobState.COMPLETED.value, JobState.PAUSED.value, JobState.CANCELLING.value, JobState.FAILED.value},
    JobState.PAUSED.value: {
        JobState.PROBING.value,
        JobState.SCANNING.value,
        JobState.RESTORING.value,
        JobState.VERIFYING.value,
        JobState.ASSEMBLING.value,
        JobState.CANCELLED.value,
        JobState.CANCELLING.value,
    },
    JobState.CANCELLING.value: {JobState.CANCELLED.value},
    JobState.COMPLETED.value: set(),
    JobState.FAILED.value: set(),
    JobState.CANCELLED.value: set(),
}
_STAGE_NUMBER = {Stage.SCAN.value: 1, Stage.RESTORE.value: 2, Stage.VERIFY.value: 3, Stage.ASSEMBLE.value: 4}
_SPAN_TRANSITIONS = {
    SpanState.DETECTED.value: {SpanState.RESTORING.value, SpanState.DISABLED.value, SpanState.FAILED.value},
    SpanState.RESTORING.value: {SpanState.VERIFYING.value, SpanState.RETRY_PENDING.value, SpanState.FAILED.value},
    SpanState.VERIFYING.value: {
        SpanState.VERIFIED.value,
        SpanState.RETRY_PENDING.value,
        SpanState.FLAGGED.value,
        SpanState.FAILED.value,
    },
    SpanState.VERIFIED.value: set(),
    SpanState.RETRY_PENDING.value: {SpanState.RESTORING.value, SpanState.DISABLED.value, SpanState.FAILED.value},
    SpanState.FLAGGED.value: {SpanState.RESTORING.value, SpanState.DISABLED.value},
    SpanState.DISABLED.value: {SpanState.DETECTED.value},
    SpanState.FAILED.value: {SpanState.RESTORING.value, SpanState.DISABLED.value},
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _json(value: Any) -> str:
    def normalize(item: Any) -> Any:
        if isinstance(item, BaseModel):
            return normalize(item.model_dump(mode="json"))
        if isinstance(item, dict):
            return {str(key): normalize(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalize(child) for child in item]
        if isinstance(item, Enum):
            return item.value
        return item

    return json.dumps(normalize(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _parse(model: type[BaseModel], value: Any) -> Any:
    return model.model_validate_json(_json(value))


def _enum_value(enum_type: type, value: Any, label: str) -> str:
    try:
        return (value if isinstance(value, enum_type) else enum_type(value)).value
    except (ValueError, TypeError) as exc:
        raise ValidationFailure(f"Invalid {label}", details={"field": label}) from exc


def _validate_attempt(attempt: int) -> None:
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt <= 0:
        raise ValidationFailure("attempt must be a positive integer", details={"field": "attempt"})


def _valid_job_id(job_id: str) -> bool:
    return bool(
        re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", job_id)
    )


def _check_secret_keys(value: Any, path: str = "data") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            folded = re.sub(r"[^a-z0-9]", "", str(key).lower())
            if any(secret in folded for secret in ("token", "authorization", "environment")):
                raise ValidationFailure("Event payload contains a prohibited secret-bearing key", details={"field": f"{path}.{key}"})
            _check_secret_keys(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_secret_keys(item, f"{path}.{index}")


_INTERNAL_PROGRESS_KEYS = frozenset({"journal_path", "source_sha256", "detector_identity"})


def _extract_snapshot_progress(stage_value: str, checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(checkpoint, dict):
        return None
    raw_progress = checkpoint.get("progress")
    if not isinstance(raw_progress, dict):
        return None
    safe_progress = {
        key: value
        for key, value in raw_progress.items()
        if key not in _INTERNAL_PROGRESS_KEYS
    }
    _check_secret_keys(safe_progress, "progress")
    return {"stage": stage_value, **safe_progress}


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


class JobStore:
    """SQLite-backed job store with serialized writes and post-commit listeners."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._dispatch_lock = threading.Lock()
        self._listeners: list[Callable[[EventEnvelope], None]] = []
        self._event_queue: deque[EventEnvelope] = deque()
        self._closed = False
        self._initialized = False

    def initialize(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("JobStore is closed")
            if self._connection is None:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                self._connection = sqlite3.connect(
                    str(self.db_path), timeout=30.0, isolation_level=None, check_same_thread=False
                )
                self._connection.row_factory = sqlite3.Row
            connection = self._connection
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=30000")
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(f"Database schema version {version} is newer than supported version {SCHEMA_VERSION}")
            if version == SCHEMA_VERSION:
                self._initialized = True
                return
            connection.executescript(SCHEMA_SQL)
            self._initialized = True

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            self._closed = True

    def __enter__(self) -> "JobStore":
        self.initialize()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[tuple[sqlite3.Connection, list[EventEnvelope]]]:
        committed_events: list[EventEnvelope] = []
        with self._lock:
            connection = self._require_connection()
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection, committed_events
                connection.commit()
                self._event_queue.extend(committed_events)
            except BaseException:
                connection.rollback()
                raise
        self._drain_events()

    def _require_connection(self) -> sqlite3.Connection:
        if self._connection is None or self._closed or not self._initialized:
            raise RuntimeError("JobStore.initialize() must be called before use")
        return self._connection

    def _drain_events(self) -> None:
        if not self._event_queue:
            return
        with self._dispatch_lock:
            while True:
                with self._lock:
                    if not self._event_queue:
                        return
                    event = self._event_queue.popleft()
                    listeners = tuple(self._listeners)
                for callback in listeners:
                    try:
                        callback(event)
                    except Exception:
                        # A subscriber must never roll back or break a committed write.
                        continue

    def add_listener(self, callback: Callable[[EventEnvelope], None]) -> Callable[[], None]:
        """Call ``callback`` after each commit. It must hand off, never write to the store."""
        with self._lock:
            self._listeners.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                try:
                    self._listeners.remove(callback)
                except ValueError:
                    pass

        return unsubscribe

    def _job_row(self, connection: sqlite3.Connection, job_id: str) -> sqlite3.Row:
        if not _valid_job_id(job_id):
            raise NotFoundError("Job not found")
        row = connection.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise NotFoundError("Job not found")
        return row

    def _emit(
        self,
        connection: sqlite3.Connection,
        emitted: list[EventEnvelope],
        job_id: str,
        event_type: EventType | str,
        data: dict[str, Any],
    ) -> EventEnvelope:
        if not _valid_job_id(job_id):
            raise NotFoundError("Job not found")
        _check_secret_keys(data)
        current = connection.execute("SELECT event_seq FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if current is None:
            raise NotFoundError("Job not found")
        seq = int(current[0]) + 1
        at = _now()
        kind = _enum_value(EventType, event_type, "event.type")
        connection.execute("UPDATE jobs SET event_seq=?, updated_at=? WHERE job_id=?", (seq, at, job_id))
        connection.execute(
            "INSERT INTO events(job_id,seq,at,type,payload_json) VALUES(?,?,?,?,?)",
            (job_id, seq, at, kind, _json(data)),
        )
        event = _parse(EventEnvelope, {"protocol_version": 1, "job_id": job_id, "seq": seq, "at": at, "type": kind, "data": data})
        emitted.append(event)
        return event

    def _stage_records(self, connection: sqlite3.Connection, job_id: str) -> list[StageRunRecord]:
        rows = connection.execute(
            "SELECT * FROM stage_runs WHERE job_id=? ORDER BY started_at, stage, attempt", (job_id,)
        ).fetchall()
        records = []
        for row in rows:
            records.append(
                _parse(
                    StageRunRecord,
                    {
                        "job_id": row["job_id"],
                        "stage": row["stage"],
                        "attempt": row["attempt"],
                        "state": row["state"],
                        "started_at": row["started_at"],
                        "finished_at": row["finished_at"],
                        "checkpoint": json.loads(row["checkpoint_json"]) if row["checkpoint_json"] is not None else None,
                        "error": json.loads(row["error_json"]) if row["error_json"] is not None else None,
                    },
                )
            )
        return records

    def _snapshot(self, connection: sqlite3.Connection, job_id: str) -> JobSnapshot:
        row = self._job_row(connection, job_id)
        return _parse(
            JobSnapshot,
            {
                "job_id": row["job_id"],
                "state": row["state"],
                "stage": row["stage"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "request": json.loads(row["request_json"]),
                "resolved_media": json.loads(row["resolved_media_json"]) if row["resolved_media_json"] is not None else None,
                "progress": json.loads(row["progress_json"]),
                "retry_count": row["retry_count"],
                "output_path": row["output_path"],
                "error": json.loads(row["error_json"]) if row["error_json"] is not None else None,
                "requested_action": row["requested_action"],
                "event_cursor": row["event_seq"],
                "stage_runs": self._stage_records(connection, job_id),
            },
        )

    def create_job(
        self,
        request: JobCreateRequest,
        *,
        effective_settings_validator: Callable[[JobSettings], None] | None = None,
    ) -> JobSnapshot:
        """Create a job after profile merge and optional effective-settings validation.

        The callback runs inside the same SQLite transaction that reads and merges
        the profile, before any job row or event is written. API callers can use it
        for registry and host-capability checks without a profile-update race.
        """
        if not isinstance(request, JobCreateRequest):
            request = _parse(JobCreateRequest, request)
        with self._tx() as (connection, emitted):
            effective = request
            if request.profile_id is not None:
                profile = connection.execute(
                    "SELECT settings_json FROM settings_profiles WHERE profile_id=?", (request.profile_id,)
                ).fetchone()
                if profile is None:
                    raise ValidationFailure("Unknown settings profile", details={"field": "profile_id"})
                base = json.loads(profile["settings_json"])
                if not isinstance(base, dict):
                    raise ValidationFailure("Stored settings profile must be an object", details={"field": "settings"})
                explicit = request.settings.model_dump(mode="json", exclude_unset=True)
                settings_dict = _deep_merge(base, explicit)
                selected_model = settings_dict.get("model_id", "kiyo-ltx-v1.2")
                if selected_model not in {"kiyo-ltx-v1.2", "open-jasna-ltx", "ltx-2.5-ic-loras"}:
                    for field in ("ltx_strength", "ltx_window_frames", "ltx_overlap_frames", "tail_reflect_pad_frames"):
                        if field not in explicit:
                            settings_dict.pop(field, None)
                elif selected_model not in {"kiyo-ltx-v1.2", "open-jasna-ltx"}:
                    for field in ("ltx_window_frames", "ltx_overlap_frames"):
                        if field not in explicit:
                            settings_dict.pop(field, None)
                for field in ("ltx_strength", "ltx_window_frames", "ltx_overlap_frames", "tail_reflect_pad_frames"):
                    if field not in explicit and settings_dict.get(field, object()) is None:
                        settings_dict.pop(field, None)
                try:
                    effective_settings = _parse(JobSettings, settings_dict)
                    effective = _parse(
                        JobCreateRequest,
                        {
                            "input": request.input,
                            "output": request.output,
                            "selection": request.selection.model_dump(mode="json"),
                            "profile_id": request.profile_id,
                            "settings": effective_settings.model_dump(mode="json"),
                        },
                    )
                except ValidationError as exc:
                    raise ValidationFailure("Effective profile settings are invalid", details={"field": "settings"}) from exc
            if effective_settings_validator is not None:
                effective_settings_validator(effective.settings)
            validate_job_paths(effective)
            if effective.settings.temp_root is None:
                effective.settings.temp_root = resolve_temp_root()
            job_id = str(uuid.uuid4())
            at = _now()
            request_data = effective.model_dump(mode="json")
            connection.execute(
                "INSERT INTO jobs(job_id,created_at,updated_at,state,stage,request_json,output_path,event_seq) VALUES(?,?,?,?,?,?,?,0)",
                (job_id, at, at, JobState.QUEUED.value, None, _json(request_data), effective.output),
            )
            return self._snapshot(connection, job_id)

    def get_job(self, job_id: str) -> JobSnapshot:
        with self._lock:
            return self._snapshot(self._require_connection(), job_id)

    def list_jobs(self, limit: int = 100) -> list[JobSnapshot]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValidationFailure("limit must be a positive integer", details={"field": "limit"})
        with self._lock:
            connection = self._require_connection()
            rows = connection.execute("SELECT job_id FROM jobs ORDER BY created_at DESC, job_id LIMIT ?", (limit,)).fetchall()
            return [self._snapshot(connection, row[0]) for row in rows]

    def has_active_video_work(self) -> bool:
        """Return whether any durable video job could still own or acquire a GPU.

        This is an existence query over the full jobs table, independent of the
        UI's paginated history. A scanning job stops blocking only after its
        latest scan attempt is durably completed; paused and cancelling jobs
        remain blocking because their worker may still be unwinding or resumed.
        """
        with self._lock:
            connection = self._require_connection()
            row = connection.execute(
                """
                SELECT 1
                FROM jobs AS job
                WHERE job.state IN ('queued', 'probing', 'restoring', 'verifying', 'assembling', 'paused', 'cancelling')
                   OR (
                       job.state = 'scanning'
                       AND NOT EXISTS (
                           SELECT 1
                           FROM stage_runs AS scan
                           WHERE scan.job_id = job.job_id
                             AND scan.stage = 'scan'
                             AND scan.state = 'completed'
                             AND scan.attempt = (
                                 SELECT MAX(latest.attempt)
                                 FROM stage_runs AS latest
                                 WHERE latest.job_id = job.job_id
                                   AND latest.stage = 'scan'
                             )
                       )
                   )
                LIMIT 1
                """
            ).fetchone()
            return row is not None

    def _transition_in_tx(
        self,
        connection: sqlite3.Connection,
        emitted: list[EventEnvelope],
        job_id: str,
        new_state: JobState | str,
        *,
        reason: str | None = None,
        error: dict[str, Any] | None = None,
    ) -> bool:
        state = _enum_value(JobState, new_state, "state")
        row = self._job_row(connection, job_id)
        old = row["state"]
        if old == state:
            return False
        if state not in _NEXT[old]:
            raise ConflictError(f"Invalid job state transition: {old} -> {state}", details={"from": old, "to": state})
        transition_origin = old
        if old == JobState.PAUSED.value and state in _ACTIVE_STATES:
            transition_origin = row["paused_from_state"] or _STAGE_STATE.get(row["stage"])
            if transition_origin is None:
                raise ConflictError("Paused job has no resumable stage")
            if state != transition_origin:
                raise ConflictError(
                    f"Paused job can only resume to its saved stage ({transition_origin})",
                    details={"from": old, "to": state, "resume_state": transition_origin},
                )
        prerequisites: list[tuple[str, set[str]]] = []
        if state == JobState.RESTORING.value:
            prerequisites.append((Stage.SCAN.value, {StageRunState.COMPLETED.value}))
        elif state == JobState.VERIFYING.value:
            prerequisites.append((Stage.RESTORE.value, {StageRunState.COMPLETED.value}))
        elif state == JobState.ASSEMBLING.value and transition_origin == JobState.VERIFYING.value:
            prerequisites.append((Stage.VERIFY.value, {StageRunState.COMPLETED.value}))
        elif state == JobState.ASSEMBLING.value and transition_origin == JobState.SCANNING.value:
            prerequisites.extend(
                [
                    (Stage.RESTORE.value, {StageRunState.SKIPPED.value}),
                    (Stage.VERIFY.value, {StageRunState.SKIPPED.value}),
                ]
            )
        elif state == JobState.COMPLETED.value:
            prerequisites.append((Stage.ASSEMBLE.value, {StageRunState.COMPLETED.value}))
        for required_stage, allowed_states in prerequisites:
            stage_row = connection.execute(
                "SELECT state,checkpoint_json FROM stage_runs WHERE job_id=? AND stage=? ORDER BY attempt DESC LIMIT 1",
                (job_id, required_stage),
            ).fetchone()
            if stage_row is None or stage_row["state"] not in allowed_states:
                raise ConflictError(f"Stage {required_stage} must be durably finished before this job transition")
            if stage_row["state"] == StageRunState.COMPLETED.value and stage_row["checkpoint_json"] is None:
                raise ConflictError(f"Stage {required_stage} has no durable checkpoint")
            if stage_row["state"] == StageRunState.SKIPPED.value:
                skipped_checkpoint = json.loads(stage_row["checkpoint_json"] or "{}")
                if not skipped_checkpoint.get("reason"):
                    raise ConflictError(f"Skipped stage {required_stage} must include a reason")
        assembly_route = transition_origin if transition_origin in {JobState.SCANNING.value, JobState.VERIFYING.value} else None
        if state == JobState.ASSEMBLING.value and old == JobState.PAUSED.value:
            # A resumed assembling job has already crossed the assembly gate once, but
            # re-check its durable evidence before allowing a direct transition to it.
            verify_row = connection.execute(
                "SELECT state,checkpoint_json FROM stage_runs WHERE job_id=? AND stage=? ORDER BY attempt DESC LIMIT 1",
                (job_id, Stage.VERIFY.value),
            ).fetchone()
            verify_completed = (
                verify_row is not None
                and verify_row["state"] == StageRunState.COMPLETED.value
                and verify_row["checkpoint_json"] is not None
            )
            restore_row = connection.execute(
                "SELECT state,checkpoint_json FROM stage_runs WHERE job_id=? AND stage=? ORDER BY attempt DESC LIMIT 1",
                (job_id, Stage.RESTORE.value),
            ).fetchone()
            clean_route = all(
                stage_row is not None
                and stage_row["state"] == StageRunState.SKIPPED.value
                and bool(json.loads(stage_row["checkpoint_json"] or "{}").get("reason"))
                for stage_row in (restore_row, verify_row)
            )
            if verify_completed:
                assembly_route = JobState.VERIFYING.value
            elif clean_route:
                assembly_route = JobState.SCANNING.value
            else:
                raise ConflictError("Assembly prerequisites are not durably satisfied for the paused job")
        if state == JobState.ASSEMBLING.value:
            # From scanning only clean spans may be assembled; from verifying every restored
            # span must already carry a verification outcome.
            unfinished = (
                "state NOT IN ('disabled')" if assembly_route == JobState.SCANNING.value
                else "state IN ('detected','restoring','verifying','retry_pending')"
            )
            blocking = connection.execute(
                f"SELECT count(*) FROM spans WHERE job_id=? AND kind<>'clean_passthrough' AND {unfinished}", (job_id,)
            ).fetchone()[0]
            if blocking:
                raise ConflictError(f"{blocking} span(s) have no verification outcome and cannot be assembled")
        stage = _STATE_STAGE.get(state)
        if state == JobState.PAUSED.value:
            stage = row["stage"]
        if state in {JobState.CANCELLED.value, JobState.FAILED.value, JobState.COMPLETED.value} and stage is None:
            stage = row["stage"]
        requested_action = "cancel" if state == JobState.CANCELLING.value else None
        at = _now()
        connection.execute(
            "UPDATE jobs SET state=?,stage=?,updated_at=?,requested_action=?,error_json=?,paused_from_state=CASE WHEN ?='paused' THEN ? ELSE paused_from_state END WHERE job_id=?",
            (state, stage, at, requested_action, _json(error) if error is not None else row["error_json"], state, old, job_id),
        )
        payload: dict[str, Any] = {"state": state}
        if reason is not None:
            payload["reason"] = reason
        if error is not None:
            payload["error"] = error
        self._emit(connection, emitted, job_id, EventType.JOB_STATE, payload)
        terminal_type = {
            JobState.COMPLETED.value: EventType.JOB_COMPLETED,
            JobState.FAILED.value: EventType.JOB_FAILED,
            JobState.CANCELLED.value: EventType.JOB_CANCELLED,
        }.get(state)
        if terminal_type is not None:
            snapshot = self._snapshot(connection, job_id).model_dump(mode="json")
            snapshot["event_cursor"] += 1
            self._emit(connection, emitted, job_id, terminal_type, {"snapshot": snapshot, "output_path": row["output_path"], **({"error": error} if error else {})})
        return True

    def transition_job(self, job_id: str, new_state: JobState | str, *, reason: str | None = None) -> JobSnapshot:
        with self._tx() as (connection, emitted):
            self._transition_in_tx(connection, emitted, job_id, new_state, reason=reason)
            return self._snapshot(connection, job_id)

    def _set_live_stage_state(
        self,
        connection: sqlite3.Connection,
        emitted: list[EventEnvelope],
        job_id: str,
        stage: str,
        old_state: str,
        new_state: str,
    ) -> bool:
        cursor = connection.execute(
            "UPDATE stage_runs SET state=?,finished_at=NULL WHERE job_id=? AND stage=? AND state=?",
            (new_state, job_id, stage, old_state),
        )
        if cursor.rowcount:
            self._emit(
                connection,
                emitted,
                job_id,
                EventType.STAGE_CHANGED,
                {"stage_number": _STAGE_NUMBER[stage], "stage": stage, "state": new_state},
            )
            return True
        return False

    def request_pause(self, job_id: str) -> ControlResult:
        with self._tx() as (connection, emitted):
            row = self._job_row(connection, job_id)
            state = row["state"]
            changed = False
            if state == JobState.PAUSED.value:
                changed = False
            elif state not in _ACTIVE_STATES:
                raise ConflictError(f"Cannot pause a job in state {state}")
            else:
                latest_stage = (
                    connection.execute(
                        "SELECT state FROM stage_runs WHERE job_id=? AND stage=? ORDER BY attempt DESC LIMIT 1",
                        (job_id, row["stage"]),
                    ).fetchone()
                    if row["stage"] is not None
                    else None
                )
                if latest_stage is not None and latest_stage["state"] in {
                    StageRunState.COMPLETED.value,
                    StageRunState.FAILED.value,
                    StageRunState.SKIPPED.value,
                }:
                    # A finished stage has no worker left to acknowledge a pause. In
                    # Stage 1-only builds this is the normal state after scanning.
                    raise ConflictError("Cannot pause a job after its current stage has finished")
                if row["requested_action"] == "pause":
                    changed = False
                elif row["requested_action"] == "cancel":
                    raise ConflictError("A cancelling job cannot be paused")
                else:
                    connection.execute("UPDATE jobs SET requested_action='pause',updated_at=? WHERE job_id=?", (_now(), job_id))
                    self._emit(connection, emitted, job_id, EventType.JOB_STATE, {"state": state, "requested_action": "pause"})
                    changed = True
            return ControlResult(snapshot=self._snapshot(connection, job_id), changed=changed)

    def request_resume(self, job_id: str) -> ControlResult:
        with self._tx() as (connection, emitted):
            row = self._job_row(connection, job_id)
            state = row["state"]
            if state == JobState.PAUSED.value:
                target = row["paused_from_state"] or _STAGE_STATE.get(row["stage"])
                if target is None:
                    raise ConflictError("Paused job has no resumable stage")
                changed = self._transition_in_tx(connection, emitted, job_id, target, reason="resume")
                connection.execute("UPDATE jobs SET paused_from_state=NULL,requested_action=NULL WHERE job_id=?", (job_id,))
                stage = _STATE_STAGE.get(target)
                if stage:
                    self._set_live_stage_state(
                        connection, emitted, job_id, stage, StageRunState.PAUSED.value, StageRunState.RUNNING.value
                    )
            elif state in _ACTIVE_STATES:
                if row["requested_action"] == "pause":
                    connection.execute("UPDATE jobs SET requested_action=NULL,updated_at=? WHERE job_id=?", (_now(), job_id))
                    self._emit(connection, emitted, job_id, EventType.JOB_STATE, {"state": state, "requested_action": None})
                    changed = True
                else:
                    changed = False
            else:
                raise ConflictError(f"Cannot resume a job in state {state}")
            return ControlResult(snapshot=self._snapshot(connection, job_id), changed=changed)

    def request_cancel(self, job_id: str) -> ControlResult:
        with self._tx() as (connection, emitted):
            row = self._job_row(connection, job_id)
            state = row["state"]
            if state == JobState.CANCELLED.value:
                return ControlResult(snapshot=self._snapshot(connection, job_id), changed=False)
            if state in {JobState.COMPLETED.value, JobState.FAILED.value}:
                raise ConflictError(f"Cannot cancel a job in state {state}")
            if state == JobState.CANCELLING.value:
                return ControlResult(snapshot=self._snapshot(connection, job_id), changed=False)
            latest_stage = None
            if row["stage"] is not None:
                latest_stage = connection.execute(
                    "SELECT attempt,state FROM stage_runs WHERE job_id=? AND stage=? ORDER BY attempt DESC LIMIT 1",
                    (job_id, row["stage"]),
                ).fetchone()
            stage_finished = latest_stage is not None and latest_stage["state"] in {
                StageRunState.COMPLETED.value,
                StageRunState.FAILED.value,
                StageRunState.SKIPPED.value,
            }
            if state == JobState.PAUSED.value and latest_stage is not None and latest_stage["state"] == StageRunState.PAUSED.value:
                # StageRunState has no cancelled variant. Preserve its checkpoint
                # while closing the paused run with an explicit cancellation error.
                connection.execute(
                    "UPDATE stage_runs SET state=?,finished_at=?,error_json=? WHERE job_id=? AND stage=? AND attempt=?",
                    (
                        StageRunState.FAILED.value,
                        _now(),
                        _json({
                            "code": "stage_cancelled",
                            "message": "Stage cancelled by user while paused.",
                            "retryable": False,
                            "details": {},
                        }),
                        job_id,
                        row["stage"],
                        latest_stage["attempt"],
                    ),
                )
                self._emit(
                    connection,
                    emitted,
                    job_id,
                    EventType.STAGE_CHANGED,
                    {
                        "stage_number": _STAGE_NUMBER[row["stage"]],
                        "stage": row["stage"],
                        "state": StageRunState.FAILED.value,
                        "reason": "cancelled_by_user",
                    },
                )
            if state in {JobState.QUEUED.value, JobState.PAUSED.value}:
                changed = self._transition_in_tx(connection, emitted, job_id, JobState.CANCELLED, reason="cancelled_by_user")
            elif stage_finished:
                # The worker is gone, so there is nobody who can finish a
                # cancellation request at a later scanner checkpoint.
                self._transition_in_tx(connection, emitted, job_id, JobState.CANCELLING, reason="cancel_requested")
                changed = self._transition_in_tx(connection, emitted, job_id, JobState.CANCELLED, reason="cancelled_by_user")
            else:
                changed = self._transition_in_tx(connection, emitted, job_id, JobState.CANCELLING, reason="cancel_requested")
            return ControlResult(snapshot=self._snapshot(connection, job_id), changed=changed)

    def acknowledge_pause(self, job_id: str) -> JobSnapshot:
        with self._tx() as (connection, emitted):
            row = self._job_row(connection, job_id)
            if row["state"] == JobState.PAUSED.value:
                return self._snapshot(connection, job_id)
            if row["state"] not in _ACTIVE_STATES or row["requested_action"] != "pause":
                raise ConflictError("No pending pause request for this active job")
            self._transition_in_tx(connection, emitted, job_id, JobState.PAUSED, reason="pause_boundary")
            if row["stage"]:
                self._set_live_stage_state(
                    connection,
                    emitted,
                    job_id,
                    row["stage"],
                    StageRunState.RUNNING.value,
                    StageRunState.PAUSED.value,
                )
            connection.execute("UPDATE jobs SET requested_action=NULL WHERE job_id=?", (job_id,))
            return self._snapshot(connection, job_id)

    def finish_cancel(self, job_id: str) -> JobSnapshot:
        with self._tx() as (connection, emitted):
            row = self._job_row(connection, job_id)
            if row["state"] == JobState.CANCELLED.value:
                return self._snapshot(connection, job_id)
            if row["state"] != JobState.CANCELLING.value:
                raise ConflictError("Job is not cancelling")
            self._transition_in_tx(connection, emitted, job_id, JobState.CANCELLED, reason="cancelled")
            return self._snapshot(connection, job_id)

    def fail_job(self, job_id: str, error: Any) -> JobSnapshot:
        if hasattr(error, "code") and hasattr(error, "message"):
            payload = {
                "code": error.code,
                "message": error.message,
                "retryable": bool(getattr(error, "retryable", False)),
                "details": dict(getattr(error, "details", {})),
            }
        elif isinstance(error, dict):
            payload = error
        else:
            payload = {"code": "job_failed", "message": str(error), "retryable": False, "details": {}}
        with self._tx() as (connection, emitted):
            self._transition_in_tx(connection, emitted, job_id, JobState.FAILED, reason="worker_failed", error=payload)
            return self._snapshot(connection, job_id)

    def complete_job(self, job_id: str) -> JobSnapshot:
        with self._tx() as (connection, emitted):
            self._transition_in_tx(connection, emitted, job_id, JobState.COMPLETED, reason="completed")
            return self._snapshot(connection, job_id)

    def set_resolved_media(self, job_id: str, media: ResolvedMedia | dict[str, Any] | None) -> JobSnapshot:
        data = media.model_dump(mode="json") if isinstance(media, BaseModel) else media
        if data is not None and not isinstance(data, dict):
            raise ValidationFailure("resolved_media must be an object or null", details={"field": "resolved_media"})
        if data is not None:
            for field in ("width", "height", "fps_num", "fps_den", "time_base_num", "time_base_den", "total_frames"):
                value = data.get(field)
                if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                    raise ValidationFailure("Resolved media dimensions and time-base values must be positive integers", details={"field": f"resolved_media.{field}"})
            for field in ("start_frame", "end_frame"):
                value = data.get(field)
                if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                    raise ValidationFailure("Resolved frame bounds must be non-negative integers", details={"field": f"resolved_media.{field}"})
            if data.get("start_frame") is not None and data.get("end_frame") is not None and data["start_frame"] > data["end_frame"]:
                raise ValidationFailure("Resolved frame range must be ordered", details={"field": "resolved_media"})
            if data.get("sha256") is not None and (
                not isinstance(data["sha256"], str) or not re.fullmatch(r"[0-9a-fA-F]{64}", data["sha256"])
            ):
                raise ValidationFailure("sha256 must contain 64 hexadecimal characters", details={"field": "resolved_media.sha256"})
            if data.get("sha256") is not None:
                data = dict(data)
                data["sha256"] = data["sha256"].lower()
            if data.get("start_frame") is not None and data.get("total_frames") is not None and data["start_frame"] >= data["total_frames"]:
                raise ValidationFailure("Resolved start_frame exceeds total_frames", details={"field": "resolved_media.start_frame"})
            if data.get("end_frame") is not None and data.get("total_frames") is not None and data["end_frame"] >= data["total_frames"]:
                raise ValidationFailure("Resolved end_frame exceeds total_frames", details={"field": "resolved_media.end_frame"})
        with self._tx() as (connection, emitted):
            job = self._job_row(connection, job_id)
            if data is not None and job["resolved_media_json"] is not None:
                previous = json.loads(job["resolved_media_json"])
                old_hash, new_hash = previous.get("sha256"), data.get("sha256")
                if old_hash and new_hash and old_hash.lower() != new_hash.lower():
                    checkpoint = connection.execute(
                        "SELECT 1 FROM stage_runs WHERE job_id=? AND checkpoint_json IS NOT NULL LIMIT 1", (job_id,)
                    ).fetchone()
                    if checkpoint:
                        raise ConflictError(
                            "Resolved source identity changed while durable checkpoints exist",
                            details={"field": "resolved_media.sha256", "current_sha256": old_hash},
                        )
            connection.execute("UPDATE jobs SET resolved_media_json=?,updated_at=? WHERE job_id=?", (_json(data) if data is not None else None, _now(), job_id))
            if data is not None:
                self._emit(connection, emitted, job_id, EventType.PROBE_COMPLETED, data)
            return self._snapshot(connection, job_id)

    def start_stage(self, job_id: str, stage: Stage | str, attempt: int) -> StageRunRecord:
        stage_value = _enum_value(Stage, stage, "stage")
        _validate_attempt(attempt)
        with self._tx() as (connection, emitted):
            row = self._job_row(connection, job_id)
            existing = connection.execute(
                "SELECT * FROM stage_runs WHERE job_id=? AND stage=? AND attempt=?", (job_id, stage_value, attempt)
            ).fetchone()
            if existing is not None:
                return self._stage_record(existing)
            expected_job_state = _STAGE_STATE.get(stage_value)
            if row["state"] != expected_job_state:
                raise ConflictError(f"Stage {stage_value} cannot start while job is {row['state']}")
            at = _now()
            connection.execute(
                "INSERT INTO stage_runs(job_id,stage,attempt,state,started_at) VALUES(?,?,?,?,?)",
                (job_id, stage_value, attempt, StageRunState.RUNNING.value, at),
            )
            self._emit(connection, emitted, job_id, EventType.STAGE_CHANGED, {"stage_number": _STAGE_NUMBER[stage_value], "stage": stage_value, "state": "running"})
            record = connection.execute("SELECT * FROM stage_runs WHERE job_id=? AND stage=? AND attempt=?", (job_id, stage_value, attempt)).fetchone()
            return self._stage_record(record)

    def _stage_record(self, row: sqlite3.Row) -> StageRunRecord:
        return _parse(
            StageRunRecord,
            {
                "job_id": row["job_id"], "stage": row["stage"], "attempt": row["attempt"], "state": row["state"],
                "started_at": row["started_at"], "finished_at": row["finished_at"],
                "checkpoint": json.loads(row["checkpoint_json"]) if row["checkpoint_json"] is not None else None,
                "error": json.loads(row["error_json"]) if row["error_json"] is not None else None,
            },
        )

    def checkpoint_stage(
        self,
        job_id: str,
        stage: Stage | str,
        attempt: int,
        checkpoint: dict[str, Any],
        *,
        emit_event: bool = True,
    ) -> StageRunRecord:
        stage_value = _enum_value(Stage, stage, "stage")
        _validate_attempt(attempt)
        if not isinstance(checkpoint, dict):
            raise ValidationFailure("checkpoint must be an object", details={"field": "checkpoint"})
        if type(emit_event) is not bool:
            raise ValidationFailure("emit_event must be a boolean", details={"field": "emit_event"})
        checkpoint_json = _json(checkpoint)
        with self._tx() as (connection, emitted):
            self._job_row(connection, job_id)
            row = connection.execute("SELECT * FROM stage_runs WHERE job_id=? AND stage=? AND attempt=?", (job_id, stage_value, attempt)).fetchone()
            if row is None:
                raise NotFoundError("Stage run not found")
            if row["checkpoint_json"] == checkpoint_json:
                return self._stage_record(row)
            if row["state"] not in {"running", "paused"}:
                raise ConflictError("Cannot checkpoint a finished stage run")
            connection.execute(
                "UPDATE stage_runs SET checkpoint_json=? WHERE job_id=? AND stage=? AND attempt=?",
                (checkpoint_json, job_id, stage_value, attempt),
            )
            snapshot_progress = _extract_snapshot_progress(stage_value, checkpoint)
            if snapshot_progress is not None:
                connection.execute(
                    "UPDATE jobs SET progress_json=?,updated_at=? WHERE job_id=?",
                    (_json(snapshot_progress), _now(), job_id),
                )
            if emit_event:
                self._emit(connection, emitted, job_id, EventType.STAGE_CHANGED, {"stage_number": _STAGE_NUMBER[stage_value], "stage": stage_value, "state": row["state"], "checkpoint_updated": True})
            updated = connection.execute("SELECT * FROM stage_runs WHERE job_id=? AND stage=? AND attempt=?", (job_id, stage_value, attempt)).fetchone()
            return self._stage_record(updated)

    def finish_stage(
        self,
        job_id: str,
        stage: Stage | str,
        attempt: int,
        state: StageRunState | str,
        checkpoint: dict[str, Any] | None = None,
        error: Any = None,
    ) -> StageRunRecord:
        stage_value = _enum_value(Stage, stage, "stage")
        state_value = _enum_value(StageRunState, state, "stage state")
        _validate_attempt(attempt)
        if state_value == StageRunState.RUNNING.value:
            raise ValidationFailure("finish_stage requires a terminal or paused state", details={"field": "state"})
        checkpoint_json = _json(checkpoint) if checkpoint is not None else None
        error_payload = self._error_dict(error) if error is not None else None
        with self._tx() as (connection, emitted):
            job_row = self._job_row(connection, job_id)
            row = connection.execute("SELECT * FROM stage_runs WHERE job_id=? AND stage=? AND attempt=?", (job_id, stage_value, attempt)).fetchone()
            if row is None:
                raise NotFoundError("Stage run not found")
            durable_checkpoint = checkpoint_json if checkpoint_json is not None else row["checkpoint_json"]
            if state_value == StageRunState.COMPLETED.value and durable_checkpoint is None:
                raise ConflictError("A stage cannot complete without a durable checkpoint")
            if state_value == StageRunState.SKIPPED.value:
                skip_checkpoint = json.loads(durable_checkpoint or "{}")
                if not skip_checkpoint.get("reason"):
                    raise ConflictError("A skipped stage requires a durable reason")
            if row["state"] == state_value:
                same_checkpoint = checkpoint_json is None or checkpoint_json == row["checkpoint_json"]
                same_error = error_payload is None or _json(error_payload) == row["error_json"]
                if same_checkpoint and same_error:
                    return self._stage_record(row)
                if row["state"] in {"completed", "failed", "skipped"}:
                    raise ConflictError("Finished stage run is immutable")
            elif row["state"] in {"completed", "failed", "skipped"}:
                raise ConflictError("Finished stage run is immutable")
            if state_value == StageRunState.COMPLETED.value and job_row["state"] != _STAGE_STATE.get(stage_value):
                raise ConflictError(f"Stage {stage_value} cannot complete while job is {job_row['state']}")
            finished_at = None if state_value == StageRunState.PAUSED.value else _now()
            connection.execute(
                "UPDATE stage_runs SET state=?,finished_at=?,checkpoint_json=?,error_json=? WHERE job_id=? AND stage=? AND attempt=?",
                (state_value, finished_at, durable_checkpoint, _json(error_payload) if error_payload is not None else None, job_id, stage_value, attempt),
            )
            snapshot_progress = _extract_snapshot_progress(stage_value, checkpoint)
            if snapshot_progress is not None:
                connection.execute(
                    "UPDATE jobs SET progress_json=?,updated_at=? WHERE job_id=?",
                    (_json(snapshot_progress), _now(), job_id),
                )
            payload: dict[str, Any] = {"stage_number": _STAGE_NUMBER[stage_value], "stage": stage_value, "state": state_value}
            if state_value == StageRunState.SKIPPED.value and checkpoint is not None:
                payload["reason"] = checkpoint.get("reason")
            self._emit(connection, emitted, job_id, EventType.STAGE_CHANGED, payload)
            updated = connection.execute("SELECT * FROM stage_runs WHERE job_id=? AND stage=? AND attempt=?", (job_id, stage_value, attempt)).fetchone()
            return self._stage_record(updated)

    def _error_dict(self, error: Any) -> dict[str, Any]:
        if hasattr(error, "code") and hasattr(error, "message"):
            return {"code": error.code, "message": error.message, "retryable": bool(getattr(error, "retryable", False)), "details": dict(getattr(error, "details", {}))}
        if isinstance(error, dict):
            return error
        return {"code": "stage_failed", "message": str(error), "retryable": False, "details": {}}

    def skip_stage(self, job_id: str, stage: Stage | str, attempt: int, reason: str) -> StageRunRecord:
        if not isinstance(reason, str) or not reason:
            raise ValidationFailure("reason is required", details={"field": "reason"})
        stage_value = _enum_value(Stage, stage, "stage")
        _validate_attempt(attempt)
        with self._tx() as (connection, emitted):
            self._job_row(connection, job_id)
            row = connection.execute("SELECT * FROM stage_runs WHERE job_id=? AND stage=? AND attempt=?", (job_id, stage_value, attempt)).fetchone()
            if row is None:
                at = _now()
                connection.execute("INSERT INTO stage_runs(job_id,stage,attempt,state,started_at,finished_at,checkpoint_json) VALUES(?,?,?,?,?,?,?)", (job_id, stage_value, attempt, "skipped", at, at, _json({"reason": reason})))
            else:
                if row["state"] == "skipped":
                    if row["checkpoint_json"] == _json({"reason": reason}):
                        return self._stage_record(row)
                    raise ConflictError("Finished stage run is immutable")
                self._check_stage_transition(row["state"], "skipped")
                connection.execute("UPDATE stage_runs SET state='skipped',finished_at=?,checkpoint_json=? WHERE job_id=? AND stage=? AND attempt=?", (_now(), _json({"reason": reason}), job_id, stage_value, attempt))
            self._emit(connection, emitted, job_id, EventType.STAGE_CHANGED, {"stage_number": _STAGE_NUMBER[stage_value], "stage": stage_value, "state": "skipped", "reason": reason})
            updated = connection.execute("SELECT * FROM stage_runs WHERE job_id=? AND stage=? AND attempt=?", (job_id, stage_value, attempt)).fetchone()
            return self._stage_record(updated)

    @staticmethod
    def _check_stage_transition(old: str, new: str) -> None:
        if old in {"completed", "failed", "skipped"} and old != new:
            raise ConflictError("Finished stage run is immutable")

    def latest_checkpoint(self, job_id: str, stage: Stage | str) -> dict[str, Any] | None:
        stage_value = _enum_value(Stage, stage, "stage")
        with self._lock:
            connection = self._require_connection()
            self._job_row(connection, job_id)
            row = connection.execute(
                "SELECT checkpoint_json FROM stage_runs WHERE job_id=? AND stage=? AND checkpoint_json IS NOT NULL ORDER BY attempt DESC LIMIT 1",
                (job_id, stage_value),
            ).fetchone()
            return json.loads(row[0]) if row else None

    def _source_from_media(self, job_row: sqlite3.Row) -> SourceMedia | None:
        raw = job_row["resolved_media_json"]
        if raw is None:
            return None
        data = json.loads(raw)
        required = {"sha256", "width", "height", "fps_num", "fps_den", "time_base_num", "time_base_den"}
        if not required.issubset(data):
            return None
        if "path" not in data:
            data["path"] = json.loads(job_row["request_json"])["input"]
        try:
            return _parse(SourceMedia, {key: data[key] for key in SourceMedia.model_fields})
        except ValidationError:
            return None

    def _span_record(self, row: sqlite3.Row) -> SpanRecord:
        stage2 = json.loads(row["stage2_result_json"]) if row["stage2_result_json"] else None
        payload = {
            "span_id": row["span_id"], "revision": row["revision"], "start_frame": row["start_frame"],
            "end_frame": row["end_frame"], "kind": row["kind"], "state": row["state"], "shot_id": row["shot_id"],
            "confidence": row["confidence"], "rois": json.loads(row["roi_json"]),
            "context_start_frame": row["context_start_frame"], "context_end_frame": row["context_end_frame"],
            "retry_count": row["retry_count"], "manual_rois": json.loads(row["manual_rois_json"]),
            "metrics": json.loads(row["metrics_json"]), "output_ref": row["output_ref"],
        }
        if stage2 is not None:
            payload["stage2_result"] = stage2
        return _parse(SpanRecord, payload)

    def _manifest(self, connection: sqlite3.Connection, job_id: str) -> SpanManifest:
        job = self._job_row(connection, job_id)
        rows = connection.execute("SELECT * FROM spans WHERE job_id=? ORDER BY start_frame,end_frame,span_id", (job_id,)).fetchall()
        return _parse(
            SpanManifest,
            {"manifest_version": 1, "job_id": job_id, "source": self._source_from_media(job), "revision": job["span_revision"], "spans": [self._span_record(row).model_dump(mode="json") for row in rows]},
        )

    def get_spans(self, job_id: str) -> SpanManifest:
        with self._lock:
            return self._manifest(self._require_connection(), job_id)

    def _validate_span_bounds(self, connection: sqlite3.Connection, job_id: str, span: SpanRecord) -> None:
        row = self._job_row(connection, job_id)
        if row["resolved_media_json"] is None:
            return
        data = json.loads(row["resolved_media_json"])
        min_frame = data.get("start_frame", 0)
        max_frame = data.get("end_frame")
        if max_frame is None and data.get("total_frames") is not None:
            max_frame = data["total_frames"] - 1
        if span.start_frame < min_frame:
            raise ValidationFailure("Span frame bounds precede resolved media", details={"field": "spans.frame_bounds"})
        if isinstance(max_frame, int) and max_frame >= 0:
            if span.start_frame < min_frame or span.end_frame > max_frame:
                raise ValidationFailure("Span frame bounds exceed resolved media", details={"field": "spans.frame_bounds"})
            for roi in span.rois:
                if not min_frame <= roi.frame <= max_frame:
                    raise ValidationFailure("ROI frame exceeds resolved media", details={"field": "spans.rois"})
        for roi in span.manual_rois:
            self._validate_manual_roi(roi, data.get("width"), data.get("height"), min_frame, max_frame)
        width, height = data.get("width"), data.get("height")
        if isinstance(width, int) and isinstance(height, int):
            for roi in span.rois:
                if roi.x1 > width or roi.y1 > height:
                    raise ValidationFailure("ROI exceeds source pixel bounds", details={"field": "spans.rois"})

    @staticmethod
    def _validate_manual_roi(roi: ManualRoi, width: int | None, height: int | None, min_frame: int, max_frame: int | None) -> None:
        if roi.start_frame < min_frame or (max_frame is not None and roi.end_frame > max_frame):
            raise ValidationFailure("Manual ROI frame bounds exceed resolved media", details={"field": "manual_rois"})
        shape = roi.shape
        if width is None or height is None:
            return
        if shape.kind == "rect":
            x0, y0, x1, y1 = shape.rect
            if x1 > width or y1 > height:
                raise ValidationFailure("Manual ROI exceeds source pixel bounds", details={"field": "manual_rois"})
        else:
            if any(x >= width or y >= height for x, y in shape.points):
                raise ValidationFailure("Manual ROI polygon exceeds source pixel bounds", details={"field": "manual_rois"})

    def _write_span(self, connection: sqlite3.Connection, job_id: str, span: SpanRecord, revision: int, *, insert_only: bool = False) -> None:
        self._validate_span_bounds(connection, job_id, span)
        stage2_result = span.stage2_result
        if span.kind.value == "clean_passthrough":
            stage2_result = {"state": "skipped", "reason": "clean_passthrough"}
        sql = """
            INSERT INTO spans(job_id,span_id,revision,start_frame,end_frame,kind,state,roi_json,metrics_json,retry_count,output_ref,shot_id,confidence,context_start_frame,context_end_frame,manual_rois_json,stage2_started,stage2_result_json)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """
        values = (
            job_id, span.span_id, revision, span.start_frame, span.end_frame, span.kind.value, span.state.value,
            _json([item.model_dump(mode="json") for item in span.rois]), _json(span.metrics), span.retry_count, span.output_ref,
            span.shot_id, span.confidence, span.context_start_frame, span.context_end_frame,
            _json([item.model_dump(mode="json") for item in span.manual_rois]), int(span.state == SpanState.RESTORING),
            _json(stage2_result) if stage2_result is not None else None,
        )
        if insert_only:
            connection.execute(sql, values)
        else:
            connection.execute(
                sql + " ON CONFLICT(job_id,span_id) DO UPDATE SET revision=excluded.revision,start_frame=excluded.start_frame,end_frame=excluded.end_frame,kind=excluded.kind,state=excluded.state,roi_json=excluded.roi_json,metrics_json=excluded.metrics_json,retry_count=excluded.retry_count,output_ref=excluded.output_ref,shot_id=excluded.shot_id,confidence=excluded.confidence,context_start_frame=excluded.context_start_frame,context_end_frame=excluded.context_end_frame,manual_rois_json=excluded.manual_rois_json,stage2_started=MAX(spans.stage2_started,excluded.stage2_started),stage2_result_json=COALESCE(excluded.stage2_result_json,spans.stage2_result_json)",
                values,
            )

    def replace_spans(self, job_id: str, spans: list[SpanRecord]) -> SpanManifest:
        parsed = [item if isinstance(item, SpanRecord) else _parse(SpanRecord, item) for item in spans]
        if len({span.span_id for span in parsed}) != len(parsed):
            raise ValidationFailure("span ids must be unique", details={"field": "spans"})
        with self._tx() as (connection, emitted):
            row = self._job_row(connection, job_id)
            active_restore = connection.execute(
                "SELECT 1 FROM stage_runs WHERE job_id=? AND stage='restore' AND state IN ('running','paused') LIMIT 1", (job_id,)
            ).fetchone()
            if active_restore:
                raise ConflictError("Span manifest cannot be replaced while Stage 2 is active")
            revision = row["span_revision"] + 1
            connection.execute("DELETE FROM spans WHERE job_id=?", (job_id,))
            connection.execute("UPDATE jobs SET span_revision=? WHERE job_id=?", (revision, job_id))
            for span in parsed:
                self._write_span(connection, job_id, span, revision, insert_only=True)
                self._emit(connection, emitted, job_id, EventType.SPAN_UPDATED, {"span_id": span.span_id, "start_frame": span.start_frame, "end_frame": span.end_frame, "kind": span.kind.value, "revision": revision, "roi_count": len(span.rois), "state": span.state.value})
            return self._manifest(connection, job_id)

    def upsert_span(self, job_id: str, span: SpanRecord) -> SpanManifest:
        parsed = span if isinstance(span, SpanRecord) else _parse(SpanRecord, span)
        with self._tx() as (connection, emitted):
            row = self._job_row(connection, job_id)
            existing = connection.execute("SELECT * FROM spans WHERE job_id=? AND span_id=?", (job_id, parsed.span_id)).fetchone()
            if existing is not None:
                geometry_changed = (
                    existing["start_frame"] != parsed.start_frame
                    or existing["end_frame"] != parsed.end_frame
                    or existing["kind"] != parsed.kind.value
                    or existing["roi_json"] != _json([item.model_dump(mode="json") for item in parsed.rois])
                    or existing["manual_rois_json"] != _json([item.model_dump(mode="json") for item in parsed.manual_rois])
                )
                if existing["stage2_started"] and geometry_changed:
                    raise ConflictError("Span cannot be edited after Stage 2 starts")
                if existing["state"] != parsed.state.value and parsed.state.value not in _SPAN_TRANSITIONS[existing["state"]]:
                    raise ConflictError(f"Invalid span state transition: {existing['state']} -> {parsed.state.value}")
            revision = row["span_revision"] + 1
            self._write_span(connection, job_id, parsed, revision)
            connection.execute("UPDATE jobs SET span_revision=? WHERE job_id=?", (revision, job_id))
            self._emit(connection, emitted, job_id, EventType.SPAN_UPDATED, {"span_id": parsed.span_id, "start_frame": parsed.start_frame, "end_frame": parsed.end_frame, "kind": parsed.kind.value, "revision": revision, "roi_count": len(parsed.rois), "state": parsed.state.value})
            return self._manifest(connection, job_id)

    def transition_span(
        self,
        job_id: str,
        span_id: str,
        state: SpanState | str,
        *,
        metrics: dict[str, Any] | None = None,
        output_ref: str | None = None,
    ) -> SpanRecord:
        target = _enum_value(SpanState, state, "span.state")
        with self._tx() as (connection, emitted):
            job = self._job_row(connection, job_id)
            row = connection.execute("SELECT * FROM spans WHERE job_id=? AND span_id=?", (job_id, span_id)).fetchone()
            if row is None:
                raise NotFoundError("Span not found")
            old = row["state"]
            if row["kind"] == "clean_passthrough" and target in {
                SpanState.RESTORING.value, SpanState.VERIFYING.value, SpanState.VERIFIED.value,
                SpanState.RETRY_PENDING.value, SpanState.FLAGGED.value,
            }:
                raise ConflictError("clean_passthrough spans cannot enter restoration or verification")
            if old == target and metrics is None and output_ref is None:
                return self._span_record(row)
            if target not in _SPAN_TRANSITIONS[old] and target != old:
                raise ConflictError(f"Invalid span state transition: {old} -> {target}", details={"from": old, "to": target})
            revision = job["span_revision"] + 1
            new_metrics = json.loads(row["metrics_json"])
            if metrics is not None:
                new_metrics = metrics
            connection.execute(
                "UPDATE spans SET state=?,revision=?,metrics_json=?,output_ref=COALESCE(?,output_ref),stage2_started=CASE WHEN ?='restoring' THEN 1 ELSE stage2_started END WHERE job_id=? AND span_id=?",
                (target, revision, _json(new_metrics), output_ref, target, job_id, span_id),
            )
            connection.execute("UPDATE jobs SET span_revision=? WHERE job_id=?", (revision, job_id))
            updated = connection.execute("SELECT * FROM spans WHERE job_id=? AND span_id=?", (job_id, span_id)).fetchone()
            self._emit(connection, emitted, job_id, EventType.SPAN_UPDATED, {"span_id": span_id, "start_frame": updated["start_frame"], "end_frame": updated["end_frame"], "kind": updated["kind"], "revision": revision, "roi_count": len(json.loads(updated["roi_json"])), "state": target})
            return self._span_record(updated)

    def record_verification(
        self,
        job_id: str,
        span_id: str,
        verdict: VerificationVerdict | str,
        metrics: dict[str, Any],
        attempt: int | None = None,
        max_retries: int | None = None,
    ) -> SpanRecord:
        verdict_value = _enum_value(VerificationVerdict, verdict, "verdict")
        if not isinstance(metrics, dict):
            raise ValidationFailure("metrics must be an object", details={"field": "metrics"})
        with self._tx() as (connection, emitted):
            job = self._job_row(connection, job_id)
            row = connection.execute("SELECT * FROM spans WHERE job_id=? AND span_id=?", (job_id, span_id)).fetchone()
            if row is None:
                raise NotFoundError("Span not found")
            current_retry = int(row["retry_count"])
            request_data = json.loads(job["request_json"])
            if max_retries is None:
                max_retries = int(request_data.get("settings", {}).get("verification", {}).get("max_retries", 2))
            if isinstance(max_retries, bool) or not isinstance(max_retries, int) or not 0 <= max_retries <= 2:
                raise ValidationFailure("max_retries must be between zero and two", details={"field": "max_retries"})
            if attempt is None:
                attempt = current_retry + 1
            if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
                raise ValidationFailure("attempt must be a positive integer", details={"field": "attempt"})
            if row["state"] != SpanState.VERIFYING.value:
                raise ConflictError("Span must be verifying to record verification")
            if verdict_value == VerificationVerdict.PASS.value:
                target, retry_count, retry = SpanState.VERIFIED.value, current_retry, False
            elif current_retry < max_retries:
                target, retry_count, retry = SpanState.RETRY_PENDING.value, current_retry + 1, True
            else:
                target, retry_count, retry = SpanState.FLAGGED.value, current_retry, False
            revision = job["span_revision"] + 1
            connection.execute(
                "UPDATE spans SET state=?,revision=?,metrics_json=?,retry_count=? WHERE job_id=? AND span_id=?",
                (target, revision, _json(metrics), retry_count, job_id, span_id),
            )
            connection.execute("UPDATE jobs SET span_revision=?,retry_count=retry_count+? WHERE job_id=?", (revision, int(retry), job_id))
            updated = connection.execute("SELECT * FROM spans WHERE job_id=? AND span_id=?", (job_id, span_id)).fetchone()
            self._emit(connection, emitted, job_id, EventType.VERIFICATION_RESULT, {"span_id": span_id, "attempt": attempt, "metrics": metrics, "verdict": verdict_value, "retry": retry})
            self._emit(connection, emitted, job_id, EventType.SPAN_UPDATED, {"span_id": span_id, "start_frame": updated["start_frame"], "end_frame": updated["end_frame"], "kind": updated["kind"], "revision": revision, "roi_count": len(json.loads(updated["roi_json"])), "state": target})
            return self._span_record(updated)

    def patch_span(self, job_id: str, span_id: str, patch: SpanPatch) -> SpanManifest:
        if not isinstance(patch, SpanPatch):
            patch = _parse(SpanPatch, patch)
        with self._tx() as (connection, emitted):
            job = self._job_row(connection, job_id)
            current_revision = int(job["span_revision"])
            if patch.expected_revision != current_revision:
                raise RevisionConflictError("Span manifest revision is stale", current_revision=current_revision)
            row = connection.execute("SELECT * FROM spans WHERE job_id=? AND span_id=?", (job_id, span_id)).fetchone()
            if row is None:
                raise NotFoundError("Span not found")
            if row["stage2_started"]:
                raise ConflictError("Span cannot be edited after Stage 2 starts")
            state = row["state"]
            if "enabled" in patch.model_fields_set and patch.enabled is not None:
                if patch.enabled:
                    if state == SpanState.DISABLED.value:
                        state = SpanState.DETECTED.value
                else:
                    if state not in {SpanState.DETECTED.value, SpanState.RETRY_PENDING.value, SpanState.FLAGGED.value}:
                        raise ConflictError("Span cannot be disabled after restoration starts")
                    state = SpanState.DISABLED.value
            manual_rois = json.loads(row["manual_rois_json"])
            if "manual_rois" in patch.model_fields_set:
                manual_rois = [item.model_dump(mode="json") for item in (patch.manual_rois or [])]
            resolved = json.loads(job["resolved_media_json"]) if job["resolved_media_json"] else {}
            width, height = resolved.get("width"), resolved.get("height")
            min_frame = resolved.get("start_frame", 0)
            max_frame = resolved.get("end_frame")
            if max_frame is None and resolved.get("total_frames") is not None:
                max_frame = resolved["total_frames"] - 1
            for value in manual_rois:
                item = _parse(ManualRoi, value)
                if item.start_frame < row["start_frame"] or item.end_frame > row["end_frame"]:
                    raise ValidationFailure("Manual ROI frame bounds must be inside its span", details={"field": "manual_rois"})
                self._validate_manual_roi(item, width if isinstance(width, int) else None, height if isinstance(height, int) else None, min_frame, max_frame)
            revision = current_revision + 1
            connection.execute(
                "UPDATE spans SET revision=?,state=?,manual_rois_json=? WHERE job_id=? AND span_id=?",
                (revision, state, _json(manual_rois), job_id, span_id),
            )
            connection.execute("UPDATE jobs SET span_revision=? WHERE job_id=?", (revision, job_id))
            updated = connection.execute("SELECT * FROM spans WHERE job_id=? AND span_id=?", (job_id, span_id)).fetchone()
            self._emit(connection, emitted, job_id, EventType.SPAN_UPDATED, {"span_id": span_id, "start_frame": updated["start_frame"], "end_frame": updated["end_frame"], "kind": updated["kind"], "revision": revision, "roi_count": len(json.loads(updated["roi_json"])), "state": state})
            return self._manifest(connection, job_id)

    def export_span_manifest(self, job_id: str, path: str | Path) -> Path:
        manifest = self.get_spans(job_id)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as handle:
                temp_name = handle.name
                handle.write(_json(manifest))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, target)
            temp_name = None
        finally:
            if temp_name is not None:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
        return target

    def append_event(self, job_id: str, event_type: EventType | str, data: dict[str, Any]) -> EventEnvelope:
        if not isinstance(data, dict):
            raise ValidationFailure("event data must be an object", details={"field": "data"})
        with self._tx() as (connection, emitted):
            return self._emit(connection, emitted, job_id, event_type, data)

    def events_after(self, job_id: str, after_seq: int, limit: int = 500) -> list[EventEnvelope]:
        if isinstance(after_seq, bool) or not isinstance(after_seq, int) or after_seq < 0:
            raise ValidationFailure("after_seq must be a non-negative integer", details={"field": "after_seq"})
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValidationFailure("limit must be a positive integer", details={"field": "limit"})
        with self._lock:
            connection = self._require_connection()
            self._job_row(connection, job_id)
            rows = connection.execute("SELECT * FROM events WHERE job_id=? AND seq>? ORDER BY seq LIMIT ?", (job_id, after_seq, limit)).fetchall()
            return [
                _parse(EventEnvelope, {"protocol_version": 1, "job_id": row["job_id"], "seq": row["seq"], "at": row["at"], "type": row["type"], "data": json.loads(row["payload_json"])})
                for row in rows
            ]

    def event_bounds(self, job_id: str) -> tuple[int, int]:
        """Return the oldest retained and newest assigned sequence numbers."""
        with self._lock:
            connection = self._require_connection()
            job = self._job_row(connection, job_id)
            oldest = connection.execute("SELECT MIN(seq) FROM events WHERE job_id=?", (job_id,)).fetchone()[0]
            newest = int(job["event_seq"])
            if oldest is None:
                # Fully pruned history starts after the newest event, so older cursors read as stale.
                return (newest + 1 if newest else 0, newest)
            return int(oldest), newest

    def prune_events(self, job_id: str, keep_last: int) -> None:
        if isinstance(keep_last, bool) or not isinstance(keep_last, int) or keep_last < 0:
            raise ValidationFailure("keep_last must be a non-negative integer", details={"field": "keep_last"})
        with self._tx() as (connection, emitted):
            self._job_row(connection, job_id)
            if keep_last == 0:
                connection.execute("DELETE FROM events WHERE job_id=?", (job_id,))
            else:
                connection.execute("DELETE FROM events WHERE job_id=? AND seq <= (SELECT MAX(seq)-? FROM events WHERE job_id=?)", (job_id, keep_last, job_id))

    def upsert_model_artifact(self, record: ModelArtifactRecord) -> ModelArtifactRecord:
        if not isinstance(record, ModelArtifactRecord):
            record = _parse(ModelArtifactRecord, record)
        data = record.model_dump(mode="json")
        with self._tx() as (connection, emitted):
            connection.execute(
                "INSERT INTO model_artifacts(model_id,artifact_path,expected_bytes,observed_bytes,sha256,license_id,verification_state,verified_at) VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(model_id,artifact_path) DO UPDATE SET expected_bytes=excluded.expected_bytes,observed_bytes=excluded.observed_bytes,sha256=excluded.sha256,license_id=excluded.license_id,verification_state=excluded.verification_state,verified_at=excluded.verified_at",
                (data["model_id"], data["artifact_path"], data["expected_bytes"], data["observed_bytes"], data["sha256"], data["license_id"], data["verification_state"], data["verified_at"]),
            )
        return record

    def list_model_artifacts(self, model_id: str | None = None) -> list[ModelArtifactRecord]:
        with self._lock:
            connection = self._require_connection()
            if model_id is None:
                rows = connection.execute("SELECT * FROM model_artifacts ORDER BY model_id,artifact_path").fetchall()
            else:
                rows = connection.execute("SELECT * FROM model_artifacts WHERE model_id=? ORDER BY artifact_path", (model_id,)).fetchall()
            return [
                _parse(ModelArtifactRecord, {key: row[key] for key in ModelArtifactRecord.model_fields}) for row in rows
            ]

    def upsert_settings_profile(self, profile_id: str, name: str, settings: dict[str, Any], *, profile_kind: str = "user", revision: int = 1) -> None:
        """Internal convenience for profile owners and store-level integration."""
        if not _valid_job_id(profile_id):
            raise ValidationFailure("profile_id must be a lowercase UUIDv4", details={"field": "profile_id"})
        if profile_kind not in {"system", "user"}:
            raise ValidationFailure("invalid profile_kind", details={"field": "profile_kind"})
        if not isinstance(settings, dict):
            raise ValidationFailure("settings must be an object", details={"field": "settings"})
        try:
            validated_settings = _parse(JobSettings, settings)
        except ValidationError as exc:
            raise ValidationFailure("Settings profile is invalid", details={"field": "settings"}) from exc
        settings_data = validated_settings.model_dump(mode="json", exclude_unset=True)
        at = _now()
        with self._tx() as (connection, emitted):
            connection.execute(
                "INSERT INTO settings_profiles(profile_id,name,profile_kind,revision,settings_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?) ON CONFLICT(profile_id) DO UPDATE SET name=excluded.name,profile_kind=excluded.profile_kind,revision=excluded.revision,settings_json=excluded.settings_json,updated_at=excluded.updated_at",
                (profile_id, name, profile_kind, revision, _json(settings_data), at, at),
            )

    def recover_interrupted(self) -> list[str]:
        with self._tx() as (connection, emitted):
            rows = connection.execute("SELECT job_id,state,stage FROM jobs WHERE state IN ('probing','scanning','restoring','verifying','assembling','cancelling') ORDER BY created_at,job_id").fetchall()
            affected: list[str] = []
            for row in rows:
                job_id, state, stage = row["job_id"], row["state"], row["stage"]
                if state == JobState.CANCELLING.value:
                    self._transition_in_tx(connection, emitted, job_id, JobState.CANCELLED, reason="core_restarted")
                else:
                    self._transition_in_tx(connection, emitted, job_id, JobState.PAUSED, reason="core_restarted")
                    if stage:
                        self._set_live_stage_state(
                            connection,
                            emitted,
                            job_id,
                            stage,
                            StageRunState.RUNNING.value,
                            StageRunState.PAUSED.value,
                        )
                affected.append(job_id)
            return affected
