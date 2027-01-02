"""Thread-safe SQLite persistence for Nirmal jobs, spans, and events."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
import threading
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path, PureWindowsPath
from types import TracebackType
from typing import Any, Self

from pydantic import BaseModel, ValidationError

from .errors import (
    ConflictError,
    NotFoundError,
    RevisionConflictError,
    ValidationFailure,
)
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
from .schema import SCHEMA_SQL, SCHEMA_VERSION, migrate_v1_to_v2, migrate_v2_to_v3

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
# API v2 executor-owned stages and the persisted job state each one runs under.
_V2_ACTIVE_STATES = frozenset({"probing", "scanning", "restoring", "verifying", "upscaling", "output_verifying", "assembling"})
_V2_STAGE_STATE = {
    "scan": "scanning",
    "restore": "restoring",
    "verify": "verifying",
    "upscale": "upscaling",
    "assemble": "assembling",
    "output_verify": "output_verifying",
}
# Persisted v2 event types (contracts/ipc_schema.json v2PersistedEventType) a v2
# executor may emit for live progress.
_V2_PROGRESS_EVENT_TYPES = frozenset({"job.state", "upscale.progress", "upscale.profile", "part.progress"})
_V2_REASON_CODE = re.compile(r"[a-z0-9_.-]{1,80}")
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
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _has_reparse_component(path: Path, *, stop: Path | None = None) -> bool:
    cursor = path
    while True:
        try:
            if os.path.lexists(cursor):
                metadata = os.lstat(cursor)
                if stat.S_ISLNK(metadata.st_mode) or bool(getattr(metadata, "st_file_attributes", 0) & 0x400):
                    return True
        except OSError:
            return True
        if cursor == stop or cursor.parent == cursor:
            return False
        cursor = cursor.parent


def _safe_relative_part_path(value: str) -> Path | None:
    if not isinstance(value, str) or not value or "\x00" in value:
        return None
    relative = Path(value)
    windows = PureWindowsPath(value)
    segments = re.split(r"[\\/]", value)
    if (
        not relative.parts
        or relative.drive
        or relative.root
        or relative.is_absolute()
        or windows.drive
        or windows.root
        or windows.is_absolute()
        or any(part in {"", ".."} for part in segments)
    ):
        return None
    return relative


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
        return getattr(value if isinstance(value, enum_type) else enum_type(value), "value")  # noqa: B009 — enum_type is dynamic.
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


def _segment_plan(probe: dict[str, Any] | None, settings: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(probe, dict):
        return []
    frame_count = probe.get("frame_count")
    duration = probe.get("duration_seconds")
    fps_num, fps_den = probe.get("fps_num"), probe.get("fps_den")
    if not isinstance(frame_count, int) or frame_count <= 0 or not isinstance(fps_num, int) or not isinstance(fps_den, int) or fps_num <= 0 or fps_den <= 0:
        return []
    enabled = settings.get("enabled", "auto")
    enabled = duration is not None and duration > 300 if enabled == "auto" else bool(enabled)
    if not enabled:
        spans = [(0, frame_count - 1)]
    else:
        target_seconds = int(settings.get("target_part_duration_seconds", 300))
        frames_per_part = max(1, round(target_seconds * fps_num / fps_den))
        spans = [(start, min(frame_count - 1, start + frames_per_part - 1)) for start in range(0, frame_count, frames_per_part)]
    return [
        {
            "part_index": index,
            "start_frame": start,
            "end_frame": end,
            "frame_count": end - start + 1,
            "state": "queued",
            "boundary_strategy": "fixed_duration",
            "hard_cut_snap_tolerance_seconds": int(settings.get("hard_cut_snap_tolerance_seconds", 30)),
        }
        for index, (start, end) in enumerate(spans)
    ]


def _verify_partial_media(path: Path, frame_count: int, first_pts: int, last_pts: int, time_base_num: int, time_base_den: int) -> bool:
    try:
        import av
    except ImportError:
        return False
    try:
        with av.open(path, mode="r") as media:
            if not media.streams.video:
                return False
            stream = media.streams.video[0]
            count = 0
            first = last = None
            for frame in media.decode(video=0):
                if count == 0:
                    first = frame.pts
                last = frame.pts
                count += 1
            return (
                count == frame_count
                and first == first_pts
                and last == last_pts
                and stream.time_base.numerator == time_base_num
                and stream.time_base.denominator == time_base_den
            )
    except (OSError, ValueError, av.error.FFmpegError):
        return False


class JobStore:
    """SQLite-backed job store with serialized writes and post-commit listeners."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._dispatch_lock = threading.Lock()
        self._v2_claim_lock = threading.Lock()
        self._v2_dispatch_claims: dict[str, dict[str, Any]] = {}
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
            if version == 0:
                connection.executescript(SCHEMA_SQL)
                version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version == 1:
                migrate_v1_to_v2(connection)
                version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version == 2:
                migrate_v2_to_v3(connection)
            self._initialized = True

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            self._closed = True

    def __enter__(self) -> Self:
        self.initialize()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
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
                    except Exception:  # noqa: BLE001, S112 — listener failures cannot undo a committed write.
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
        with self._tx() as (connection, _emitted):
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

    def _v2_emit(
        self,
        connection: sqlite3.Connection,
        batch_id: str,
        event_type: str,
        data: dict[str, Any],
        *,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        _check_secret_keys(data)
        row = connection.execute("SELECT COALESCE(MAX(batch_seq),0)+1 FROM v2_events WHERE batch_id=?", (batch_id,)).fetchone()
        batch_seq = int(row[0])
        job_seq: int | None = None
        if job_id is not None:
            current = connection.execute("SELECT event_seq FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if current is None:
                raise NotFoundError("Job not found")
            job_seq = int(current[0]) + 1
            connection.execute("UPDATE v2_jobs SET event_seq=?,updated_at=? WHERE job_id=?", (job_seq, _now(), job_id))
        at = _now()
        connection.execute(
            "INSERT INTO v2_events(batch_id,job_id,batch_seq,job_seq,at,type,payload_json) VALUES(?,?,?,?,?,?,?)",
            (batch_id, job_id, batch_seq, job_seq, at, event_type, _json(data)),
        )
        return {
            "protocol_version": 2,
            "batch_id": batch_id,
            "job_id": job_id,
            "seq": batch_seq,
            "job_seq": job_seq,
            "batch_seq": batch_seq,
            "at": at,
            "type": event_type,
            "data": data,
        }

    @staticmethod
    def _v2_counts(manifest: list[dict[str, Any]]) -> dict[str, int]:
        counts = {key: 0 for key in ("queued", "active", "completed", "failed", "stopped", "cancelled", "rejected", "skipped")}
        for item in manifest:
            state = str(item.get("state", "rejected"))
            if state == "paused":
                state = "queued"
            elif state in {"cancelling", "stopping"}:
                state = "active"
            key = state if state in counts else "failed"
            counts[key] += 1
        return counts

    @staticmethod
    def _v2_job_id(job_id: str) -> None:
        if not _valid_job_id(job_id):
            raise NotFoundError("Job not found")

    def create_v2_batch(
        self,
        batch_id: str,
        request_data: dict[str, Any],
        manifest: list[dict[str, Any]],
        *,
        excluded: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Persist a frozen API v2 manifest and all valid sibling jobs atomically."""
        self._v2_job_id(batch_id)
        at = _now()
        request = dict(request_data)
        sources = request.get("sources", [])
        output = request.get("output", {})
        upscale = request.get("upscale")
        restoration_settings = request.get("restoration_settings")
        subtitle = request.get("subtitle")
        convert = request.get("convert")
        segmentation = request.get("segmentation") or (upscale.get("segmentation") if isinstance(upscale, dict) else None) or {
            "enabled": "auto", "target_part_duration_seconds": 300, "hard_cut_snap_tolerance_seconds": 30, "keep_parts": True,
        }
        expansion = {"recursive": bool(request.get("recursive", False)), "excluded": list(excluded or [])}
        prepared_items = [dict(item) for item in manifest]
        frozen_manifest = [
            {key: item.get(key) for key in ("input", "size_bytes", "mtime_ns", "state", "job_id", "error", "reason")}
            for item in prepared_items
        ]
        counts = self._v2_counts(frozen_manifest)
        batch_state = "queued" if counts["queued"] > 0 else "no_work"
        with self._tx() as (connection, _emitted):
            batch_settings: dict[str, Any] = {
                "mode": request.get("mode"),
                "restoration_settings": restoration_settings,
                "upscale": upscale,
                "subtitle": subtitle,
                "segmentation": segmentation,
            }
            if convert is not None:
                batch_settings["convert"] = convert
            connection.execute(
                "INSERT INTO v2_batches(batch_id,created_at,settings_revision,settings_json,output_json,sources_json,expansion_json,manifest_json,counts_json,state) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (batch_id, at, 1, _json(batch_settings), _json(output), _json(sources), _json(expansion), _json(frozen_manifest), _json(counts), batch_state),
            )
            for ordinal, item in enumerate(prepared_items):
                job_id = item.get("job_id")
                if item.get("state") != "queued" or not isinstance(job_id, str):
                    continue
                self._v2_job_id(job_id)
                job_request = {
                    "mode": request.get("mode"),
                    "source": {"kind": "file", "path": item["input"]},
                    "restoration_settings": restoration_settings,
                    "upscale": upscale,
                    "subtitle": subtitle,
                    "segmentation": segmentation,
                    "output": output,
                    "input_identity": {"size_bytes": item.get("size_bytes"), "mtime_ns": item.get("mtime_ns")},
                    "probe": item.get("probe"),
                    "overwrite_existing": bool(item.get("overwrite_existing", False)),
                    # "generate" or "preserve_existing" for subtitle modes; None otherwise.
                    "subtitle_action": item.get("subtitle_action"),
                }
                if convert is not None:
                    job_request["convert"] = convert
                output_path = str(item["output_path"])
                plan = _segment_plan(item.get("probe"), segmentation)
                connection.execute(
                    "INSERT INTO v2_jobs(job_id,batch_id,item_ordinal,created_at,updated_at,state,stage,request_json,input_path,output_path,segment_plan_json) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (job_id, batch_id, ordinal, at, at, "queued", None, _json(job_request), str(item["input"]), output_path, _json(plan)),
                )
                mode = request.get("mode")
                if mode in {"upscale_only", "upscale_only_and_subtitle"}:
                    skipped = {"scan", "restore", "verify"}
                    skipped_reason = "standalone_upscale"
                elif mode == "subtitle_only":
                    # Subtitles read the original source; the mux input is that source.
                    skipped = {"scan", "restore", "verify", "upscale"}
                    skipped_reason = "standalone_subtitles"
                elif mode in {"convert_only", "convert_and_subtitle"}:
                    skipped = {"scan", "restore", "verify", "upscale"}
                    skipped_reason = "standalone_convert"
                elif mode in {"restore_only", "restore_only_and_subtitle"}:
                    skipped = {"upscale"}
                    skipped_reason = "restore_only"
                else:
                    skipped = set()
                    skipped_reason = None
                for stage in ("scan", "restore", "verify", "upscale", "assemble", "output_verify"):
                    is_skipped = stage in skipped
                    connection.execute("INSERT INTO v2_stage_runs(job_id,stage,attempt,state,created_at,finished_at,reason) VALUES(?,?,?,?,?,?,?)",
                        (job_id, stage, 1, "skipped" if is_skipped else "queued", at, at if is_skipped else None, skipped_reason if is_skipped else None))
            self._v2_emit(
                connection,
                batch_id,
                "batch.snapshot",
                {"batch_id": batch_id, "state": batch_state, "settings_revision": 1, "manifest": frozen_manifest, "counts": counts},
            )
            for item in frozen_manifest:
                self._v2_emit(
                    connection,
                    batch_id,
                    "batch.item",
                    {"batch_id": batch_id, "input": item["input"], "job_id": item.get("job_id"), "state": item["state"], "error": item.get("error")},
                    job_id=item.get("job_id") if item.get("state") == "queued" else None,
                )
        return self.get_v2_batch(batch_id)

    def get_v2_batch(self, batch_id: str) -> dict[str, Any]:
        self._v2_job_id(batch_id)
        with self._lock:
            connection = self._require_connection()
            row = connection.execute("SELECT * FROM v2_batches WHERE batch_id=?", (batch_id,)).fetchone()
            if row is None:
                raise NotFoundError("Batch not found")
            manifest = json.loads(row["manifest_json"])
            return {
                "batch_id": batch_id,
                "created_at": row["created_at"],
                "state": row["state"],
                "settings_revision": row["settings_revision"],
                "settings": json.loads(row["settings_json"]),
                "output": json.loads(row["output_json"]),
                "sources": json.loads(row["sources_json"]),
                "expansion": json.loads(row["expansion_json"]),
                "manifest": manifest,
                "counts": self._v2_counts(manifest),
                "event_cursor": int(connection.execute("SELECT COALESCE(MAX(batch_seq),0) FROM v2_events WHERE batch_id=?", (batch_id,)).fetchone()[0]),
            }

    def get_v2_job(self, job_id: str) -> dict[str, Any]:
        self._v2_job_id(job_id)
        with self._lock:
            connection = self._require_connection()
            row = connection.execute("SELECT * FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            stages = [dict(item) for item in connection.execute(
                "SELECT stage,attempt,state,created_at AS at,finished_at,reason,checkpoint_json,error_json FROM v2_stage_runs WHERE job_id=? ORDER BY rowid",
                (job_id,),
            ).fetchall()]
            for stage in stages:
                stage["checkpoint"] = json.loads(stage.pop("checkpoint_json")) if stage.get("checkpoint_json") else None
                stage["error"] = json.loads(stage.pop("error_json")) if stage.get("error_json") else None
            request = json.loads(row["request_json"])
            probe = request.get("probe") or {}
            upscale = request.get("upscale")
            mode = request.get("mode")
            if mode in {"restore_only", "restore_only_and_subtitle"}:
                target_geometry = {"width": probe.get("width"), "height": probe.get("height")} if probe else None
                selected_model = (request.get("restoration_settings") or {}).get("model_id")
            elif mode in {"subtitle_only", "convert_only", "convert_and_subtitle"}:
                # Output geometry equals the source; neither subtitles nor converter uses a registry model id.
                target_geometry = {"width": probe.get("width"), "height": probe.get("height")} if probe else None
                selected_model = None
            elif isinstance(upscale, dict):
                scale = upscale.get("scale", {})
                if scale.get("kind") == "target":
                    target_geometry = {"width": scale.get("width"), "height": scale.get("height")}
                elif scale.get("kind") == "factor" and probe.get("width") and probe.get("height"):
                    factor = float(scale["value"])
                    target_geometry = {"width": round(probe["width"] * factor), "height": round(probe["height"] * factor)}
                else:
                    target_geometry = None
                selected_model = upscale.get("model_id")
            else:
                target_geometry, selected_model = None, None
            parts = [self._part_dict(item) for item in connection.execute("SELECT * FROM job_parts WHERE job_id=? ORDER BY part_index", (job_id,)).fetchall()]
            return {
                "job_id": job_id,
                "batch_id": row["batch_id"],
                "item_ordinal": row["item_ordinal"],
                "state": row["state"],
                "stage": row["stage"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "request": request,
                "output_path": row["output_path"],
                "progress": json.loads(row["progress_json"]),
                "effective_engine_settings": {
                    "model_id": selected_model,
                    "revision": None,
                    "sha256": None,
                    "precision": None,
                    "device": None,
                    "target_geometry": target_geometry,
                },
                "outputs": [],
                "metrics": json.loads(row["metrics_json"]) if row["metrics_json"] else None,
                "error": json.loads(row["error_json"]) if row["error_json"] else None,
                "requested_action": row["requested_action"],
                "event_cursor": row["event_seq"],
                "stages": stages,
                "segment_plan": json.loads(row["segment_plan_json"]),
                "parts": parts,
                "ready_part_paths": [part["output_relpath"] for part in parts if part["state"] in {"ready", "partial_ready"}],
                "partial_output_path": row["partial_output_path"],
                "resume_eligible": bool(row["resume_eligible"]),
            }

    def v2_events_after(self, batch_id: str, after_seq: int, limit: int = 500) -> list[dict[str, Any]]:
        self._v2_job_id(batch_id)
        if isinstance(after_seq, bool) or not isinstance(after_seq, int) or after_seq < 0 or limit <= 0:
            raise ValidationFailure("Invalid event cursor", details={"field": "after_seq"})
        with self._lock:
            rows = self._require_connection().execute(
                "SELECT batch_id,job_id,batch_seq,job_seq,at,type,payload_json FROM v2_events WHERE batch_id=? AND batch_seq>? ORDER BY batch_seq LIMIT ?",
                (batch_id, after_seq, limit),
            ).fetchall()
            return [{
                "protocol_version": 2,
                "batch_id": row["batch_id"],
                "job_id": row["job_id"],
                "seq": row["batch_seq"],
                "job_seq": row["job_seq"],
                "batch_seq": row["batch_seq"],
                "at": row["at"],
                "type": row["type"],
                "data": json.loads(row["payload_json"]),
            } for row in rows]

    def v2_event_cursor(self, batch_id: str) -> int:
        self._v2_job_id(batch_id)
        with self._lock:
            connection = self._require_connection()
            if connection.execute("SELECT 1 FROM v2_batches WHERE batch_id=?", (batch_id,)).fetchone() is None:
                raise NotFoundError("Batch not found")
            row = connection.execute("SELECT COALESCE(MAX(batch_seq),0) FROM v2_events WHERE batch_id=?", (batch_id,)).fetchone()
            return int(row[0])

    def queued_v2_job_ids(self) -> list[str]:
        """Return durable API v2 jobs waiting for a processing dispatcher."""
        with self._lock:
            rows = self._require_connection().execute(
                "SELECT job_id FROM v2_jobs WHERE state='queued' ORDER BY created_at,job_id"
            ).fetchall()
            return [str(row[0]) for row in rows]

    def begin_v2_subtitle_execution(self, job_id: str) -> bool:
        """Start or resume the real standalone subtitle assembly operation."""
        with self._tx() as (connection, _emitted):
            row = connection.execute(
                "SELECT state,stage,requested_action,batch_id,request_json FROM v2_jobs WHERE job_id=?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            request = json.loads(row["request_json"])
            if request.get("mode") != "subtitle_only" or request.get("subtitle_action") != "generate":
                raise ConflictError("The production subtitle executor only accepts generated subtitle-only jobs")
            state = str(row["state"])
            if state == "assembling" and row["stage"] == "assemble":
                return True
            if state != "queued":
                return False

            stage = connection.execute(
                "SELECT state FROM v2_stage_runs WHERE job_id=? AND stage='assemble' AND attempt=1",
                (job_id,),
            ).fetchone()
            if stage is None or str(stage["state"]) not in {"queued", "paused", "running"}:
                raise ConflictError("The standalone subtitle assembly stage is not resumable")
            now = _now()
            connection.execute(
                "UPDATE v2_jobs SET state='assembling',stage='assemble',updated_at=? WHERE job_id=?",
                (now, job_id),
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='running',finished_at=NULL,reason=NULL,error_json=NULL "
                "WHERE job_id=? AND stage='assemble' AND attempt=1",
                (job_id,),
            )
            self._write_v2_manifest_item(connection, job_id, "active")
            self._v2_emit(
                connection,
                str(row["batch_id"]),
                "job.state",
                {"job_id": job_id, "state": "assembling", "stage": "assemble"},
                job_id=job_id,
            )
            return True

    def pause_v2_subtitle_execution(self, job_id: str) -> bool:
        """Persist a subtitle Pause at an inference or mux work boundary."""
        with self._tx() as (connection, _emitted):
            row = connection.execute(
                "SELECT state,stage,requested_action,batch_id FROM v2_jobs WHERE job_id=?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            if row["state"] != "assembling" or row["stage"] != "assemble" or row["requested_action"] != "pause":
                return False
            now = _now()
            connection.execute(
                "UPDATE v2_jobs SET state='paused',paused_from_state='assembling',requested_action=NULL,updated_at=? "
                "WHERE job_id=?",
                (now, job_id),
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='paused',reason='paused_at_work_boundary' "
                "WHERE job_id=? AND stage='assemble' AND attempt=1 AND state='running'",
                (job_id,),
            )
            self._write_v2_manifest_item(connection, job_id, "paused")
            self._v2_emit(
                connection,
                str(row["batch_id"]),
                "job.state",
                {"job_id": job_id, "state": "paused", "stage": "assemble", "reason": "paused_at_work_boundary"},
                job_id=job_id,
            )
            return True

    def commit_v2_subtitle_output(
        self,
        job_id: str,
        *,
        verification: dict[str, Any],
        publish: Callable[[], None],
    ) -> str:
        """Atomically accept an already verified subtitle mux candidate and publish it.

        The final same-volume link/replace runs inside the store transaction. A
        concurrent Stop therefore either wins before publication or sees the
        completed job after publication; it cannot leave a stopped job with an
        output that the executor never committed.
        """
        if not isinstance(verification, dict) or not callable(publish):
            raise ValidationFailure("Subtitle output verification is malformed")
        checkpoint = _json(verification)
        with self._tx() as (connection, _emitted):
            row = connection.execute(
                "SELECT state,stage,requested_action,batch_id,request_json,output_path FROM v2_jobs WHERE job_id=?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            if row["state"] in {"stopping", "cancelling", "stopped", "cancelled"}:
                return "stopped"
            if row["state"] != "assembling" or row["stage"] != "assemble":
                return str(row["state"])
            if row["requested_action"] == "pause":
                return "pause"
            if row["requested_action"] in {"stop", "cancel"}:
                return "stopped"
            request = json.loads(row["request_json"])
            if request.get("mode") != "subtitle_only" or request.get("subtitle_action") != "generate":
                raise ConflictError("The production subtitle executor only accepts generated subtitle-only jobs")
            try:
                verified_path = Path(str(verification.get("output_path"))).resolve(strict=False)
                durable_path = Path(str(row["output_path"])).resolve(strict=False)
            except (OSError, RuntimeError, ValueError):
                raise ValidationFailure("Subtitle output verification path is invalid") from None
            if verified_path != durable_path or verification.get("generated_subtitle_codec") not in {"mov_text", "subrip"}:
                raise ValidationFailure("Subtitle output verification does not match the durable job")
            assembly = connection.execute(
                "SELECT state FROM v2_stage_runs WHERE job_id=? AND stage='assemble' AND attempt=1",
                (job_id,),
            ).fetchone()
            output_verify = connection.execute(
                "SELECT state FROM v2_stage_runs WHERE job_id=? AND stage='output_verify' AND attempt=1",
                (job_id,),
            ).fetchone()
            if assembly is None or assembly["state"] != "running" or output_verify is None:
                raise ConflictError("Subtitle output stages are not ready to commit")

            # This is intentionally the final filesystem action inside the short
            # transaction. The expensive generation and ffmpeg work already ran.
            publish()
            now = _now()
            connection.execute(
                "UPDATE v2_stage_runs SET state='completed',finished_at=?,checkpoint_json=?,reason=NULL,error_json=NULL "
                "WHERE job_id=? AND stage='assemble' AND attempt=1",
                (now, checkpoint, job_id),
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='completed',finished_at=?,checkpoint_json=?,reason=NULL,error_json=NULL "
                "WHERE job_id=? AND stage='output_verify' AND attempt=1",
                (now, checkpoint, job_id),
            )
            connection.execute(
                "UPDATE v2_jobs SET state='completed',stage=NULL,requested_action=NULL,paused_from_state=NULL,"
                "resume_eligible=0,updated_at=? WHERE job_id=?",
                (now, job_id),
            )
            self._write_v2_manifest_item(connection, job_id, "completed")
            batch_id = str(row["batch_id"])
            self._refresh_v2_batch_state(connection, batch_id)
            self._v2_emit(
                connection,
                batch_id,
                "output_verification.result",
                {"job_id": job_id, "verdict": "pass", **verification},
                job_id=job_id,
            )
            self._v2_emit(
                connection,
                batch_id,
                "job.state",
                {"job_id": job_id, "state": "completed", "stage": None},
                job_id=job_id,
            )
            batch = connection.execute("SELECT state,manifest_json FROM v2_batches WHERE batch_id=?", (batch_id,)).fetchone()
            self._v2_emit(
                connection,
                batch_id,
                "batch.snapshot",
                {"batch_id": batch_id, "state": batch["state"], "manifest": json.loads(batch["manifest_json"]), "counts": self._v2_counts(json.loads(batch["manifest_json"]))},
            )
            return "completed"

    def fail_v2_subtitle_execution(self, job_id: str, reason_code: str) -> dict[str, Any]:
        """Persist failure from a real subtitle engine or mux operation."""
        if not isinstance(reason_code, str) or not re.fullmatch(r"[a-z0-9_.-]{1,80}", reason_code):
            reason_code = "subtitle_execution_failed"
        error = {"code": reason_code, "message": "The standalone subtitle operation failed."}
        with self._tx() as (connection, _emitted):
            row = connection.execute("SELECT state,batch_id FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            if row["state"] != "assembling":
                return self.get_v2_job(job_id)
            now = _now()
            connection.execute(
                "UPDATE v2_stage_runs SET state='failed',finished_at=?,reason=?,error_json=? "
                "WHERE job_id=? AND stage='assemble' AND attempt=1 AND state IN ('queued','running','paused')",
                (now, reason_code, _json(error), job_id),
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='skipped',finished_at=?,reason='assembly_failed' "
                "WHERE job_id=? AND stage='output_verify' AND attempt=1 AND state='queued'",
                (now, job_id),
            )
            connection.execute(
                "UPDATE v2_jobs SET state='failed',stage=NULL,requested_action=NULL,error_json=?,updated_at=? WHERE job_id=?",
                (_json(error), now, job_id),
            )
            self._write_v2_manifest_item(connection, job_id, "failed", error)
            batch_id = str(row["batch_id"])
            self._refresh_v2_batch_state(connection, batch_id)
            self._v2_emit(
                connection,
                batch_id,
                "job.state",
                {"job_id": job_id, "state": "failed", "reason": reason_code, "error": error},
                job_id=job_id,
            )
        return self.get_v2_job(job_id)

    # ------------------------------------------------------------------
    # Generic API v2 executor lifecycle (video and combined modes)
    # ------------------------------------------------------------------

    def begin_v2_stage(self, job_id: str, stage: str) -> bool:
        """Enter or resume one executor-owned v2 stage at a work boundary.

        Returns ``False`` without changing anything when the job is not owned
        by a running executor (stopping, paused, terminal) or a control request
        is pending, so the executor can honor it before starting new work.
        """
        if stage not in _V2_STAGE_STATE:
            raise ValidationFailure("Unknown v2 stage", details={"field": "stage"})
        self._v2_job_id(job_id)
        target = _V2_STAGE_STATE[stage]
        with self._tx() as (connection, _emitted):
            row = connection.execute(
                "SELECT state,stage,requested_action,batch_id FROM v2_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            state = str(row["state"])
            if state != "queued" and state not in _V2_ACTIVE_STATES:
                return False
            if row["requested_action"] in {"pause", "stop", "cancel"}:
                return False
            run = connection.execute(
                "SELECT state FROM v2_stage_runs WHERE job_id=? AND stage=? AND attempt=1", (job_id, stage)
            ).fetchone()
            if run is None:
                raise ConflictError("The v2 stage run is missing")
            run_state = str(run["state"])
            if run_state in {"skipped", "failed"}:
                raise ConflictError(f"The v2 {stage} stage is {run_state} for this job")
            if state == target and row["stage"] == stage and run_state in {"running", "completed"}:
                return True
            now = _now()
            connection.execute(
                "UPDATE v2_jobs SET state=?,stage=?,paused_from_state=NULL,updated_at=? WHERE job_id=?",
                (target, stage, now, job_id),
            )
            if run_state != "completed":
                connection.execute(
                    "UPDATE v2_stage_runs SET state='running',finished_at=NULL,reason=NULL,error_json=NULL "
                    "WHERE job_id=? AND stage=? AND attempt=1",
                    (job_id, stage),
                )
            if state == "queued":
                self._write_v2_manifest_item(connection, job_id, "active")
            self._v2_emit(
                connection,
                str(row["batch_id"]),
                "job.state",
                {"job_id": job_id, "state": target, "stage": stage},
                job_id=job_id,
            )
            return True

    def pause_v2_execution(self, job_id: str) -> bool:
        """Persist a requested Pause at an executor work boundary (any v2 stage)."""
        self._v2_job_id(job_id)
        with self._tx() as (connection, _emitted):
            row = connection.execute(
                "SELECT state,stage,requested_action,batch_id FROM v2_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            state = str(row["state"])
            if row["requested_action"] != "pause" or (state != "queued" and state not in _V2_ACTIVE_STATES):
                return False
            now = _now()
            connection.execute(
                "UPDATE v2_jobs SET state='paused',paused_from_state=?,requested_action=NULL,updated_at=? WHERE job_id=?",
                (state, now, job_id),
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='paused',reason='paused_at_work_boundary' WHERE job_id=? AND state='running'",
                (job_id,),
            )
            self._write_v2_manifest_item(connection, job_id, "paused")
            self._v2_emit(
                connection,
                str(row["batch_id"]),
                "job.state",
                {"job_id": job_id, "state": "paused", "stage": row["stage"], "reason": "paused_at_work_boundary"},
                job_id=job_id,
            )
            return True

    def record_v2_progress(
        self,
        job_id: str,
        *,
        stage: str,
        progress: dict[str, Any],
        telemetry: dict[str, Any] | None = None,
        event_type: str = "job.state",
    ) -> bool:
        """Persist the latest measured progress and emit one live v2 event.

        Values come from the executor's real counters; the store only rejects
        malformed payloads. Progress after the job left an executor-owned state
        is ignored so a late sample cannot resurrect a stopped job's display.
        """
        if stage not in _V2_STAGE_STATE:
            raise ValidationFailure("Unknown v2 stage", details={"field": "stage"})
        if event_type not in _V2_PROGRESS_EVENT_TYPES:
            raise ValidationFailure("Unsupported v2 progress event type", details={"field": "event_type"})
        if not isinstance(progress, dict) or (telemetry is not None and not isinstance(telemetry, dict)):
            raise ValidationFailure("Progress payload is malformed")
        _check_secret_keys(progress, "progress")
        self._v2_job_id(job_id)
        with self._tx() as (connection, _emitted):
            row = connection.execute("SELECT state,batch_id FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            state = str(row["state"])
            if state not in _V2_ACTIVE_STATES and state != "stopping":
                return False
            snapshot = {"stage": stage, **progress}
            if telemetry is not None:
                snapshot["telemetry"] = telemetry
            connection.execute(
                "UPDATE v2_jobs SET progress_json=?,updated_at=? WHERE job_id=?",
                (_json(snapshot), _now(), job_id),
            )
            data: dict[str, Any] = {"job_id": job_id, **progress}
            if event_type == "job.state":
                data = {"job_id": job_id, "state": state, "stage": stage, "progress": progress}
            if telemetry is not None:
                data["telemetry"] = telemetry
            self._v2_emit(connection, str(row["batch_id"]), event_type, data, job_id=job_id)
            return True

    def complete_v2_stage(
        self,
        job_id: str,
        stage: str,
        checkpoint: dict[str, Any] | None = None,
    ) -> bool:
        """Mark one executor-owned v2 stage completed with its verified evidence."""
        if stage not in _V2_STAGE_STATE:
            raise ValidationFailure("Unknown v2 stage", details={"field": "stage"})
        if checkpoint is not None and not isinstance(checkpoint, dict):
            raise ValidationFailure("Stage checkpoint is malformed")
        self._v2_job_id(job_id)
        with self._tx() as (connection, _emitted):
            row = connection.execute("SELECT state FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            if str(row["state"]) not in _V2_ACTIVE_STATES:
                return False
            connection.execute(
                "UPDATE v2_stage_runs SET state='completed',finished_at=?,checkpoint_json=?,reason=NULL,error_json=NULL "
                "WHERE job_id=? AND stage=? AND attempt=1 AND state IN ('queued','running','paused')",
                (_now(), _json(checkpoint) if checkpoint is not None else None, job_id, stage),
            )
            return True

    def commit_v2_output(
        self,
        job_id: str,
        *,
        verification: dict[str, Any],
        publish: Callable[[], None],
        metrics: dict[str, Any] | None = None,
    ) -> str:
        """Atomically accept a verified v2 output candidate and publish it.

        Generic over every executor mode. As with subtitle-only output, the
        same-volume publication runs inside the store transaction so a racing
        Stop either wins before publication or observes a completed job.
        """
        if not isinstance(verification, dict) or not callable(publish):
            raise ValidationFailure("Output verification is malformed")
        if verification.get("verdict") != "pass":
            raise ValidationFailure("Only a passing output verification can be committed")
        _check_secret_keys(verification, "verification")
        checkpoint = _json(verification)
        self._v2_job_id(job_id)
        with self._tx() as (connection, _emitted):
            row = connection.execute(
                "SELECT state,stage,requested_action,batch_id,output_path FROM v2_jobs WHERE job_id=?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            if row["state"] in {"stopping", "cancelling", "stopped", "cancelled"}:
                return "stopped"
            if row["state"] != "output_verifying" or row["stage"] != "output_verify":
                return str(row["state"])
            if row["requested_action"] == "pause":
                return "pause"
            if row["requested_action"] in {"stop", "cancel"}:
                return "stopped"
            try:
                verified_path = Path(str(verification.get("output_path"))).resolve(strict=False)
                durable_path = Path(str(row["output_path"])).resolve(strict=False)
            except (OSError, RuntimeError, ValueError):
                raise ValidationFailure("Output verification path is invalid") from None
            if verified_path != durable_path:
                raise ValidationFailure("Output verification does not match the durable job")
            output_verify = connection.execute(
                "SELECT state FROM v2_stage_runs WHERE job_id=? AND stage='output_verify' AND attempt=1",
                (job_id,),
            ).fetchone()
            if output_verify is None or output_verify["state"] != "running":
                raise ConflictError("Output verification stage is not ready to commit")

            publish()
            now = _now()
            connection.execute(
                "UPDATE v2_stage_runs SET state='completed',finished_at=?,checkpoint_json=?,reason=NULL,error_json=NULL "
                "WHERE job_id=? AND stage='output_verify' AND attempt=1",
                (now, checkpoint, job_id),
            )
            connection.execute(
                "UPDATE v2_jobs SET state='completed',stage=NULL,requested_action=NULL,paused_from_state=NULL,"
                "resume_eligible=0,metrics_json=?,updated_at=? WHERE job_id=?",
                (_json(metrics) if metrics is not None else None, now, job_id),
            )
            self._write_v2_manifest_item(connection, job_id, "completed")
            batch_id = str(row["batch_id"])
            self._refresh_v2_batch_state(connection, batch_id)
            self._v2_emit(
                connection,
                batch_id,
                "output_verification.result",
                {"job_id": job_id, **verification},
                job_id=job_id,
            )
            self._v2_emit(
                connection,
                batch_id,
                "job.state",
                {"job_id": job_id, "state": "completed", "stage": None},
                job_id=job_id,
            )
            batch = connection.execute("SELECT state,manifest_json FROM v2_batches WHERE batch_id=?", (batch_id,)).fetchone()
            manifest = json.loads(batch["manifest_json"])
            self._v2_emit(
                connection,
                batch_id,
                "batch.snapshot",
                {"batch_id": batch_id, "state": batch["state"], "manifest": manifest, "counts": self._v2_counts(manifest)},
            )
            return "completed"

    def fail_v2_execution(
        self,
        job_id: str,
        reason_code: str,
        *,
        stage: str | None = None,
        message: str | None = None,
        remediation: str | None = None,
        recoverable: bool = False,
    ) -> dict[str, Any]:
        """Persist a typed, non-crashing failure from a real v2 stage operation."""
        if not isinstance(reason_code, str) or not _V2_REASON_CODE.fullmatch(reason_code):
            reason_code = "v2_execution_failed"
        if stage is not None and stage not in _V2_STAGE_STATE:
            stage = None
        error = {
            "code": reason_code,
            "message": message or "The v2 processing operation failed.",
            "stage": stage,
            "recoverable": bool(recoverable),
            "remediation": remediation,
            "trace_id": str(uuid.uuid4()),
        }
        self._v2_job_id(job_id)
        with self._tx() as (connection, _emitted):
            row = connection.execute("SELECT state,stage,batch_id,requested_action FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            state = str(row["state"])
            if state != "queued" and state not in _V2_ACTIVE_STATES:
                return self.get_v2_job(job_id)
            if row["requested_action"] in {"stop", "cancel"}:
                # A stage exception racing with a durable Stop/Cancel must not
                # replace the user's terminal control with FAILED.
                return self.get_v2_job(job_id)
            failed_stage = stage or (str(row["stage"]) if row["stage"] else None)
            now = _now()
            if failed_stage is not None:
                connection.execute(
                    "UPDATE v2_stage_runs SET state='failed',finished_at=?,reason=?,error_json=? "
                    "WHERE job_id=? AND stage=? AND attempt=1 AND state IN ('queued','running','paused')",
                    (now, reason_code, _json(error), job_id, failed_stage),
                )
            connection.execute(
                "UPDATE v2_stage_runs SET state='failed',finished_at=?,reason=?,error_json=? "
                "WHERE job_id=? AND attempt=1 AND state IN ('running','paused')",
                (now, reason_code, _json(error), job_id),
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='skipped',finished_at=?,reason='upstream_failed' "
                "WHERE job_id=? AND attempt=1 AND state='queued'",
                (now, job_id),
            )
            connection.execute(
                "UPDATE v2_jobs SET state='failed',stage=NULL,requested_action=NULL,paused_from_state=NULL,"
                "resume_eligible=0,error_json=?,updated_at=? WHERE job_id=?",
                (_json(error), now, job_id),
            )
            self._write_v2_manifest_item(connection, job_id, "failed", error)
            batch_id = str(row["batch_id"])
            self._refresh_v2_batch_state(connection, batch_id)
            self._v2_emit(
                connection,
                batch_id,
                "job.state",
                {"job_id": job_id, "state": "failed", "stage": failed_stage, "reason": reason_code, "error": error},
                job_id=job_id,
            )
        return self.get_v2_job(job_id)

    def _refresh_v2_batch_state(self, connection: sqlite3.Connection, batch_id: str) -> tuple[str, dict[str, int]]:
        row = connection.execute("SELECT manifest_json FROM v2_batches WHERE batch_id=?", (batch_id,)).fetchone()
        if row is None:
            raise NotFoundError("Batch not found")
        manifest = json.loads(row["manifest_json"])
        counts = self._v2_counts(manifest)
        state = "queued"
        if any(item.get("state") == "stopping" for item in manifest):
            state = "stopping"
        elif counts["queued"] == 0 and counts["active"] == 0:
            if counts["completed"]:
                state = "completed"
            elif counts["failed"]:
                state = "failed"
            elif counts["cancelled"]:
                state = "cancelled"
            elif counts["stopped"]:
                state = "stopped"
            else:
                state = "no_work"
        connection.execute(
            "UPDATE v2_batches SET state=?,counts_json=? WHERE batch_id=?",
            (state, _json(counts), batch_id),
        )
        return state, counts

    def claim_v2_dispatch(
        self,
        job_id: str,
        token: object,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any] | None:
        """Atomically claim a queued v2 job for dispatch before handing it to an executor.

        Lock order is always ``_lock`` then ``_v2_claim_lock``. Stop/pause/cancel
        inspect the same claim record inside their store transactions, so a job
        cannot transition to ``stopped`` and still enter ``executor.submit``.
        """
        self._v2_job_id(job_id)
        with self._tx() as (connection, _emitted):
            row = connection.execute("SELECT state FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            if str(row["state"]) != "queued":
                return None
            with self._v2_claim_lock:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                if job_id in self._v2_dispatch_claims:
                    return None
                self._v2_dispatch_claims[job_id] = {
                    "token": token,
                    "phase": "claimed",
                    "stop_requested": False,
                    "stop_notified": False,
                }
            return self.get_v2_job(job_id)

    def begin_v2_dispatch_handoff(self, job_id: str, token: object) -> bool:
        """Move a matching claim from ``claimed`` to ``handing_off`` without I/O.

        Returns ``False`` if a concurrent stop, pause, cancel, or release already
        invalidated the claim before ``executor.submit`` was entered.
        """
        with self._v2_claim_lock:
            claim = self._v2_dispatch_claims.get(job_id)
            if claim is not None and claim["token"] is token and claim["phase"] == "claimed":
                claim["phase"] = "handing_off"
                return True
            return False

    def finish_v2_dispatch_handoff(self, job_id: str, token: object) -> bool:
        """Mark a handed-off claim active and report whether stop needs notification."""
        with self._v2_claim_lock:
            claim = self._v2_dispatch_claims.get(job_id)
            if claim is None or claim["token"] is not token:
                return False
            if claim["phase"] == "handing_off":
                claim["phase"] = "active"
            if claim["stop_requested"] and not claim["stop_notified"]:
                claim["stop_notified"] = True
                return True
            return False

    def mark_v2_stop_notified(self, job_id: str, token: object) -> bool:
        """Claim the one Stop notification for an executor-accepted claim.

        During ``handing_off`` the executor has not accepted ownership yet. In
        that phase the dispatcher must leave the notification pending so
        ``finish_v2_dispatch_handoff`` can forward it after ``submit`` returns.
        """
        with self._v2_claim_lock:
            claim = self._v2_dispatch_claims.get(job_id)
            if (
                claim is not None
                and claim["token"] is token
                and claim["phase"] == "active"
                and claim["stop_requested"]
                and not claim["stop_notified"]
            ):
                claim["stop_notified"] = True
                return True
            return False

    def retry_v2_stop_notification(self, job_id: str, token: object) -> None:
        """Allow another Stop delivery after the executor call failed or cancelled."""
        with self._v2_claim_lock:
            claim = self._v2_dispatch_claims.get(job_id)
            if claim is not None and claim["token"] is token and claim["phase"] == "active" and claim["stop_requested"]:
                claim["stop_notified"] = False

    def release_v2_dispatch_claim(self, job_id: str, token: object) -> bool:
        """Release only the matching claim token; returns whether stop was requested."""
        with self._v2_claim_lock:
            claim = self._v2_dispatch_claims.get(job_id)
            if claim is not None and claim["token"] is token:
                stop_requested = bool(claim["stop_requested"])
                del self._v2_dispatch_claims[job_id]
                return stop_requested
            return False

    def recover_interrupted_v2(self) -> list[str]:
        """Move v2 work left by a stopped process to durable safe states.

        In-flight stages pause at their persisted checkpoint boundary. A pending
        Stop completes without publishing an unverified partial output, and a
        pending Cancel becomes terminal. Queued work remains queued for a real
        dispatcher to claim after startup.
        """
        with self._lock:
            rows = self._require_connection().execute(
                "SELECT job_id,state,batch_id FROM v2_jobs "
                "WHERE state IN ('probing','scanning','restoring','verifying','upscaling','output_verifying','assembling','stopping','cancelling') "
                "ORDER BY created_at,job_id"
            ).fetchall()
        if not rows:
            return []

        stopping_ids = [str(row["job_id"]) for row in rows if row["state"] == "stopping"]
        cancelled_ids = [str(row["job_id"]) for row in rows if row["state"] == "cancelling"]
        active_rows = [row for row in rows if row["state"] not in {"stopping", "cancelling"}]
        recovered = [*stopping_ids, *cancelled_ids]

        for job_id in stopping_ids:
            self.complete_v2_stop(job_id)

        with self._tx() as (connection, _emitted):
            for row in active_rows:
                job_id = str(row["job_id"])
                state = str(row["state"])
                connection.execute(
                    "UPDATE job_parts SET state='failed',failure_details_json=?,updated_at=? "
                    "WHERE job_id=? AND state IN ('queued','processing','finalizing')",
                    (_json({"code": "interrupted_after_restart", "message": "The part did not reach verified atomic publication before restart."}), _now(), job_id),
                )
                connection.execute(
                    "UPDATE v2_jobs SET state='paused',paused_from_state=?,requested_action=NULL,updated_at=? WHERE job_id=?",
                    (state, _now(), job_id),
                )
                connection.execute(
                    "UPDATE v2_stage_runs SET state='paused' WHERE job_id=? AND state='running'",
                    (job_id,),
                )
                self._write_v2_manifest_item(connection, job_id, "paused")
                self._v2_emit(
                    connection,
                    str(row["batch_id"]),
                    "job.state",
                    {"job_id": job_id, "state": "paused", "reason": "core_restarted"},
                    job_id=job_id,
                )
                recovered.append(job_id)

            for job_id in cancelled_ids:
                row = connection.execute("SELECT batch_id FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
                if row is None:
                    continue
                connection.execute(
                    "UPDATE job_parts SET state='failed',failure_details_json=?,updated_at=? "
                    "WHERE job_id=? AND state IN ('queued','processing','finalizing')",
                    (_json({"code": "cancelled_after_restart", "message": "The part did not reach verified atomic publication."}), _now(), job_id),
                )
                connection.execute(
                    "UPDATE v2_stage_runs SET state='failed',reason='core_restarted' WHERE job_id=? AND state='running'",
                    (job_id,),
                )
                connection.execute(
                    "UPDATE v2_jobs SET state='cancelled',stage=NULL,requested_action=NULL,updated_at=? WHERE job_id=?",
                    (_now(), job_id),
                )
                self._write_v2_manifest_item(connection, job_id, "cancelled")
                self._v2_emit(
                    connection,
                    str(row["batch_id"]),
                    "job.state",
                    {"job_id": job_id, "state": "cancelled", "reason": "core_restarted"},
                    job_id=job_id,
                )

            affected_batches = {str(row["batch_id"]) for row in rows}
            for batch_id in affected_batches:
                active = connection.execute(
                    "SELECT 1 FROM v2_jobs WHERE batch_id=? AND state IN ('probing','scanning','restoring','verifying','upscaling','output_verifying','assembling','stopping') LIMIT 1",
                    (batch_id,),
                ).fetchone()
                if active is None:
                    paused = connection.execute(
                        "SELECT 1 FROM v2_jobs WHERE batch_id=? AND state='paused' LIMIT 1", (batch_id,)
                    ).fetchone()
                    queued = connection.execute(
                        "SELECT 1 FROM v2_jobs WHERE batch_id=? AND state='queued' LIMIT 1", (batch_id,)
                    ).fetchone()
                    batch_state = "paused" if paused is not None else "queued" if queued is not None else "stopped"
                    connection.execute("UPDATE v2_batches SET state=? WHERE batch_id=?", (batch_state, batch_id))

        return recovered

    def _write_v2_manifest_item(self, connection: sqlite3.Connection, job_id: str, state: str, error: dict[str, Any] | None = None) -> None:
        row = connection.execute("SELECT batch_id FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise NotFoundError("Job not found")
        batch_id = str(row["batch_id"])
        batch = connection.execute("SELECT manifest_json FROM v2_batches WHERE batch_id=?", (batch_id,)).fetchone()
        manifest = json.loads(batch["manifest_json"])
        for item in manifest:
            if item.get("job_id") == job_id:
                item["state"] = state
                if error is not None:
                    item["error"] = error
                break
        connection.execute("UPDATE v2_batches SET manifest_json=?,counts_json=? WHERE batch_id=?", (_json(manifest), _json(self._v2_counts(manifest)), batch_id))

    def fail_v2_submission(self, job_id: str) -> dict[str, Any]:
        """Atomically fail a queued job the executor rejected during handoff."""
        error = {
            "code": "worker_submission_failed",
            "message": "The processing worker could not accept this job.",
        }
        with self._tx() as (connection, _emitted):
            row = connection.execute("SELECT batch_id,state FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            if row["state"] == "queued":
                batch_id = str(row["batch_id"])
                connection.execute(
                    "UPDATE v2_jobs SET state='failed',stage=NULL,requested_action=NULL,error_json=?,updated_at=? WHERE job_id=?",
                    (_json(error), _now(), job_id),
                )
                connection.execute(
                    "UPDATE v2_stage_runs SET state='failed',error_json=?,finished_at=? WHERE job_id=? AND state='queued'",
                    (_json(error), _now(), job_id),
                )
                self._write_v2_manifest_item(connection, job_id, "failed", error)
                self._v2_emit(
                    connection,
                    batch_id,
                    "job.state",
                    {"job_id": job_id, "state": "failed", "reason": "worker_submission_failed", "error": error},
                    job_id=job_id,
                )
                batch_state, counts = self._refresh_v2_batch_state(connection, batch_id)
                batch = connection.execute("SELECT manifest_json FROM v2_batches WHERE batch_id=?", (batch_id,)).fetchone()
                manifest = json.loads(batch["manifest_json"])
                self._v2_emit(
                    connection,
                    batch_id,
                    "batch.snapshot",
                    {"batch_id": batch_id, "state": batch_state, "manifest": manifest, "counts": counts},
                )
        return self.get_v2_job(job_id)

    def control_v2_job(self, job_id: str, action: str) -> dict[str, Any]:
        if action == "cancel":
            raise ConflictError("V2 jobs use non-destructive Stop; cancellation is not supported")
        if action not in {"pause", "resume", "cancel"}:
            raise ValidationFailure("Invalid job action", details={"field": "action"})
        with self._tx() as (connection, _emitted):
            row = connection.execute("SELECT * FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            state = str(row["state"])
            changed = False
            now = _now()
            if action == "pause":
                if state == "paused":
                    pass
                elif state == "queued":
                    handoff_active = False
                    with self._v2_claim_lock:
                        claim = self._v2_dispatch_claims.get(job_id)
                        if claim is not None and claim["phase"] in {"handing_off", "active"}:
                            handoff_active = True
                        elif claim is not None:
                            del self._v2_dispatch_claims[job_id]
                    if handoff_active:
                        if row["requested_action"] != "pause":
                            connection.execute("UPDATE v2_jobs SET requested_action='pause',updated_at=? WHERE job_id=?", (now, job_id))
                            changed = True
                    else:
                        connection.execute(
                            "UPDATE v2_jobs SET state='paused',paused_from_state='queued',updated_at=? WHERE job_id=?",
                            (now, job_id),
                        )
                        self._write_v2_manifest_item(connection, job_id, "paused")
                        changed = True
                elif state in {"probing", "scanning", "restoring", "verifying", "upscaling", "output_verifying", "assembling"}:
                    if row["requested_action"] != "pause":
                        connection.execute("UPDATE v2_jobs SET requested_action='pause',updated_at=? WHERE job_id=?", (now, job_id))
                        changed = True
                else:
                    raise ConflictError(f"Cannot pause a job in state {state}")
            elif action == "resume":
                if state == "queued":
                    # Resume is idempotent once the job is ready to dispatch.
                    pass
                elif state == "paused":
                    # Recovered active work has no live owner after a restart.
                    # Resume it as queued so a dispatcher always reclaims it.
                    connection.execute("UPDATE v2_jobs SET state='queued',stage=NULL,requested_action=NULL,paused_from_state=NULL,updated_at=? WHERE job_id=?", (now, job_id))
                    connection.execute("UPDATE v2_stage_runs SET state='queued',reason=NULL WHERE job_id=? AND state IN ('paused','running')", (job_id,))
                    self._write_v2_manifest_item(connection, job_id, "queued")
                    changed = True
                elif state in {"probing", "scanning", "restoring", "verifying", "upscaling", "output_verifying", "assembling"} and row["requested_action"] == "pause":
                    connection.execute("UPDATE v2_jobs SET requested_action=NULL,updated_at=? WHERE job_id=?", (now, job_id))
                    changed = True
                elif state == "stopped" and bool(row["resume_eligible"]):
                    connection.execute("UPDATE v2_jobs SET state='queued',stage=NULL,requested_action=NULL,paused_from_state=NULL,updated_at=? WHERE job_id=?", (now, job_id))
                    connection.execute("UPDATE v2_stage_runs SET state='queued',reason=NULL WHERE job_id=? AND state IN ('paused','running')", (job_id,))
                    self._write_v2_manifest_item(connection, job_id, "queued")
                    changed = True
                elif state not in {"probing", "scanning", "restoring", "verifying", "upscaling", "output_verifying", "assembling"}:
                    raise ConflictError(f"Cannot resume a job in state {state}")
            elif state == "cancelled":
                pass
            elif state in {"completed", "failed"}:
                raise ConflictError(f"Cannot cancel a job in state {state}")
            elif state in {"queued", "paused"}:
                handoff_active = False
                if state == "queued":
                    with self._v2_claim_lock:
                        claim = self._v2_dispatch_claims.get(job_id)
                        if claim is not None and claim["phase"] in {"handing_off", "active"}:
                            claim["stop_requested"] = True
                            handoff_active = True
                        elif claim is not None:
                            del self._v2_dispatch_claims[job_id]
                if handoff_active:
                    connection.execute("UPDATE v2_jobs SET state='cancelling',requested_action='cancel',updated_at=? WHERE job_id=?", (now, job_id))
                    changed = True
                else:
                    connection.execute("UPDATE v2_jobs SET state='cancelled',stage=NULL,paused_from_state=NULL,requested_action=NULL,updated_at=? WHERE job_id=?", (now, job_id))
                    self._write_v2_manifest_item(connection, job_id, "cancelled")
                    changed = True
            elif state in {"probing", "scanning", "restoring", "verifying", "upscaling", "output_verifying", "assembling"}:
                if row["requested_action"] != "cancel":
                    with self._v2_claim_lock:
                        claim = self._v2_dispatch_claims.get(job_id)
                        if claim is not None:
                            claim["stop_requested"] = True
                    connection.execute("UPDATE v2_jobs SET state='cancelling',requested_action='cancel',updated_at=? WHERE job_id=?", (now, job_id))
                    changed = True
            elif state == "cancelling":
                pass
            else:
                raise ConflictError(f"Cannot cancel a job in state {state}")
            batch_row = connection.execute("SELECT batch_id FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if changed:
                batch_id = str(batch_row["batch_id"])
                new_state = connection.execute("SELECT state FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()[0]
                self._v2_emit(connection, batch_id, "job.state", {"job_id": job_id, "state": new_state, "action": action}, job_id=job_id)
                if action == "resume":
                    parent_batch = connection.execute("SELECT state,manifest_json FROM v2_batches WHERE batch_id=?", (batch_id,)).fetchone()
                    if parent_batch is not None and str(parent_batch["state"]) in {"paused", "stopped", "failed"}:
                        draining = connection.execute(
                            "SELECT 1 FROM v2_jobs WHERE batch_id=? AND state IN ('stopping','cancelling') LIMIT 1",
                            (batch_id,),
                        ).fetchone()
                        if draining is None:
                            manifest = json.loads(parent_batch["manifest_json"])
                            counts = self._v2_counts(manifest)
                            connection.execute("UPDATE v2_batches SET state='queued',counts_json=? WHERE batch_id=?", (_json(counts), batch_id))
                            self._v2_emit(connection, batch_id, "batch.snapshot", {"batch_id": batch_id, "state": "queued", "action": action, "manifest": manifest, "counts": counts})
        return {"changed": changed, "snapshot": self.get_v2_job(job_id)}

    def control_v2_batch(self, batch_id: str, action: str) -> dict[str, Any]:
        if action not in {"pause", "resume", "stop", "cancel"}:
            raise ValidationFailure("Invalid batch action", details={"field": "action"})
        if action == "cancel":
            action = "stop"
        self._v2_job_id(batch_id)
        changed = False
        stop_without_owner: list[str] = []
        with self._tx() as (connection, _emitted):
            batch_row = connection.execute("SELECT state FROM v2_batches WHERE batch_id=?", (batch_id,)).fetchone()
            if batch_row is None:
                raise NotFoundError("Batch not found")
            if str(batch_row["state"]) == "no_work":
                is_no_work = True
            else:
                is_no_work = False
                rows = connection.execute("SELECT * FROM v2_jobs WHERE batch_id=? ORDER BY item_ordinal", (batch_id,)).fetchall()
            if not is_no_work:
                now = _now()
                for row in rows:
                    job_id, state = str(row["job_id"]), str(row["state"])
                    if action == "pause":
                        if state == "queued":
                            handoff_active = False
                            with self._v2_claim_lock:
                                claim = self._v2_dispatch_claims.get(job_id)
                                if claim is not None and claim["phase"] in {"handing_off", "active"}:
                                    handoff_active = True
                                elif claim is not None:
                                    del self._v2_dispatch_claims[job_id]
                            if handoff_active:
                                if row["requested_action"] != "pause":
                                    connection.execute("UPDATE v2_jobs SET requested_action='pause',updated_at=? WHERE job_id=?", (now, job_id))
                                    changed = True
                            else:
                                connection.execute("UPDATE v2_jobs SET state='paused',paused_from_state='queued',updated_at=? WHERE job_id=?", (now, job_id))
                                self._write_v2_manifest_item(connection, job_id, "paused")
                                changed = True
                        elif state in {"probing", "scanning", "restoring", "verifying", "upscaling", "output_verifying", "assembling"} and row["requested_action"] != "pause":
                            connection.execute("UPDATE v2_jobs SET requested_action='pause',updated_at=? WHERE job_id=?", (now, job_id))
                            changed = True
                    elif action == "resume":
                        if state == "paused":
                            connection.execute("UPDATE v2_jobs SET state='queued',stage=NULL,paused_from_state=NULL,requested_action=NULL,updated_at=? WHERE job_id=?", (now, job_id))
                            connection.execute("UPDATE v2_stage_runs SET state='queued',reason=NULL WHERE job_id=? AND state IN ('paused','running')", (job_id,))
                            self._write_v2_manifest_item(connection, job_id, "queued")
                            changed = True
                        elif state == "stopped" and bool(row["resume_eligible"]):
                            connection.execute("UPDATE v2_jobs SET state='queued',stage=NULL,paused_from_state=NULL,requested_action=NULL,updated_at=? WHERE job_id=?", (now, job_id))
                            connection.execute("UPDATE v2_stage_runs SET state='queued',reason=NULL WHERE job_id=? AND state IN ('paused','running')", (job_id,))
                            self._write_v2_manifest_item(connection, job_id, "queued")
                            changed = True
                        elif state in {"probing", "scanning", "restoring", "verifying", "upscaling", "output_verifying", "assembling"} and row["requested_action"] == "pause":
                            connection.execute("UPDATE v2_jobs SET requested_action=NULL,updated_at=? WHERE job_id=?", (now, job_id))
                            changed = True
                    elif action == "stop":
                        if state in {"queued", "paused"}:
                            handoff_active = False
                            with self._v2_claim_lock:
                                claim = self._v2_dispatch_claims.get(job_id)
                                if claim is not None and claim["phase"] in {"handing_off", "active"}:
                                    claim["stop_requested"] = True
                                    handoff_active = True
                                elif claim is not None:
                                    del self._v2_dispatch_claims[job_id]
                            if handoff_active or state == "paused":
                                connection.execute("UPDATE v2_jobs SET state='stopping',requested_action='stop',updated_at=? WHERE job_id=?", (now, job_id))
                                self._v2_emit(connection, batch_id, "job.stopping", {"job_id": job_id, "state": "stopping", "draining": False, "last_committed_frame": None, "last_committed_pts": None}, job_id=job_id)
                                if state == "paused" and not handoff_active:
                                    stop_without_owner.append(job_id)
                                changed = True
                            else:
                                connection.execute("UPDATE v2_jobs SET state='stopped',stage=NULL,paused_from_state=NULL,requested_action=NULL,resume_eligible=0,updated_at=? WHERE job_id=?", (now, job_id))
                                connection.execute("UPDATE v2_stage_runs SET state='failed',reason='stopped_before_checkpoint',finished_at=? WHERE job_id=? AND state IN ('running','paused')", (now, job_id))
                                self._write_v2_manifest_item(connection, job_id, "stopped")
                                self._v2_emit(connection, batch_id, "job.stopped", {"job_id": job_id, "state": "stopped", "completed_percent": 0, "ready_part_ids": [], "partial_ready_part_ids": [], "partial_output_path": None, "resume_eligible": False, "assembly_error": None}, job_id=job_id)
                                changed = True
                        elif state in {"completed", "failed", "cancelled", "stopped", "stopping"}:
                            pass
                        else:
                            with self._v2_claim_lock:
                                claim = self._v2_dispatch_claims.get(job_id)
                                if claim is not None:
                                    claim["stop_requested"] = True
                            connection.execute("UPDATE v2_jobs SET state='stopping',requested_action='stop',updated_at=? WHERE job_id=?", (now, job_id))
                            self._v2_emit(connection, batch_id, "job.stopping", {"job_id": job_id, "state": "stopping", "draining": state != "paused", "last_committed_frame": None, "last_committed_pts": None}, job_id=job_id)
                            changed = True
                if changed:
                    if action == "stop":
                        pending = connection.execute("SELECT 1 FROM v2_jobs WHERE batch_id=? AND state IN ('stopping','probing','scanning','restoring','verifying','upscaling','output_verifying','assembling') LIMIT 1", (batch_id,)).fetchone()
                        batch_state = "stopping" if pending is not None else "stopped"
                    else:
                        batch_state = "paused" if action == "pause" else "queued"
                    connection.execute("UPDATE v2_batches SET state=? WHERE batch_id=?", (batch_state, batch_id))
                    batch = connection.execute("SELECT manifest_json FROM v2_batches WHERE batch_id=?", (batch_id,)).fetchone()
                    manifest = json.loads(batch["manifest_json"])
                    counts = self._v2_counts(manifest)
                    connection.execute("UPDATE v2_batches SET counts_json=? WHERE batch_id=?", (_json(counts), batch_id))
                    self._v2_emit(connection, batch_id, "batch.snapshot", {"batch_id": batch_id, "state": batch_state, "action": action, "manifest": manifest, "counts": counts})
        for job_id in stop_without_owner:
            self.complete_v2_stop(job_id)
        return {"changed": changed, "snapshot": self.get_v2_batch(batch_id)}

    def create_job_part(
        self,
        job_id: str,
        part_index: int,
        start_frame: int,
        end_frame: int,
        first_pts: int,
        last_pts: int,
        time_base_num: int,
        time_base_den: int,
        engine_context_start: int,
        engine_context_end: int,
        output_relpath: str,
        *,
        part_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist a queued inclusive frame range for a v1 or v2 job."""
        if not _valid_job_id(job_id):
            raise NotFoundError("Job not found")
        numeric = (part_index, start_frame, end_frame, time_base_num, time_base_den, engine_context_start, engine_context_end)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in numeric):
            raise ValidationFailure("Part frame and time-base fields must be integers")
        if part_index < 0 or start_frame < 0 or end_frame < start_frame or time_base_num <= 0 or time_base_den <= 0:
            raise ValidationFailure("Part frame range or time base is invalid")
        if engine_context_start < 0 or engine_context_start > start_frame or engine_context_end < end_frame:
            raise ValidationFailure("Engine context must contain the assigned inclusive frame range")
        if _safe_relative_part_path(output_relpath) is None:
            raise ValidationFailure("output_relpath is required", details={"field": "output_relpath"})
        selected_id = part_id or str(uuid.uuid4())
        if not _valid_job_id(selected_id):
            raise ValidationFailure("part_id must be a lowercase UUIDv4 string", details={"field": "part_id"})
        at = _now()
        with self._tx() as (connection, _emitted):
            v2_job = connection.execute("SELECT state,request_json FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if v2_job is None and connection.execute("SELECT 1 FROM jobs WHERE job_id=?", (job_id,)).fetchone() is None:
                raise NotFoundError("Job not found")
            if v2_job is not None:
                state = str(v2_job["state"])
                if state in {"stopping", "stopped", "cancelling", "cancelled", "completed", "failed"}:
                    raise ConflictError(f"Cannot create a part for a job in state {state}")
                existing = connection.execute(
                    "SELECT * FROM job_parts WHERE job_id=? AND part_index=?", (job_id, part_index)
                ).fetchone()
                if existing is not None:
                    failure = json.loads(existing["failure_details_json"] or "{}")
                    retryable_interruption = (
                        existing["state"] == "failed"
                        and isinstance(failure, dict)
                        and failure.get("code") in {"interrupted_after_restart", "stopped_before_part_commit"}
                    )
                    same_range = all(
                        existing[key] == value
                        for key, value in (
                            ("start_frame", start_frame),
                            ("end_frame", end_frame),
                            ("first_pts", first_pts),
                            ("last_pts", last_pts),
                            ("time_base_num", time_base_num),
                            ("time_base_den", time_base_den),
                            ("engine_context_start", engine_context_start),
                            ("engine_context_end", engine_context_end),
                            ("output_relpath", output_relpath),
                        )
                    )
                    if not retryable_interruption or not same_range:
                        raise ConflictError("A part already exists for this job and part index")
                    if part_id is not None and part_id != existing["part_id"]:
                        raise ConflictError("An interrupted part must be retried with its existing part_id")
                    selected_id = str(existing["part_id"])
                    self._remove_stale_interrupted_part_artifact(
                        job_id,
                        json.loads(v2_job["request_json"]),
                        existing,
                    )
                    connection.execute(
                        "UPDATE job_parts SET state='queued',sha256=NULL,frame_count=NULL,verification_result_json=NULL,"
                        "failure_details_json=NULL,updated_at=? WHERE part_id=?",
                        (at, selected_id),
                    )
                    return self._part_dict(connection.execute("SELECT * FROM job_parts WHERE part_id=?", (selected_id,)).fetchone())
            connection.execute(
                "INSERT INTO job_parts(part_id,job_id,part_index,start_frame,end_frame,first_pts,last_pts,time_base_num,time_base_den,engine_context_start,engine_context_end,output_relpath,state,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (selected_id, job_id, part_index, start_frame, end_frame, first_pts, last_pts, time_base_num, time_base_den,
                 engine_context_start, engine_context_end, output_relpath, "queued", at, at),
            )
        return self.get_job_part(selected_id)

    @staticmethod
    def _remove_stale_interrupted_part_artifact(
        job_id: str,
        request: dict[str, Any],
        part: sqlite3.Row,
    ) -> None:
        """Remove only an uncommitted retry artifact inside this job's managed part directory."""
        output_settings = request.get("output") or {}
        root_text = output_settings.get("temp_root") or output_settings.get("output_root")
        relative = _safe_relative_part_path(str(part["output_relpath"]))
        managed_prefix = Path(".nirmal-parts") / job_id
        if (
            not isinstance(root_text, str)
            or not root_text
            or relative is None
            or relative.parts[: len(managed_prefix.parts)] != managed_prefix.parts
        ):
            return

        raw_root = Path(root_text)
        if _has_reparse_component(raw_root):
            raise ValidationFailure("The interrupted part root cannot contain symlinks or reparse points")
        root = raw_root.resolve(strict=False)
        lexical_destination = root / relative
        try:
            lexical_destination.relative_to(root)
        except ValueError:
            raise ValidationFailure("The interrupted part artifact path could not be checked safely") from None
        current = root
        destination: Path | None = None
        for index, component in enumerate(relative.parts):
            current = current / component
            if index == len(relative.parts) - 1:
                destination = current
            try:
                if not os.path.lexists(current):
                    continue
                metadata = os.lstat(current)
            except OSError as exc:
                raise ValidationFailure("The interrupted part artifact path could not be checked safely") from exc
            if stat.S_ISLNK(metadata.st_mode) or bool(getattr(metadata, "st_file_attributes", 0) & 0x400):
                raise ValidationFailure("Interrupted part artifacts cannot be symlinks or reparse points")
            if current == destination and not stat.S_ISREG(metadata.st_mode):
                raise ConflictError("The interrupted part artifact path is not a regular file")
        if destination is not None and destination.exists():
            destination.unlink()

    def get_job_part(self, part_id: str) -> dict[str, Any]:
        self._v2_job_id(part_id)
        with self._lock:
            row = self._require_connection().execute("SELECT * FROM job_parts WHERE part_id=?", (part_id,)).fetchone()
            if row is None:
                raise NotFoundError("Part not found")
            return self._part_dict(row)

    @staticmethod
    def _part_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "part_id": row["part_id"],
            "job_id": row["job_id"],
            "part_index": row["part_index"],
            "start_frame": row["start_frame"],
            "end_frame": row["end_frame"],
            "first_pts": row["first_pts"],
            "last_pts": row["last_pts"],
            "time_base_num": row["time_base_num"],
            "time_base_den": row["time_base_den"],
            "engine_context_start": row["engine_context_start"],
            "engine_context_end": row["engine_context_end"],
            "state": row["state"],
            "output_relpath": row["output_relpath"],
            "sha256": row["sha256"],
            "frame_count": row["frame_count"],
            "verification_result": json.loads(row["verification_result_json"]) if row["verification_result_json"] else None,
            "failure_details": json.loads(row["failure_details_json"]) if row["failure_details_json"] else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def transition_job_part(
        self,
        part_id: str,
        new_state: str,
        *,
        failure_details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        allowed = {
            "queued": {"processing", "failed"},
            "processing": {"finalizing", "failed"},
            "finalizing": {"failed"},
            "ready": set(),
            "partial_ready": set(),
            "failed": set(),
        }
        if new_state not in {"queued", "processing", "finalizing", "ready", "partial_ready", "failed"}:
            raise ValidationFailure("Invalid part state", details={"field": "state"})
        with self._tx() as (connection, _emitted):
            row = connection.execute("SELECT * FROM job_parts WHERE part_id=?", (part_id,)).fetchone()
            if row is None:
                raise NotFoundError("Part not found")
            old_state = str(row["state"])
            if old_state != new_state and new_state not in allowed[old_state]:
                raise ConflictError(f"Cannot move a part from {old_state} to {new_state}")
            if new_state in {"ready", "partial_ready"}:
                raise ValidationFailure("Ready parts must be atomically published with publish_job_part")
            connection.execute(
                "UPDATE job_parts SET state=?,failure_details_json=?,updated_at=? WHERE part_id=?",
                (new_state, _json(failure_details) if failure_details is not None else None, _now(), part_id),
            )
        return self.get_job_part(part_id)

    def publish_job_part(
        self,
        part_id: str,
        temporary_path: str | Path,
        output_path: str | Path,
        *,
        frame_count: int,
        partial: bool = False,
    ) -> dict[str, Any]:
        """Decode-check a completed part, atomically rename it, then persist ready state."""
        if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count <= 0:
            raise ValidationFailure("frame_count must be a positive integer", details={"field": "frame_count"})
        part = self.get_job_part(part_id)
        if part["state"] not in {"processing", "finalizing"}:
            raise ConflictError("Only a processing or finalizing part can be published")
        if part["state"] == "processing":
            part = self.transition_job_part(part_id, "finalizing")
        if frame_count != part["end_frame"] - part["start_frame"] + 1:
            raise ValidationFailure("frame_count must match the assigned inclusive frame range", details={"field": "frame_count"})
        temp = Path(temporary_path)
        destination = Path(output_path)
        with self._lock:
            connection = self._require_connection()
            v2_job = connection.execute("SELECT request_json,output_path FROM v2_jobs WHERE job_id=?", (part["job_id"],)).fetchone()
            if v2_job is not None:
                job_request = json.loads(v2_job["request_json"])
                output_settings = job_request.get("output", {})
                input_path = job_request.get("source", {}).get("path")
                final_output = v2_job["output_path"]
            else:
                v1_job = connection.execute("SELECT request_json,output_path FROM jobs WHERE job_id=?", (part["job_id"],)).fetchone()
                if v1_job is None:
                    raise NotFoundError("Job not found")
                job_request = json.loads(v1_job["request_json"])
                output_settings = {"temp_root": job_request.get("settings", {}).get("temp_root"), "output_root": job_request.get("settings", {}).get("output_root")}
                input_path = job_request.get("input")
                final_output = v1_job["output_path"]
        root_text = output_settings.get("temp_root") or output_settings.get("output_root")
        if not root_text:
            raise ValidationFailure("The job has no configured root for part outputs")
        raw_root = Path(root_text)
        if _has_reparse_component(raw_root):
            raise ValidationFailure("The job part root cannot contain symlinks or reparse points")
        root = raw_root.resolve(strict=False)
        relative = _safe_relative_part_path(part["output_relpath"])
        if relative is None:
            raise ValidationFailure("Part output path escapes the configured job root")
        expected_lexical = root / relative
        try:
            expected_lexical.relative_to(root)
        except ValueError:
            raise ValidationFailure("Part output path escapes the configured job root") from None
        if any(_has_reparse_component(candidate) for candidate in (expected_lexical, temp, destination)):
            raise ValidationFailure("Part paths cannot contain symlinks or reparse points")
        if not os.path.lexists(temp):
            raise ValidationFailure("A separate temporary part file is required")
        try:
            temp_metadata = os.lstat(temp)
        except OSError as exc:
            raise ValidationFailure("A separate temporary part file is required") from exc
        if not stat.S_ISREG(temp_metadata.st_mode):
            raise ValidationFailure("A separate temporary part file is required")
        expected = expected_lexical.resolve(strict=False)
        try:
            expected.relative_to(root)
        except ValueError:
            raise ValidationFailure("Part output path escapes the configured job root") from None
        if expected != destination.resolve(strict=False) or temp.resolve(strict=False).parent != expected.parent or temp.resolve(strict=False) == expected:
            raise ValidationFailure("Temporary and final part paths must share the configured part directory")
        if input_path is not None and expected == Path(input_path).resolve(strict=False):
            raise ValidationFailure("Part output cannot replace the source input")
        if final_output is not None and expected == Path(final_output).resolve(strict=False):
            raise ValidationFailure("Part output cannot replace the final output")
        if os.path.lexists(destination):
            raise ConflictError("The part output path already exists")
        try:
            import av

            with av.open(temp, mode="r") as media:
                if not media.streams.video:
                    raise ValueError("part has no video stream")
                stream = media.streams.video[0]
                count = 0
                first_pts = last_pts = None
                for frame in media.decode(video=0):
                    if count == 0:
                        first_pts = frame.pts
                    last_pts = frame.pts
                    count += 1
                if count != frame_count:
                    raise ValueError("decoded frame count does not match the part manifest")
                if first_pts != part["first_pts"] or last_pts != part["last_pts"]:
                    raise ValueError("decoded PTS bounds do not match the part manifest")
                if stream.time_base.numerator != part["time_base_num"] or stream.time_base.denominator != part["time_base_den"]:
                    raise ValueError("decoded time base does not match the part manifest")
        except (OSError, ValueError, av.error.FFmpegError) as exc:
            self.transition_job_part(part_id, "failed", failure_details={"code": "part_verification_failed", "message": "The part could not be verified as playable."})
            raise ValidationFailure("The part could not be verified as playable.", details={"field": "part_id"}) from exc
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        state = "partial_ready" if partial else "ready"
        verification = {
            "verdict": "pass",
            "playable": True,
            "frame_count": frame_count,
            "first_pts": part["first_pts"],
            "last_pts": part["last_pts"],
            "time_base_num": part["time_base_num"],
            "time_base_den": part["time_base_den"],
        }
        renamed = False
        try:
            with self._tx() as (connection, _emitted):
                current = connection.execute("SELECT state FROM job_parts WHERE part_id=?", (part_id,)).fetchone()
                if current is None or current["state"] not in {"processing", "finalizing"}:
                    raise ConflictError("Part state changed while its output was being finalized")
                if os.path.lexists(destination):
                    raise ConflictError("The part output path already exists")
                if _has_reparse_component(temp) or _has_reparse_component(destination):
                    raise ValidationFailure("Part paths cannot contain symlinks or reparse points")
                os.rename(temp, destination)
                renamed = True
                with destination.open("rb") as file_stream:
                    for block in iter(lambda: file_stream.read(1024 * 1024), b""):
                        digest.update(block)
                connection.execute(
                    "UPDATE job_parts SET state=?,sha256=?,frame_count=?,verification_result_json=?,failure_details_json=NULL,updated_at=? WHERE part_id=?",
                    (state, digest.hexdigest(), frame_count, _json(verification), _now(), part_id),
                )
                v2_job = connection.execute("SELECT batch_id FROM v2_jobs WHERE job_id=?", (part["job_id"],)).fetchone()
                if v2_job is not None:
                    self._v2_emit(connection, str(v2_job["batch_id"]), "part.ready", {**part, "state": state, "sha256": digest.hexdigest(), "frame_count": frame_count, "verification_result": verification}, job_id=part["job_id"])
        except BaseException:
            if renamed and os.path.lexists(destination) and not os.path.lexists(temp):
                try:
                    os.rename(destination, temp)
                except OSError:
                    pass
            raise
        return self.get_job_part(part_id)

    def list_job_parts(self, job_id: str) -> list[dict[str, Any]]:
        if not _valid_job_id(job_id):
            raise NotFoundError("Job not found")
        with self._lock:
            rows = self._require_connection().execute("SELECT * FROM job_parts WHERE job_id=? ORDER BY part_index", (job_id,)).fetchall()
            return [self._part_dict(row) for row in rows]

    def list_committed_parts(self, job_id: str) -> list[dict[str, Any]]:
        """Return only ready ranges, rejecting any gap in the committed prefix."""
        rows = self.list_job_parts(job_id)
        ready = [row for row in rows if row["state"] in {"ready", "partial_ready"}]
        for expected_index, part in enumerate(ready):
            if part["part_index"] != expected_index:
                raise ConflictError("Committed part ranges contain a gap")
        return ready

    def discard_job_parts(
        self,
        job_id: str,
        part_ids: list[str],
        *,
        before_delete: Callable[[], None] | None = None,
    ) -> None:
        """Forget selected inactive parts, validating state before filesystem cleanup."""
        if not _valid_job_id(job_id) or not part_ids or len(set(part_ids)) != len(part_ids):
            raise ValidationFailure("part_ids must be a non-empty unique list")
        with self._tx() as (connection, _emitted):
            job = connection.execute("SELECT state FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if job is None:
                raise NotFoundError("Job not found")
            if job["state"] in {
                "queued",
                "probing",
                "scanning",
                "restoring",
                "verifying",
                "upscaling",
                "output_verifying",
                "assembling",
                "stopping",
                "cancelling",
            }:
                raise ConflictError("Parts cannot be discarded while the job is active")
            discarded: list[sqlite3.Row] = []
            for part_id in part_ids:
                row = connection.execute("SELECT part_index,state FROM job_parts WHERE job_id=? AND part_id=?", (job_id, part_id)).fetchone()
                if row is None:
                    raise NotFoundError("Part not found")
                if row["state"] in {"queued", "processing", "finalizing"}:
                    raise ConflictError("An active part cannot be discarded")
                discarded.append(row)
            if before_delete is not None:
                before_delete()
            connection.executemany(
                "DELETE FROM upscale_checkpoints WHERE job_id=? AND window_index=?",
                [(job_id, int(row["part_index"])) for row in discarded],
            )
            connection.executemany("DELETE FROM job_parts WHERE job_id=? AND part_id=?", [(job_id, part_id) for part_id in part_ids])

    def request_v2_stop(self, job_id: str) -> dict[str, Any]:
        """Persist graceful Stop; queued work ends immediately and active work drains."""
        with self._tx() as (connection, _emitted):
            row = connection.execute("SELECT * FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            state = str(row["state"])
            changed = False
            now = _now()
            if state in {"completed", "failed", "stopped", "cancelled"}:
                pass
            elif state in {"queued", "paused"}:
                handoff_active = False
                with self._v2_claim_lock:
                    claim = self._v2_dispatch_claims.get(job_id)
                    if claim is not None and claim["phase"] in {"handing_off", "active"}:
                        claim["stop_requested"] = True
                        handoff_active = True
                    elif claim is not None:
                        del self._v2_dispatch_claims[job_id]
                batch_id = str(row["batch_id"])
                if handoff_active or state == "paused":
                    connection.execute("UPDATE v2_jobs SET state='stopping',requested_action='stop',updated_at=? WHERE job_id=?", (now, job_id))
                    self._write_v2_manifest_item(connection, job_id, "stopping")
                    changed = True
                    self._v2_emit(connection, batch_id, "job.stopping", {"job_id": job_id, "state": "stopping", "draining": False, "last_committed_frame": None, "last_committed_pts": None}, job_id=job_id)
                else:
                    has_checkpoint = connection.execute("SELECT 1 FROM upscale_checkpoints WHERE job_id=? LIMIT 1", (job_id,)).fetchone() is not None
                    connection.execute("UPDATE v2_jobs SET state='stopped',stage=NULL,paused_from_state=NULL,requested_action=NULL,resume_eligible=?,updated_at=? WHERE job_id=?", (int(has_checkpoint), now, job_id))
                    connection.execute("UPDATE v2_stage_runs SET state='failed',reason='stopped_before_checkpoint',finished_at=? WHERE job_id=? AND state IN ('running','paused')", (now, job_id))
                    self._write_v2_manifest_item(connection, job_id, "stopped")
                    changed = True
                    self._v2_emit(connection, batch_id, "job.stopped", {"job_id": job_id, "state": "stopped", "completed_percent": 0, "ready_part_ids": [], "partial_ready_part_ids": [], "partial_output_path": None, "resume_eligible": has_checkpoint, "assembly_error": None}, job_id=job_id)
            elif state in {"stopping", "cancelling"}:
                pass
            else:
                if state != "stopping" or row["requested_action"] != "stop":
                    with self._v2_claim_lock:
                        claim = self._v2_dispatch_claims.get(job_id)
                        if claim is not None:
                            claim["stop_requested"] = True
                    connection.execute("UPDATE v2_jobs SET state='stopping',requested_action='stop',updated_at=? WHERE job_id=?", (now, job_id))
                    self._write_v2_manifest_item(connection, job_id, "stopping")
                    changed = True
                    self._v2_emit(connection, str(row["batch_id"]), "job.stopping", {"job_id": job_id, "state": "stopping", "draining": state != "paused", "last_committed_frame": None, "last_committed_pts": None}, job_id=job_id)
            if changed:
                self._refresh_v2_batch_state(connection, str(row["batch_id"]))
        return {"changed": changed, "snapshot": self.get_v2_job(job_id)}

    def complete_v2_stop(
        self,
        job_id: str,
        *,
        partial_output_path: str | None = None,
        assembly_verified: bool = False,
        assembly_error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Commit stopped state and publish a partial path only after verification."""
        with self._lock:
            connection = self._require_connection()
            row = connection.execute("SELECT * FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            if row["state"] == "stopped":
                return self.get_v2_job(job_id)
            if row["state"] != "stopping":
                raise ConflictError("Job is not stopping")
            preverified_ready = [
                self._part_dict(item)
                for item in connection.execute(
                    "SELECT * FROM job_parts WHERE job_id=? AND state IN ('ready','partial_ready') ORDER BY part_index",
                    (job_id,),
                ).fetchall()
            ]
            request = json.loads(row["request_json"])
            output_path = str(row["output_path"])

        partial_verified = False
        if partial_output_path is not None:
            contiguous = all(item["part_index"] == index for index, item in enumerate(preverified_ready))
            ready_frames = sum(int(item.get("frame_count", 0) or 0) for item in preverified_ready)
            output_settings = request.get("output", {})
            source_stem = Path(request.get("source", {}).get("path", "input")).stem
            suffix = Path(output_path).suffix
            expected_partial = (Path(output_settings.get("output_root", "")) / f"{source_stem}.partial{suffix}").resolve(strict=False)
            candidate = Path(partial_output_path).resolve(strict=False)
            if assembly_verified and contiguous and preverified_ready and candidate == expected_partial:
                partial_verified = _verify_partial_media(
                    candidate,
                    ready_frames,
                    int(preverified_ready[0]["first_pts"]),
                    int(preverified_ready[-1]["last_pts"]),
                    int(preverified_ready[0]["time_base_num"]),
                    int(preverified_ready[0]["time_base_den"]),
                )
            if not partial_verified:
                partial_output_path = None
                assembly_error = assembly_error or {"code": "output_verification_failed", "message": "Partial assembly did not pass verification."}

        with self._tx() as (connection, _emitted):
            row = connection.execute("SELECT * FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError("Job not found")
            if row["state"] == "stopped":
                return self.get_v2_job(job_id)
            if row["state"] != "stopping":
                raise ConflictError("Job is not stopping")
            ready = [
                self._part_dict(item)
                for item in connection.execute(
                    "SELECT * FROM job_parts WHERE job_id=? AND state IN ('ready','partial_ready') ORDER BY part_index",
                    (job_id,),
                ).fetchall()
            ]
            if partial_verified and [item["part_id"] for item in ready] != [item["part_id"] for item in preverified_ready]:
                partial_output_path = None
                assembly_error = assembly_error or {"code": "output_verification_failed", "message": "Committed parts changed during partial output verification."}
            connection.execute(
                "UPDATE job_parts SET state='failed',failure_details_json=?,updated_at=? WHERE job_id=? AND state IN ('queued','processing','finalizing')",
                (_json({"code": "stopped_before_part_commit", "message": "The part did not reach verified atomic publication."}), _now(), job_id),
            )
            ready_ids = [item["part_id"] for item in ready]
            ready_frames = sum(int(item.get("frame_count", 0) or 0) for item in ready)
            has_checkpoint = connection.execute("SELECT 1 FROM upscale_checkpoints WHERE job_id=? LIMIT 1", (job_id,)).fetchone() is not None
            plan = json.loads(row["segment_plan_json"])
            total_frames = sum(int(item.get("frame_count", 0)) for item in plan)
            percent = round(100 * ready_frames / total_frames) if total_frames else 0
            now = _now()
            if has_checkpoint:
                connection.execute(
                    "UPDATE v2_stage_runs SET state='paused',reason='stopped_at_checkpoint' WHERE job_id=? AND state IN ('running','paused')",
                    (job_id,),
                )
            else:
                connection.execute(
                    "UPDATE v2_stage_runs SET state='failed',reason='stopped_before_checkpoint',finished_at=? WHERE job_id=? AND state IN ('running','paused')",
                    (now, job_id),
                )
            connection.execute(
                "UPDATE v2_jobs SET state='stopped',stage=NULL,paused_from_state=NULL,requested_action=NULL,partial_output_path=?,resume_eligible=?,updated_at=? WHERE job_id=?",
                (partial_output_path, int(has_checkpoint), now, job_id),
            )
            self._write_v2_manifest_item(connection, job_id, "stopped")
            self._refresh_v2_batch_state(connection, str(row["batch_id"]))
            if partial_output_path is not None:
                self._v2_emit(connection, str(row["batch_id"]), "output.partial_ready", {
                    "job_id": job_id,
                    "output_path": partial_output_path,
                    "included_part_ids": ready_ids,
                    "start_frame": ready[0]["start_frame"],
                    "end_frame": ready[-1]["end_frame"],
                    "first_pts": ready[0]["first_pts"],
                    "last_pts": ready[-1]["last_pts"],
                    "time_base_num": ready[-1]["time_base_num"],
                    "time_base_den": ready[-1]["time_base_den"],
                    "frame_count": ready_frames,
                    "verification": {"verdict": "pass", "playable": True},
                }, job_id=job_id)
            self._v2_emit(connection, str(row["batch_id"]), "job.stopped", {
                "job_id": job_id,
                "state": "stopped",
                "completed_percent": percent,
                "ready_part_ids": [item["part_id"] for item in ready if item["state"] == "ready"],
                "partial_ready_part_ids": [item["part_id"] for item in ready if item["state"] == "partial_ready"],
                "partial_output_path": partial_output_path,
                "resume_eligible": has_checkpoint,
                "assembly_error": assembly_error,
                "committed_part_ids": ready_ids,
            }, job_id=job_id)
        return self.get_v2_job(job_id)

    def save_upscale_checkpoint(
        self,
        job_id: str,
        *,
        attempt: int,
        window_index: int,
        window_start: int,
        window_end: int,
        pts: int,
        time_base_num: int,
        time_base_den: int,
        identity: dict[str, Any],
        output_relpath: str,
        output_sha256: str,
        rng_state: Any = None,
    ) -> dict[str, Any]:
        from .checkpoints import (
            canonical_json,
            identity_fingerprint,
            validate_rng_state,
        )

        self._v2_job_id(job_id)
        if attempt <= 0 or window_index < 0 or window_start < 0 or window_end < window_start or time_base_num <= 0 or time_base_den <= 0:
            raise ValidationFailure("Checkpoint window or time base is invalid")
        if not re.fullmatch(r"[0-9a-f]{64}", output_sha256):
            raise ValidationFailure("output_sha256 must be lowercase SHA-256")
        if _safe_relative_part_path(output_relpath) is None:
            raise ValidationFailure("output_relpath is required", details={"field": "output_relpath"})
        identity_json = canonical_json(identity)
        rng_json = validate_rng_state(rng_state)
        created_at = _now()
        with self._tx() as (connection, _emitted):
            if connection.execute("SELECT 1 FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone() is None:
                raise NotFoundError("Job not found")
            connection.execute(
                "INSERT INTO upscale_checkpoints(job_id,attempt,window_index,window_start,window_end,pts,time_base_num,time_base_den,identity_json,identity_fingerprint,output_relpath,output_sha256,rng_state_json,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(job_id,attempt,window_index) DO UPDATE SET "
                "window_start=excluded.window_start,window_end=excluded.window_end,pts=excluded.pts,"
                "time_base_num=excluded.time_base_num,time_base_den=excluded.time_base_den,"
                "identity_json=excluded.identity_json,identity_fingerprint=excluded.identity_fingerprint,"
                "output_relpath=excluded.output_relpath,output_sha256=excluded.output_sha256,"
                "rng_state_json=excluded.rng_state_json,created_at=excluded.created_at",
                (job_id, attempt, window_index, window_start, window_end, pts, time_base_num, time_base_den, identity_json,
                 identity_fingerprint(identity), output_relpath, output_sha256, rng_json, created_at),
            )
        return {
            "job_id": job_id, "attempt": attempt, "window_index": window_index, "window_start": window_start,
            "window_end": window_end, "pts": pts, "time_base_num": time_base_num, "time_base_den": time_base_den,
            "identity_json": identity_json, "identity_fingerprint": identity_fingerprint(identity),
            "output_relpath": output_relpath, "output_sha256": output_sha256, "rng_state_json": rng_json, "created_at": created_at,
        }

    def list_upscale_checkpoints(self, job_id: str, attempt: int | None = None) -> list[dict[str, Any]]:
        self._v2_job_id(job_id)
        with self._lock:
            connection = self._require_connection()
            if attempt is None:
                rows = connection.execute("SELECT * FROM upscale_checkpoints WHERE job_id=? ORDER BY attempt,window_index", (job_id,)).fetchall()
            else:
                rows = connection.execute("SELECT * FROM upscale_checkpoints WHERE job_id=? AND attempt=? ORDER BY window_index", (job_id, attempt)).fetchall()
            return [dict(row) for row in rows]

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

    def queued_job_ids(self) -> list[str]:
        """Return every durable v1 job waiting for its Stage 1 dispatcher."""
        with self._lock:
            rows = self._require_connection().execute(
                "SELECT job_id FROM jobs WHERE state='queued' ORDER BY created_at,job_id"
            ).fetchall()
            return [str(row[0]) for row in rows]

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
            if row is not None:
                return True
            v2_row = connection.execute(
                "SELECT 1 FROM v2_jobs WHERE state IN ('queued','probing','scanning','restoring','verifying','upscaling','output_verifying','assembling','paused','stopping','cancelling') LIMIT 1"
            ).fetchone()
            return v2_row is not None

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
        for manual_roi in span.manual_rois:
            self._validate_manual_roi(manual_roi, data.get("width"), data.get("height"), min_frame, max_frame)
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
            _x0, _y0, x1, y1 = shape.rect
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
        with self._tx() as (connection, _emitted):
            self._job_row(connection, job_id)
            if keep_last == 0:
                connection.execute("DELETE FROM events WHERE job_id=?", (job_id,))
            else:
                connection.execute("DELETE FROM events WHERE job_id=? AND seq <= (SELECT MAX(seq)-? FROM events WHERE job_id=?)", (job_id, keep_last, job_id))

    def upsert_model_artifact(self, record: ModelArtifactRecord) -> ModelArtifactRecord:
        if not isinstance(record, ModelArtifactRecord):
            record = _parse(ModelArtifactRecord, record)
        data = record.model_dump(mode="json")
        with self._tx() as (connection, _emitted):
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
        with self._tx() as (connection, _emitted):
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
