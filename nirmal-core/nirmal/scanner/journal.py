"""Durable per-frame scan progress for interruption-safe Stage 2 resume."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from .manifest import ScanCheckpoint, SpanManifest
from .types import Box, Detection


class ScanJournalError(RuntimeError):
    """Raised when a scan journal cannot be resumed without changing identity."""


class ScanJournal:
    """SQLite journal that atomically records each inferred frame and scan result.

    This is scanner-owned durable scratch state. The Stage 1 job database remains
    the authority for job lifecycle; this journal only makes long scanner passes
    idempotent and source/model/config-bound.
    """

    def __init__(self, path: str | Path, *, job_id: str, source_sha256: str, identity: dict[str, Any]) -> None:
        self.path = Path(path).absolute()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        identity_json = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        identity_sha256 = hashlib.sha256(identity_json.encode("utf-8")).hexdigest()
        self._connection = sqlite3.connect(self.path, timeout=30.0)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=FULL")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS scan_runs (
                job_id TEXT PRIMARY KEY,
                source_sha256 TEXT NOT NULL,
                identity_sha256 TEXT NOT NULL,
                identity_json TEXT NOT NULL,
                manifest_json TEXT,
                checkpoint_json TEXT
            );
            CREATE TABLE IF NOT EXISTS scan_frames (
                job_id TEXT NOT NULL REFERENCES scan_runs(job_id) ON DELETE CASCADE,
                phase TEXT NOT NULL CHECK(phase IN ('coarse', 'fine')),
                frame_index INTEGER NOT NULL CHECK(frame_index >= 0),
                PRIMARY KEY(job_id, phase, frame_index)
            );
            CREATE TABLE IF NOT EXISTS scan_detections (
                job_id TEXT NOT NULL,
                phase TEXT NOT NULL,
                frame_index INTEGER NOT NULL,
                ordinal INTEGER NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('mosaic_ltx', 'prior_demosaic_rescue')),
                score REAL NOT NULL CHECK(score >= 0 AND score <= 1),
                x0 REAL NOT NULL,
                y0 REAL NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                PRIMARY KEY(job_id, phase, frame_index, ordinal),
                FOREIGN KEY(job_id, phase, frame_index)
                    REFERENCES scan_frames(job_id, phase, frame_index) ON DELETE CASCADE
            );
            """
        )
        mismatch = False
        with self._connection:
            row = self._connection.execute(
                "SELECT source_sha256, identity_sha256 FROM scan_runs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                self._connection.execute(
                    "INSERT INTO scan_runs(job_id, source_sha256, identity_sha256, identity_json) VALUES (?, ?, ?, ?)",
                    (job_id, source_sha256, identity_sha256, identity_json),
                )
            elif row != (source_sha256, identity_sha256):
                mismatch = True
        if mismatch:
            self._connection.close()
            raise ScanJournalError("scan journal source or detector/config identity changed; refusing resume")
        self.job_id = job_id

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "ScanJournal":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def processed_frames(self, phase: str) -> frozenset[int]:
        if phase not in {"coarse", "fine"}:
            raise ValueError("phase must be coarse or fine")
        rows = self._connection.execute(
            "SELECT frame_index FROM scan_frames WHERE job_id = ? AND phase = ? ORDER BY frame_index",
            (self.job_id, phase),
        )
        return frozenset(int(row[0]) for row in rows)

    def save_frame(self, phase: str, frame_index: int, detections: Iterable[Detection]) -> None:
        if phase not in {"coarse", "fine"} or frame_index < 0:
            raise ValueError("invalid scan phase or frame index")
        values = tuple(detections)
        if any(item.frame_index != frame_index for item in values):
            raise ValueError("all journal detections must belong to the recorded frame")
        with self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO scan_frames(job_id, phase, frame_index) VALUES (?, ?, ?)",
                (self.job_id, phase, frame_index),
            )
            for ordinal, item in enumerate(values):
                self._connection.execute(
                    "INSERT OR IGNORE INTO scan_detections "
                    "(job_id, phase, frame_index, ordinal, kind, score, x0, y0, x1, y1) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (self.job_id, phase, frame_index, ordinal, item.kind, item.score,
                     item.box.x0, item.box.y0, item.box.x1, item.box.y1),
                )

    def detections(self, phase: str | None = None) -> tuple[Detection, ...]:
        if phase not in {None, "coarse", "fine"}:
            raise ValueError("phase must be coarse, fine, or None")
        if phase is None:
            rows = self._connection.execute(
                "SELECT frame_index, kind, score, x0, y0, x1, y1 FROM scan_detections "
                "WHERE job_id = ? ORDER BY frame_index, phase, ordinal", (self.job_id,)
            )
        else:
            rows = self._connection.execute(
                "SELECT frame_index, kind, score, x0, y0, x1, y1 FROM scan_detections "
                "WHERE job_id = ? AND phase = ? ORDER BY frame_index, ordinal", (self.job_id, phase)
            )
        return tuple(Detection(int(frame), kind, float(score), Box(x0, y0, x1, y1))
                     for frame, kind, score, x0, y0, x1, y1 in rows)

    def completed_result(self) -> tuple[SpanManifest, ScanCheckpoint] | None:
        row = self._connection.execute(
            "SELECT manifest_json, checkpoint_json FROM scan_runs WHERE job_id = ?", (self.job_id,)
        ).fetchone()
        if row is None or row[0] is None or row[1] is None:
            return None
        return SpanManifest.from_dict(json.loads(row[0])), ScanCheckpoint.from_dict(json.loads(row[1]))

    def save_result(self, manifest: SpanManifest, checkpoint: ScanCheckpoint) -> None:
        if manifest.job_id != self.job_id or checkpoint.manifest.job_id != self.job_id:
            raise ValueError("manifest/checkpoint job ID does not match scan journal")
        if manifest.source_sha256 != checkpoint.manifest.source_sha256:
            raise ValueError("manifest/checkpoint source identity differs")
        with self._connection:
            self._connection.execute(
                "UPDATE scan_runs SET manifest_json = ?, checkpoint_json = ? WHERE job_id = ?",
                (
                    json.dumps(manifest.to_dict(), sort_keys=True, separators=(",", ":")),
                    json.dumps(checkpoint.to_dict(), sort_keys=True, separators=(",", ":")),
                    self.job_id,
                ),
            )
