"""Production API v2 executor bindings for locally available stages.

Only ``subtitle_only`` is bound here. It uses NIR-013's pinned local
faster-whisper engine and the verified subtitle muxer; video operations remain
unavailable until their model and stage bindings are verified.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import stat
import tempfile
import threading
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from nirmal.core import JobStore
from nirmal.muxer.subtitles import SubtitleMuxError, mux_generated_english_subtitles
from nirmal.subtitles.engine import SubtitleEngineError, generate_subtitles

from .v2_dispatch import V2WorkerUnavailable


class _SubtitleExecutionError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class ProductionV2Executor:
    """Run real standalone subtitle jobs through the pinned local engine and muxer.

    Submission returns once a background task owns the job. Inference and muxing
    are work-boundary operations: Stop waits for the active operation to return,
    and Pause suspends between operations. A muxed candidate is not published to
    the requested output path until a durable store transaction accepts the
    completion, so a Stop that wins first cannot publish an output.
    """

    def __init__(self, store: JobStore) -> None:
        self._store = store
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._stop_events: dict[str, threading.Event] = {}
        self._closed = False

    async def submit(
        self,
        job_id: str,
        snapshot: dict[str, Any],
        on_finished: Callable[[str], Awaitable[dict[str, Any]]],
    ) -> None:
        request = snapshot.get("request") or {}
        if request.get("mode") != "subtitle_only" or request.get("subtitle_action") != "generate":
            raise V2WorkerUnavailable("The production v2 executor currently supports generated subtitle-only jobs.")
        if not isinstance(request.get("subtitle"), dict):
            raise V2WorkerUnavailable("The frozen subtitle selection is unavailable.")
        if self._closed:
            raise V2WorkerUnavailable("The production v2 executor is shutting down.")
        if job_id in self._tasks:
            return

        stop_event = threading.Event()
        self._stop_events[job_id] = stop_event
        task = asyncio.create_task(self._run(job_id, snapshot, on_finished, stop_event))
        self._tasks[job_id] = task

    async def request_stop(self, job_id: str) -> None:
        stop_event = self._stop_events.get(job_id)
        if stop_event is not None:
            stop_event.set()

    async def close(self) -> None:
        self._closed = True
        for stop_event in tuple(self._stop_events.values()):
            stop_event.set()
        if self._tasks:
            await asyncio.gather(*tuple(self._tasks.values()), return_exceptions=True)

    async def _run(
        self,
        job_id: str,
        snapshot: dict[str, Any],
        on_finished: Callable[[str], Awaitable[dict[str, Any]]],
        stop_event: threading.Event,
    ) -> None:
        candidate: Path | None = None
        subtitle_path: Path | None = None
        try:
            started = await asyncio.to_thread(self._store.begin_v2_subtitle_execution, job_id)
            if not started:
                return

            request = snapshot["request"]
            source = Path(request["source"]["path"])
            output = Path(snapshot["output_path"])
            self._verify_input_identity(source, request.get("input_identity"))
            if not await self._at_work_boundary(job_id, stop_event):
                return

            subtitle = request["subtitle"]
            model_root = os.environ.get("NIRMAL_SUBTITLE_MODEL_ROOT")
            try:
                result = await asyncio.to_thread(
                    generate_subtitles,
                    source,
                    **({"model_root": Path(model_root)} if model_root else {}),
                    checkpoint=subtitle["checkpoint"],
                    device=subtitle["device"],
                )
            except SubtitleEngineError as exc:
                raise _SubtitleExecutionError(exc.reason_code, "Local subtitle generation failed.") from exc
            if result.status != "generated" or not isinstance(result.srt, str) or not result.srt.strip():
                raise _SubtitleExecutionError(
                    "source_changed",
                    "The source no longer matches the subtitle-only request.",
                )
            self._verify_input_identity(source, request.get("input_identity"))
            if not await self._at_work_boundary(job_id, stop_event):
                return

            output.parent.mkdir(parents=True, exist_ok=True)
            subtitle_path = self._write_srt(output.parent, output.stem, result.srt)
            candidate = output.with_name(f".{output.stem}.nirmal-{uuid.uuid4().hex}.candidate{output.suffix}")
            try:
                mux_result = await asyncio.to_thread(
                    mux_generated_english_subtitles,
                    video_path=source,
                    subtitle_path=subtitle_path,
                    output_path=candidate,
                    overwrite=False,
                )
            except SubtitleMuxError as exc:
                raise _SubtitleExecutionError("subtitle_mux_failed", "The generated subtitle track could not be muxed.") from exc
            self._verify_input_identity(source, request.get("input_identity"))

            while True:
                if not await self._at_work_boundary(job_id, stop_event):
                    return
                verification = {
                    "output_path": str(output),
                    "source_video_codec": mux_result.source_video_codec,
                    "generated_subtitle_codec": mux_result.generated_subtitle_codec,
                    "source_subtitle_streams_preserved": mux_result.source_subtitle_streams_preserved,
                    "video_reencoded": mux_result.video_reencoded,
                }
                outcome = await asyncio.to_thread(
                    self._store.commit_v2_subtitle_output,
                    job_id,
                    verification=verification,
                    publish=lambda: self._publish_candidate(
                        candidate,
                        output,
                        overwrite=(request.get("output") or {}).get("overwrite") == "replace",
                    ),
                )
                if outcome == "completed":
                    candidate = None
                    return
                if outcome == "pause":
                    if not await self._at_work_boundary(job_id, stop_event):
                        return
                    continue
                return
        except _SubtitleExecutionError as exc:
            await asyncio.to_thread(self._store.fail_v2_subtitle_execution, job_id, exc.code)
        except Exception:  # noqa: BLE001 - persist a truthful failed job for unexpected stage errors
            await asyncio.to_thread(
                self._store.fail_v2_subtitle_execution,
                job_id,
                "subtitle_execution_failed",
            )
        finally:
            with contextlib.suppress(OSError):
                if candidate is not None:
                    candidate.unlink(missing_ok=True)
                if subtitle_path is not None:
                    subtitle_path.unlink(missing_ok=True)
            self._stop_events.pop(job_id, None)
            current = self._tasks.get(job_id)
            if current is asyncio.current_task():
                self._tasks.pop(job_id, None)
            try:
                await on_finished(job_id)
            except Exception:  # noqa: BLE001 - ownership cleanup must not become a second worker failure
                pass

    async def _at_work_boundary(self, job_id: str, stop_event: threading.Event) -> bool:
        """Honor Stop and Pause only between inference and mux work units."""
        while True:
            snapshot = await asyncio.to_thread(self._store.get_v2_job, job_id)
            if stop_event.is_set() or snapshot["state"] in {"stopping", "cancelling", "stopped", "cancelled"}:
                return False
            if snapshot["state"] == "assembling" and snapshot.get("requested_action") == "pause":
                await asyncio.to_thread(self._store.pause_v2_subtitle_execution, job_id)
                continue
            if snapshot["state"] == "paused":
                await asyncio.sleep(0.05)
                continue
            if snapshot["state"] == "queued":
                started = await asyncio.to_thread(self._store.begin_v2_subtitle_execution, job_id)
                if not started:
                    continue
                continue
            return snapshot["state"] == "assembling"

    @staticmethod
    def _verify_input_identity(source: Path, identity: Any) -> None:
        try:
            metadata = source.lstat()
        except OSError as exc:
            raise _SubtitleExecutionError("source_changed", "The source is no longer available.") from exc
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & reparse_flag:
            raise _SubtitleExecutionError("source_changed", "The source is no longer a regular local file.")
        for parent in source.parents:
            try:
                parent_metadata = parent.lstat()
            except OSError as exc:
                raise _SubtitleExecutionError("source_changed", "The source path is no longer available.") from exc
            if stat.S_ISLNK(parent_metadata.st_mode) or getattr(parent_metadata, "st_file_attributes", 0) & reparse_flag:
                raise _SubtitleExecutionError("source_changed", "The source path contains a reparse point.")
        if not isinstance(identity, dict):
            raise _SubtitleExecutionError("source_identity_missing", "The frozen source identity is unavailable.")
        if metadata.st_size != identity.get("size_bytes") or metadata.st_mtime_ns != identity.get("mtime_ns"):
            raise _SubtitleExecutionError("source_changed", "The source changed after the v2 request was accepted.")

    @staticmethod
    def _write_srt(directory: Path, stem: str, content: str) -> Path:
        descriptor, raw_path = tempfile.mkstemp(prefix=f".{stem}.nirmal-", suffix=".srt", dir=directory)
        path = Path(raw_path)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path

    @staticmethod
    def _publish_candidate(candidate: Path, output: Path, *, overwrite: bool) -> None:
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise _SubtitleExecutionError("subtitle_mux_failed", "The verified mux candidate is unavailable.")
        if overwrite:
            os.replace(candidate, output)
            return
        try:
            os.link(candidate, output)
        except FileExistsError as exc:
            raise _SubtitleExecutionError("output_collision", "The requested output path already exists.") from exc
        candidate.unlink(missing_ok=True)


__all__ = ["ProductionV2Executor"]
