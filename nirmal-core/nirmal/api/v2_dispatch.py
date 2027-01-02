"""Durable API v2 dispatch and lifecycle coordination.

The dispatcher hands frozen v2 job snapshots to the production executor and
keeps v1 scan dispatch on its separate versioned API surface. Processing stays
fail-closed until the executor, model selection, and mode-specific runtimes are
ready together.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from nirmal.core import JobStore
from nirmal.core.media_tools import resolve_media_tool
from nirmal.core.models_v2 import (
    COMBINED_SUBTITLE_MODES,
    CONVERT_MODES,
    SUBTITLE_MODES,
    UNSUPPORTED_V2_MODES,
    VIDEO_ONLY_MODES,
    VIDEO_REQUIRED_MODES,
)

logger = logging.getLogger(__name__)


class V2WorkerUnavailable(RuntimeError):
    """Raised when a v2 operation requires an executor that is not bound."""


class V2SubmissionFailed(RuntimeError):
    """Raised after a worker rejects a job and the failure is durably recorded."""


class V2Executor(Protocol):
    """Runtime hook for a real executor that owns submitted v2 jobs.

    ``submit`` must return after the executor accepts ownership. An exception
    or cancellation before it returns means it did not accept the job.
    ``request_stop`` is idempotent and asks the owner to drain work. If it raises
    or is cancelled, the dispatcher may retry it. The executor calls the supplied
    completion callback when ownership ends, including after it drains a Stop.
    """

    async def submit(
        self,
        job_id: str,
        snapshot: dict[str, Any],
        on_finished: Callable[[str], Awaitable[dict[str, Any]]],
    ) -> None: ...

    async def request_stop(self, job_id: str) -> None: ...


class V2JobDispatcher:
    """Coordinate startup recovery and durable v2 controls around ``JobStore``.

    Processing remains unavailable until a real executor and a verified
    selectable model are provided together. Store-only lifecycle operations
    remain useful for queued, paused, stopped, and recovered jobs.
    """

    def __init__(
        self,
        store: JobStore,
        *,
        executor: V2Executor | None = None,
        model_is_selectable: Callable[[], bool] | None = None,
        subtitle_engine_is_ready: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        self._store = store
        self._executor = executor
        self._model_is_selectable = model_is_selectable
        # Receives the frozen ``subtitle`` settings of one job. Subtitle jobs stay
        # queued, never executed, unless this returns True for their own selection.
        self._subtitle_engine_is_ready = subtitle_engine_is_ready
        self._active_jobs: dict[str, object] = {}
        self._submitting_jobs: set[str] = set()
        # A job can be stopped, resumed, and stopped again while an executor's
        # prior request_stop coroutine is still unwinding. Keep those deliveries
        # separate by submission token so a new run never joins an old run's task.
        self._stop_notification_tasks: dict[tuple[str, object], asyncio.Task[None]] = {}
        self._closed = False

    def _executor_ready(self) -> bool:
        if self._closed or self._executor is None:
            return False
        return callable(getattr(self._executor, "submit", None)) and callable(
            getattr(self._executor, "request_stop", None)
        )

    def _video_model_ready(self) -> bool:
        if self._model_is_selectable is None:
            return False
        try:
            return bool(self._model_is_selectable())
        except Exception:  # noqa: BLE001 - readiness is fail-closed
            return False

    @staticmethod
    def _muxer_ready() -> bool:
        return resolve_media_tool("ffmpeg") is not None and resolve_media_tool("ffprobe") is not None

    @property
    def processing_workers_ready(self) -> bool:
        """Whether this instance has a usable v2 video worker and verified model.

        This fails closed unless both the executor hook and the video model
        selector are wired. Subtitle-only readiness never authorizes this flag.
        A selector exception is treated as unavailable.
        """
        return self._executor_ready() and self._video_model_ready()

    def require_worker(self) -> None:
        if not self.processing_workers_ready:
            raise V2WorkerUnavailable("No usable v2 processing worker and verified selectable model are bound.")

    def subtitle_engine_ready_for_settings(self, subtitle: Any) -> bool:
        """Whether the subtitle engine is ready for one frozen subtitle settings dict.

        Missing callbacks, malformed settings, and callback exceptions fail closed.
        """
        if self._subtitle_engine_is_ready is None or not isinstance(subtitle, dict):
            return False
        try:
            return bool(self._subtitle_engine_is_ready(dict(subtitle)))
        except Exception:  # noqa: BLE001 - readiness is fail-closed
            return False

    def subtitle_workers_ready_for(self, subtitle: Any) -> bool:
        """Whether a subtitle_only job can be dispatched for one frozen subtitle selection."""
        return self._executor_ready() and self.subtitle_engine_ready_for_settings(subtitle)

    def subtitle_engine_ready_for(self, snapshot: dict[str, Any]) -> bool:
        """Whether a job's subtitle stage can run; non-subtitle and preserve-only jobs pass.

        Missing or raising readiness checks are treated as not ready (fail closed).
        Preserve-only combined jobs never invoke subtitle inference and therefore
        never consult the subtitle readiness callback.
        """
        request = snapshot.get("request") or {}
        mode = request.get("mode")
        if mode not in SUBTITLE_MODES:
            return True
        if (
            mode in COMBINED_SUBTITLE_MODES or mode == "convert_and_subtitle"
        ) and request.get("subtitle_action") == "preserve_existing":
            return True
        return self.subtitle_engine_ready_for_settings(request.get("subtitle"))

    def mode_ready_for(self, snapshot: dict[str, Any]) -> tuple[bool, str]:
        """Evaluate per-mode readiness against one job's frozen request snapshot."""
        if self._closed:
            return False, "The v2 dispatcher is shutting down."
        request = snapshot.get("request") or {}
        mode = request.get("mode")
        if mode in UNSUPPORTED_V2_MODES:
            return False, f"{mode} is not supported until a v2 executor implements it."
        if mode in CONVERT_MODES:
            if not self._executor_ready():
                return False, "No usable v2 processing worker is bound."
            if not self._muxer_ready():
                return False, "FFmpeg and ffprobe are required for conversion."
            if (
                mode == "convert_and_subtitle"
                and request.get("subtitle_action") != "preserve_existing"
                and not self.subtitle_engine_ready_for_settings(request.get("subtitle"))
            ):
                return False, "The subtitle engine is not available for this job's selected checkpoint and device."
            return True, ""
        if not self._executor_ready():
            return False, "No usable v2 processing worker is bound."
        if mode in VIDEO_ONLY_MODES:
            if not self._video_model_ready():
                return False, "No usable v2 processing worker and verified selectable model are bound."
            return True, ""
        if mode == "subtitle_only":
            if request.get("subtitle_action") == "preserve_existing":
                return False, "subtitle_only jobs with existing subtitles must be skipped, not dispatched."
            if not self.subtitle_engine_ready_for_settings(request.get("subtitle")):
                return False, "The subtitle engine is not available for this job's selected checkpoint and device."
            return True, ""
        if mode in COMBINED_SUBTITLE_MODES:
            if not self._video_model_ready():
                return False, "No usable v2 processing worker and verified selectable model are bound."
            if request.get("subtitle_action") != "preserve_existing" and not self.subtitle_engine_ready_for_settings(
                request.get("subtitle")
            ):
                return False, "The subtitle engine is not available for this job's selected checkpoint and device."
            return True, ""
        return False, "Unsupported v2 job mode."

    def require_ready_for(self, snapshot: dict[str, Any]) -> None:
        ready, reason = self.mode_ready_for(snapshot)
        if not ready:
            raise V2WorkerUnavailable(reason)

    async def startup(self) -> dict[str, list[str]]:
        """Recover interrupted v2 state and dispatch only jobs ready for their frozen mode."""
        self._closed = False
        recovered = await asyncio.to_thread(self._store.recover_interrupted_v2)
        queued = await asyncio.to_thread(self._store.queued_v2_job_ids)
        if self._executor_ready():
            for job_id in queued:
                try:
                    await self.submit(job_id)
                except (V2SubmissionFailed, V2WorkerUnavailable):
                    continue
            queued = await asyncio.to_thread(self._store.queued_v2_job_ids)
        return {"recovered": recovered, "queued": queued}

    async def submit(self, job_id: str) -> None:
        """Hand a queued durable job to the configured executor.

        Readiness is checked per job using its frozen mode and settings. Jobs
        whose required workers or engines are not ready stay queued and are not
        handed to the executor; ``V2WorkerUnavailable`` reports that deferral.
        """
        if self._closed:
            raise V2WorkerUnavailable("The v2 dispatcher is shutting down.")
        if not self._executor_ready():
            raise V2WorkerUnavailable("No usable v2 processing worker is bound.")
        if job_id in self._submitting_jobs or job_id in self._active_jobs:
            return
        self._submitting_jobs.add(job_id)
        token = object()
        cancel_event = threading.Event()
        handed_off = False
        try:
            snapshot = await asyncio.to_thread(
                self._store.claim_v2_dispatch, job_id, token, cancel_event=cancel_event
            )
            if snapshot is None:
                return
            self.require_ready_for(snapshot)
            if self._closed:
                raise V2WorkerUnavailable("The v2 dispatcher is shutting down.")
            if not self._executor_ready():
                raise V2WorkerUnavailable("No usable v2 processing worker is bound.")
            if job_id in self._active_jobs:
                return
            # Synchronous claim handoff: if stop/pause/cancel won the claim while
            # awaiting claim_v2_dispatch, never enter executor.submit.
            if not self._store.begin_v2_dispatch_handoff(job_id, token):
                return
            self._active_jobs[job_id] = token

            async def _on_finished(finished_job_id: str) -> dict[str, Any]:
                return await self.worker_finished(finished_job_id, token)

            try:
                assert self._executor is not None
                await self._executor.submit(job_id, snapshot, _on_finished)
                handed_off = True
            except asyncio.CancelledError:
                if self._active_jobs.get(job_id) is token:
                    self._active_jobs.pop(job_id, None)
                stop_requested = self._store.release_v2_dispatch_claim(job_id, token)
                if stop_requested:
                    current = await asyncio.to_thread(self._store.get_v2_job, job_id)
                    if current["state"] == "stopping":
                        await asyncio.to_thread(self._store.complete_v2_stop, job_id)
                raise
            except V2WorkerUnavailable:
                stop_requested = self._store.release_v2_dispatch_claim(job_id, token)
                if self._active_jobs.get(job_id) is token:
                    self._active_jobs.pop(job_id, None)
                if stop_requested:
                    current = await asyncio.to_thread(self._store.get_v2_job, job_id)
                    if current["state"] == "stopping":
                        await asyncio.to_thread(self._store.complete_v2_stop, job_id)
                raise
            except Exception as exc:
                logger.error("V2 worker rejected job %s.", job_id, exc_info=exc, extra={"source": "job", "job_id": job_id})
                if self._active_jobs.get(job_id) is token:
                    self._active_jobs.pop(job_id, None)
                    stop_requested = self._store.release_v2_dispatch_claim(job_id, token)
                    if stop_requested:
                        current = await asyncio.to_thread(self._store.get_v2_job, job_id)
                        if current["state"] == "stopping":
                            await asyncio.to_thread(self._store.complete_v2_stop, job_id)
                    else:
                        await asyncio.to_thread(self._store.fail_v2_submission, job_id)
                raise V2SubmissionFailed("The processing worker could not accept this job.") from exc

            if self._store.finish_v2_dispatch_handoff(job_id, token) and self._active_jobs.get(job_id) is token:
                await self._send_stop_notification(job_id, token, already_claimed=True)
        finally:
            if not handed_off:
                cancel_event.set()
                self._store.release_v2_dispatch_claim(job_id, token)
            self._submitting_jobs.discard(job_id)

    async def _worker_finished_with_token(self, job_id: str, token: object) -> dict[str, Any]:
        """Release only the matching submission's ownership token."""
        return await self.worker_finished(job_id, token)

    async def _send_stop_notification(self, job_id: str, token: object, *, already_claimed: bool = False) -> None:
        """Serialize Stop delivery so a waiter retries when an in-flight send fails."""
        retried_failed_delivery = False
        notification_key = (job_id, token)
        while True:
            in_flight = self._stop_notification_tasks.get(notification_key)
            if in_flight is not None:
                try:
                    await asyncio.shield(in_flight)
                    return
                except asyncio.CancelledError:
                    if not in_flight.cancelled():
                        raise
                    if retried_failed_delivery:
                        raise
                    retried_failed_delivery = True
                    continue
                except Exception:
                    if retried_failed_delivery:
                        raise
                    retried_failed_delivery = True
                    continue

            if not already_claimed and not self._store.mark_v2_stop_notified(job_id, token):
                return
            assert self._executor is not None
            executor = self._executor

            async def deliver() -> None:
                try:
                    await executor.request_stop(job_id)
                except BaseException:
                    self._store.retry_v2_stop_notification(job_id, token)
                    raise
                finally:
                    if self._stop_notification_tasks.get(notification_key) is asyncio.current_task():
                        self._stop_notification_tasks.pop(notification_key, None)

            notification = asyncio.create_task(deliver())
            self._stop_notification_tasks[notification_key] = notification
            await asyncio.shield(notification)
            return

    async def worker_finished(self, job_id: str, token: object | None = None) -> dict[str, Any]:
        """Release executor ownership for the matching token and finish a pending Stop."""
        current = self._active_jobs.get(job_id)
        if current is None or token is None or current is not token:
            return await asyncio.to_thread(self._store.get_v2_job, job_id)
        self._active_jobs.pop(job_id, None)
        self._store.release_v2_dispatch_claim(job_id, token)
        snapshot = await asyncio.to_thread(self._store.get_v2_job, job_id)
        if snapshot["state"] == "stopping":
            return await asyncio.to_thread(self._store.complete_v2_stop, job_id)
        return snapshot

    async def control_job(self, job_id: str, action: str) -> dict[str, Any]:
        if action == "resume":
            snapshot = await asyncio.to_thread(self._store.get_v2_job, job_id)
            if snapshot["state"] == "paused" or (
                snapshot["state"] == "stopped" and snapshot.get("resume_eligible")
            ):
                self.require_ready_for(snapshot)
        if action in {"stop", "cancel"}:
            result = await asyncio.to_thread(self._store.request_v2_stop, job_id)
            if result["snapshot"]["state"] == "stopping":
                token = self._active_jobs.get(job_id)
                if token is not None:
                    try:
                        await self._send_stop_notification(job_id, token)
                    except Exception as exc:
                        logger.warning(
                            "V2 Stop was committed but worker notification failed for job %s.",
                            job_id,
                            exc_info=exc,
                            extra={"source": "job", "job_id": job_id},
                        )
                else:
                    snapshot = await asyncio.to_thread(self._store.complete_v2_stop, job_id)
                    return {"changed": result["changed"], "snapshot": snapshot}
            return result

        result = await asyncio.to_thread(self._store.control_v2_job, job_id, action)
        if action == "resume" and result["snapshot"]["state"] == "queued":
            try:
                await self.submit(job_id)
            except (V2SubmissionFailed, V2WorkerUnavailable):
                # The job remains durably queued until its worker or engine is ready.
                pass
            result["snapshot"] = await asyncio.to_thread(self._store.get_v2_job, job_id)
        return result

    async def control_batch(self, batch_id: str, action: str) -> dict[str, Any]:
        if action == "resume":
            batch = await asyncio.to_thread(self._store.get_v2_batch, batch_id)
            if batch["state"] == "no_work":
                return {"changed": False, "snapshot": batch}
            resumable_snapshots: list[dict[str, Any]] = []
            for item in batch.get("manifest", []):
                job_id = item.get("job_id")
                if not isinstance(job_id, str):
                    continue
                snapshot = await asyncio.to_thread(self._store.get_v2_job, job_id)
                state = snapshot["state"]
                if state == "paused" or (state == "stopped" and snapshot.get("resume_eligible")):
                    resumable_snapshots.append(snapshot)
            if not resumable_snapshots and batch["state"] in {"stopped", "completed", "failed", "cancelled"}:
                return {"changed": False, "snapshot": batch}
            if resumable_snapshots:
                if self._closed:
                    raise V2WorkerUnavailable("The v2 dispatcher is shutting down.")
                if not self._executor_ready():
                    raise V2WorkerUnavailable("No usable v2 processing worker is bound.")
                requires_video = any(
                    (snap.get("request") or {}).get("mode") in VIDEO_REQUIRED_MODES
                    for snap in resumable_snapshots
                )
                if requires_video and not self._video_model_ready():
                    raise V2WorkerUnavailable("No usable v2 processing worker and verified selectable model are bound.")
                ready_statuses = [self.mode_ready_for(snap) for snap in resumable_snapshots]
                if not any(ready for ready, _reason in ready_statuses):
                    first_reason = next((reason for ready, reason in ready_statuses if not ready), "No runnable jobs.")
                    raise V2WorkerUnavailable(first_reason)
        effective_action = "stop" if action == "cancel" else action
        result = await asyncio.to_thread(self._store.control_v2_batch, batch_id, effective_action)
        if effective_action == "stop":
            manifest = result["snapshot"].get("manifest", [])
            for item in manifest:
                job_id = item.get("job_id")
                if not isinstance(job_id, str):
                    continue
                snapshot = await asyncio.to_thread(self._store.get_v2_job, job_id)
                if snapshot["state"] == "stopping":
                    token = self._active_jobs.get(job_id)
                    if token is not None:
                        try:
                            await self._send_stop_notification(job_id, token)
                        except Exception as exc:
                            logger.warning(
                                "V2 batch Stop was committed but worker notification failed for job %s.",
                                job_id,
                                exc_info=exc,
                                extra={"source": "job", "job_id": job_id},
                            )
                    else:
                        await asyncio.to_thread(self._store.complete_v2_stop, job_id)
            result["snapshot"] = await asyncio.to_thread(self._store.get_v2_batch, batch_id)
        elif effective_action == "resume":
            if result["changed"] or result["snapshot"]["state"] == "queued":
                for job_id in await asyncio.to_thread(self._store.queued_v2_job_ids):
                    snapshot = await asyncio.to_thread(self._store.get_v2_job, job_id)
                    if snapshot["batch_id"] == batch_id:
                        try:
                            await self.submit(job_id)
                        except (V2SubmissionFailed, V2WorkerUnavailable):
                            # Deferred (for example, subtitle engine not ready): the job stays queued.
                            continue
                result["snapshot"] = await asyncio.to_thread(self._store.get_v2_batch, batch_id)
        return result

    async def close(self) -> None:
        self._closed = True
        pending = list(self._stop_notification_tasks.values())
        if pending:
            try:
                await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=5.0)
            except TimeoutError:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            finally:
                self._stop_notification_tasks.clear()
