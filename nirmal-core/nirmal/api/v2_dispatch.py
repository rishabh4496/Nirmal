"""Durable API v2 dispatch and lifecycle coordination.

The v2 store supports durable job state, checkpoints, and user controls. This
build does not yet have one executor that can consume a v2 job end to end: the
available scan dispatcher consumes the separate v1 job schema, while the v2
restore and upscale selections do not have a verified, selectable model bound
to a usable v2 worker. Keep that gap explicit here so a protocol or status
probe cannot make processing look ready.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from nirmal.core import JobStore


class V2WorkerUnavailable(RuntimeError):
    """Raised when a v2 operation requires an executor that is not bound."""


class V2SubmissionFailed(RuntimeError):
    """Raised after a worker rejects a job and the failure is durably recorded."""


class V2Executor(Protocol):
    """Runtime hook for a real executor that owns submitted v2 jobs.

    ``submit`` must return after the executor accepts ownership. An exception
    means it did not accept the job. ``request_stop`` asks the owner to drain
    work; the executor calls the supplied completion callback when ownership
    ends, including after it drains a requested Stop.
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
    ) -> None:
        self._store = store
        self._executor = executor
        self._model_is_selectable = model_is_selectable
        self._active_jobs: set[str] = set()
        self._closed = False

    @property
    def processing_workers_ready(self) -> bool:
        """Whether this instance has a usable v2 worker and verified model.

        This fails closed unless both the executor hook and the model selector
        are wired. A selector exception is treated as unavailable.
        """
        if self._closed or self._executor is None or self._model_is_selectable is None:
            return False
        if not callable(getattr(self._executor, "submit", None)) or not callable(getattr(self._executor, "request_stop", None)):
            return False
        try:
            return bool(self._model_is_selectable())
        except Exception:  # noqa: BLE001 - readiness is fail-closed
            return False

    def require_worker(self) -> None:
        if not self.processing_workers_ready:
            raise V2WorkerUnavailable("No usable v2 processing worker and verified selectable model are bound.")

    async def startup(self) -> dict[str, list[str]]:
        """Recover interrupted v2 state and report queued work for dispatch."""
        self._closed = False
        recovered = await asyncio.to_thread(self._store.recover_interrupted_v2)
        queued = await asyncio.to_thread(self._store.queued_v2_job_ids)
        if self.processing_workers_ready:
            for job_id in queued:
                try:
                    await self.submit(job_id)
                except V2SubmissionFailed:
                    continue
            queued = await asyncio.to_thread(self._store.queued_v2_job_ids)
        return {"recovered": recovered, "queued": queued}

    async def submit(self, job_id: str) -> None:
        """Hand a queued durable job to the configured executor."""
        if self._closed:
            raise V2WorkerUnavailable("The v2 dispatcher is shutting down.")
        self.require_worker()
        snapshot = await asyncio.to_thread(self._store.get_v2_job, job_id)
        if snapshot["state"] != "queued":
            return
        self._active_jobs.add(job_id)
        try:
            assert self._executor is not None
            await self._executor.submit(job_id, snapshot, self.worker_finished)
        except Exception as exc:
            self._active_jobs.discard(job_id)
            await asyncio.to_thread(self._store.fail_v2_submission, job_id)
            raise V2SubmissionFailed("The processing worker could not accept this job.") from exc

    async def worker_finished(self, job_id: str) -> dict[str, Any]:
        """Release executor ownership and finish a pending graceful Stop."""
        self._active_jobs.discard(job_id)
        snapshot = await asyncio.to_thread(self._store.get_v2_job, job_id)
        if snapshot["state"] == "stopping":
            return await asyncio.to_thread(self._store.complete_v2_stop, job_id)
        return snapshot

    async def control_job(self, job_id: str, action: str) -> dict[str, Any]:
        if action == "resume":
            await asyncio.to_thread(self._store.get_v2_job, job_id)
            self.require_worker()
        if action in {"stop", "cancel"}:
            result = await asyncio.to_thread(self._store.request_v2_stop, job_id)
            if result["snapshot"]["state"] == "stopping":
                if job_id in self._active_jobs:
                    assert self._executor is not None
                    await self._executor.request_stop(job_id)
                else:
                    snapshot = await asyncio.to_thread(self._store.complete_v2_stop, job_id)
                    return {"changed": result["changed"], "snapshot": snapshot}
            return result

        result = await asyncio.to_thread(self._store.control_v2_job, job_id, action)
        if action == "resume" and result["snapshot"]["state"] == "queued":
            try:
                await self.submit(job_id)
            except V2SubmissionFailed:
                pass
            result["snapshot"] = await asyncio.to_thread(self._store.get_v2_job, job_id)
        return result

    async def control_batch(self, batch_id: str, action: str) -> dict[str, Any]:
        if action == "resume":
            await asyncio.to_thread(self._store.get_v2_batch, batch_id)
            self.require_worker()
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
                    if job_id in self._active_jobs:
                        assert self._executor is not None
                        await self._executor.request_stop(job_id)
                    else:
                        await asyncio.to_thread(self._store.complete_v2_stop, job_id)
            result["snapshot"] = await asyncio.to_thread(self._store.get_v2_batch, batch_id)
        elif effective_action == "resume":
            for job_id in await asyncio.to_thread(self._store.queued_v2_job_ids):
                snapshot = await asyncio.to_thread(self._store.get_v2_job, job_id)
                if snapshot["batch_id"] == batch_id:
                    try:
                        await self.submit(job_id)
                    except V2SubmissionFailed:
                        continue
            result["snapshot"] = await asyncio.to_thread(self._store.get_v2_batch, batch_id)
        return result

    async def close(self) -> None:
        self._closed = True
