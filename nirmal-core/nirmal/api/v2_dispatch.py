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
from typing import Any

from nirmal.core import JobStore


class V2WorkerUnavailable(RuntimeError):
    """Raised when a v2 operation requires an executor that is not bound."""


class V2JobDispatcher:
    """Coordinate startup recovery and durable v2 controls around ``JobStore``.

    Processing remains unavailable until a real executor and a verified
    selectable model are integrated together. Store-only lifecycle operations
    remain useful for queued, paused, stopped, and recovered jobs.
    """

    def __init__(self, store: JobStore) -> None:
        self._store = store
        self._closed = False

    @property
    def processing_workers_ready(self) -> bool:
        """Whether this instance has a usable v2 worker and verified model.

        No v2 executor binding exists in this build, so this is deliberately
        false. Existing v1 scanning and protocol-only interfaces do not satisfy
        the v2 processing contract.
        """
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
                await self.submit(job_id)
        return {"recovered": recovered, "queued": queued}

    async def submit(self, job_id: str) -> None:
        """Require a real v2 executor before a durable job can be dispatched."""
        if self._closed:
            raise V2WorkerUnavailable("The v2 dispatcher is shutting down.")
        self.require_worker()
        raise V2WorkerUnavailable(f"No v2 executor is registered for job {job_id}.")

    async def control_job(self, job_id: str, action: str) -> dict[str, Any]:
        if action == "resume":
            await asyncio.to_thread(self._store.get_v2_job, job_id)
            self.require_worker()
        if action in {"stop", "cancel"}:
            result = await asyncio.to_thread(self._store.request_v2_stop, job_id)
            if result["snapshot"]["state"] == "stopping":
                snapshot = await asyncio.to_thread(self._store.complete_v2_stop, job_id)
                return {"changed": result["changed"], "snapshot": snapshot}
            return result

        result = await asyncio.to_thread(self._store.control_v2_job, job_id, action)
        if action == "resume" and result["snapshot"]["state"] == "queued":
            await self.submit(job_id)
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
                    await asyncio.to_thread(self._store.complete_v2_stop, job_id)
            result["snapshot"] = await asyncio.to_thread(self._store.get_v2_batch, batch_id)
        elif effective_action == "resume":
            for job_id in await asyncio.to_thread(self._store.queued_v2_job_ids):
                snapshot = await asyncio.to_thread(self._store.get_v2_job, job_id)
                if snapshot["batch_id"] == batch_id:
                    await self.submit(job_id)
        return result

    async def close(self) -> None:
        self._closed = True
