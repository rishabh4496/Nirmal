"""End-to-end smoke check of the real Nirmal core over real HTTP and WebSocket.

Starts ``python -m nirmal.api.server`` as Tauri would, drives it from outside, and
restarts it on the same database to prove persistence. It performs no inference:
the input is a placeholder file and the job is expected to stay queued.

Usage: .venv\\Scripts\\python scripts\\smoke_core.py   (exit code 0 = all passed)
"""

from __future__ import annotations

import http.client
import json
import os
import secrets
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from nirmal.core import JobStore

READY = "NIRMAL_READY "
failures: list[str] = []
passed = 0


def check(name: str, ok: bool, detail: object = "") -> None:
    global passed
    if ok:
        passed += 1
    else:
        failures.append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  -> {detail!r}"))


class Core:
    """One server process, with both output streams captured in full."""

    def __init__(self, data_dir: Path, token: str) -> None:
        self.token = token
        env = dict(os.environ, NIRMAL_SESSION_TOKEN=token)
        for name in ("KUKKIRI_WEIGHTS_ROOT", "NIRMAL_WEIGHTS_ROOTS", "NIRMAL_ALLOWED_ORIGIN"):
            env.pop(name, None)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "nirmal.api.server", "--host", "127.0.0.1", "--port", "0",
             "--protocol-version", "1", "--data-dir", str(data_dir)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env,
        )
        self.stdout: list[str] = []
        self.stderr: list[str] = []
        self._ready = threading.Event()
        self._readers = [
            threading.Thread(target=self._read, args=(self.proc.stdout, self.stdout), daemon=True),
            threading.Thread(target=self._read, args=(self.proc.stderr, self.stderr), daemon=True),
        ]
        for reader in self._readers:
            reader.start()
        if not self._ready.wait(20) or not self.stdout:
            self.proc.kill()
            raise SystemExit("server gave no ready line:\n" + "".join(self.stderr))
        self.ready_line = self.stdout[0].rstrip("\r\n")
        self.ready = json.loads(self.ready_line.removeprefix(READY))
        self.port = self.ready["port"]

    def _read(self, stream, sink: list[str]) -> None:
        for line in stream:
            sink.append(line)
            if sink is self.stdout:
                self._ready.set()
        self._ready.set()

    def request(self, method: str, path: str, body: object = None, *, raw: bytes | None = None,
                headers: dict[str, str] | None = None, auth: bool = True) -> tuple[int, object]:
        send = {"Content-Type": "application/json"}
        if auth:
            send["Authorization"] = f"Bearer {self.token}"
        send.update(headers or {})
        data = raw if raw is not None else None if body is None else json.dumps(body).encode()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request(method, "/api/v1" + path, body=data, headers=send)
            response = conn.getresponse()
            content = response.read()
            return response.status, json.loads(content) if content else None
        finally:
            conn.close()

    @contextmanager
    def websocket(self, first_frame: str | bytes | None = None):
        with connect(f"ws://127.0.0.1:{self.port}/api/v1/events", open_timeout=10, proxy=None) as ws:
            ws.send(first_frame or json.dumps({"type": "auth", "protocol_version": 1, "token": self.token}))
            yield ws

    def shutdown(self) -> tuple[int, int | None, float]:
        started = time.monotonic()
        status, _ = self.request("POST", "/shutdown")
        try:
            code = self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            code = None
        for reader in self._readers:
            reader.join(5)
        return status, code, time.monotonic() - started


def receive_until(ws, wanted: str, seconds: float = 10) -> list[dict]:
    """Collect messages up to and including the first of type ``wanted``."""
    got, deadline = [], time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            got.append(json.loads(ws.recv(timeout=max(0.01, deadline - time.monotonic()))))
        except TimeoutError:
            break
        if got[-1].get("type") == wanted:
            break
    return got


def is_error(result: tuple[int, object], status: int, code: str | None = None) -> bool:
    got, body = result
    error = body.get("error") if isinstance(body, dict) else None
    return (got == status and isinstance(error, dict)
            and set(error) == {"code", "message", "retryable", "details"}
            and (code is None or error["code"] == code))


def advance_to_scanning(database: Path, job_id: str) -> str:
    """Record what a scan worker would commit, using the real store while the server is down.

    No worker exists yet, so this fixture is the only way to reach an active state. The
    span and media numbers are made up; nothing here was detected in a video.
    """
    span_id = str(uuid.uuid4())
    with JobStore(database) as store:
        store.transition_job(job_id, "probing")
        store.set_resolved_media(job_id, {
            "sha256": "0" * 64, "width": 1920, "height": 1080, "fps_num": 30000, "fps_den": 1001,
            "time_base_num": 1, "time_base_den": 90000, "start_frame": 0, "end_frame": 99})
        store.transition_job(job_id, "scanning")
        store.start_stage(job_id, "scan", 1)
        store.checkpoint_stage(job_id, "scan", 1, {"decoded_frame": 50})
        store.replace_spans(job_id, [{"span_id": span_id, "start_frame": 10, "end_frame": 40, "kind": "mosaic_ltx"}])
    return span_id


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nirmal-smoke-") as tmp:
        root = Path(tmp)
        source = root / "source.mkv"
        source.write_bytes(b"placeholder, not a video")
        output_root = root / "out"
        output_root.mkdir()
        weights_root = root / "weights"
        weights_root.mkdir()
        data_dir = root / "data"
        token = secrets.token_urlsafe(32)

        def job(**overrides) -> dict:
            return {
                "input": str(source), "output": str(output_root / "restored.mkv"),
                "selection": {"kind": "range", "start": "00:00:01.000", "end": "00:00:02.000"},
                "profile_id": None,
                "settings": {"weights_root": str(weights_root), "output_root": str(output_root)},
                **overrides,
            }

        core = Core(data_dir, token)
        try:
            check("ready line is well formed",
                  core.ready_line.startswith(READY)
                  and set(core.ready) == {"type", "protocol_version", "port", "session_id"}
                  and core.ready["type"] == "nirmal.server.ready" and core.ready["protocol_version"] == 1
                  and 1 <= core.port <= 65535 and uuid.UUID(core.ready["session_id"]).version == 4,
                  core.ready_line)

            # Authentication and local-endpoint checks.
            status, health = core.request("GET", "/health")
            check("authenticated health", status == 200 and health == {
                "protocol_version": 1, "session_id": core.ready["session_id"],
                "state": "ready", "core_version": "0.1.0"}, (status, health))
            check("missing bearer is 401", is_error(core.request("GET", "/health", auth=False), 401))
            check("wrong bearer is 401", is_error(core.request(
                "GET", "/health", headers={"Authorization": "Bearer " + "x" * 43}), 401))
            check("unknown path without bearer is 401", is_error(core.request("GET", "/nope", auth=False), 401))
            check("unknown path is 404", is_error(core.request("GET", "/nope"), 404))
            rebind = core.request("GET", "/health", headers={"Host": "evil.example"})
            check("foreign Host is rejected", 400 <= rebind[0] < 500 and is_error(rebind, rebind[0]), rebind)
            origin = core.request("GET", "/health", headers={"Origin": "https://evil.example"})
            check("foreign Origin is rejected", 400 <= origin[0] < 500 and is_error(origin, origin[0]), origin)

            # Observed capabilities and registry.
            status, caps = core.request("GET", "/capabilities")
            check("capabilities respond", status == 200 and isinstance(caps, dict), (status, caps))
            print("      capabilities:", json.dumps(caps)[:1500])
            check("capabilities include model records", {"model_id", "license_id", "verification_state"}
                  <= set((caps.get("models") or [{}])[0]), caps.get("models"))
            status, models = core.request("GET", "/models")
            listed = models.get("models") if isinstance(models, dict) else models
            check("model registry lists RFC ids", status == 200 and
                  {"kiyo-ltx-v1.2", "open-jasna-ltx", "seedvr2-3b", "flashvsr-plus", "ltx-2.5-ic-loras", "kiyo-v4"}
                  <= {m["model_id"] for m in listed}, (status, models))
            license_tags = {m["model_id"]: (m.get("license_id"), m.get("license_label"), m.get("license_status"))
                            for m in listed}
            check("audited Kukkiri license tags are exposed", license_tags.get("kiyo-ltx-v1.2") == (
                "ltx-community-non-commercial", "LTX-2.x Community — Non-Commercial", "verified")
                and license_tags.get("kiyo-v4") == ("gpl-3.0-only", "GPL-3.0", "verified")
                and license_tags.get("rfdetr-seg-medium") == ("gpl-3.0-only", "GPL-3.0", "verified"),
                license_tags)
            check("no model claims verification without weights",
                  not any(m.get("verification_state") == "verified" for m in listed), listed)
            ltx = next((m for m in listed if m.get("model_id") == "kiyo-ltx-v1.2"), {})
            restore_v2 = next((a for a in ltx.get("expected_artifacts", [])
                               if a.get("name") == "detector-restore.safetensors"), {})
            check("Kukkiri default restore detector resolves to shared v2 weights",
                  restore_v2.get("relative_path") == "detectors/detector-v2/detector.safetensors"
                  and restore_v2.get("sha256") == "7b312f555dbe758cd97dfb7ee2ca3dc13b3c4017aa3138509ab944eb5c3e2ee4",
                  restore_v2)
            secret = "hf_" + secrets.token_hex(16)
            check("credential set", core.request("PUT", "/credentials/huggingface", {"token": secret})
                  == (200, {"configured": True}))
            check("credential cleared", core.request("DELETE", "/credentials/huggingface")
                  == (200, {"configured": False}))
            check("download has no side effect",
                  is_error(core.request("POST", "/models/kiyo-v4/download"), 409))

            # Validation: each failure must leave no job row behind.
            check("malformed JSON is 400", is_error(core.request("POST", "/jobs", raw=b"{nope"), 400, "validation_error"))
            check("unknown field is 400", is_error(core.request("POST", "/jobs", job(extra=1)), 400, "validation_error"))
            check("missing input is 400", is_error(core.request("POST", "/jobs", job(input=str(root / "no.mkv"))), 400))
            check("output colliding with input is 400", is_error(core.request("POST", "/jobs", job(output=str(source))), 400))
            inverted = core.request("POST", "/jobs", job(
                selection={"kind": "range", "start": "00:00:02.000", "end": "00:00:01.000"}))
            check("inverted range is 400 at selection.end", is_error(inverted, 400, "validation_error")
                  and inverted[1]["error"]["details"].get("field") == "selection.end", inverted)
            unknown_gpu = core.request("POST", "/jobs", job(
                settings={**job()["settings"], "device_policy": "explicit", "device_ids": ["GPU-none"]}))
            check("unknown device is 409 with a reason", is_error(unknown_gpu, 409, "prerequisite_unavailable"), unknown_gpu)
            unknown_model = core.request("POST", "/jobs", job(
                settings={**job()["settings"], "model_id": "never-registered"}))
            check("unregistered model is refused", unknown_model[0] in (400, 409)
                  and is_error(unknown_model, unknown_model[0]), unknown_model)
            settings = job()["settings"]
            check("string for a number is 400", is_error(core.request(
                "POST", "/jobs", job(settings={**settings, "ltx_strength": "1.05"})), 400))
            check("wrong LTX window is 400", is_error(core.request(
                "POST", "/jobs", job(settings={**settings, "ltx_window_frames": 121})), 400))
            check("memory cap above 90 is 400", is_error(core.request(
                "POST", "/jobs", job(settings={**settings, "gpu_memory_cap_percent": 91})), 400))
            with sqlite3.connect(data_dir / "nirmal.sqlite3") as db:
                rows = db.execute("SELECT count(*) FROM jobs").fetchone()[0]
            db.close()
            check("rejected requests stored nothing", rows == 0, rows)

            no_roots = core.request("POST", "/jobs", job(settings={}))
            check("no default weights location is assumed", is_error(no_roots, 400)
                  and no_roots[1]["error"]["details"].get("field") == "settings.weights_root", no_roots)

            # Real job, controls and spans. This body carries every field of RFC section 3.3.
            full = {
                "detector_id": "rfdetr-seg-medium", "model_id": "kiyo-ltx-v1.2", "sensitivity": "normal",
                "prior_demosaic_sensitivity": "normal", "minimum_area_percent": 2.0, "gap_bridge_frames": 18,
                "context_padding_frames": 12, "respect_hard_cuts": True, "protect_faces": True,
                "restore_even_if_uncensored": False, "rescue_mode": "auto_guided", "ltx_strength": 1.05,
                "ltx_window_frames": 96, "ltx_overlap_frames": 12, "tail_reflect_pad_frames": 8,
                "full_frame": False, "lora_paths": [], "quantization": "auto",
                "tea_cache": {"mode": "auto", "threshold": None},
                "verification": {"residual_block_threshold": 0.15, "minimum_sharpness_gain": 0.10, "max_retries": 2},
                "device_policy": "auto", "device_ids": [], "gpu_memory_cap_percent": 90, "ram_cap_bytes": None,
                "gpu_time_cap_seconds": None, "output_codec": "h264", "quality": "same_as_source",
                "limit_1080p": False, "keep_full_frame_rate": False, "vr_video": False, "export_patch": False,
                "weights_root": str(weights_root), "output_root": str(output_root), "temp_root": None,
                "post_job_action": "none",
            }
            status, rfc_job = core.request("POST", "/jobs", job(settings=full, output=str(output_root / "rfc.mkv")))
            check("the full RFC example is accepted", status == 202, (status, rfc_job))
            if status == 202:
                stored_settings = core.request("GET", f"/jobs/{rfc_job['job_id']}")[1]["request"]["settings"]
                check("the RFC example round-trips", {k: v for k, v in stored_settings.items() if k != "temp_root"}
                      == {k: v for k, v in full.items() if k != "temp_root"} and stored_settings["temp_root"], stored_settings)
            status, created = core.request("POST", "/jobs", job())
            check("job is queued", status == 202 and set(created) == {"job_id", "state", "created_at", "event_cursor"}
                  and created["state"] == "queued" and created["event_cursor"] == 0, (status, created))
            job_id = created["job_id"]
            status, snapshot = core.request("GET", f"/jobs/{job_id}")
            effective = snapshot["request"]["settings"]
            check("effective defaults are snapshotted", status == 200 and effective["ltx_window_frames"] == 96
                  and effective["ltx_overlap_frames"] == 12 and effective["gap_bridge_frames"] == 18, snapshot)
            check("unknown job is 404", is_error(core.request("GET", f"/jobs/{uuid.uuid4()}"), 404))
            check("pausing a queued job is 409", is_error(core.request("POST", f"/jobs/{job_id}/pause"), 409))
            status, spans = core.request("GET", f"/jobs/{job_id}/spans")
            check("span manifest is empty before scan", status == 200 and spans["spans"] == [], (status, spans))
            check("patching an unknown span is 404", is_error(core.request(
                "PATCH", f"/jobs/{job_id}/spans/{uuid.uuid4()}",
                {"expected_revision": spans["revision"], "enabled": False}), 404))

            # WebSocket authentication, live delivery, then replay.
            for label, first_frame in (
                ("wrong token", json.dumps({"type": "auth", "protocol_version": 1, "token": "x" * 43})),
                ("wrong protocol version", json.dumps({"type": "auth", "protocol_version": 2, "token": token})),
                ("subscribe before auth", json.dumps({"type": "subscribe", "job_ids": [job_id], "after_seq": 0})),
                ("malformed frame", "{nope"),
                ("binary frame", b"\x00\x01"),
            ):
                with core.websocket(first_frame) as ws:
                    try:
                        ws.recv(timeout=10)
                        code = None
                    except ConnectionClosed as exc:
                        code = exc.rcvd.code if exc.rcvd else None
                check(f"WebSocket {label} closes 1008", code == 1008, code)
            with core.websocket() as ws:
                hello = json.loads(ws.recv(timeout=10))
                check("WebSocket auth.ok", hello == {"type": "auth.ok", "session_id": core.ready["session_id"]}, hello)
                ws.send(json.dumps({"type": "subscribe", "job_ids": [job_id], "after_seq": 0}))
                first = receive_until(ws, "job.snapshot")
                check("subscribe sends a snapshot", bool(first) and first[-1]["type"] == "job.snapshot", first)
                status, cancelled = core.request("POST", f"/jobs/{job_id}/cancel")
                check("cancel is accepted", status == 202, (status, cancelled))
                live = receive_until(ws, "job.cancelled")
                seqs = [e["seq"] for e in live]
                check("live events arrive in order", bool(live) and live[-1]["type"] == "job.cancelled"
                      and seqs == sorted(set(seqs)), live)
            status, again = core.request("POST", f"/jobs/{job_id}/cancel")
            check("repeated cancel is 200", status == 200 and again["state"] == "cancelled", (status, again))
            with core.websocket() as ws:
                ws.recv(timeout=10)
                ws.send(json.dumps({"type": "subscribe", "job_ids": [job_id], "after_seq": 0}))
                replay = [e for e in receive_until(ws, "job.cancelled") if e["type"] != "job.snapshot"]
                check("reconnect replays the same durable events",
                      replay == [e for e in live if e["type"] != "job.snapshot"], (live, replay))

            survivor = core.request("POST", "/jobs", job(output=str(output_root / "second.mkv")))[1]["job_id"]
            with core.websocket() as ws:  # an open socket must not block shutdown
                ws.recv(timeout=10)
                status, code, seconds = core.shutdown()
            check("shutdown is clean and under 5 s", status == 202 and code == 0 and seconds < 5, (status, code, seconds))
            print(f"      shutdown took {seconds:.2f}s")
            check("stdout held exactly one line", len(core.stdout) == 1, core.stdout)
        finally:
            if core.proc.poll() is None:
                core.proc.kill()

        span_id = advance_to_scanning(data_dir / "nirmal.sqlite3", survivor)
        second = Core(data_dir, secrets.token_urlsafe(32))
        try:
            check("jobs survive a restart",
                  second.request("GET", f"/jobs/{job_id}")[1]["state"] == "cancelled"
                  and second.request("GET", f"/jobs/{rfc_job['job_id']}")[1]["state"] == "queued")
            recovered = second.request("GET", f"/jobs/{survivor}")[1]
            check("an interrupted job is paused with its checkpoint", recovered["state"] == "paused"
                  and recovered["stage"] == "scan"
                  and recovered["stage_runs"][0]["checkpoint"] == {"decoded_frame": 50}, recovered)

            spans_path = f"/jobs/{survivor}/spans"
            revision = second.request("GET", spans_path)[1]["revision"]

            def patch(expected: int, rect: list[int]) -> tuple[int, object]:
                return second.request("PATCH", f"{spans_path}/{span_id}", {"expected_revision": expected, "manual_rois": [{
                    "roi_id": str(uuid.uuid4()), "start_frame": 10, "end_frame": 20, "forced_kind": "mosaic_ltx",
                    "enabled": True, "shape": {"kind": "rect", "rect": rect}}]})

            edited = patch(revision, [0, 0, 1920, 1080])
            check("manual ROI edit is stored", edited[0] == 200 and edited[1]["revision"] == revision + 1
                  and len(edited[1]["spans"][0]["manual_rois"]) == 1, edited)
            stale = patch(revision, [0, 0, 10, 10])
            check("stale edit is 409 with the latest revision", is_error(stale, 409)
                  and stale[1]["error"]["details"].get("current_revision") == revision + 1, stale)
            check("ROI outside the frame is 400", is_error(patch(revision + 1, [0, 0, 1921, 1080]), 400))

            for action, expected in (("resume", (202, "scanning")), ("resume", (200, "scanning")),
                                     ("pause", (202, "scanning")), ("pause", (200, "scanning")),
                                     ("cancel", (202, "cancelling")), ("cancel", (200, "cancelling"))):
                status, body = second.request("POST", f"/jobs/{survivor}/{action}")
                check(f"{action} gives {expected[0]} {expected[1]}", (status, body.get("state")) == expected, (status, body))
            check("restart issues a new session", second.ready["session_id"] != core.ready["session_id"])
            check("previous token no longer works", is_error(second.request(
                "GET", "/health", headers={"Authorization": f"Bearer {token}"}), 401))
            second.shutdown()
        finally:
            if second.proc.poll() is None:
                second.proc.kill()

        stored = b"".join(p.read_bytes() for p in data_dir.rglob("*") if p.is_file())
        logs = "".join(core.stdout + core.stderr + second.stdout + second.stderr)
        for label, value in (("session token", token), ("restart token", second.token), ("Hugging Face token", secret)):
            check(f"{label} is in neither logs nor data files", value not in logs and value.encode() not in stored)

    print(f"\n{passed} passed, {len(failures)} failed" + (": " + "; ".join(failures) if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
