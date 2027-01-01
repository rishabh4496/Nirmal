from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nirmal.api.app import create_app
from nirmal.core import JobStore
from nirmal.core.log_buffer import LogRingBuffer, RingBufferLogHandler, format_exception_detail

TOKEN = "terminal-log-api-test-token"


def test_ring_buffer_orders_entries_and_reports_truncation() -> None:
    buffer = LogRingBuffer(maxlen=3)
    for value in range(5):
        buffer.append(str(value))
    snapshot = buffer.snapshot(after_seq=2, limit=1)
    assert [entry["seq"] for entry in snapshot["entries"]] == [3]
    assert snapshot["oldest_seq"] == 3
    assert snapshot["dropped_count"] == 2
    assert snapshot["truncated"] is True
    assert buffer.clear() == 6
    assert buffer.snapshot()["entries"] == []


def test_secret_scrubbing_covers_explicit_bearer_and_huggingface_tokens() -> None:
    buffer = LogRingBuffer()
    buffer.add_secret("very-private-session-token")
    entry = buffer.append("Bearer very-private-session-token and hf_abcdefgh123456789")
    assert "very-private-session-token" not in json.dumps(entry)
    assert "hf_abcdefgh123456789" not in json.dumps(entry)
    assert "[REDACTED]" in entry["message"]


@pytest.mark.parametrize("error", [
    SyntaxError("bad syntax", ("sample.py", 4, 3, "x = )\n", 4, 4)),
    IndentationError("unexpected indent", ("sample.py", 5, 2, "  pass\n")),
])
def test_syntax_error_detail_includes_location_and_caret(error: SyntaxError) -> None:
    detail = format_exception_detail(error)
    assert detail["is_syntax_error"] is True
    assert detail["syntax_error"]["filename"] == "sample.py"
    assert detail["syntax_error"]["lineno"] in (4, 5)
    assert "^" in detail["syntax_error"]["caret_line"]


def test_nested_cause_syntax_error_is_extracted() -> None:
    inner = SyntaxError("bad syntax", ("nested.py", 9, 1, "!bad\n"))
    try:
        raise RuntimeError("loader failed") from inner
    except RuntimeError as exc:
        detail = format_exception_detail(exc)
    assert detail["is_syntax_error"] is True
    assert detail["syntax_error"]["filename"] == "nested.py"
    assert detail["syntax_error"]["caret_line"] == "^"


def _app(tmp_path: Path):
    store = JobStore(str(tmp_path / "jobs.sqlite3"))
    app = create_app(store=store, session_token=TOKEN, bound_port=45321, session_id="terminal-test", on_shutdown=lambda: None,
                     v2_executor=object(), v2_model_is_selectable=lambda: False)
    return app


def test_logs_api_auth_filter_pagination_clear_stream_and_internal_error(tmp_path: Path) -> None:
    app = _app(tmp_path)
    buffer = __import__("nirmal.core.log_buffer", fromlist=["get_process_log_buffer"]).get_process_log_buffer()
    buffer.clear()
    handler = RingBufferLogHandler(buffer)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger().addHandler(handler)
    buffer.append("one", source="job", job_id="j1", level="WARNING")
    buffer.append("two", source="http", job_id="j2", level="ERROR")
    app.add_api_route("/api/v1/test-error", lambda: (_ for _ in ()).throw(RuntimeError("terminal test failure")), methods=["GET"])
    with TestClient(app, base_url="http://127.0.0.1:45321", raise_server_exceptions=False) as client:
        assert client.get("/api/v1/logs").status_code == 401
        headers = {"Authorization": f"Bearer {TOKEN}"}
        page = client.get("/api/v1/logs?limit=1&source=job", headers=headers).json()
        assert [item["message"] for item in page["entries"]] == ["one"]
        assert page["truncated"] is False
        next_page = client.get("/api/v1/logs?after_seq=1&limit=1", headers=headers).json()
        assert [item["message"] for item in next_page["entries"]] == ["two"]
        assert next_page["next_seq"] == 2
        filtered = client.get("/api/v1/logs?level=ERROR&job_id=j2", headers=headers).json()
        assert [item["message"] for item in filtered["entries"]] == ["two"]
        assert client.post("/api/v1/logs/clear", headers=headers).json() == {"cleared": True, "next_seq": 3}
        buffer.append("replay", source="job", job_id="j3")
        with client.stream("GET", "/api/v1/logs/stream", headers=headers) as response:
            assert response.status_code == 200
            lines = response.iter_lines()
            assert next(lines).startswith("id: 3")
            assert next(lines) == "event: log"
            assert next(lines).startswith("data: {\"seq\":3")
            assert next(lines) == ""
            buffer.append("live", source="job", job_id="j4")
            assert next(lines).startswith("id: 4")
            response.close()
        failure = client.get("/api/v1/test-error", headers=headers)
        assert failure.status_code == 500
        errors = buffer.snapshot(source="http")["entries"]
        assert any("terminal test failure" in item["exception"]["traceback"] for item in errors if item["exception"])
    logging.getLogger().removeHandler(handler)


def test_subscriber_queue_receives_live_entries_without_blocking() -> None:
    async def run() -> None:
        buffer = LogRingBuffer(subscriber_queue_size=1)
        queue = buffer.subscribe()
        buffer.append("first")
        buffer.append("second")
        await asyncio.sleep(0)
        assert (await queue.get())["message"] == "second"
        buffer.unsubscribe(queue)

    asyncio.run(run())
