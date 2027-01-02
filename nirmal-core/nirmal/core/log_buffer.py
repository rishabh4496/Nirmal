"""Bounded, process-local terminal log capture for the local API."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import threading
import traceback
from collections import deque
from types import TracebackType
from typing import Any

_BEARER_RE = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]+")
_HF_RE = re.compile(r"\bhf_[A-Za-z0-9]{8,}\b")


def _syntax_error(exc: BaseException) -> SyntaxError | None:
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, SyntaxError):
            return current
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return None


def _caret_line(text: str | None, offset: int | None, end_offset: int | None) -> str | None:
    if not text or offset is None:
        return None
    prefix = text[: max(0, offset - 1)]
    start = "".join("\t" if char == "\t" else " " for char in prefix)
    width = max(1, (end_offset - offset) if end_offset is not None else 1)
    return f"{start}{'^' * width}"


def format_exception_detail(exc: BaseException) -> dict[str, Any]:
    """Return a JSON-safe exception description, including chained syntax locations."""
    tb = exc.__traceback__
    frames = [
        {"filename": frame.filename, "lineno": frame.lineno, "name": frame.name, "line": frame.line}
        for frame in traceback.extract_tb(tb)
    ]
    syntax = _syntax_error(exc)
    info: dict[str, Any] | None = None
    if syntax is not None:
        location = syntax.args[1] if len(syntax.args) > 1 and isinstance(syntax.args[1], tuple) else ()
        padded = (*location, None, None, None, None, None, None)
        filename, lineno, offset, text, end_lineno, end_offset = padded[:6]
        info = {
            "filename": syntax.filename or filename,
            "lineno": syntax.lineno or lineno,
            "offset": syntax.offset or offset,
            "end_lineno": syntax.end_lineno or end_lineno,
            "end_offset": syntax.end_offset or end_offset,
            "text": syntax.text or text,
            "msg": syntax.msg or str(syntax),
        }
        info["caret_line"] = _caret_line(info["text"], info["offset"], info["end_offset"])
    return {
        "type": type(exc).__name__,
        "module": type(exc).__module__,
        "message": str(exc),
        "traceback": "".join(traceback.format_exception(type(exc), exc, tb)),
        "frames": frames,
        "is_syntax_error": syntax is not None,
        "syntax_error": info,
    }


class LogRingBuffer:
    """Thread-safe bounded log storage with non-blocking asynchronous subscribers."""

    def __init__(self, maxlen: int = 5000, *, subscriber_queue_size: int = 256) -> None:
        if maxlen < 1 or subscriber_queue_size < 1:
            raise ValueError("buffer and subscriber queue sizes must be positive")
        self.maxlen = maxlen
        self._subscriber_queue_size = subscriber_queue_size
        self._entries: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._lock = threading.RLock()
        self._seq = 0
        self._dropped_count = 0
        self._secrets: set[str] = set()
        self._subscribers: dict[asyncio.Queue[dict[str, Any]], asyncio.AbstractEventLoop] = {}

    def add_secret(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._secrets.add(token)

    def scrub(self, value: Any) -> Any:
        if isinstance(value, str):
            result = _BEARER_RE.sub(r"\1[REDACTED]", value)
            result = _HF_RE.sub("[REDACTED]", result)
            with self._lock:
                for secret in self._secrets:
                    result = result.replace(secret, "[REDACTED]")
            return result
        if isinstance(value, dict):
            return {str(k): self.scrub(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.scrub(v) for v in value]
        return value

    def append(self, message: str, *, level: str = "INFO", source: str = "process", job_id: str | None = None,
               stage: str | None = None, trace_id: str | None = None, meta: dict[str, Any] | None = None,
               exception: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            if len(self._entries) == self.maxlen:
                self._dropped_count += 1
            entry = self.scrub({"seq": self._seq, "timestamp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                                "level": level.upper(), "source": source, "job_id": job_id, "stage": stage,
                                "trace_id": trace_id, "message": message, "meta": meta or {}, "exception": exception})
            self._entries.append(entry)
            subscribers = tuple(self._subscribers.items())
        for queue, loop in subscribers:
            def deliver(q: asyncio.Queue[dict[str, Any]] = queue, item: dict[str, Any] = entry) -> None:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(item)
                except asyncio.QueueFull:
                    pass
            try:
                loop.call_soon_threadsafe(deliver)
            except RuntimeError:
                self.unsubscribe(queue)
        return entry

    @property
    def oldest_seq(self) -> int:
        with self._lock:
            return self._entries[0]["seq"] if self._entries else self._seq + 1

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count

    @property
    def next_seq(self) -> int:
        with self._lock:
            return self._seq + 1

    def clear(self) -> int:
        with self._lock:
            self._entries.clear()
            return self._seq + 1

    def snapshot(self, after_seq: int = 0, limit: int = 200, level: str | None = None,
                 source: str | None = None, job_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            entries = [entry for entry in self._entries if entry["seq"] > after_seq
                       and (level is None or entry["level"] == level.upper())
                       and (source is None or entry["source"] == source)
                       and (job_id is None or entry["job_id"] == job_id)]
            clipped = entries[:max(0, limit)]
            next_seq = clipped[-1]["seq"] if clipped else after_seq
            return {"entries": [dict(entry) for entry in clipped], "next_seq": next_seq,
                    "oldest_seq": self._entries[0]["seq"] if self._entries else self._seq + 1,
                    "dropped_count": self._dropped_count, "truncated": len(entries) > len(clipped)}

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._subscriber_queue_size)
        with self._lock:
            self._subscribers[queue] = loop
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.pop(queue, None)


class RingBufferLogHandler(logging.Handler):
    def __init__(self, buffer: LogRingBuffer) -> None:
        super().__init__()
        self.buffer = buffer

    def emit(self, record: logging.LogRecord) -> None:
        try:
            exc = record.exc_info[1] if record.exc_info else None
            self.buffer.append(self.format(record), level=record.levelname,
                               source=getattr(record, "source", record.name),
                               job_id=getattr(record, "job_id", None), stage=getattr(record, "stage", None),
                               trace_id=getattr(record, "trace_id", None), meta=getattr(record, "meta", None),
                               exception=format_exception_detail(exc) if exc else None)
        except Exception:
            self.handleError(record)


class _StderrScrubFilter(logging.Filter):
    def __init__(self, buffer: LogRingBuffer) -> None:
        super().__init__()
        self.buffer = buffer

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self.buffer.scrub(record.getMessage())
        record.args = ()
        if record.exc_info:
            try:
                exception_text = logging.Formatter().formatException(record.exc_info)
            except Exception:
                exception_text = str(record.exc_info[1])
            record.exc_text = self.buffer.scrub(exception_text)
        elif record.exc_text:
            record.exc_text = self.buffer.scrub(record.exc_text)
        if record.stack_info:
            record.stack_info = self.buffer.scrub(record.stack_info)
        return True


class _TeeTextIO:
    def __init__(self, original: Any, buffer: LogRingBuffer, stream_name: str) -> None:
        self.original, self._log_buffer, self.stream_name = original, buffer, stream_name
        self._local = threading.local()
        self._pending = ""
        self._pending_lock = threading.Lock()

    def write(self, text: str) -> int:
        if getattr(self._local, "active", False):
            return self.original.write(text) if self.original is not None else len(text)
        self._local.active = True
        try:
            if self.original is not None:
                written = self.original.write(text)
                self.original.flush()
            else:
                written = len(text)
            with self._pending_lock:
                self._pending += text
                lines = self._pending.splitlines(keepends=True)
                self._pending = ""
                if lines and not lines[-1].endswith(("\n", "\r")):
                    self._pending, lines = lines.pop(), lines
                for line in lines:
                    if line.strip():
                        self._log_buffer.append(line.rstrip("\r\n"), level="ERROR" if self.stream_name == "stderr" else "INFO", source=self.stream_name)
            return written
        finally:
            self._local.active = False

    def flush(self) -> None:
        if self.original is not None:
            self.original.flush()
        with self._pending_lock:
            if self._pending.strip():
                self._log_buffer.append(self._pending.rstrip("\r\n"), level="ERROR" if self.stream_name == "stderr" else "INFO", source=self.stream_name)
                self._pending = ""

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


_PROCESS_BUFFER: LogRingBuffer | None = None
_INSTALL_LOCK = threading.Lock()


def get_process_log_buffer() -> LogRingBuffer:
    global _PROCESS_BUFFER
    with _INSTALL_LOCK:
        if _PROCESS_BUFFER is None:
            _PROCESS_BUFFER = LogRingBuffer()
        return _PROCESS_BUFFER


def install_process_logging(buffer: LogRingBuffer, secrets: tuple[str, ...] | list[str] = ()) -> None:
    global _PROCESS_BUFFER
    with _INSTALL_LOCK:
        _PROCESS_BUFFER = buffer
        for secret in secrets:
            buffer.add_secret(secret)
        root = logging.getLogger()
        handler = next((h for h in root.handlers if isinstance(h, RingBufferLogHandler) and h.buffer is buffer), None)
        if handler is None:
            handler = RingBufferLogHandler(buffer)
            handler.setFormatter(logging.Formatter("%(message)s"))
            root.addHandler(handler)
        if sys.__stderr__ is not None:
            stream = next((h for h in root.handlers if getattr(h, "_nirmal_stderr", False)), None)
            if stream is None:
                stream = logging.StreamHandler(sys.__stderr__)
                stream._nirmal_stderr = True  # type: ignore[attr-defined]
                stream.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
                root.addHandler(stream)
            for existing_filter in list(stream.filters):
                if isinstance(existing_filter, _StderrScrubFilter):
                    stream.removeFilter(existing_filter)
            stream.addFilter(_StderrScrubFilter(buffer))
        if not isinstance(sys.stdout, _TeeTextIO):
            sys.stdout = _TeeTextIO(sys.__stdout__, buffer, "stdout")  # type: ignore[assignment]
        else:
            sys.stdout._log_buffer = buffer
        if not isinstance(sys.stderr, _TeeTextIO):
            sys.stderr = _TeeTextIO(sys.__stderr__, buffer, "stderr")  # type: ignore[assignment]
        else:
            sys.stderr._log_buffer = buffer
        sys.excepthook = lambda typ, value, tb: _record_uncaught(buffer, value, tb, "main")
        if hasattr(threading, "excepthook"):
            threading.excepthook = lambda args: _record_uncaught(buffer, args.exc_value, args.exc_traceback, args.thread.name if args.thread else "thread")


def _record_uncaught(buffer: LogRingBuffer, exc: BaseException, tb: TracebackType | None, source: str) -> None:
    detail = format_exception_detail(exc)
    detail["traceback"] = buffer.scrub("".join(traceback.format_exception(type(exc), exc, tb)))
    buffer.append(f"Uncaught exception in {source}: {exc}", level="CRITICAL", source=source, exception=detail)
    if sys.__stderr__ is not None:
        try:
            sys.__stderr__.write(detail["traceback"])
            sys.__stderr__.flush()
        except Exception:
            pass


def install_asyncio_exception_handler(loop: asyncio.AbstractEventLoop, buffer: LogRingBuffer) -> None:
    def handler(_: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        if isinstance(exc, BaseException):
            buffer.append(str(context.get("message", "Unhandled asyncio exception")), level="ERROR", source="asyncio", exception=format_exception_detail(exc))
        else:
            buffer.append(str(context.get("message", "Unhandled asyncio exception")), level="ERROR", source="asyncio", meta={k: str(v) for k, v in context.items() if k != "exception"})
    loop.set_exception_handler(handler)
