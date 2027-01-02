"""Host-side isolated LTX restoration worker boundary.

Invokes a separately configured worker Python executable via ``subprocess.Popen``
using a bounded temp request/result directory and Nirmal-owned cache/temp
environment variables. Never imports ``torch``, ``numpy``, ``kukkiri``, or
``ltx_core`` into the FastAPI host process.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from nirmal.core.paths import resolve_temp_root

from .ltx_env import (
    DEFAULT_FORBIDDEN_WRITE_ROOTS,
    assert_writable_path_allowed,
    build_worker_env,
    check_ltx_weights_present,
    resolve_kukkiri_weights_dir,
)
from .ltx_protocol import (
    ColorOrder,
    LtxBounds,
    LtxWorkerError,
    LtxWorkerErrorCode,
    LtxWorkerRequest,
    LtxWorkerResult,
    LtxWorkerUnavailableError,
    SharedFrameRing,
    TensorDescriptor,
    extract_buffer_info,
    read_and_validate_tensor_file,
    validate_frame_buffer,
    validate_manifest_bytes,
    write_tensor_file,
)

logger = logging.getLogger(__name__)

DEFAULT_ENTRY_SCRIPT = Path(__file__).resolve().with_name("ltx_subprocess_entry.py")
_MAX_DAEMON_LINE_BYTES = 64 * 1024
_UNAVAILABLE_CODES = frozenset(
    {
        LtxWorkerErrorCode.DISABLED.value,
        LtxWorkerErrorCode.INTERPRETER_UNAVAILABLE.value,
        LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value,
        LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE.value,
    }
)
_RUNTIME_READY_SENTINEL = "NIRMAL_LTX_RUNTIME_READY"
_RUNTIME_PROBE_CACHE_LOCK = threading.Lock()
_RUNTIME_PROBE_CACHE: OrderedDict[str, tuple[float, tuple[str | None, str | None]]] = OrderedDict()
_RUNTIME_PROBE_KEY_LOCKS: dict[str, threading.Lock] = {}


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


@dataclass(frozen=True)
class LtxWorkerConfig:
    enabled: bool = False
    python_executable: str | Path | None = None
    weights_root: str | Path | None = None
    weights_version: str = "ltx-v1.2"
    cache_root: str | Path | None = None
    temp_root: str | Path | None = None
    device: str = "cuda"
    compile: bool = False
    timeout_seconds: float = 1200.0
    runtime_probe_timeout_seconds: float = 60.0
    kill_grace_seconds: float = 5.0
    forbidden_write_roots: tuple[str | Path, ...] = DEFAULT_FORBIDDEN_WRITE_ROOTS
    bounds: LtxBounds = field(default_factory=LtxBounds)
    entry_script: Path = DEFAULT_ENTRY_SCRIPT
    extra_env: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not _finite_number(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        if not _finite_number(self.runtime_probe_timeout_seconds) or self.runtime_probe_timeout_seconds <= 0:
            raise ValueError("runtime_probe_timeout_seconds must be greater than zero")
        if not _finite_number(self.kill_grace_seconds) or self.kill_grace_seconds < 0:
            raise ValueError("kill_grace_seconds must be non-negative")


@dataclass(frozen=True)
class LtxAvailability:
    available: bool
    code: str | None = None
    reason: str | None = None
    weights_dir: str | None = None
    missing_weights: tuple[str, ...] = ()


@dataclass(frozen=True)
class LtxRestorationResult:
    request_id: str
    data: bytes
    shape: tuple[int, int, int, int]
    dtype: str
    color_order: ColorOrder
    sha256: str
    runtime: dict[str, Any] = field(default_factory=dict)


class _BoundedPipeReader:
    """Drains a subprocess pipe continuously while capping retained bytes."""

    def __init__(self, stream: Any, max_bytes: int) -> None:
        self._stream = stream
        self._max_bytes = max_bytes
        self._chunks: list[bytes] = []
        self._captured = 0
        self._tail = bytearray()
        self.truncated = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                chunk = self._stream.read(4096)
                if not chunk:
                    break
                for line in chunk.decode("utf-8", errors="replace").splitlines():
                    if line.strip():
                        logger.warning("LTX worker stderr: %s", line[:4096], extra={"source": "worker"})
                self._tail.extend(chunk)
                if len(self._tail) > 4096:
                    del self._tail[: len(self._tail) - 4096]
                remaining = self._max_bytes - self._captured
                if remaining > 0:
                    slice_bytes = chunk[:remaining]
                    self._chunks.append(slice_bytes)
                    self._captured += len(slice_bytes)
                if len(chunk) > remaining:
                    self.truncated = True
        except OSError:
            pass
        finally:
            try:
                self._stream.close()
            except OSError:
                pass

    def join(self, timeout: float = 2.0) -> str:
        self._thread.join(timeout=timeout)
        return b"".join(self._chunks).decode("utf-8", errors="replace").strip()

    def tail(self) -> str:
        return bytes(self._tail).decode("utf-8", errors="replace").strip()

    @property
    def finished(self) -> bool:
        return not self._thread.is_alive()


def _terminate_process_tree(proc: subprocess.Popen[bytes], grace_seconds: float) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=max(1.0, grace_seconds),
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=max(0.2, grace_seconds))
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=grace_seconds)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            proc.kill()
    try:
        proc.wait(timeout=2.0)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _cleanup_work_dir(work_dir: Path) -> str | None:
    if not work_dir.exists():
        return None
    last_error: OSError | None = None
    for attempt in range(5):
        try:
            shutil.rmtree(work_dir)
            return None
        except OSError as exc:
            last_error = exc
            time.sleep(0.05 * (attempt + 1))
    return str(last_error) if last_error is not None else "unknown cleanup failure"


def _tail(text: str, limit: int = 2048) -> str:
    if len(text) <= limit:
        return text
    return text[-limit:]


def _resolve_roots(config: LtxWorkerConfig) -> tuple[Path, Path]:
    if config.cache_root is not None and config.temp_root is not None:
        return Path(config.cache_root), Path(config.temp_root)
    base = Path(resolve_temp_root())
    cache_root = Path(config.cache_root) if config.cache_root is not None else base / "ltx-cache"
    temp_root = Path(config.temp_root) if config.temp_root is not None else base / "ltx-requests"
    return cache_root, temp_root


def _runtime_probe_cache_key(config: LtxWorkerConfig) -> str:
    """Hash the effective interpreter and import environment without retaining secrets."""
    try:
        script = config.entry_script.stat()
        with config.entry_script.open("rb") as handle:
            script_digest = hashlib.file_digest(handle, "sha256").hexdigest()
        script_identity = (str(config.entry_script), script.st_mtime_ns, script.st_size, script_digest)
    except OSError:
        script_identity = (str(config.entry_script), None, None, None)
    try:
        interpreter = Path(config.python_executable).stat() if config.python_executable is not None else None
        interpreter_identity = (
            str(config.python_executable),
            interpreter.st_mtime_ns if interpreter is not None else None,
            interpreter.st_size if interpreter is not None else None,
        )
    except OSError:
        interpreter_identity = (str(config.python_executable), None, None)
    host_environment = hashlib.sha256(
        repr(tuple(sorted(os.environ.items()))).encode("utf-8", errors="replace")
    ).hexdigest()
    material = (
        interpreter_identity,
        script_identity,
        str(config.weights_root),
        str(config.cache_root),
        str(config.temp_root),
        config.weights_version,
        config.runtime_probe_timeout_seconds,
        config.kill_grace_seconds,
        tuple(str(root) for root in config.forbidden_write_roots),
        tuple((item.name, getattr(config.bounds, item.name)) for item in fields(config.bounds)),
        tuple(sorted((str(key), str(value)) for key, value in (config.extra_env or {}).items())),
        host_environment,
    )
    return hashlib.sha256(repr(material).encode("utf-8", errors="replace")).hexdigest()


def _cached_runtime_probe(key: str, now: float) -> tuple[str | None, str | None] | None:
    with _RUNTIME_PROBE_CACHE_LOCK:
        cached = _RUNTIME_PROBE_CACHE.get(key)
        if cached is None:
            return None
        expires_at, result = cached
        if expires_at <= now:
            _RUNTIME_PROBE_CACHE.pop(key, None)
            return None
        _RUNTIME_PROBE_CACHE.move_to_end(key)
        return result


def _store_runtime_probe(key: str, result: tuple[str | None, str | None], now: float) -> None:
    # Positive readiness is reused briefly across API clients. Negative results have
    # a short TTL so a transient import/timeout/configuration failure is retried.
    ttl = 60.0 if result[0] is None else 2.0
    with _RUNTIME_PROBE_CACHE_LOCK:
        _RUNTIME_PROBE_CACHE[key] = (now + ttl, result)
        _RUNTIME_PROBE_CACHE.move_to_end(key)
        expired = [cache_key for cache_key, (expiry, _) in _RUNTIME_PROBE_CACHE.items() if expiry <= now]
        for cache_key in expired:
            _RUNTIME_PROBE_CACHE.pop(cache_key, None)
        while len(_RUNTIME_PROBE_CACHE) > 128:
            expired_key = next(iter(_RUNTIME_PROBE_CACHE))
            _RUNTIME_PROBE_CACHE.pop(expired_key)
        for stale_key in tuple(_RUNTIME_PROBE_KEY_LOCKS):
            if stale_key not in _RUNTIME_PROBE_CACHE and not _RUNTIME_PROBE_KEY_LOCKS[stale_key].locked():
                _RUNTIME_PROBE_KEY_LOCKS.pop(stale_key, None)
        while len(_RUNTIME_PROBE_KEY_LOCKS) > 128:
            removable = next(
                (cache_key for cache_key, lock in _RUNTIME_PROBE_KEY_LOCKS.items() if not lock.locked()),
                None,
            )
            if removable is None:
                break
            _RUNTIME_PROBE_KEY_LOCKS.pop(removable, None)


def _runtime_probe_key_lock(key: str) -> threading.Lock:
    with _RUNTIME_PROBE_CACHE_LOCK:
        lock = _RUNTIME_PROBE_KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _RUNTIME_PROBE_KEY_LOCKS[key] = lock
        return lock


class LtxWorkerClient:
    """Executes isolated LTX restoration requests in a separate Python process."""

    def __init__(self, config: LtxWorkerConfig) -> None:
        self.config = config
        self._runtime_probe_lock = threading.Lock()
        self._active_daemon: LtxWorkerDaemon | None = None

    def persistent_session(self) -> LtxWorkerDaemon:
        """Return a context manager that keeps one worker process warm for a job."""
        return LtxWorkerDaemon(self)

    def check_availability(
        self,
        *,
        adapter_path: str | Path | None = None,
        lora_modules: list[tuple[str | Path, float]] | tuple[tuple[str | Path, float], ...] | None = None,
        probe_runtime: bool = True,
    ) -> LtxAvailability:
        availability = self._check_configuration_availability(
            adapter_path=adapter_path,
            lora_modules=lora_modules,
        )
        if not availability.available or not probe_runtime:
            return availability

        code, reason = self._probe_runtime()
        if code is not None:
            return LtxAvailability(
                available=False,
                code=code,
                reason=reason,
                weights_dir=availability.weights_dir,
                missing_weights=availability.missing_weights,
            )
        return availability

    def _check_configuration_availability(
        self,
        *,
        adapter_path: str | Path | None = None,
        lora_modules: list[tuple[str | Path, float]] | tuple[tuple[str | Path, float], ...] | None = None,
    ) -> LtxAvailability:
        """Check local configuration and read-only weight presence without importing runtime code."""
        cfg = self.config
        if not cfg.enabled:
            return LtxAvailability(
                available=False,
                code=LtxWorkerErrorCode.DISABLED.value,
                reason="LTX worker is disabled in configuration.",
            )
        if cfg.python_executable is None or not str(cfg.python_executable).strip():
            return LtxAvailability(
                available=False,
                code=LtxWorkerErrorCode.INTERPRETER_UNAVAILABLE.value,
                reason="No isolated worker Python executable is configured.",
            )
        python_path = Path(cfg.python_executable)
        if not python_path.is_absolute() or not python_path.is_file():
            return LtxAvailability(
                available=False,
                code=LtxWorkerErrorCode.INTERPRETER_UNAVAILABLE.value,
                reason=f"Configured worker Python executable does not exist: {python_path}",
            )
        if not cfg.entry_script.is_file():
            return LtxAvailability(
                available=False,
                code=LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value,
                reason=f"LTX worker entrypoint script is missing: {cfg.entry_script}",
            )
        if cfg.weights_root is None or not str(cfg.weights_root).strip():
            return LtxAvailability(
                available=False,
                code=LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE.value,
                reason="No read-only weights_root is configured for the LTX worker.",
            )
        weights_root = Path(cfg.weights_root)
        if not weights_root.is_absolute() or not weights_root.is_dir():
            return LtxAvailability(
                available=False,
                code=LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE.value,
                reason=f"Configured read-only weights_root does not exist: {weights_root}",
            )

        weights_dir = resolve_kukkiri_weights_dir(weights_root, cfg.weights_version)
        module_paths = [Path(item[0]) for item in (lora_modules or ())]
        selected_adapter = adapter_path or (module_paths[0] if module_paths else None)
        present, missing = check_ltx_weights_present(
            weights_dir, cfg.weights_version, adapter_path=selected_adapter
        )
        missing = [*missing, *(str(path) for path in module_paths if not path.is_file())]
        if adapter_path is not None and Path(adapter_path) not in module_paths and not Path(adapter_path).is_file():
            missing.append(str(adapter_path))
        if not present or missing:
            return LtxAvailability(
                available=False,
                code=LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE.value,
                reason=f"Required LTX weights are missing under {weights_dir}.",
                weights_dir=str(weights_dir),
                missing_weights=tuple(missing),
            )

        cache_root, temp_root = _resolve_roots(cfg)
        try:
            assert_writable_path_allowed(
                cache_root,
                label="cache_root",
                weights_root=weights_root,
                forbidden_roots=cfg.forbidden_write_roots,
            )
            assert_writable_path_allowed(
                temp_root,
                label="temp_root",
                weights_root=weights_root,
                forbidden_roots=cfg.forbidden_write_roots,
            )
        except LtxWorkerError as exc:
            return LtxAvailability(
                available=False,
                code=exc.code,
                reason=exc.message,
                weights_dir=str(weights_dir),
            )

        return LtxAvailability(available=True, weights_dir=str(weights_dir))

    def _probe_runtime(self) -> tuple[str | None, str | None]:
        """Verify runtime imports in a bounded subprocess using the same executable path as restore."""
        with self._runtime_probe_lock:
            cfg = self.config
            assert cfg.python_executable is not None
            assert cfg.weights_root is not None
            key = _runtime_probe_cache_key(cfg)
            cached = _cached_runtime_probe(key, time.monotonic())
            if cached is not None:
                return cached

            with _runtime_probe_key_lock(key):
                cached = _cached_runtime_probe(key, time.monotonic())
                if cached is not None:
                    return cached

                result = self._run_runtime_probe(cfg)
                _store_runtime_probe(key, result, time.monotonic())
                return result

    def _run_runtime_probe(self, cfg: LtxWorkerConfig) -> tuple[str | None, str | None]:
        _, temp_root = _resolve_roots(cfg)
        probe_work_dir: Path | None = None
        proc: subprocess.Popen[bytes] | None = None
        stdout_reader: _BoundedPipeReader | None = None
        stderr_reader: _BoundedPipeReader | None = None
        readers_joined = False
        result: tuple[str | None, str | None] = (
            LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value,
            "The configured worker runtime check did not complete.",
        )
        try:
            temp_root.mkdir(parents=True, exist_ok=True)
            probe_work_dir = Path(tempfile.mkdtemp(prefix="ltx_probe_", dir=str(temp_root)))
            try:
                env = build_worker_env(
                    work_dir=probe_work_dir,
                    cache_root=probe_work_dir / "cache",
                    weights_root=Path(cfg.weights_root),
                    forbidden_roots=cfg.forbidden_write_roots,
                    extra_env=cfg.extra_env,
                )
            except LtxWorkerError as exc:
                result = (exc.code, exc.message)
            else:
                command = [
                    str(Path(cfg.python_executable)),
                    str(cfg.entry_script),
                    "--check-runtime",
                ]
                popen_kwargs: dict[str, Any] = {
                    "cwd": str(probe_work_dir),
                    "env": env,
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.PIPE,
                    "shell": False,
                }
                if os.name == "nt":
                    popen_kwargs["creationflags"] = (
                        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                        | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    )
                else:
                    popen_kwargs["start_new_session"] = True
                try:
                    proc = subprocess.Popen(command, **popen_kwargs)
                except OSError as exc:
                    result = (
                        LtxWorkerErrorCode.INTERPRETER_UNAVAILABLE.value,
                        f"Failed to launch the configured worker interpreter: {exc}",
                    )
                else:
                    stdout_reader = _BoundedPipeReader(proc.stdout, cfg.bounds.max_output_capture_bytes)
                    stderr_reader = _BoundedPipeReader(proc.stderr, cfg.bounds.max_output_capture_bytes)
                    deadline = time.monotonic() + cfg.runtime_probe_timeout_seconds
                    timed_out = False
                    while proc.poll() is None:
                        if time.monotonic() >= deadline:
                            timed_out = True
                            _terminate_process_tree(proc, cfg.kill_grace_seconds)
                            break
                        time.sleep(0.05)

                    try:
                        returncode = proc.wait(timeout=max(1.0, cfg.kill_grace_seconds + 0.5))
                    except subprocess.TimeoutExpired:
                        _terminate_process_tree(proc, cfg.kill_grace_seconds)
                        try:
                            returncode = proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            try:
                                proc.kill()
                            except OSError:
                                pass
                            try:
                                returncode = proc.wait(timeout=2.0)
                            except subprocess.TimeoutExpired:
                                returncode = None
                    stdout = stdout_reader.join()
                    stderr = stderr_reader.join()
                    readers_joined = True
                    if timed_out:
                        result = (
                            LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value,
                            f"LTX runtime import check timed out after {cfg.runtime_probe_timeout_seconds:.2f} seconds.",
                        )
                    elif not stdout_reader.finished or not stderr_reader.finished:
                        result = (
                            LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value,
                            "LTX runtime import check left an output pipe open after the worker exited.",
                        )
                    elif returncode == 0 and (
                        _RUNTIME_READY_SENTINEL in stdout.splitlines()
                        or _RUNTIME_READY_SENTINEL in stdout_reader.tail().splitlines()
                    ):
                        result = (None, None)
                    elif returncode is None:
                        result = (
                            LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value,
                            "LTX runtime import check could not be stopped after its bounded wait.",
                        )
                    else:
                        detail = _tail(stderr or stderr_reader.tail() or stdout or stdout_reader.tail(), 1024)
                        if returncode == 0:
                            detail = "The runtime check exited successfully without its readiness marker."
                        result = (
                            LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value,
                            detail or "The configured worker interpreter could not import the LTX runtime.",
                        )
        except LtxWorkerError as exc:
            result = (exc.code, exc.message)
        except OSError as exc:
            result = (
                (
                    LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN.value
                    if probe_work_dir is None
                    else LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value
                ),
                f"Failed to prepare the configured worker runtime check: {exc}",
            )
        finally:
            if proc is not None and proc.poll() is None:
                _terminate_process_tree(proc, cfg.kill_grace_seconds)
            if not readers_joined:
                if stdout_reader is not None:
                    stdout_reader.join(timeout=1.0)
                if stderr_reader is not None:
                    stderr_reader.join(timeout=1.0)
            if probe_work_dir is not None:
                cleanup_error = _cleanup_work_dir(probe_work_dir)
                if cleanup_error:
                    message = "Temporary runtime-probe cleanup failed; check the configured temp root."
                    result = (
                        LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value if result[0] is None else result[0],
                        f"{result[1]}. {message}" if result[1] else message,
                    )
        return result

    def detect_mosaic(
        self,
        frame_rgb: Any,
        *,
        threshold: float = 0.35,
        timeout_seconds: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        """Run a verified RF-DETR mosaic scan in the warm worker process."""
        if self._active_daemon is not None:
            return self._active_daemon.detect_mosaic(
                frame_rgb,
                threshold=threshold,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
            )
        with self.persistent_session() as daemon:
            return daemon.detect_mosaic(
                frame_rgb,
                threshold=threshold,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
            )

    def restore(
        self,
        crops: Any,
        *,
        crops_shape: tuple[int, int, int, int] | None = None,
        crops_dtype: str | None = None,
        input_color_order: ColorOrder = "RGB",
        lead: Any = None,
        lead_shape: tuple[int, int, int, int] | None = None,
        lead_dtype: str | None = None,
        lead_color_order: ColorOrder | None = None,
        output_color_order: ColorOrder = "RGB",
        strength: float = 1.05,
        adapter_path: str | Path | None = None,
        lora_strength: float | None = None,
        lora_modules: list[tuple[str | Path, float]] | tuple[tuple[str | Path, float], ...] | None = None,
        gpu_memory_cap_percent: int | None = None,
        resident_blocks: int | None = None,
        map_blocks: bool = False,
        low_memory: bool = False,
        timeout_seconds: float | None = None,
        cancel_event: threading.Event | None = None,
        request_id: str | None = None,
    ) -> LtxRestorationResult:
        cfg = self.config
        # The actual request process performs its own runtime import. Keep this
        # preflight cheap so direct callers still exercise that real process path.
        availability = self.check_availability(
            adapter_path=adapter_path,
            lora_modules=lora_modules,
            probe_runtime=False,
        )
        if not availability.available:
            if availability.code == LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN.value:
                raise LtxWorkerError(
                    availability.reason or "Configured cache/temp path is forbidden",
                    code=availability.code,
                )
            raise LtxWorkerUnavailableError(
                availability.reason or "LTX worker is unavailable",
                code=availability.code or LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value,
                details={
                    "weights_dir": availability.weights_dir,
                    "missing_weights": list(availability.missing_weights),
                },
            )

        if lora_strength is not None and (
            not _finite_number(lora_strength) or not 0.0 <= float(lora_strength) <= 2.0
        ):
            raise LtxWorkerError(
                "lora_strength must be finite and in [0, 2]",
                code=LtxWorkerErrorCode.INVALID_REQUEST,
            )

        if gpu_memory_cap_percent is not None and (
            type(gpu_memory_cap_percent) is not int or not 1 <= gpu_memory_cap_percent <= 90
        ):
            raise LtxWorkerError(
                "gpu_memory_cap_percent must be an integer in [1, 90]",
                code=LtxWorkerErrorCode.INVALID_REQUEST,
            )

        effective_timeout = cfg.timeout_seconds if timeout_seconds is None else timeout_seconds
        if not _finite_number(effective_timeout) or effective_timeout <= 0:
            raise LtxWorkerError(
                "timeout_seconds must be greater than zero",
                code=LtxWorkerErrorCode.INVALID_REQUEST,
            )

        if cancel_event is not None and cancel_event.is_set():
            raise LtxWorkerError(
                "LTX restoration request was cancelled before launch",
                code=LtxWorkerErrorCode.CANCELLED,
            )

        resolved_adapter: str | None = None
        if adapter_path is not None:
            adapter = Path(adapter_path)
            if not adapter.is_absolute() or not adapter.is_file():
                raise LtxWorkerUnavailableError(
                    f"Configured adapter file does not exist: {adapter}",
                    code=LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE,
                )
            resolved_adapter = str(adapter.resolve())

        resolved_lora_modules: list[tuple[str, float]] = []
        for index, module in enumerate(lora_modules or ()):
            if not isinstance(module, (tuple, list)) or len(module) != 2:
                raise LtxWorkerError(
                    f"lora_modules[{index}] must be a (path, strength) pair",
                    code=LtxWorkerErrorCode.INVALID_REQUEST,
                )
            raw_path, raw_strength = module
            if not isinstance(raw_path, (str, Path)):
                raise LtxWorkerError(
                    f"lora_modules[{index}] path must be a string or Path",
                    code=LtxWorkerErrorCode.INVALID_REQUEST,
                )
            module_path = Path(raw_path).expanduser()
            if not module_path.is_absolute() or not module_path.is_file():
                raise LtxWorkerUnavailableError(
                    f"Configured LoRA module file does not exist: {module_path}",
                    code=LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE,
                )
            if not _finite_number(raw_strength) or not 0.0 <= float(raw_strength) <= 2.0:
                raise LtxWorkerError(
                    f"lora_modules[{index}] strength must be finite and in [0, 2]",
                    code=LtxWorkerErrorCode.INVALID_REQUEST,
                )
            normalized_path = str(module_path.resolve())
            if any(os.path.normcase(existing) == os.path.normcase(normalized_path) for existing, _ in resolved_lora_modules):
                raise LtxWorkerError(
                    "lora_modules must not contain duplicate adapter paths",
                    code=LtxWorkerErrorCode.INVALID_REQUEST,
                )
            resolved_lora_modules.append((normalized_path, float(raw_strength)))
        if resolved_adapter is not None and (lora_modules or lora_strength is not None) and all(
            os.path.normcase(path) != os.path.normcase(resolved_adapter)
            for path, _ in resolved_lora_modules
        ):
            resolved_lora_modules.append(
                (resolved_adapter, float(strength if lora_strength is None else lora_strength))
            )

        crops_bytes, resolved_crops_shape, resolved_crops_dtype = extract_buffer_info(
            crops, shape=crops_shape, dtype=crops_dtype
        )
        validate_frame_buffer(
            crops_bytes,
            shape=resolved_crops_shape,
            dtype=resolved_crops_dtype,
            color_order=input_color_order,
            bounds=cfg.bounds,
            expected_dtype="uint8",
            error_code=LtxWorkerErrorCode.INVALID_REQUEST,
        )

        lead_bytes: bytes | None = None
        resolved_lead_shape: tuple[int, int, int, int] | None = None
        resolved_lead_dtype: str | None = None
        effective_lead_order: ColorOrder = input_color_order if lead_color_order is None else lead_color_order
        if lead is not None:
            lead_bytes, resolved_lead_shape, resolved_lead_dtype = extract_buffer_info(
                lead, shape=lead_shape, dtype=lead_dtype
            )
            validate_frame_buffer(
                lead_bytes,
                shape=resolved_lead_shape,
                dtype=resolved_lead_dtype,
                color_order=effective_lead_order,
                bounds=cfg.bounds,
                expected_dtype="uint8",
                error_code=LtxWorkerErrorCode.INVALID_REQUEST,
            )
            if resolved_lead_shape[1:] != resolved_crops_shape[1:]:
                raise LtxWorkerError(
                    f"lead spatial shape {resolved_lead_shape[1:]} does not match crops {resolved_crops_shape[1:]}",
                    code=LtxWorkerErrorCode.INVALID_REQUEST,
                )

        if output_color_order not in ("RGB", "BGR"):
            raise LtxWorkerError(
                f"output_color_order must be 'RGB' or 'BGR', got {output_color_order!r}",
                code=LtxWorkerErrorCode.INVALID_REQUEST,
            )

        req_id = request_id or uuid.uuid4().hex
        weights_root = Path(cfg.weights_root).resolve()  # type: ignore[arg-type]
        cache_root, temp_root = _resolve_roots(cfg)
        assert_writable_path_allowed(
            cache_root,
            label="cache_root",
            weights_root=weights_root,
            forbidden_roots=cfg.forbidden_write_roots,
        )
        assert_writable_path_allowed(
            temp_root,
            label="temp_root",
            weights_root=weights_root,
            forbidden_roots=cfg.forbidden_write_roots,
        )
        temp_root.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix=f"ltx_{req_id[:8]}_", dir=str(temp_root)))
        shared_ring: SharedFrameRing | None = None

        try:
            env = build_worker_env(
                work_dir=work_dir,
                cache_root=cache_root,
                weights_root=weights_root,
                forbidden_roots=cfg.forbidden_write_roots,
                extra_env=cfg.extra_env,
            )

            crops_shared_dict: dict[str, object] | None = None
            lead_shared_dict: dict[str, object] | None = None
            # The built-in entry understands shared descriptors. User supplied
            # legacy scripts keep their established file transport contract.
            use_shared_memory = Path(cfg.entry_script).resolve(strict=False) == DEFAULT_ENTRY_SCRIPT.resolve()
            if use_shared_memory:
                try:
                    slot_capacity = max(len(crops_bytes), len(lead_bytes) if lead_bytes is not None else 1)
                    shared_ring = SharedFrameRing(slot_count=2, slot_capacity=slot_capacity)
                    crops_shared_dict = shared_ring.publish(
                        0,
                        crops_bytes,
                        shape=resolved_crops_shape,
                        dtype="uint8",
                    ).to_dict()
                    if lead_bytes is not None and resolved_lead_shape is not None:
                        lead_shared_dict = shared_ring.publish(
                            1,
                            lead_bytes,
                            shape=resolved_lead_shape,
                            dtype="uint8",
                        ).to_dict()
                except Exception as allocation_error:
                    if shared_ring is not None:
                        try:
                            shared_ring.cleanup()
                        except Exception as cleanup_error:
                            raise LtxWorkerError(
                                "Shared-memory allocation failed and its segment could not be cleaned up.",
                                code=LtxWorkerErrorCode.CLEANUP_FAILED,
                                details={"allocation_error": str(allocation_error), "cleanup_error": str(cleanup_error)},
                            ) from cleanup_error
                        shared_ring = None
                    crops_shared_dict = None
                    lead_shared_dict = None

            # Allocate input artifacts only when SHM is unavailable. A descriptor
            # still carries the layout and digest for the worker's SHM validation.
            if crops_shared_dict is None:
                crops_desc = write_tensor_file(
                    work_dir,
                    "crops.bin",
                    crops_bytes,
                    shape=resolved_crops_shape,
                    dtype="uint8",
                    color_order=input_color_order,
                    bounds=cfg.bounds,
                )
                lead_desc = (
                    write_tensor_file(
                        work_dir,
                        "lead.bin",
                        lead_bytes,
                        shape=resolved_lead_shape,
                        dtype="uint8",
                        color_order=effective_lead_order,
                        bounds=cfg.bounds,
                    )
                    if lead_bytes is not None and resolved_lead_shape is not None
                    else None
                )
            else:
                crops_desc = TensorDescriptor(
                    file="crops.bin",
                    shape=resolved_crops_shape,
                    dtype="uint8",
                    color_order=input_color_order,
                    byte_length=len(crops_bytes),
                    sha256=hashlib.sha256(crops_bytes).hexdigest(),
                )
                lead_desc = (
                    TensorDescriptor(
                        file="lead.bin",
                        shape=resolved_lead_shape,
                        dtype="uint8",
                        color_order=effective_lead_order,
                        byte_length=len(lead_bytes),
                        sha256=hashlib.sha256(lead_bytes).hexdigest(),
                    )
                    if lead_bytes is not None and resolved_lead_shape is not None
                    else None
                )

            try:
                request = LtxWorkerRequest(
                    request_id=req_id,
                    weights_root=str(weights_root),
                    weights_version=cfg.weights_version,
                    adapter_path=resolved_adapter,
                    lora_strength=lora_strength,
                    lora_modules=resolved_lora_modules,
                    gpu_memory_cap_percent=gpu_memory_cap_percent,
                    device=cfg.device,
                    compile=cfg.compile,
                    strength=strength,
                    resident_blocks=resident_blocks,
                    map_blocks=map_blocks,
                    low_memory=low_memory,
                    crops=crops_desc,
                    lead=lead_desc,
                    crops_shared=crops_shared_dict,
                    lead_shared=lead_shared_dict,
                    output_color_order=output_color_order,
                    expected_output_shape=resolved_crops_shape,
                    expected_output_dtype="uint8",
                    max_tensor_bytes=cfg.bounds.max_tensor_bytes,
                    max_manifest_bytes=cfg.bounds.max_manifest_bytes,
                )
            except ValidationError as exc:
                raise LtxWorkerError(
                    f"Invalid LTX worker request: {exc}",
                    code=LtxWorkerErrorCode.INVALID_REQUEST,
                ) from exc

            request_bytes = json.dumps(
                request.model_dump(mode="json"),
                ensure_ascii=True,
                separators=(",", ":"),
            ).encode("utf-8")
            if len(request_bytes) > cfg.bounds.max_manifest_bytes:
                raise LtxWorkerError(
                    f"Request manifest exceeds max_manifest_bytes ({len(request_bytes)})",
                    code=LtxWorkerErrorCode.INVALID_REQUEST,
                )
            request_path = work_dir / "request.json"
            request_path.write_bytes(request_bytes)

            if self._active_daemon is not None:
                return self._restore_via_daemon(
                    work_dir=work_dir,
                    request_path=request_path,
                    result_file=request.result_file,
                    request_id=req_id,
                    expected_shape=resolved_crops_shape,
                    output_color_order=output_color_order,
                    timeout_seconds=effective_timeout,
                    cancel_event=cancel_event,
                )

            command = [
                str(Path(cfg.python_executable)),  # type: ignore[arg-type]
                str(cfg.entry_script),
                "--request",
                str(request_path),
            ]
            popen_kwargs: dict[str, Any] = {
                "cwd": str(work_dir),
                "env": env,
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "shell": False,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = (
                    getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )

            else:
                popen_kwargs["start_new_session"] = True

            try:
                proc = subprocess.Popen(command, **popen_kwargs)
            except OSError as exc:
                raise LtxWorkerUnavailableError(
                    f"Failed to launch worker interpreter {cfg.python_executable}: {exc}",
                    code=LtxWorkerErrorCode.INTERPRETER_UNAVAILABLE,
                ) from exc

            stdout_reader = _BoundedPipeReader(proc.stdout, cfg.bounds.max_output_capture_bytes)
            stderr_reader = _BoundedPipeReader(proc.stderr, cfg.bounds.max_output_capture_bytes)
            deadline = time.monotonic() + effective_timeout

            try:
                while proc.poll() is None:
                    if cancel_event is not None and cancel_event.is_set():
                        _terminate_process_tree(proc, cfg.kill_grace_seconds)
                        stdout_tail = _tail(stdout_reader.join())
                        stderr_tail = _tail(stderr_reader.join())
                        raise LtxWorkerError(
                            f"LTX worker request {req_id} was cancelled",
                            code=LtxWorkerErrorCode.CANCELLED,
                            details={
                                "request_id": req_id,
                                "stdout_tail": stdout_tail,
                                "stderr_tail": stderr_tail,
                            },
                        )
                    if time.monotonic() >= deadline:
                        _terminate_process_tree(proc, cfg.kill_grace_seconds)
                        stdout_tail = _tail(stdout_reader.join())
                        stderr_tail = _tail(stderr_reader.join())
                        raise LtxWorkerError(
                            f"LTX worker request {req_id} timed out after {effective_timeout:.2f}s",
                            code=LtxWorkerErrorCode.TIMEOUT,
                            retryable=True,
                            details={
                                "request_id": req_id,
                                "timeout_seconds": effective_timeout,
                                "stdout_tail": stdout_tail,
                                "stderr_tail": stderr_tail,
                            },
                        )
                    time.sleep(0.05)
            except BaseException:
                if proc.poll() is None:
                    _terminate_process_tree(proc, cfg.kill_grace_seconds)
                stdout_reader.join(timeout=1.0)
                stderr_reader.join(timeout=1.0)
                raise

            returncode = proc.wait()
            stdout_tail = _tail(stdout_reader.join())
            stderr_tail = _tail(stderr_reader.join())
            result_path = work_dir / request.result_file

            if not result_path.is_file():
                raise LtxWorkerError(
                    f"LTX worker exited with code {returncode} without writing a result manifest",
                    code=LtxWorkerErrorCode.SUBPROCESS_FAILED,
                    details={
                        "request_id": req_id,
                        "exit_code": returncode,
                        "stdout_tail": stdout_tail,
                        "stderr_tail": stderr_tail,
                        "stdout_truncated": stdout_reader.truncated,
                        "stderr_truncated": stderr_reader.truncated,
                    },
                )

            raw_result = validate_manifest_bytes(
                result_path,
                max_bytes=cfg.bounds.max_manifest_bytes,
                error_code=LtxWorkerErrorCode.PROTOCOL_ERROR,
            )
            try:
                parsed_result = LtxWorkerResult.model_validate_json(raw_result)
            except (UnicodeDecodeError, ValueError, ValidationError) as exc:
                raise LtxWorkerError(
                    f"LTX worker wrote an invalid result manifest: {exc}",
                    code=LtxWorkerErrorCode.PROTOCOL_ERROR,
                    details={
                        "request_id": req_id,
                        "exit_code": returncode,
                        "stderr_tail": stderr_tail,
                    },
                ) from exc

            if parsed_result.request_id != req_id:
                raise LtxWorkerError(
                    f"LTX worker result request_id mismatch: {parsed_result.request_id!r} != {req_id!r}",
                    code=LtxWorkerErrorCode.PROTOCOL_ERROR,
                )

            if not parsed_result.ok:
                code = parsed_result.error_code or LtxWorkerErrorCode.SUBPROCESS_FAILED.value
                message = parsed_result.error_message or f"LTX worker failed with code {code}"
                details = {
                    "request_id": req_id,
                    "exit_code": returncode,
                    "runtime": parsed_result.runtime,
                    "stderr_tail": stderr_tail,
                }
                if code in _UNAVAILABLE_CODES:
                    raise LtxWorkerUnavailableError(message, code=code, details=details)
                raise LtxWorkerError(message, code=code, details=details)

            if returncode != 0:
                raise LtxWorkerError(
                    f"LTX worker reported ok=true but exited with non-zero code {returncode}",
                    code=LtxWorkerErrorCode.PROTOCOL_ERROR,
                    details={"request_id": req_id, "exit_code": returncode, "stderr_tail": stderr_tail},
                )

            assert parsed_result.output is not None
            output_bytes = read_and_validate_tensor_file(
                work_dir,
                parsed_result.output,
                expected_shape=resolved_crops_shape,
                expected_dtype="uint8",
                expected_color_order=output_color_order,
                bounds=cfg.bounds,
                error_code=LtxWorkerErrorCode.INVALID_RESPONSE,
            )

            return LtxRestorationResult(
                request_id=req_id,
                data=output_bytes,
                shape=parsed_result.output.shape,
                dtype=parsed_result.output.dtype,
                color_order=parsed_result.output.color_order,
                sha256=parsed_result.output.sha256,
                runtime=parsed_result.runtime,
            )
        finally:
            active_exc = sys.exc_info()[1]
            shm_cleanup_error: Exception | None = None
            if shared_ring is not None:
                try:
                    shared_ring.cleanup()
                except Exception as exc:
                    shm_cleanup_error = exc
            cleanup_error = _cleanup_work_dir(work_dir)
            if shm_cleanup_error is not None:
                if active_exc is None:
                    raise LtxWorkerError(
                        "LTX shared-memory input could not be unlinked and closed.",
                        code=LtxWorkerErrorCode.CLEANUP_FAILED,
                        details={"request_id": req_id, "cleanup_error": str(shm_cleanup_error)},
                    ) from shm_cleanup_error
                logger.warning(
                    "LTX shared-memory cleanup failed for request %s while handling %s: %s",
                    req_id,
                    type(active_exc).__name__,
                    shm_cleanup_error,
                )
            if cleanup_error is not None:
                if active_exc is None:
                    raise LtxWorkerError(
                        "LTX worker request files could not be removed from temporary storage.",
                        code=LtxWorkerErrorCode.CLEANUP_FAILED,
                        details={"request_id": req_id},
                    )
                logger.warning(
                    "LTX temp directory cleanup failed for request %s while handling %s: %s",
                    req_id,
                    type(active_exc).__name__,
                    cleanup_error,
                )


    def _restore_via_daemon(
        self,
        *,
        work_dir: Path,
        request_path: Path,
        result_file: str,
        request_id: str,
        expected_shape: tuple[int, int, int, int],
        output_color_order: ColorOrder,
        timeout_seconds: float,
        cancel_event: threading.Event | None,
    ) -> LtxRestorationResult:
        cfg = self.config
        assert self._active_daemon is not None
        returncode = self._active_daemon._execute(
            request_path,
            request_id=request_id,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
        )
        result_path = work_dir / result_file
        stderr_tail = self._active_daemon.stderr_tail
        if not result_path.is_file():
            raise LtxWorkerError(
                "LTX daemon did not write a result manifest",
                code=LtxWorkerErrorCode.SUBPROCESS_FAILED,
                details={"request_id": request_id, "exit_code": returncode, "stderr_tail": stderr_tail},
            )
        raw_result = validate_manifest_bytes(
            result_path,
            max_bytes=cfg.bounds.max_manifest_bytes,
            error_code=LtxWorkerErrorCode.PROTOCOL_ERROR,
        )
        try:
            parsed_result = LtxWorkerResult.model_validate_json(raw_result)
        except (UnicodeDecodeError, ValueError, ValidationError) as exc:
            raise LtxWorkerError(
                f"LTX daemon wrote an invalid result manifest: {exc}",
                code=LtxWorkerErrorCode.PROTOCOL_ERROR,
                details={"request_id": request_id, "exit_code": returncode, "stderr_tail": stderr_tail},
            ) from exc
        if parsed_result.request_id != request_id:
            raise LtxWorkerError(
                f"LTX daemon result request_id mismatch: {parsed_result.request_id!r} != {request_id!r}",
                code=LtxWorkerErrorCode.PROTOCOL_ERROR,
            )
        if not parsed_result.ok:
            code = parsed_result.error_code or LtxWorkerErrorCode.SUBPROCESS_FAILED.value
            message = parsed_result.error_message or f"LTX daemon failed with code {code}"
            details = {"request_id": request_id, "exit_code": returncode, "runtime": parsed_result.runtime, "stderr_tail": stderr_tail}
            if code in _UNAVAILABLE_CODES:
                raise LtxWorkerUnavailableError(message, code=code, details=details)
            raise LtxWorkerError(message, code=code, details=details)
        if returncode != 0:
            raise LtxWorkerError(
                f"LTX daemon reported ok=true but returned worker code {returncode}",
                code=LtxWorkerErrorCode.PROTOCOL_ERROR,
                details={"request_id": request_id, "exit_code": returncode, "stderr_tail": stderr_tail},
            )
        assert parsed_result.output is not None
        output_bytes = read_and_validate_tensor_file(
            work_dir,
            parsed_result.output,
            expected_shape=expected_shape,
            expected_dtype="uint8",
            expected_color_order=output_color_order,
            bounds=cfg.bounds,
            error_code=LtxWorkerErrorCode.INVALID_RESPONSE,
        )
        return LtxRestorationResult(
            request_id=request_id,
            data=output_bytes,
            shape=parsed_result.output.shape,
            dtype=parsed_result.output.dtype,
            color_order=parsed_result.output.color_order,
            sha256=parsed_result.output.sha256,
            runtime=parsed_result.runtime,
        )


class _LinePipeReader:
    def __init__(self, stream: Any) -> None:
        self._lines: queue.Queue[bytes | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, args=(stream,), daemon=True)
        self._thread.start()

    def _run(self, stream: Any) -> None:
        try:
            while True:
                line = stream.readline(_MAX_DAEMON_LINE_BYTES + 1)
                if not line:
                    self._lines.put(None)
                    return
                if len(line) > _MAX_DAEMON_LINE_BYTES:
                    self._lines.put(line[: _MAX_DAEMON_LINE_BYTES - 1] + b"\x00")
                    return
                self._lines.put(line)
        except (OSError, ValueError):
            self._lines.put(None)

    def get(self, timeout: float) -> bytes | None:
        return self._lines.get(timeout=timeout)

    def join(self, timeout: float = 2.0) -> None:
        self._thread.join(timeout=timeout)


class LtxWorkerDaemon:
    """One job-scoped LTX process. Tensor payloads remain in request temp files."""

    def __init__(self, client: LtxWorkerClient) -> None:
        self.client = client
        self._process: subprocess.Popen[bytes] | None = None
        self._stdout_reader: _LinePipeReader | None = None
        self._stderr_reader: _BoundedPipeReader | None = None
        self._work_dir: Path | None = None
        self._request_lock = threading.Lock()
        self._detect_request_lock = threading.Lock()
        self._detect_ring: SharedFrameRing | None = None
        self._detect_ring_capacity = 0
        self._detector_artifact: Any = None
        self._detector_artifact_identity: tuple[str, int, int, int, int] | None = None
        self.last_detect_runtime: dict[str, Any] = {}
        self._last_command_response: dict[str, Any] | None = None

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def stderr_tail(self) -> str:
        return self._stderr_reader.tail() if self._stderr_reader is not None else ""

    def __enter__(self) -> LtxWorkerDaemon:
        if self.client._active_daemon is not None:
            raise RuntimeError("this LTX client already has an active persistent session")
        self.client._active_daemon = self
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        try:
            self.close()
        finally:
            if self.client._active_daemon is self:
                self.client._active_daemon = None
        return False

    def detect_mosaic(
        self,
        frame_rgb: Any,
        *,
        threshold: float = 0.35,
        timeout_seconds: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        """Detect mosaic regions through the persistent daemon's shared frame ring."""
        cfg = self.client.config
        if not cfg.enabled:
            raise LtxWorkerUnavailableError("LTX worker is disabled", code=LtxWorkerErrorCode.DISABLED)
        if cfg.python_executable is None or cfg.weights_root is None:
            raise LtxWorkerUnavailableError(
                "LTX daemon interpreter and weights root must be configured",
                code=LtxWorkerErrorCode.RUNTIME_UNAVAILABLE,
            )
        if isinstance(threshold, bool) or not _finite_number(threshold) or not 0.0 <= float(threshold) <= 1.0:
            raise LtxWorkerError("threshold must be finite and in [0, 1]", code=LtxWorkerErrorCode.INVALID_REQUEST)
        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise LtxWorkerError("cancel_event must be a threading.Event", code=LtxWorkerErrorCode.INVALID_REQUEST)
        timeout = cfg.timeout_seconds if timeout_seconds is None else timeout_seconds
        if not _finite_number(timeout) or timeout <= 0:
            raise LtxWorkerError("timeout_seconds must be greater than zero", code=LtxWorkerErrorCode.INVALID_REQUEST)
        if cancel_event is not None and cancel_event.is_set():
            raise LtxWorkerError("RF-DETR request was cancelled before launch", code=LtxWorkerErrorCode.CANCELLED)

        np = __import__("numpy")
        frame = np.asarray(frame_rgb)
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise LtxWorkerError(
                "frame_rgb must be an H x W x 3 uint8 RGB array",
                code=LtxWorkerErrorCode.INVALID_REQUEST,
            )
        frame = np.ascontiguousarray(frame)
        shape = (1, int(frame.shape[0]), int(frame.shape[1]), 3)
        frame_bytes = memoryview(frame).cast("B")
        validate_frame_buffer(
            frame_bytes,
            shape=shape,
            dtype="uint8",
            color_order="RGB",
            bounds=cfg.bounds,
            expected_dtype="uint8",
            error_code=LtxWorkerErrorCode.INVALID_REQUEST,
        )

        from nirmal.scanner.detector import inspect_rfdetr_artifact

        configured_root = Path(cfg.weights_root).expanduser().resolve()
        artifact = self._detector_artifact
        if artifact is not None and self._detector_artifact_identity is not None:
            try:
                identity = (
                    str(configured_root),
                    Path(artifact.weights_path).stat().st_size,
                    Path(artifact.weights_path).stat().st_mtime_ns,
                    Path(artifact.metadata_path).stat().st_size,
                    Path(artifact.metadata_path).stat().st_mtime_ns,
                )
            except OSError:
                identity = None
            if identity != self._detector_artifact_identity:
                artifact = None
        if artifact is None:
            roots = (configured_root, configured_root.parent, configured_root.parent.parent)
            for detector_id in ("detector-v2", "rfdetr-seg-medium"):
                for root in roots:
                    try:
                        artifact = inspect_rfdetr_artifact(root, detector_id=detector_id)
                        break
                    except Exception:
                        continue
                if artifact is not None:
                    break
            if artifact is not None:
                self._detector_artifact = artifact
                self._detector_artifact_identity = (
                    str(configured_root),
                    Path(artifact.weights_path).stat().st_size,
                    Path(artifact.weights_path).stat().st_mtime_ns,
                    Path(artifact.metadata_path).stat().st_size,
                    Path(artifact.metadata_path).stat().st_mtime_ns,
                )
        if artifact is None:
            raise LtxWorkerUnavailableError(
                "A verified RF-DETR segmentation artifact is not present under the configured weights root",
                code=LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE,
            )

        request_id = uuid.uuid4().hex
        self._detect_request_lock.acquire()
        try:
            if self._detect_ring is None or self._detect_ring_capacity < len(frame_bytes):
                if self._detect_ring is not None:
                    self._detect_ring.cleanup()
                self._detect_ring = SharedFrameRing(slot_count=2, slot_capacity=len(frame_bytes))
                self._detect_ring_capacity = len(frame_bytes)
            shared_ring = self._detect_ring
            shared_desc = shared_ring.publish(0, frame_bytes, shape=shape, dtype="uint8").to_dict()
            tensor_desc = TensorDescriptor(
                file="frame.bin",
                shape=shape,
                dtype="uint8",
                color_order="RGB",
                byte_length=len(frame_bytes),
                sha256=hashlib.sha256(frame_bytes).hexdigest(),
            )
            request = {
                "protocol_version": 1,
                "request_id": request_id,
                "operation": "detect",
                "weights_root": str(configured_root),
                "detector_weights_path": artifact.weights_path,
                "detector_metadata_path": artifact.metadata_path,
                "threshold": float(threshold),
                "max_tensor_bytes": cfg.bounds.max_tensor_bytes,
                "frame": tensor_desc.model_dump(mode="json"),
                "frame_shared": shared_desc,
            }
            if len(json.dumps(request, ensure_ascii=True, separators=(",", ":")).encode("utf-8")) > cfg.bounds.max_manifest_bytes:
                raise LtxWorkerError("RF-DETR request manifest exceeds bounds", code=LtxWorkerErrorCode.INVALID_REQUEST)
            self._execute(
                None,
                request_id=request_id,
                timeout_seconds=float(timeout),
                cancel_event=cancel_event,
                operation="detect",
                operation_payload=request,
            )
            command_response = getattr(self, "_last_command_response", None)
            payload = command_response.get("result") if isinstance(command_response, dict) else None
            if (
                not isinstance(payload, dict)
                or payload.get("protocol_version") != 1
                or payload.get("request_id") != request_id
                or payload.get("operation") != "detect"
                or payload.get("ok") is not True
                or not isinstance(payload.get("detections"), list)
            ):
                raise LtxWorkerError("RF-DETR daemon result envelope is invalid", code=LtxWorkerErrorCode.PROTOCOL_ERROR)
            runtime_payload = payload.get("runtime")
            self.last_detect_runtime = runtime_payload if isinstance(runtime_payload, dict) else {}
            detections: list[dict[str, Any]] = []
            for item in payload["detections"]:
                if not isinstance(item, dict):
                    raise LtxWorkerError("RF-DETR detection entry is invalid", code=LtxWorkerErrorCode.PROTOCOL_ERROR)
                box, score = item.get("box"), item.get("score")
                if (
                    not isinstance(box, list)
                    or len(box) != 4
                    or any(isinstance(value, bool) or not isinstance(value, int) for value in box)
                    or not _finite_number(score)
                    or not 0.0 <= float(score) <= 1.0
                ):
                    raise LtxWorkerError("RF-DETR detection box or score is invalid", code=LtxWorkerErrorCode.PROTOCOL_ERROR)
                mask_desc = item.get("mask")
                mask = None
                if mask_desc is not None:
                    if not isinstance(mask_desc, dict):
                        raise LtxWorkerError("RF-DETR mask descriptor is invalid", code=LtxWorkerErrorCode.PROTOCOL_ERROR)
                    mask_shape = mask_desc.get("shape")
                    encoded = mask_desc.get("data")
                    if (
                        not isinstance(mask_shape, list)
                        or len(mask_shape) != 2
                        or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in mask_shape)
                        or math.prod(mask_shape) > 1024 * 1024
                        or not isinstance(encoded, str)
                    ):
                        raise LtxWorkerError("RF-DETR mask shape or data is invalid", code=LtxWorkerErrorCode.PROTOCOL_ERROR)
                    try:
                        packed = base64.b64decode(encoded, validate=True)
                    except ValueError as exc:
                        raise LtxWorkerError("RF-DETR mask encoding is invalid", code=LtxWorkerErrorCode.PROTOCOL_ERROR) from exc
                    if len(packed) != (math.prod(mask_shape) + 7) // 8:
                        raise LtxWorkerError("RF-DETR mask byte length is invalid", code=LtxWorkerErrorCode.PROTOCOL_ERROR)
                    mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[: math.prod(mask_shape)].reshape(mask_shape).astype(np.bool_)
                detections.append({"box": box, "score": float(score), "mask": mask})
            return detections
        finally:
            self._detect_request_lock.release()

    def restore(
        self,
        *args: Any,
        cancel_check: Callable[[], bool] | None = None,
        **kwargs: Any,
    ) -> LtxRestorationResult:
        """Forward daemon work while adapting the orchestrator cancellation hook.

        The frame orchestrator passes ``cancel_check`` to all restorers.  The
        LTX client uses a ``threading.Event`` instead, so bridge the callable
        here instead of forwarding an unsupported keyword into the worker.
        """
        if cancel_check is None:
            return self.client.restore(*args, **kwargs)
        if not callable(cancel_check):
            raise TypeError("cancel_check must be callable")

        cancel_event = kwargs.get("cancel_event")
        if cancel_event is None:
            cancel_event = threading.Event()
            kwargs["cancel_event"] = cancel_event
        if not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event")

        stop_monitor = threading.Event()

        def monitor_cancellation() -> None:
            while not stop_monitor.wait(0.05):
                try:
                    if cancel_check():
                        cancel_event.set()
                        return
                except BaseException:
                    cancel_event.set()
                    return

        try:
            if cancel_check():
                cancel_event.set()
            if not cancel_event.is_set():
                monitor = threading.Thread(
                    target=monitor_cancellation,
                    name="nirmal-ltx-cancel-monitor",
                    daemon=True,
                )
                monitor.start()
            else:
                monitor = None
            try:
                return self.client.restore(*args, **kwargs)
            finally:
                stop_monitor.set()
                if monitor is not None:
                    monitor.join(timeout=1.0)
        except BaseException:
            stop_monitor.set()
            raise

    def _start(self) -> None:
        cfg = self.client.config
        if cfg.python_executable is None or cfg.weights_root is None:
            raise LtxWorkerUnavailableError(
                "LTX daemon interpreter and weights root must be configured",
                code=LtxWorkerErrorCode.RUNTIME_UNAVAILABLE,
            )
        cache_root, temp_root = _resolve_roots(cfg)
        temp_root.mkdir(parents=True, exist_ok=True)
        self._work_dir = Path(tempfile.mkdtemp(prefix="ltx_daemon_", dir=str(temp_root)))
        try:
            env = build_worker_env(
                work_dir=self._work_dir,
                cache_root=cache_root,
                weights_root=Path(cfg.weights_root),
                forbidden_roots=cfg.forbidden_write_roots,
                extra_env=cfg.extra_env,
            )
            command = [str(Path(cfg.python_executable)), str(cfg.entry_script), "--daemon"]
            popen_kwargs: dict[str, Any] = {
                "cwd": str(self._work_dir),
                "env": env,
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "shell": False,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = (
                    getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )
            else:
                popen_kwargs["start_new_session"] = True
            self._process = subprocess.Popen(command, **popen_kwargs)
            self._stdout_reader = _LinePipeReader(self._process.stdout)
            self._stderr_reader = _BoundedPipeReader(
                self._process.stderr, cfg.bounds.max_output_capture_bytes
            )
        except (OSError, LtxWorkerError) as exc:
            if self._work_dir is not None:
                _cleanup_work_dir(self._work_dir)
                self._work_dir = None
            if isinstance(exc, LtxWorkerError):
                raise
            raise LtxWorkerUnavailableError(
                f"Failed to launch LTX daemon: {exc}",
                code=LtxWorkerErrorCode.INTERPRETER_UNAVAILABLE,
            ) from exc

    def _execute(
        self,
        request_path: Path | None,
        *,
        request_id: str,
        timeout_seconds: float,
        cancel_event: threading.Event | None,
        operation: str = "restore",
        operation_payload: dict[str, Any] | None = None,
    ) -> int:
        cfg = self.client.config
        with self._request_lock:
            if not self.running:
                self._discard_process()
                self._start()
            proc = self._process
            reader = self._stdout_reader
            assert proc is not None and proc.stdin is not None and reader is not None
            command = {"op": operation}
            if operation_payload is not None:
                command["request"] = operation_payload
            elif request_path is not None:
                command["request_path"] = str(request_path)
            else:
                raise LtxWorkerError("daemon request path or payload is required", code=LtxWorkerErrorCode.INVALID_REQUEST)
            self._last_command_response = None
            try:
                proc.stdin.write(json.dumps(command, separators=(",", ":")).encode("utf-8") + b"\n")
                proc.stdin.flush()
            except OSError as exc:
                self._discard_process()
                raise LtxWorkerError(
                    f"LTX daemon command pipe failed: {exc}",
                    code=LtxWorkerErrorCode.SUBPROCESS_FAILED,
                    retryable=True,
                    details={"request_id": request_id},
                ) from exc
            deadline = time.monotonic() + timeout_seconds
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    stderr_tail = self.stderr_tail
                    self._discard_process()
                    raise LtxWorkerError(
                        f"LTX daemon request {request_id} was cancelled",
                        code=LtxWorkerErrorCode.CANCELLED,
                        details={"request_id": request_id, "stderr_tail": stderr_tail},
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    stderr_tail = self.stderr_tail
                    self._discard_process()
                    raise LtxWorkerError(
                        f"LTX daemon request {request_id} timed out after {timeout_seconds:.2f}s",
                        code=LtxWorkerErrorCode.TIMEOUT,
                        retryable=True,
                        details={"request_id": request_id, "timeout_seconds": timeout_seconds, "stderr_tail": stderr_tail},
                    )
                try:
                    line = reader.get(timeout=min(0.05, remaining))
                except queue.Empty:
                    if proc.poll() is not None:
                        line = None
                    else:
                        continue
                if line is None:
                    stderr_tail = self.stderr_tail
                    exit_code = proc.poll()
                    self._discard_process()
                    raise LtxWorkerError(
                        "LTX daemon exited before returning a restore response",
                        code=LtxWorkerErrorCode.SUBPROCESS_FAILED,
                        retryable=True,
                        details={"request_id": request_id, "exit_code": exit_code, "stderr_tail": stderr_tail},
                    )
                try:
                    response = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    stderr_tail = self.stderr_tail
                    stdout_line = line[:4096].decode("utf-8", errors="replace")
                    self._discard_process()
                    raise LtxWorkerError(
                        "LTX daemon returned an invalid JSON line",
                        code=LtxWorkerErrorCode.PROTOCOL_ERROR,
                        details={
                            "request_id": request_id,
                            "stdout_line": stdout_line,
                            "stderr_tail": stderr_tail,
                        },
                    ) from exc
                if not isinstance(response, dict) or response.get("op") != operation:
                    stderr_tail = self.stderr_tail
                    stdout_line = line[:4096].decode("utf-8", errors="replace")
                    self._discard_process()
                    raise LtxWorkerError(
                        "LTX daemon returned an invalid response envelope",
                        code=LtxWorkerErrorCode.PROTOCOL_ERROR,
                        details={
                            "request_id": request_id,
                            "stdout_line": stdout_line,
                            "stderr_tail": stderr_tail,
                        },
                    )
                try:
                    if operation_payload is not None:
                        self._last_command_response = response
                    return int(response["exit_code"])
                except (KeyError, TypeError, ValueError) as exc:
                    stderr_tail = self.stderr_tail
                    stdout_line = line[:4096].decode("utf-8", errors="replace")
                    self._discard_process()
                    raise LtxWorkerError(
                        "LTX daemon response is missing a worker exit code",
                        code=LtxWorkerErrorCode.PROTOCOL_ERROR,
                        details={
                            "request_id": request_id,
                            "stdout_line": stdout_line,
                            "stderr_tail": stderr_tail,
                        },
                    ) from exc

    def close(self) -> None:
        with self._detect_request_lock:
            with self._request_lock:
                proc = self._process
                termination_error: str | None = None
                if proc is not None and proc.poll() is None:
                    try:
                        assert proc.stdin is not None
                        proc.stdin.write(b'{"op":"shutdown"}\n')
                        proc.stdin.flush()
                        if self._stdout_reader is not None:
                            self._stdout_reader.get(timeout=max(1.0, self.client.config.kill_grace_seconds + 3.0))
                        proc.wait(timeout=max(2.0, self.client.config.kill_grace_seconds + 5.0))
                    except (OSError, queue.Empty, subprocess.TimeoutExpired):
                        try:
                            _terminate_process_tree(proc, self.client.config.kill_grace_seconds)
                        except Exception as exc:
                            termination_error = f"{type(exc).__name__}: {exc}"
                self._finish_readers()
                if proc is not None and proc.poll() is None:
                    raise LtxWorkerError(
                        "LTX daemon process survived termination; refusing to start another worker.",
                        code=LtxWorkerErrorCode.CLEANUP_FAILED,
                        details={"pid": proc.pid, "termination_error": termination_error},
                    )
                self._process = None
                if self._work_dir is not None:
                    cleanup_error = _cleanup_work_dir(self._work_dir)
                    self._work_dir = None
                    if cleanup_error is not None:
                        raise LtxWorkerError(
                            "LTX daemon temporary files could not be removed.",
                            code=LtxWorkerErrorCode.CLEANUP_FAILED,
                        )
            if self._detect_ring is not None:
                self._detect_ring.cleanup()
                self._detect_ring = None
                self._detect_ring_capacity = 0

    def _discard_process(self) -> None:
        if self._process is not None and self._process.poll() is None:
            _terminate_process_tree(self._process, self.client.config.kill_grace_seconds)
        self._finish_readers()
        self._process = None
        if self._work_dir is not None:
            _cleanup_work_dir(self._work_dir)
            self._work_dir = None

    def _finish_readers(self) -> None:
        if self._stdout_reader is not None:
            self._stdout_reader.join(timeout=1.0)
        if self._stderr_reader is not None:
            self._stderr_reader.join(timeout=1.0)
        self._stdout_reader = None
        self._stderr_reader = None
def run_ltx_restore(config: LtxWorkerConfig, crops: Any, **kwargs: Any) -> LtxRestorationResult:
    """Convenience helper that executes a single request via ``LtxWorkerClient``."""
    return LtxWorkerClient(config).restore(crops, **kwargs)
