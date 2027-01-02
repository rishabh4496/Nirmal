"""Loopback-only process entry point for the Nirmal core API."""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import re
import socket
import sys
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path

from uvicorn import Config
from uvicorn.server import Server
from nirmal.core.log_buffer import LogRingBuffer, format_exception_detail, install_process_logging

_URLSAFE_TOKEN = re.compile(r"^[A-Za-z0-9_-]{43,}$")
_HEX_TOKEN = re.compile(r"^[0-9a-fA-F]{64}$")


class _ReadyServer(Server):
    def __init__(
        self,
        config: Config,
        *,
        protocol_version: int,
        session_id: str,
        port: int,
        session_token: str,
        dev_core_file: Path | None,
    ) -> None:
        super().__init__(config)
        self._protocol_version = protocol_version
        self._session_id = session_id
        self._port = port
        self._session_token = session_token
        self._dev_core_file = dev_core_file
        self.ready_emitted = False

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        if self.started and not self.ready_emitted:
            ready = {
                "type": "nirmal.server.ready",
                "protocol_version": self._protocol_version,
                "protocol_versions": [1, 2],
                "port": self._port,
                "session_id": self._session_id,
            }
            print(f"NIRMAL_READY {json.dumps(ready, separators=(',', ':'))}", flush=True)
            if self._dev_core_file is not None:
                _write_dev_core_file(self._dev_core_file, self._port, self._session_token)
            self.ready_emitted = True


def _write_dev_core_file(path: Path, port: int, token: str) -> None:
    """Atomically publish the live local-core connection for Studio development."""
    path = path.expanduser().resolve(strict=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(
                {
                    "connected": True,
                    "port": int(port),
                    "sessionToken": token,
                    "statusMessage": "Connected to local nirmal-core",
                },
                handle,
                separators=(",", ":"),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m nirmal.api.server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--protocol-version", type=int, default=1)
    parser.add_argument("--data-dir", type=Path)
    return parser


def _session_token() -> str | None:
    token = os.environ.pop("NIRMAL_SESSION_TOKEN", None)
    if token is None or not (_URLSAFE_TOKEN.fullmatch(token) or _HEX_TOKEN.fullmatch(token)):
        return None
    return token


def _data_directory(option: Path | None) -> Path:
    if option is not None:
        directory = option
    else:
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
        directory = base / "Nirmal" / "core"
    directory.mkdir(parents=True, exist_ok=True)
    return directory.resolve()


def _bind_loopback(port: int) -> socket.socket:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.set_inheritable(False)
        listener.bind(("127.0.0.1", port))
        listener.listen(2048)
        return listener
    except BaseException:
        listener.close()
        raise


def main(argv: Sequence[str] | None = None) -> int:
    dev_core_file_value = os.environ.get("NIRMAL_DEV_CORE_FILE", "").strip()
    dev_core_file = Path(dev_core_file_value).expanduser().resolve(strict=False) if dev_core_file_value else None
    try:
        return _run_server(argv, dev_core_file)
    finally:
        if dev_core_file is not None:
            try:
                dev_core_file.unlink(missing_ok=True)
            except OSError:
                pass


def _run_server(argv: Sequence[str] | None, dev_core_file: Path | None) -> int:
    args = _parser().parse_args(argv)
    if args.host != "127.0.0.1":
        print("The server only accepts --host 127.0.0.1.", file=sys.stderr)
        return 2
    if args.protocol_version not in {1, 2}:
        print("Unsupported protocol version.", file=sys.stderr)
        return 2
    if not 0 <= args.port <= 65535:
        print("Port must be between 0 and 65535.", file=sys.stderr)
        return 2

    token = _session_token()
    if token is None:
        print("NIRMAL_SESSION_TOKEN is missing or does not meet the minimum length/format.", file=sys.stderr)
        return 2

    from nirmal.core import JobStore
    from nirmal.model_paths import default_models_root

    # Engines and worker processes read this to find what the Model Hub downloaded.
    os.environ.setdefault("NIRMAL_MODELS_ROOT", str(default_models_root()))

    from .app import create_app

    log_buffer = LogRingBuffer()
    install_process_logging(log_buffer, secrets=(token,))
    logging.getLogger().setLevel(logging.INFO)
    listener: socket.socket | None = None
    try:
        data_dir = _data_directory(args.data_dir)
        listener = _bind_loopback(args.port)
        bound_port = int(listener.getsockname()[1])
        session_id = str(uuid.uuid4())
        store = JobStore(str(data_dir / "nirmal.sqlite3"))
        server: _ReadyServer

        def request_exit() -> None:
            server.should_exit = True

        application = create_app(
            store=store,
            session_token=token,
            bound_port=bound_port,
            session_id=session_id,
            on_shutdown=request_exit,
        )
        config = Config(
            application,
            host="127.0.0.1",
            port=bound_port,
            log_level="info",
            log_config=None,
            access_log=False,
            use_colors=False,
            proxy_headers=False,
            server_header=False,
            timeout_graceful_shutdown=3,
        )
        server = _ReadyServer(
            config,
            protocol_version=args.protocol_version,
            session_id=session_id,
            port=bound_port,
            session_token=token,
            dev_core_file=dev_core_file,
        )
        server.run(sockets=[listener])
        return 0 if server.ready_emitted else 1
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        return code if code != 0 else 1
    except BaseException as exc:  # noqa: BLE001 — startup errors are sanitized at the process boundary.
        detail = format_exception_detail(exc)
        logging.getLogger(__name__).critical("Nirmal server startup failed.", exc_info=exc, extra={"source": "startup"})
        sys.__stderr__.write("Nirmal server startup failed.\n")
        sys.__stderr__.write(detail["traceback"])
        if detail["syntax_error"] is not None:
            sys.__stderr__.write("Syntax error details: " + json.dumps(detail["syntax_error"], ensure_ascii=False) + "\n")
        sys.__stderr__.flush()
        return 1
    finally:
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
