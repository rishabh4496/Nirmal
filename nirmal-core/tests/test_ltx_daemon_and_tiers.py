from __future__ import annotations

import importlib.util
import hashlib
import io
import json
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from pathlib import Path

import pytest

from nirmal.engines import ltx_worker
import nirmal.engines.ltx_subprocess_entry as ltx_entry
from nirmal.engines.ltx_worker import (
    LtxWorkerClient,
    LtxWorkerConfig,
    LtxWorkerDaemon,
    LtxWorkerError,
    _LinePipeReader,
)


def _fake_weights(root: Path) -> Path:
    version = root / "ltx-v1.2"
    shared = root / "shared" / "ltx-2.5-22b-distilled"
    version.mkdir(parents=True)
    shared.mkdir(parents=True)
    for path in (
        shared / "ltx-transformer.safetensors",
        shared / "ltx-vae.safetensors",
        shared / "ltx-prompt.safetensors",
        version / "ltx-v1.2-lora.safetensors",
    ):
        path.write_bytes(b"placeholder-not-weights")
    return root


def _write_daemon_stub(path: Path) -> Path:
    path.write_text(
        '''import hashlib, json, os, sys
from pathlib import Path

reused = False
for line in sys.stdin:
    command = json.loads(line)
    if command.get("op") == "shutdown":
        print(json.dumps({"op": "shutdown", "ok": True}), flush=True)
        break
    request_path = Path(command["request_path"])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    raw = (request_path.parent / request["crops"]["file"]).read_bytes()
    output_path = request_path.parent / request["output_file"]
    output_path.write_bytes(raw)
    descriptor = {"file": request["output_file"], "shape": request["expected_output_shape"],
                  "dtype": "uint8", "color_order": request["output_color_order"],
                  "byte_length": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    result = {"protocol_version": 1, "request_id": request["request_id"], "ok": True,
              "error_code": None, "error_message": None, "output": descriptor,
              "runtime": {"worker_pid": os.getpid(), "daemon_reused": reused,
                          "model_load_seconds": 0.25 if not reused else 0.0,
                          "inference_seconds": 0.01, "resolved_resident_blocks": 7}}
    (request_path.parent / request["result_file"]).write_text(json.dumps(result), encoding="utf-8")
    print(json.dumps({"op": "restore", "ok": True, "exit_code": 0}), flush=True)
    reused = True
''',
        encoding="utf-8",
    )
    return path


def test_staged_residency_uses_live_free_vram_and_keeps_six_gb_at_zero() -> None:
    resolver = getattr(ltx_entry, "_resolve_resident_blocks", None)
    assert callable(resolver), "the LTX worker needs a testable staged residency resolver"

    gib = 1024**3
    assert resolver(total_bytes=12 * gib, free_bytes=12 * gib) == 11
    assert resolver(total_bytes=12 * gib, free_bytes=10 * gib) == 3
    assert resolver(total_bytes=6 * gib, free_bytes=5 * gib) == 0
    assert resolver(total_bytes=6 * gib, free_bytes=5 * gib, explicit=4) == 0
    assert resolver(total_bytes=12 * gib, free_bytes=10 * gib, explicit=4) == 3
    assert resolver(total_bytes=12 * gib, free_bytes=int(6.5 * gib), explicit=16) == 0


@pytest.mark.parametrize("memory_info_raises", [False, True])
def test_ltx_low_free_vram_selects_low_memory_and_clamps_residency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memory_info_raises: bool
) -> None:
    import numpy as np

    gigabyte = 1024**3
    raw = bytes(range(12))
    descriptor = {
        "file": "crops.bin",
        "shape": [1, 2, 2, 3],
        "dtype": "uint8",
        "color_order": "RGB",
        "byte_length": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    request = {
        "request_id": "low-free-vram",
        "result_file": "custom-result.json",
        "output_file": "custom-output.bin",
        "weights_version": "ltx-v1.2",
        "weights_root": str(tmp_path),
        "crops": descriptor,
        "lead": None,
        "output_color_order": "RGB",
        "expected_output_shape": [1, 2, 2, 3],
        "device": "cuda",
        "compile": False,
        "strength": 1.05,
        "resident_blocks": 16,
        "map_blocks": False,
        "low_memory": False,
    }
    constructor_args: list[dict[str, object]] = []

    class _FakeRestorer:
        def __init__(self, **kwargs):
            constructor_args.append(kwargs)

        def restore_canvas(self, crops, *, lead=None):
            return crops

    def _mem_get_info(_device_index: int) -> tuple[int, int]:
        if memory_info_raises:
            raise RuntimeError("memory probe failed")
        return int(6.5 * gigabyte), 12 * gigabyte

    monkeypatch.setattr(ltx_entry, "_read_request", lambda _path: (request, tmp_path))
    monkeypatch.setattr(ltx_entry, "_validate_descriptor", lambda value, **_: value)
    monkeypatch.setattr(ltx_entry, "_read_tensor_bytes", lambda *_: raw)
    monkeypatch.setattr(ltx_entry, "_resolve_weights_dir", lambda *_: tmp_path)
    monkeypatch.setattr(ltx_entry, "_check_weights_read_only", lambda *_: None)
    monkeypatch.setattr(ltx_entry, "_import_runtime", lambda: (np, _FakeRestorer, object(), "test"))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                mem_get_info=_mem_get_info,
                set_per_process_memory_fraction=lambda *_: None,
                empty_cache=lambda: None,
            )
        ),
    )

    assert ltx_entry._run_request(tmp_path / "request.json") == 0

    assert constructor_args[0]["low_memory"] is True
    assert constructor_args[0]["resident_blocks"] == 0
    result = json.loads((tmp_path / "custom-result.json").read_text(encoding="utf-8"))
    assert result["runtime"]["resolved_low_memory"] is True
    assert result["runtime"]["resolved_resident_blocks"] == 0
    if not memory_info_raises:
        reused_state = {"restorer": object(), "resolved_resident_blocks": 7}
        assert ltx_entry._run_request(tmp_path / "request.json", daemon_state=reused_state) == 2
        reused_result = json.loads((tmp_path / "custom-result.json").read_text(encoding="utf-8"))
        assert reused_result["runtime"]["resolved_resident_blocks"] == 0


def test_six_gb_runtime_cap_is_set_to_five_point_five_gib() -> None:
    apply_cap = getattr(ltx_entry, "_apply_low_vram_cap", None)
    assert callable(apply_cap), "the RTX 3060 worker path needs an enforced allocator cap"
    calls: list[tuple[float, int]] = []
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            set_per_process_memory_fraction=lambda fraction, device: calls.append((fraction, device))
        )
    )

    assert apply_cap(torch, 0, 6.0) == 5.5
    assert calls == [(pytest.approx(5.5 / 6.0), 0)]
    assert apply_cap(torch, 0, 12.0) is None


def test_nirmal_trt_cache_module_is_available() -> None:
    assert importlib.util.find_spec("nirmal.engines.trt_cache") is not None


def test_trt_runtime_probe_reports_the_documented_fields(tmp_path: Path) -> None:
    from nirmal.engines.trt_cache import probe_trt_runtime

    result = probe_trt_runtime(tmp_path / "cache")
    assert set(result) == {
        "tensorrt_installed",
        "tensorrt_version",
        "cuda_arch",
        "prebuilt_sm89_rfdetr_available",
        "prebuilt_sm89_basicvsr_available",
        "cache_dir",
    }
    assert isinstance(result["tensorrt_installed"], bool)
    assert isinstance(result["prebuilt_sm89_rfdetr_available"], bool)
    assert isinstance(result["prebuilt_sm89_basicvsr_available"], bool)
    assert result["cache_dir"] == str((tmp_path / "cache").resolve())


def test_actual_daemon_entrypoint_uses_one_line_json_protocol() -> None:
    entry = Path(ltx_entry.__file__).resolve()
    proc = subprocess.Popen(
        [sys.executable, str(entry), "--daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout, _ = proc.communicate('{bad json\n{"op":"shutdown"}\n', timeout=15.0)
    responses = [json.loads(line) for line in stdout.splitlines()]
    assert proc.returncode == 0
    assert responses == [
        {"ok": False, "error": "invalid_json"},
        {"op": "shutdown", "ok": True},
    ]


def test_daemon_redirects_native_fd1_noise_away_from_json_protocol(tmp_path: Path) -> None:
    harness = tmp_path / "noisy_daemon.py"
    harness.write_text(
        f'''import os, sys
sys.path.insert(0, {str(Path(ltx_entry.__file__).resolve().parents[2])!r})
from nirmal.engines import ltx_subprocess_entry as entry
original = entry._run_request
def noisy_request(*args, **kwargs):
    os.write(1, b"native noise\\n")
    return original(*args, **kwargs)
entry._run_request = noisy_request
raise SystemExit(entry.main(["--daemon"]))
''',
        encoding="utf-8",
    )
    commands = (
        json.dumps({"op": "restore", "request_path": str(tmp_path / "missing.json")})
        + "\n"
        + json.dumps({"op": "shutdown"})
        + "\n"
    )

    completed = subprocess.run(
        [sys.executable, str(harness)],
        input=commands,
        capture_output=True,
        text=True,
        timeout=15.0,
    )

    responses = [json.loads(line) for line in completed.stdout.splitlines()]
    assert completed.returncode == 0
    assert responses == [
        {"op": "restore", "ok": False, "exit_code": 2},
        {"op": "shutdown", "ok": True},
    ]
    assert "native noise" in completed.stderr


def test_daemon_does_not_ack_shutdown_on_unexpected_eof() -> None:
    entry = Path(ltx_entry.__file__).resolve()
    proc = subprocess.run(
        [sys.executable, str(entry), "--daemon"],
        input="",
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert proc.returncode == 0
    assert proc.stdout == ""


def test_daemon_drains_oversized_commands_with_bounded_reads(tmp_path: Path) -> None:
    harness = tmp_path / "bounded_daemon.py"
    harness.write_text(
        f'''import os, sys
sys.path.insert(0, {str(Path(ltx_entry.__file__).resolve().parents[2])!r})
from nirmal.engines import ltx_subprocess_entry as entry
source = sys.stdin
class TrackingInput:
    def __init__(self):
        self.read_sizes = []
    def readline(self, size=-1):
        self.read_sizes.append(size)
        return source.readline(size)
tracked = TrackingInput()
sys.stdin = tracked
raise_code = entry._run_daemon()
os.write(2, ("READ_SIZES=" + ",".join(map(str, tracked.read_sizes)) + "\\n").encode())
raise SystemExit(raise_code)
''',
        encoding="utf-8",
    )
    commands = "x" * (32 * 1024) + "\n" + json.dumps({"op": "shutdown"}) + "\n"

    completed = subprocess.run(
        [sys.executable, str(harness)],
        input=commands,
        capture_output=True,
        text=True,
        timeout=15.0,
    )

    assert completed.returncode == 0
    assert [json.loads(line) for line in completed.stdout.splitlines()] == [
        {"ok": False, "error": "command_too_large"},
        {"op": "shutdown", "ok": True},
    ]
    read_sizes = next(line for line in completed.stderr.splitlines() if line.startswith("READ_SIZES="))
    assert all(int(value) == 16 * 1024 + 1 for value in read_sizes.removeprefix("READ_SIZES=").split(","))


def test_line_pipe_reader_bounds_an_unterminated_stdout_line() -> None:
    complete_json = b'{"op":"restore","ok":true,"exit_code":0}'
    reader = _LinePipeReader(io.BytesIO(complete_json + b" " * (128 * 1024)))

    line = reader.get(timeout=1.0)
    reader.join()

    assert line is not None
    assert len(line) <= 64 * 1024
    with pytest.raises(json.JSONDecodeError):
        json.loads(line.decode("utf-8"))


def test_trt_cache_key_and_read_only_resolution_fall_back_cleanly(tmp_path: Path, monkeypatch) -> None:
    from nirmal.engines import trt_cache

    root = tmp_path / "nirmal-cache"
    args = {
        "model_name": "basicvsr",
        "model_sha256": "a" * 64,
        "sm_arch": "sm89",
        "trt_version": "11.5.0.63",
        "cuda_version": "13.0",
        "precision": "fp16",
        "shape_tag": "720p",
        "cache_dir": root,
    }
    monkeypatch.setattr(
        trt_cache,
        "probe_trt_runtime",
        lambda **_: {
            "tensorrt_installed": True,
            "tensorrt_version": "11.5.0.63",
            "cuda_arch": "sm89",
        },
    )
    monkeypatch.setattr(trt_cache, "_cuda_version", lambda: "13.0")
    entry = trt_cache.engine_cache_dir(**args)
    assert "aaaaaaaaaaaaaaaa-sm89-trt11.5-cuda13_0-fp16-720p" in str(entry)
    assert not root.exists()
    fallback = trt_cache.resolve_engine(**args)
    assert fallback.backend == "pytorch_fp16"
    assert fallback.path is None

    entry.parent.mkdir(parents=True)
    artifact = entry.parent / f"{entry.name}.ep"
    artifact.write_bytes(b"read-only fixture")
    resolved = trt_cache.resolve_engine(**args)
    assert resolved.backend == "tensorrt"
    assert resolved.path == artifact.resolve()

    monkeypatch.setattr(
        trt_cache,
        "probe_trt_runtime",
        lambda **_: {
            "tensorrt_installed": True,
            "tensorrt_version": "10.0.1",
            "cuda_arch": "sm89",
        },
    )
    mismatch = trt_cache.resolve_engine(**args)
    assert mismatch.backend == "pytorch_fp16"
    assert mismatch.path is None


def test_persistent_daemon_reuses_one_process_and_reports_timings(tmp_path: Path) -> None:
    weights_root = _fake_weights(tmp_path / "weights")
    stub = _write_daemon_stub(tmp_path / "daemon_stub.py")
    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=tmp_path / "cache",
            temp_root=tmp_path / "temp",
            entry_script=stub,
            timeout_seconds=5.0,
        )
    )
    persistent_session = getattr(client, "persistent_session", None)
    assert callable(persistent_session), "LTX client needs a job-scoped persistent session"

    crops = bytes(range(12))
    shape = (1, 2, 2, 3)
    with persistent_session() as daemon:
        first = daemon.restore(crops, crops_shape=shape, crops_dtype="uint8")
        second = daemon.restore(crops, crops_shape=shape, crops_dtype="uint8")
        assert first.data == second.data == crops
        assert first.runtime["worker_pid"] == second.runtime["worker_pid"]
        assert first.runtime["daemon_reused"] is False
        assert second.runtime["daemon_reused"] is True
        assert first.runtime["model_load_seconds"] == 0.25
        assert second.runtime["inference_seconds"] == 0.01
        assert second.runtime["resolved_resident_blocks"] == 7

    assert not daemon.running


def test_persistent_daemon_adapts_orchestrator_cancel_check() -> None:
    class Client:
        def restore(self, crops, *, cancel_event=None):
            assert isinstance(cancel_event, threading.Event)
            assert cancel_event.wait(1.0)
            raise LtxWorkerError("cancelled by test", code="cancelled")

    daemon = LtxWorkerDaemon(Client())  # type: ignore[arg-type]
    deadline = time.monotonic() + 0.05
    with pytest.raises(LtxWorkerError) as exc_info:
        daemon.restore(b"crops", cancel_check=lambda: time.monotonic() >= deadline)
    assert exc_info.value.code == "cancelled"


def test_restore_via_daemon_reads_the_request_result_file(tmp_path: Path) -> None:
    raw = bytes(range(12))
    (tmp_path / "output.bin").write_bytes(raw)
    manifest = {
        "protocol_version": 1,
        "request_id": "named-result",
        "ok": True,
        "error_code": None,
        "error_message": None,
        "output": {
            "file": "output.bin",
            "shape": [1, 2, 2, 3],
            "dtype": "uint8",
            "color_order": "RGB",
            "byte_length": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        "runtime": {},
    }
    (tmp_path / "named-result.json").write_text(json.dumps(manifest), encoding="utf-8")
    client = LtxWorkerClient(LtxWorkerConfig())
    daemon = LtxWorkerDaemon(client)
    daemon._execute = lambda *_args, **_kwargs: 0
    client._active_daemon = daemon

    result = client._restore_via_daemon(
        work_dir=tmp_path,
        request_path=tmp_path / "request.json",
        result_file="named-result.json",
        request_id="named-result",
        expected_shape=(1, 2, 2, 3),
        output_color_order="RGB",
        timeout_seconds=1.0,
        cancel_event=None,
    )

    assert result.data == raw


def test_trt_cache_rejects_kukkiri_roots(tmp_path: Path) -> None:
    assert importlib.util.find_spec("nirmal.engines.trt_cache") is not None
    from nirmal.engines.trt_cache import SafePathError, get_cache_dir, validate_cache_dir

    forbidden = tmp_path / "reference" / "kukkiri" / "cache"
    with pytest.raises(SafePathError):
        validate_cache_dir(forbidden)
    override = tmp_path / "nirmal-owned-cache"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("NIRMAL_TRT_CACHE_DIR", str(override))
        assert get_cache_dir() == override.resolve()


def test_trt_cache_fails_closed_without_a_runtime_cuda_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nirmal.engines import trt_cache

    args = {
        "model_name": "basicvsr",
        "model_sha256": "b" * 64,
        "sm_arch": "sm89",
        "trt_version": "11.5.0.63",
        "cuda_version": "13.0",
        "precision": "fp16",
        "shape_tag": "default",
        "cache_dir": tmp_path / "cache",
    }
    monkeypatch.setattr(
        trt_cache,
        "probe_trt_runtime",
        lambda **_: {
            "tensorrt_installed": True,
            "tensorrt_version": "11.5.0.63",
            "cuda_arch": "sm89",
        },
    )
    monkeypatch.setattr(trt_cache, "_cuda_version", lambda: None)
    entry = trt_cache.engine_cache_dir(**args)
    entry.parent.mkdir(parents=True)
    (entry.parent / f"{entry.name}.engine").write_bytes(b"fixture")

    resolved = trt_cache.resolve_engine(**args)

    assert resolved.backend == "pytorch_fp16"
    assert resolved.path is None


def test_trt_cache_rejects_drive_roots_and_parents_of_forbidden_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nirmal.engines import trt_cache
    from nirmal.engines.trt_cache import SafePathError, validate_cache_dir

    with pytest.raises(SafePathError):
        validate_cache_dir(Path("F:\\"))

    forbidden_tree = tmp_path / "reference" / "kukkiri"
    monkeypatch.setattr(trt_cache, "_forbidden_roots", lambda: (forbidden_tree,))
    with pytest.raises(SafePathError):
        validate_cache_dir(tmp_path)


def test_trt_matching_artifact_rejects_symlink_into_kukkiri_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nirmal.engines import trt_cache
    from nirmal.engines.trt_cache import SafePathError

    root = tmp_path / "cache"
    model_dir = root / "basicvsr"
    model_dir.mkdir(parents=True)
    forbidden_tree = tmp_path / "reference" / "kukkiri"
    forbidden_tree.mkdir(parents=True)
    target = forbidden_tree / "engine.engine"
    target.write_bytes(b"fixture")
    link = model_dir / "aaaaaaaaaaaaaaaa-sm89-trt11.5-cuda13_0-fp16-default.engine"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")
    monkeypatch.setattr(trt_cache, "_forbidden_roots", lambda: (forbidden_tree,))

    with pytest.raises(SafePathError):
        trt_cache._matching_artifact(root, "basicvsr", "sm89", "11.5")


def test_ltx_daemon_protocol_errors_include_bounded_stdout_and_stderr_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Process:
        pid = 12345
        stdin = io.BytesIO()

        def poll(self):
            return None

    class _Reader:
        def get(self, timeout: float) -> bytes:
            return b"bad protocol line\n"

        def join(self, timeout: float = 2.0) -> None:
            return None

    class _Stderr:
        def tail(self) -> str:
            return "worker diagnostic"

        def join(self, timeout: float = 2.0) -> None:
            return None

    client = LtxWorkerClient(LtxWorkerConfig())
    daemon = LtxWorkerDaemon(client)
    process = _Process()
    daemon._process = process
    daemon._stdout_reader = _Reader()
    daemon._stderr_reader = _Stderr()
    monkeypatch.setattr(ltx_worker, "_terminate_process_tree", lambda *_: None)

    with pytest.raises(LtxWorkerError) as exc_info:
        daemon._execute(
            tmp_path / "request.json",
            request_id="protocol-details",
            timeout_seconds=1.0,
            cancel_event=None,
        )

    assert exc_info.value.code == "protocol_error"
    assert exc_info.value.details["stdout_line"] == "bad protocol line\n"
    assert exc_info.value.details["stderr_tail"] == "worker diagnostic"


def test_ltx_daemon_close_raises_if_the_child_survives_termination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Stdin:
        def write(self, data: bytes) -> int:
            return len(data)

        def flush(self) -> None:
            return None

    class _Process:
        pid = 12345
        stdin = _Stdin()

        def poll(self):
            return None

        def wait(self, timeout: float):
            raise subprocess.TimeoutExpired("ltx-daemon", timeout)

    class _Reader:
        def get(self, timeout: float) -> bytes:
            return b'{"op":"shutdown","ok":true}\n'

        def join(self, timeout: float = 2.0) -> None:
            return None

    daemon = LtxWorkerDaemon(LtxWorkerClient(LtxWorkerConfig()))
    process = _Process()
    daemon._process = process
    daemon._stdout_reader = _Reader()
    monkeypatch.setattr(ltx_worker, "_terminate_process_tree", lambda *_: None)

    with pytest.raises(LtxWorkerError) as exc_info:
        daemon.close()

    assert exc_info.value.code == "cleanup_failed"
    assert daemon._process is process


def test_daemon_timeout_kills_worker_and_next_window_restarts(tmp_path: Path) -> None:
    weights_root = _fake_weights(tmp_path / "weights")
    start_count = tmp_path / "starts.txt"
    stub = tmp_path / "restart_stub.py"
    stub.write_text(
        f'''import hashlib, json, os, sys, time
from pathlib import Path
count_path = Path({str(start_count)!r})
count = int(count_path.read_text() if count_path.exists() else "0") + 1
count_path.write_text(str(count))
for line in sys.stdin:
    command = json.loads(line)
    if command.get("op") == "shutdown":
        print(json.dumps({{"op": "shutdown", "ok": True}}), flush=True)
        break
    if count == 1:
        time.sleep(10)
    request_path = Path(command["request_path"])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    raw = (request_path.parent / request["crops"]["file"]).read_bytes()
    output_path = request_path.parent / request["output_file"]
    output_path.write_bytes(raw)
    descriptor = {{"file": request["output_file"], "shape": request["expected_output_shape"],
                  "dtype": "uint8", "color_order": request["output_color_order"],
                  "byte_length": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}}
    result = {{"protocol_version": 1, "request_id": request["request_id"], "ok": True,
              "error_code": None, "error_message": None, "output": descriptor, "runtime": {{}}}}
    (request_path.parent / request["result_file"]).write_text(json.dumps(result), encoding="utf-8")
    print(json.dumps({{"op": "restore", "ok": True, "exit_code": 0}}), flush=True)
''',
        encoding="utf-8",
    )
    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=tmp_path / "cache",
            temp_root=tmp_path / "temp",
            entry_script=stub,
            timeout_seconds=3.0,
            kill_grace_seconds=1.0,
        )
    )
    with client.persistent_session() as daemon:
        with pytest.raises(LtxWorkerError) as exc_info:
            daemon.restore(bytes(range(12)), crops_shape=(1, 2, 2, 3), crops_dtype="uint8")
        assert exc_info.value.code == "worker_timeout"
        assert not daemon.running
        result = daemon.restore(bytes(range(12)), crops_shape=(1, 2, 2, 3), crops_dtype="uint8")
        assert result.data == bytes(range(12))
    assert start_count.read_text() == "2"
