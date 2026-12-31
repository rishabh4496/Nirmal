from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

import nirmal.engines.ltx_subprocess_entry as ltx_entry
from nirmal.engines.ltx_worker import LtxWorkerClient, LtxWorkerConfig, LtxWorkerError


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
    assert resolver(total_bytes=12 * gib, free_bytes=10 * gib, explicit=4) == 4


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
