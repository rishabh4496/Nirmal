"""Focused unit and subprocess boundary tests for nirmal.engines.ltx_*.

These tests exercise protocol validation, RGB/BGR conversion, environment
isolation, read-only weights checks, disabled/unavailable interpreters, real
``ltx_subprocess_entry.py`` unavailability when Kukkiri is absent, subprocess
failures, invalid responses (shape/dtype/NaN), bounded pipe capture, timeouts,
cancellation, and temp cleanup.

No test in this file performs or claims real LTX model inference.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import nirmal.engines.ltx_worker as ltx_worker_module
from nirmal.core.errors import PrerequisiteUnavailableError
from nirmal.engines import (
    WORKER_CACHE_ENV_VARS,
    LtxAvailability,
    LtxBounds,
    LtxWorkerClient,
    LtxWorkerConfig,
    LtxWorkerError,
    LtxWorkerErrorCode,
    LtxWorkerRequest,
    LtxWorkerResult,
    LtxWorkerUnavailableError,
    TensorDescriptor,
    build_worker_env,
    check_ltx_weights_present,
    convert_rgb_bgr_bytes,
    extract_buffer_info,
    is_path_within,
    read_and_validate_tensor_file,
    resolve_kukkiri_weights_dir,
    validate_frame_buffer,
    validate_manifest_bytes,
    write_tensor_file,
)


def _make_fake_ltx_weights(root: Path, version: str = "ltx-v1.2") -> Path:
    """Create empty placeholder files to satisfy read-only layout checks only."""
    ver_dir = root / version
    shared = root / "shared" / "ltx-2.5-22b-distilled"
    ver_dir.mkdir(parents=True, exist_ok=True)
    shared.mkdir(parents=True, exist_ok=True)
    for path in (
        shared / "ltx-transformer.safetensors",
        shared / "ltx-vae.safetensors",
        shared / "ltx-prompt.safetensors",
        ver_dir / f"{version}-lora.safetensors",
    ):
        path.write_bytes(b"placeholder-not-weights")
    return root


def _sample_rgb_bytes(n: int = 2, h: int = 4, w: int = 4) -> tuple[bytes, tuple[int, int, int, int]]:
    data = bytearray()
    for frame in range(n):
        for y in range(h):
            for x in range(w):
                r = (frame * 37 + x * 13 + y * 5) % 256
                g = (frame * 17 + x * 7 + y * 19 + 40) % 256
                b = (frame * 53 + x * 3 + y * 11 + 90) % 256
                data.extend((r, g, b))
    return bytes(data), (n, h, w, 3)


def _write_stub_entry(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timeout_seconds", float("nan")),
        ("timeout_seconds", float("inf")),
        ("timeout_seconds", float("-inf")),
        ("kill_grace_seconds", float("nan")),
        ("kill_grace_seconds", float("inf")),
    ],
)
def test_worker_config_rejects_nonfinite_deadlines(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        LtxWorkerConfig(**{field: value})


@pytest.mark.parametrize("timeout_seconds", [float("nan"), float("inf")])
def test_restore_rejects_nonfinite_timeout_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeout_seconds: float) -> None:
    client = LtxWorkerClient(LtxWorkerConfig(enabled=True))
    monkeypatch.setattr(client, "check_availability", lambda **_: LtxAvailability(available=True))

    with pytest.raises(LtxWorkerError) as exc_info:
        client.restore(
            b"\0" * 12,
            crops_shape=(1, 2, 2, 3),
            crops_dtype="uint8",
            timeout_seconds=timeout_seconds,
        )

    assert exc_info.value.code == LtxWorkerErrorCode.INVALID_REQUEST.value


def test_cleanup_failure_is_reported_without_exposing_temp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights_root = _make_fake_ltx_weights(tmp_path / "weights")
    temp_root = tmp_path / "temp"
    stub = _write_stub_entry(tmp_path / "crash_before_result.py", "import sys; sys.exit(7)")
    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=tmp_path / "cache",
            temp_root=temp_root,
            entry_script=stub,
        )
    )
    crops, shape = _sample_rgb_bytes(1, 2, 2)

    with monkeypatch.context() as patcher:
        patcher.setattr(ltx_worker_module, "_cleanup_work_dir", lambda _path: "permission denied")
        with pytest.raises(LtxWorkerError) as exc_info:
            client.restore(crops, crops_shape=shape, crops_dtype="uint8")

    assert exc_info.value.code == LtxWorkerErrorCode.SUBPROCESS_FAILED.value
    assert "permission denied" not in str(exc_info.value)
    assert str(temp_root) not in str(exc_info.value)
    assert len(list(temp_root.glob("ltx_*"))) == 1
    for stale_work_dir in temp_root.glob("ltx_*"):
        assert ltx_worker_module._cleanup_work_dir(stale_work_dir) is None


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in proc.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_engines_package_never_imports_heavy_ml_stack():
    forbidden = {"torch", "numpy", "kukkiri", "ltx_core", "ltx_pipelines"}
    code = (
        "import sys; import nirmal.engines; "
        f"print(','.join(sorted(m for m in {sorted(forbidden)!r} if m in sys.modules)))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == ""


def test_ltx_entrypoint_kwargs_match_reference_kukkiri_signature():
    repo_root = Path(__file__).resolve().parents[2]
    ltx_py = repo_root / "reference" / "kukkiri" / "kukkiri" / "ltx.py"
    if not ltx_py.is_file():
        pytest.skip("reference/kukkiri/kukkiri/ltx.py not present")

    tree = ast.parse(ltx_py.read_text(encoding="utf-8"))
    ltx_cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LtxRestorer"
    )
    methods = {
        node.name: node
        for node in ltx_cls.body
        if isinstance(node, ast.FunctionDef)
    }
    init_args = [arg.arg for arg in methods["__init__"].args.args]
    restore_args = [arg.arg for arg in methods["restore_canvas"].args.args]

    assert init_args == [
        "self",
        "weights_dir",
        "device",
        "compile",
        "resident_blocks",
        "strength",
        "adapter",
        "map_blocks",
        "version",
        "low_memory",
    ]
    assert restore_args == ["self", "crops", "lead"]

    entry_py = repo_root / "nirmal-core" / "nirmal" / "engines" / "ltx_subprocess_entry.py"
    entry_tree = ast.parse(entry_py.read_text(encoding="utf-8"))
    found_init_kwargs: set[str] | None = None
    found_restore_call = False
    for node in ast.walk(entry_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "LtxRestorer":
            found_init_kwargs = {kw.arg for kw in node.keywords if kw.arg is not None}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "restore_canvas":
            assert len(node.args) == 1
            assert {kw.arg for kw in node.keywords} == {"lead"}
            found_restore_call = True

    assert found_init_kwargs == set(init_args[1:])
    assert found_restore_call


def test_rgb_bgr_conversion_is_explicit_and_reversible():
    rgb = bytes([10, 20, 30, 40, 50, 60])
    shape = (1, 1, 2, 3)
    bgr = convert_rgb_bgr_bytes(rgb, shape)
    assert bgr == bytes([30, 20, 10, 60, 50, 40])
    assert convert_rgb_bgr_bytes(bgr, shape) == rgb

    with pytest.raises(LtxWorkerError) as exc_info:
        convert_rgb_bgr_bytes(rgb[:-1], shape)
    assert exc_info.value.code == LtxWorkerErrorCode.INVALID_REQUEST.value


def test_tensor_descriptor_and_request_result_validation():
    raw, shape = _sample_rgb_bytes(2, 2, 2)
    digest = hashlib.sha256(raw).hexdigest()
    good = TensorDescriptor(
        file="crops.bin",
        shape=shape,
        dtype="uint8",
        color_order="RGB",
        byte_length=len(raw),
        sha256=digest,
    )
    assert good.sha256 == digest

    for bad_file in ("../crops.bin", "sub/crops.bin", "..", ".hidden"):
        with pytest.raises(ValidationError):
            TensorDescriptor(
                file=bad_file,
                shape=shape,
                dtype="uint8",
                color_order="RGB",
                byte_length=len(raw),
                sha256=digest,
            )

    with pytest.raises(ValidationError):
        TensorDescriptor(
            file="crops.bin",
            shape=(2, 2, 2, 4),
            dtype="uint8",
            color_order="RGB",
            byte_length=2 * 2 * 2 * 4,
            sha256=digest,
        )

    with pytest.raises(ValidationError):
        TensorDescriptor(
            file="crops.bin",
            shape=shape,
            dtype="uint8",
            color_order="RGB",
            byte_length=len(raw) + 1,
            sha256=digest,
        )

    lead_raw, lead_shape = _sample_rgb_bytes(1, 2, 3)
    bad_lead = TensorDescriptor(
        file="lead.bin",
        shape=lead_shape,
        dtype="uint8",
        color_order="RGB",
        byte_length=len(lead_raw),
        sha256=hashlib.sha256(lead_raw).hexdigest(),
    )
    with pytest.raises(ValidationError):
        LtxWorkerRequest(
            request_id="req1",
            weights_root="D:/weights",
            crops=good,
            lead=bad_lead,
            expected_output_shape=shape,
        )

    with pytest.raises(ValidationError):
        LtxWorkerRequest(
            request_id="req1",
            weights_root="D:/weights",
            weights_version="unsupported-v9",
            crops=good,
            expected_output_shape=shape,
        )

    with pytest.raises(ValidationError):
        LtxWorkerRequest(
            request_id="req1",
            weights_root="D:/weights",
            crops=good,
            expected_output_shape=(1, 2, 2, 3),
        )

    with pytest.raises(ValidationError):
        LtxWorkerRequest(
            request_id="req1",
            weights_root="D:/weights",
            crops=good,
            strength=float("nan"),
            expected_output_shape=shape,
        )

    with pytest.raises(ValidationError):
        LtxWorkerResult(request_id="req1", ok=True, output=None)
    with pytest.raises(ValidationError):
        LtxWorkerResult(request_id="req1", ok=False, error_code=None)
    with pytest.raises(ValidationError):
        LtxWorkerResult(request_id="req1", ok=True, output=good, error_code="oops")


def test_validate_frame_buffer_checks_bounds_dtype_shape_and_finiteness():
    bounds = LtxBounds(max_frames=4, max_height=8, max_width=8, max_tensor_bytes=1024)
    raw, shape = _sample_rgb_bytes(1, 2, 2)

    validate_frame_buffer(
        raw, shape=shape, dtype="uint8", color_order="RGB", bounds=bounds, expected_shape=shape
    )

    with pytest.raises(LtxWorkerError, match="exceeds bounds"):
        validate_frame_buffer(
            b"\x00" * (5 * 2 * 2 * 3), shape=(5, 2, 2, 3), dtype="uint8", color_order="RGB", bounds=bounds
        )

    with pytest.raises(LtxWorkerError, match="dtype mismatch"):
        f32 = struct.pack("<12f", *[0.5] * 12)
        validate_frame_buffer(
            f32,
            shape=(1, 2, 2, 3),
            dtype="float32",
            color_order="RGB",
            bounds=bounds,
            expected_dtype="uint8",
            error_code=LtxWorkerErrorCode.INVALID_RESPONSE,
        )

    for bad_value in (float("nan"), float("inf"), float("-inf")):
        f32_bad = struct.pack("<12f", bad_value, *([0.0] * 11))
        with pytest.raises(LtxWorkerError, match="non-finite") as exc_info:
            validate_frame_buffer(
                f32_bad,
                shape=(1, 2, 2, 3),
                dtype="float32",
                color_order="RGB",
                bounds=bounds,
                expected_dtype="uint8",
                error_code=LtxWorkerErrorCode.INVALID_RESPONSE,
            )
        assert exc_info.value.code == LtxWorkerErrorCode.INVALID_RESPONSE.value

    f16_nan = struct.pack("<12e", float("nan"), *([0.0] * 11))
    with pytest.raises(LtxWorkerError, match="non-finite"):
        validate_frame_buffer(
            f16_nan,
            shape=(1, 2, 2, 3),
            dtype="float16",
            color_order="RGB",
            bounds=bounds,
            expected_dtype="float16",
            error_code=LtxWorkerErrorCode.INVALID_RESPONSE,
        )


def test_extract_buffer_info_supports_duck_typed_ndarray_without_numpy():
    class _FakeFlags:
        c_contiguous = False

    class _FakeArray:
        shape = (1, 1, 2, 3)
        dtype = type("D", (), {"name": "uint8"})()
        flags = _FakeFlags()

        def tobytes(self, order: str = "C") -> bytes:
            assert order == "C"
            return bytes([1, 2, 3, 4, 5, 6])

    raw, shape, dtype = extract_buffer_info(_FakeArray())
    assert raw == bytes([1, 2, 3, 4, 5, 6])
    assert shape == (1, 1, 2, 3)
    assert dtype == "uint8"

    with pytest.raises(LtxWorkerError):
        extract_buffer_info(b"\x00" * 6)


def test_tensor_file_and_manifest_roundtrip_and_tamper_rejection(tmp_path: Path):
    bounds = LtxBounds(max_frames=4, max_height=8, max_width=8, max_tensor_bytes=1024)
    raw, shape = _sample_rgb_bytes(1, 2, 3)
    desc = write_tensor_file(
        tmp_path, "crops.bin", raw, shape=shape, dtype="uint8", color_order="RGB", bounds=bounds
    )
    loaded = read_and_validate_tensor_file(
        tmp_path,
        desc,
        expected_shape=shape,
        expected_dtype="uint8",
        expected_color_order="RGB",
        bounds=bounds,
    )
    assert loaded == raw

    with pytest.raises(LtxWorkerError, match="color_order mismatch"):
        read_and_validate_tensor_file(
            tmp_path,
            desc,
            expected_shape=shape,
            expected_dtype="uint8",
            expected_color_order="BGR",
            bounds=bounds,
        )

    # Corrupt one byte -> sha256 mismatch
    target = tmp_path / "crops.bin"
    target.write_bytes(bytes([raw[0] ^ 0xFF]) + raw[1:])
    with pytest.raises(LtxWorkerError, match="sha256 mismatch"):
        read_and_validate_tensor_file(
            tmp_path,
            desc,
            expected_shape=shape,
            expected_dtype="uint8",
            expected_color_order="RGB",
            bounds=bounds,
        )

    big_manifest = tmp_path / "big.json"
    big_manifest.write_bytes(b"{" + b" " * 200 + b"}")
    with pytest.raises(LtxWorkerError, match="outside bounds"):
        validate_manifest_bytes(big_manifest, max_bytes=100, error_code=LtxWorkerErrorCode.PROTOCOL_ERROR)


def test_env_isolation_redirects_all_caches_and_blocks_forbidden_roots(tmp_path: Path):
    weights_root = _make_fake_ltx_weights(tmp_path / "weights_ro")
    work_dir = tmp_path / "work"
    cache_root = tmp_path / "cache"
    forbidden = tmp_path / "kukkiri_install"
    forbidden.mkdir()

    base_env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "TORCHINDUCTOR_CACHE_DIR": str(forbidden / "inductor"),
        "TRITON_CACHE_DIR": str(forbidden / "triton"),
        "HF_HOME": str(forbidden / "hf"),
        "TEMP": str(forbidden / "tmp"),
        "KUKKIRI_WEIGHTS": str(forbidden / "models"),
        "UNRELATED_SECRET": "should-not-leak",
    }
    env = build_worker_env(
        work_dir,
        cache_root,
        weights_root,
        base_env=base_env,
        forbidden_roots=(forbidden,),
    )

    assert "UNRELATED_SECRET" not in env
    assert "KUKKIRI_WEIGHTS" not in env
    assert env["KUKKIRI_WEIGHTS_ROOT"] == str(weights_root.resolve())
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"

    for var in WORKER_CACHE_ENV_VARS:
        target = Path(env[var])
        assert target.is_dir()
        assert not is_path_within(target, forbidden)
        assert not is_path_within(target, weights_root)
        if var in ("TEMP", "TMP", "TMPDIR"):
            assert is_path_within(target, work_dir)
        else:
            assert is_path_within(target, cache_root)

    # Reject cache/work inside forbidden root or weights_root.
    with pytest.raises(LtxWorkerError) as exc_info:
        build_worker_env(forbidden / "sub", cache_root, weights_root, forbidden_roots=(forbidden,))
    assert exc_info.value.code == LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN.value

    with pytest.raises(LtxWorkerError) as exc_info:
        build_worker_env(work_dir, weights_root / "inductor", weights_root, forbidden_roots=(forbidden,))
    assert exc_info.value.code == LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN.value

    # Sibling directory sharing a string prefix must NOT be falsely rejected.
    sibling = tmp_path / "kukkiri_install_nirmal_cache"
    assert not is_path_within(sibling, forbidden)
    env_sibling = build_worker_env(work_dir, sibling, weights_root, forbidden_roots=(forbidden,))
    assert is_path_within(env_sibling["TORCHINDUCTOR_CACHE_DIR"], sibling)

    # Protected variables cannot be overridden by extra_env.
    with pytest.raises(LtxWorkerError) as exc_info:
        build_worker_env(
            work_dir,
            cache_root,
            weights_root,
            forbidden_roots=(forbidden,),
            extra_env={"TORCHINDUCTOR_CACHE_DIR": str(forbidden)},
        )
    assert exc_info.value.code == LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN.value

    if os.name == "nt":
        with pytest.raises(LtxWorkerError) as exc_info:
            build_worker_env(work_dir, r"F:\kukkiri\cache", weights_root)
        assert exc_info.value.code == LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN.value


def test_weights_dir_resolution_and_read_only_presence_check(tmp_path: Path):
    weights_root = _make_fake_ltx_weights(tmp_path / "models", version="ltx-v1.2")
    resolved = resolve_kukkiri_weights_dir(weights_root, "ltx-v1.2")
    assert resolved == weights_root / "ltx-v1.2"
    assert resolve_kukkiri_weights_dir(resolved, "ltx-v1.2") == resolved

    ok, missing = check_ltx_weights_present(resolved, "ltx-v1.2")
    assert ok is True
    assert missing == []

    (resolved / "ltx-v1.2-lora.safetensors").unlink()
    ok, missing = check_ltx_weights_present(resolved, "ltx-v1.2")
    assert ok is False
    assert len(missing) == 1

    alt_adapter = tmp_path / "custom-lora.safetensors"
    alt_adapter.write_bytes(b"placeholder")
    ok, missing = check_ltx_weights_present(resolved, "ltx-v1.2", adapter_path=alt_adapter)
    assert ok is True
    assert missing == []


def test_disabled_missing_interpreter_and_missing_weights_report_unavailable(tmp_path: Path):
    crops, shape = _sample_rgb_bytes(1, 2, 2)
    weights_root = _make_fake_ltx_weights(tmp_path / "weights")
    cache_root = tmp_path / "cache"
    temp_root = tmp_path / "temp"

    disabled = LtxWorkerClient(LtxWorkerConfig(enabled=False))
    avail = disabled.check_availability()
    assert not avail.available
    assert avail.code == LtxWorkerErrorCode.DISABLED.value
    with pytest.raises(LtxWorkerUnavailableError) as exc_info:
        disabled.restore(crops, crops_shape=shape, crops_dtype="uint8")
    assert isinstance(exc_info.value, PrerequisiteUnavailableError)
    assert exc_info.value.code == LtxWorkerErrorCode.DISABLED.value

    missing_interp = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=tmp_path / "does-not-exist-python.exe",
            weights_root=weights_root,
            cache_root=cache_root,
            temp_root=temp_root,
        )
    )
    avail = missing_interp.check_availability()
    assert not avail.available
    assert avail.code == LtxWorkerErrorCode.INTERPRETER_UNAVAILABLE.value
    with pytest.raises(LtxWorkerUnavailableError) as exc_info:
        missing_interp.restore(crops, crops_shape=shape, crops_dtype="uint8")
    assert exc_info.value.code == LtxWorkerErrorCode.INTERPRETER_UNAVAILABLE.value

    empty_weights = tmp_path / "empty_weights"
    empty_weights.mkdir()
    missing_weights = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=empty_weights,
            cache_root=cache_root,
            temp_root=temp_root,
        )
    )
    avail = missing_weights.check_availability()
    assert not avail.available
    assert avail.code == LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE.value
    assert len(avail.missing_weights) == 4
    with pytest.raises(LtxWorkerUnavailableError) as exc_info:
        missing_weights.restore(crops, crops_shape=shape, crops_dtype="uint8")
    assert exc_info.value.code == LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE.value


def test_real_subprocess_entrypoint_reports_runtime_unavailable_and_cleans_up(tmp_path: Path):
    """Runs the real ltx_subprocess_entry.py with a Python lacking Kukkiri."""
    if subprocess.run([sys.executable, "-c", "import kukkiri"], capture_output=True).returncode == 0:
        pytest.skip("Current interpreter unexpectedly has kukkiri installed")

    weights_root = _make_fake_ltx_weights(tmp_path / "weights")
    before = _snapshot_tree(weights_root)
    cache_root = tmp_path / "cache"
    temp_root = tmp_path / "temp"
    crops, shape = _sample_rgb_bytes(1, 2, 2)

    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=cache_root,
            temp_root=temp_root,
            timeout_seconds=15.0,
        )
    )
    with pytest.raises(LtxWorkerUnavailableError) as exc_info:
        client.restore(crops, crops_shape=shape, crops_dtype="uint8", input_color_order="RGB")

    assert exc_info.value.code == LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value
    assert "runtime_unavailable" in str(exc_info.value.code)
    assert list(temp_root.glob("ltx_*")) == []
    assert _snapshot_tree(weights_root) == before


def test_boundary_transport_env_and_rgb_bgr_contract_with_stub_entry(tmp_path: Path):
    """Tests host-to-worker transport, env isolation, and cleanup via a stub.

    This stub does NOT perform or simulate model inference; it records received
    environment variables and echoes input bytes after explicit channel swap.
    """
    weights_root = _make_fake_ltx_weights(tmp_path / "weights")
    cache_root = tmp_path / "cache"
    temp_root = tmp_path / "temp"
    env_dump = tmp_path / "seen_env.json"

    stub = _write_stub_entry(
        tmp_path / "stub_echo.py",
        f"""
import argparse, hashlib, json, os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--request", required=True)
args = parser.parse_args()
req_path = Path(args.request)
req = json.loads(req_path.read_text(encoding="utf-8"))
work_dir = req_path.parent
Path({str(env_dump)!r}).write_text(json.dumps({{
    "cwd": os.getcwd(),
    "env": dict(os.environ),
    "input_color_order": req["crops"]["color_order"],
    "output_color_order": req["output_color_order"],
    "has_lead": req["lead"] is not None,
}}), encoding="utf-8")

raw = (work_dir / req["crops"]["file"]).read_bytes()
# Convert input RGB -> BGR, then BGR -> requested output order (identity for RGB->RGB, swap for RGB->BGR).
bgr = bytearray(len(raw))
bgr[0::3] = raw[2::3]
bgr[1::3] = raw[1::3]
bgr[2::3] = raw[0::3]
if req["output_color_order"] == "RGB":
    out = bytearray(len(bgr))
    out[0::3] = bgr[2::3]
    out[1::3] = bgr[1::3]
    out[2::3] = bgr[0::3]
    out_bytes = bytes(out)
else:
    out_bytes = bytes(bgr)

(work_dir / req["output_file"]).write_bytes(out_bytes)
(work_dir / req["result_file"]).write_text(json.dumps({{
    "protocol_version": 1,
    "request_id": req["request_id"],
    "ok": True,
    "error_code": None,
    "error_message": None,
    "output": {{
        "file": req["output_file"],
        "shape": req["expected_output_shape"],
        "dtype": "uint8",
        "color_order": req["output_color_order"],
        "byte_length": len(out_bytes),
        "sha256": hashlib.sha256(out_bytes).hexdigest(),
    }},
    "runtime": {{"stub": True}},
}}), encoding="utf-8")
""",
    )

    crops, shape = _sample_rgb_bytes(2, 2, 2)
    lead, lead_shape = _sample_rgb_bytes(1, 2, 2)
    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=cache_root,
            temp_root=temp_root,
            entry_script=stub,
        )
    )
    result = client.restore(
        crops,
        crops_shape=shape,
        crops_dtype="uint8",
        input_color_order="RGB",
        lead=lead,
        lead_shape=lead_shape,
        lead_dtype="uint8",
        output_color_order="BGR",
    )
    assert result.shape == shape
    assert result.dtype == "uint8"
    assert result.color_order == "BGR"
    assert result.data == convert_rgb_bgr_bytes(crops, shape)
    assert list(temp_root.glob("ltx_*")) == []

    seen = json.loads(env_dump.read_text(encoding="utf-8"))
    assert is_path_within(seen["cwd"], temp_root)
    assert seen["input_color_order"] == "RGB"
    assert seen["output_color_order"] == "BGR"
    assert seen["has_lead"] is True
    assert seen["env"]["KUKKIRI_WEIGHTS_ROOT"] == str(weights_root.resolve())
    for var in WORKER_CACHE_ENV_VARS:
        if var in ("TEMP", "TMP", "TMPDIR"):
            assert is_path_within(seen["env"][var], temp_root)
        else:
            assert is_path_within(seen["env"][var], cache_root)


@pytest.mark.parametrize(
    ("stub_name", "stub_body", "expected_code"),
    [
        (
            "crash_no_result.py",
            "import sys; sys.stderr.write('boom' * 5000); sys.exit(7)",
            LtxWorkerErrorCode.SUBPROCESS_FAILED.value,
        ),
        (
            "bad_json.py",
            """
import json, sys
from pathlib import Path
p = Path(sys.argv[sys.argv.index("--request") + 1])
r = json.loads(p.read_text())
(p.parent / r["result_file"]).write_text("{not-json", encoding="utf-8")
""",
            LtxWorkerErrorCode.PROTOCOL_ERROR.value,
        ),
        (
            "wrong_shape.py",
            """
import hashlib, json, sys
from pathlib import Path
p = Path(sys.argv[sys.argv.index("--request") + 1])
r = json.loads(p.read_text())
out = b"\\x00" * (1 * 1 * 1 * 3)
(p.parent / r["output_file"]).write_bytes(out)
(p.parent / r["result_file"]).write_text(json.dumps({
    "protocol_version": 1, "request_id": r["request_id"], "ok": True,
    "error_code": None, "error_message": None,
    "output": {"file": r["output_file"], "shape": [1, 1, 1, 3], "dtype": "uint8",
               "color_order": r["output_color_order"], "byte_length": len(out),
               "sha256": hashlib.sha256(out).hexdigest()},
    "runtime": {},
}))
""",
            LtxWorkerErrorCode.INVALID_RESPONSE.value,
        ),
        (
            "nan_float_output.py",
            """
import hashlib, json, struct, sys
from pathlib import Path
p = Path(sys.argv[sys.argv.index("--request") + 1])
r = json.loads(p.read_text())
n, h, w, c = r["expected_output_shape"]
count = n * h * w * c
out = struct.pack(f"<{count}f", float("nan"), *([0.0] * (count - 1)))
(p.parent / r["output_file"]).write_bytes(out)
(p.parent / r["result_file"]).write_text(json.dumps({
    "protocol_version": 1, "request_id": r["request_id"], "ok": True,
    "error_code": None, "error_message": None,
    "output": {"file": r["output_file"], "shape": [n, h, w, c], "dtype": "float32",
               "color_order": r["output_color_order"], "byte_length": len(out),
               "sha256": hashlib.sha256(out).hexdigest()},
    "runtime": {},
}))
""",
            LtxWorkerErrorCode.INVALID_RESPONSE.value,
        ),
        (
            "wrong_request_id.py",
            """
import json, sys
from pathlib import Path
p = Path(sys.argv[sys.argv.index("--request") + 1])
r = json.loads(p.read_text())
(p.parent / r["result_file"]).write_text(json.dumps({
    "protocol_version": 1, "request_id": "other-id", "ok": False,
    "error_code": "inference_failed", "error_message": "bad",
    "output": None, "runtime": {},
}))
""",
            LtxWorkerErrorCode.PROTOCOL_ERROR.value,
        ),
    ],
)
def test_subprocess_failures_and_invalid_responses_cleanup(
    tmp_path: Path, stub_name: str, stub_body: str, expected_code: str
):
    weights_root = _make_fake_ltx_weights(tmp_path / "weights")
    cache_root = tmp_path / "cache"
    temp_root = tmp_path / "temp"
    stub = _write_stub_entry(tmp_path / stub_name, stub_body)
    crops, shape = _sample_rgb_bytes(1, 2, 2)

    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=cache_root,
            temp_root=temp_root,
            bounds=LtxBounds(max_output_capture_bytes=2048),
            entry_script=stub,
        )
    )
    with pytest.raises(LtxWorkerError) as exc_info:
        client.restore(crops, crops_shape=shape, crops_dtype="uint8")

    assert exc_info.value.code == expected_code
    assert list(temp_root.glob("ltx_*")) == []
    if stub_name == "crash_no_result.py":
        assert exc_info.value.details["stderr_truncated"] is True
        assert len(exc_info.value.details["stderr_tail"]) <= 2048


def test_timeout_kills_process_and_cleans_up(tmp_path: Path):
    weights_root = _make_fake_ltx_weights(tmp_path / "weights")
    cache_root = tmp_path / "cache"
    temp_root = tmp_path / "temp"
    pid_file = tmp_path / "worker.pid"
    stub = _write_stub_entry(
        tmp_path / "sleep_forever.py",
        f"import os, time; from pathlib import Path; Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(30)",
    )
    crops, shape = _sample_rgb_bytes(1, 2, 2)

    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=cache_root,
            temp_root=temp_root,
            timeout_seconds=0.4,
            entry_script=stub,
        )
    )
    started = time.monotonic()
    with pytest.raises(LtxWorkerError) as exc_info:
        client.restore(crops, crops_shape=shape, crops_dtype="uint8")
    elapsed = time.monotonic() - started

    assert exc_info.value.code == LtxWorkerErrorCode.TIMEOUT.value
    assert exc_info.value.retryable is True
    assert elapsed < 10.0
    assert list(temp_root.glob("ltx_*")) == []
    if pid_file.is_file():
        assert not _pid_alive(int(pid_file.read_text().strip()))


def test_cancellation_kills_process_and_cleans_up(tmp_path: Path):
    weights_root = _make_fake_ltx_weights(tmp_path / "weights")
    cache_root = tmp_path / "cache"
    temp_root = tmp_path / "temp"
    pid_file = tmp_path / "worker.pid"
    stub = _write_stub_entry(
        tmp_path / "sleep_cancel.py",
        f"import os, time; from pathlib import Path; Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(30)",
    )
    crops, shape = _sample_rgb_bytes(1, 2, 2)

    # Pre-cancelled event never launches subprocess.
    pre_cancelled = threading.Event()
    pre_cancelled.set()
    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=cache_root,
            temp_root=temp_root,
            timeout_seconds=15.0,
            entry_script=stub,
        )
    )
    with pytest.raises(LtxWorkerError) as exc_info:
        client.restore(crops, crops_shape=shape, crops_dtype="uint8", cancel_event=pre_cancelled)
    assert exc_info.value.code == LtxWorkerErrorCode.CANCELLED.value
    assert not pid_file.exists()

    # Active cancellation kills running subprocess and cleans up work_dir.
    cancel = threading.Event()
    timer = threading.Timer(0.35, cancel.set)
    timer.start()
    try:
        with pytest.raises(LtxWorkerError) as exc_info:
            client.restore(crops, crops_shape=shape, crops_dtype="uint8", cancel_event=cancel)
    finally:
        timer.cancel()

    assert exc_info.value.code == LtxWorkerErrorCode.CANCELLED.value
    assert list(temp_root.glob("ltx_*")) == []
    if pid_file.is_file():
        assert not _pid_alive(int(pid_file.read_text().strip()))
