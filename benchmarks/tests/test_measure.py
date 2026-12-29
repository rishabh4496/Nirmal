"""Measurement parsing, process-runner, and safe-path tests (no inference)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import pytest

import benchmark_measure as measure
from benchmark_measure import BenchmarkMeasurementError


def _assert_measurement_shape(measurement: dict) -> None:
    assert set(measurement) == {"value", "method", "reason"}
    if measurement["value"] is None:
        assert isinstance(measurement["reason"], str) and measurement["reason"].strip()
        assert measurement["method"] is None or (
            isinstance(measurement["method"], str) and measurement["method"].strip()
        )
    else:
        assert isinstance(measurement["value"], int) and not isinstance(measurement["value"], bool)
        assert measurement["value"] >= 0
        assert isinstance(measurement["method"], str) and measurement["method"].strip()
        assert measurement["reason"] is None


def test_file_identity_and_sha256(tmp_path: Path) -> None:
    artifact = tmp_path / "sample.bin"
    artifact.write_bytes(b"abc")
    assert measure.sha256_file(artifact) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    identity = measure.file_identity(artifact, role="input")
    assert identity["role"] == "input"
    assert identity["path"] == str(artifact.resolve())
    assert identity["size_bytes"] == 3
    assert identity["sha256"] == measure.sha256_file(artifact)


def test_load_json_file_rejects_non_finite_constants(tmp_path: Path) -> None:
    bad = tmp_path / "nan.json"
    bad.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(BenchmarkMeasurementError, match="could not read JSON"):
        measure.load_json_file(bad)

    non_object = tmp_path / "array.json"
    non_object.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(BenchmarkMeasurementError, match="JSON object"):
        measure.load_settings_json(non_object)


def test_parse_nvidia_smi_gpus() -> None:
    text = (
        "0, NVIDIA GeForce RTX 4070, 621.47, 12282, 2005, 8.9\n"
        "1, Test GPU, 550.00, 24576, 0, 9.0\n"
    )
    gpus = measure.parse_nvidia_smi_gpus(text)
    assert gpus == [
        {
            "index": 0,
            "name": "NVIDIA GeForce RTX 4070",
            "driver_version": "621.47",
            "total_vram_bytes": 12282 * 1024 * 1024,
            "compute_capability": "8.9",
        },
        {
            "index": 1,
            "name": "Test GPU",
            "driver_version": "550.00",
            "total_vram_bytes": 24576 * 1024 * 1024,
            "compute_capability": "9.0",
        },
    ]
    assert measure.parse_nvidia_smi_gpus("") == []
    assert measure.parse_nvidia_smi_gpus("\n\n") == []

    for bad in (
        "0, GPU, 1.0, 1024, 0",
        "0, GPU, 1.0, 1024, 0, 8.9\n0, GPU2, 1.0, 1024, 0, 8.9",
        "0, GPU, 1.0, [N/A], 0, 8.9",
        "0, , 1.0, 1024, 0, 8.9",
        "x, GPU, 1.0, 1024, 0, 8.9",
    ):
        with pytest.raises(ValueError):
            measure.parse_nvidia_smi_gpus(bad)


def test_parse_nvidia_smi_compute_apps() -> None:
    text = (
        "12200, [N/A]\n"
        "123, 512\n"
        "456, N/A\n"
        "123, 1024\n"
    )
    apps = measure.parse_nvidia_smi_compute_apps(text)
    assert apps == {
        12200: None,
        123: 1024 * 1024 * 1024,
        456: None,
    }
    assert measure.parse_nvidia_smi_compute_apps("No running processes found\n") == {}
    assert measure.parse_nvidia_smi_compute_apps("") == {}

    for bad in ("not-a-pid, 512", "123", "123, -1", "123, nope"):
        with pytest.raises(ValueError):
            measure.parse_nvidia_smi_compute_apps(bad)


def test_capture_hardware_is_honest() -> None:
    hardware = measure.capture_hardware()
    assert set(hardware) == {
        "platform",
        "os",
        "cpu_model",
        "cpu_count",
        "ram_total",
        "gpus",
        "gpu_probe",
    }
    assert isinstance(hardware["platform"], str) and hardware["platform"]
    assert isinstance(hardware["os"], str) and hardware["os"]
    assert isinstance(hardware["cpu_model"], str) and hardware["cpu_model"]
    assert hardware["cpu_count"] is None or (
        isinstance(hardware["cpu_count"], int) and hardware["cpu_count"] >= 1
    )
    _assert_measurement_shape(hardware["ram_total"])
    probe = hardware["gpu_probe"]
    assert isinstance(probe["method"], str) and probe["method"]
    if probe["available"]:
        assert probe["reason"] is None
        assert hardware["gpus"]
        for gpu in hardware["gpus"]:
            assert gpu["total_vram_bytes"] > 0
    else:
        assert hardware["gpus"] == []
        assert isinstance(probe["reason"], str) and probe["reason"]


def test_runtime_probes_and_resolution() -> None:
    wrapper = measure.probe_wrapper_runtime()
    assert wrapper["source"] == "wrapper_environment"
    assert wrapper["python"] == platform.python_version()
    assert wrapper["executable"]
    assert isinstance(wrapper["packages"], dict)
    assert isinstance(wrapper["tools"], dict)

    probed = measure.probe_runtime_executable(sys.executable)
    assert probed["source"] == "runtime_exe_probe"
    assert probed["python"] == platform.python_version()
    assert probed["executable"]

    reported = {
        "python": "3.12.10",
        "implementation": "CPython",
        "packages": {"torch": "2.14.0+cu130"},
    }
    runtime = measure.resolve_runtime(reported, runtime_executable=sys.executable, tools={"ffmpeg": "x"})
    assert runtime["source"] == "stage_payload"
    assert runtime["python"] == "3.12.10"
    assert runtime["executable"] is None
    assert runtime["packages"] == {"torch": "2.14.0+cu130"}
    assert runtime["tools"] == {"ffmpeg": "x"}

    fallback = measure.resolve_runtime(
        {"python": None, "implementation": None, "packages": {}},
        runtime_executable=sys.executable,
        tools={},
    )
    assert fallback["source"] == "runtime_exe_probe"
    with pytest.raises(BenchmarkMeasurementError, match="without a Python version"):
        measure.resolve_runtime({"python": None, "packages": {"torch": "1.0"}})


def test_run_measured_command_success_and_memory_shape() -> None:
    result = measure.run_measured_command(
        [sys.executable, "-c", "import time; time.sleep(0.18)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        sample_interval_seconds=0.02,
    )
    assert result["exit_code"] == 0
    assert result["wall_seconds"] >= 0.1
    assert result["started_at"].endswith("Z")
    assert result["completed_at"].endswith("Z")
    _assert_measurement_shape(result["memory"]["peak_ram"])
    _assert_measurement_shape(result["memory"]["peak_vram"])


def test_run_measured_command_reports_exit_code() -> None:
    result = measure.run_measured_command(
        [sys.executable, "-c", "raise SystemExit(3)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        sample_interval_seconds=0.02,
    )
    assert result["exit_code"] == 3
    assert result["wall_seconds"] > 0
    _assert_measurement_shape(result["memory"]["peak_ram"])
    _assert_measurement_shape(result["memory"]["peak_vram"])


def test_run_measured_command_timeout_and_argument_validation() -> None:
    with pytest.raises(BenchmarkMeasurementError, match="timeout"):
        measure.run_measured_command(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout_seconds=0.1,
            sample_interval_seconds=0.02,
        )
    with pytest.raises(ValueError, match="non-empty sequence"):
        measure.run_measured_command([], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with pytest.raises(ValueError, match="non-empty sequence"):
        measure.run_measured_command("echo hello", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with pytest.raises(ValueError, match="sample_interval_seconds"):
        measure.run_measured_command(
            [sys.executable, "-c", "pass"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            sample_interval_seconds=0,
        )


def test_output_path_safety(tmp_path: Path) -> None:
    input_file = tmp_path / "input.bin"
    input_file.write_bytes(b"input")
    weights_root = tmp_path / "weights"
    weights_root.mkdir()
    model_file = weights_root / "model.bin"
    model_file.write_bytes(b"weights")

    with pytest.raises(ValueError, match="must not replace"):
        measure.validate_output_path(input_file, force=True, protected_paths=[input_file])
    with pytest.raises(ValueError, match="outside read-only root"):
        measure.validate_output_path(
            weights_root / "out.json",
            force=True,
            read_only_roots=[weights_root],
        )
    with pytest.raises(ValueError, match="outside read-only root"):
        measure.validate_fresh_path(
            weights_root / "result.json",
            label="stage result JSON",
            read_only_roots=[weights_root],
        )

    existing = tmp_path / "out.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        measure.validate_output_path(existing, force=False)
    assert measure.validate_output_path(existing, force=True) == existing.resolve()

    fresh = tmp_path / "fresh.json"
    assert measure.validate_fresh_result_path(fresh) == fresh.resolve()
    fresh.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        measure.validate_fresh_result_path(fresh)

    not_a_dir = tmp_path / "file-parent"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="parent is not a directory"):
        measure.validate_fresh_path(not_a_dir / "child.json", label="stage result JSON")


def test_publish_json_and_disk_footprint(tmp_path: Path) -> None:
    target = tmp_path / "record.json"
    payload = {"b": 1, "a": "value"}
    measure.publish_json(target, payload, force=False)
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    with pytest.raises(FileExistsError):
        measure.publish_json(target, {"a": 2}, force=False)
    measure.publish_json(target, {"a": 2}, force=True)
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 2}

    artifacts = [
        {"role": "input", "size_bytes": 10},
        {"role": "model", "size_bytes": 20},
        {"role": "model_metadata", "size_bytes": 5},
        {"role": "output", "size_bytes": 30},
        {"role": "result", "size_bytes": 100},
    ]
    disk = measure.build_disk_footprint(artifacts)
    assert disk["input_bytes"] == 10
    assert disk["model_bytes"] == 25
    assert disk["output_bytes"] == 30
    assert disk["total_bytes"] == 65
    assert disk["method"]


def test_hash_input_artifacts_detects_mutation(tmp_path: Path) -> None:
    artifact = tmp_path / "input.mp4"
    artifact.write_bytes(b"first")
    pending = measure.hash_input_artifacts([("input", artifact)])
    assert pending[0].identity["size_bytes"] == 5
    measure.verify_inputs_unchanged(pending)
    artifact.write_bytes(b"second-content")
    with pytest.raises(BenchmarkMeasurementError, match="changed during the run"):
        measure.verify_inputs_unchanged(pending)


def test_hash_input_artifacts_detects_same_size_mutation_with_restored_mtime(tmp_path: Path) -> None:
    artifact = tmp_path / "input.mp4"
    artifact.write_bytes(b"first")
    pending = measure.hash_input_artifacts([("input", artifact)])
    old_stat = artifact.stat()
    artifact.write_bytes(b"other")
    os.utime(artifact, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    assert artifact.stat().st_size == pending[0].identity["size_bytes"]
    assert artifact.stat().st_mtime_ns == pending[0].stat_signature[1]
    with pytest.raises(BenchmarkMeasurementError, match="changed during the run"):
        measure.verify_inputs_unchanged(pending)
