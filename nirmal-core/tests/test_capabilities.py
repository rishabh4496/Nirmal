"""Focused tests for read-only optional-backend capability reporting."""

from __future__ import annotations

import builtins
import importlib.machinery
import importlib.util
import subprocess
from types import SimpleNamespace

import pytest

from nirmal.api import capabilities


EXPECTED_BACKEND_KEYS = {
    "torch",
    "tensorrt",
    "tensorrt_rtx",
    "PyNvVideoCodec",
    "rfdetr",
    "ltx",
    "openvino",
    "nncf",
    "optimum",
    "modelopt",
    "rtx_video_sdk",
}


def _stub_host_probes(monkeypatch: pytest.MonkeyPatch, system_name: str) -> None:
    monkeypatch.setattr(capabilities.platform, "system", lambda: system_name)
    monkeypatch.setattr(
        capabilities,
        "_tool_version",
        lambda name: {"available": False, "path": None, "version": None, "reason": f"{name} missing"},
    )
    monkeypatch.setattr(capabilities, "_gpu_probe", lambda: ([], {"available": False, "reason": "no gpu"}))
    monkeypatch.setattr(capabilities, "_host_memory", lambda: {"total_bytes": None, "available_bytes": None})


def _fake_spec(name: str) -> importlib.machinery.ModuleSpec:
    return importlib.machinery.ModuleSpec(name=name, loader=None)


def test_ffmpeg_capabilities_report_only_observed_video_encoders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        capabilities,
        "_tool_version",
        lambda name: {
            "available": name == "ffmpeg",
            "path": "C:\\ffmpeg.exe" if name == "ffmpeg" else None,
            "version": "ffmpeg test build" if name == "ffmpeg" else None,
            "reason": None if name == "ffmpeg" else "ffprobe missing",
        },
    )
    monkeypatch.setattr(capabilities, "_gpu_probe", lambda: ([], {"available": False, "reason": "not probed"}))
    monkeypatch.setattr(capabilities, "_host_memory", lambda: {"total_bytes": None, "available_bytes": None})

    def run(command: list[str], timeout: float = capabilities.PROBE_TIMEOUT_SECONDS) -> subprocess.CompletedProcess[str]:
        if command[-1] == "-hwaccels":
            stdout = "Hardware acceleration methods:\n cuda\n d3d11va\n"
        else:
            stdout = (
                "Encoders:\n"
                " V....D h264_nvenc NVIDIA NVENC H.264 encoder\n"
                " V..... libx264 libx264 H.264 encoder\n"
                " A..... aac AAC audio encoder\n"
            )
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(capabilities, "_run", run)
    result = capabilities.probe_capabilities()["media_tools"]["ffmpeg_features"]

    assert result["verified"] is True
    assert result["hwaccels"] == ["cuda", "d3d11va"]
    assert result["video_encoders"] == ["h264_nvenc", "libx264"]
    assert result["nvenc_encoders"] == ["h264_nvenc"]


def test_configured_python_probes_are_top_level_and_exclude_rtx_video_sdk() -> None:
    assert set(capabilities.OPTIONAL_BACKEND_SPECS) == EXPECTED_BACKEND_KEYS
    assert "rtx_video_sdk" not in capabilities.OPTIONAL_BACKENDS
    assert capabilities.OPTIONAL_BACKENDS["tensorrt"] == "tensorrt"
    assert capabilities.OPTIONAL_BACKENDS["tensorrt_rtx"] == "tensorrt_rtx"
    assert capabilities.OPTIONAL_BACKENDS["openvino"] == "openvino"
    assert capabilities.OPTIONAL_BACKENDS["nncf"] == "nncf"
    assert capabilities.OPTIONAL_BACKENDS["optimum"] == "optimum"
    assert capabilities.OPTIONAL_BACKENDS["modelopt"] == "modelopt"
    for module in capabilities.OPTIONAL_BACKENDS.values():
        assert "." not in module


@pytest.mark.parametrize("system_name", ["Windows", "Linux"])
def test_unavailable_backends_when_specs_missing(monkeypatch: pytest.MonkeyPatch, system_name: str) -> None:
    _stub_host_probes(monkeypatch, system_name)
    monkeypatch.setattr(capabilities.shutil, "which", lambda _name: None)
    monkeypatch.setattr(capabilities, "resolve_media_tool", lambda _name: None)
    probed: list[str] = []

    def fake_find_spec(name: str):
        probed.append(name)
        return None

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    runtime = SimpleNamespace(
        subtitle_status=lambda: SimpleNamespace(available=False, reason_code="model_missing"),
        verified_upscale_models=lambda: [],
        restoration_status=lambda: SimpleNamespace(ready=False, reason_code="worker_disabled", ltx_ready=False),
        restoration_roots=lambda: [],
    )
    result = capabilities.probe_capabilities(runtime)
    backends = result["optional_backends"]

    assert result["pipeline"]["available"] is False
    assert result["pipeline"]["reason_code"] == "v2_video_workers_unavailable"
    assert "No verified video model is ready" in result["pipeline"]["reason"]
    components = result["pipeline"]["components"]
    assert result["pipeline"]["blocking_components"] == [
        name for name, item in components.items() if item["required"] and not item["ready"]
    ]
    assert set(components) == {
        "executor",
        "scanner",
        "restore",
        "upscale",
        "subtitles",
        "verifier",
        "muxer",
        "scheduler",
        "ltx_worker",
    }
    assert components["executor"]["implemented"] is True
    assert components["executor"]["v2_bound"] is True
    assert components["executor"]["ready"] is True
    assert components["executor"]["reason_code"] == "ready"
    assert components["executor"]["reason"]
    assert all(component["ready"] is False for name, component in components.items() if name != "executor")
    assert all(component["v2_bound"] is True for name, component in components.items() if name != "scheduler")
    assert components["scanner"]["reason_code"] == "detector_missing"
    assert components["restore"]["reason_code"] == "worker_disabled"
    assert components["upscale"]["reason_code"] == "spandrel_runtime_missing"
    assert components["subtitles"]["reason_code"] == "model_missing"
    assert components["subtitles"]["v2_bound"] is True
    assert components["verifier"]["reason_code"] == "detector_missing"
    assert components["muxer"]["reason_code"] == "muxer_runtime_missing"
    assert components["muxer"]["v2_bound"] is True
    assert components["scheduler"]["reason_code"] == "scheduler_not_connected_to_v2"
    assert components["scheduler"]["required"] is False
    assert components["ltx_worker"]["reason_code"] == "worker_disabled"
    assert all(not mode["available"] for mode in result["pipeline"]["modes"].values())
    assert set(backends) == EXPECTED_BACKEND_KEYS
    assert set(probed) == set(capabilities.OPTIONAL_BACKENDS.values()) | {"spandrel"}
    assert "rtx_video_sdk" not in probed
    assert "nvidia_vfx" not in probed

    for name, module in capabilities.OPTIONAL_BACKENDS.items():
        entry = backends[name]
        assert entry["available"] is False
        assert entry["verified"] is False
        assert entry["installed"] is False
        assert entry["state"] == "unavailable"
        assert entry["module"] == module
        assert entry["probe_method"] == "find_spec"
        assert entry["platform_supported"] is True


def test_pipeline_mode_readiness_is_independent_and_does_not_overstate_restoration(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_host_probes(monkeypatch, "Windows")
    monkeypatch.setattr(capabilities.shutil, "which", lambda name: f"C:\\tools\\{name}.exe")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: _fake_spec(name))
    runtime = SimpleNamespace(
        subtitle_status=lambda: SimpleNamespace(available=True, reason_code=None),
        verified_upscale_models=lambda: ["fast.span"],
        restoration_status=lambda: SimpleNamespace(ready=False, reason_code="worker_disabled", ltx_ready=False),
        restoration_roots=lambda: [],
    )

    pipeline = capabilities.probe_capabilities(runtime)["pipeline"]

    assert pipeline["available"] is True
    assert pipeline["components"]["upscale"]["ready"] is True
    assert pipeline["modes"]["upscale_only"]["available"] is True
    assert pipeline["modes"]["upscale_only_and_subtitle"]["available"] is True
    assert pipeline["modes"]["restore_only"]["available"] is False
    assert pipeline["modes"]["restore_then_upscale"]["available"] is False
    assert "restore" in pipeline["modes"]["restore_then_upscale"]["blocking_components"]
    assert pipeline["components"]["scheduler"]["ready"] is False


@pytest.mark.parametrize("exc_type", [ImportError, ValueError, AttributeError, OSError])
def test_find_spec_errors_report_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    exc_type: type[Exception],
) -> None:
    monkeypatch.setattr(capabilities.platform, "system", lambda: "Windows")

    def boom(_: str):
        raise exc_type("probe error")

    monkeypatch.setattr(importlib.util, "find_spec", boom)

    entry = capabilities._optional_backend("openvino", label="OpenVINO")
    assert entry["available"] is False
    assert entry["verified"] is False
    assert entry["installed"] is False
    assert entry["state"] == "unavailable"
    assert entry["module"] == "openvino"
    assert entry["probe_method"] == "find_spec"
    assert entry["platform_supported"] is True


def test_installed_unverified_does_not_import_or_claim_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_host_probes(monkeypatch, "Windows")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: _fake_spec(name))

    real_import = builtins.__import__
    blocked = set(capabilities.OPTIONAL_BACKENDS.values())

    def guarded_import(name: str, *args, **kwargs):
        root = name.split(".", 1)[0]
        if root in blocked:
            raise AssertionError(f"Unexpected import of optional backend: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    backends = capabilities.probe_capabilities()["optional_backends"]

    for name in ("torch", "tensorrt", "tensorrt_rtx", "PyNvVideoCodec", "rfdetr", "ltx", "openvino", "nncf", "optimum", "modelopt"):
        entry = backends[name]
        assert entry["available"] is False
        assert entry["verified"] is False
        assert entry["installed"] is True
        assert entry["state"] == "installed, not verified"
        assert entry["probe_method"] == "find_spec"
        assert entry["platform_supported"] is True
        assert "not import or verify" in entry["reason"]


@pytest.mark.parametrize(
    ("installed_modules", "trt_state", "trt_rtx_state"),
    [
        ({"tensorrt"}, "installed, not verified", "unavailable"),
        ({"tensorrt_rtx"}, "unavailable", "installed, not verified"),
        ({"tensorrt", "tensorrt_rtx"}, "installed, not verified", "installed, not verified"),
    ],
)
def test_tensorrt_and_tensorrt_rtx_are_reported_separately(
    monkeypatch: pytest.MonkeyPatch,
    installed_modules: set[str],
    trt_state: str,
    trt_rtx_state: str,
) -> None:
    _stub_host_probes(monkeypatch, "Windows")
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: _fake_spec(name) if name in installed_modules else None,
    )

    backends = capabilities.probe_capabilities()["optional_backends"]

    assert backends["tensorrt"]["module"] == "tensorrt"
    assert backends["tensorrt"]["state"] == trt_state
    assert backends["tensorrt"]["installed"] is ("tensorrt" in installed_modules)
    assert backends["tensorrt"]["available"] is False
    assert backends["tensorrt"]["verified"] is False

    assert backends["tensorrt_rtx"]["module"] == "tensorrt_rtx"
    assert backends["tensorrt_rtx"]["state"] == trt_rtx_state
    assert backends["tensorrt_rtx"]["installed"] is ("tensorrt_rtx" in installed_modules)
    assert backends["tensorrt_rtx"]["available"] is False
    assert backends["tensorrt_rtx"]["verified"] is False


def test_rtx_video_sdk_is_unprobed_sdk_managed_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_host_probes(monkeypatch, "Windows")
    probed: list[str] = []

    def fake_find_spec(name: str):
        probed.append(name)
        return None

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    entry = capabilities.probe_capabilities()["optional_backends"]["rtx_video_sdk"]

    assert entry["available"] is False
    assert entry["verified"] is False
    assert entry["installed"] is None
    assert entry["state"] == "unprobed"
    assert entry["module"] is None
    assert entry["probe_method"] == "sdk_managed"
    assert entry["platform_supported"] is True
    assert "SDK-managed" in entry["reason"]
    assert "no first-party Python module" in entry["reason"]
    assert "rtx_video_sdk" not in probed


def test_rtx_video_sdk_is_unsupported_platform_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_host_probes(monkeypatch, "Linux")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    entry = capabilities.probe_capabilities()["optional_backends"]["rtx_video_sdk"]

    assert entry["available"] is False
    assert entry["verified"] is False
    assert entry["installed"] is None
    assert entry["state"] == "unsupported_platform"
    assert entry["module"] is None
    assert entry["probe_method"] == "platform_check"
    assert entry["platform_supported"] is False
    assert "Windows" in entry["reason"]
    assert "Linux" in entry["reason"]


@pytest.mark.parametrize("system_name", ["Darwin", ""])
def test_platform_restricted_backends_skip_probe_on_unsupported_os(
    monkeypatch: pytest.MonkeyPatch,
    system_name: str,
) -> None:
    _stub_host_probes(monkeypatch, system_name)
    probed: list[str] = []

    def fake_find_spec(name: str):
        probed.append(name)
        return _fake_spec(name)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    backends = capabilities.probe_capabilities()["optional_backends"]

    unsupported = {"tensorrt", "tensorrt_rtx", "PyNvVideoCodec", "modelopt", "rtx_video_sdk"}
    cross_platform = EXPECTED_BACKEND_KEYS - unsupported

    for name in unsupported:
        entry = backends[name]
        assert entry["available"] is False
        assert entry["verified"] is False
        assert entry["installed"] is None
        assert entry["state"] == "unsupported_platform"
        assert entry["probe_method"] == "platform_check"
        assert entry["platform_supported"] is False
        if not system_name:
            assert "unknown" in entry["reason"]

    for name in cross_platform:
        entry = backends[name]
        assert entry["available"] is False
        assert entry["verified"] is False
        assert entry["installed"] is True
        assert entry["state"] == "installed, not verified"
        assert entry["probe_method"] == "find_spec"
        assert entry["platform_supported"] is True

    assert set(probed) == {capabilities.OPTIONAL_BACKENDS[name] for name in cross_platform} | {"spandrel"}


def test_dotted_module_name_is_not_passed_to_find_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called(name: str):
        raise AssertionError(f"find_spec must not be called for dotted module {name}")

    monkeypatch.setattr(importlib.util, "find_spec", fail_if_called)

    entry = capabilities._optional_backend("modelopt.torch", label="ModelOpt", system="Windows")
    assert entry["available"] is False
    assert entry["verified"] is False
    assert entry["installed"] is None
    assert entry["state"] == "unprobed"
    assert entry["probe_method"] == "none"
    assert entry["platform_supported"] is True
