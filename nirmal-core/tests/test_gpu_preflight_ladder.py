from __future__ import annotations

import os
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from nirmal.core import gpu_preflight


def _probe(**overrides: object) -> gpu_preflight._Probe:
    values: dict[str, object] = {
        "nvidia_gpu_detected": True,
        "cuda_available": True,
        "device_name": "NVIDIA GeForce RTX 4070",
        "driver_version": "621.47",
        "vram_total_mb": 12282.0,
        "vram_free_mb": 8000.0,
        "compute_capability": (8, 9),
        "wddm_mode": "WDDM",
        "tensorrt_available": False,
        "ort_cuda_available": False,
        "torch_compile_available": False,
        "torch_sdpa_available": True,
        "pynv_codec_available": False,
    }
    values.update(overrides)
    return gpu_preflight._Probe(**values)


@pytest.mark.parametrize(
    ("probe", "allow", "expected"),
    [
        (_probe(tensorrt_available=True), False, gpu_preflight.RUNG_1),
        (_probe(ort_cuda_available=True, torch_sdpa_available=True), False, gpu_preflight.RUNG_2),
        (_probe(torch_compile_available=True), False, gpu_preflight.RUNG_2),
        (_probe(), False, gpu_preflight.RUNG_3),
        (
            _probe(nvidia_gpu_detected=False, cuda_available=False, device_name=None, vram_total_mb=None, vram_free_mb=None),
            False,
            gpu_preflight.RUNG_4,
        ),
    ],
)
def test_gpu_preflight_resolves_available_rungs(monkeypatch, probe, allow, expected) -> None:
    monkeypatch.setattr(gpu_preflight, "_probe", lambda: probe)

    status = gpu_preflight.probe_gpu_preflight(allow_diagnostic_cpu_fallback=allow)

    assert status["active_rung"] == expected
    assert status["preferred_rung"] == expected


def test_cpu_rung_is_blocked_when_nvidia_gpu_is_present(monkeypatch) -> None:
    monkeypatch.delenv("NIRMAL_ALLOW_DIAGNOSTIC_CPU", raising=False)

    with pytest.raises(gpu_preflight.GpuRungError, match="NVIDIA GPU is present"):
        gpu_preflight.enforce_gpu_rung_or_raise(gpu_preflight.RUNG_4, cuda_present=True)


def test_diagnostic_cpu_requires_and_honors_explicit_opt_in(monkeypatch) -> None:
    monkeypatch.setattr(
        gpu_preflight,
        "_probe",
        lambda: _probe(cuda_available=False, tensorrt_available=False, ort_cuda_available=False, torch_compile_available=False),
    )
    blocked = gpu_preflight.probe_gpu_preflight(allow_diagnostic_cpu_fallback=False)
    allowed = gpu_preflight.probe_gpu_preflight(allow_diagnostic_cpu_fallback=True)

    assert blocked["active_rung"] == gpu_preflight.RUNG_3
    assert not blocked["diagnostic_cpu_active"]
    assert allowed["active_rung"] == gpu_preflight.RUNG_4
    assert allowed["diagnostic_cpu_fallback_allowed"]
    assert allowed["diagnostic_cpu_active"]
    gpu_preflight.enforce_gpu_rung_or_raise(
        gpu_preflight.RUNG_4,
        cuda_present=True,
        allow_diagnostic_cpu_fallback=True,
    )


def test_static_shape_bucket_padding_and_unpadding(monkeypatch) -> None:
    class Tensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

        def __getitem__(self, index: tuple[slice, ...]) -> "Tensor":
            return Tensor(tuple(int(item.stop) for item in index))

    def pad(tensor: Tensor, args: tuple[int, int, int, int], *, value: float) -> Tensor:
        _left, right, _top, bottom = args
        shape = (*tensor.shape[:-2], tensor.shape[-2] + bottom, tensor.shape[-1] + right)
        return Tensor(shape)

    monkeypatch.setattr(
        gpu_preflight.importlib,
        "import_module",
        lambda name: SimpleNamespace(pad=pad) if name == "torch.nn.functional" else importlib.import_module(name),
    )
    original = Tensor((1, 3, 400, 500))
    padded, metadata = gpu_preflight.StaticShapeBuckets.pad(original)

    assert metadata.bucket == 512
    assert padded.shape == (1, 3, 512, 512)
    assert gpu_preflight.StaticShapeBuckets.unpad(padded, metadata).shape == original.shape
    assert gpu_preflight.StaticShapeBuckets.bucket_for(768) == 768


def test_oom_tile_stepdown_stays_on_gpu(monkeypatch) -> None:
    class OutOfMemoryError(RuntimeError):
        pass

    empty_cache_calls: list[bool] = []
    torch_stub = SimpleNamespace(
        cuda=SimpleNamespace(OutOfMemoryError=OutOfMemoryError, empty_cache=lambda: empty_cache_calls.append(True))
    )
    monkeypatch.setattr(gpu_preflight.importlib, "import_module", lambda name: torch_stub if name == "torch" else None)
    attempted: list[int] = []

    def inference(tile: int) -> str:
        attempted.append(tile)
        if tile > 256:
            raise OutOfMemoryError("tile too large")
        return "gpu-result"

    assert gpu_preflight.run_with_oom_tile_stepdown(inference) == "gpu-result"
    assert attempted == [1024, 768, 512, 256]
    assert len(empty_cache_calls) == 3


def test_trt_short_cache_path_and_temp_override(monkeypatch, tmp_path: Path) -> None:
    from nirmal.engines import trt_cache

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr(trt_cache, "_runtime_identity", lambda: ("geforce_rtx_4070", "621_47"))
    original_temp = str(tmp_path / "original-temp")
    monkeypatch.setenv("TEMP", original_temp)
    monkeypatch.setenv("TMP", original_temp)
    monkeypatch.delenv("TMPDIR", raising=False)

    cache = trt_cache.get_cache_dir()
    assert cache.parts[-3:-1] == ("NirmalStudio", "trt_cache")
    assert cache.name.startswith("geforce_rtx_4070_621_47_")
    with trt_cache.short_jit_temp(cache) as temporary:
        assert os.environ["TEMP"] == str(temporary)
        assert os.environ["TMP"] == str(temporary)
        assert os.environ["TMPDIR"] == str(temporary)
        assert str(temporary).startswith(str(tmp_path / "local" / "NirmalStudio"))
    assert os.environ["TEMP"] == original_temp
    assert os.environ["TMP"] == original_temp
    assert "TMPDIR" not in os.environ
    assert trt_cache.static_shape_bucket_key((1, 3, 400, 500)) == "512x512"


def test_tensorrt_rtx_runtime_cache_uses_runtime_api_only(tmp_path: Path) -> None:
    from nirmal.engines import trt_cache

    class RuntimeCache:
        def __init__(self) -> None:
            self.loaded: bytes | None = None

        def deserialize(self, value: bytes) -> bool:
            self.loaded = value
            return True

        def has_unserialized_changes(self) -> bool:
            return True

        def serialize(self) -> bytes:
            return b"compiled-kernels"

    class RuntimeConfig:
        def __init__(self) -> None:
            self.cache = RuntimeCache()

        def create_runtime_cache(self) -> RuntimeCache:
            return self.cache

        def set_runtime_cache(self, cache: RuntimeCache) -> None:
            self.cache = cache

    class Engine:
        def create_runtime_config(self) -> RuntimeConfig:
            return RuntimeConfig()

    cache_path = tmp_path / "runtime.cache"
    cache_path.write_bytes(b"existing-cache")
    binding = trt_cache.create_runtime_cache(Engine(), cache_path)

    assert binding.runtime_cache.loaded == b"existing-cache"
    assert binding.save()
    assert cache_path.read_bytes() == b"compiled-kernels"

    builder_config = SimpleNamespace()
    trt_module = SimpleNamespace(ProfilingVerbosity=SimpleNamespace(NONE="none"))
    assert trt_cache.configure_builder_config(builder_config, trt_module) is builder_config
    assert builder_config.profiling_verbosity == "none"

    class OnDeviceBuilder:
        def set_compute_capability(self, capability: object, index: int) -> bool:
            self.target = (capability, index)
            return True

    on_device = OnDeviceBuilder()
    rtx_module = SimpleNamespace(
        ProfilingVerbosity=SimpleNamespace(NONE="none"),
        ComputeCapability=SimpleNamespace(CURRENT="kCURRENT"),
    )
    assert trt_cache.configure_tensorrt_rtx_builder(on_device, rtx_module) is on_device
    assert on_device.num_compute_capabilities == 1
    assert on_device.target == ("kCURRENT", 0)


def test_extended_trt_probe_reports_wddm_without_changing_legacy_shape(monkeypatch, tmp_path: Path) -> None:
    from nirmal.engines import trt_cache

    legacy = {
        "tensorrt_installed": True,
        "tensorrt_version": "1.8.2",
        "cuda_arch": "sm89",
        "prebuilt_sm89_rfdetr_available": False,
        "prebuilt_sm89_basicvsr_available": False,
        "cache_dir": str(tmp_path),
    }
    monkeypatch.setattr(trt_cache, "probe_trt_runtime", lambda _cache=None: legacy)
    monkeypatch.setattr(trt_cache, "_runtime_identity", lambda: ("rtx_4070", "621_47"))
    monkeypatch.setattr(trt_cache, "probe_wddm_mode", lambda: "WDDM")
    monkeypatch.setattr(trt_cache.importlib, "import_module", lambda _name: object())

    details = trt_cache.probe_trt_runtime_details(tmp_path)

    assert details["wddm_mode"] == "WDDM"
    assert details["gpu_tag"] == "rtx_4070"
    assert details["tensorrt_rtx_available"] is True
    assert set(legacy) == {
        "tensorrt_installed",
        "tensorrt_version",
        "cuda_arch",
        "prebuilt_sm89_rfdetr_available",
        "prebuilt_sm89_basicvsr_available",
        "cache_dir",
    }


@pytest.mark.skipif(os.name != "nt", reason="os.add_dll_directory is Windows-only")
def test_cuda_dll_directory_registration_is_safe_and_idempotent(monkeypatch, tmp_path: Path) -> None:
    calls: list[str] = []
    monkeypatch.setattr(gpu_preflight.os, "add_dll_directory", lambda path: calls.append(path) or object(), raising=False)
    existing = tmp_path / "bin"
    existing.mkdir()
    missing = tmp_path / "missing"

    first = gpu_preflight.register_cuda_dll_directories([existing, missing])
    second = gpu_preflight.register_cuda_dll_directories([existing])

    assert first == (str(existing.resolve()),)
    assert second == ()
    assert calls == [str(existing.resolve())]


def test_capabilities_probe_contains_contract_shaped_gpu_preflight(monkeypatch) -> None:
    from nirmal.api import capabilities

    expected = gpu_preflight.probe_gpu_preflight(allow_diagnostic_cpu_fallback=False)
    monkeypatch.setattr(capabilities, "probe_gpu_preflight", lambda **_: expected)
    monkeypatch.setattr(capabilities, "_tool_version", lambda _name: {"available": False, "path": None, "version": None})
    monkeypatch.setattr(capabilities, "_gpu_probe", lambda: ([], {}))
    monkeypatch.setattr(capabilities, "_onnx_cuda_ep", lambda: {})
    monkeypatch.setattr(capabilities, "_pipeline_readiness", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(capabilities, "_specialist_readiness", lambda _runtime: ({}, {}))
    monkeypatch.setattr(capabilities, "_optional_backend", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(capabilities, "_performance_mode_readiness", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(capabilities, "_subtitle_checkpoint_availability_or_unknown", lambda _runtime: {})

    result = capabilities.probe_capabilities(runtime=object())

    assert result["gpu_preflight"] == expected
    assert set(expected) == {
        "active_rung",
        "preferred_rung",
        "cuda_available",
        "diagnostic_cpu_fallback_allowed",
        "diagnostic_cpu_active",
        "device_name",
        "driver_version",
        "vram_total_mb",
        "vram_free_mb",
        "vram_tier",
        "wddm_mode",
        "trt_rtx_available",
        "ort_cuda_available",
        "pynv_codec_available",
        "degraded_reason",
    }


def test_v2_health_and_capabilities_include_gpu_preflight(monkeypatch, tmp_path: Path) -> None:
    httpx = pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from nirmal.api import app as api_app
    from nirmal.api.app import create_app
    from nirmal.core import JobStore

    status = gpu_preflight.probe_gpu_preflight(allow_diagnostic_cpu_fallback=False)
    probe_preferences: list[bool | None] = []

    def probe_status(*, allow_diagnostic_cpu_fallback: bool | None = None) -> dict[str, object]:
        probe_preferences.append(allow_diagnostic_cpu_fallback)
        return {**status, "diagnostic_cpu_fallback_allowed": bool(allow_diagnostic_cpu_fallback)}

    monkeypatch.setattr(api_app, "probe_gpu_preflight", probe_status)

    async def cached_capabilities(_self, _token_configured: bool) -> dict[str, object]:
        return {
            "gpu_preflight": status,
            "host": {},
            "gpu_probe": {},
            "gpus": [],
            "media_tools": {},
            "pipeline": {},
            "face_enhancement": {},
            "face_identity_lock": {},
            "onnx_cuda_ep": {},
            "performance_modes": {},
        }

    monkeypatch.setattr(api_app.CapabilityCache, "get", cached_capabilities)
    app = create_app(
        store=JobStore(tmp_path / "jobs.sqlite3"),
        session_token="gpu-preflight-test-token-0123456789",
        bound_port=18765,
        session_id="9e1c5688-76ec-4c60-99c6-a2a2c249e877",
        on_shutdown=lambda: None,
    )

    with TestClient(app, base_url="http://127.0.0.1:18765") as client:
        health = client.get(
            "/api/v2/health?allow_diagnostic_cpu_fallback=false",
            headers={"Authorization": "Bearer gpu-preflight-test-token-0123456789"},
        )
        capabilities_response = client.get("/api/v2/capabilities", headers={"Authorization": "Bearer gpu-preflight-test-token-0123456789"})
        health_opt_in = client.get(
            "/api/v2/health?allow_diagnostic_cpu_fallback=true",
            headers={"Authorization": "Bearer gpu-preflight-test-token-0123456789"},
        )
        capabilities_opt_in = client.get(
            "/api/v2/capabilities?allow_diagnostic_cpu_fallback=true",
            headers={"Authorization": "Bearer gpu-preflight-test-token-0123456789"},
        )

    assert health.status_code == 200, health.text
    assert health.json()["gpu_preflight"] == status
    assert capabilities_response.status_code == 200, capabilities_response.text
    assert capabilities_response.json()["gpu_preflight"] == status
    assert health_opt_in.json()["gpu_preflight"]["diagnostic_cpu_fallback_allowed"] is True
    assert capabilities_opt_in.json()["gpu_preflight"]["diagnostic_cpu_fallback_allowed"] is True
    assert probe_preferences == [False, True, True]
