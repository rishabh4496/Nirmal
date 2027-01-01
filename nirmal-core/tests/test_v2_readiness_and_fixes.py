"""Regression tests for the v2 readiness audit fixes.

Covers five backend defects:

1. ``GET /api/v2/models`` advertised non-canonical ``temporal_stability_modes``
   that the Studio parser rejects.
2. ``create_spandrel_adapter`` dropped ``device_policy`` / ``device_ids``.
3. Subtitle and upscale weight-root discovery disagreed with ``LocalRuntime``.
4. Subtitle readiness probed only the ``small`` checkpoint, and
   ``/api/v2/capabilities`` omitted the NVENC, checkpoint, and backend facts.
5. ``resolve_temp_root()`` raised on C:-only Windows machines.

Every test here is hermetic: engine probes, ffmpeg, GPU, and host probes are
stubbed, and no model weights are read.
"""

from __future__ import annotations

import inspect
import logging
from collections import namedtuple
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import nirmal.api.app as app_module
from nirmal.api import capabilities, v2_executor
from nirmal.api.app import create_app
from nirmal.api.model_hub import LocalModelManifest, LocalRuntime
from nirmal.core import JobStore, paths
from nirmal.upscale import list_models, spandrel_adapter
from nirmal.upscale.loader import ModelLoadError

TOKEN = "v2-readiness-fixes-test-token"
CANONICAL_TEMPORAL = {"native", "off", "flow_confidence"}
SUPPORTED_CHECKPOINTS = [
    "faster-whisper-tiny",
    "faster-whisper-base",
    "faster-whisper-small",
    "faster-whisper-medium",
    "faster-whisper-large-v3-turbo",
]
GiB = 1024**3


@pytest.fixture(autouse=True)
def _isolate_bound_root_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    # create_app binds the hub runtime at module level; keep each test's binding local.
    monkeypatch.setattr(app_module, "_ROOT_RUNTIME", None)


# ---------------------------------------------------------------------------
# 1. /api/v2/models temporal modes are canonical
# ---------------------------------------------------------------------------


def test_registry_temporal_modes_are_canonical_for_every_model() -> None:
    offenders = {
        model.model_id: sorted(set(model.temporal_stability_modes) - CANONICAL_TEMPORAL)
        for model in list_models()
    }
    assert {model_id: bad for model_id, bad in offenders.items() if bad} == {}


def test_models_endpoint_only_returns_canonical_temporal_modes(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "models.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=46231,
        session_id="v2-models-temporal-modes",
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url="http://127.0.0.1:46231") as client:
        response = client.get("/api/v2/models", headers={"Authorization": f"Bearer {TOKEN}"})

    assert response.status_code == 200, response.text
    models = response.json()["models"]
    assert {model["model_id"] for model in models} == {model.model_id for model in list_models()}
    for model in models:
        assert set(model["temporal_stability_modes"]) <= CANONICAL_TEMPORAL, model["model_id"]
    for model_id in ("generative.seedvr2-3b", "generative.flashvsr-plus"):
        entry = next(model for model in models if model["model_id"] == model_id)
        assert entry["temporal_stability_modes"] == ["off", "flow_confidence"]


# ---------------------------------------------------------------------------
# 2. Spandrel device policy and device ids reach the adapter
# ---------------------------------------------------------------------------


@pytest.fixture
def spandrel_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[object]]:
    calls: dict[str, list[object]] = {"load": [], "adapter": []}
    spec = SimpleNamespace(model_id="fast.realesrgan-x4plus")

    def fake_load(model_id: str, weights_root: object, device: object = None) -> object:
        calls["load"].append(device)
        return SimpleNamespace(status=SimpleNamespace(available=True), spec=spec, descriptor=object())

    class FakeAdapter:
        def __init__(self, spec: object, descriptor: object, geometry: object, device: object = None, precision: str = "auto") -> None:
            calls["adapter"].append(device)

    monkeypatch.setattr(spandrel_adapter, "load_verified_model", fake_load)
    monkeypatch.setattr(spandrel_adapter, "_SpandrelFrameAdapter", FakeAdapter)
    return calls


def test_spandrel_factory_signature_accepts_device_policy_and_ids() -> None:
    # The executor filters kwargs by signature; a missing parameter is silently dropped.
    parameters = inspect.signature(spandrel_adapter.create_spandrel_adapter).parameters
    assert "device_policy" in parameters
    assert "device_ids" in parameters


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"device_policy": "cpu", "device_ids": [1]}, "cpu"),
        ({"device_policy": "cpu"}, "cpu"),
        ({"device_policy": "explicit", "device_ids": [1]}, "cuda:1"),
        ({"device_policy": "auto", "device_ids": ["cuda:2"]}, "cuda:2"),
        ({"device_ids": ["1"]}, "cuda:1"),
        ({"device": "cuda", "device_ids": [1]}, "cuda:1"),
        ({"device": "cpu", "device_ids": [1]}, "cpu"),
        ({}, None),
        ({"device_policy": "auto"}, None),
    ],
)
def test_create_spandrel_adapter_resolves_device_policy(
    spandrel_calls: dict[str, list[object]],
    kwargs: dict[str, object],
    expected: str | None,
) -> None:
    spandrel_adapter.create_spandrel_adapter("fast.realesrgan-x4plus", None, None, **kwargs)
    assert spandrel_calls["load"] == [expected]
    assert spandrel_calls["adapter"] == [expected]


def test_create_spandrel_adapter_rejects_malformed_cuda_id(spandrel_calls: dict[str, list[object]]) -> None:
    with pytest.raises(ModelLoadError) as excinfo:
        spandrel_adapter.create_spandrel_adapter(
            "fast.realesrgan-x4plus", None, None, device_policy="explicit", device_ids=["gpu-one"]
        )
    assert excinfo.value.reason_code == "unsupported_device"
    assert spandrel_calls["load"] == []


def test_executor_upscaler_factory_passes_device_policy_to_adapter(spandrel_calls: dict[str, list[object]]) -> None:
    v2_executor._default_create_upscaler(
        "fast.realesrgan-x4plus",
        None,
        None,
        device_policy="explicit",
        device_ids=["1"],
    )
    assert spandrel_calls["load"] == ["cuda:1"]
    assert spandrel_calls["adapter"] == ["cuda:1"]


# ---------------------------------------------------------------------------
# 3. Subtitle and upscale root discovery matches LocalRuntime
# ---------------------------------------------------------------------------


@pytest.fixture
def subtitle_probe(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Record the model_root handed to the subtitle engine's status probe."""
    import nirmal.subtitles.engine as engine

    seen: list[object] = []

    def fake_engine_status(model_root: object = None, checkpoint: str = "", device: str = "auto", **_: object) -> object:
        seen.append(model_root)
        return SimpleNamespace(available=False, reason_code="model_missing")

    monkeypatch.setattr(engine, "engine_status", fake_engine_status)
    return seen


@pytest.mark.parametrize("env_name", ["NIRMAL_WEIGHTS_ROOTS", "KUKKIRI_WEIGHTS_ROOT"])
def test_subtitle_status_finds_models_under_weight_root_subtitles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    subtitle_probe: list[object],
    env_name: str,
) -> None:
    weights = tmp_path / "weights"
    (weights / "subtitles").mkdir(parents=True)
    monkeypatch.delenv("NIRMAL_SUBTITLE_MODEL_ROOT", raising=False)
    monkeypatch.setenv(env_name, str(weights))

    app_module._subtitle_engine_status(None)

    assert subtitle_probe == [weights / "subtitles"]


def test_subtitle_status_prefers_explicit_subtitle_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    subtitle_probe: list[object],
) -> None:
    weights = tmp_path / "weights"
    (weights / "subtitles").mkdir(parents=True)
    explicit = tmp_path / "explicit-subtitles"
    monkeypatch.setenv("NIRMAL_SUBTITLE_MODEL_ROOT", str(explicit))
    monkeypatch.setenv("NIRMAL_WEIGHTS_ROOTS", str(weights))

    app_module._subtitle_engine_status(None)

    assert subtitle_probe == [explicit]


def test_subtitle_status_without_any_root_uses_engine_default(
    monkeypatch: pytest.MonkeyPatch,
    subtitle_probe: list[object],
) -> None:
    monkeypatch.delenv("NIRMAL_SUBTITLE_MODEL_ROOT", raising=False)
    monkeypatch.delenv("NIRMAL_WEIGHTS_ROOTS", raising=False)
    monkeypatch.delenv("KUKKIRI_WEIGHTS_ROOT", raising=False)

    app_module._subtitle_engine_status(None)

    assert subtitle_probe == [None]


def test_upscale_roots_include_weight_root_upscale_and_core_models_with_weights_roots_set(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    weights = tmp_path / "weights"
    (weights / "upscale").mkdir(parents=True)
    models = tmp_path / "core-models"
    (models / "upscale").mkdir(parents=True)
    monkeypatch.setenv("NIRMAL_MODEL_AUTODISCOVERY", "1")
    monkeypatch.delenv("NIRMAL_UPSCALE_MODEL_ROOT", raising=False)
    monkeypatch.setenv("NIRMAL_WEIGHTS_ROOTS", str(weights))
    monkeypatch.setattr(app_module, "_ROOT_RUNTIME", LocalRuntime(models_root=models))

    roots = app_module._upscale_root_candidates()

    assert weights / "upscale" in roots
    assert models / "upscale" in roots


def test_upscale_roots_include_adopted_manifest_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    adopted = tmp_path / "adopted-upscale"
    adopted.mkdir()
    manifest = LocalModelManifest(tmp_path / "model-hub.json")
    manifest.adopt(adopted, None)
    monkeypatch.delenv("NIRMAL_WEIGHTS_ROOTS", raising=False)
    monkeypatch.setattr(app_module, "_ROOT_RUNTIME", LocalRuntime(manifest, models_root=tmp_path / "none"))

    assert adopted in app_module._upscale_root_candidates()


def test_create_app_binds_hub_manifest_adopted_roots_for_upscale_discovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = JobStore(tmp_path / "bound.sqlite3")
    adopted = tmp_path / "adopted-upscale"
    adopted.mkdir()
    LocalModelManifest(tmp_path / "model-hub.json").adopt(adopted, None)
    monkeypatch.delenv("NIRMAL_WEIGHTS_ROOTS", raising=False)
    monkeypatch.delenv("NIRMAL_UPSCALE_MODEL_ROOT", raising=False)

    create_app(
        store=store,
        session_token=TOKEN,
        bound_port=46232,
        session_id="bound-adopted-roots",
        on_shutdown=lambda: None,
    )

    assert adopted in app_module._upscale_root_candidates()


# ---------------------------------------------------------------------------
# 4. Subtitle readiness probes every checkpoint; capabilities expose the facts
# ---------------------------------------------------------------------------


def _runtime_with_installed(installed: set[str]) -> SimpleNamespace:
    def subtitle_status(checkpoint: str = "faster-whisper-small", device: str = "auto") -> SimpleNamespace:
        ok = checkpoint in installed
        return SimpleNamespace(available=ok, reason_code=None if ok else "model_missing")

    return SimpleNamespace(
        subtitle_status=subtitle_status,
        verified_upscale_models=lambda: [],
        restoration_status=lambda: SimpleNamespace(ready=False, reason_code="worker_disabled", ltx_ready=False),
        restoration_roots=lambda: [],
    )


def _stub_ffmpeg_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capabilities.shutil, "which", lambda name: f"C:/tools/{name}.exe")


def _stub_host_probes(monkeypatch: pytest.MonkeyPatch, *, nvenc: bool) -> None:
    monkeypatch.setattr(
        capabilities,
        "_tool_version",
        lambda name: {"available": True, "path": f"C:/tools/{name}.exe", "version": "test"},
    )
    stdout = "Hardware acceleration methods:\ncuda\n"
    if nvenc:
        stdout += " V....D h264_nvenc NVIDIA NVENC H.264 encoder\n"
    stdout += " V....D libx264 libx264 H.264 encoder\n"
    monkeypatch.setattr(
        capabilities,
        "_run",
        lambda _command, timeout=capabilities.PROBE_TIMEOUT_SECONDS: SimpleNamespace(returncode=0, stdout=stdout),
    )
    monkeypatch.setattr(capabilities, "_gpu_probe", lambda: ([], {"available": False, "reason": "not probed"}))
    monkeypatch.setattr(capabilities, "_host_memory", lambda: {"total_bytes": None, "available_bytes": None})


@pytest.mark.parametrize("installed", ["faster-whisper-tiny", "faster-whisper-large-v3-turbo"])
def test_subtitles_ready_when_any_supported_checkpoint_is_installed(
    monkeypatch: pytest.MonkeyPatch,
    installed: str,
) -> None:
    _stub_ffmpeg_present(monkeypatch)
    pipeline = capabilities._pipeline_readiness(_runtime_with_installed({installed}))
    subtitles = pipeline["components"]["subtitles"]
    assert subtitles["ready"] is True
    assert subtitles["reason_code"] == "ready"


def test_subtitles_not_ready_when_no_supported_checkpoint_is_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_ffmpeg_present(monkeypatch)
    pipeline = capabilities._pipeline_readiness(_runtime_with_installed(set()))
    subtitles = pipeline["components"]["subtitles"]
    assert subtitles["ready"] is False
    assert subtitles["reason_code"] == "model_missing"


def test_probe_reports_per_checkpoint_subtitle_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_host_probes(monkeypatch, nvenc=False)
    result = capabilities.probe_capabilities(_runtime_with_installed({"faster-whisper-base"}))

    assert result["subtitle_checkpoints"] == SUPPORTED_CHECKPOINTS
    availability = result["subtitle_checkpoint_availability"]
    assert set(availability) == set(SUPPORTED_CHECKPOINTS)
    assert availability["faster-whisper-base"] == {"available": True, "reason_code": None}
    assert availability["faster-whisper-small"] == {"available": False, "reason_code": "model_missing"}


def test_probe_checkpoint_availability_fails_closed_when_runtime_probe_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_host_probes(monkeypatch, nvenc=False)
    runtime = _runtime_with_installed(set())

    def boom(checkpoint: str = "faster-whisper-small", device: str = "auto") -> None:
        raise RuntimeError("engine exploded")

    runtime.subtitle_status = boom
    result = capabilities.probe_capabilities(runtime)
    availability = result["subtitle_checkpoint_availability"]
    assert set(availability) == set(SUPPORTED_CHECKPOINTS)
    assert all(item == {"available": False, "reason_code": "subtitle_engine_unavailable"} for item in availability.values())


def test_capabilities_endpoint_includes_nvenc_checkpoints_and_optional_backends(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import nirmal.subtitles.engine as engine

    _stub_host_probes(monkeypatch, nvenc=True)
    monkeypatch.setattr(
        engine,
        "engine_status",
        lambda model_root=None, checkpoint="", device="auto", **_: SimpleNamespace(
            available=checkpoint == "faster-whisper-large-v3-turbo",
            reason_code=None if checkpoint == "faster-whisper-large-v3-turbo" else "model_missing",
        ),
    )
    store = JobStore(tmp_path / "caps.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=46233,
        session_id="capabilities-fields",
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url="http://127.0.0.1:46233") as client:
        response = client.get("/api/v2/capabilities", headers={"Authorization": f"Bearer {TOKEN}"})

    assert response.status_code == 200, response.text
    body = response.json()
    for key in (
        "protocol_version",
        "host",
        "gpu_probe",
        "gpus",
        "media_tools",
        "pipeline",
        "face_enhancement",
        "face_identity_lock",
        "onnx_cuda_ep",
        "performance_modes",
    ):
        assert key in body, key
    assert body["nvenc_available"] is True
    assert body["subtitle_checkpoints"] == SUPPORTED_CHECKPOINTS
    assert body["subtitle_checkpoint_availability"]["faster-whisper-large-v3-turbo"]["available"] is True
    assert body["subtitle_checkpoint_availability"]["faster-whisper-tiny"]["available"] is False
    assert isinstance(body["optional_backends"], dict)
    assert "rtx_video_sdk" in body["optional_backends"]


# ---------------------------------------------------------------------------
# 5. resolve_temp_root() on Windows: prefer big non-system drives, fall back on C:-only
# ---------------------------------------------------------------------------


def _stub_windows_volumes(monkeypatch: pytest.MonkeyPatch, drives: dict[str, tuple[int, int]]) -> None:
    """``drives`` maps a letter to ``(GetDriveType, free_bytes)``; absent letters do not exist."""
    mask = 0
    for letter in drives:
        mask |= 1 << (ord(letter) - ord("A"))
    kernel32 = SimpleNamespace(
        GetLogicalDrives=lambda: mask,
        GetDriveTypeW=lambda root: drives[root[0]][0],
    )
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(paths, "_is_windows", lambda: True)
    monkeypatch.setattr(paths.ctypes, "WinDLL", lambda *_args, **_kwargs: kernel32, raising=False)
    monkeypatch.setattr(paths.shutil, "disk_usage", lambda root: usage(0, 0, drives[root[0]][1]))
    monkeypatch.setenv("SystemDrive", "C:")
    monkeypatch.delenv("NIRMAL_TEMP_ROOT", raising=False)


def test_temp_root_prefers_largest_non_system_fixed_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_windows_volumes(
        monkeypatch,
        {
            "C": (3, 900 * GiB),  # system drive: excluded even though it is largest
            "D": (3, 100 * GiB),
            "E": (3, 500 * GiB),  # largest eligible fixed volume
            "F": (5, 999 * GiB),  # CD-ROM: excluded
            "G": (3, 0),  # no free space: excluded
        },
    )
    assert PureWindowsPath(paths.resolve_temp_root()) == PureWindowsPath("E:/NirmalTemp")


def test_temp_root_falls_back_to_localappdata_on_c_only_machine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    local_app_data = tmp_path / "LocalAppData"
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))
    _stub_windows_volumes(monkeypatch, {"C": (3, 900 * GiB)})

    with caplog.at_level(logging.WARNING, logger="nirmal.core.paths"):
        result = paths.resolve_temp_root()

    assert result == str(local_app_data / "Nirmal" / "temp")
    warnings = [record for record in caplog.records if record.name == "nirmal.core.paths" and record.levelno == logging.WARNING]
    assert warnings, "C:-only fallback must log a warning"
    assert str(local_app_data / "Nirmal" / "temp") in warnings[0].getMessage()


def test_explicit_temp_root_env_wins_even_on_c_only_machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom = tmp_path / "custom-temp"
    _stub_windows_volumes(monkeypatch, {"C": (3, 900 * GiB)})
    monkeypatch.setenv("NIRMAL_TEMP_ROOT", str(custom))
    assert paths.resolve_temp_root() == str(custom)


def test_explicit_temp_root_env_wins_over_larger_non_system_volume(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom = tmp_path / "custom-temp"
    _stub_windows_volumes(monkeypatch, {"C": (3, 900 * GiB), "E": (3, 500 * GiB)})
    monkeypatch.setenv("NIRMAL_TEMP_ROOT", str(custom))
    assert paths.resolve_temp_root() == str(custom)


def test_relative_explicit_temp_root_is_ignored_with_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_windows_volumes(monkeypatch, {"C": (3, 900 * GiB), "D": (3, 10 * GiB)})
    monkeypatch.setenv("NIRMAL_TEMP_ROOT", "relative/temp")

    with caplog.at_level(logging.WARNING, logger="nirmal.core.paths"):
        result = paths.resolve_temp_root()

    assert PureWindowsPath(result) == PureWindowsPath("D:/NirmalTemp")
    assert "Ignoring NIRMAL_TEMP_ROOT" in caplog.text


def test_non_windows_hosts_use_tempdir_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "_is_windows", lambda: False)
    monkeypatch.delenv("NIRMAL_TEMP_ROOT", raising=False)
    assert Path(paths.resolve_temp_root()).name == "nirmal-temp"
