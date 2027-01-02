from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from nirmal.api import capabilities, model_hub, v2_executor
from nirmal.core.models_v2 import ConvertSettings
from nirmal.engines import blur_restorer, face_identity, face_restorer
from nirmal.restore import multi_specialist
from nirmal.subtitles import engine as subtitle_engine


def test_blur_checkpoint_search_accepts_root_specialists_and_configured_roots(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("NIRMAL_WEIGHTS_ROOTS", raising=False)
    root = tmp_path / "installed-models"
    specialists = root / "specialists"
    specialists.mkdir(parents=True)
    checkpoint = specialists / "motion_deblurring.pth"
    checkpoint.write_bytes(b"restormer")

    config = blur_restorer.BlurRestoreConfig(weights_roots=(root,))

    assert blur_restorer._resolve_checkpoint(
        "restormer_motion", weights_roots=config.weights_roots
    ) == checkpoint


def test_face_model_candidates_include_all_configured_root_shapes(
    tmp_path: Path, monkeypatch
) -> None:
    configured = tmp_path / "configured"
    adopted = tmp_path / "adopted"
    manifest_path = tmp_path / "model-hub.json"
    manifest_path.write_text(json.dumps({"adopted_roots": [str(adopted)]}), encoding="utf-8")
    monkeypatch.setenv("NIRMAL_WEIGHTS_ROOTS", str(configured))
    monkeypatch.setenv("NIRMAL_MODEL_HUB_MANIFEST", str(manifest_path))
    monkeypatch.setenv("KUKKIRI_WEIGHTS_ROOT", str(tmp_path / "kukkiri"))
    monkeypatch.setenv("NIRMAL_RESTORATION_MODEL_ROOT", str(tmp_path / "restoration"))

    face_dirs = face_restorer.FaceRestorerClient._candidate_checkpoint_dirs()
    identity_dirs = face_identity._model_root_candidates(None)

    for expected in (
        configured / "restoration" / "specialists",
        configured / "specialists",
        configured,
        adopted / "restoration" / "specialists",
        adopted / "specialists",
        adopted,
    ):
        assert expected in face_dirs
        assert expected in identity_dirs


def test_local_runtime_falls_back_from_missing_ltx_env_to_managed_python(tmp_path: Path) -> None:
    app_data = tmp_path / "AppData"
    managed_python = app_data / "Nirmal Studio" / "ltx-worker" / "Scripts" / "python.exe"
    managed_python.parent.mkdir(parents=True)
    managed_python.write_bytes(b"python")
    runtime = model_hub.LocalRuntime(
        model_hub.LocalModelManifest(None),
        environ={"NIRMAL_LTX_WORKER_PYTHON": str(tmp_path / "missing-python.exe"), "LOCALAPPDATA": str(app_data)},
        models_root=tmp_path / "models",
    )

    assert runtime.ltx_python() == str(managed_python)


def test_local_runtime_includes_adopted_lora_subtitle_and_upscale_roots(tmp_path: Path) -> None:
    adopted = tmp_path / "adopted-models"
    for directory in (
        adopted / "lora",
        adopted / "restoration" / "lora",
        adopted / "subtitles",
        adopted / "restoration",
        adopted / "upscale",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    manifest = model_hub.LocalModelManifest(None)
    manifest.adopt(adopted, None)
    runtime = model_hub.LocalRuntime(
        manifest,
        environ={"NIRMAL_MODEL_AUTODISCOVERY": "0", "NIRMAL_WEIGHTS_ROOTS": str(adopted / "restoration")},
        models_root=tmp_path / "models",
    )

    assert adopted / "lora" in runtime.lora_roots()
    assert adopted / "restoration" / "lora" in runtime.lora_roots()
    assert runtime.subtitle_model_root() == adopted / "subtitles"
    assert adopted / "upscale" in runtime.upscale_roots()


def test_capability_readiness_keeps_ltx_distinct_from_v4(monkeypatch) -> None:
    monkeypatch.setattr(capabilities.importlib.util, "find_spec", lambda _name: object())
    runtime = SimpleNamespace(
        verified_upscale_models=lambda: [],
        restoration_status=lambda: SimpleNamespace(
            ready=True,
            reason_code=None,
            ltx_ready=False,
            ltx_model_ready=True,
            v4_ready=True,
        ),
        restoration_roots=lambda: [],
    )

    facts = capabilities._readiness_inputs(runtime)

    assert facts["v4_ready"] is True
    assert facts["ltx_ready"] is False
    assert facts["restoration_models_ready"] == ["kiyo-v4"]


def test_v2_executor_forwards_selected_body_model_and_runtime() -> None:
    runtime = object()
    root = Path("F:/weights/restoration")

    kwargs = v2_executor._restoration_execution_kwargs(
        {"model_id": "kiyo-ltx-v1.2"},
        "balanced",
        model_id="kiyo-ltx-v1.2",
        weights_root=root,
        local_runtime=runtime,
    )

    assert kwargs["body_mosaic_model"] == "kiyo-ltx-v1.2"
    assert kwargs["weights_root"] == root
    assert kwargs["local_runtime"] is runtime


def test_body_restorer_resolution_does_not_force_v4_over_selected_ltx(monkeypatch) -> None:
    calls: list[dict[str, object]] = []
    runtime = object()

    def load(config, **kwargs):
        calls.append({"config": config, **kwargs})
        return object()

    monkeypatch.setattr(multi_specialist, "_load_default_body_restorer", load)
    orchestrator = multi_specialist.MultiSpecialistOrchestrator(
        multi_specialist.MultiSpecialistConfig(
            device="cpu", performance_mode="balanced", body_mosaic_model="kiyo-ltx-v1.2"
        ),
        local_runtime=runtime,
        memory_cleanup_hook=lambda: None,
    )

    orchestrator._resolve_body_restorer()

    assert calls[0]["force_kiyo"] is False
    assert calls[0]["runtime"] is runtime


def test_ltx_crop_and_mask_clamping_preserves_shared_dimensions() -> None:
    height, width = multi_specialist._clamped_aligned_dims(1000, 1200, max_dim=832)
    mask = np.ones((1000, 1200), dtype=np.float32)
    resized_mask = multi_specialist._resize_float_mask(mask, height, width)

    assert (height, width) == (694, 832)
    assert resized_mask.shape == (height, width)
    assert np.allclose(resized_mask, 1.0)


def test_encoder_resolution_supports_lgpl_h264_and_preview_estimate_is_bounded() -> None:
    settings = ConvertSettings(
        preset="custom", codec="h264", bit_depth=8, rate_mode="crf", crf=24,
        encoder_preference="cpu",
    )
    from nirmal.convert.encoder import _MediaProbe, _preview_quality_estimate, resolve_convert_plan

    target_settings = settings.model_copy(update={"rate_mode": "target_vmaf", "crf": None})
    from nirmal.convert.encoder import _quality_args

    for encoder in ("libopenh264", "h264_mf"):
        resolved = resolve_convert_plan(
            target_settings,
            available_encoders={encoder},
            available_filters=set(),
            container="mp4",
        )
        estimate = _preview_quality_estimate(
            target_settings,
            resolved,
            _MediaProbe(4.0, 2_000_000, "yuv420p", 0, 0, {}, width=640, height=360),
        )

        assert resolved.encoder == encoder
        assert "-crf" not in _quality_args(encoder, estimate)
        assert 8 <= estimate <= 51


def test_subtitle_roots_include_env_models_path_and_adopted_root(tmp_path: Path, monkeypatch) -> None:
    weights_root = tmp_path / "weights"
    adopted_root = tmp_path / "adopted"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    manifest = model_hub.LocalModelManifest(data_dir / model_hub.MANIFEST_NAME)
    manifest.adopt(adopted_root, None)
    pointer_root = tmp_path / "pointer-models"
    pointer_root.mkdir()
    local_app_data = tmp_path / "LocalAppData"
    pointer = local_app_data / "Nirmal" / "models.path"
    pointer.parent.mkdir(parents=True)
    pointer.write_text(str(pointer_root), encoding="utf-8")
    monkeypatch.setenv("NIRMAL_WEIGHTS_ROOTS", str(weights_root))
    monkeypatch.setenv("NIRMAL_DATA_DIR", str(data_dir))
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))
    monkeypatch.delenv("NIRMAL_SUBTITLE_MODEL_ROOT", raising=False)

    roots = subtitle_engine._default_subtitles_roots()

    assert weights_root / "subtitles" in roots
    assert adopted_root / "subtitles" in roots
    assert pointer_root / "subtitles" in roots
