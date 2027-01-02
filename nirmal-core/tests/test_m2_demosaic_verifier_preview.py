from __future__ import annotations

import base64
import hashlib
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from nirmal.api import preview, registry
from nirmal.api.registry import ArtifactLicense, ArtifactSpec, ModelSpec
from nirmal.scanner.detector import inspect_rfdetr_artifact
from nirmal.verifier.stage import verify_frame_pairs


def test_detector_v2_uses_its_registered_nested_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = b"detector-v2 fixture weights"
    metadata = (
        b'{"model_name":"RFDETRSegMedium","rfdetr_version":"fixture-v2",'
        b'"args":{"class_names":["mosaic","face_mosaic"],"resolution":384}}'
    )
    detector_dir = tmp_path / "detectors" / "detector-v2"
    detector_dir.mkdir(parents=True)
    weights_path = detector_dir / "detector.safetensors"
    metadata_path = detector_dir / "detector.json"
    weights_path.write_bytes(weights)
    metadata_path.write_bytes(metadata)
    license_info = ArtifactLicense("fixture-gpl", "Fixture GPL", "verified", "test-only evidence")
    model = ModelSpec(
        "kiyo-v4",
        "Kiyo v4 fixture",
        "fixture",
        None,
        (
            ArtifactSpec(
                "detector-restore.safetensors",
                "detectors/detector-v2/detector.safetensors",
                len(weights),
                hashlib.sha256(weights).hexdigest(),
                license_info,
            ),
            ArtifactSpec(
                "detector-restore.json",
                "detectors/detector-v2/detector.json",
                len(metadata),
                hashlib.sha256(metadata).hexdigest(),
                license_info,
            ),
        ),
        "test-only registry row",
    )
    monkeypatch.setitem(registry.BY_ID, "kiyo-v4", model)

    artifact = inspect_rfdetr_artifact(tmp_path, detector_id="detector-v2")

    assert artifact.weights_path == str(weights_path.resolve())
    assert artifact.metadata_path == str(metadata_path.resolve())
    assert artifact.license_id == "fixture-gpl"
    assert artifact.class_names == ("mosaic", "face_mosaic")


def test_kiyo_v4_chunk_plan_uses_effective_vram_cap() -> None:
    from nirmal.engines.kiyo_v4_engine import _chunk_plan

    total_vram = 12 * 1024**3
    uncapped = _chunk_plan(32, 300, 300, "cuda", total_vram)
    percent_capped = _chunk_plan(32, 300, 300, "cuda", total_vram, gpu_memory_cap_percent=50)
    bytes_capped = _chunk_plan(32, 300, 300, "cuda", total_vram, vram_cap_bytes=6 * 1024**3)

    assert uncapped[0] == 8
    assert percent_capped[0] == 4
    assert bytes_capped == percent_capped


def test_stage3_calibration_defaults_to_false() -> None:
    class NoResidual:
        def residual_fraction(self, frame_rgb, *, frame_index, rois):
            return 0.0

    frame = np.full((32, 32, 3), 96, dtype=np.uint8)
    result = verify_frame_pairs(
        [frame, frame.copy()],
        [frame.copy(), frame.copy()],
        detector=NoResidual(),  # type: ignore[arg-type]
        rois=[],
        source_sha256="a" * 64,
    )

    assert result.thresholds_calibrated is False


def _png_dimensions(data_url: str) -> tuple[int, int]:
    payload = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    return struct.unpack(">II", payload[16:24])


def test_preview_scale_factor_two_uses_lanczos_from_source_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import av

    source = np.arange(300 * 150 * 3, dtype=np.uint8).reshape(150, 300, 3)
    monkeypatch.setattr(preview, "_decode_by_index", lambda *_: (object(), [object()] * 3, 0, 0.0))
    monkeypatch.setattr(preview, "_rgb_array", lambda *_: source.copy())
    monkeypatch.setattr(preview, "_upscale", lambda pixels, *_, **_kw: np.repeat(np.repeat(pixels, 4, axis=0), 4, axis=1))
    monkeypatch.setattr(preview, "_selected_upscale_model", lambda *_: "fixture-upscaler")
    monkeypatch.setattr(preview, "_require_av", lambda: av)

    body = preview._FrameBody(
        path="fixture.mp4",
        frame_index=0,
        render_mode="upscale",
        scale_factor=2.0,
        max_preview_edge=256,
    )
    rendered = preview._render_frame(body, Path("fixture.mp4"))

    assert rendered["render_available"] is True
    assert _png_dimensions(rendered["rendered_data_url"]) == (512, 256)


def test_preview_ltx_requires_explicit_or_persisted_non_commercial_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import av

    manifest = tmp_path / "model-hub.json"
    media = tmp_path / "fixture.mp4"
    media.write_bytes(b"fixture")
    frame = np.full((8, 8, 3), 90, dtype=np.uint8)
    monkeypatch.setattr(preview, "_decode_by_index", lambda *_: (object(), [object()] * 3, 0, 0.0))
    monkeypatch.setattr(preview, "_rgb_array", lambda *_: frame.copy())
    monkeypatch.setattr(preview, "_demosaic_ltx", lambda *_args, **_kwargs: frame.copy())
    monkeypatch.setattr(preview, "_require_av", lambda: av)

    payload = {
        "path": str(media),
        "frame_index": 0,
        "render_mode": "demosaic",
        "restoration_model_id": "kiyo-ltx-v1.2",
    }
    blocked = preview._render_frame(preview._FrameBody(**payload), media, manifest_path=manifest)
    assert blocked["render_available"] is False
    assert blocked["render_error_code"] == "non_commercial_acceptance_required"

    explicit = preview._render_frame(
        preview._FrameBody(**payload, non_commercial_accepted=True), media, manifest_path=manifest
    )
    assert explicit["render_available"] is True

    manifest.write_text(json.dumps({"version": 1, "non_commercial_accepted": True}), encoding="utf-8")
    persisted = preview._render_frame(preview._FrameBody(**payload), media, manifest_path=manifest)
    assert persisted["render_available"] is True

    monkeypatch.setattr(preview, "_demosaic", lambda *_args, **_kwargs: frame.copy())
    v4 = preview._render_frame(
        preview._FrameBody(**{**payload, "restoration_model_id": "kiyo-v4"}),
        media,
        manifest_path=manifest,
    )
    assert v4["render_available"] is True


def test_preview_ltx_worker_discovery_uses_adopted_model_hub_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights_root = tmp_path / "adopted-kukkiri"
    weights_root.mkdir()
    manifest_path = tmp_path / "model-hub.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "adopted_roots": [str(weights_root)],
                "ltx_worker_python": sys.executable,
                "loras": [],
            }
        ),
        encoding="utf-8",
    )
    for name in ("KUKKIRI_WEIGHTS_ROOT", "NIRMAL_WEIGHTS_ROOTS", "NIRMAL_RESTORATION_MODEL_ROOT", "NIRMAL_LTX_WORKER_PYTHON"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(preview, "DEFAULT_MODELS_ROOT", tmp_path / "empty-models")
    runtime = preview._local_model_runtime(manifest_path)
    assert weights_root in runtime.restoration_roots()
    assert runtime.ltx_python() == sys.executable

    calls: list[tuple[Path, str]] = []

    class Client:
        def check_availability(self, *, probe_runtime: bool = False):
            return SimpleNamespace(available=True, reason=None)

        def restore(self, crops, **kwargs):
            return SimpleNamespace(data=crops.tobytes(), shape=crops.shape)

    def build_client(root: Path, python_executable: str):
        calls.append((Path(root), python_executable))
        return Client()

    runtime.ltx_client = build_client  # type: ignore[method-assign]
    monkeypatch.setattr(preview, "_local_model_runtime", lambda _path: runtime)
    frame = np.full((8, 8, 3), 90, dtype=np.uint8)
    restored = preview._demosaic_ltx([frame, frame.copy(), frame.copy()], manifest_path=manifest_path)

    assert calls == [(weights_root, sys.executable)]
    assert np.array_equal(restored, frame)
