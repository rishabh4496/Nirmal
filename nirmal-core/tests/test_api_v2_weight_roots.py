"""Read-only weight-root discovery for the v2 upscaler registry.

The v2 upscaler status reuses the v1 weight-root configuration (KUKKIRI_WEIGHTS_ROOT and
NIRMAL_WEIGHTS_ROOTS). Discovery only looks for pinned upscaler artifact filenames under
each existing root. A matching file never makes an unverified entry available, and the
Kukkiri restorer stays a v1 restoration artifact, not an upscaler entry.
"""

import os

import nirmal.upscale as upscale_package
from nirmal.api.app import _upscale_engine_status, _weight_root_candidates
from nirmal.upscale import get_model, list_models


def test_weight_roots_read_kukkiri_then_nirmal_roots_and_dedupe(monkeypatch, tmp_path):
    first = tmp_path / "kukkiri"
    second = tmp_path / "extra"
    monkeypatch.setenv("KUKKIRI_WEIGHTS_ROOT", str(first))
    monkeypatch.setenv("NIRMAL_WEIGHTS_ROOTS", os.pathsep.join([str(second), str(first)]))
    assert _weight_root_candidates() == [str(first), str(second)]


def test_no_roots_configured_yields_empty_list(monkeypatch):
    monkeypatch.delenv("KUKKIRI_WEIGHTS_ROOT", raising=False)
    monkeypatch.delenv("NIRMAL_WEIGHTS_ROOTS", raising=False)
    assert _weight_root_candidates() == []


def test_matching_filename_never_makes_unverified_model_available(monkeypatch, tmp_path):
    model = get_model("fast.realesrgan-x4plus")
    assert model is not None and model.artifact_filename == "RealESRGAN_x4plus.safetensors"
    (tmp_path / model.artifact_filename).write_bytes(b"not a real checkpoint; discovery must not hash-verify it as available")
    monkeypatch.setenv("NIRMAL_WEIGHTS_ROOTS", str(tmp_path))
    status = _upscale_engine_status(upscale_package, model.model_id)
    assert status.state in {"size_failed", "hash_failed"}
    assert status.available is False


def test_nonexistent_configured_root_is_ignored_without_error(monkeypatch, tmp_path):
    monkeypatch.setenv("NIRMAL_WEIGHTS_ROOTS", str(tmp_path / "does-not-exist"))
    for model in list_models():
        assert _upscale_engine_status(upscale_package, model.model_id).available is False


def test_kukkiri_restorer_is_not_an_upscaler_registry_artifact():
    artifact_names = {model.artifact_filename for model in list_models() if model.artifact_filename}
    assert "restorer.safetensors" not in artifact_names
    assert "ltx-v1.2-lora.safetensors" not in artifact_names
    assert "detector.safetensors" not in artifact_names
