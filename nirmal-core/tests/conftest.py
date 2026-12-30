"""Hermetic test isolation for nirmal-core tests.

Prevents developer-downloaded local weights in ``nirmal-core/models/`` from
bleeding into fail-closed unit and integration tests that expect a clean
checkout. Tests that exercise real local checkpoints override these environment
variables explicitly (or run via ``scripts/verify_e2e_v1.py``).
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_local_model_autodiscovery(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    empty_subtitles = tmp_path_factory.mktemp("hermetic-subtitle-models")
    monkeypatch.setenv("NIRMAL_MODEL_AUTODISCOVERY", "0")
    monkeypatch.setenv("NIRMAL_SUBTITLE_MODEL_ROOT", str(empty_subtitles))
    monkeypatch.delenv("NIRMAL_UPSCALE_MODEL_ROOT", raising=False)
    monkeypatch.delenv("NIRMAL_WEIGHTS_ROOTS", raising=False)
    monkeypatch.delenv("KUKKIRI_WEIGHTS_ROOT", raising=False)
    monkeypatch.delenv("NIRMAL_LTX_WORKER_PYTHON", raising=False)
