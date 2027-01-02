from __future__ import annotations

import base64
import types
from pathlib import Path

import numpy as np
import pytest

from nirmal.api.registry import restoration_artifact_candidates
from nirmal.engines import kiyo_v4_engine
from nirmal.engines.ltx_env import check_ltx_weights_present, resolve_kukkiri_weights_dir
from nirmal.engines.ltx_protocol import SharedFrameRing
from nirmal.engines.ltx_worker import LtxWorkerClient, LtxWorkerConfig, LtxWorkerDaemon
from nirmal.scanner import detector as detector_module
from nirmal.scanner.detector import DetectorArtifact, DetectorGateError, RfdetrDetector
from nirmal.verifier import rfdetr as verifier_rfdetr


def _artifact(path: Path | None = None) -> DetectorArtifact:
    return DetectorArtifact(
        weights_path="verified.safetensors",
        metadata_path="detector.json",
        weights_sha256="0" * 64,
        metadata_sha256="1" * 64,
        class_names=("mosaic", "genital", "face_mosaic"),
        resolution=384,
        trained_with_rfdetr="1.9.4",
        license_id="GPL-3.0-only",
        onnx_path=str(path) if path is not None else None,
    )


def test_restoration_artifact_candidates_cover_parent_and_restoration_roots(tmp_path: Path) -> None:
    relative = "restoration/v4/restorer.safetensors"
    assert restoration_artifact_candidates(tmp_path, relative) == (
        tmp_path / relative,
        tmp_path / "restoration" / relative,
    )
    restoration_root = tmp_path / "restoration"
    assert restoration_artifact_candidates(restoration_root, relative) == (
        restoration_root / relative,
        restoration_root / "v4" / "restorer.safetensors",
    )


def test_ltx_resolution_handles_installed_model_parent_and_shared_weights(tmp_path: Path) -> None:
    installed = tmp_path / "installed"
    restoration = installed / "restoration"
    version_dir = restoration / "ltx-v1.2"
    shared_dir = restoration / "shared" / "ltx-2.5-22b-distilled"
    version_dir.mkdir(parents=True)
    shared_dir.mkdir(parents=True)
    for name in ("ltx-v1.2-lora.safetensors",):
        (version_dir / name).write_bytes(b"x")
    for name in ("ltx-transformer.safetensors", "ltx-vae.safetensors", "ltx-prompt.safetensors"):
        (shared_dir / name).write_bytes(b"x")

    resolved = resolve_kukkiri_weights_dir(installed, "ltx-v1.2")
    assert resolved == version_dir
    assert check_ltx_weights_present(installed, "ltx-v1.2") == (True, [])

    from nirmal.engines import ltx_subprocess_entry

    assert ltx_subprocess_entry._resolve_weights_dir(installed, "ltx-v1.2") == version_dir
    assert ltx_subprocess_entry._StandaloneLtxWeights.ltx_paths(version_dir, "ltx-v1.2") == (
        shared_dir / "ltx-transformer.safetensors",
        shared_dir / "ltx-vae.safetensors",
        shared_dir / "ltx-prompt.safetensors",
    )


def test_kiyo_checkpoint_wrapper_filter_and_explicit_unload() -> None:
    state = {
        "generator.feat_extract.0.weight": "weight",
        "data_preprocessor.mean": "training-only",
        "step_counter": 7,
    }
    assert kiyo_v4_engine._normalize_checkpoint_state(state) == {"feat_extract.0.weight": "weight"}

    client = kiyo_v4_engine.KiyoV4WorkerClient(device="cpu", keep_loaded=True)
    released: list[bool] = []
    client.release = lambda: released.append(True)  # type: ignore[method-assign]
    client.unload()
    client.close()
    assert released == [True, True]


def test_kiyo_region_canvas_preserves_unmasked_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    client = kiyo_v4_engine.KiyoV4WorkerClient(device="cpu")
    source = np.full((2, 64, 80, 3), 17, dtype=np.uint8)

    def fake_restore(frames: np.ndarray, **kwargs: object) -> types.SimpleNamespace:
        restored = frames.copy()
        mask = np.asarray(kwargs["roi_masks"])
        restored[mask > 0.5] = 220
        return types.SimpleNamespace(data=restored.tobytes(), shape=restored.shape)

    monkeypatch.setattr(client, "restore", fake_restore)
    result = client.restore_region_canvas(source, (30, 20, 40, 30), canvas_size=64, margin_blocks=2)

    assert result.shape == source.shape
    assert result.dtype == np.uint8
    assert np.all(result[:, 22:28, 32:38] == 220)
    assert np.all(result[:, :8] == 17)


def test_onnx_runner_parses_boxes_and_keeps_native_masks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class Session:
        def get_inputs(self) -> list[types.SimpleNamespace]:
            return [types.SimpleNamespace(name="input")]

        def get_outputs(self) -> list[types.SimpleNamespace]:
            return [types.SimpleNamespace(name=name) for name in ("labels", "dets", "masks")]

        def run(self, _names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert feed["input"].shape == (1, 3, 384, 384)
            labels = np.asarray([[[4.0, -4.0, -4.0], [-4.0, 5.0, -4.0]]], dtype=np.float32)
            boxes = np.asarray([[[0.5, 0.5, 0.2, 0.4], [0.25, 0.25, 0.1, 0.1]]], dtype=np.float32)
            masks = np.full((1, 2, 96, 96), -1.0, dtype=np.float32)
            masks[0, 0, 4:8, 5:9] = 1.0
            return [labels, boxes, masks]

    artifact = _artifact(tmp_path / "rfdetr.onnx")
    runner = detector_module._OnnxRfdetrRunner(artifact, Session(), "rfdetr_ort")
    predictions = runner.detect(np.zeros((192, 256, 3), dtype=np.uint8), threshold=0.35)

    assert predictions[0]["box"] == [102, 57, 153, 134]
    assert predictions[0]["mask"].shape == (96, 96)
    assert predictions[0]["mask"].dtype == np.bool_
    assert predictions[0]["mask"][5, 6]


def test_load_verified_uses_onnx_without_host_rfdetr(monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = _artifact(Path("detector.onnx"))
    runner = types.SimpleNamespace(backend="rfdetr_ort")
    monkeypatch.setattr(detector_module, "inspect_rfdetr_artifact", lambda *_a, **_k: artifact)
    monkeypatch.setattr(detector_module, "_load_onnx_runner", lambda *_a, **_k: runner)

    loaded = RfdetrDetector.load_verified("weights", device="cuda")
    assert loaded.detector_backend == "rfdetr_ort"
    assert loaded._model is runner


def test_fast_helper_falls_through_to_persistent_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    class Worker:
        def detect_mosaic(self, _frame: np.ndarray, *, threshold: float) -> list[dict[str, object]]:
            assert threshold == 0.35
            return [{"box": [1, 2, 10, 12], "score": 0.9, "mask": np.ones((96, 96), dtype=np.bool_)}]

    monkeypatch.setattr(
        detector_module,
        "inspect_rfdetr_artifact",
        lambda *_a, **_k: (_ for _ in ()).throw(DetectorGateError("no artifact")),
    )
    monkeypatch.setattr(
        RfdetrDetector,
        "load_verified",
        lambda *_a, **_k: (_ for _ in ()).throw(DetectorGateError("no host rfdetr")),
    )
    frame = np.zeros((16, 20, 3), dtype=np.uint8)

    result = detector_module.detect_mosaic_regions_fast(
        frame, weights_roots=("weights",), worker_daemon=Worker()
    )
    assert result["detector_backend"] == "rfdetr_worker"
    assert result["detections"][0]["mask"].shape == (96, 96)


def test_worker_daemon_detect_mosaic_transfers_frame_in_shared_memory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    weights_path = tmp_path / "detector.safetensors"
    metadata_path = tmp_path / "detector.json"
    weights_path.write_bytes(b"weights")
    metadata_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        "nirmal.scanner.detector.inspect_rfdetr_artifact",
        lambda *_a, **_k: types.SimpleNamespace(
            weights_path=str(weights_path),
            metadata_path=str(metadata_path),
        ),
    )
    config = LtxWorkerConfig(
        enabled=True,
        python_executable=Path("python.exe"),
        weights_root=tmp_path / "weights",
        temp_root=tmp_path / "temp",
        cache_root=tmp_path / "cache",
        forbidden_write_roots=(),
    )
    client = LtxWorkerClient(config)
    daemon = LtxWorkerDaemon(client)

    def fake_execute(
        request_path: Path | None,
        *,
        request_id: str,
        timeout_seconds: float,
        cancel_event: object,
        operation: str,
        operation_payload: dict[str, object],
    ) -> int:
        assert timeout_seconds == 12.0
        assert cancel_event is None
        assert operation == "detect"
        assert request_path is None
        request = operation_payload
        frame_desc = request["frame"]
        with SharedFrameRing.attach(request["frame_shared"]) as ring:  # type: ignore[attr-defined]
            raw = ring.read(request["frame_shared"])
        assert len(raw) == frame_desc["byte_length"]
        packed = np.packbits(np.ones((96, 96), dtype=np.bool_).reshape(-1)).tobytes()
        payload = {
            "protocol_version": 1,
            "request_id": request_id,
            "operation": "detect",
            "ok": True,
            "detections": [
                {
                    "box": [3, 4, 20, 30],
                    "score": 0.8,
                    "mask": {"shape": [96, 96], "data": base64.b64encode(packed).decode("ascii")},
                }
            ],
        }
        daemon._last_command_response = {"result": payload}
        return 0

    monkeypatch.setattr(daemon, "_execute", fake_execute)
    result = daemon.detect_mosaic(np.zeros((40, 48, 3), dtype=np.uint8), timeout_seconds=12.0)
    assert result[0]["box"] == [3, 4, 20, 30]
    assert result[0]["mask"].shape == (96, 96)
    assert result[0]["mask"].dtype == np.bool_
    daemon.close()


def test_verifier_exposes_scanner_fast_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = {"detections": [], "detector_backend": "rfdetr_ort"}
    monkeypatch.setattr(detector_module, "detect_mosaic_regions_fast", lambda *_a, **_k: expected)
    assert verifier_rfdetr.detect_mosaic_regions_fast(
        np.zeros((1, 1, 3), dtype=np.uint8), weights_roots=()
    ) == expected
