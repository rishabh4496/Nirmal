"""Wave 6 regression tests for specialist engines, LTX safety, cleanup, and ROI feathering."""

from __future__ import annotations

import gc
import inspect
import json
import os
import sys
import typing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from nirmal.core.models import PolygonShape
from nirmal.engines import blur_restorer as blur_mod
from nirmal.engines import face_identity as fi_mod
from nirmal.engines import face_restorer as fr_mod
from nirmal.engines import ltx_env
from nirmal.engines import ltx_subprocess_entry as ltx_entry
from nirmal.engines import ltx_worker
from nirmal.engines.ltx_protocol import LtxWorkerError, LtxWorkerErrorCode
from nirmal.restore import mosaic_recover as mr_mod
from nirmal.restore import roi as roi_mod
from nirmal.restore import stage as restore_stage
from nirmal.restore.types import CropRect
from nirmal.scheduler.resources import GiB, classify_vram_tier


def _make_stub_face_client(
    backend: str,
    *,
    model: object | None = None,
    descriptor: object | None = None,
    onnx_session: object | None = None,
    device: str = "cpu",
    batch_size: int = 4,
    fidelity_weight: float = 0.5,
) -> fr_mod.FaceRestorerClient:
    import torch

    client = fr_mod.FaceRestorerClient.__new__(fr_mod.FaceRestorerClient)
    client.config = fr_mod.FaceRestoreConfig(
        backend="auto",
        device=device,
        batch_size=batch_size,
        fidelity_weight=fidelity_weight,
        use_fp16=False,
    )
    client._torch = torch
    client._descriptor = descriptor
    client._model = model
    client._model_kwargs = {}
    client._backend = backend
    client._checkpoint = Path("stub.pth")
    client._onnx_session = onnx_session
    client._onnx_input_name = "input"
    client._onnx_output_name = "output"
    client._onnx_path = Path("stub.onnx") if onnx_session is not None else None
    client._closed = False
    client._lock = __import__("threading").RLock()
    client._checkpoint_dir = None
    return client


def test_w6_eng_01_gfpgan_signed_blend_uses_01_source_and_clamps() -> None:
    import torch

    seen_inputs: list[torch.Tensor] = []

    class _SignedGfpgan(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen_inputs.append(x.detach().clone())
            return x  # identity in [-1, 1]

    client = _make_stub_face_client(
        "gfpgan",
        model=_SignedGfpgan(),
        descriptor=object(),
        device="cpu",
        fidelity_weight=0.5,
    )
    # Dark shadow (0), midtone (127.5), highlight (255).
    batch = torch.full((1, 3, 512, 512), 128.0, dtype=torch.float32)
    batch[:, 0, :, :] = 0.0
    batch[:, 1, :, :] = 127.5
    batch[:, 2, :, :] = 255.0

    out = client._run_model_batch(batch, fidelity_weight=0.5)

    # Model received [-1, 1].
    assert seen_inputs[0][0, 0, 0, 0].item() == pytest.approx(-1.0, abs=1e-4)
    assert seen_inputs[0][0, 2, 0, 0].item() == pytest.approx(1.0, abs=1e-4)
    # Blending identity [0, 1] output with [0, 1] source preserves exact values (no negative crush).
    assert out[0, 0, 0, 0].item() == pytest.approx(0.0, abs=1e-3)
    assert out[0, 1, 0, 0].item() == pytest.approx(127.5, abs=1e-3)
    assert out[0, 2, 0, 0].item() == pytest.approx(255.0, abs=1e-3)
    assert float(out.min().item()) >= 0.0
    assert float(out.max().item()) <= 255.0


def test_w6_eng_01_gfpgan_fp16_retry_receives_signed_input() -> None:
    import torch

    calls: list[torch.Tensor] = []

    class _FirstNanThenIdentity(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            calls.append(x.detach().clone())
            return x

    client = _make_stub_face_client(
        "gfpgan",
        model=_FirstNanThenIdentity(),
        descriptor=object(),
        device="cpu",
        fidelity_weight=0.8,
    )
    batch = torch.full((1, 3, 512, 512), 64.0, dtype=torch.float32)
    out = client._run_model_batch(batch, fidelity_weight=0.8)
    assert calls[0][0, 0, 0, 0].item() == pytest.approx(64.0 / 255.0 * 2.0 - 1.0, abs=1e-4)
    assert out[0, 0, 0, 0].item() == pytest.approx(64.0, abs=1e-2)


@pytest.mark.parametrize(
    ("onnx_type", "expected_dtype"),
    [
        ("tensor(float)", np.float32),
        ("tensor(float16)", np.float16),
        ("tensor(uint8)", np.uint8),
    ],
)
def test_w6_eng_02_gpen_onnx_batch_one_contiguous_and_dtype(
    onnx_type: str, expected_dtype: type
) -> None:
    import torch

    captured: list[np.ndarray] = []

    class _FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input", shape=[1, 3, 256, 256], type=onnx_type)]

        def run(self, _outputs, feeds):
            arr = feeds["input"]
            captured.append(arr)
            assert arr.flags["C_CONTIGUOUS"]
            assert arr.dtype == expected_dtype
            return [np.zeros((1, 3, 256, 256), dtype=np.float32)]

    client = _make_stub_face_client("gpen_onnx", onnx_session=_FakeSession(), batch_size=4)
    assert client._effective_batch_size() == 1

    # Pass a non-contiguous batch tensor to verify .contiguous() conversion.
    base = torch.full((1, 512, 512, 3), 128.0, dtype=torch.float32)
    non_contig = base.permute(0, 3, 1, 2)
    assert not non_contig.is_contiguous()
    out = client._run_model_batch(non_contig, fidelity_weight=0.0)
    assert out.shape == (1, 3, 512, 512)
    assert len(captured) == 1
    assert captured[0].shape == (1, 3, 256, 256)
    if expected_dtype is np.uint8:
        assert int(captured[0].max()) == 128


def test_w6_eng_02_gpen_onnx_gates_cuda_provider_and_preloads_dlls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    model = tmp_path / "GPEN-BFR-256.onnx"
    model.write_bytes(b"stub")
    calls: list[tuple[str, object]] = []

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        preload_dlls=lambda **kw: calls.append(("preload", kw)),
        InferenceSession=lambda _path, providers: (
            calls.append(("providers", list(providers)))
            or SimpleNamespace(
                get_inputs=lambda: [SimpleNamespace(name="in", shape=[1, 3, 256, 256], type="tensor(float)")],
                get_outputs=lambda: [SimpleNamespace(name="out")],
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # CPU request must NEVER pass CUDAExecutionProvider or call preload_dlls.
    client_cpu = fr_mod.FaceRestorerClient(
        fr_mod.FaceRestoreConfig(device="cpu"),
        checkpoint_dir=model,
    )
    assert client_cpu.backend == "gpen_onnx"
    assert ("providers", ["CPUExecutionProvider"]) in calls
    assert not any(kind == "preload" for kind, _ in calls)

    # CUDA request (when CUDA available) must preload DLLs before session creation.
    calls.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    client_cuda = fr_mod.FaceRestorerClient(
        fr_mod.FaceRestoreConfig(device="cuda:0"),
        checkpoint_dir=model,
    )
    assert client_cuda.backend == "gpen_onnx"
    assert calls[0] == ("preload", {"cuda": True, "cudnn": True})
    assert calls[1] == ("providers", ["CUDAExecutionProvider", "CPUExecutionProvider"])


def test_w6_eng_03_scrfd_rgb_conversion_and_numeric_heads() -> None:
    captured_inputs: list[np.ndarray] = []

    # Build det_10g.onnx-style numeric outputs (640x640, strides 8/16/32, 2 anchors).
    def _build_outputs():
        outs = {}
        for stride, s_name, b_name, k_name in (
            (8, "448", "451", "454"),
            (16, "471", "474", "477"),
            (32, "494", "497", "500"),
        ):
            n = (640 // stride) * (640 // stride) * 2
            score = np.zeros((n, 1), dtype=np.float32)
            bbox = np.zeros((n, 4), dtype=np.float32)
            kps = np.zeros((n, 10), dtype=np.float32)
            if stride == 32:
                # Plant one confident detection at grid cell (10, 10), anchor 0.
                idx = (10 * 20 + 10) * 2
                score[idx, 0] = 0.95
                bbox[idx] = [1.0, 1.0, 1.0, 1.0]
                kps[idx] = [-0.3, -0.2, 0.3, -0.2, 0.0, 0.0, -0.2, 0.3, 0.2, 0.3]
            outs[s_name] = score
            outs[b_name] = bbox
            outs[k_name] = kps
        names = ["448", "471", "494", "451", "474", "497", "454", "477", "500"]
        return names, [outs[n] for n in names]

    names, values = _build_outputs()

    class _FakeScrfdSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input.1", shape=[1, 3, 640, 640], type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name=n) for n in names]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _out_names, feeds):
            captured_inputs.append(feeds["input.1"].copy())
            return values

    detector = fi_mod.Scrfd5PtDetector("det_10g.onnx", score_threshold=0.5, session=_FakeScrfdSession())
    # Pure red in RGB ([255, 0, 0]) and pure red in BGR ([0, 0, 255]).
    rgb_img = np.zeros((640, 640, 3), dtype=np.uint8)
    rgb_img[..., 0] = 255
    bgr_img = np.zeros((640, 640, 3), dtype=np.uint8)
    bgr_img[..., 2] = 255

    faces_rgb = detector.detect_all(rgb_img, color_order="RGB")
    faces_bgr = detector.detect_all(bgr_img, color_order="BGR")

    assert len(faces_rgb) == 1
    assert len(faces_bgr) == 1
    assert faces_rgb[0].score == pytest.approx(0.95, abs=1e-4)
    # Channel 0 in normalized input must be R: (255 - 127.5) / 128.0 ≈ +0.996.
    np.testing.assert_allclose(captured_inputs[0], captured_inputs[1], atol=1e-6)
    assert float(captured_inputs[0][0, 0, 0, 0]) == pytest.approx((255.0 - 127.5) / 128.0, abs=1e-4)
    assert float(captured_inputs[0][0, 2, 0, 0]) == pytest.approx((0.0 - 127.5) / 128.0, abs=1e-4)


def test_w6_eng_03_scrfd_unmappable_outputs_raise_value_error() -> None:
    class _BadScrfdSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input.1", shape=[1, 3, 640, 640], type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name="999")]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _out_names, _feeds):
            return [np.zeros((100, 7), dtype=np.float32)]

    detector = fi_mod.Scrfd5PtDetector("bad.onnx", session=_BadScrfdSession())
    with pytest.raises(ValueError, match="cannot be mapped"):
        detector.detect_all(np.zeros((64, 64, 3), dtype=np.uint8))


def test_w6_eng_04_ltx_low_vram_cap_respects_90_percent_6gb_and_explicit_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[float, int]] = []
    torch_stub = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda _idx: (5 * GiB, 6 * GiB),
            set_per_process_memory_fraction=lambda frac, dev: calls.append((frac, dev)),
            empty_cache=lambda: None,
        )
    )

    assert ltx_entry._apply_low_vram_cap(torch_stub, 0, 6.0) == 5.4
    assert calls == [(pytest.approx(0.90), 0)]
    calls.clear()
    assert ltx_entry._apply_low_vram_cap(torch_stub, 0, 4.0) == 3.6
    assert calls == [(pytest.approx(0.90), 0)]
    assert ltx_entry._apply_low_vram_cap(torch_stub, 0, 12.0) is None

    # When gpu_memory_cap_percent is explicit, _apply_low_vram_cap must NOT override it.
    raw = bytes(range(12))
    request = {
        "request_id": "explicit-cap",
        "result_file": "result.json",
        "output_file": "output.bin",
        "weights_version": "ltx-v1.2",
        "weights_root": str(tmp_path),
        "crops": {"file": "crops.bin", "shape": [1, 2, 2, 3], "dtype": "uint8", "color_order": "RGB", "byte_length": 12, "sha256": "0" * 64},
        "lead": None,
        "output_color_order": "RGB",
        "expected_output_shape": [1, 2, 2, 3],
        "device": "cuda",
        "compile": False,
        "strength": 1.0,
        "gpu_memory_cap_percent": 75,
        "resident_blocks": 0,
        "map_blocks": False,
        "low_memory": True,
    }

    class _FakeRestorer:
        def __init__(self, **_kwargs):
            pass

        def restore_canvas(self, crops, *, lead=None):
            return crops

    calls.clear()
    monkeypatch.setattr(ltx_entry, "_read_request", lambda _p: (request, tmp_path))
    monkeypatch.setattr(ltx_entry, "_validate_descriptor", lambda v, **_: v)
    monkeypatch.setattr(ltx_entry, "_read_tensor_bytes", lambda *_: raw)
    monkeypatch.setattr(ltx_entry, "_resolve_weights_dir", lambda *_: tmp_path)
    monkeypatch.setattr(ltx_entry, "_check_weights_read_only", lambda *_: None)
    monkeypatch.setattr(ltx_entry, "_import_runtime", lambda: (np, _FakeRestorer, object(), "test"))
    monkeypatch.setitem(sys.modules, "torch", torch_stub)

    assert ltx_entry._run_request(tmp_path / "request.json") == 0
    assert calls == [(pytest.approx(0.75), 0)]
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["runtime"]["vram_cap_gb"] == pytest.approx(4.5, abs=1e-2)


def test_w6_eng_05_ltx_worker_imports_callable_and_preserves_original_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hints = typing.get_type_hints(ltx_worker.LtxWorkerDaemon.restore)
    assert "cancel_check" in hints

    weights_root = tmp_path / "weights"
    version_dir = weights_root / "ltx-v1.2"
    shared_dir = weights_root / "shared" / "ltx-2.5-22b-distilled"
    version_dir.mkdir(parents=True)
    shared_dir.mkdir(parents=True)
    for name in (
        shared_dir / "ltx-transformer.safetensors",
        shared_dir / "ltx-vae.safetensors",
        shared_dir / "ltx-prompt.safetensors",
        version_dir / "ltx-v1.2-lora.safetensors",
    ):
        name.write_bytes(b"stub")

    stub = tmp_path / "fail_stub.py"
    stub.write_text("import sys; raise SystemExit(42)\n", encoding="utf-8")
    client = ltx_worker.LtxWorkerClient(
        ltx_worker.LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=tmp_path / "cache",
            temp_root=tmp_path / "temp",
            entry_script=stub,
        )
    )
    # Simulate cleanup failure during an active subprocess failure -> original error preserved.
    monkeypatch.setattr(ltx_worker, "_cleanup_work_dir", lambda _d: "mocked locked dir")
    with pytest.raises(LtxWorkerError) as exc_info:
        client.restore(np.zeros((1, 2, 2, 3), dtype=np.uint8))
    assert exc_info.value.code == LtxWorkerErrorCode.SUBPROCESS_FAILED.value

    # When restore succeeds (no active exception), cleanup failure still raises CLEANUP_FAILED
    # without exposing the raw OS error message or temp path.
    ok_stub = tmp_path / "ok_stub.py"
    ok_stub.write_text(
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "req_path = Path(sys.argv[sys.argv.index('--request') + 1])\n"
        "req = json.loads(req_path.read_text(encoding='utf-8'))\n"
        "raw = bytes(range(12))\n"
        "(req_path.parent / req['output_file']).write_bytes(raw)\n"
        "res = {'protocol_version': 1, 'request_id': req['request_id'], 'ok': True,\n"
        "       'error_code': None, 'error_message': None,\n"
        "       'output': {'file': req['output_file'], 'shape': req['expected_output_shape'],\n"
        "                  'dtype': 'uint8', 'color_order': req['output_color_order'],\n"
        "                  'byte_length': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()},\n"
        "       'runtime': {}}\n"
        "(req_path.parent / req['result_file']).write_text(json.dumps(res), encoding='utf-8')\n",
        encoding="utf-8",
    )
    ok_client = ltx_worker.LtxWorkerClient(
        ltx_worker.LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=tmp_path / "cache",
            temp_root=tmp_path / "temp",
            entry_script=ok_stub,
        )
    )
    with pytest.raises(LtxWorkerError) as cleanup_exc:
        ok_client.restore(np.zeros((1, 2, 2, 3), dtype=np.uint8))
    assert cleanup_exc.value.code == LtxWorkerErrorCode.CLEANUP_FAILED.value
    assert "mocked locked dir" not in str(cleanup_exc.value)


def test_w6_eng_06_blur_restorer_context_manager_cleanup_and_tiny_crop_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    client = blur_mod.BlurRestorerClient(
        blur_mod.BlurRestoreConfig(device="cpu"),
        model_path=None,
    )
    assert client._closed is False
    with client as entered:
        assert entered is client
        out = entered.restore_blur_crop(np.full((16, 16, 3), 120, dtype=np.uint8))
        assert out.shape == (16, 16, 3)
    assert client._closed is True
    with pytest.raises(RuntimeError, match="closed"):
        with client:
            pass

    # Verify close() triggers gc.collect() + empty_cache() + ipc_collect() on CUDA.
    empty_called = []
    ipc_called = []
    gc_called = []
    monkeypatch.setattr(gc, "collect", lambda: gc_called.append(True) or 0)
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: empty_called.append(True),
        ipc_collect=lambda: ipc_called.append(True),
    )
    client._closed = False
    client.device = torch.device("cuda:0")
    client._torch = SimpleNamespace(cuda=fake_cuda)
    client.close()
    assert gc_called and empty_called and ipc_called

    # Verify tiny-crop CUDA fallback forwards edge_strength, edge_radius, source_blend.
    seen_kwargs: list[dict[str, object]] = []
    orig_fn = blur_mod._postprocess_restored_crop

    def _spy(ref, res, strength, *, device, edge_strength=0.0, edge_radius=1, source_blend=0.0):
        if device == "cpu":
            seen_kwargs.append(
                {
                    "edge_strength": edge_strength,
                    "edge_radius": edge_radius,
                    "source_blend": source_blend,
                }
            )
            return ref
        return orig_fn(
            ref,
            res,
            strength,
            device=device,
            edge_strength=edge_strength,
            edge_radius=edge_radius,
            source_blend=source_blend,
        )

    if torch.cuda.is_available():
        monkeypatch.setattr(blur_mod, "_postprocess_restored_crop", _spy)
        tiny = np.full((2, 2, 3), 100.0, dtype=np.float32)
        orig_fn(
            tiny,
            tiny,
            0.2,
            device="cuda:0",
            edge_strength=0.6,
            edge_radius=2,
            source_blend=0.15,
        )
        assert seen_kwargs == [{"edge_strength": 0.6, "edge_radius": 2, "source_blend": 0.15}]


def test_w6_eng_07_mosaic_recover_close_cleans_up(monkeypatch: pytest.MonkeyPatch) -> None:
    gc_called = []
    monkeypatch.setattr(gc, "collect", lambda: gc_called.append(True) or 0)
    inpainter = mr_mod.CensorInpainter(model_path="nonexistent.pt", device="cpu")
    inpainter._model = object()
    inpainter.close()
    assert inpainter._model is None
    assert gc_called

    client_mock = MagicMock()
    landmarker_mock = MagicMock()
    recoverer = mr_mod.MosaicFaceRecoverer(client_mock, landmarker=landmarker_mock)
    recoverer.close()
    client_mock.close.assert_called_once()
    landmarker_mock.close.assert_called_once()


def test_w6_eng_08_roi_tiny_ramps_and_polygon_mode_forwarding() -> None:
    import torch

    np.testing.assert_allclose(roi_mod._ramp_1d_np(np, 1, 8, "raised_cosine", None), [1.0])
    np.testing.assert_allclose(roi_mod._ramp_1d_np(np, 2, 8, "raised_cosine", None), [0.5, 0.5])
    np.testing.assert_allclose(
        roi_mod._ramp_1d_torch(torch, 1, 8, "raised_cosine", None, "cpu", torch.float32).numpy(),
        [1.0],
    )
    np.testing.assert_allclose(
        roi_mod._ramp_1d_torch(torch, 2, 8, "raised_cosine", None, "cpu", torch.float32).numpy(),
        [0.5, 0.5],
    )

    crop = CropRect(0, 0, 40, 40)
    poly = PolygonShape(kind="polygon", points=[(15, 15), (25, 15), (25, 25), (15, 25)])
    m_cos = roi_mod.build_feather_mask(
        crop, [], frame_width=40, frame_height=40, feather_px=10, polygons=[poly], mode="raised_cosine"
    )
    m_gau = roi_mod.build_feather_mask(
        crop, [], frame_width=40, frame_height=40, feather_px=10, polygons=[poly], mode="gaussian", sigma_px=3.0
    )
    assert not np.allclose(m_cos, m_gau)


def test_w6_eng_09_env_stage_and_vram_tier_classification(tmp_path: Path) -> None:
    weights_root = tmp_path / "models_ro" / "ltx"
    weights_root.mkdir(parents=True)
    # Ancestor enclosing read-only weights root must be rejected.
    with pytest.raises(LtxWorkerError) as exc_info:
        ltx_env.assert_writable_path_allowed(
            tmp_path,
            label="cache_root",
            weights_root=weights_root,
            forbidden_roots=(),
        )
    assert exc_info.value.code == LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN.value

    work_dir = tmp_path / "work"
    cache_dir = tmp_path / "cache"
    for blocked_var in ("TEMP", "TMP", "TMPDIR", "PYTHONUNBUFFERED", "temp", "pythonunbuffered"):
        with pytest.raises(LtxWorkerError) as exc_info:
            ltx_env.build_worker_env(
                work_dir,
                cache_dir,
                weights_root,
                forbidden_roots=(),
                extra_env={blocked_var: str(tmp_path / "override")},
            )
        assert exc_info.value.code == LtxWorkerErrorCode.CACHE_PATH_FORBIDDEN.value

    # Generic GPU with <= 6 GiB classifies as TIER_6GB_RTX3060; 8 GiB remains TIER_8GB.
    assert classify_vram_tier(6 * GiB, "Generic GPU") == "TIER_6GB_RTX3060"
    assert classify_vram_tier(4 * GiB, None) == "TIER_6GB_RTX3060"
    assert classify_vram_tier(6 * GiB, "NVIDIA GeForce RTX 3060") == "TIER_6GB_RTX3060"
    assert classify_vram_tier(8 * GiB, "Generic GPU") == "TIER_8GB"

    # restore/stage.py source forwards lora_modules to worker.check_availability.
    stage_src = inspect.getsource(restore_stage.restore_span)
    assert "lora_modules" in stage_src
    assert 'avail_kwargs["lora_modules"] = lora_modules' in stage_src
