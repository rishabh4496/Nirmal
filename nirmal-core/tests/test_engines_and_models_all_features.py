from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from nirmal.engines.blur_restorer import BlurRestoreConfig, BlurRestorerClient
from nirmal.engines.face_restorer import FaceRestoreConfig, FaceRestorerClient
from nirmal.engines.kiyo_v4_engine import KiyoV4WorkerClient
from nirmal.engines.ltx_protocol import (
    LtxWorkerRequest,
    SharedFrameRing,
    TensorDescriptor,
)
from nirmal.engines.ltx_worker import LtxWorkerClient, LtxWorkerConfig
from nirmal.engines import ltx_worker as ltx_worker_module
from nirmal.restore.multi_specialist import (
    FrameRegions,
    MultiSpecialistConfig,
    _restore_batch,
)


def _request_descriptor(data: bytes, file: str) -> TensorDescriptor:
    return TensorDescriptor(
        file=file,
        shape=(1, 4, 4, 3),
        dtype="uint8",
        color_order="RGB",
        byte_length=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def test_ltx_shared_memory_frame_roundtrip_and_cleanup() -> None:
    data = bytes(range(96))
    ring = SharedFrameRing(slot_count=2, slot_capacity=len(data))
    name = ring.name
    try:
        descriptor = ring.publish(0, data, shape=(2, 4, 4, 3), dtype="uint8")
        assert ring.read(descriptor) == data
    finally:
        ring.cleanup()
    with pytest.raises(FileNotFoundError):
        import multiprocessing.shared_memory

        multiprocessing.shared_memory.SharedMemory(name=name, create=False)


def test_ltx_protocol_accepts_multi_lora_strengths_in_v2_range() -> None:
    raw = bytes(range(48))
    request = LtxWorkerRequest(
        request_id="multi-lora",
        weights_root="C:/local/weights",
        crops=_request_descriptor(raw, "crops.bin"),
        expected_output_shape=(1, 4, 4, 3),
        lora_strength=1.75,
        lora_modules=[("C:/local/a.safetensors", 0.0), ("D:/local/b.safetensors", 2.0)],
        gpu_memory_cap_percent=90,
    )
    assert request.lora_strength == pytest.approx(1.75)
    assert [strength for _, strength in request.lora_modules] == [0.0, 2.0]
    with pytest.raises(ValidationError):
        LtxWorkerRequest(
            request_id="bad-lora",
            weights_root="C:/local/weights",
            crops=_request_descriptor(raw, "crops.bin"),
            expected_output_shape=(1, 4, 4, 3),
            lora_modules=[("C:/local/a.safetensors", 2.01)],
        )


@pytest.mark.parametrize("allocation_fails", [False, True], ids=["shared-memory", "file-fallback"])
def test_ltx_host_uses_shared_memory_by_default_and_falls_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, allocation_fails: bool
) -> None:
    weights = tmp_path / "weights"
    version_dir = weights / "ltx-v1.2"
    shared_dir = weights / "shared" / "ltx-2.5-22b-distilled"
    version_dir.mkdir(parents=True)
    shared_dir.mkdir(parents=True)
    for path in (
        shared_dir / "ltx-transformer.safetensors",
        shared_dir / "ltx-vae.safetensors",
        shared_dir / "ltx-prompt.safetensors",
        version_dir / "ltx-v1.2-lora.safetensors",
    ):
        path.write_bytes(b"layout-only-test-placeholder")
    lora_a = tmp_path / "a.safetensors"
    lora_b = tmp_path / "b.safetensors"
    lora_a.write_bytes(b"adapter-a")
    lora_b.write_bytes(b"adapter-b")
    script = tmp_path / "echo_ipc.py"
    script.write_text(
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "req_path=Path(sys.argv[sys.argv.index('--request')+1]); req=json.loads(req_path.read_text()); work=req_path.parent\n"
        "desc=req['crops']; shared=req.get('crops_shared')\n"
        "if shared:\n"
        "    import multiprocessing.shared_memory as shm\n"
        "    from multiprocessing import resource_tracker\n"
        "    ring=shm.SharedMemory(name=shared['name'], create=False)\n"
        "    offset=shared['slot_index']*(8+shared['slot_capacity'])+8\n"
        "    raw=bytes(ring.buf[offset:offset+shared['byte_length']]); ring.close()\n"
        "    try: resource_tracker.unregister(ring._name, 'shared_memory')\n"
        "    except Exception: pass\n"
        "else: raw=(work/desc['file']).read_bytes()\n"
        "assert len(raw)==desc['byte_length']\n"
        "(work/req['output_file']).write_bytes(raw)\n"
        "(work/req['result_file']).write_text(json.dumps({'protocol_version':1,'request_id':req['request_id'],'ok':True,'error_code':None,'error_message':None,'output':{'file':req['output_file'],'shape':req['expected_output_shape'],'dtype':'uint8','color_order':req['output_color_order'],'byte_length':len(raw),'sha256':hashlib.sha256(raw).hexdigest()},'runtime':{'shared':bool(shared),'input_file_exists':(work/desc['file']).exists(),'lora_strength':req['lora_strength'],'lora_modules':req['lora_modules']}}))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ltx_worker_module, "DEFAULT_ENTRY_SCRIPT", script)
    if allocation_fails:
        class BrokenRing:
            def __init__(self, *_: object, **__: object) -> None:
                raise OSError("shared memory unavailable")

        monkeypatch.setattr(ltx_worker_module, "SharedFrameRing", BrokenRing)
    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=Path("F:/Nirmal/.venv/Scripts/python.exe"),
            weights_root=weights,
            cache_root=tmp_path / "cache",
            temp_root=tmp_path / "temp",
            entry_script=script,
        )
    )
    raw = bytes(range(48))
    result = client.restore(
        raw,
        crops_shape=(1, 4, 4, 3),
        crops_dtype="uint8",
        lora_strength=1.75,
        lora_modules=[(lora_a, 0.25), (lora_b, 2.0)],
    )
    assert result.data == raw
    assert result.runtime["shared"] is (not allocation_fails)
    assert result.runtime["input_file_exists"] is allocation_fails
    assert result.runtime["lora_strength"] == pytest.approx(1.75)
    assert [strength for _, strength in result.runtime["lora_modules"]] == [0.25, 2.0]
    assert list((tmp_path / "temp").iterdir()) == []


@pytest.mark.parametrize("backend", ["auto", "restormer_defocus", "restormer_motion"])
def test_blur_missing_checkpoint_runs_cuda_tensor_deconvolution(backend: str) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    image = np.zeros((64, 80, 3), dtype=np.uint8)
    image[:, :, 0] = np.tile(np.arange(80, dtype=np.uint8) * 3, (64, 1))
    image[:, :, 1] = np.tile(np.arange(64, dtype=np.uint8)[:, None] * 3, (1, 80))
    image[20:44, 30:50, 2] = 230
    client = BlurRestorerClient(BlurRestoreConfig(backend=backend, device="cuda"), model_path="Z:/missing/restormer.pth")
    try:
        output = client.restore_blur_crop(image)
        assert output.shape == image.shape and output.dtype == np.uint8
        assert client.active_backend.startswith("cuda_tensor_deconvolution:")
        assert np.isfinite(output).all() and not np.array_equal(output, image)
    finally:
        client.close()


@pytest.mark.parametrize("fidelity", [0.0, 0.7, 1.0])
def test_face_missing_weights_runs_cuda_fidelity_fallback(tmp_path: Path, fidelity: float) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    yy, xx = np.mgrid[:512, :512]
    image = np.stack(
        (
            (xx % 256).astype(np.uint8),
            (yy % 256).astype(np.uint8),
            ((xx * yy) % 256).astype(np.uint8),
        ),
        axis=2,
    )
    client = FaceRestorerClient(
        FaceRestoreConfig(backend="auto", device="cuda", fidelity_weight=fidelity),
        checkpoint_dir=tmp_path,
    )
    try:
        output = client.restore_aligned_face(image, fidelity_weight=fidelity)
        assert output.shape == image.shape and output.dtype == np.uint8
        assert client.backend == "cuda_tensor_bilateral_detail"
        assert np.isfinite(output).all()
        if fidelity == 1.0:
            assert np.array_equal(output, image)
        else:
            assert not np.array_equal(output, image)
    finally:
        client.close()


def test_multi_specialist_chains_gpu_float_tensors_without_uint8_conversion() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    class TensorStage:
        def __init__(self, delta: float) -> None:
            self.delta = delta

        def restore_tensor_batch(self, images: object, **_: object) -> object:
            assert isinstance(images, torch.Tensor)
            assert images.device.type == "cuda" and images.dtype == torch.float32
            assert bool((images >= 0.0).all()) and bool((images <= 1.0).all())
            return (images + self.delta).clamp(0.0, 1.0)

    regions = [FrameRegions(0, ()), FrameRegions(1, ())]
    initial = torch.full((2, 3, 8, 8), 0.2, dtype=torch.float32, device="cuda")
    first = _restore_batch(TensorStage(0.1), initial, regions, kind="face_mosaic", cancel_check=None)
    second = _restore_batch(TensorStage(0.2), first, regions, kind="localized_blur", cancel_check=None)
    chained = torch.stack(second)
    assert chained.device.type == "cuda" and chained.dtype == torch.float32
    assert torch.allclose(chained, torch.full_like(chained, 0.5))


def test_multi_specialist_config_honors_lora_fidelity_and_gpu_cap() -> None:
    config = MultiSpecialistConfig(
        lora_strength=0.0,
        lora_modules=(("C:/local/adapter.safetensors", 1.8),),
        face_fidelity=0.7,
        gpu_memory_cap_percent=90,
    )
    assert config.lora_strength == 0.0
    assert config.lora_modules[0][1] == pytest.approx(1.8)
    assert config.face_fidelity == pytest.approx(0.7)
    assert config.gpu_memory_cap_percent == 90


def test_kiyo_v4_local_weights_inference_rgb_cuda_when_present() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    checkpoint = Path("F:/kukkiri/models/v4/restorer.safetensors")
    if not checkpoint.is_file():
        pytest.skip("F:/kukkiri/models/v4/restorer.safetensors is not installed")
    client = KiyoV4WorkerClient(weights_path=checkpoint, device="cuda")
    # Distinct channel ramps catch an RGB/BGR reversal while the model still runs.
    image = np.zeros((1, 73, 91, 3), dtype=np.uint8)
    image[..., 0] = 210
    image[..., 1] = 90
    image[..., 2] = 20
    try:
        result = client.restore(
            image,
            input_color_order="RGB",
            output_color_order="RGB",
            strength=0.0,
            gpu_memory_cap_percent=90,
        )
        output = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
        assert output.shape == image.shape
        assert np.array_equal(output, image)
        assert result.runtime["device"] == "cuda"
        assert result.runtime["precision"] == "float16"
        assert result.runtime["checkpoint_bytes"] == checkpoint.stat().st_size
    finally:
        client.release()
