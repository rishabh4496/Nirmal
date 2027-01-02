from __future__ import annotations

import importlib
import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from nirmal.scanner.multi_pattern import (
    MultiPatternScanner,
    YuNetFaceRouter,
    detect_localized_blur,
    detect_mosaic_blocks,
)
from nirmal.scanner.types import Box


def _gpu_kernels():
    module_name = "nirmal.scanner.gpu_kernels"
    assert importlib.util.find_spec(module_name) is not None, "GPU scanner kernels are missing"
    return importlib.import_module(module_name)


def _texture(height: int, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fine = rng.normal(0.0, 25.0, (height, width, 1))
    coarse = gaussian_filter(rng.normal(0.0, 42.0, (height, width, 3)), sigma=(4.0, 4.0, 0.0))
    return np.asarray(np.clip(128.0 + fine + coarse, 0, 255), dtype=np.uint8)


def _lattice_texture(height: int, width: int, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:height, :width]
    image = np.empty((height, width, 3), dtype=np.float32)
    for channel, phase in enumerate((0.1, 1.2, 2.4)):
        image[..., channel] = (
            125.0
            + 62.0 * np.sin(xx / 24.0 + phase)
            + 55.0 * np.cos(yy / 17.0 + phase)
            + 21.0 * np.sin((xx + yy) / 9.0 + phase)
            + rng.normal(0.0, 12.0, (height, width))
        )
    return np.asarray(np.clip(image, 0, 255), dtype=np.uint8)


def _pixelate_region(image: np.ndarray, box: tuple[int, int, int, int], block_w: int, block_h: int) -> np.ndarray:
    output = image.copy()
    x0, y0, x1, y1 = box
    crop = output[y0:y1, x0:x1]
    small_h = max(1, round(crop.shape[0] / block_h))
    small_w = max(1, round(crop.shape[1] / block_w))
    ys = np.minimum(np.arange(crop.shape[0]) * small_h // crop.shape[0], small_h - 1)
    xs = np.minimum(np.arange(crop.shape[1]) * small_w // crop.shape[1], small_w - 1)
    reduced = np.empty((small_h, small_w, 3), dtype=np.float32)
    for row in range(small_h):
        for col in range(small_w):
            reduced[row, col] = crop[(ys == row)[:, None] & (xs == col)[None, :]].mean(axis=0)
    output[y0:y1, x0:x1] = np.asarray(reduced[ys[:, None], xs[None, :]], dtype=np.uint8)
    return output


def _iou(left: Box, right: Box) -> float:
    x0, y0 = max(left.x0, right.x0), max(left.y0, right.y0)
    x1, y1 = min(left.x1, right.x1), min(left.y1, right.y1)
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = left.area + right.area - intersection
    return intersection / union if union else 0.0


def _assert_candidate_parity(reference, accelerated) -> None:
    assert reference
    assert accelerated
    assert max(_iou(left.box, right.box) for left in reference for right in accelerated) >= 0.85


@pytest.mark.skipif(not importlib.util.find_spec("torch"), reason="PyTorch is not installed")
def test_cuda_mosaic_parity_for_rectangular_and_fine_grids() -> None:
    gpu = _gpu_kernels()
    if not gpu.gpu_scanner_available():
        pytest.skip("CUDA scanner is unavailable")

    for target, block_w, block_h in (
        ((96, 72, 195, 129), 33, 19),
        ((80, 80, 208, 208), 8, 8),
    ):
        image = _pixelate_region(_lattice_texture(256, 320), target, block_w, block_h)
        reference = detect_mosaic_blocks(image, min_area_percent=0.25)
        accelerated = gpu.detect_mosaic_blocks_gpu(image, min_area_percent=0.25)
        _assert_candidate_parity(reference, accelerated)


def test_cuda_localized_blur_parity_for_sigma_18() -> None:
    gpu = _gpu_kernels()
    if not gpu.gpu_scanner_available():
        pytest.skip("CUDA scanner is unavailable")
    image = _texture(384, 512, seed=97)
    target = (160, 104, 352, 280)
    image[target[1]:target[3], target[0]:target[2]] = np.asarray(
        gaussian_filter(image[target[1]:target[3], target[0]:target[2]].astype(np.float32), sigma=(18, 18, 0)),
        dtype=np.uint8,
    )

    _assert_candidate_parity(
        detect_localized_blur(image, min_area_percent=1.0),
        gpu.detect_localized_blur_gpu(image, min_area_percent=1.0),
    )


@pytest.mark.parametrize("kernel_size", (3, 9))
def test_cuda_binary_morphology_matches_scipy_at_image_borders(kernel_size: int) -> None:
    import torch
    from scipy import ndimage

    gpu = _gpu_kernels()
    if not gpu.gpu_scanner_available():
        pytest.skip("CUDA scanner is unavailable")
    mask = np.zeros((31, 37), dtype=bool)
    mask[0:9, 0:12] = True
    mask[7:25, 13:29] = True
    mask[12:16, 17:21] = False
    mask[-5:, -7:] = True
    structure = np.ones((kernel_size, kernel_size), dtype=bool)
    tensor = torch.as_tensor(mask, device="cuda")

    for operation, scipy_operation in (
        ("dilation", ndimage.binary_dilation),
        ("erosion", ndimage.binary_erosion),
        ("opening", ndimage.binary_opening),
        ("closing", ndimage.binary_closing),
    ):
        accelerated = getattr(gpu, f"_binary_{operation}_gpu")(torch, tensor, kernel_size)
        expected = scipy_operation(mask, structure=structure)
        np.testing.assert_array_equal(accelerated.cpu().numpy(), expected)


def test_cuda_subject_torso_blur_matches_cpu_candidate() -> None:
    gpu = _gpu_kernels()
    if not gpu.gpu_scanner_available():
        pytest.skip("CUDA scanner is unavailable")
    from nirmal.scanner.multi_pattern import detect_subject_torso_blur

    image = _texture(512, 512, seed=123)
    face = Box(200.0, 40.0, 312.0, 152.0)
    target = (185, 165, 325, 360)
    image[target[1]:target[3], target[0]:target[2]] = np.asarray(
        gaussian_filter(image[target[1]:target[3], target[0]:target[2]].astype(np.float32), sigma=(14, 14, 0)),
        dtype=np.uint8,
    )

    reference = detect_subject_torso_blur(image, [face])
    accelerated = gpu.detect_subject_torso_blur_gpu(image, [face])

    assert reference
    assert accelerated
    assert max(_iou(left.box, right.box) for left in reference for right in accelerated) >= 0.82


def test_cuda_scanner_routes_torso_blur_through_gpu_detector(monkeypatch) -> None:
    gpu = _gpu_kernels()
    if not gpu.gpu_scanner_available():
        pytest.skip("CUDA scanner is unavailable")
    from nirmal.scanner import multi_pattern as mp

    face = Box(200, 40, 312, 152)
    torso = mp.BlurCandidate(Box(185, 165, 325, 360), 0.8)
    image = _texture(512, 512, seed=123)
    calls = []

    class Detector:
        def detect(self, frame_index, image_rgb, *, threshold):
            return (mp.Detection(frame_index, "face_mosaic", 0.9, face),)

    class FaceRouter:
        def detect_faces(self, image_rgb, *, candidate_boxes=()):
            return (face,)

    monkeypatch.setattr(gpu, "detect_mosaic_blocks_gpu", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(gpu, "detect_localized_blur_gpu", lambda *_args, **_kwargs: [])

    def detect_torso(*args, **kwargs):
        calls.append((args, kwargs))
        return [torso]

    monkeypatch.setattr(gpu, "detect_subject_torso_blur_gpu", detect_torso)
    scanner = MultiPatternScanner(Detector(), face_router=FaceRouter(), use_gpu=True)  # type: ignore[arg-type]

    detections = scanner.detect(0, image)

    assert len(calls) == 1
    assert any(item.kind == "localized_blur" and _iou(item.box, torso.box) >= 0.95 for item in detections)


def test_cuda_clean_frame_has_no_mosaic_or_blur_false_positives() -> None:
    gpu = _gpu_kernels()
    if not gpu.gpu_scanner_available():
        pytest.skip("CUDA scanner is unavailable")
    image = _texture(384, 512, seed=71)

    assert detect_mosaic_blocks(image) == []
    assert detect_localized_blur(image) == []
    assert gpu.detect_mosaic_blocks_gpu(image) == []
    assert gpu.detect_localized_blur_gpu(image) == []


def test_cuda_pattern_kernels_are_dramatically_faster_at_720p(capsys) -> None:
    import torch

    gpu = _gpu_kernels()
    if not gpu.gpu_scanner_available():
        pytest.skip("CUDA scanner is unavailable")
    image = _pixelate_region(_lattice_texture(720, 1280, seed=19), (420, 180, 816, 408), 33, 19)

    start = time.perf_counter()
    detect_mosaic_blocks(image, min_area_percent=0.25)
    detect_localized_blur(image, min_area_percent=1.0)
    cpu_ms = (time.perf_counter() - start) * 1000.0
    gpu.detect_mosaic_blocks_gpu(image, min_area_percent=0.25)
    gpu.detect_localized_blur_gpu(image, min_area_percent=1.0)
    torch.cuda.synchronize()
    timings = []
    for _ in range(2):
        start = time.perf_counter()
        gpu.detect_mosaic_blocks_gpu(image, min_area_percent=0.25)
        gpu.detect_localized_blur_gpu(image, min_area_percent=1.0)
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000.0)
    gpu_ms = min(timings)
    print(f"720p detector CPU={cpu_ms:.2f} ms/frame GPU={gpu_ms:.2f} ms/frame speedup={cpu_ms / gpu_ms:.1f}x")
    assert cpu_ms / gpu_ms >= 4.0


def test_cuda_scanner_memory_delta_stays_below_600_mb() -> None:
    import torch

    gpu = _gpu_kernels()
    if not gpu.gpu_scanner_available():
        pytest.skip("CUDA scanner is unavailable")
    image = _pixelate_region(_lattice_texture(720, 1280, seed=19), (420, 180, 816, 408), 33, 19)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    gpu.detect_mosaic_blocks_gpu(image, min_area_percent=0.25)
    gpu.detect_localized_blur_gpu(image, min_area_percent=1.0)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - baseline
    assert peak_delta < 600 * 1024 * 1024
    assert peak_delta < 400 * 1024 * 1024
    del gpu
    torch.cuda.empty_cache()


def test_yunet_prefers_cuda_execution_provider_when_available() -> None:
    ort = pytest.importorskip("onnxruntime")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDAExecutionProvider unavailable")

    model = Path(r"F:\Nirmal\nirmal-core\models\restoration\specialists\face_detection_yunet_2023mar.onnx")
    router = YuNetFaceRouter(model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert router.available
    assert router._session.get_providers()[0] == "CUDAExecutionProvider"
    assert "CUDAExecutionProvider" in ort.get_available_providers()


def test_yunet_retries_real_session_with_cpu_after_cuda_initialization_failure(monkeypatch) -> None:
    ort = pytest.importorskip("onnxruntime")

    model = Path(r"F:\Nirmal\nirmal-core\models\restoration\specialists\face_detection_yunet_2023mar.onnx")
    real_session = ort.InferenceSession
    requested = []

    def session_with_cuda_failure(path, providers):
        requested.append(tuple(providers))
        if providers[0] == "CUDAExecutionProvider":
            raise RuntimeError("injected CUDA provider initialization failure")
        return real_session(path, providers=["CPUExecutionProvider"])

    monkeypatch.setattr(ort, "InferenceSession", session_with_cuda_failure)
    router = YuNetFaceRouter(model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

    assert requested == [("CUDAExecutionProvider", "CPUExecutionProvider"), ("CPUExecutionProvider",)]
    assert router.available
    assert router._session.get_providers() == ["CPUExecutionProvider"]


def test_yunet_can_be_forced_to_cpu_provider() -> None:
    pytest.importorskip("onnxruntime")
    model = Path(r"F:\Nirmal\nirmal-core\models\restoration\specialists\face_detection_yunet_2023mar.onnx")
    router = YuNetFaceRouter(model, providers=["CPUExecutionProvider"])

    assert router.available
    assert router.providers == ("CPUExecutionProvider",)


def test_scan_video_cuda_hwaccel_keeps_software_fallback_and_frame_count(tmp_path, monkeypatch) -> None:
    import av

    source = tmp_path / "hwaccel-fallback.mp4"
    with av.open(str(source), mode="w") as output:
        stream = output.add_stream("mpeg4", rate=24)
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        for value in (32, 80, 128, 176):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), value, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)

    scanner = MultiPatternScanner(use_gpu=False)
    monkeypatch.setattr(scanner, "detect", lambda *_args, **_kwargs: ())
    result = scanner.scan_video(source, use_hwaccel=True)

    assert result.frame_count == 4
    assert result.regions == {}


def test_multi_pattern_scanner_auto_selects_cuda_or_can_force_cpu() -> None:
    gpu = _gpu_kernels()
    assert MultiPatternScanner(use_gpu=False).use_gpu is False
    assert MultiPatternScanner(use_gpu=True).use_gpu is gpu.gpu_scanner_available()
    assert MultiPatternScanner().use_gpu is gpu.gpu_scanner_available()


def test_gpu_required_scanner_rejects_missing_cuda(monkeypatch) -> None:
    gpu = _gpu_kernels()
    monkeypatch.setattr(gpu, "gpu_scanner_available", lambda: False)

    with pytest.raises(RuntimeError, match="GPU scanning was required"):
        MultiPatternScanner(require_gpu=True)


def test_gpu_required_scanner_does_not_fall_back_after_kernel_failure(monkeypatch) -> None:
    gpu = _gpu_kernels()
    from nirmal.scanner import multi_pattern as mp

    monkeypatch.setattr(gpu, "gpu_scanner_available", lambda: True)

    def fail_gpu_kernel(*_args, **_kwargs):
        raise RuntimeError("synthetic CUDA kernel failure")

    def fail_if_cpu_called(*_args, **_kwargs):
        pytest.fail("strict Turbo scanner called the CPU mosaic detector")

    class FaceRouter:
        def detect_faces(self, _image, *, candidate_boxes=()):
            return ()

    monkeypatch.setattr(gpu, "detect_mosaic_blocks_gpu", fail_gpu_kernel)
    monkeypatch.setattr(mp, "detect_mosaic_blocks", fail_if_cpu_called)
    scanner = MultiPatternScanner(
        face_router=FaceRouter(), use_gpu=True, require_gpu=True
    )  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        scanner.detect(0, _texture(96, 128, seed=88))


def test_strict_gpu_local_refinement_does_not_fall_back(monkeypatch) -> None:
    gpu = _gpu_kernels()
    from nirmal.scanner import multi_pattern as mp

    monkeypatch.setattr(
        gpu,
        "detect_mosaic_blocks_gpu",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("CUDA failed")),
    )
    monkeypatch.setattr(
        mp,
        "detect_mosaic_blocks",
        lambda *_args, **_kwargs: pytest.fail("strict local refinement used CPU detection"),
    )

    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        mp._expand_box_to_local_mosaic_edges(
            np.full((120, 120, 3), 128, dtype=np.uint8),
            Box(30, 30, 90, 90),
            use_gpu=True,
            require_gpu=True,
        )


def test_strict_cuda_yunet_does_not_use_cpu_geometry_after_runtime_error() -> None:
    router = object.__new__(YuNetFaceRouter)
    router.require_cuda = True
    router._input_name = "input"
    router._session = SimpleNamespace(
        run=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("CUDA EP failed")),
        get_outputs=lambda: (),
    )
    router._input_tensor = lambda _image: (np.zeros((1, 3, 640, 640), dtype=np.float32), 1.0, 1.0)  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="CPU geometry fallback is disabled"):
        router.detect_faces(np.full((100, 100, 3), 120, dtype=np.uint8))
