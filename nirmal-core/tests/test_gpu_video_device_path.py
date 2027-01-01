from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from nirmal.scanner.frequency import assess_prior_demosaic
from nirmal.scanner.probe import MediaProbeError
from nirmal.scanner.scan import _large_global_change, _thumbnail_rgb
from nirmal.scanner.scan import iter_pyav_rgb_frames
from nirmal.scanner.types import Box


def test_turbo_device_decoder_yields_cuda_rgb_without_host_frames(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("PyNvVideoCodec")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is not available")

    source = tmp_path / "cuda-source.mp4"
    generated = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x480:rate=8",
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert generated.returncode == 0, generated.stderr

    frames = list(iter_pyav_rgb_frames(source, 0, require_cuda_decode=True, cuda_device_index=0))

    assert len(frames) == 4
    for frame_index, image in frames:
        assert isinstance(frame_index, int)
        assert torch.is_tensor(image)
        assert image.device.type == "cuda"
        assert image.dtype == torch.uint8
        assert tuple(image.shape) == (480, 640, 3)


def test_turbo_device_decoder_rejects_unavailable_selected_gpu(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("PyNvVideoCodec")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is not available")

    source = tmp_path / "unopened-selected-gpu.mp4"
    source.write_bytes(b"the device guard runs before decode")
    with pytest.raises(MediaProbeError, match="unavailable CUDA device index"):
        tuple(iter_pyav_rgb_frames(source, 0, require_cuda_decode=True, cuda_device_index=999))


def test_turbo_scanner_hard_cut_and_prior_demosaic_metrics_keep_pixels_on_cuda() -> None:
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is not available")

    random = np.random.default_rng(44)
    sharp = random.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    blurred = sharp.copy()
    patch = blurred[80:176, 80:176].astype(np.float32)
    for _ in range(8):
        padded = np.pad(patch, ((1, 1), (1, 1), (0, 0)), mode="edge")
        patch = (
            padded[1:-1, 1:-1]
            + padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
        ) / 5.0
    blurred[80:176, 80:176] = np.clip(patch, 0, 255).astype(np.uint8)
    cuda_image = torch.as_tensor(blurred, device="cuda")
    thumb = _thumbnail_rgb(cuda_image)

    assert thumb.device.type == "cuda"
    sharp_thumb = _thumbnail_rgb(torch.as_tensor(sharp, device="cuda"))
    assert _large_global_change(thumb, sharp_thumb, 0.01)
    deferred_cut = _large_global_change(thumb, sharp_thumb, 0.01, defer_cuda_sync=True)
    assert torch.is_tensor(deferred_cut) and deferred_cut.device.type == "cuda"
    assert bool(deferred_cut.item())
    evidence = assess_prior_demosaic(cuda_image, Box(80, 80, 176, 176))
    cpu_evidence = assess_prior_demosaic(blurred, Box(80, 80, 176, 176))
    assert evidence is not None
    assert cpu_evidence is not None
    assert evidence.laplacian_ratio == pytest.approx(cpu_evidence.laplacian_ratio, abs=0.02)
    assert evidence.high_frequency_ratio == pytest.approx(cpu_evidence.high_frequency_ratio, abs=0.02)

