from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from nirmal.engines.blur_restorer import (
    BlurRestoreConfig,
    BlurRestorerClient,
    _accumulate_weighted_tile,
    _box_blur_rgb,
    _composite_restored_crop,
    _cosine_axis_weights,
    _edge_preserving_detail,
    _lock_smooth_color,
    _motion_gated_temporal_blend,
    _pad_to_multiple_of_8,
    _resolve_checkpoint,
    _should_use_heavy_blur_multiscale,
    _tile_starts,
    _unpad_from_multiple_of_8,
)


def _gaussian_blur_rgb(image: np.ndarray, sigma: float) -> np.ndarray:
    radius = int(np.ceil(sigma * 3.0))
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(coordinates**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    result = image.astype(np.float64)
    for axis in (1, 0):
        pad_width = [(0, 0), (0, 0), (0, 0)]
        pad_width[axis] = (radius, radius)
        padded = np.pad(result, pad_width, mode="reflect")
        filtered = np.empty_like(result)
        if axis == 1:
            for y in range(result.shape[0]):
                for channel in range(3):
                    filtered[y, :, channel] = np.convolve(
                        padded[y, :, channel], kernel, mode="valid"
                    )
        else:
            for x in range(result.shape[1]):
                for channel in range(3):
                    filtered[:, x, channel] = np.convolve(
                        padded[:, x, channel], kernel, mode="valid"
                    )
        result = filtered
    return np.rint(np.clip(result, 0, 255)).astype(np.uint8)


def _synthetic_detail_image(size: int = 192) -> np.ndarray:
    yy, xx = np.indices((size, size))
    large_shapes = ((xx // 28 + yy // 36) % 2).astype(np.float32)
    fine_pattern = 20.0 * np.sin(xx * 0.23) + 12.0 * np.cos(yy * 0.19)
    base = 35.0 + large_shapes * 150.0 + fine_pattern
    rgb = np.stack((base, base * 0.87 + 13.0, base * 0.72 + 25.0), axis=2)
    rgb[:, size // 3 : size // 3 + 20] = (215, 105, 65)
    rgb[size // 2 : size // 2 + 18, :] = (55, 185, 210)
    return np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)


def _laplacian_variance(image: np.ndarray) -> float:
    rgb = image.astype(np.float32)
    gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    laplacian = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(laplacian.var())


def _psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    error = np.mean((reference.astype(np.float32) - candidate.astype(np.float32)) ** 2)
    return float("inf") if error == 0.0 else float(10.0 * np.log10(255.0**2 / error))


def _directional_smudge(image: np.ndarray, length: int = 31) -> np.ndarray:
    source = image.astype(np.float32)
    kernel = np.ones(length, dtype=np.float32) / float(length)
    blurred = np.empty_like(source)
    radius = length // 2
    padded = np.pad(source, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
    for y in range(source.shape[0]):
        for channel in range(3):
            blurred[y, :, channel] = np.convolve(padded[y, :, channel], kernel, mode="valid")
    return np.rint(np.clip(blurred, 0.0, 255.0)).astype(np.uint8)


def test_config_caps_passes_and_clamps_detail_and_temporal_gain() -> None:
    config = BlurRestoreConfig(passes=9, detail_enhance_strength=1.5, temporal_blend_alpha=-0.4)
    assert config.passes == 2
    assert config.detail_enhance_strength == 0.6
    assert config.temporal_blend_alpha == 0.0
    assert BlurRestoreConfig().backend == "auto"
    assert BlurRestoreConfig().device == "cuda"
    assert BlurRestoreConfig().tile_batch_size == 4


def test_tiled_cosine_blending_reconstructs_identity_without_seams() -> None:
    height, width = 73, 89
    yy, xx = np.indices((height, width))
    source = np.stack((xx, yy, (xx * 3 + yy * 5) % 251), axis=2).astype(np.float32)
    tile_size = 32
    overlap = 8
    y_starts = _tile_starts(height, tile_size, overlap)
    x_starts = _tile_starts(width, tile_size, overlap)
    accumulation = np.zeros_like(source, dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    for y_index, top in enumerate(y_starts):
        y_weights = _cosine_axis_weights(top, tile_size, y_starts, y_index)
        for x_index, left in enumerate(x_starts):
            x_weights = _cosine_axis_weights(left, tile_size, x_starts, x_index)
            tile = source[top : top + tile_size, left : left + tile_size]
            _accumulate_weighted_tile(
                accumulation,
                weight_sum,
                tile,
                top,
                left,
                y_weights,
                x_weights,
            )
    blended = accumulation / weight_sum[..., None]
    np.testing.assert_allclose(blended, source, rtol=0.0, atol=5e-5)
    assert np.all(weight_sum > 0.0)


@pytest.mark.parametrize("shape", [(37, 53), (8, 16), (1, 5)])
def test_input_padding_is_multiple_of_eight_and_unpads_exactly(shape: tuple[int, int]) -> None:
    height, width = shape
    source = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
    padded, original_hw = _pad_to_multiple_of_8(source)
    assert padded.shape[0] % 8 == 0
    assert padded.shape[1] % 8 == 0
    assert original_hw == shape
    np.testing.assert_array_equal(_unpad_from_multiple_of_8(padded, original_hw), source)


def test_feathered_composite_preserves_every_pixel_outside_mask_exactly() -> None:
    rng = np.random.default_rng(301)
    frame = rng.integers(0, 256, (72, 96, 3), dtype=np.uint8)
    crop_origin = (12, 10)
    restored = np.full((52, 72, 3), 210, dtype=np.uint8)
    box = (30, 26, 62, 47)
    output, mask = _composite_restored_crop(frame, restored, crop_origin, box, feather_px=8)
    np.testing.assert_array_equal(output[mask == 0.0], frame[mask == 0.0])
    assert np.any(mask == 1.0)
    profile = mask[36]
    transition = profile[22:31]
    assert np.all(np.diff(transition) >= 0.0)
    assert profile[30] == 1.0
    assert profile[70] == 0.0


def test_smooth_color_lock_restores_local_color_and_channel_average() -> None:
    yy, xx = np.indices((64, 80))
    reference = np.stack(
        (80 + xx * 0.55, 55 + yy * 0.65, 110 + (xx + yy) * 0.25), axis=2
    ).astype(np.float32)
    shifted = np.clip(reference + np.asarray([24.0, -18.0, 33.0]), 0.0, 255.0)
    locked = _lock_smooth_color(reference, shifted)
    np.testing.assert_allclose(locked.mean((0, 1)), reference.mean((0, 1)), atol=0.2, rtol=0.0)
    assert np.mean(np.abs(_box_blur_rgb(locked, 4) - _box_blur_rgb(reference, 4))) < 1.0


def test_cuda_postprocessing_matches_cpu_color_composite_and_temporal() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA post-processing parity requires a CUDA device")

    rng = np.random.default_rng(4501)
    reference = rng.integers(12, 240, (72, 88, 3), dtype=np.uint8).astype(np.float32)
    restored = np.clip(reference + rng.normal(0.0, 18.0, reference.shape), 0.0, 255.0).astype(
        np.float32
    )
    color_cpu = _lock_smooth_color(reference, restored, device="cpu")
    color_cuda = _lock_smooth_color(reference, restored, device="cuda")
    assert np.max(np.abs(color_cpu - color_cuda)) <= 1.0
    np.testing.assert_allclose(color_cpu.mean((0, 1)), color_cuda.mean((0, 1)), atol=0.1, rtol=0.0)

    frame = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    crop_origin = (18, 12)
    restored_crop = rng.integers(0, 256, (88, 120, 3), dtype=np.uint8)
    composite_cpu, mask_cpu = _composite_restored_crop(
        frame, restored_crop, crop_origin, (44, 38, 116, 92), 12, device="cpu"
    )
    composite_cuda, mask_cuda = _composite_restored_crop(
        frame, restored_crop, crop_origin, (44, 38, 116, 92), 12, device="cuda"
    )
    np.testing.assert_array_equal(mask_cpu, mask_cuda)
    assert np.max(np.abs(composite_cpu.astype(np.int16) - composite_cuda.astype(np.int16))) <= 1

    previous_source = rng.integers(0, 256, frame.shape, dtype=np.uint8)
    previous_output = rng.integers(0, 256, frame.shape, dtype=np.uint8)
    output_cpu = _motion_gated_temporal_blend(
        frame, previous_source, previous_output, mask_cpu, 0.25, device="cpu"
    )
    output_cuda = _motion_gated_temporal_blend(
        frame, previous_source, previous_output, mask_cpu, 0.25, device="cuda"
    )
    assert np.max(np.abs(output_cpu.astype(np.int16) - output_cuda.astype(np.int16))) <= 1


def test_heavy_blur_detector_activates_from_sigma_13_and_18_but_not_sigma_8() -> None:
    sharp = _synthetic_detail_image(320)
    for sigma, expected in ((8.0, False), (13.0, True), (18.0, True)):
        blurred = _gaussian_blur_rgb(sharp, sigma)
        assert _should_use_heavy_blur_multiscale(blurred) is expected, f"sigma={sigma:g}"
    assert not _should_use_heavy_blur_multiscale(_gaussian_blur_rgb(_synthetic_detail_image(192), 18.0))


@pytest.fixture(scope="module")
def local_restorer() -> Sequence[BlurRestorerClient]:
    try:
        checkpoint = _resolve_checkpoint("restormer_defocus")
    except FileNotFoundError:
        pytest.skip("single_image_defocus_deblurring.pth is not installed locally")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    client = BlurRestorerClient(
        BlurRestoreConfig(
            backend="auto",
            passes=1,
            detail_enhance_strength=0.35,
            tile_size=128,
            tile_overlap=24,
            context_margin_px=16,
            feather_px=8,
            temporal_blend_alpha=0.25,
            device=device,
        ),
        model_path=checkpoint,
    )
    yield (client,)
    client.close()


def test_real_local_restormer_checkpoint_smoke(local_restorer: Sequence[BlurRestorerClient]) -> None:
    client = local_restorer[0]
    assert client.model_path.name == "single_image_defocus_deblurring.pth"
    source = _synthetic_detail_image(96)
    restored = client.restore_blur_crop(source)
    assert restored.shape == source.shape
    assert restored.dtype == np.uint8
    assert np.isfinite(restored).all()


def test_real_local_restormer_cpu_smoke(local_restorer: Sequence[BlurRestorerClient]) -> None:
    checkpoint = local_restorer[0].model_path
    client = BlurRestorerClient(
        BlurRestoreConfig(
            backend="restormer_defocus",
            passes=1,
            detail_enhance_strength=0.0,
            tile_size=64,
            tile_overlap=8,
            device="cpu",
        ),
        model_path=checkpoint,
    )
    try:
        source = _synthetic_detail_image(40)
        restored = client.restore_blur_crop(source)
        assert restored.shape == source.shape
        assert restored.dtype == np.uint8
        assert np.isfinite(restored).all()
    finally:
        client.close()


@pytest.mark.parametrize("sigma", [8.0, 13.0, 18.0])
def test_real_restormer_gains_sharpness_on_gaussian_blur(
    local_restorer: Sequence[BlurRestorerClient], sigma: float
) -> None:
    client = local_restorer[0]
    sharp = _synthetic_detail_image(320)
    blurred = _gaussian_blur_rgb(sharp, sigma)
    original_config = client.config
    try:
        client.config = replace(
            original_config,
            backend="restormer_defocus",
            tile_size=384,
            tile_overlap=32,
            tile_batch_size=4,
            heavy_blur_multiscale=True,
        )
        restored = client.restore_blur_crop(blurred)
    finally:
        client.config = original_config
    source_sharpness = _laplacian_variance(blurred)
    restored_sharpness = _laplacian_variance(restored)
    assert restored_sharpness > source_sharpness * 1.05, (
        f"sigma={sigma:g}: Laplacian variance {source_sharpness:.3f} -> {restored_sharpness:.3f}"
    )
    assert _psnr(sharp, restored) > _psnr(sharp, blurred), f"sigma={sigma:g} PSNR did not improve"


def test_real_batched_tile_inference_matches_single_tile_batches(
    local_restorer: Sequence[BlurRestorerClient],
) -> None:
    client = local_restorer[0]
    sharp = _synthetic_detail_image(192)
    blurred = _gaussian_blur_rgb(sharp, 8.0)
    original_config = client.config
    try:
        client.config = replace(original_config, tile_batch_size=1)
        single = client.restore_blur_crop(blurred)
        client.config = replace(original_config, tile_batch_size=4)
        batched = client.restore_blur_crop(blurred)
    finally:
        client.config = original_config

    assert batched.shape == single.shape == blurred.shape
    assert np.isfinite(batched).all()
    assert _psnr(single, batched) > 50.0


def test_real_sigma_18_multiscale_restoration_improves_psnr_and_sharpness_without_added_ringing(
    local_restorer: Sequence[BlurRestorerClient],
) -> None:
    client = local_restorer[0]
    sharp = _synthetic_detail_image(320)
    blurred = _gaussian_blur_rgb(sharp, 18.0)
    original_config = client.config
    try:
        client.config = replace(original_config, tile_size=384, tile_overlap=32, tile_batch_size=4)
        restored = client.restore_blur_crop(blurred)
    finally:
        client.config = original_config

    assert restored.shape == sharp.shape
    assert _psnr(sharp, restored) > _psnr(sharp, blurred)
    assert _laplacian_variance(restored) > _laplacian_variance(blurred) * 1.2
    detail_lift = _edge_preserving_detail(restored.astype(np.float32), 0.35)
    padded = np.pad(restored.astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="edge")
    local_min = restored.astype(np.float32).copy()
    local_max = restored.astype(np.float32).copy()
    for dy in range(3):
        for dx in range(3):
            neighbor = padded[dy : dy + restored.shape[0], dx : dx + restored.shape[1]]
            local_min = np.minimum(local_min, neighbor)
            local_max = np.maximum(local_max, neighbor)
    assert np.all(detail_lift >= local_min - 1e-5)
    assert np.all(detail_lift <= local_max + 1e-5)
    assert _laplacian_variance(detail_lift) >= _laplacian_variance(restored) * 0.95


def test_auto_routes_directional_smudge_to_local_motion_checkpoint(
    local_restorer: Sequence[BlurRestorerClient],
) -> None:
    client = local_restorer[0]
    try:
        motion_checkpoint = _resolve_checkpoint("restormer_motion")
    except FileNotFoundError:
        pytest.skip("motion_deblurring.pth is not installed locally")
    smudged = _directional_smudge(_synthetic_detail_image(160))
    restored = client.restore_blur_crop(smudged)
    assert restored.shape == smudged.shape
    assert client.model_path == motion_checkpoint


def test_real_sequence_keeps_unmasked_pixels_bit_exact(
    local_restorer: Sequence[BlurRestorerClient],
) -> None:
    client = local_restorer[0]
    source = _synthetic_detail_image(96)
    blurred = source.copy()
    blurred[24:68, 28:72] = _gaussian_blur_rgb(blurred[24:68, 28:72], 8.0)
    output = client.restore_blur_sequence([blurred], [(28, 24, 72, 68)])[0]
    _, mask = _composite_restored_crop(
        blurred,
        output[8:84, 12:88],
        (12, 8),
        (28, 24, 72, 68),
        feather_px=client.config.feather_px,
    )
    np.testing.assert_array_equal(output[mask == 0.0], blurred[mask == 0.0])
