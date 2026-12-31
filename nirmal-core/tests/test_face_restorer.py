from __future__ import annotations

import os
import time
from pathlib import Path
from threading import RLock

import numpy as np
import pytest

from nirmal.engines.face_restorer import (
    FaceRestoreConfig,
    FaceRestorerClient,
)


def _client_with_model(config: FaceRestoreConfig, model: object) -> FaceRestorerClient:
    torch = pytest.importorskip("torch")
    client = object.__new__(FaceRestorerClient)
    client.config = config
    client._torch = torch
    client._descriptor = None
    client._model = model
    client._model_kwargs = {}
    client._backend = "codeformer"
    client._checkpoint = None
    client._closed = False
    client._lock = RLock()
    client._checkpoint_dir = None
    return client


class _IdentityModel:
    def __init__(self) -> None:
        self.last_input: object | None = None
        self.kwargs: list[dict[str, float]] = []

    def __call__(self, image: object, **kwargs: float) -> object:
        self.last_input = image.detach().clone()
        self.kwargs.append(dict(kwargs))
        return image


class _AlternatingModel:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, image: object, **kwargs: float) -> object:
        torch = pytest.importorskip("torch")
        out = torch.empty_like(image)
        for index in range(int(image.shape[0])):
            out[index].fill_(0.8 if (self.calls + index) % 2 == 0 else 0.2)
        self.calls += int(image.shape[0])
        return out


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"weight": 0.63}, {"weight": 0.63}),
        ({"w": 0.63}, {"w": 0.63}),
        ({}, {}),
    ],
)
def test_codeformer_fidelity_argument_is_detected_by_signature(
    kwargs: dict[str, float], expected: dict[str, float]
) -> None:
    class Model:
        def forward(self, image: object, **kwargs: float) -> object:
            return image

    class WeightModel:
        def forward(self, image: object, weight: float = 0.5) -> object:
            return image

    class WModel:
        def forward(self, image: object, w: float = 0.5) -> object:
            return image

    model: object
    if "weight" in kwargs:
        model = WeightModel()
        actual = FaceRestorerClient._fidelity_kwargs(model, "codeformer", kwargs["weight"])
    elif "w" in kwargs:
        model = WModel()
        actual = FaceRestorerClient._fidelity_kwargs(model, "codeformer", kwargs["w"])
    else:
        model = Model()
        actual = FaceRestorerClient._fidelity_kwargs(model, "gfpgan", 0.63)
    assert actual == expected


def test_config_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="fidelity_weight"):
        FaceRestoreConfig(fidelity_weight=1.1)
    with pytest.raises(ValueError, match="context_expand"):
        FaceRestoreConfig(context_expand=0.9)
    with pytest.raises(ValueError, match="temporal_blend_alpha"):
        FaceRestoreConfig(temporal_blend_alpha=-0.1)


def test_context_crop_is_square_centered_and_pads_at_frame_edges() -> None:
    frame = np.arange(80 * 100 * 3, dtype=np.uint8).reshape(80, 100, 3)
    bounds = FaceRestorerClient._expand_box_to_square((40, 20, 60, 50), frame.shape, 1.65)
    assert bounds == (25, 10, 75, 60)
    assert bounds[2] - bounds[0] == bounds[3] - bounds[1]

    edge_bounds = FaceRestorerClient._expand_box_to_square((0, 0, 10, 10), frame.shape, 1.65)
    assert edge_bounds[0] < 0 and edge_bounds[1] < 0
    padded = FaceRestorerClient._extract_square_crop(frame, edge_bounds)
    assert padded.shape == (17, 17, 3)
    assert np.array_equal(padded[4:14, 4:14], frame[:10, :10])


def test_pre_antialiasing_changes_only_the_mosaic_rectangle() -> None:
    yy, xx = np.mgrid[:80, :90]
    checker = ((xx + yy) % 2 * 255).astype(np.uint8)
    crop = np.repeat(checker[..., None], 3, axis=2).astype(np.float32)
    box = (20, 15, 65, 63)
    antialiased = FaceRestorerClient._antialias_mosaic(crop, box, (33, 19), None)
    outside = np.ones(crop.shape[:2], dtype=bool)
    outside[box[1] : box[3], box[0] : box[2]] = False
    assert np.array_equal(antialiased[outside], crop[outside])
    assert not np.array_equal(antialiased[box[1] : box[3], box[0] : box[2]], crop[box[1] : box[3], box[0] : box[2]])


def test_elliptical_cosine_feather_is_smooth_and_zero_outside_ellipse() -> None:
    mask = FaceRestorerClient._feather_mask((101, 101))
    assert mask[50, 50] == pytest.approx(1.0)
    assert mask[50, 100] == 0.0
    assert mask[100, 100] == 0.0
    assert np.all((mask >= 0.0) & (mask <= 1.0))
    edge_profile = mask[50, 50:101]
    assert np.all(np.diff(edge_profile) <= 1e-6)
    assert np.max(np.abs(np.diff(edge_profile))) < 0.3


def test_compositor_leaves_every_zero_mask_pixel_bit_identical() -> None:
    frame = np.full((100, 100, 3), 37, dtype=np.uint8)
    bounds = (20, 20, 80, 80)
    mask = FaceRestorerClient._feather_mask((60, 60))
    restored = np.full((60, 60, 3), 220, dtype=np.float32)
    output = FaceRestorerClient._composite_crop(frame, restored, mask, bounds)

    within = output[20:80, 20:80]
    assert np.array_equal(within[mask == 0.0], frame[20:80, 20:80][mask == 0.0])
    assert np.array_equal(output[:20], frame[:20])
    assert np.array_equal(output[:, :20], frame[:, :20])
    assert np.all(output[50, 50] > frame[50, 50])


def test_color_matching_aligns_border_channel_statistics() -> None:
    source = np.full((64, 64, 3), (122, 147, 169), dtype=np.uint8)
    restored = np.full((64, 64, 3), (40, 60, 80), dtype=np.float32)
    matched = FaceRestorerClient._color_match_border(restored, source)
    assert np.allclose(matched[:8, :, :].mean(axis=(0, 1)), source[:8, :, :].mean(axis=(0, 1)), atol=1.0)
    assert np.allclose(matched[0, 0], source[0, 0], atol=1.0)


def test_model_input_is_rgb_float32_in_zero_to_one_range_and_carries_fidelity() -> None:
    pytest.importorskip("torch")
    model = _IdentityModel()
    client = _client_with_model(FaceRestoreConfig(device="cpu", fidelity_weight=0.63), model)
    client._model_kwargs = {"weight": client.config.fidelity_weight}
    crop = np.zeros((16, 24, 3), dtype=np.uint8)
    crop[..., 0] = np.arange(24, dtype=np.uint8)[None, :] * 10
    result = client.restore_face_crop(crop, block_size=(8, 6))

    captured = model.last_input
    assert captured is not None
    assert tuple(captured.shape) == (1, 3, 512, 512)
    assert str(captured.dtype).endswith("float32")
    assert float(captured.min()) >= 0.0
    assert float(captured.max()) <= 1.0
    assert model.kwargs == [{"weight": 0.63}]
    assert result.shape == crop.shape and result.dtype == np.uint8
    client.close()


def test_aligned_restore_uses_per_call_fidelity_and_blend_opacity() -> None:
    pytest.importorskip("torch")
    model = _IdentityModel()
    client = _client_with_model(FaceRestoreConfig(device="cpu", fidelity_weight=0.63), model)
    client._model_kwargs = {"weight": client.config.fidelity_weight}
    crop = np.full((32, 32, 3), (40, 90, 150), dtype=np.uint8)

    result = client.restore_aligned_face(crop, fidelity_weight=0.21, blend_opacity=0.35)

    assert result.shape == crop.shape and result.dtype == np.uint8
    assert np.array_equal(result, crop)
    assert model.kwargs == [{"weight": 0.21}]
    assert client.config.fidelity_weight == 0.63
    client.close()


def test_aligned_restore_can_request_fp16_without_changing_cpu_model_behavior() -> None:
    torch = pytest.importorskip("torch")

    class Model(_IdentityModel):
        def __init__(self) -> None:
            super().__init__()
            self.autocast_states: list[bool] = []

        def __call__(self, image: object, **kwargs: float) -> object:
            self.autocast_states.append(torch.is_autocast_enabled("cuda"))
            return super().__call__(image, **kwargs)

    model = Model()
    client = _client_with_model(FaceRestoreConfig(device="cpu"), model)
    face = np.full((32, 32, 3), 121, dtype=np.uint8)

    result = client.restore_aligned_face(face, use_fp16=True)

    assert result.dtype == np.uint8 and result.shape == face.shape
    assert model.autocast_states == [False]
    client.close()


def test_aligned_restore_retries_fp32_after_nonfinite_fp16_output() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")

    class NanUnderAutocastModel:
        def __init__(self) -> None:
            self.autocast_states: list[bool] = []

        def __call__(self, image: object, **kwargs: float) -> object:
            enabled = torch.is_autocast_enabled("cuda")
            self.autocast_states.append(enabled)
            if enabled:
                return torch.full_like(image, float("nan"))
            return image

    model = NanUnderAutocastModel()
    client = _client_with_model(FaceRestoreConfig(device="cuda"), model)
    face = np.full((32, 32, 3), 121, dtype=np.uint8)

    result = client.restore_aligned_face(face, use_fp16=True)

    assert np.isfinite(result).all()
    assert np.array_equal(result, face)
    assert model.autocast_states == [True, False]
    client.close()


def test_aligned_restore_rejects_invalid_per_call_parameters() -> None:
    pytest.importorskip("torch")
    client = _client_with_model(FaceRestoreConfig(device="cpu"), _IdentityModel())
    face = np.zeros((16, 16, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="fidelity_weight"):
        client.restore_aligned_face(face, fidelity_weight=1.1)
    with pytest.raises(ValueError, match="blend_opacity"):
        client.restore_aligned_face(face, blend_opacity=-0.1)
    client.close()


def test_sequence_temporal_blending_reduces_frame_to_frame_restoration_changes() -> None:
    pytest.importorskip("torch")
    frame = np.full((80, 80, 3), 80, dtype=np.uint8)
    frames = [frame.copy(), frame.copy()]
    boxes = [(30, 30, 50, 50), (30, 30, 50, 50)]

    unstable = _client_with_model(
        FaceRestoreConfig(device="cpu", temporal_blend_alpha=0.0, color_match_border=False),
        _AlternatingModel(),
    )
    stabilized = _client_with_model(
        FaceRestoreConfig(device="cpu", temporal_blend_alpha=0.5, color_match_border=False),
        _AlternatingModel(),
    )
    raw_outputs = unstable.restore_face_sequence(frames, boxes)
    stable_outputs = stabilized.restore_face_sequence(frames, boxes)
    raw_delta = np.abs(raw_outputs[0].astype(np.int16) - raw_outputs[1].astype(np.int16)).mean()
    stable_delta = np.abs(stable_outputs[0].astype(np.int16) - stable_outputs[1].astype(np.int16)).mean()
    assert stable_delta < raw_delta
    unstable.close()
    stabilized.close()


def test_sequence_restoration_preserves_zero_mask_pixels_exactly() -> None:
    pytest.importorskip("torch")
    frame = np.full((90, 90, 3), 41, dtype=np.uint8)
    client = _client_with_model(
        FaceRestoreConfig(device="cpu", temporal_blend_alpha=0.0, color_match_border=False),
        _IdentityModel(),
    )
    output = client.restore_face_sequence([frame], [(35, 35, 55, 55)])[0]
    bounds = FaceRestorerClient._expand_box_to_square((35, 35, 55, 55), frame.shape, 1.65)
    mask = FaceRestorerClient._feather_mask((bounds[3] - bounds[1], bounds[2] - bounds[0]))
    crop_before = frame[bounds[1] : bounds[3], bounds[0] : bounds[2]]
    crop_after = output[bounds[1] : bounds[3], bounds[0] : bounds[2]]
    assert np.array_equal(crop_after[mask == 0.0], crop_before[mask == 0.0])
    client.close()


def _real_checkpoint_dir() -> Path | None:
    candidates = [
        Path(__file__).resolve().parents[2] / "models" / "restoration" / "specialists",
        Path(r"F:\Nirmal\nirmal-core\models\restoration\specialists"),
    ]
    configured = os.environ.get("NIRMAL_RESTORATION_MODEL_DIR")
    if configured:
        candidates.insert(0, Path(configured))
    for directory in candidates:
        if any((directory / name).is_file() for name in ("codeformer.pth", "GFPGANv1.4.pth")):
            return directory
    return None


def test_real_spandrel_face_checkpoint_smoke_when_present() -> None:
    checkpoint_dir = _real_checkpoint_dir()
    if checkpoint_dir is None:
        pytest.skip("No local CodeFormer or GFPGAN v1.4 checkpoint is present.")
    torch = pytest.importorskip("torch")
    pytest.importorskip("spandrel")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = FaceRestoreConfig(backend="auto", device=device)
    with FaceRestorerClient(config, checkpoint_dir=checkpoint_dir) as client:
        source = np.full((512, 512, 3), 112, dtype=np.uint8)
        source[96:416, 126:386] = np.linspace(35, 205, 260, dtype=np.uint8)[None, :, None]
        restored = client.restore_face_crop(source, block_size=(33, 19))
        assert client.backend in {"codeformer", "gfpgan"}
        assert client.checkpoint is not None and client.checkpoint.is_file()
        assert restored.shape == source.shape
        assert restored.dtype == np.uint8
        assert np.isfinite(restored).all()


def test_real_codeformer_fp16_parity_and_timing_when_cuda_is_available() -> None:
    checkpoint_dir = _real_checkpoint_dir()
    if checkpoint_dir is None or not (checkpoint_dir / "codeformer.pth").is_file():
        pytest.skip("The local CodeFormer checkpoint is not present.")
    torch = pytest.importorskip("torch")
    pytest.importorskip("spandrel")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    source = np.full((512, 512, 3), 112, dtype=np.uint8)
    source[96:416, 126:386] = np.linspace(35, 205, 260, dtype=np.uint8)[None, :, None]
    with FaceRestorerClient(
        FaceRestoreConfig(backend="codeformer", device="cuda"), checkpoint_dir=checkpoint_dir
    ) as client:
        fp32 = client.restore_aligned_face(source, use_fp16=False)
        fp16 = client.restore_aligned_face(source, use_fp16=True)
        assert fp16.shape == fp32.shape == source.shape
        assert fp16.dtype == fp32.dtype == np.uint8
        assert np.isfinite(fp16).all()
        assert np.abs(fp16.astype(np.float32) - fp32).mean() < 1.5

        def measure(use_fp16: bool) -> float:
            client.restore_aligned_face(source, use_fp16=use_fp16)
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(3):
                client.restore_aligned_face(source, use_fp16=use_fp16)
            torch.cuda.synchronize()
            return (time.perf_counter() - started) * 1000.0 / 3.0

        fp32_ms = measure(False)
        fp16_ms = measure(True)
    print(f"PASS2_TIMING_MS_PER_FRAME CodeFormer_FP32={fp32_ms:.3f} CodeFormer_FP16={fp16_ms:.3f}")


def _make_mosaicked_portrait(
    height: int = 240,
    width: int = 240,
    block_w: int = 33,
    block_h: int = 19,
) -> np.ndarray:
    """Create a synthetic portrait with smooth facial shading and apply an exact mosaic grid."""
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    cy, cx = height * 0.5, width * 0.5
    base = np.zeros((height, width, 3), dtype=np.float32)
    # Smooth ellipsoidal skin tone gradient
    dist = np.sqrt(((xx - cx) / (width * 0.42)) ** 2 + ((yy - cy) / (height * 0.48)) ** 2)
    base[..., 0] = np.clip(215.0 - 70.0 * dist + 15.0 * np.sin(xx / 45.0), 30.0, 240.0)
    base[..., 1] = np.clip(165.0 - 65.0 * dist + 12.0 * np.cos(yy / 40.0), 25.0, 220.0)
    base[..., 2] = np.clip(135.0 - 55.0 * dist, 20.0, 200.0)
    # Add dark eyes/mouth features so block averages have strong step contrast
    for ey_x in (cx - width * 0.16, cx + width * 0.16):
        eye = ((xx - ey_x) / (width * 0.08)) ** 2 + ((yy - cy * 0.80) / (height * 0.06)) ** 2 < 1.0
        base[eye] *= 0.25
    mouth = ((xx - cx) / (width * 0.18)) ** 2 + ((yy - cy * 1.28) / (height * 0.07)) ** 2 < 1.0
    base[mouth] = np.array([150.0, 60.0, 60.0], dtype=np.float32)
    # Pixelate into (block_w, block_h) cells
    out = np.empty_like(base)
    for y0 in range(0, height, block_h):
        y1 = min(height, y0 + block_h)
        for x0 in range(0, width, block_w):
            x1 = min(width, x0 + block_w)
            out[y0:y1, x0:x1] = base[y0:y1, x0:x1].mean(axis=(0, 1))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _make_clean_portrait(height: int = 240, width: int = 240) -> np.ndarray:
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    cy, cx = height * 0.5, width * 0.5
    dist = np.sqrt(((xx - cx) / (width * 0.42)) ** 2 + ((yy - cy) / (height * 0.48)) ** 2)
    img = np.zeros((height, width, 3), dtype=np.float32)
    img[..., 0] = np.clip(210.0 - 65.0 * dist, 30.0, 240.0)
    img[..., 1] = np.clip(160.0 - 60.0 * dist, 25.0, 220.0)
    img[..., 2] = np.clip(130.0 - 50.0 * dist, 20.0, 200.0)
    for ey_x in (cx - width * 0.16, cx + width * 0.16):
        eye = np.exp(-(((xx - ey_x) / 14.0) ** 2 + ((yy - cy * 0.80) / 10.0) ** 2))
        img *= (1.0 - 0.7 * eye[..., None])
    mouth = np.exp(-(((xx - cx) / 26.0) ** 2 + ((yy - cy * 1.28) / 10.0) ** 2))
    img[..., 0] = img[..., 0] * (1.0 - 0.2 * mouth) + 160.0 * 0.2 * mouth
    img[..., 1] *= (1.0 - 0.5 * mouth)
    img[..., 2] *= (1.0 - 0.5 * mouth)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _lattice_energy(image_rgb: np.ndarray, block_w: int, block_h: int) -> float:
    """Measure energy strictly at mosaic block boundaries relative to interior differences."""
    gray = image_rgb.astype(np.float32).mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    gy = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    bx = gx[block_w - 1 :: block_w]
    by = gy[block_h - 1 :: block_h]
    ix_mask = np.ones(len(gx), dtype=bool)
    ix_mask[block_w - 1 :: block_w] = False
    iy_mask = np.ones(len(gy), dtype=bool)
    iy_mask[block_h - 1 :: block_h] = False
    ex = float(np.maximum(0.0, bx.mean() - gx[ix_mask].mean())) if bx.size else 0.0
    ey = float(np.maximum(0.0, by.mean() - gy[iy_mask].mean())) if by.size else 0.0
    return ex + ey


def test_estimate_mosaic_block_size_detects_coarse_and_medium_grids() -> None:
    m33 = _make_mosaicked_portrait(240, 240, block_w=33, block_h=19)
    est33 = FaceRestorerClient._estimate_mosaic_block_size(m33)
    assert est33 is not None
    assert abs(est33[0] - 33) <= 1 and abs(est33[1] - 19) <= 1

    m16 = _make_mosaicked_portrait(240, 240, block_w=16, block_h=16)
    est16 = FaceRestorerClient._estimate_mosaic_block_size(m16)
    assert est16 is not None
    assert abs(est16[0] - 16) <= 1 and abs(est16[1] - 16) <= 1


def test_estimate_mosaic_block_size_returns_none_on_clean_portrait() -> None:
    clean = _make_clean_portrait(240, 240)
    assert FaceRestorerClient._estimate_mosaic_block_size(clean) is None


def test_coarse_pre_antialiasing_reduces_lattice_energy_by_at_least_80_percent() -> None:
    mosaicked = _make_mosaicked_portrait(240, 240, block_w=33, block_h=19)
    before = _lattice_energy(mosaicked, 33, 19)
    assert before > 1.0
    # Pass block_size=None to verify auto-estimation + raised sigma cap work together.
    sigma = FaceRestorerClient._resolve_antialias_sigma(mosaicked, None, None)
    assert isinstance(sigma, tuple)
    assert sigma[0] >= 10.0 and sigma[1] >= 6.0
    antialiased = FaceRestorerClient._antialias_mosaic(
        mosaicked.astype(np.float32), (0, 0, 240, 240), None, None
    )
    after = _lattice_energy(antialiased, 33, 19)
    reduction = 1.0 - (after / before)
    assert reduction >= 0.80, f"expected >=80% lattice reduction, got {reduction:.3f}"
    # Also verify block-boundary step autocorrelation is gone (no grid left to hallucinate inside).
    assert FaceRestorerClient._estimate_mosaic_block_size(antialiased) is None


def test_sequence_batched_inference_groups_crops_and_retries_fp32_on_nan() -> None:
    torch = pytest.importorskip("torch")

    class BatchTrackingModel:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []
            self.autocast_states: list[bool] = []

        def __call__(self, image: object, **kwargs: float) -> object:
            self.batch_sizes.append(int(image.shape[0]))
            enabled = torch.is_autocast_enabled("cuda")
            self.autocast_states.append(enabled)
            if enabled and int(image.shape[0]) > 1:
                out = image.clone()
                out[1] = float("nan")
                return out
            return image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BatchTrackingModel()
    client = _client_with_model(
        FaceRestoreConfig(
            device=device,
            batch_size=4,
            use_fp16=True,
            temporal_blend_alpha=0.25,
            color_match_border=True,
        ),
        model,
    )
    frames = [np.full((120, 120, 3), 80 + i * 10, dtype=np.uint8) for i in range(6)]
    boxes = [(30, 30, 90, 90)] * 6
    outputs = client.restore_face_sequence(frames, boxes)
    assert len(outputs) == 6
    for out, src in zip(outputs, frames):
        assert out.shape == src.shape and out.dtype == np.uint8
        assert np.isfinite(out).all()
    if device == "cuda":
        # First chunk of 4 triggers NaN on item 1 -> per-item FP32 retry; second chunk of 2 does the same.
        assert 4 in model.batch_sizes and 2 in model.batch_sizes
        assert True in model.autocast_states and False in model.autocast_states
    else:
        assert model.batch_sizes == [4, 2]
        assert all(state is False for state in model.autocast_states)
    client.close()


def test_face_sequence_temporal_blend_resets_between_track_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    model = _IdentityModel()
    client = _client_with_model(
        FaceRestoreConfig(device="cpu", temporal_blend_alpha=0.5),
        model,
    )
    calls: list[None] = []

    def observe_blend(cls, current, previous, previous_input, current_input, alpha):
        del previous, previous_input, current_input, alpha
        calls.append(None)
        return current

    monkeypatch.setattr(FaceRestorerClient, "_temporal_blend", classmethod(observe_blend))
    frames = [np.full((80, 80, 3), 60 + index * 20, dtype=np.uint8) for index in range(3)]
    boxes = [(20, 20, 60, 60)] * 3

    client.restore_face_sequence(frames, boxes, temporal_group_ids=[0, 1, 1])

    assert len(calls) == 1
    client.close()


def test_cuda_temporal_blend_and_color_match_match_cpu_reference() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")

    rng = np.random.default_rng(7)
    base = _make_clean_portrait(128, 128).astype(np.float32)
    prev_in = base.copy()
    curr_in = np.roll(np.roll(base, shift=4, axis=1), shift=2, axis=0)
    prev_rest = np.clip(base + rng.uniform(-8, 8, base.shape), 0, 255).astype(np.float32)
    curr_rest = np.clip(curr_in * 0.8 + 25.0, 0, 255).astype(np.float32)

    cpu_cm = FaceRestorerClient._color_match_border(curr_rest, curr_in)
    gpu_cm = (
        FaceRestorerClient._color_match_border_torch(
            torch.from_numpy(curr_rest).to("cuda").permute(2, 0, 1).unsqueeze(0),
            torch.from_numpy(curr_in).to("cuda").permute(2, 0, 1).unsqueeze(0),
        )[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    assert np.allclose(gpu_cm, cpu_cm, atol=0.5)

    cpu_tb = FaceRestorerClient._temporal_blend(curr_rest, prev_rest, prev_in, curr_in, 0.35)
    gpu_tb = (
        FaceRestorerClient._temporal_blend_torch(
            torch.from_numpy(curr_rest).to("cuda").permute(2, 0, 1).unsqueeze(0),
            torch.from_numpy(prev_rest).to("cuda").permute(2, 0, 1).unsqueeze(0),
            torch.from_numpy(prev_in).to("cuda").permute(2, 0, 1).unsqueeze(0),
            torch.from_numpy(curr_in).to("cuda").permute(2, 0, 1).unsqueeze(0),
            0.35,
        )[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    assert np.isfinite(gpu_tb).all()
    assert float(np.abs(gpu_tb - cpu_tb).mean()) < 1.0


def test_cuda_antialias_matches_cpu_reference() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")

    mosaicked = _make_mosaicked_portrait(160, 160, block_w=24, block_h=16).astype(np.float32)
    cpu_aa = FaceRestorerClient._antialias_mosaic(mosaicked, (20, 15, 140, 145), (24, 16), None)
    t = torch.from_numpy(mosaicked).to("cuda").permute(2, 0, 1).unsqueeze(0)
    gpu_aa_t = FaceRestorerClient._antialias_mosaic_torch(t, (20, 15, 140, 145), (24, 16), None)
    gpu_aa = gpu_aa_t[0].permute(1, 2, 0).cpu().numpy()
    assert np.allclose(gpu_aa, cpu_aa, atol=1e-2)
