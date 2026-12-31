"""Pure-geometry tests for Turbo mosaic recovery; no model weights, CPU only."""

from __future__ import annotations

import numpy as np
import pytest

from nirmal.restore import mosaic_recover as mr

ndimage = pytest.importorskip("scipy.ndimage")

BLOCK_W, BLOCK_H = 33, 19
FACE = (132, 95, 396, 304)  # grid-aligned: 8 x 11 blocks


def _scene(seed: int = 7) -> np.ndarray:
    """Smooth backdrop with a textured subject, so block averages step."""
    yy, xx = np.mgrid[0:480, 0:640].astype(np.float32)
    image = 90 + 0.04 * xx + 0.03 * yy
    x0, y0, x1, y1 = FACE
    # Irregular but smooth: periodic or blocky texture would be a grid of its own.
    noise = ndimage.gaussian_filter(np.random.default_rng(seed).standard_normal((y1 - y0, x1 - x0)), 7)
    image[y0:y1, x0:x1] = np.clip(130 + 45 * noise / noise.std(), 20, 235)
    return np.repeat(image[..., None], 3, axis=2).astype(np.uint8)


def _pixelate(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    out = image.copy()
    x0, y0, x1, y1 = box
    for y in range(y0, y1, BLOCK_H):
        for x in range(x0, x1, BLOCK_W):
            out[y:y + BLOCK_H, x:x + BLOCK_W] = image[y:y + BLOCK_H, x:x + BLOCK_W].mean(axis=(0, 1))
    return out


def test_grid_estimate_finds_block_size_not_a_harmonic() -> None:
    # As on real video, the estimate pools several frames of changing content.
    frames = [_pixelate(_scene(seed), FACE) for seed in range(12)]
    assert mr.estimate_grid(frames, [FACE] * len(frames)) == mr.MosaicGrid(BLOCK_W, BLOCK_H, 0, 0)


def test_grid_estimate_refuses_unpixelated_footage() -> None:
    assert mr.estimate_grid([_scene()], [FACE]) is None


def test_mask_covers_mosaic_and_leaves_backdrop() -> None:
    torch = pytest.importorskip("torch")
    frame = _pixelate(_scene(), FACE)
    blocks = mr._Blocks(torch, mr.MosaicGrid(BLOCK_W, BLOCK_H, 0, 0), frame.shape[:2], "cpu")
    mask = blocks.unpad(blocks.mosaic_mask(blocks.pad(frame), FACE))[0, 0].numpy()
    x0, y0, x1, y1 = FACE
    assert mask[y0:y1, x0:x1].mean() > 0.95
    outside = mask.copy()
    outside[y0:y1, x0:x1] = 0
    assert outside.sum() == 0
    mask[y0 - BLOCK_H:y1 + BLOCK_H, x0 - BLOCK_W:x1 + BLOCK_W] = 0
    assert mask.sum() == 0


def test_flat_censor_box_below_face_is_found() -> None:
    frame = _pixelate(_scene(), FACE)
    censor = (190, 345, 340, 430)
    frame[censor[1]:censor[3], censor[0]:censor[2]] = 30
    found = mr.find_flat_censors(frame, [FACE], grid=mr.MosaicGrid(BLOCK_W, BLOCK_H, 0, 0))
    assert len(found) == 1
    assert all(abs(a - b) <= 3 for a, b in zip(found[0], censor, strict=True))


def test_no_censor_reported_on_clean_subject() -> None:
    assert mr.find_flat_censors(_scene(), [FACE]) == []


def test_fill_missed_bridges_a_one_frame_dropout() -> None:
    box_a, box_b = (10, 10, 110, 90), (14, 10, 114, 90)
    assert mr.fill_missed([[box_a], [], [box_b]])[1] == [(12, 10, 112, 90)]


def test_implausible_landmarks_are_rejected() -> None:
    extent = (0, 0, 200, 260)
    good = np.array([[60, 100], [140, 100], [100, 140], [70, 190], [130, 190]], float)
    assert mr._fits(good, extent)
    assert not mr._fits(good * 0.2, extent)  # a tiny face in a corner of the mosaic


def test_inpainter_without_boxes_returns_an_untouched_copy() -> None:
    pytest.importorskip("torch")
    frame = _scene()
    out = mr.CensorInpainter("missing.pt", device="cpu").inpaint(frame, [])
    assert out is not frame and np.array_equal(out, frame)


def test_face_box_that_jumps_to_the_body_is_pulled_back_within_its_shot() -> None:
    head, legs = (500, 60, 700, 260), (520, 420, 720, 620)
    boxes = [head] * 6 + [legs] * 3 + [head] * 6 + [legs] * 4
    shots = [0] * 15 + [1] * 4
    steady = mr.steady_faces(boxes, shots)
    assert steady[:15] == [head] * 15
    assert steady[15:] == [legs] * 4  # another shot is left alone


def test_flat_censor_box_overlapping_face_is_found() -> None:
    frame = _pixelate(_scene(), FACE)
    censor = (190, 180, 340, 245)
    frame[censor[1]:censor[3], censor[0]:censor[2]] = 30
    found = mr.find_flat_censors(frame, [FACE], grid=mr.MosaicGrid(BLOCK_W, BLOCK_H, 0, 0))
    assert len(found) == 1
    assert all(abs(a - b) <= 3 for a, b in zip(found[0], censor, strict=True))


def test_censor_mask_covers_tracked_rectangle_without_leaking() -> None:
    mask = mr._censor_mask((12, 16), [(3, 4, 9, 10)])
    expected = np.zeros((12, 16), dtype=np.float32)
    expected[4:10, 3:9] = 1.0
    assert np.array_equal(mask, expected)


class _NoLandmarks:
    def detect_faces_with_landmarks(self, image: np.ndarray, *, score_threshold: float) -> list[object]:
        return []


def test_tiny_face_mosaic_is_left_unchanged_and_reported_unresolved(caplog: pytest.LogCaptureFixture) -> None:
    torch = pytest.importorskip("torch")
    tiny_face = (198, 95, 297, 304)  # three grid blocks wide; below the six-block recovery minimum
    frame = _pixelate(_scene(), tiny_face)
    blocks = mr._Blocks(torch, mr.MosaicGrid(BLOCK_W, BLOCK_H, 0, 0), frame.shape[:2], "cpu")
    recoverer = mr.MosaicFaceRecoverer(
        object(), config=mr.RecoverConfig(device="cpu"), landmarker=_NoLandmarks()
    )
    out = [frame.copy()]
    with caplog.at_level("WARNING", logger=mr.__name__):
        recoverer._restore_track(blocks, [frame], [(0, tiny_face)], out, None)
    assert np.array_equal(out[0], frame)
    assert "unresolved" in caplog.text.lower()
    assert "tiny" in caplog.text.lower() or "below" in caplog.text.lower()


def test_face_mosaic_without_landmarks_is_left_unchanged_and_reported_unresolved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    torch = pytest.importorskip("torch")
    frame = _pixelate(_scene(), FACE)
    blocks = mr._Blocks(torch, mr.MosaicGrid(BLOCK_W, BLOCK_H, 0, 0), frame.shape[:2], "cpu")
    recoverer = mr.MosaicFaceRecoverer(
        object(), config=mr.RecoverConfig(device="cpu"), landmarker=_NoLandmarks()
    )
    out = [frame.copy()]
    with caplog.at_level("WARNING", logger=mr.__name__):
        recoverer._restore_track(blocks, [frame], [(0, FACE)], out, None)
    assert np.array_equal(out[0], frame)
    assert "unresolved" in caplog.text.lower()
    assert "landmark" in caplog.text.lower()
