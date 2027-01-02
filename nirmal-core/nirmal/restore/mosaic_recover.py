"""Recover pixelated faces and fill destroyed censor blocks (Turbo tier).

A pixelation mosaic keeps one average colour per block, on a grid that stays
fixed to the frame while the subject moves. Neighbouring frames therefore sample
the face at different offsets, and together they hold detail no single frame
does. :class:`MosaicFaceRecoverer` solves for the face that best explains a
window of those block averages, then finishes it with aligned CodeFormer while
keeping the observed averages. Flat censor rectangles carry no such signal, so
:class:`CensorInpainter` fills them with LaMa instead.
"""

from __future__ import annotations

import gc
import logging
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nirmal.model_paths import default_models_root

logger = logging.getLogger(__name__)

PixelBox = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class MosaicGrid:
    """Block size and phase; block edges sit at ``phase + k * size``."""

    block_w: int
    block_h: int
    phase_x: int
    phase_y: int


@dataclass(frozen=True, slots=True)
class RecoverConfig:
    neighbour_radius: int = 30
    neighbour_stride: int = 3
    reference_stride: int = 6  # solve every Nth frame, warp the result to the rest
    references_per_solve: int = 2
    iterations: int = 150
    tv_weight: float = 0.5
    prior_weight: float = 8.0
    clean_weight: float = 0.3
    fidelity_weight: float = 1.0
    #: A mosaic fewer blocks wide than this holds no recoverable face.
    min_face_blocks: int = 6
    temporal_blend: float = 0.2
    consistency_iterations: int = 4
    #: Extra CodeFormer passes on the block-consistent image: keeps what the
    #: averages say about the face while removing the smear they leave behind.
    refine_passes: int = 1
    final_consistency_iterations: int = 1
    device: str = "cuda"


def _axis_period(
    total: np.ndarray, count: np.ndarray, low: int = 8, high: int = 80
) -> tuple[int, int, float] | None:
    """Smallest strong period of the edges in a full-axis gradient profile.

    Only positions covered by a box count, else the score would depend on how
    much of each period happens to fall inside the face.
    """
    valid = count > 0
    if not valid.any():
        return None
    prof = np.where(valid, total / np.maximum(count, 1), 0.0)
    prof = np.where(valid, np.maximum(0.0, prof - np.median(prof[valid])), 0.0)
    scores: list[tuple[float, int, int]] = []
    for period in range(low, min(high, int(valid.sum()) // 3) + 1):
        means = np.array([
            prof[phase::period][valid[phase::period]].mean() if valid[phase::period].any() else 0.0
            for phase in range(period)
        ])
        phase = int(means.argmax())
        scores.append((float(means[phase] - np.median(means)), period, phase))
    if not scores:
        return None
    top = max(item[0] for item in scores)
    score, period, phase = min((s for s in scores if s[0] >= 0.75 * top), key=lambda s: s[1])
    return period, phase, score


def estimate_grid(frames: Sequence[np.ndarray], boxes: Sequence[PixelBox], *, samples: int = 24) -> MosaicGrid | None:
    """Estimate one frame-anchored grid from the edges inside the mosaic boxes."""
    if not frames:
        return None
    height, width = frames[0].shape[:2]
    acc_x, acc_y = np.zeros(width), np.zeros(height)
    count_x, count_y = np.zeros(width), np.zeros(height)
    for index in np.unique(np.linspace(0, len(frames) - 1, min(samples, len(frames))).astype(int)):
        x0, y0, x1, y1 = boxes[index]
        gray = frames[index][y0:y1, x0:x1].astype(np.float32).mean(axis=2)
        if min(gray.shape) < 24:
            continue
        # Edge i of a diff lies between pixels i and i+1: the new block starts at i+1.
        acc_x[x0 + 1:x1] += np.percentile(np.abs(np.diff(gray, axis=1)), 80, axis=0)
        count_x[x0 + 1:x1] += 1
        acc_y[y0 + 1:y1] += np.percentile(np.abs(np.diff(gray, axis=0)), 80, axis=1)
        count_y[y0 + 1:y1] += 1
    found_x = _axis_period(acc_x, count_x)
    found_y = _axis_period(acc_y, count_y)
    if found_x is None or found_y is None or min(found_x[2], found_y[2]) < 3.0:
        return None
    return MosaicGrid(found_x[0], found_y[0], found_x[1], found_y[1])


class _Blocks:
    """Torch block averaging on a frame padded so the grid starts at (0, 0)."""

    def __init__(self, torch: Any, grid: MosaicGrid, shape: tuple[int, int], device: str) -> None:
        self.torch, self.grid, self.device = torch, grid, device
        self.height, self.width = shape
        self.left = (grid.block_w - grid.phase_x % grid.block_w) % grid.block_w
        self.top = (grid.block_h - grid.phase_y % grid.block_h) % grid.block_h
        self.right = -(self.width + self.left) % grid.block_w
        self.bottom = -(self.height + self.top) % grid.block_h
        self.cell = (grid.block_h, grid.block_w)

    def pad(self, frame: np.ndarray) -> Any:
        tensor = self.torch.from_numpy(np.ascontiguousarray(frame)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        return self.torch.nn.functional.pad(tensor, (self.left, self.right, self.top, self.bottom), mode="replicate")

    def unpad(self, tensor: Any) -> Any:
        return tensor[..., self.top:self.top + self.height, self.left:self.left + self.width]

    def mosaic_mask(self, padded: Any, box: PixelBox) -> Any:
        """Full-resolution mosaic mask, clipped to the tracked box (padded frame)."""
        from scipy import ndimage

        torch, F = self.torch, self.torch.nn.functional
        bh, bw = self.cell
        gray = padded.mean(dim=1, keepdim=True) * 255.0
        # Flatness is measured away from the block border, which codecs smear.
        inset = 2
        cells = F.unfold(gray, kernel_size=self.cell, stride=self.cell)
        inner = cells.reshape(bh, bw, -1)[inset:bh - inset, inset:bw - inset].reshape((bh - 2 * inset) * (bw - 2 * inset), -1)
        rows, cols = gray.shape[2] // bh, gray.shape[3] // bw
        flat = (inner.std(dim=0) < 5.0).reshape(rows, cols)
        dx = (gray[..., :, 1:] - gray[..., :, :-1]).abs()
        dy = (gray[..., 1:, :] - gray[..., :-1, :]).abs()
        vertical = F.avg_pool2d(dx[..., :, bw - 1::bw], (bh, 1), (bh, 1))[0, 0]  # rows x (cols-1)
        horizontal = F.avg_pool2d(dy[..., bh - 1::bh, :], (1, bw), (1, bw))[0, 0]  # (rows-1) x cols
        side, above = torch.zeros_like(flat), torch.zeros_like(flat)
        side[:, 1:] |= vertical > 4.0
        side[:, :-1] |= vertical > 4.0
        above[1:, :] |= horizontal > 4.0
        above[:-1, :] |= horizontal > 4.0
        stepped = side & above  # a lone straight scene edge steps one way only
        x0, y0, x1, y1 = box
        allowed = torch.zeros_like(flat)
        allowed[max(0, (y0 + self.top) // bh - 1):(y1 + self.top) // bh + 2,
                max(0, (x0 + self.left) // bw - 1):(x1 + self.left) // bw + 2] = True
        mask = flat & stepped & allowed
        # Flat blocks surrounded by mosaic are mosaic blocks with no visible step.
        for _ in range(3):
            near = F.avg_pool2d(mask[None, None].float(), 3, 1, 1)[0, 0] * 9.0
            mask |= flat & allowed & (near >= 3.5)
        # Dark blocks at the rim step against one side only. Take the perfectly
        # flat ones next to the mosaic; plain backdrop stops after one block.
        uniform = (inner.std(dim=0) < 1.5).reshape(rows, cols)
        for _ in range(16):
            near = F.avg_pool2d(mask[None, None].float(), 3, 1, 1)[0, 0] * 9.0
            grown = mask | (uniform & allowed & (side | above) & (near >= 0.5))
            if bool((grown == mask).all()):
                break
            mask = grown
        full = np.zeros(gray.shape[2:], np.float32)
        labels, count = ndimage.label(mask.cpu().numpy(), np.ones((3, 3)))
        if count:
            main = labels == 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))
            full = np.kron(main, np.ones(self.cell)).astype(np.float32)
            self._grow_partial_blocks(gray[0, 0].cpu().numpy(), main, full)
            x0, y0, x1, y1 = box
            px0, px1 = self.left + max(0, min(self.width, x0)), self.left + max(0, min(self.width, x1))
            py0, py1 = self.top + max(0, min(self.height, y0)), self.top + max(0, min(self.height, y1))
            if px1 <= px0 or py1 <= py0:
                full.fill(0.0)
            else:
                full[:py0, :] = 0.0
                full[py1:, :] = 0.0
                full[:, :px0] = 0.0
                full[:, px1:] = 0.0
        return torch.from_numpy(full).to(self.device)[None, None]

    def _grow_partial_blocks(self, gray: np.ndarray, cells: np.ndarray, full: np.ndarray) -> None:
        """Add the cut-off blocks where the censored region ends between grid lines."""
        bh, bw = self.cell
        rows, cols = cells.shape
        for r, c in zip(*np.nonzero(cells), strict=True):
            for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or cells[nr, nc]:
                    continue
                block = gray[nr * bh:(nr + 1) * bh, nc * bw:(nc + 1) * bw]
                if dc:  # lines of the neighbour, ordered away from the mosaic block
                    lines = block.T[::dc]
                else:
                    lines = block[::dr]
                inner = lines[:, 2:-2]
                even = (inner.std(axis=1) < 4.0) & (np.abs(inner.mean(axis=1) - inner[1].mean()) < 5.0)
                even[0] = True  # the codec smears the shared border line
                extent = len(even) if even.all() else int(np.argmin(even))
                if not 4 <= extent < len(even):
                    continue
                y0, x0 = nr * bh, nc * bw
                if dc:
                    xs = slice(x0, x0 + extent) if dc > 0 else slice(x0 + bw - extent, x0 + bw)
                    full[y0:y0 + bh, xs] = 1.0
                else:
                    ys = slice(y0, y0 + extent) if dr > 0 else slice(y0 + bh - extent, y0 + bh)
                    full[ys, x0:x0 + bw] = 1.0

    def deblock(self, padded: Any, mask: Any) -> Any:
        F = self.torch.nn.functional
        smooth = F.interpolate(F.avg_pool2d(padded, self.cell), scale_factor=self.cell, mode="bilinear", align_corners=False)
        return padded * (1 - mask) + smooth * mask


@dataclass(slots=True)
class _Face:
    index: int
    box: PixelBox
    observed: Any  # padded frame, 1x3xHxW in [0, 1]
    mask: Any      # padded mosaic mask, 1x1xHxW
    smooth: Any    # padded deblocked frame
    landmarks: np.ndarray | None  # frame coordinates
    extent: PixelBox | None        # bounding box of the mosaic, frame coordinates


def _fits(points: np.ndarray, extent: PixelBox) -> bool:
    """Whether five landmarks are a plausible face filling the mosaic ``extent``."""
    x0, y0, x1, y1 = extent
    width, height = x1 - x0, y1 - y0
    eyes, mouth = points[:2].mean(axis=0), points[3:].mean(axis=0)
    cx, cy = points.mean(axis=0)
    return bool(
        0.18 * width <= np.linalg.norm(points[1] - points[0]) <= 0.75 * width
        and mouth[1] - eyes[1] >= 0.15 * height
        and abs(cx - (x0 + x1) / 2) <= 0.3 * width
        and 0.3 * height <= cy - y0 <= 0.8 * height
    )


def _iou(a: PixelBox, b: PixelBox) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


class MosaicFaceRecoverer:
    """Turbo face restorer: multi-frame block inversion, then aligned CodeFormer.

    Frames without a detectable mosaic grid go to ``client.restore_face_sequence``.
    """

    #: The orchestrator hands this many consecutive frames to one call.
    batch_frames = 96

    def __init__(self, client: Any, *, config: RecoverConfig | None = None, landmarker: Any = None) -> None:
        import torch

        self.client = client
        self.config = config or RecoverConfig()
        self.torch = torch
        if landmarker is None:
            from nirmal.scanner.multi_pattern import YuNetFaceRouter

            landmarker = YuNetFaceRouter()
        self.landmarker = landmarker
        self.grid: MosaicGrid | None = None
        self._grid_context: tuple[int, tuple[int, int]] | None = None

    def close(self) -> None:
        try:
            self.client.close()
        finally:
            close_landmarker = getattr(self.landmarker, "close", None)
            if callable(close_landmarker):
                close_landmarker()

    def restore_batch(
        self,
        frames: Sequence[np.ndarray],
        regions: Sequence[Any],
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[np.ndarray]:
        out = [frame.copy() for frame in frames]
        planned = [
            (i, max((r.box for r in plan.regions if r.kind == "face_mosaic"),
                    key=lambda b: (b[2] - b[0]) * (b[3] - b[1])), plan.shot_index, plan.frame_index)
            for i, plan in enumerate(regions)
            if any(r.kind == "face_mosaic" for r in plan.regions)
        ]
        if not planned:
            return out
        groups: dict[tuple[int, tuple[int, int]], list[tuple[int, PixelBox, int, int]]] = {}
        for item in planned:
            shape = tuple(int(dim) for dim in frames[item[0]].shape[:2])
            groups.setdefault((item[2], shape), []).append(item)
        for context, shot_plans in groups.items():
            if self._grid_context != context:
                self.grid = estimate_grid(
                    [frames[item[0]] for item in shot_plans],
                    [item[1] for item in shot_plans],
                )
                self._grid_context = context
                logger.info("mosaic grid for shot=%s shape=%s: %s", context[0], context[1], self.grid)
            if self.grid is None:
                restored = self.client.restore_face_sequence(
                    [frames[item[0]] for item in shot_plans],
                    [item[1] for item in shot_plans],
                )
                for item, image in zip(shot_plans, restored, strict=True):
                    out[item[0]] = image
                continue

            blocks = _Blocks(self.torch, self.grid, context[1], self.config.device)
            track: list[tuple[int, PixelBox]] = []
            previous: tuple[int, PixelBox, int] | None = None
            for index, box, shot, number in shot_plans:
                if previous is not None and (number - previous[0] > 4 or shot != previous[2] or _iou(box, previous[1]) < 0.2):
                    self._restore_track(blocks, frames, track, out, cancel_check)
                    track = []
                track.append((index, box))
                previous = (number, box, shot)
            self._restore_track(blocks, frames, track, out, cancel_check)
        return out

    def _prepare(self, blocks: _Blocks, index: int, frame: np.ndarray, box: PixelBox) -> _Face:
        observed = blocks.pad(frame)
        mask = blocks.mosaic_mask(observed, box)
        smooth = blocks.deblock(observed, mask)
        image = self._to_image(blocks, smooth)
        landmarks = None
        ys, xs = np.nonzero(blocks.unpad(mask)[0, 0].cpu().numpy() > 0.5)
        extent = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None
        for face in sorted(self.landmarker.detect_faces_with_landmarks(image, score_threshold=0.3),
                           key=lambda f: -f.score):
            points = np.asarray(face.landmarks, np.float64)
            if extent is not None and _fits(points, extent):
                landmarks = points
                break
        return _Face(index, box, observed.cpu(), mask.cpu(), smooth.cpu(), landmarks, extent)

    def _to_image(self, blocks: _Blocks, padded: Any) -> np.ndarray:
        return (blocks.unpad(padded)[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()

    def _restore_track(
        self,
        blocks: _Blocks,
        frames: Sequence[np.ndarray],
        track: Sequence[tuple[int, PixelBox]],
        out: list[np.ndarray],
        cancel_check: Callable[[], bool] | None,
    ) -> None:
        if not track:
            return
        faces = [self._prepare(blocks, i, frames[i], box) for i, box in track]
        missing = [face for face in faces if face.extent is None]
        if missing:
            logger.warning(
                "face mosaic unresolved on frames %s: no mosaic mask was found; leaving input pixels unchanged",
                [face.index for face in missing],
            )
        usable = [face for face in faces if face.extent is not None]
        widths = [face.extent[2] - face.extent[0] for face in usable]
        limit = self.config.min_face_blocks * blocks.grid.block_w
        tiny = [bool(np.median(widths[max(0, k - 4):k + 5]) < limit) for k in range(len(usable))]
        start = 0
        for k in range(1, len(usable) + 1):
            if k == len(usable) or tiny[k] != tiny[start]:
                run = usable[start:k]
                if tiny[start]:
                    logger.warning(
                        "face mosaic unresolved on frames %s: mosaic is below the recoverable size threshold; "
                        "leaving input pixels unchanged",
                        [face.index for face in run],
                    )
                else:
                    self._restore_run(blocks, run, out, cancel_check)
                start = k

    def _restore_run(
        self,
        blocks: _Blocks,
        faces: list[_Face],
        out: list[np.ndarray],
        cancel_check: Callable[[], bool] | None,
    ) -> None:
        known = [k for k, face in enumerate(faces) if face.landmarks is not None]
        if not known:
            logger.warning(
                "face mosaic unresolved on frames %s: no valid face landmarks were detected; "
                "leaving input pixels unchanged",
                [face.index for face in faces],
            )
            return
        # Landmarks relative to the mosaic centre follow the head through gaps;
        # a median filter removes the jitter of detection on deblocked faces.
        centres = np.array([[(f.extent[0] + f.extent[2]) / 2, (f.extent[1] + f.extent[3]) / 2] for f in faces])
        centres = np.stack([np.median(centres[max(0, k - 3):k + 4], axis=0) for k in range(len(faces))])
        offsets = np.stack([faces[k].landmarks - centres[k] for k in known]).reshape(len(known), 10)
        filled = np.stack([np.interp(np.arange(len(faces)), known, offsets[:, c]) for c in range(10)], axis=1)
        for k, face in enumerate(faces):
            face.landmarks = np.median(filled[max(0, k - 3):k + 4], axis=0).reshape(5, 2) + centres[k]
        keys = sorted({*range(0, len(faces), self.config.reference_stride), len(faces) - 1})
        solved: dict[int, Any] = {}
        step = self.config.references_per_solve
        for start in range(0, len(keys), step):
            self._check(cancel_check)
            chunk = keys[start:start + step]
            solved.update(zip(chunk, self._solve(blocks, faces, chunk), strict=True))
        previous_aligned = None
        for start in range(0, len(faces), step):
            self._check(cancel_check)
            chunk = faces[start:start + step]
            recovered = []
            for k, face in enumerate(chunk, start):
                key = min(keys, key=lambda candidate: abs(candidate - k))
                recovered.append(solved[k] if k in solved else self._carry(blocks, faces[key], solved[key], face))
            previous_aligned = self._finish(blocks, chunk, recovered, out, previous_aligned)

    @staticmethod
    def _check(cancel_check: Callable[[], bool] | None) -> None:
        if cancel_check is not None and cancel_check():
            from nirmal.restore.multi_specialist import RestorationCancelledError

            raise RestorationCancelledError("face_mosaic cancelled")

    def _carry(self, blocks: _Blocks, key: _Face, solution: Any, face: _Face) -> Any:
        """Warp a solved key frame onto a neighbouring frame's mosaic area."""
        from nirmal.engines.face_identity import estimate_similarity_transform

        torch, F = self.torch, self.torch.nn.functional
        height, width = face.observed.shape[2:]
        forward = np.eye(3)
        forward[:2] = estimate_similarity_transform(face.landmarks, key.landmarks)
        shift = np.array([[1, 0, -blocks.left], [0, 1, -blocks.top], [0, 0, 1]], float)
        matrix = torch.from_numpy(np.linalg.inv(shift) @ forward @ shift).float().to(self.config.device)
        to_unit = torch.tensor([[2 / width, 0, -1], [0, 2 / height, -1], [0, 0, 1]], device=self.config.device).float()
        theta = (to_unit @ matrix @ torch.linalg.inv(to_unit))[None, :2]
        sampling = F.affine_grid(theta, [1, 3, height, width], align_corners=False)
        warped = F.grid_sample(solution.to(self.config.device), sampling, padding_mode="border", align_corners=False)
        mask = face.mask.to(self.config.device)
        return (face.observed.to(self.config.device) * (1 - mask) + warped * mask).cpu()

    def _solve(self, blocks: _Blocks, faces: Sequence[_Face], references: Sequence[int]) -> list[Any]:
        """Invert the block averages over a temporal window, one image per reference."""
        from nirmal.engines.face_identity import estimate_similarity_transform

        torch, F, cfg = self.torch, self.torch.nn.functional, self.config
        device = cfg.device
        bh, bw = blocks.cell
        full_h, full_w = faces[0].observed.shape[2:]
        boxes = [faces[r].extent or faces[r].box for r in references]
        # One grid-aligned window size for the whole solve, with room for motion.
        win_w = min(full_w, (max(b[2] - b[0] for b in boxes) // bw + 3) * bw)
        win_h = min(full_h, (max(b[3] - b[1] for b in boxes) // bh + 5) * bh)
        windows, pairs = [], []
        for slot, r in enumerate(references):
            x0, y0, x1, y1 = faces[r].extent or faces[r].box
            gx = max(0, min(full_w - win_w, ((x0 + x1) // 2 + blocks.left - win_w // 2) // bw * bw))
            gy = max(0, min(full_h - win_h, ((y0 + y1) // 2 + blocks.top - win_h // 2) // bh * bh))
            windows.append((gx, gy))
            low, high = max(0, r - cfg.neighbour_radius), min(len(faces), r + cfg.neighbour_radius + 1)
            members = sorted({r, *range(low, high, cfg.neighbour_stride)})
            pairs.extend((slot, r, t) for t in members)

        def crop(tensor: Any, slot: int) -> Any:
            gx, gy = windows[slot]
            return tensor[0, :, gy:gy + win_h, gx:gx + win_w].to(device)

        observed = torch.stack([crop(faces[t].observed, s) for s, _, t in pairs])
        mask = torch.stack([crop(faces[t].mask, s) for s, _, t in pairs])
        target = F.avg_pool2d(observed, blocks.cell)
        usable = (F.avg_pool2d(mask, blocks.cell) > 0.9).float()
        base = torch.stack([crop(faces[r].smooth, s) for s, r in enumerate(references)])
        base_mask = torch.stack([crop(faces[r].mask, s) for s, r in enumerate(references)])
        slots = torch.tensor([s for s, _, _ in pairs], device=device)

        matrices = []
        for slot, r, t in pairs:
            forward = np.eye(3)
            forward[:2] = estimate_similarity_transform(faces[t].landmarks, faces[r].landmarks)
            gx, gy = windows[slot]
            shift = np.array([[1, 0, gx - blocks.left], [0, 1, gy - blocks.top], [0, 0, 1]], float)
            matrices.append(np.linalg.inv(shift) @ forward @ shift)
        motion = torch.from_numpy(np.stack(matrices)).float().to(device)
        to_unit = torch.tensor([[2 / win_w, 0, -1], [0, 2 / win_h, -1], [0, 0, 1]], device=device).float()
        from_unit = torch.linalg.inv(to_unit)

        image = base.clone().requires_grad_(True)
        delta = torch.zeros(len(pairs), 4, device=device, requires_grad=True)
        optimiser = torch.optim.Adam([{"params": [image], "lr": 0.006}, {"params": [delta], "lr": 0.08}])
        scale = torch.tensor([0.002, 0.002, 0.5, 0.5], device=device)
        per_pair = usable.sum(dim=(1, 2, 3)) * 3 + 1e-6
        counts = torch.bincount(slots, minlength=len(references)).float()[slots]
        with torch.enable_grad():
            for _ in range(cfg.iterations):
                zoom, turn, tx, ty = (delta * scale).unbind(1)
                zero, one = torch.zeros_like(zoom), torch.ones_like(zoom)
                nudge = torch.stack([1 + zoom, -turn, tx, turn, 1 + zoom, ty, zero, zero, one], 1).reshape(-1, 3, 3)
                theta = (to_unit @ (nudge @ motion) @ from_unit)[:, :2]
                sampling = F.affine_grid(theta, list(observed.shape), align_corners=False)
                warped = F.grid_sample(image[slots], sampling, mode="bilinear", padding_mode="border", align_corners=False)
                data = ((F.avg_pool2d(warped, blocks.cell) - target).abs() * usable).sum(dim=(1, 2, 3)) / per_pair
                clean = ((warped - observed).abs() * (1 - mask)).mean(dim=(1, 2, 3))  # pins the motion
                tv = (image[..., 1:, :] - image[..., :-1, :]).abs().mean(dim=(1, 2, 3)) + (
                    image[..., :, 1:] - image[..., :, :-1]).abs().mean(dim=(1, 2, 3))
                prior = ((image - base) * base_mask).pow(2).mean(dim=(1, 2, 3))
                loss = ((data + cfg.clean_weight * clean) / counts).sum() + (
                    cfg.tv_weight * tv + cfg.prior_weight * prior).sum()
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()

        results = []
        solved = image.detach().clamp(0, 1)
        for slot, r in enumerate(references):
            gx, gy = windows[slot]
            padded = faces[r].observed.clone()
            keep = crop(faces[r].mask, slot)
            merged = crop(faces[r].observed, slot) * (1 - keep) + solved[slot] * keep
            padded[0, :, gy:gy + win_h, gx:gx + win_w] = merged.cpu()
            results.append(padded)
        return results

    def _finish(
        self,
        blocks: _Blocks,
        faces: Sequence[_Face],
        recovered: Sequence[Any],
        out: list[np.ndarray],
        previous_aligned: Any,
    ) -> Any:
        """Aligned CodeFormer, paste inside the mosaic, restore the block averages."""
        cfg = self.config
        for _ in range(cfg.refine_passes):
            recovered = self._compose(blocks, faces, recovered, cfg.consistency_iterations)[0]
        images, previous_aligned = self._compose(
            blocks, faces, recovered, cfg.final_consistency_iterations, previous_aligned=previous_aligned,
        )
        for face, image in zip(faces, images, strict=True):
            out[face.index] = self._to_image(blocks, image)
        return previous_aligned

    def _compose(
        self,
        blocks: _Blocks,
        faces: Sequence[_Face],
        recovered: Sequence[Any],
        iterations: int,
        *,
        previous_aligned: Any = None,
    ) -> tuple[list[Any], Any]:
        """One CodeFormer pass pasted over ``recovered`` (padded frames)."""
        from nirmal.engines.face_identity import inverse_warp_face_5pt, warp_face_5pt

        torch, F, cfg = self.torch, self.torch.nn.functional, self.config
        images = [self._to_image(blocks, padded) for padded in recovered]
        aligned, transforms = [], []
        for face, image in zip(faces, images, strict=True):
            crop, transform = warp_face_5pt(image, face.landmarks, "ffhq512", output_size=512, return_transform=True)
            aligned.append(np.clip(crop, 0, 255).astype(np.float32))
            transforms.append(transform)
        batch = torch.from_numpy(np.ascontiguousarray(np.stack(aligned).transpose(0, 3, 1, 2))).to(cfg.device)
        restored = self.client.restore_aligned_batch(batch, fidelity_weight=cfg.fidelity_weight)
        composed = []
        for slot, (face, padded, transform) in enumerate(zip(faces, recovered, transforms, strict=True)):
            current = restored[slot]
            if previous_aligned is not None:
                current = current * (1 - cfg.temporal_blend) + previous_aligned * cfg.temporal_blend
            previous_aligned = current
            crop = current.clamp(0, 255).round().byte().permute(1, 2, 0).cpu().numpy()
            shape = images[slot].shape
            back = inverse_warp_face_5pt(crop, transform, shape, order=1)
            valid = inverse_warp_face_5pt(np.full((512, 512), 255, np.uint8), transform, shape, order=1)
            back_t = blocks.pad(np.clip(back, 0, 255).astype(np.uint8))
            valid_t = torch.from_numpy(np.asarray(valid, np.float32) / 255.0).to(cfg.device)[None, None]
            valid_t = F.pad(valid_t, (blocks.left, blocks.right, blocks.top, blocks.bottom))
            # Erode past the feather radius, or the blend reaches outside the crop into black.
            valid_t = -F.max_pool2d(-(valid_t > 0.98).float(), 25, 1, 12)
            valid_t = F.avg_pool2d(valid_t, 17, 1, 8)
            # Cut-off blocks at hair edges are hard to mask: paste half a block wider.
            bh, bw = blocks.cell
            grown = F.max_pool2d(face.mask.to(cfg.device), (bh // 2 * 2 + 1, bw // 2 * 2 + 1), 1, (bh // 2, bw // 2))
            alpha = F.avg_pool2d(grown, 9, 1, 4) * valid_t
            merged = padded.to(cfg.device) * (1 - alpha) + back_t * alpha
            composed.append(self._keep_block_averages(blocks, merged, face, iterations).cpu())
        return composed, previous_aligned

    def _keep_block_averages(self, blocks: _Blocks, image: Any, face: _Face, iterations: int) -> Any:
        """Back-project so each mosaic block still averages to what was observed."""
        F = self.torch.nn.functional
        observed, mask = face.observed.to(self.config.device), face.mask.to(self.config.device)
        target = F.avg_pool2d(observed, blocks.cell)
        usable = (F.avg_pool2d(mask, blocks.cell) > 0.9).float()
        for _ in range(iterations):
            error = (target - F.avg_pool2d(image, blocks.cell)) * usable
            image = image + F.interpolate(error, scale_factor=blocks.cell, mode="bicubic", align_corners=False) * mask
        return image.clamp(0, 1)


def _straight_edges(gray: np.ndarray, min_length: int) -> list[tuple[int, int, int]]:
    """Long one-pixel-sharp horizontal steps as ``(row, start, stop)``."""
    from scipy import ndimage

    step = np.zeros(gray.shape, np.float32)
    step[1:] = gray[1:] - gray[:-1]
    size = np.abs(step)
    sharp = (size >= 3.0) & (size > 1.6 * np.maximum(np.roll(size, 1, 0), np.roll(size, -1, 0)))
    sharp = ndimage.binary_closing(sharp, np.ones((1, 5)))
    sharp = ndimage.binary_opening(sharp, np.ones((1, min_length)))
    labels, _ = ndimage.label(sharp)
    return [(r.start, c.start, c.stop) for r, c in ndimage.find_objects(labels)]


def _on_grid(edge: int, size: int, phase: int) -> bool:
    return min((edge - phase) % size, (phase - edge) % size) <= 1


def _edge_rectangles(gray: np.ndarray, grid: MosaicGrid | None) -> list[PixelBox]:
    """Rectangles from two straight sides plus a top or bottom edge.

    Finds low-contrast boxes (dark box on dark clothing) whose flat interior
    merges with the surroundings. Edges lying on the mosaic grid are ignored.
    """
    height = gray.shape[0]
    across = _straight_edges(gray, 30)
    down = _straight_edges(gray.T, 25)
    if grid is not None:
        across = [e for e in across if not _on_grid(e[0], grid.block_h, grid.phase_y)]
        down = [e for e in down if not _on_grid(e[0], grid.block_w, grid.phase_x)]
    found: list[PixelBox] = []
    for x0, a0, a1 in down:
        for x1, b0, b1 in down:
            if not 60 <= x1 - x0 <= 420 or min(a1, b1) - max(a0, b0) < 25:
                continue
            top, bottom = min(a0, b0), max(a1, b1)

            def covered(row: int) -> bool:
                return sum(
                    max(0, min(x1, stop) - max(x0, start)) for y, start, stop in across if abs(y - row) <= 4
                ) >= 0.25 * (x1 - x0)

            if not (covered(top) or covered(bottom)):
                continue
            # A side that fades out near the frame border belongs to a clipped box.
            if not covered(bottom) and bottom >= height - 80:
                bottom = height
            found.append((x0, top, x1, bottom))
    return found


def find_flat_censors(
    image: np.ndarray,
    subjects: Sequence[PixelBox],
    *,
    grid: MosaicGrid | None = None,
    edge_step: float = 6.0,
    anchors: Sequence[PixelBox] = (),
) -> list[PixelBox]:
    """Flat or coarsely blocked rectangles with hard straight edges on a subject.

    ``subjects`` are face boxes; rectangles that overlap a face or fall below
    one in the same column are considered, which keeps flat studio backdrops
    and walls out. Face boxes run large, so "below" is measured from the top
    of the box by its width.
    """
    from scipy import ndimage

    gray = image.astype(np.float32).mean(axis=2)
    mean = ndimage.uniform_filter(gray, 5)
    flat = (ndimage.uniform_filter(gray * gray, 5) - mean * mean) < 3.0
    labels, _ = ndimage.label(ndimage.binary_opening(flat, np.ones((3, 3))))
    height, width = gray.shape

    def on_subject(box: PixelBox) -> bool:
        x0, y0, x1, y1 = box
        if x1 - x0 < 48 or y1 - y0 < 40 or not 2400 <= (x1 - x0) * (y1 - y0) <= width * height * 0.12:
            return False
        # Runs of equal face-mosaic blocks sit on the face grid; censor boxes do not.
        if grid is not None and sum(
            _on_grid(edge, size, phase)
            for edge, phase, size in (
                (x0, grid.phase_x, grid.block_w), (x1, grid.phase_x, grid.block_w),
                (y0, grid.phase_y, grid.block_h), (y1, grid.phase_y, grid.block_h),
            )
        ) >= 2:
            return False
        def overlaps_or_is_below(subject: PixelBox) -> bool:
            fx0, fy0, fx1, fy1 = subject
            centred = abs((x0 + x1) / 2 - (fx0 + fx1) / 2) <= 1.3 * (fx1 - fx0)
            overlaps = x0 < fx1 and x1 > fx0 and y0 < fy1 and y1 > fy0
            below = (y0 + y1) / 2 > fy0 + 0.8 * (fx1 - fx0)
            return centred and (overlaps or below)

        return any(overlaps_or_is_below(subject) for subject in subjects)

    step_x, step_y = np.abs(np.diff(gray, axis=1)), np.abs(np.diff(gray, axis=0))

    def destroyed(box: PixelBox) -> bool:
        x0, y0, x1, y1 = box
        inner_x, inner_y = slice(x0 + 3, x1 - 3), slice(y0 + 3, y1 - 3)
        if flat[inner_y, inner_x].mean() < 0.7:
            return False
        if grid is None:
            return True
        # Steps along the face grid inside the box mean it is face mosaic.
        columns = [x - 1 for x in range(grid.phase_x % grid.block_w, x1 - 3, grid.block_w) if x > x0 + 3]
        rows = [y - 1 for y in range(grid.phase_y % grid.block_h, y1 - 3, grid.block_h) if y > y0 + 3]
        stepped = [step_x[inner_y, columns].ravel() >= 4.0] if columns else []
        stepped += [step_y[rows, inner_x].ravel() >= 4.0] if rows else []
        return not stepped or float(np.concatenate(stepped).mean()) < 0.3

    def candidate(box: PixelBox) -> bool:
        return on_subject(box) and destroyed(box)

    found = [box for box in _edge_rectangles(gray, grid) if candidate(box)]
    if anchors:
        # One visible side is enough when it matches a box confirmed nearby in time.
        for x, top, bottom in _straight_edges(gray.T, 25):
            for ax0, _, ax1, _ in anchors:
                box = (ax0, top, ax1, height if bottom >= height - 80 else bottom)
                if min(abs(x - ax0), abs(x - ax1)) <= 2 and candidate(box):
                    found.append(box)
    for number, span in enumerate(ndimage.find_objects(labels), start=1):
        rows, cols = span
        # The 5x5 variance window stops two pixels short of a hard edge.
        y0, y1 = max(0, rows.start - 2), min(height, rows.stop + 2)
        x0, x1 = max(0, cols.start - 2), min(width, cols.stop + 2)
        if (labels[span] == number).mean() < 0.85 or not candidate((x0, y0, x1, y1)):
            continue
        sides = []
        for outside, inside in (
            (gray[y0:y1, x0 - 2] if x0 >= 2 else None, gray[y0:y1, min(width - 1, x0 + 1)]),
            (gray[y0:y1, x1 + 1] if x1 + 1 < width else None, gray[y0:y1, x1 - 2]),
            (gray[y0 - 2, x0:x1] if y0 >= 2 else None, gray[min(height - 1, y0 + 1), x0:x1]),
            (gray[y1 + 1, x0:x1] if y1 + 1 < height else None, gray[y1 - 2, x0:x1]),
        ):
            # A side on the frame border cannot be checked; count it as an edge.
            sides.append(outside is None or float((np.abs(outside - inside) >= edge_step).mean()) >= 0.6)
        if sum(sides) >= 3:
            found.append((x0, y0, x1, y1))
    # Of the boxes describing one censor, keep the one whose outline is best
    # backed by real edges (a stray pairing with a studio edge scores low).
    across = _straight_edges(gray, 30)
    down = _straight_edges(gray.T, 25)

    def support(box: PixelBox) -> float:
        x0, y0, x1, y1 = box

        def along(edges: list[tuple[int, int, int]], line: int, low: int, high: int) -> int:
            if line <= 1 or line >= (height if edges is across else width) - 1:
                return high - low  # the frame border cannot show an edge
            covered = sum(max(0, min(high, stop) - max(low, start)) for at, start, stop in edges if abs(at - line) <= 4)
            return min(high - low, covered)

        backed = along(across, y0, x0, x1) + along(across, y1, x0, x1) + along(down, x0, y0, y1) + along(down, x1, y0, y1)
        return backed / (2 * (x1 - x0 + y1 - y0))

    kept: list[PixelBox] = []
    for box in sorted(found, key=lambda b: (-round(support(b), 1), -(b[2] - b[0]) * (b[3] - b[1]))):
        if not any(max(_covered(box, other), _covered(other, box)) > 0.4 for other in kept):
            kept.append(box)
    return kept


def track_censors(
    frames: Sequence[np.ndarray],
    subjects: Sequence[Sequence[PixelBox]],
    *,
    grid: MosaicGrid | None = None,
    anchor_reach: int = 45,
    cancel_check: Callable[[], bool] | None = None,
) -> list[list[PixelBox]]:
    """Censor boxes per frame: detect, extend from nearby matches, bridge gaps."""
    def detect(index: int) -> list[PixelBox]:
        if not subjects[index] or (cancel_check is not None and cancel_check()):
            return []
        return find_flat_censors(frames[index], subjects[index], grid=grid)

    with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
        rects = list(pool.map(detect, range(len(frames))))
    # Walk both ways so a confirmed box carries into frames where it fades out.
    for order in (range(1, len(rects)), range(len(rects) - 2, -1, -1)):
        for t in order:
            if rects[t] or not subjects[t]:
                continue
            step = 1 if order.step == 1 else -1
            anchors = next(
                (rects[n] for n in range(t - step, t - step * (anchor_reach + 1), -step)
                 if 0 <= n < len(rects) and rects[n]),
                [],
            )
            if anchors:
                rects[t] = find_flat_censors(frames[t], subjects[t], grid=grid, anchors=anchors)
    return fill_missed(rects)


def fill_missed(rects: list[list[PixelBox]], *, reach: int = 4) -> list[list[PixelBox]]:
    """Bridge short detection gaps so a censor box cannot flash back on screen."""
    out = [list(boxes) for boxes in rects]
    for t in range(len(rects)):
        for gap in range(1, reach + 1):
            for before in range(max(0, t - gap), t):
                after = before + gap + 1
                if not before < t < after < len(rects):
                    continue
                for a in rects[before]:
                    match = max(rects[after], key=lambda b: _iou(a, b), default=None)
                    if match is None or _iou(a, match) < 0.3:
                        continue
                    weight = (t - before) / (after - before)
                    box = tuple(round(p + (q - p) * weight) for p, q in zip(a, match))
                    if not any(_covered(box, other) > 0.6 for other in out[t]):
                        out[t].append(box)
    return out


def _covered(inner: PixelBox, outer: PixelBox) -> float:
    width = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return width * height / max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def _censor_mask(shape: tuple[int, int], boxes: Sequence[PixelBox]) -> np.ndarray:
    """Build the exact in-frame union of tracked censor rectangles."""
    height, width = shape
    mask = np.zeros((height, width), dtype=np.float32)
    for bx0, by0, bx1, by1 in boxes:
        x0, x1 = max(0, min(width, bx0)), max(0, min(width, bx1))
        y0, y1 = max(0, min(height, by0)), max(0, min(height, by1))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 1.0
    return mask


class CensorInpainter:
    """LaMa fill for censor rectangles. The content is synthesised, not recovered."""

    def __init__(self, model_path: str | Path | None = None, *, device: str = "cuda") -> None:
        self.path = Path(model_path) if model_path else self.default_model_path()
        self.device = device
        self._model: Any = None

    @staticmethod
    def default_model_path() -> Path:
        configured = os.environ.get("NIRMAL_LAMA_MODEL")
        if configured:
            return Path(configured)
        return default_models_root() / "restoration" / "inpaint-lama" / "big-lama.pt"

    @property
    def available(self) -> bool:
        return self.path.is_file()

    def inpaint(self, image: np.ndarray, boxes: Sequence[PixelBox], *, grow: int = 4) -> np.ndarray:
        """Fill tracked rectangles; ``grow`` adds crop context, not mask area."""
        import torch

        if not boxes:
            return image.copy()
        height, width = image.shape[:2]
        hole = _censor_mask((height, width), boxes)
        ys, xs = np.nonzero(hole)
        if not len(xs):
            return image.copy()
        if self._model is None:
            self._model = torch.jit.load(str(self.path), map_location=self.device).eval()
        # Give the network about one hole-width of context on every side.
        span = max(int(xs.max() - xs.min()), int(ys.max() - ys.min()), 128)
        margin = max(0, int(grow))
        x0, x1 = max(0, int(xs.min()) - span - margin), min(width, int(xs.max()) + span + margin)
        y0, y1 = max(0, int(ys.min()) - span - margin), min(height, int(ys.max()) + span + margin)
        crop = torch.from_numpy(np.ascontiguousarray(image[y0:y1, x0:x1])).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        mask = torch.from_numpy(hole[y0:y1, x0:x1].copy()).to(self.device)[None, None]
        pad = (0, -crop.shape[3] % 8, 0, -crop.shape[2] % 8)
        F = torch.nn.functional
        with torch.inference_mode():
            filled = self._model(F.pad(crop, pad, mode="reflect"), F.pad(mask, pad, mode="reflect"))
        filled = filled[..., :y1 - y0, :x1 - x0].clamp(0, 1)
        merged = crop * (1 - mask) + filled * mask
        result = image.copy()
        result[y0:y1, x0:x1] = (merged[0] * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        return result

    def close(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _nearby(shots: Sequence[int], index: int, reach: int) -> range:
    """Frames within ``reach`` of ``index`` that belong to the same shot."""
    low = next((i for i in range(max(0, index - reach), index + 1) if shots[i] == shots[index]), index)
    high = next(
        (i for i in range(min(len(shots) - 1, index + reach), index - 1, -1) if shots[i] == shots[index]), index
    )
    return range(low, high + 1)


def steady_faces(
    boxes: Sequence[PixelBox | None], shots: Sequence[int], *, reach: int = 24
) -> list[PixelBox | None]:
    """Replace a face box that jumps away from its neighbours with their median.

    Coarse blocks on the body can pass for a mosaicked face for a few frames,
    which moves the box off the head or stretches it down to the legs.
    """
    out = list(boxes)
    for t, box in enumerate(boxes):
        if box is None:
            continue
        near = np.array([boxes[i] for i in _nearby(shots, t, reach) if boxes[i] is not None], float)
        median = np.median(near, axis=0)
        if np.abs(np.array(box, float) - median).max() > 0.75 * (median[2] - median[0]):
            out[t] = tuple(int(round(v)) for v in median)
    return out


def plan_turbo_censors(
    frames: Sequence[np.ndarray],
    plans: Sequence[Any],
    *,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[tuple[Any, ...], dict[int, list[PixelBox]]]:
    """Route censor rectangles to the fill stage and protect the face mosaic.

    Returns the adjusted frame plans and the rectangles per frame index. Face
    boxes that jump off the head are pulled back (the box they jumped to goes to
    the body restorer), face boxes stop at a censor rectangle below them, and body-mosaic boxes that
    mostly repeat a face or a rectangle are dropped, so the face stage always
    sees the untouched block averages.
    """
    from nirmal.restore.multi_specialist import RegionPlan

    faces = [[r.box for r in plan.regions if r.kind == "face_mosaic"] for plan in plans]
    with_face = [i for i, boxes in enumerate(faces) if boxes]
    if not with_face:
        return tuple(plans), {}
    height, width = frames[0].shape[:2]
    grid = estimate_grid([frames[i] for i in with_face], [faces[i][0] for i in with_face])
    if grid is None:  # no pixelation found: never inpaint ordinary flat areas
        return tuple(plans), {}
    shots = [plan.shot_index for plan in plans]
    largest = [max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None) for boxes in faces]
    steady = steady_faces(largest, shots)
    # Search below every head position seen nearby, so one bad box cannot hide a censor.
    subjects = [[steady[i] for i in _nearby(shots, t, 12) if steady[i] is not None] for t in range(len(plans))]
    rects = track_censors(frames, subjects, grid=grid, cancel_check=cancel_check)
    out, by_frame = [], {}
    for plan, boxes, raw, face in zip(plans, rects, largest, steady, strict=True):
        if boxes:
            by_frame[plan.frame_index] = boxes
        regions = []
        planned = list(plan.regions)
        if face != raw:
            planned = [r for r in planned if r.kind != "face_mosaic" or r.box != raw]
            planned.append(RegionPlan("face_mosaic", face, 1.0))
            below = (raw[0], max(raw[1], face[3]), raw[2], raw[3])
            if below[3] - below[1] >= 16:  # whatever the stray box covered under the head
                planned.append(RegionPlan("mosaic_ltx", below, 1.0))
        for region in planned:
            x0, y0, x1, y1 = region.box
            if region.kind == "face_mosaic":
                for bx0, by0, bx1, _ in boxes:
                    if bx0 < x1 and bx1 > x0 and y0 + 0.5 * (x1 - x0) < by0 < y1:
                        y1 = by0
                region = RegionPlan(region.kind, (x0, y0, x1, y1), region.confidence, region.feather_px)
            elif region.kind == "mosaic_ltx" and (
                sum(_covered(region.box, box) for box in boxes) > 0.5
                or (face is not None and _covered(region.box, face) > 0.6)
            ):
                continue
            regions.append(region)
        regions.extend(
            RegionPlan("localized_blur", (max(0, a - 5), max(0, b - 5), min(width, c + 5), min(height, d + 5)), 1.0)
            for a, b, c, d in boxes
        )
        out.append(type(plan)(plan.frame_index, tuple(regions), plan.shot_index))
    return tuple(out), by_frame


class CensorAwareBlurRestorer:
    """Deblur ordinary soft regions and inpaint the censor rectangles."""

    def __init__(self, inner: Any, inpainter: CensorInpainter, rects: dict[int, list[PixelBox]]) -> None:
        self.inner, self.inpainter, self.rects = inner, inpainter, rects

    def restore_batch(
        self,
        frames: Sequence[np.ndarray],
        regions: Sequence[Any],
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[np.ndarray]:
        from nirmal.restore.multi_specialist import RestorationCancelledError, _restore_batch

        # A blur box that holds a censor rectangle was triggered by it; deblurring
        # that area only softens real detail around a flat fill.
        soft = [
            type(plan)(
                plan.frame_index,
                tuple(
                    r for r in plan.regions
                    if not any(
                        max(_covered(r.box, box), _covered(box, r.box)) > 0.3
                        for box in self.rects.get(plan.frame_index, ())
                    )
                ),
                plan.shot_index,
            )
            for plan in regions
        ]
        if any(plan.regions for plan in soft):
            out = _restore_batch(self.inner, frames, soft, kind="localized_blur", cancel_check=cancel_check)
        else:
            out = [frame.copy() for frame in frames]
        for i, plan in enumerate(regions):
            if cancel_check is not None and cancel_check():
                raise RestorationCancelledError("localized_blur cancelled")
            boxes = self.rects.get(plan.frame_index)
            if boxes:
                out[i] = self.inpainter.inpaint(out[i], boxes)
        return out

    def close(self) -> None:
        self.inpainter.close()
        close = getattr(self.inner, "close", None)
        if callable(close):
            close()
