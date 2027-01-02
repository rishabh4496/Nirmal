"""CUDA implementations of the reference mosaic and localized-blur scanners."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def gpu_scanner_available() -> bool:
    """Return whether a usable PyTorch CUDA device is available."""

    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _torch_cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for GPU scanner kernels")
    return torch


def _input_tensor(torch, frame_rgb: Any):
    image = np.asarray(frame_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] < 3 or image.shape[1] < 3:
        raise ValueError("image_rgb must be an H x W x 3 RGB array")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise ValueError("image_rgb must contain finite numeric values")
    image = np.ascontiguousarray(np.clip(image, 0, 255), dtype=np.float32)
    return torch.as_tensor(image, device="cuda", dtype=torch.float32)


def _morphology_input(torch, mask, kernel_size: int):
    if not torch.is_tensor(mask) or mask.ndim != 2:
        raise ValueError("morphology mask must be a two-dimensional tensor")
    if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("morphology kernel size must be a positive odd integer")
    return mask.to(dtype=torch.float32).unsqueeze(0).unsqueeze(0)


def _binary_dilation_gpu(torch, mask, kernel_size: int):
    values = _morphology_input(torch, mask, kernel_size)
    result = torch.nn.functional.max_pool2d(
        values,
        kernel_size=(kernel_size, kernel_size),
        stride=1,
        padding=kernel_size // 2,
    )
    return result[0, 0] > 0.5


def _binary_erosion_gpu(torch, mask, kernel_size: int):
    values = _morphology_input(torch, mask, kernel_size)
    radius = kernel_size // 2
    padded = torch.nn.functional.pad(values, (radius, radius, radius, radius), mode="constant", value=0.0)
    result = 1.0 - torch.nn.functional.max_pool2d(
        1.0 - padded,
        kernel_size=(kernel_size, kernel_size),
        stride=1,
    )
    return result[0, 0] > 0.5


def _binary_opening_gpu(torch, mask, kernel_size: int):
    return _binary_dilation_gpu(torch, _binary_erosion_gpu(torch, mask, kernel_size), kernel_size)


def _binary_closing_gpu(torch, mask, kernel_size: int):
    return _binary_erosion_gpu(torch, _binary_dilation_gpu(torch, mask, kernel_size), kernel_size)


def _gray(torch, image):
    return image[..., 0] * 0.299 + image[..., 1] * 0.587 + image[..., 2] * 0.114


def _batch_period_support(
    torch,
    gradient,
    prefix,
    periods: Sequence[int],
    axis: int,
    *,
    ratio_threshold: float = 3.2,
    edge_threshold: float = 8.0,
):
    if axis == 1:
        sampled_gradient = gradient[::2, :]
        sampled_prefix = prefix[::2, :]
        length = sampled_gradient.shape[1]
        max_usable = length - min(periods)
        starts = torch.arange(max_usable, device=gradient.device, dtype=torch.long).view(1, 1, -1)
        period_tensor = torch.as_tensor(periods, device=gradient.device, dtype=torch.long).view(-1, 1, 1)
        indices = starts.expand(len(periods), sampled_gradient.shape[0], -1)
        end_indices = (starts + period_tensor - 1).clamp(max=length - 1).expand_as(indices)
        edge_indices = (starts + period_tensor).clamp(max=length - 1).expand_as(indices)
        batched_gradient = sampled_gradient.unsqueeze(0).expand(len(periods), -1, -1)
        batched_prefix = sampled_prefix.unsqueeze(0).expand(len(periods), -1, -1)
        left_edge = torch.gather(batched_gradient, 2, indices)
        right_edge = torch.gather(batched_gradient, 2, edge_indices)
        interior = (
            torch.gather(batched_prefix, 2, end_indices)
            - torch.gather(batched_prefix, 2, indices)
        ) / (period_tensor.to(torch.float64) - 1.0)
        valid = starts < (length - period_tensor)
    else:
        sampled_gradient = gradient[:, ::2]
        sampled_prefix = prefix[:, ::2]
        length = sampled_gradient.shape[0]
        max_usable = length - min(periods)
        starts = torch.arange(max_usable, device=gradient.device, dtype=torch.long).view(1, -1, 1)
        period_tensor = torch.as_tensor(periods, device=gradient.device, dtype=torch.long).view(-1, 1, 1)
        indices = starts.expand(len(periods), -1, sampled_gradient.shape[1])
        end_indices = (starts + period_tensor - 1).clamp(max=length - 1).expand_as(indices)
        edge_indices = (starts + period_tensor).clamp(max=length - 1).expand_as(indices)
        batched_gradient = sampled_gradient.unsqueeze(0).expand(len(periods), -1, -1)
        batched_prefix = sampled_prefix.unsqueeze(0).expand(len(periods), -1, -1)
        left_edge = torch.gather(batched_gradient, 1, indices)
        right_edge = torch.gather(batched_gradient, 1, edge_indices)
        interior = (
            torch.gather(batched_prefix, 1, end_indices)
            - torch.gather(batched_prefix, 1, indices)
        ) / (period_tensor.to(torch.float64) - 1.0)
        valid = starts < (length - period_tensor)

    edge = torch.minimum(left_edge, right_edge)
    ratio = (edge.to(torch.float64) / (interior + 2.0)).to(torch.float32)
    supported = (ratio >= ratio_threshold) & (edge >= edge_threshold) & valid
    counts = supported.sum(dim=(1, 2))
    ratio_sums = (torch.clamp_max(ratio, 12.0) * supported).sum(dim=(1, 2))
    scores = torch.sqrt(counts.to(torch.float32)) * ratio_sums / counts.clamp_min(1).to(torch.float32)
    return scores


def _period_map(
    torch,
    gradient,
    prefix,
    period: int,
    axis: int,
    height: int,
    width: int,
    *,
    ratio_threshold: float = 3.2,
    edge_threshold: float = 8.0,
):
    if axis == 1:
        starts = torch.arange(gradient.shape[1] - period, device=gradient.device, dtype=torch.long)
        end = starts + period - 1
        edge_end = starts + period
        interior = (prefix[:, end] - prefix[:, starts]) / float(period - 1)
        edge = torch.minimum(gradient[:, starts], gradient[:, edge_end])
        ratio = (edge.to(torch.float64) / (interior + 2.0)).to(torch.float32)
        supported = (ratio >= ratio_threshold) & (edge >= edge_threshold)
        values = torch.where(supported, torch.clamp_max(ratio / 5.0, 2.2), 0.0)
        values = torch.nn.functional.pad(values, (0, period + 1))[:, :width]
        left, right = period // 2, (period - 1) // 2
        return torch.nn.functional.max_pool2d(
            torch.nn.functional.pad(values.unsqueeze(1), (left, right, 0, 0), mode="replicate"),
            kernel_size=(1, period),
            stride=1,
        )[:, 0, :]

    starts = torch.arange(gradient.shape[0] - period, device=gradient.device, dtype=torch.long)
    end = starts + period - 1
    edge_end = starts + period
    interior = (prefix[end, :] - prefix[starts, :]) / float(period - 1)
    edge = torch.minimum(gradient[starts, :], gradient[edge_end, :])
    ratio = (edge.to(torch.float64) / (interior + 2.0)).to(torch.float32)
    supported = (ratio >= ratio_threshold) & (edge >= edge_threshold)
    values = torch.where(supported, torch.clamp_max(ratio / 5.0, 2.2), 0.0)
    values = torch.nn.functional.pad(values, (0, 0, 0, period + 1))[:height, :]
    top, bottom = period // 2, (period - 1) // 2
    return torch.nn.functional.max_pool2d(
        torch.nn.functional.pad(values.unsqueeze(0).unsqueeze(0), (0, 0, top, bottom), mode="replicate"),
        kernel_size=(period, 1),
        stride=1,
    )[0, 0]


def detect_mosaic_blocks_gpu(
    frame_rgb: Any,
    *,
    min_block: int = 4,
    max_block: int = 64,
    min_area_percent: float | None = None,
    sensitivity: Any = "balanced",
):
    """Find repeated pixelation grids on CUDA with the CPU detector's scoring."""

    if type(min_block) is not int or type(max_block) is not int or min_block < 2 or max_block < min_block:
        raise ValueError("block range must contain positive integer periods")
    from .frequency import get_sensitivity_calibration
    from .multi_pattern import MosaicCandidate, _component_boxes, _dedupe_mosaics, _fundamental_pitch
    from .types import Box

    cal = get_sensitivity_calibration(sensitivity)
    resolved_min_area = cal.mosaic_min_area_percent if min_area_percent is None else min_area_percent
    if not math.isfinite(resolved_min_area) or not 0.0 <= resolved_min_area <= 100.0:
        raise ValueError("min_area_percent must be in [0, 100]")
    ratio_thresh = cal.mosaic_ratio_threshold
    edge_thresh = cal.mosaic_edge_threshold
    grid_score_min = cal.mosaic_grid_score_min
    conf_min = cal.mosaic_confidence_min
    torch = _torch_cuda()

    with torch.inference_mode():
        image = _input_tensor(torch, frame_rgb)
        height, width = image.shape[:2]
        gray = _gray(torch, image)
        gray_cpu = gray.cpu().numpy()
        gx = torch.abs(torch.diff(gray, dim=1))
        gy = torch.abs(torch.diff(gray, dim=0))
        # One prefix sum per full gradient axis serves period ranking and final maps.
        prefix_x = torch.cumsum(gx, dim=1, dtype=torch.float64)
        prefix_y = torch.cumsum(gy, dim=0, dtype=torch.float64)

        rank_x = gx[::2, :]
        rank_y = gy[:, ::2]
        rank_pixels = max(rank_x.shape[0] * rank_x.shape[1], rank_y.shape[0] * rank_y.shape[1], 1)
        chunk_size = max(1, min(8, 3_500_000 // rank_pixels))
        x_periods: list[tuple[float, int]] = []
        y_periods: list[tuple[float, int]] = []
        for periods, gradient, prefix, axis, output in (
            (range(min_block, min(max_block, width - 2) + 1), gx, prefix_x, 1, x_periods),
            (range(min_block, min(max_block, height - 2) + 1), gy, prefix_y, 0, y_periods),
        ):
            period_values = list(periods)
            score_chunks = []
            for offset in range(0, len(period_values), chunk_size):
                chunk = period_values[offset:offset + chunk_size]
                score_chunks.append(
                    _batch_period_support(
                        torch,
                        gradient,
                        prefix,
                        chunk,
                        axis,
                        ratio_threshold=ratio_thresh,
                        edge_threshold=edge_thresh,
                    )
                )
            if score_chunks:
                supports = torch.cat(score_chunks).cpu().tolist()
                output.extend((float(score), period) for score, period in zip(supports, period_values) if score > 0.0)

        if not x_periods or not y_periods:
            return []
        x_periods.sort(reverse=True)
        y_periods.sort(reverse=True)
        x_selected: list[int] = []
        y_selected: list[int] = []
        for _, period in x_periods:
            if all(abs(period - prior) > 1 for prior in x_selected):
                x_selected.append(period)
            if len(x_selected) >= 9:
                break
        for _, period in y_periods:
            if all(abs(period - prior) > 1 for prior in y_selected):
                y_selected.append(period)
            if len(y_selected) >= 9:
                break

        x_maps = {
            period: _period_map(
                torch, gx, prefix_x, period, 1, height, width,
                ratio_threshold=ratio_thresh, edge_threshold=edge_thresh,
            )
            for period in x_selected
        }
        y_maps = {
            period: _period_map(
                torch, gy, prefix_y, period, 0, height, width,
                ratio_threshold=ratio_thresh, edge_threshold=edge_thresh,
            )
            for period in y_selected
        }
        minimum_area = width * height * resolved_min_area / 100.0
        candidates = []
        pair_values = [(bw, bh) for bw in x_selected for bh in y_selected]
        pair_chunk = 4
        for offset in range(0, len(pair_values), pair_chunk):
            current_pairs = pair_values[offset:offset + pair_chunk]
            grids = torch.stack([
                torch.maximum(x_maps[bw], y_maps[bh])
                for bw, bh in current_pairs
            ])
            masks = grids >= grid_score_min
            overlaps = torch.stack([
                (x_maps[bw] >= grid_score_min) & (y_maps[bh] >= grid_score_min)
                for bw, bh in current_pairs
            ])
            counts = overlaps.sum(dim=(1, 2)).cpu().tolist()
            row_presence = overlaps.any(dim=2).cpu().numpy()
            column_presence = overlaps.any(dim=1).cpu().numpy()
            for pair_index, ((block_w, block_h), count) in enumerate(
                zip(current_pairs, counts)
            ):
                is_fine_pair = max(block_w, block_h) <= 8
                if is_fine_pair:
                    two_axis_ratio = 0.01 if cal.preset == "aggressive" else 0.02
                else:
                    two_axis_ratio = 0.015 if cal.preset == "aggressive" else 0.025
                if count < max(1, int(minimum_area * two_axis_ratio)):
                    continue
                active_rows = np.flatnonzero(row_presence[pair_index])
                active_columns = np.flatnonzero(column_presence[pair_index])
                if active_rows.size == 0 or active_columns.size == 0:
                    continue
                y0 = max(0, int(active_rows[0]) - block_h)
                y1 = min(height, int(active_rows[-1]) + block_h + 1)
                x0 = max(0, int(active_columns[0]) - block_w)
                x1 = min(width, int(active_columns[-1]) + block_w + 1)
                compact_mask = _binary_closing_gpu(torch, masks[pair_index, y0:y1, x0:x1], 3)
                support_pixels = int(compact_mask.sum().item())
                if support_pixels == 0 or support_pixels < minimum_area * 0.22:
                    continue
                compact = compact_mask.to(device="cpu", dtype=torch.uint8).numpy().astype(bool, copy=False)
                grid_score = grids[pair_index]
                overlap_map = overlaps[pair_index]
                for cx0, cy0, cx1, cy1, fill in _component_boxes(compact):
                    box_x0, box_y0 = x0 + cx0, y0 + cy0
                    box_x1, box_y1 = x0 + cx1, y0 + cy1
                    area = (box_x1 - box_x0) * (box_y1 - box_y0)
                    if area < minimum_area or fill < 0.22:
                        continue
                    both_count = int(overlap_map[box_y0:box_y1, box_x0:box_x1].sum().item())
                    if float(both_count) < max(1.0, area * two_axis_ratio):
                        continue
                    region_score = float(grid_score[box_y0:box_y1, box_x0:box_x1].mean().item())
                    confidence = float(np.clip((region_score - (grid_score_min - 0.26)) / 1.35, 0.0, 1.0))
                    if confidence < conf_min:
                        continue
                    pad_x, pad_y = block_w // 2, block_h // 2
                    core = gray_cpu[box_y0:box_y1, box_x0:box_x1]
                    ty = min(block_h // 2, core.shape[0] // 5) if core.shape[0] >= 20 else 0
                    tx = min(block_w // 2, core.shape[1] // 5) if core.shape[1] >= 20 else 0
                    core_inner = core[ty : core.shape[0] - ty, tx : core.shape[1] - tx]
                    eff_w = (
                        _fundamental_pitch(np.median(np.abs(np.diff(core_inner, axis=1)), axis=0), block_w, min_block=min_block)
                        if core_inner.shape[1] >= 8
                        else block_w
                    )
                    eff_h = (
                        _fundamental_pitch(np.median(np.abs(np.diff(core_inner, axis=0)), axis=1), block_h, min_block=min_block)
                        if core_inner.shape[0] >= 8
                        else block_h
                    )
                    box = Box(
                        float(max(0, box_x0 - pad_x)),
                        float(max(0, box_y0 - pad_y)),
                        float(min(width, box_x1 + pad_x)),
                        float(min(height, box_y1 + pad_y)),
                    )
                    artifact_type = "mosaic_fine" if max(eff_w, eff_h) <= 8 else "mosaic_coarse"
                    candidates.append(MosaicCandidate(box, eff_w, eff_h, confidence, artifact_type))
        return _dedupe_mosaics(candidates)[:32]


def _uniform_torch(torch, image, size: int):
    radius = size // 2
    padded = torch.nn.functional.pad(image[None, None], (radius, radius, radius, radius), mode="reflect")
    return torch.nn.functional.avg_pool2d(padded, kernel_size=size, stride=1)[0, 0]


def _median(torch, values):
    return float(torch.quantile(values.reshape(-1), 0.5, interpolation="midpoint").item())


def detect_subject_torso_blur_gpu(
    frame_rgb: Any,
    face_boxes: Sequence[Any],
    *,
    exclude_boxes: Sequence[Any] = (),
    min_area_percent: float = 0.40,
):
    """Detect torso-zone blur using CUDA Laplacian statistics and morphology."""

    if not face_boxes:
        return []
    if not math.isfinite(min_area_percent) or not 0.0 <= min_area_percent <= 100.0:
        raise ValueError("min_area_percent must be in [0, 100]")
    torch = _torch_cuda()
    from .multi_pattern import BlurCandidate, _box_iou, _component_boxes
    from .types import Box

    with torch.inference_mode():
        image = _input_tensor(torch, frame_rgb)
        height, width = image.shape[:2]
        gray = _gray(torch, image)
        lap = torch.abs(
            4.0 * gray
            - torch.roll(gray, 1, dims=0)
            - torch.roll(gray, -1, dims=0)
            - torch.roll(gray, 1, dims=1)
            - torch.roll(gray, -1, dims=1)
        )
        lap[0, :] = lap[-1, :] = 0.0
        lap[:, 0] = lap[:, -1] = 0.0
        lap_rms = torch.sqrt(torch.clamp_min(_uniform_torch(torch, lap * lap, 15), 0.0))

        excluded = torch.zeros((height, width), device=gray.device, dtype=torch.bool)
        for box in (*face_boxes, *exclude_boxes):
            try:
                clipped = box.clamped(width, height)
            except ValueError:
                continue
            x0, y0, x1, y1 = map(int, (clipped.x0, clipped.y0, clipped.x1, clipped.y1))
            excluded[y0:y1, x0:x1] = True

        minimum_area = width * height * min_area_percent / 100.0
        results: list[BlurCandidate] = []
        for face in face_boxes:
            try:
                f = face.clamped(width, height)
            except ValueError:
                continue
            fw = f.x1 - f.x0
            fh = f.y1 - f.y0
            if fw < 24 or fh < 24:
                continue
            cx = 0.5 * (f.x0 + f.x1)
            partial_top_face = f.y0 < height * 0.28 or fh < height * 0.24
            sy0 = min(height - 1, int(round(f.y1 + fh * 0.05)))
            sy1 = min(height, int(round(f.y1 + fh * 2.85)))
            if partial_top_face:
                sy1 = height
                half_width = max(fw * 1.15, width * 0.14)
            else:
                half_width = fw * 1.15
            sx0 = max(0, int(round(cx - half_width)))
            sx1 = min(width, int(round(cx + half_width)))
            if sy1 - sy0 < 32 or sx1 - sx0 < 32:
                continue

            ref_x0 = max(0, int(round(cx - fw * 1.65)))
            ref_x1 = min(width, int(round(cx + fw * 1.65)))
            ref_y0 = max(0, int(round(f.y0)))
            ref_y1 = sy1
            ref_patch = lap_rms[ref_y0:ref_y1, ref_x0:ref_x1]
            ref_valid = ~excluded[ref_y0:ref_y1, ref_x0:ref_x1]
            if not bool(ref_valid.any().item()):
                continue
            sharp_ref = float(torch.quantile(ref_patch[ref_valid], 0.82).item())
            if sharp_ref < 3.0:
                continue

            sub_lap = lap_rms[sy0:sy1, sx0:sx1]
            sub_excluded = excluded[sy0:sy1, sx0:sx1]
            low = (sub_lap < sharp_ref * 0.48) & ~sub_excluded
            low = _binary_opening_gpu(torch, low, 5)
            low = _binary_closing_gpu(torch, low, 15)
            support_pixels = int(low.sum().item())
            if support_pixels == 0 or support_pixels < minimum_area * 0.42:
                continue
            compact = low.to(device="cpu", dtype=torch.uint8).numpy().astype(bool, copy=False)
            for bx0, by0, bx1, by1, fill in _component_boxes(compact):
                area = (bx1 - bx0) * (by1 - by0)
                if area < minimum_area or fill < 0.42:
                    continue
                gx0, gy0, gx1, gy1 = sx0 + bx0, sy0 + by0, sx0 + bx1, sy0 + by1
                inside_median = _median(torch, lap_rms[gy0:gy1, gx0:gx1])
                bcx = 0.5 * (gx0 + gx1)
                center_tolerance = max(fw * 0.95, width * 0.14) if partial_top_face else fw * 0.90
                if abs(bcx - cx) > center_tolerance:
                    continue
                ratio = sharp_ref / max(inside_median, 0.25)
                if ratio < 1.95:
                    continue
                confidence = float(np.clip((ratio - 1.65) / 3.5, 0.25, 1.0))
                results.append(BlurCandidate(Box(float(gx0), float(gy0), float(gx1), float(gy1)), confidence))

        deduped: list[BlurCandidate] = []
        for item in sorted(results, key=lambda candidate: (-candidate.confidence, -candidate.box.area)):
            if any(_box_iou(item.box, prior.box) >= 0.45 for prior in deduped):
                continue
            deduped.append(item)
        return deduped


def detect_localized_blur_gpu(
    frame_rgb: Any,
    *,
    exclude_boxes: Sequence[Any] = (),
    min_area_percent: float | None = None,
    sensitivity: Any = "balanced",
):
    """Find spatially bounded low-detail regions using CUDA filtering and RMS Laplacians."""

    from .frequency import get_sensitivity_calibration

    cal = get_sensitivity_calibration(sensitivity)
    resolved_min_area = cal.blur_min_area_percent if min_area_percent is None else min_area_percent
    if not math.isfinite(resolved_min_area) or not 0.0 <= resolved_min_area <= 100.0:
        raise ValueError("min_area_percent must be in [0, 100]")
    torch = _torch_cuda()
    from .multi_pattern import BlurCandidate, _box_iou, _component_boxes
    from .types import Box

    with torch.inference_mode():
        image = _input_tensor(torch, frame_rgb)
        height, width = image.shape[:2]
        gray = _gray(torch, image)
        gx = torch.nn.functional.pad(torch.abs(torch.diff(gray, dim=1)), (1, 0, 0, 0))
        gy = torch.nn.functional.pad(torch.abs(torch.diff(gray, dim=0)), (0, 0, 1, 0))
        gradient = torch.sqrt(gx * gx + gy * gy)
        lap_kernel = torch.tensor(
            ((0.0, -1.0, 0.0), (-1.0, 4.0, -1.0), (0.0, -1.0, 0.0)),
            device=gray.device,
            dtype=gray.dtype,
        ).view(1, 1, 3, 3)
        laplacian = torch.abs(torch.nn.functional.conv2d(gray[None, None], lap_kernel, padding=1))[0, 0]
        laplacian[0, :] = laplacian[-1, :] = 0.0
        laplacian[:, 0] = laplacian[:, -1] = 0.0
        gradient_scales = [_uniform_torch(torch, gradient, size) for size in (7, 15, 31)]
        squared_laplacian = laplacian * laplacian
        lap_scales = [torch.sqrt(torch.clamp_min(_uniform_torch(torch, squared_laplacian, size), 0.0)) for size in (7, 15, 31)]
        gradient_reference = max(_median(torch, value) for value in gradient_scales)
        lap_reference = max(_median(torch, value) for value in lap_scales)
        if gradient_reference < 1.0 or lap_reference < 1.0:
            return []

        grad_norm = torch.median(torch.stack([value / gradient_reference for value in gradient_scales]), dim=0).values
        lap_norm = torch.median(torch.stack([value / lap_reference for value in lap_scales]), dim=0).values
        detail = torch.sqrt(torch.clamp_min(grad_norm * lap_norm, 0.0))
        frame_median = _median(torch, detail)
        local_context = _uniform_torch(torch, detail, max(31, (min(height, width) // 10) | 1))
        global_factor = cal.blur_global_factor
        local_factor = cal.blur_local_factor
        global_low = (detail < max(0.035, frame_median * global_factor)) & (
            detail < torch.maximum(torch.tensor(frame_median * (global_factor + 0.10), device=gray.device), local_context * (local_factor + 0.03))
        )
        local_low = (detail < local_context * local_factor) & (
            local_context >= max(0.15, frame_median * 0.85)
        ) & (detail < max(0.65, frame_median * (local_factor + 0.18)))
        low_detail = global_low | local_low
        excluded = torch.zeros((height, width), device=gray.device, dtype=torch.bool)
        for box in exclude_boxes:
            try:
                clipped = box.clamped(width, height)
            except ValueError:
                continue
            x0, y0, x1, y1 = map(int, (clipped.x0, clipped.y0, clipped.x1, clipped.y1))
            excluded[y0:y1, x0:x1] = True
        low_detail &= ~excluded
        minimum_area = width * height * resolved_min_area / 100.0
        low_detail = _binary_opening_gpu(torch, low_detail, 3)
        low_detail = _binary_closing_gpu(torch, low_detail, 9)
        support_pixels = int(low_detail.sum().item())
        if support_pixels == 0 or support_pixels < minimum_area * 0.48:
            return []
        compact_mask = low_detail.to(device="cpu", dtype=torch.uint8).numpy().astype(bool, copy=False)
        candidates: list[BlurCandidate] = []
        for x0, y0, x1, y1, fill in _component_boxes(compact_mask):
            box_area = (x1 - x0) * (y1 - y0)
            if box_area < minimum_area or fill < 0.48:
                continue
            pad = max(8, int(min(28, min(x1 - x0, y1 - y0) * 0.10)))
            ox0, oy0 = max(0, x0 - pad), max(0, y0 - pad)
            ox1, oy1 = min(width, x1 + pad), min(height, y1 + pad)
            outer_values = detail[oy0:oy1, ox0:ox1]
            ring_mask = torch.ones_like(outer_values, dtype=torch.bool)
            ring_mask[y0 - oy0:y1 - oy0, x0 - ox0:x1 - ox0] = False
            if bool(excluded[oy0:oy1, ox0:ox1].any().item()):
                ring_mask &= ~excluded[oy0:oy1, ox0:ox1]
            inside_energy = _median(torch, detail[y0:y1, x0:x1])
            outside_values = outer_values[ring_mask]
            outside_energy = _median(torch, outside_values) if outside_values.numel() else 0.0
            if outside_energy < max(frame_median * 0.55, inside_energy * cal.blur_outside_ratio_min):
                continue
            strip = max(2, min(8, pad))
            sides = (
                detail[max(0, y0 - strip):min(height, y0 + strip), x0:x1],
                detail[max(0, y1 - strip):min(height, y1 + strip), x0:x1],
                detail[y0:y1, max(0, x0 - strip):min(width, x0 + strip)],
                detail[y0:y1, max(0, x1 - strip):min(width, x1 + strip)],
            )
            side_contrasts = [_median(torch, side) for side in sides if side.numel()]
            strong_sides = sum(value >= max(inside_energy * cal.blur_side_contrast_factor, frame_median * 0.30) for value in side_contrasts)
            if strong_sides < 2:
                continue
            confidence = float(np.clip((outside_energy / max(inside_energy, 0.015) - (cal.blur_outside_ratio_min - 0.25)) / 3.0, 0.0, 1.0))
            candidates.append(BlurCandidate(Box(float(x0), float(y0), float(x1), float(y1)), confidence))

        result: list[BlurCandidate] = []
        for item in sorted(candidates, key=lambda candidate: (-candidate.confidence, -candidate.box.area)):
            if any(_box_iou(item.box, prior.box) >= 0.50 for prior in result):
                continue
            result.append(item)
        return result
