# Handoff: `s1-scanner-roi` (SA-11-AG2A)

- **Branch / Worktree:** `t3/sa-11-ag2a-stage-1-scanner-calibration` (`F:\T3-worktrees\Nirmal\t3-20d66121-cfb85b6d178d4d04`)
- **Stage:** Stage 1 (`s1-scanner-roi`)
- **Status:** COMPLETE (pending host-env `torch` / `scipy` / `av` runtime pass during Stage 5 GPU lock verification)

## Owned Files Changed / Created
- [frequency.py](file:///F:/T3-worktrees/Nirmal/t3-20d66121-cfb85b6d178d4d04/nirmal-core/nirmal/scanner/frequency.py) — Sensitivity calibration presets, aliases, structure-tensor blur classification, and global frame blur assessment.
- [multi_pattern.py](file:///F:/T3-worktrees/Nirmal/t3-20d66121-cfb85b6d178d4d04/nirmal-core/nirmal/scanner/multi_pattern.py) — Preset-calibrated mosaic & localized/motion blur detection, fundamental pitch recovery for 4–8px fine grids, pure-NumPy morphology fallbacks, and artifact classification on candidates.
- [grouping.py](file:///F:/T3-worktrees/Nirmal/t3-20d66121-cfb85b6d178d4d04/nirmal-core/nirmal/scanner/grouping.py) — 3 explicit coverage modes (`auto_spans`, `manual_brush`, `full_frame`), span include/exclude toggles, brush stroke rasterization with erase ordering, `bbox_track` interpolation, and pure-NumPy SAD block-matching `optical_flow` propagation.
- [scan.py](file:///F:/T3-worktrees/Nirmal/t3-20d66121-cfb85b6d178d4d04/nirmal-core/nirmal/scanner/scan.py) — End-to-end dispatch for `auto_spans`, `manual_brush`, and `full_frame` coverage modes plus preset-calibrated smudge confidence thresholds.
- [roi.py](file:///F:/T3-worktrees/Nirmal/t3-20d66121-cfb85b6d178d4d04/nirmal-core/nirmal/restore/roi.py) — `pad_and_snap_crop_rect` (default `48px` pad, stride + LCM `mosaic_pitch` snapping, frame-bound clamping), `mosaic_pitch` support in `compute_window_crop_rect`, 2D raised-cosine + truncated Gaussian feather masks/windows, and zero-copy PyTorch `[B, 3, H, W]` / `[3, H, W]` tensor compositing alongside legacy NumPy RGB paths.
- [test_scanner_coverage_and_roi_feather.py](file:///F:/T3-worktrees/Nirmal/t3-20d66121-cfb85b6d178d4d04/nirmal-core/tests/test_scanner_coverage_and_roi_feather.py) — New unit & integration tests covering presets, fine mosaic pitch accuracy, defocus/motion blur classification, all 3 coverage modes, ROI snapping, and feather continuity.
- [s1-scanner-roi.md](file:///F:/T3-worktrees/Nirmal/t3-20d66121-cfb85b6d178d4d04/docs/handoffs/s1-scanner-roi.md) — This handoff report.

## Summary of Changes

### 1. Stage-1 Scanner Recalibration (`frequency.py`, `multi_pattern.py`)
- Added `SensitivityPreset(str, Enum)` (`LOW`, `BALANCED`, `NORMAL`, `AGGRESSIVE`, `HIGH`), `SensitivityCalibration`, `SENSITIVITY_CALIBRATIONS`, `normalize_sensitivity()`, and `get_sensitivity_calibration()`.
- Widened `Sensitivity` literal to `Literal["low", "normal", "balanced", "high", "aggressive"]`, preserving exact legacy limits for `"normal"`/`"balanced"` (`0.35` / `0.45`) and `"high"`/`"aggressive"` (`0.55` / `0.65`) and rejecting unknown presets with `ValueError`.
- Added 2D gradient structure-tensor `classify_blur_artifact()` (`"motion_blur"` with `directional_coherence` and `motion_angle_deg` vs `"defocus_blur"`) and `assess_frame_blur()` with calibrated Laplacian variance, FFT high-frequency ratio, and motion-blur directional coherence gates.
- Extended `MosaicCandidate` (default `artifact_type="mosaic_coarse"`) and `BlurCandidate` (default `artifact_type="defocus_blur"`, `directional_coherence=0.0`, `motion_angle_deg=None`) and `FrequencyCollapseEvidence` (defaulted fields) for full backward compatibility.
- Added directional gradient imbalance channel in `detect_localized_blur()` so subtle 1D horizontal/vertical motion blur patches are caught alongside isotropic defocus blur while requiring two-sided local ring contrast to suppress sharp texture false positives.
- Added unpadded component-core `_fundamental_pitch()` using lower-quartile peak edge strength (`p25 >= 2.0`) and flat interior median (`int_med <= 0.5`) so fine 4px, 6px, and 8px mosaics snap cleanly to their fundamental block pitch instead of 2x/3x harmonics, without reducing true 16px coarse mosaics.
- Added pure-NumPy separable morphology fallbacks (`_binary_closing_3x3`, `_binary_opening_3x3`, `_binary_closing_k`) when SciPy is unavailable.

### 2. Three Explicit Coverage Modes (`grouping.py`, `scan.py`)
- **`auto_spans`:** Existing coarse-to-fine detection + hysteresis temporal smoothing + new `apply_span_toggles(include_span_ids, exclude_span_ids)` where excludes take precedence and `clean_passthrough` spans remain intact.
- **`manual_brush`:** Implemented `brush_stroke_to_box()`, `rasterize_brush_strokes_mask()` (polyline distance rasterization respecting `erase` order), `propagate_brush_bbox()` (hold or linear interpolation across matching `stroke_id` anchors), `propagate_brush_optical_flow()` (deterministic pure-NumPy coarse-to-fine SAD block matching forward & backward across frames, falling back to anchor hold when frames are unavailable), and `manual_brush_strokes_to_spans()`.
- **`full_frame`:** Implemented `build_full_frame_spans()` emitting full-frame `[0, 0, width, height]` restoration spans across `[start_frame, end_frame]` split strictly at hard cuts, with zero `clean_passthrough` spans inside the selected range.
- Wired `coverage_mode`, `manual_brush_strokes`, `span_include_ids`, `span_exclude_ids`, `full_frame_start`, `full_frame_end`, `full_frame_kind`, and `brush_frames` into `scan_video()` with full backward compatibility when omitted.

### 3. Padded Stride-Snapped ROI & 2D Feather Blending (`roi.py`)
- Added `pad_and_snap_crop_rect()` (default `pad_px=48`, `stride=16`, optional `mosaic_pitch: int | tuple[int, int] | None`) snapping origin and extent to `lcm(stride, pitch_axis)` clamped safely within frame bounds.
- Extended `compute_window_crop_rect()` with optional `mosaic_pitch` parameter.
- Extended `build_feather_mask()` with `mode="raised_cosine" | "gaussian"` and optional `sigma_px`, and added `build_2d_raised_cosine_window()`.
- Added zero-copy PyTorch tensor counterparts (`build_feather_mask_torch`, `build_2d_raised_cosine_window_torch`, `composite_crop_into_frame_torch`) supporting `[B, 3, H, W]` and `[3, H, W]` on CPU or CUDA without CPU round-trips; `composite_crop_into_frame()` dispatches automatically when given a PyTorch tensor while keeping strict legacy NumPy `uint8 (H, W, 3)` validation and bit-for-bit outside preservation.

## Verification Results

### 1. Syntax Compilation (Python 3.12.10)
Command:
```powershell
py -3.12 -m py_compile nirmal-core\nirmal\scanner\frequency.py nirmal-core\nirmal\scanner\multi_pattern.py nirmal-core\nirmal\scanner\grouping.py nirmal-core\nirmal\scanner\scan.py nirmal-core\nirmal\restore\roi.py nirmal-core\tests\test_scanner_coverage_and_roi_feather.py
```
- **Exit code:** `0`

### 2. Runtime Environment Notes
- `py -3.12` and `F:\Nirmal\.venv` have no `numpy`, `scipy`, `torch`, `pytest`, or `av` installed on this host.
- `py -3.10` has `numpy 2.2.6`, `pydantic 2.14.4`, and `pytest 9.2.0` (no `scipy`, `torch`, or `av`). Because `pytest 9.2.0` hits an internal `NodeId._str_cache` incompatibility on Python 3.10.0 and `nirmal.core.store` imports Python 3.11+ `datetime.UTC` / `typing.Self`, tests were executed via `py -3.10` with a temporary in-memory compat shim (`datetime.UTC`, `typing.Self`, lightweight `pytest` runner). Zero repo files were altered for Python 3.10.

### 3. Test Execution & Measured Outputs
- `nirmal-core/tests/test_scanner_coverage_and_roi_feather.py`: **18 passed, 1 skipped (`torch unavailable`), 0 failed**
- `nirmal-core/tests/test_scanner_phase2_regressions.py`: **2 passed, 0 skipped, 0 failed**
- Additional legacy ROI/grouping/pitch regressions: **ALL PASSED**
  - `bs=4 balanced`: `(4x4) mosaic_fine conf=0.134 ov=0.900`
  - `bs=4 aggressive`: `(4x4) mosaic_fine conf=0.107 ov=1.000`
  - `bs=6 balanced`: `(6x6) mosaic_fine conf=0.272 ov=0.906`
  - `bs=6 aggressive`: `(6x6) mosaic_fine conf=0.149 ov=1.000`
  - `bs=8 balanced`: `(8x8) mosaic_fine conf=0.157 ov=1.000`
  - `bs=8 aggressive`: `(8x8) mosaic_fine conf=0.273 ov=1.000`
  - `bs=16 balanced`: `(16x16) mosaic_coarse conf=0.438 ov=1.000`
  - `bs=16 aggressive`: `(16x16) mosaic_coarse conf=0.371 ov=1.000`

## Pending / Open Adjustments for Integration Gate
- Re-run `pytest nirmal-core/tests/test_scanner_coverage_and_roi_feather.py nirmal-core/tests/test_multi_pattern_detector.py nirmal-core/tests/test_restore_stage.py nirmal-core/tests/test_scanner_grouping_hardening.py nirmal-core/tests/test_scanner_phase2_regressions.py` once the full Python 3.12 CUDA environment (`torch`, `scipy`, `av`, `pytest`) is provisioned — specifically to exercise `test_torch_zero_copy_tensor_feather_compositing` on CUDA and SciPy/PyAV parity paths.
- Sibling worktree note: `nirmal/verifier/rfdetr.py` currently validates `_SUPPORTED_SENSITIVITIES = {"normal", "high"}`; widen it there if callers pass `"low"`, `"balanced"`, or `"aggressive"` into the verifier (outside `s1-scanner-roi` file scope).
