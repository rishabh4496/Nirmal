# Wave 7 FIX-3: Instant Frame Hot-Path Warm Engines & Workflow Modes

## Summary
- **Branch:** `t3/wave-7-fix-3-instant-frame-hot-path-warm`
- **Exclusive file scope modified/created:**
  - `nirmal-core/nirmal/api/preview.py`
  - `nirmal-core/nirmal/api/app.py`
  - `nirmal-core/tests/test_wave7_instant_frame_hotpath.py`
  - `docs/handoffs/s7-instant-frame-hotpath.md`

## Key Changes
1. **Warm resident GPU engines inside `_WarmPreviewSession` (`preview.py`):**
   - Cached `KiyoV4WorkerClient(..., keep_loaded=True)`, persistent `LtxWorkerDaemon` (`client.persistent_session()`), `BlurRestorerClient`, and `FaceRestorerClient` (passing `restoration_roots()` / matching `checkpoint_dir` via `inspect.signature` when supported).
   - Evicts/closes cleanly on config/root/backend change, CUDA OOM, `/unload`, `_WARM_SESSION.close()`, and `shutdown_preview_resources()`.
   - Uses `_close_engine()` supporting both `close()` (added by FIX-1) and `release()`.
2. **Fast GPU RF-DETR coverage + per-region clustering + single coverage pass per request (`preview.py`):**
   - Added guarded `from nirmal.scanner import detector; getattr(detector, "detect_mosaic_regions_fast", None)` hook (activates automatically once FIX-1 is merged, passing warm LTX daemon + `restoration_roots()`), capturing both boxes and optional segmentation masks.
   - Removed CPU `detect_mosaic_blocks` `[:4]` truncation: consolidates overlapping boxes and retains up to `16` candidates.
   - Restores distant non-overlapping regions (`gap_px=48`) as separate tight clusters (`_cluster_region_indices`) instead of merging into a tall smudged strip.
   - Removed full-frame CUDA upload/download from `_composite_ws_roi_with_feather`; composites strictly on CPU slice and multiplies feather alpha with upsampled RF-DETR segmentation masks when present.
   - Computes `(active_boxes, active_masks, brush_mask, detector_used)` once per `request_seq` in `run_request` and shares it across Tier 1 and Tier 2.
3. **Workflow mode fixes (`preview.py`):**
   - **Demosaic:** Fixed `_is_missing_kiyo_v4_weights()` normalization so `"Kiyo v4 restorer weights..."` matches; removed synthetic 12×12 reanchor grid fallback and raises `_PreviewFault(503, "weights_missing", ...)` instead. When `tiers == [1, 2]` and `kiyo-ltx-v1.2` is selected, Tier 1 reports `model_used="kiyo-v4"` and Tier 2 reports `model_used="kiyo-ltx-v1.2"`; Tier 1 failure still attempts Tier 2.
   - **Deblur:** `mode == "deblur"` with `coverage_mode == "auto_spans"` and empty localized blur detections falls back to full-frame Restormer deblur and reports `engine_used`, `fallback_used=True`, and `preview_note`.
   - **Upscale:** Passes `runtime` cleanly, caches Tier 1's RGB output for Tier 2 when `mode == "upscale"` (encoding Tier 2 lossless WebP without running the upscaler twice), and reports `engine_used` / `fallback_used` on fallback.
   - **Subtitles:** `mode == "subtitle"` raises actionable `_PreviewFault(503, "subtitle_weights_missing", ...)` when Whisper checkpoints are missing; overlay mode attaches `subtitle_status` and `preview_note`.
   - **Convert:** Added `_normalize_convert_settings_dict()` so partial WS/HTTP payloads (e.g. `{"codec":"h264","rate_mode":"crf","crf":22}`) default `bit_depth=8` (and missing `crf`/`target_size_percent`) before `ConvertSettings.model_validate`, and surfaces the real failure detail.
4. **Honest errors, WS metadata, locks, and `app.py`:**
   - Added `_classify_render_error()` mapping `ltx_python_missing`, `weights_missing`, `cuda_oom`, `non_commercial_acceptance_required`, `subtitle_weights_missing`, and `convert_preview_failed`.
   - Extended `_build_ws_header()` with optional `model_used`, `engine_used`, `detected_regions`, `fallback_used`, `preview_note`, `subtitle_status` (emitted only when non-`None`; all existing required keys unchanged).
   - Split GPU inference lock (`_acquire_gpu_lock`) from `_CACHE.lock` with cancellation checks before acquiring.
   - Cached `PIL.features.check("webp")` once at module level (`_WEBP_AVAILABLE`).
   - Replaced `len(json.dumps(...))` cache size estimation with `_estimate_result_bytes()`.
   - Moved `_local_video_path()` off the async event loop via `asyncio.to_thread(...)`.
   - Updated `app._weight_root_candidates()` to delegate to `_root_runtime().restoration_roots()`.

## Measured Results (RTX 4070 + `F:\sample mosaic\First video mosaic revised.mp4`, frame 30, 1280×720)
Command:
```powershell
$env:PYTHONPATH = "F:\T3-worktrees\Nirmal\t3-9d226611-8206cfaa8894fe69\nirmal-core"
F:\Nirmal\.venv\Scripts\python.exe -c "..."
```
Exit code: `0`

| Metric | Before / Cold | After / Warm | Result |
| --- | --- | --- | --- |
| `kiyo-v4` Tier 1 (2 separate clusters: `(560, 71, 705, 228)` & `(480, 576, 580, 720)`) | `3136.8 ms` (cold) | `208.9 ms` (warm) | **15.0× faster** |
| Mosaic region clustering | Merged tall strip | `clusters=[[0], [1]]` | Per-region tight crops |
| CPU slice composite (`_composite_ws_roi_with_feather`) | Full-frame CUDA upload/download | `2.74 ms` (CPU slice) | Zero full-frame transfer |
| Result byte-size estimate (2 MB base64 string) | `3.069 ms` (`json.dumps`) | `0.0142 ms` (`_estimate_result_bytes`) | **216× faster** |
| CPU fallback mosaic scan (pre-FIX-1 merge) | Duplicate scan per tier (~5.4 s total) | `2686.4 ms` once per `request_seq` | 50% eliminated now; GPU RF-DETR activates automatically after FIX-1 merge |
| `_WEBP_AVAILABLE` | Checked every encode | `True` (cached once at import) | Cached |

Note: `LocalRuntime().ltx_python()` was `None` in the default standalone environment (no Model Hub manifest configured), so live LTX daemon timing requires a Model Hub-adopted LTX worker Python.

## Test Results
1. `F:\Nirmal\.venv\Scripts\python.exe -m pytest nirmal-core/tests/test_wave7_instant_frame_hotpath.py nirmal-core/tests/test_m2_demosaic_verifier_preview.py -v --tb=short`
   - Exit code: `0` (`17 passed, 1 warning in 3.29s`)
2. `F:\Nirmal\.venv\Scripts\python.exe -m pytest nirmal-core/tests/test_preview_api.py nirmal-core/tests/test_preview_lifecycle_smoke.py nirmal-core/tests/test_preview_media_and_instant.py nirmal-core/tests/test_preview_all_models_and_playback_fixes.py nirmal-core/tests/test_instant_frame_decode_root_causes.py nirmal-core/tests/test_instant_frame_ws_v2.py nirmal-core/tests/test_wave2_api_preview_integration.py nirmal-core/tests/test_api_v2_weight_roots.py -q --tb=short`
   - Exit code: `1` (`5 failed, 107 passed, 1 skipped, 1 warning in 29.67s`)
   - **Pre-existing out-of-scope test updates needed by lead after merge** (none modified because they lie outside FIX-3 exclusive file scope):
     - `nirmal-core/tests/test_instant_frame_ws_v2.py` (3 tests): `ALLOWED_HEADER_KEYS` rejects the new optional metadata fields `model_used`, `engine_used`, and `detected_regions` required by FIX-3.
     - `nirmal-core/tests/test_wave2_api_preview_integration.py::test_ws_tier1_uses_prior_demosaic_rescue_when_kiyo_v4_weights_are_missing`: asserts the removed Wave 2 synthetic 12×12 reanchor grid fallback instead of `_PreviewFault(503, 'weights_missing', ...)`.
     - `nirmal-core/tests/test_api_v2_weight_roots.py::test_weight_roots_read_kukkiri_then_nirmal_roots_and_dedupe`: asserts non-existent `tmp_path` directories are returned, whereas `_root_runtime().restoration_roots()` filters to existing directories (`_is_dir`).
