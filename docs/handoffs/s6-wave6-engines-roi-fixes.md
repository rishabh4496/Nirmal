# Wave 6 Specialist Engines, LTX Safety, Cleanup & ROI Feathering Fixes

Branch: `t3/wave-6-fix-gfpgan-blend-gpen-scrfd-onnx`
Agent: `W6-FIX-HELIUM-1`
Hardware: `NVIDIA GeForce RTX 4070` (`torch.cuda.is_available() == True`)

## Summary of Implemented Fixes (`W6-ENG-01`..`W6-ENG-09`)

1. **`W6-ENG-01` — GFPGAN `[0, 1]` Blend Bug** (`nirmal-core/nirmal/engines/face_restorer.py`)
   - Saved `source_01 = tensor` before scaling `model_input = tensor * 2.0 - 1.0` for signed-range backends (`codeformer`, `gfpgan`).
   - Passed `model_input` to both the initial `_invoke` call and the FP16-to-FP32 retry path.
   - Blended GFPGAN `out_f32` (`[0, 1]`) against `source_01` (`[0, 1]`) and applied `.clamp(0.0, 1.0).mul(255.0)`.

2. **`W6-ENG-02` — `gpen_onnx` Batch-1, Contiguity, Dtype & CUDA Provider Gating** (`nirmal-core/nirmal/engines/face_restorer.py`)
   - `_effective_batch_size` returns `1` for `"gpen_onnx"` when the ONNX input dim 0 is static integer `1` (matching `GPEN-BFR-256.onnx` / `GPEN-BFR-1024.onnx`).
   - Casts `model_input.contiguous().detach().cpu().numpy()` via `np.ascontiguousarray(...)` to the ONNX input tensor's expected NumPy dtype (`float32`, `float16`, `float64`, `uint8`).
   - Gates `CUDAExecutionProvider` on `selected_device.type == "cuda"` and calls `ort.preload_dlls(cuda=True, cudnn=True)` before creating CUDA `InferenceSession`.

3. **`W6-ENG-03` — SCRFD RGB Order & Numeric `det_10g.onnx` Heads** (`nirmal-core/nirmal/engines/face_identity.py`)
   - Fixed channel flip in `Scrfd5PtDetector.detect_all` so `color_order == "BGR"` flips to RGB (`model[..., ::-1]`) and `"RGB"` stays RGB before `(rgb - 127.5) / 128.0`.
   - Added shape-based head fallback for numeric output names (such as InsightFace `buffalo_l/det_10g.onnx`: `'448', '471', '494', '451', '474', '497', '454', '477', '500'`), mapping by spatial cell counts across strides `(8, 16, 32)` with consistent anchor count and last dimension `{1: score, 4: bbox, 10: kps}`.
   - Raises `ValueError` when outputs cannot be unambiguously mapped instead of silently returning `[]`.

4. **`W6-ENG-04` — LTX 90% 6 GiB Low-VRAM Cap** (`nirmal-core/nirmal/engines/ltx_subprocess_entry.py`)
   - Updated `_apply_low_vram_cap` to cap at `round(min(5.4, 0.90 * max(total_gb, 0.1)), 4)` with `min(0.90, cap_gb / max(total_gb, 0.1))` so a 6 GiB RTX 3060 never exceeds `90%` (`5.4 GiB`).
   - Gated automatic `_apply_low_vram_cap` invocation (and daemon-reuse `runtime["vram_cap_gb"]`) on `gpu_memory_cap_percent is None`.

5. **`W6-ENG-05` — LTX Worker `Callable` Import & Exception Preservation** (`nirmal-core/nirmal/engines/ltx_worker.py`)
   - Added missing `Callable` (to `collections.abc`) and `sys` imports.
   - In `LtxWorkerClient.restore` `finally:`, only raises `CLEANUP_FAILED` when `sys.exc_info()[1] is None`; when an original exception (`TIMEOUT`, `CANCELLED`, `SUBPROCESS_FAILED`, etc.) is active, logs a warning and preserves the original exception.

6. **`W6-ENG-06` — BlurRestorer Context Manager, VRAM Cleanup & Tiny-Crop Fallback** (`nirmal-core/nirmal/engines/blur_restorer.py`)
   - Added explicit `self._closed = False` in `BlurRestorerClient.__init__` and updated `__enter__` so `with BlurRestorerClient() as client:` works cleanly in `_fallback_mode` and rejects reuse after `close()`.
   - Guarded `restore_blur_crop` against use after `close()`.
   - Updated `close()` to mark `_closed = True`, drop descriptors/checkpoints, run `gc.collect()`, and call `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()` when CUDA is available.
   - Forwarded `edge_strength`, `edge_radius`, and `source_blend` in `_postprocess_restored_crop`'s tiny-crop CPU fallback.

7. **`W6-ENG-07` — Mosaic Recovery Cleanup** (`nirmal-core/nirmal/restore/mosaic_recover.py`)
   - Added `gc.collect()` and `torch.cuda.empty_cache()` (when CUDA is available) in `CensorInpainter.close()`.
   - Updated `MosaicFaceRecoverer.close()` to always invoke `self.landmarker.close()` (in a `finally:` block) when present.

8. **`W6-ENG-08` — ROI Tiny-Dimension Ramps & Polygon Feather Mode** (`nirmal-core/nirmal/restore/roi.py`)
   - Updated `_ramp_1d_np` and `_ramp_1d_torch` so `length == 1` returns `[1.0]` and `length == 2` returns `[0.5, 0.5]` when `border_px > 0`.
   - Forwarded `mode` and `sigma_px` into `_polygon_feather_alpha` and reused `_distance_to_alpha_np`.

9. **`W6-ENG-09` — LTX Env Hardening, Stage LoRA Check & VRAM Tier Classification** (`nirmal-core/nirmal/engines/ltx_env.py`, `nirmal-core/nirmal/restore/stage.py`, `nirmal-core/nirmal/scheduler/resources.py`)
   - `ltx_env.py`: checked both `is_path_within(resolved, root)` and `is_path_within(root, resolved)` in `assert_writable_path_allowed` to block ancestor/drive roots enclosing read-only model or forbidden roots. Added `TEMP`, `TMP`, `TMPDIR`, and `PYTHONUNBUFFERED` (case-insensitive via `.upper()`) to `protected` in `build_worker_env`.
   - `restore/stage.py`: forwarded `lora_modules=lora_modules` to `worker.check_availability(...)` when accepted by its signature.
   - `scheduler/resources.py`: classified `total <= 6 * GiB` as `"TIER_6GB_RTX3060"` regardless of GPU brand string, keeping `6 * GiB < total < 12 * GiB` as `"TIER_8GB"`.

## Changed Files

- `nirmal-core/nirmal/engines/blur_restorer.py`
- `nirmal-core/nirmal/engines/face_identity.py`
- `nirmal-core/nirmal/engines/face_restorer.py`
- `nirmal-core/nirmal/engines/ltx_env.py`
- `nirmal-core/nirmal/engines/ltx_subprocess_entry.py`
- `nirmal-core/nirmal/engines/ltx_worker.py`
- `nirmal-core/nirmal/restore/mosaic_recover.py`
- `nirmal-core/nirmal/restore/roi.py`
- `nirmal-core/nirmal/restore/stage.py`
- `nirmal-core/nirmal/scheduler/resources.py`
- `nirmal-core/tests/test_wave6_specialist_engines_and_roi.py` (new)
- `docs/handoffs/s6-wave6-engines-roi-fixes.md` (new)

## Verification Commands & Results

1. Full targeted + matching suites (`test_wave6_specialist_engines_and_roi.py`, `test_pipeline_truth_revamp.py`, `test_kiyo_v4_bugfixes.py`, and all `test_*(face|blur|ltx|roi|restore)*.py`):
   - Command:
     ```powershell
     F:\Nirmal\.venv\Scripts\python.exe -m pytest -q @all
     ```
   - Exit code: `1`
   - Summary: `3 failed, 226 passed, 25 skipped in 41.66s`
   - Passing highlights include `test_pipeline_truth_revamp.py` and `test_kiyo_v4_bugfixes.py` (including `test_default_feather_mask_has_wide_smooth_cosine_transition`), plus all face, blur, mosaic, ROI, and restore suites.
   - Failures observed:
     1. `test_wave6_specialist_engines_and_roi.py::test_w6_eng_08_roi_tiny_ramps_and_polygon_mode_forwarding` — fixed `PolygonShape(kind="polygon", points=[...])` in our new test file (re-ran below).
     2. **Out-of-scope pre-fix test conflict (`W6-ENG-04`)**: `nirmal-core/tests/test_ltx_daemon_and_tiers.py::test_six_gb_runtime_cap_is_set_to_five_point_five_gib` (line 178) asserts the pre-fix cap `5.5` (`5.5 / 6.0 = 91.67% > 90%`). Our implementation enforces `5.4` (`90.0%` of 6 GiB) per `W6-ENG-04`. Not modified because `test_ltx_daemon_and_tiers.py` is outside owned file scope.
     3. **Out-of-scope pre-fix test conflict (`W6-ENG-05`)**: `nirmal-core/tests/test_ltx_worker.py::test_cleanup_failure_is_reported_without_exposing_temp_path` (line 141) executes a stub that calls `sys.exit(7)` (raising `subprocess_failed`) while mocking `_cleanup_work_dir` to fail, and asserts `CLEANUP_FAILED` overwrites `subprocess_failed`. Our implementation preserves `subprocess_failed` and logs a warning when an exception is active (and raises `CLEANUP_FAILED` when no exception is active) per `W6-ENG-05`. Not modified because `test_ltx_worker.py` is outside owned file scope.

2. Re-run of Wave 6 regression suite after fixing `PolygonShape` in the new test:
   - Command: `F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_wave6_specialist_engines_and_roi.py`
   - Exit code: `0`
   - Summary: `14 passed in 2.65s` (including RTX 4070 CUDA tiny-crop fallback spy in `test_w6_eng_06`).

3. Note on environment: `F:\Nirmal\.venv\Scripts\python.exe` does not have `onnxruntime` installed, so live read-only ONNX metadata inspection against `F:\models for offine` was skipped (`ModuleNotFoundError: No module named 'onnxruntime'`). `F:\models for offine` was only listed read-only (`buffalo_l/det_10g.onnx`, `GPEN-BFR-256.onnx`, `GPEN-BFR-1024.onnx`).

4. Whitespace / diff hygiene:
   - Command: `git diff --check`
   - Exit code: `0`

## Follow-up for Lead / Merge

Please update the two out-of-scope pre-fix test assertions to match the new `W6-ENG-04` and `W6-ENG-05` contracts:
- `nirmal-core/tests/test_ltx_daemon_and_tiers.py:166-179`: expect `5.4` (`0.90`) instead of `5.5` (`5.5 / 6.0`).
- `nirmal-core/tests/test_ltx_worker.py:120-145`: split or update so active subprocess failure asserts `SUBPROCESS_FAILED` (with cleanup warning logged) while normal return with cleanup failure asserts `CLEANUP_FAILED`.
