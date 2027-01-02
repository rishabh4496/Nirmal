# S6 Backend Pipeline & Tauri Fixes Handoff

Branch: `t3/fix-32-be-pipeline-smart-splice-verifier`
Worker: `SA-FIX-BE-PIPELINE-AND-TAURI`

## Summary of Changes

1. **Sensitivity Presets End-to-End (`BE-PIPE-01`)**
   - [models.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/core/models.py): Expanded `Sensitivity` enum with `LOW="low"`, `BALANCED="balanced"`, and `AGGRESSIVE="aggressive"` alongside legacy `NORMAL="normal"` and `HIGH="high"`.
   - [rfdetr.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/verifier/rfdetr.py): Updated `_SUPPORTED_SENSITIVITIES` to `VALID_SENSITIVITIES` and validated inputs via `normalize_sensitivity()` while returning the caller's validated value so legacy exact-forwarding tests remain green.
   - [v2_executor.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/api/v2_executor.py) and [jobs.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/api/jobs.py): Replaced binary `0.25 if == "high" else 0.35` checks with `get_sensitivity_calibration(...).detector_threshold`.

2. **Bounded Window Streaming in `_restore_with_optional_specialist_adapter` (`BE-PIPE-02`)**
   - [v2_executor.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/api/v2_executor.py): Added `_SPECIALIST_STREAM_WINDOW_FRAMES = 128` bounded chunk streaming so long videos never buffer all RGB24 frames in host RAM; clean-only windows are skipped without decoding pixels or calling the orchestrator.

3. **Still-Image Restore V2 Completeness & Identity Lock (`BE-PIPE-03`)**
   - [image_restorer.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/restore/image_restorer.py): Expanded `ImageRestoreConfig` with backward-compatible optional fields (`restoration_model_id`, `blur_rescue_enabled`, `blur_backend`, `upscale_enabled`, `upscale_model_id`, `scale_factor`, `roi_box`, `lora_modules`), clipped detected regions when `roi_box` is provided, added `build_identity_locked_orchestrator()`, and preserved `_default_orchestrator()` refusing identity lock without an explicit orchestrator (`test_image_restorer.py` contract).
   - [app.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/api/app.py): Expanded `StillImageRestoreRequest`, validated `reference_face_path`, forwarded all fields to `ImageRestoreConfig`, and constructed/closed `FaceIdentityLocker` via `build_identity_locked_orchestrator()` when `face_identity_lock_enabled=True`.

4. **MP4/MKV AAC Negative Priming PTS & Assembly Routing (`BE-PIPE-04`, `BE-PIPE-11`)**
   - [smart_splice.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/muxer/smart_splice.py): Added `_audio_timings_match()` allowing bounded negative AAC priming shift (<= 4096/48000 s) and trailing edit-list frame padding (<= 2048/48000 s) on MP4/MOV containers with bit-exact audio payloads; rejected Matroska containers with shifted video start time or negative audio start time with `matroska_priming_unsupported` so `auto` falls back cleanly.
   - [v2_executor.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/api/v2_executor.py): Passed compatible source `pixel_format` into `FrameMuxConfig` and honored explicit `splice_mode` (`"smart_gop"` / `"full_reencode"`).

5. **Loopback CORS / Origin / Host (`BE-PIPE-06`)**
   - [app.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/api/app.py): Allowed `127.0.0.1` in `_ORIGIN_RE`, allowed `localhost:{port}` alongside `127.0.0.1:{port}` in `Host` validation, accepted `accept`, `x-nirmal-token`, and `range` in CORS preflight (while preserving default `"Authorization, Content-Type"` response for exact-match contract tests), and exposed `Accept-Ranges, Content-Range, Content-Length`.
   - [core_runtime.rs](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-studio/src-tauri/src/core_runtime.rs): Updated `allowed_origins()` to include `https://tauri.localhost,http://tauri.localhost` and dev origins `http://localhost:1420,http://127.0.0.1:1420,http://localhost:4173,http://127.0.0.1:4173` in debug builds.

6. **Manual Brush Bounds, ROI Box, Managed FFmpeg, Color Matrix, Convert Subtitles, Duplicate Verify & Shutdown Safety**
   - [v2_executor.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/api/v2_executor.py): Resolved `propagate_mode == "none"` to `start = end = frame_index` before bounds validation; clipped detected span ROIs to `settings["roi_box"]`; removed duplicate `complete_v2_stage(..., "verify", ...)`.
   - [models_v2.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/core/models_v2.py): Added validated optional `roi_box: tuple[float, float, float, float] | None = None` to `RestorationSettings`.
   - [app.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/api/app.py), [smart_splice.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/muxer/smart_splice.py), [subtitles.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/muxer/subtitles.py), [gpu_video.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/adapters/gpu_video.py): Used `resolve_media_tool(...)` with `shutil.which` fallback.
   - [frame_mux.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/muxer/frame_mux.py): Preserved source color matrix and range during RGB24 `reformat(...)` for replacement frames.
   - [encoder.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/convert/encoder.py): Preserved existing subtitle streams (`-map 0:s? -c:s copy`) when container supports them (`subtitle_codecs_fit_container`).
   - [app.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/api/app.py) and [v2_dispatch.py](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-core/nirmal/api/v2_dispatch.py): Bounded-awaited `import_tasks` and `_stop_notification_tasks` during shutdown.

7. **Tauri Security & Runtime Fixes**
   - [lib.rs](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-studio/src-tauri/src/lib.rs): `shell_status()` now reads `runtime.startup_milestone().processing_workers_ready.unwrap_or(false)`. Added `has_reparse_or_symlink_component()` before `canonicalize()` in `reveal_output_in_explorer()`.
   - [updater.rs](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-studio/src-tauri/src/updater.rs): Exposed `pub(crate) fn reject_windows_reparse_entries()` with checked EOCD and central-directory entry bounds checks.
   - [bootstrap.rs](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-studio/src-tauri/src/bootstrap.rs): Reused `crate::updater::reject_windows_reparse_entries()` in `extract_archive_atomically()`; skipped symlinks and Windows reparse points (`0x0400`) in `find_python_under()`.
   - [core_runtime.rs](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-studio/src-tauri/src/core_runtime.rs): Used `std::env::join_paths` for `NIRMAL_WEIGHTS_ROOTS`, `NIRMAL_UPSCALE_MODEL_ROOT`, and `NIRMAL_RESTORATION_MODEL_ROOT`, and propagated `NIRMAL_SUBTITLE_MODEL_ROOT` and `NIRMAL_MODELS_ROOT` in non-packaged builds without clobbering `model_hub.py` autodiscovery or breaking packaged-env denylist tests.
   - [tauri.conf.json](file:///F:/T3-worktrees/Nirmal/t3-5f031db3-7c3208505f6d7609/nirmal-studio/src-tauri/tauri.conf.json): Tightened `assetProtocol.scope` from `["**"]` to standard user/app directories; added `data:` in `media-src` and `localhost:*` consistency in CSP.

## Changed Files

- `nirmal-core/nirmal/adapters/gpu_video.py`
- `nirmal-core/nirmal/api/app.py`
- `nirmal-core/nirmal/api/jobs.py`
- `nirmal-core/nirmal/api/v2_dispatch.py`
- `nirmal-core/nirmal/api/v2_executor.py`
- `nirmal-core/nirmal/convert/encoder.py`
- `nirmal-core/nirmal/core/models.py`
- `nirmal-core/nirmal/core/models_v2.py`
- `nirmal-core/nirmal/muxer/frame_mux.py`
- `nirmal-core/nirmal/muxer/smart_splice.py`
- `nirmal-core/nirmal/muxer/subtitles.py`
- `nirmal-core/nirmal/restore/image_restorer.py`
- `nirmal-core/nirmal/verifier/rfdetr.py`
- `nirmal-core/tests/test_be_pipeline_bugfixes.py`
- `nirmal-studio/src-tauri/src/bootstrap.rs`
- `nirmal-studio/src-tauri/src/core_runtime.rs`
- `nirmal-studio/src-tauri/src/lib.rs`
- `nirmal-studio/src-tauri/src/updater.rs`
- `nirmal-studio/src-tauri/tauri.conf.json`
- `docs/handoffs/s6-be-pipeline-tauri-fixes.md`

## Verification Results

1. **Initial targeted pytest run**
   - Command: `F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_be_pipeline_bugfixes.py nirmal-core/tests/test_verifier_rfdetr.py nirmal-core/tests/test_smart_splice_media.py nirmal-core/tests/test_image_restorer.py nirmal-core/tests/test_api_v2_cors_origin.py nirmal-core/tests/test_api_v2_restoration_toggles.py nirmal-core/tests/test_api_v2_production_executor.py nirmal-core/tests/test_v2_smart_splice_and_direct_upscale.py nirmal-core/tests/test_v2_dispatch.py nirmal-core/tests/test_converter_engine.py nirmal-core/tests/test_converter_cr_fixes.py nirmal-core/tests/test_stage2_muxer_media.py nirmal-core/tests/test_api_v2_health_truth.py`
   - Exit code: `1` (`1 failed, 229 passed, 2 skipped, 10 warnings in 43.54s` — `test_verifier_rfdetr.py::test_include_kinds_and_threshold_filtering` caught `_validate_sensitivity` normalizing `"normal"` -> `"balanced"` / `"high"` -> `"aggressive"` when forwarding; fixed immediately in `rfdetr.py`).

2. **Expanded Python regression suite (after `rfdetr.py` fix)**
   - Command: `F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_verifier_rfdetr.py nirmal-core/tests/test_be_pipeline_bugfixes.py nirmal-core/tests/test_stage2_detector_contracts.py nirmal-core/tests/test_api_profile_validation.py nirmal-core/tests/test_api_v2_models.py nirmal-core/tests/test_api_v2_integration.py nirmal-core/tests/test_api_v2_preflight.py nirmal-core/tests/test_api_v2_subtitle_batch.py nirmal-core/tests/test_v2_readiness_and_fixes.py`
   - Exit code: `0` (`146 passed, 3 skipped, 82 warnings in 15.04s`).

3. **Additional backend contract tests**
   - Command: `F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_video_adapters.py nirmal-core/tests/test_subtitles_engine.py nirmal-core/tests/test_stage2_job_integration.py nirmal-core/tests/test_v2_kiyo_v4_routing.py nirmal-core/tests/test_stage34_safety_regressions.py`
   - Exit code: `0` (`65 passed, 2 skipped in 3.24s`).

4. **Rust Tauri unit tests**
   - Command: `Push-Location nirmal-studio/src-tauri; $env:NIRMAL_CORE_PYTHON="F:\Nirmal\.venv\Scripts\python.exe"; cargo test --lib; $rc = $LASTEXITCODE; Pop-Location; exit $rc`
   - Exit code: `0` (`50 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 5.62s`).
