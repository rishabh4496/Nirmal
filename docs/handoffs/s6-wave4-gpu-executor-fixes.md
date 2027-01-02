# Wave 4 GPU, executor, streaming, and trim fixes

## Scope and changes

Implemented the Wave 4 fixes in the assigned executor, model, GPU engine/adapter, image restoration, multi-specialist, and preview files. Added focused tests in `nirmal-core/tests/test_wave4_gpu_executor_and_trim.py`, updated the available preview and Stop retry contract tests, and verified the resulting changes remain within the worker-owned file scope.

- Initialized the optional small-frame buffer and switched to a second bounded decode before accumulating past the frame or RGB byte budget. Frame windows are capped at 128 and 256 MiB, with the byte budget taking priority for large frames.
- Passed the configured GPU memory cap to specialist configuration and worker calls, applied the cap in Kiyo chunk planning, and applied CUDA per-process fractions in worker processes or when explicitly enabled.
- Forwarded enabled LoRA settings through unified LTX routes and logged when a selected Kiyo route cannot apply those LTX adapters. Avoided cloning a full frame list on clean passthrough.
- Added strict v2 trim and excluded frame range validation and filtered active restoration spans so out-of-range frames bypass restoration.
- Guarded NVENC inputs against tensors on a different CUDA ordinal.
- Updated the available preview scale and Stop retry tests. The new Wave 4 test file covers frame-stream fallback, range filtering, cap behavior, native padded pixels, device ordinal transfers, and LoRA routing.

## Verification

Working regression bundle (PowerShell, repository root):

```powershell
$env:PYTHONPATH = (Resolve-Path .\nirmal-core).Path
& 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q nirmal-core\tests\test_wave4_gpu_executor_and_trim.py nirmal-core\tests\test_preview_api.py nirmal-core\tests\test_v2_subtitle_dispatch.py nirmal-core\tests\test_api_v2_models.py nirmal-core\tests\test_v2_dispatch.py nirmal-core\tests\test_artifact_sampler_and_selection.py::test_executor_filters_unselected_spans_and_disables_unselected_blur_backend
```

Exit code: `0`; output: `82 passed, 1 skipped, 10 warnings in 5.60s`.

Syntax compilation (PowerShell, repository root):

```powershell
$files = @('nirmal-core/nirmal/adapters/gpu_video.py','nirmal-core/nirmal/api/preview.py','nirmal-core/nirmal/api/v2_executor.py','nirmal-core/nirmal/core/models_v2.py','nirmal-core/nirmal/engines/kiyo_v4_engine.py','nirmal-core/nirmal/restore/image_restorer.py','nirmal-core/nirmal/restore/multi_specialist.py')
& 'F:\Nirmal\.venv\Scripts\python.exe' -m py_compile $files
```

Exit code: `0`.

Analog tests for requested contract updates (PowerShell, repository root):

```powershell
$env:PYTHONPATH = (Resolve-Path .\nirmal-core).Path
& 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q nirmal-core\tests\test_kiyo_v4_bugfixes.py nirmal-core\tests\test_pipeline_truth_revamp.py nirmal-core\tests\test_m2_demosaic_verifier_preview.py nirmal-core\tests\test_m2_executor_wiring.py
```

Exit code: `1`; output: `7 failed, 35 passed, 1 warning in 7.74s`. These existing analog tests encode the pre-Wave-2 geometry/preview expectations or fake inputs that the requested contract updates were meant to change: three cases expect resize-to-256 instead of native padding; one expects a 260x320 canvas instead of 320x320; one fake config omits `fidelity_weight`; the old preview fake omits the runtime kwarg and expects the old scale; and the executor fake still opens `source.bin` because it patches only the legacy scanner probe. The specified updated test filenames are absent from this checkout, and those analog files are outside the owned file list, so they were left untouched.

`git diff --check` passed at pickup of this handoff (exit code `0`); it will be rerun before commit. No CUDA tests were run, and no `docs/.gpu_bench.lock` was created or touched.

## Scope blockers

The requested spans GET fallback is implemented in this checkout in `nirmal-core/nirmal/api/app.py` at `/api/v1/jobs/{job_id}/spans`; the assigned owned scope named `nirmal-core/nirmal/api/jobs.py` and excludes `app.py`. The route was not changed to avoid editing an unowned file.

These requested test files are not present in this checkout: `test_selective_blur_and_fixes.py`, `test_s6_engines_shm_all_models.py`, `test_s1_pipeline_truth.py`, `test_restoration_specialists_routing.py`, `test_specialist_adapters.py`, and `test_models_v2.py`. The available analog files are recorded above. `test_api_v2_models.py` was included in the passing regression bundle.

## Changed files

- `nirmal-core/nirmal/adapters/gpu_video.py`
- `nirmal-core/nirmal/api/preview.py`
- `nirmal-core/nirmal/api/v2_executor.py`
- `nirmal-core/nirmal/core/models_v2.py`
- `nirmal-core/nirmal/engines/kiyo_v4_engine.py`
- `nirmal-core/nirmal/restore/image_restorer.py`
- `nirmal-core/nirmal/restore/multi_specialist.py`
- `nirmal-core/tests/test_preview_api.py`
- `nirmal-core/tests/test_v2_subtitle_dispatch.py`
- `nirmal-core/tests/test_wave4_gpu_executor_and_trim.py`
- `docs/handoffs/s6-wave4-gpu-executor-fixes.md`

Final whitespace check: `git diff --check` exited `0` with no output.
