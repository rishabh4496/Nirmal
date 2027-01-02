# Wave 5 Security, Store, and Upload Fixes

## Phase gates

- Phase 0 passed: the assigned worktree was clean on branch `t3/wave-5-fix-512mb-stage-upload-bypass` before edits.
- Phase 1 passed: the middleware, preview upload route, preview shutdown path, part retry/checkpoint persistence, and v2 executor shutdown path were audited read only.
- Phase 1.5 passed: this worker used its isolated worktree. The frozen contracts (`contracts/ipc_schema.json`, `contracts/pipeline_types.py`, `nirmal-studio/src/lib/telemetry_types.ts`, and `contracts/job_state_machine.md`) were unchanged.

## Changes

- `POST /api/v1/preview/stage-upload` now keeps Host, Origin, CORS, and bearer checks ahead of body delivery. It checks the 512 MiB `Content-Length` limit and counts streamed bytes without buffering the upload in the security middleware. Other routes retain the configured 1 MiB body cap.
- Preview shutdown now blocks new proxy starts, terminates tracked FFmpeg processes, waits for tracked proxy work within its timeout, and unloads the warm preview session. Core lifespan startup re-enables proxy work; shutdown invokes the cleanup helper.
- Subtitle preview resolves the callable `_default_subtitles_root()` when present and falls back to `Path(local_model_root)` when the latter is a value.
- Discarding parts deletes matching upscale checkpoints in the same transaction. Checkpoint saves upsert on `(job_id, attempt, window_index)`.
- Retrying an interrupted part removes an existing regular artifact only when its path is inside `.nirmal-parts/<job_id>`. Symlink and reparse-point paths are refused; other paths are left untouched.
- The v2 executor tracks blocking worker futures and shields them from task cancellation. Shutdown sets each stop event, waits five seconds, then cancels pending coroutines and drains their worker futures before workdir, GPU gate, or store cleanup can run.

## Verification

Baseline before edits:

```powershell
$tests = @('nirmal-core/tests/test_preview_all_models_and_playback_fixes.py','nirmal-core/tests/test_v2_dispatch.py','nirmal-core/tests/test_api_live_scan.py') + @(Get-ChildItem nirmal-core/tests -File -Name | Where-Object { $_ -match '^test_.*store.*\.py$' } | ForEach-Object { Join-Path 'nirmal-core/tests' $_ }); $tests = $tests | Sort-Object -Unique; & 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q $tests; exit $LASTEXITCODE
```

Exit code: `0`; result: `204 passed, 12 skipped, 16 warnings in 18.83s`.

Final requested and security/store coverage (also included every `test_api_v2*.py` file and `test_api_live_scan.py`):

```powershell
$tests = @('nirmal-core/tests/test_wave5_security_store_and_upload.py','nirmal-core/tests/test_preview_all_models_and_playback_fixes.py','nirmal-core/tests/test_v2_dispatch.py'); $tests += @(Get-ChildItem nirmal-core/tests -File -Name | Where-Object { $_ -like 'test_*security*.py' -or $_ -like 'test_*store*.py' -or $_ -like 'test_api_v2*.py' -or $_ -eq 'test_api_live_scan.py' } | ForEach-Object { Join-Path 'nirmal-core/tests' $_ }); $tests = $tests | Sort-Object -Unique; & 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q $tests; exit $LASTEXITCODE
```

Exit code: `0`; result: `357 passed, 18 skipped, 101 warnings in 33.62s`. No test files named `test_*security*.py` were present; API v2 coverage and `test_api_live_scan.py` were run. The new symlink refusal test skipped because Windows returned `WinError 1314` when creating a symlink without the required privilege.

Cleanup command:

```powershell
git diff --check
```

Exit code: `0`.

## Changed files

- `nirmal-core/nirmal/api/app.py`
- `nirmal-core/nirmal/api/preview.py`
- `nirmal-core/nirmal/core/store.py`
- `nirmal-core/nirmal/api/v2_executor.py`
- `nirmal-core/tests/test_wave5_security_store_and_upload.py`
- `docs/handoffs/s6-wave5-security-store-upload-fixes.md`
