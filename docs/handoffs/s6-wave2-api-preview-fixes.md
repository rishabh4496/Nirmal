# S6 Wave 2 API and preview fixes

## Gate record

Phase 0 pickup and safety setup, Phase 1 read-only handler/integration audit, and Phase 1.5 shared-contract freeze and worktree setup were green before source edits. The contract owners listed in `AGENTS.md` were not changed. All source and test edits stayed within the assigned W2 scope.

## Changes

- Added HEAD and `x-nirmal-filename` preflight support while preserving the existing default v2 allow-header response. Wired preview discovery to the active Model Hub manifest.
- Added Windows `freeze_support()` and atomic development connection-file publication after `NIRMAL_READY`; the file is removed on all server exits, including early argument failures.
- Extended instant-frame WebSocket controls for general restoration, sensitivity, performance, convert, subtitle, face identity lock, and multiple verified LoRA adapters. Tier 1 Kiyo weight misses use the local prior-demosaic rescue crop pass.
- Validated job and part states before deleting part artifacts, made V2 direct cancel conflict with the non-destructive Stop contract, contained post-commit Stop notification failures, and handled closed event sockets cleanly.
- Bounded executor shutdown to five seconds and kept each verify-stage completion to one populated review payload, including verification policy, strict-auto-revert mode, and verified span/frame counts.
- Added focused integration coverage for CORS, server readiness-file lifecycle, WebSocket controls and fallbacks, Stop notifications, part deletion validation, and V2 cancel behavior.

## Verification

The required regression suite completed with exit code 0:

```powershell
$env:PYTHONPATH='F:\T3-worktrees\Nirmal\t3-607aa69b-11e2d4694b27806d\nirmal-core'; & 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q nirmal-core/tests/test_wave2_api_preview_integration.py nirmal-core/tests/test_preview_all_models_and_playback_fixes.py nirmal-core/tests/test_instant_frame_ws_v2.py nirmal-core/tests/test_api_v2_cors_origin.py nirmal-core/tests/test_be_pipeline_bugfixes.py nirmal-core/tests/test_v2_dispatch.py nirmal-core/tests/test_api_v2_integration.py
```

Result: `136 passed, 46 warnings in 13.71s`. The warnings are existing Starlette/httpx TestClient and PyAV field deprecations.

Python syntax compilation completed with exit code 0 and no output:

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -m py_compile nirmal-core/nirmal/api/app.py nirmal-core/nirmal/api/preview.py nirmal-core/nirmal/api/server.py nirmal-core/nirmal/api/v2_dispatch.py nirmal-core/nirmal/api/v2_executor.py nirmal-core/nirmal/core/store.py nirmal-core/tests/test_wave2_api_preview_integration.py
```

## Cleanup and commit record

The cleanup check `git diff --check` completed with exit code 0 and no whitespace findings. The pre-commit changed-file set is:

- `nirmal-core/nirmal/api/app.py`
- `nirmal-core/nirmal/api/preview.py`
- `nirmal-core/nirmal/api/server.py`
- `nirmal-core/nirmal/api/v2_dispatch.py`
- `nirmal-core/nirmal/api/v2_executor.py`
- `nirmal-core/nirmal/core/store.py`
- `nirmal-core/tests/test_wave2_api_preview_integration.py`
- `docs/handoffs/s6-wave2-api-preview-fixes.md`

The files are within the assigned scope. The final commit hash and post-commit `git status --short` result are recorded in the completion response.
