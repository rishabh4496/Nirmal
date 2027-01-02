# Wave 9 API security and store handoff

## Scope and gate evidence

Implemented Wave 9 FIX-1 in the assigned API, store, path validation, download, logging, NeMo runner, subtitle, and regression-test files. The four frozen contract files were not changed. Their SHA-256 values remain:

| Contract | SHA-256 |
| --- | --- |
| `contracts/ipc_schema.json` | `2D05E607E2D66EEF2577DB9D0D10E2E58286532A42F559CC724A8140E71FB177` |
| `contracts/pipeline_types.py` | `763DC4F04C900BF459C919686F01E76F2FFCA530D7E27065237B1BE24E1317E8` |
| `nirmal-studio/src/lib/telemetry_types.ts` | `7AA29BF6DB63D01AC7D4B46E64DBBD4AFE799F16EBE5DA70AE26F433B89FAA21` |
| `contracts/job_state_machine.md` | `050903B7A5EFE965554C7625EE8F5D48198A4111B94BDF2E8279BB222DC3B3AF` |

Phase 0 pickup confirmed a clean isolated worktree before edits. Phase 1 was a read-only handler/integration audit. Phase 1.5 confirmed the contract hashes above before source changes.

## Implementation summary

- Added a shared local-path guard for UNC, device, mixed-slash, drive-relative, URL, and NUL forms; applied it to the requested API, model, and NeMo validation paths. Bounded and validated image reference paths before reparse traversal and reserved the GPU gate for image restore.
- Hardened relative artifact and checkpoint validation with drive/root/empty/parent rejection, containment checks before parent walks, dangling-link-aware `lexists`, and terminating root walks. Part publication now checks filesystem objects and renames within the database transaction. Part discard stages files and restores them if the database transaction fails.
- Included active v2 states in GPU-work detection, refreshed v2 batch aggregates for Stop and submission failure, preserved queued-job checkpoint resumability, and moved partial-media verification outside the write transaction with a state recheck.
- Validated event batch existence before cursor changes, checked all requested cursors before replay, and drained replay pages until fewer than 500 events remain.
- Scrubbed stderr logging and uncaught tracebacks. Added Windows process-tree termination, bounded stream-tail reads, mount reparse validation, HTTPS-only shared downloader handling, download-space preflights, Kukkiri file checks, subtitle root ordering, safe model-root inspection, and bounded subtitle language validation.
- FastAPI opts out of factory-time download resume and resumes at startup. `ModelHub.for_store_dir` retains its historical default for direct library callers so existing callers/tests continue to work.

## Changed files

- `nirmal-core/nirmal/api/app.py`
- `nirmal-core/nirmal/api/lora.py`
- `nirmal-core/nirmal/api/model_hub.py`
- `nirmal-core/nirmal/core/checkpoints.py`
- `nirmal-core/nirmal/core/log_buffer.py`
- `nirmal-core/nirmal/core/models.py`
- `nirmal-core/nirmal/core/models_v2.py`
- `nirmal-core/nirmal/core/paths.py`
- `nirmal-core/nirmal/core/store.py`
- `nirmal-core/nirmal/models/downloader.py`
- `nirmal-core/nirmal/nemo_lora/runner.py`
- `nirmal-core/nirmal/nemo_lora/validation.py`
- `nirmal-core/nirmal/subtitles/download.py`
- `nirmal-core/nirmal/subtitles/engine.py`
- `nirmal-core/tests/test_wave9_api_security_and_store.py` (new; 54 tests collected)
- `docs/handoffs/s9-api-security-store.md` (new)

## Verification

The literal requested PowerShell command was first run as supplied:

```powershell
$env:PYTHONPATH="$PWD\nirmal-core"; F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_wave9_api_security_and_store.py nirmal-core/tests/test_api_v2*.py nirmal-core/tests/test_model_hub*.py nirmal-core/tests/test_nemo_lora*.py nirmal-core/tests/test_subtitle*.py nirmal-core/tests/test_log_buffer*.py --tb=short
```

It exited `1` before test collection because PowerShell passed `test_api_v2*.py` literally to pytest (`ERROR: file or directory not found`). The equivalent suite was then run with PowerShell expanding the same patterns first:

```powershell
$env:PYTHONPATH="$PWD\nirmal-core"; $tests = @('nirmal-core/tests/test_wave9_api_security_and_store.py') + @(Get-ChildItem nirmal-core/tests/test_api_v2*.py, nirmal-core/tests/test_model_hub*.py, nirmal-core/tests/test_nemo_lora*.py, nirmal-core/tests/test_subtitle*.py, nirmal-core/tests/test_log_buffer*.py -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }); F:\Nirmal\.venv\Scripts\python.exe -m pytest -q $tests --tb=short
```

Exit code: `0`. Result: `379 passed, 8 skipped, 89 warnings in 29.13s`.

```powershell
git diff --check
```

Exit code: `0`, no output.

The test command uses only in-process clients and the existing suite's local server tests. No ports `4789`, `1420`, or `9831` were used.

## Commit

Commit SHA and final clean worktree status are recorded in the completion message after the requested worktree commit.
