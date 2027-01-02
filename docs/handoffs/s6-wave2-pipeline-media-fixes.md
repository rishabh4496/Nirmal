# S6 Wave 2 pipeline and media fixes

## Scope and gates

- Implemented the assigned Wave 2 fixes in the owned engine, restore, scanner, conversion, subtitle, muxer, upscale, scheduler, and regression-test files.
- Read `AGENTS.md` and Pillars A and B in `docs/MASTER_REVAMP_SPEC.md` before editing. Phase 0, Phase 1, and Phase 1.5 were green: the worktree was isolated and clean at pickup, the read-only handler/integration audit and prior handoffs confirmed the contract freeze, and the four frozen contract files had no changes.
- No files under `nirmal/api/**`, `nirmal/core/**`, `contracts/**`, `nirmal-studio/**`, or `packaging/**` were changed.

## Changes

- Kept BasicVSR++ source pixels at native scale and padded to aligned canvases; added 512/256 spatial tiling only after CUDA OOM.
- Kept LTX strength independent from LoRA strength. Passed calibrated sensitivity through GPU mosaic and localized blur detection, warned on transient GPU frame errors without disabling GPU use, and derived YuNet output geometry from input dimensions.
- Grouped manual bbox-track anchors into one piecewise-linear track, applied brush add/erase operations in input order, corrected edge SAD bounds, stopped unnecessary optical-flow decoding, and added canonical sensitivity to journal identity.
- Added subsampled-frame padding, HDR10 tag preservation, MP4 audio/subtitle compatibility handling, NVENC option retry and CPU fallback, positive-duration guards, and sibling partial-file publication after verification. Corrected the XPSNR-only VMAF warning.
- Resolved subtitle model roots at call time, handled missing cuBLAS DLLs and empty recognition results, and used explicit MP4 stream maps. Added restore feathering/grid invalidation fixes, actual decode colorspace selection, muxer dimension/time-base handling, and canonical GPU tier name propagation.
- Added `nirmal-core/tests/test_wave2_pipeline_media_fixes.py` for regression coverage.

## Verification evidence

Windows host: `F:\Nirmal` environment, worktree `F:\T3-worktrees\Nirmal\t3-8823d59e-fe6a65a45c507de2`.

Baseline command (before source edits; new regression test did not exist yet):

```powershell
$env:PYTHONPATH = (Resolve-Path .\nirmal-core).Path
& 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q nirmal-core/tests/test_kiyo_v4_engine.py nirmal-core/tests/test_multi_specialist.py nirmal-core/tests/test_scanner_coverage_and_roi_feather.py nirmal-core/tests/test_converter_engine.py nirmal-core/tests/test_converter_cr_fixes.py nirmal-core/tests/test_subtitles_engine.py nirmal-core/tests/test_smart_splice_media.py nirmal-core/tests/test_stage2_muxer_media.py nirmal-core/tests/test_engines_and_models_all_features.py
```

Result: exit code `0`; `144 passed, 3 skipped, 1 warning in 31.09s`. The warning was the existing Starlette/httpx `TestClient` deprecation.

Final requested command, with the GPU benchmark lock held exclusively and removed in `finally`:

```powershell
$env:PYTHONPATH = (Resolve-Path .\nirmal-core).Path
$lockPath = 'F:\Nirmal\docs\.gpu_bench.lock'
$lock = [System.IO.File]::Open($lockPath, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
$exitCode = 1
try {
  & 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q nirmal-core/tests/test_wave2_pipeline_media_fixes.py nirmal-core/tests/test_kiyo_v4_engine.py nirmal-core/tests/test_multi_specialist.py nirmal-core/tests/test_scanner_coverage_and_roi_feather.py nirmal-core/tests/test_converter_engine.py nirmal-core/tests/test_converter_cr_fixes.py nirmal-core/tests/test_subtitles_engine.py nirmal-core/tests/test_smart_splice_media.py nirmal-core/tests/test_stage2_muxer_media.py nirmal-core/tests/test_engines_and_models_all_features.py
  $exitCode = $LASTEXITCODE
} finally {
  $lock.Dispose()
  Remove-Item -LiteralPath $lockPath -ErrorAction SilentlyContinue
}
Write-Output "PYTEST_EXIT_CODE=$exitCode"
exit $exitCode
```

Result: exit code `0`; `165 passed, 3 skipped, 1 warning in 28.65s`; `PYTEST_EXIT_CODE=0`. The warning was the existing Starlette/httpx `TestClient` deprecation. `F:\Nirmal\docs\.gpu_bench.lock` was absent after the run.

Cleanup commands: `git diff --check` and `git diff --cached --check` — both exit code `0`, no output.

## Changed files

- `nirmal-core/nirmal/convert/encoder.py`
- `nirmal-core/nirmal/engines/kiyo_v4_engine.py`
- `nirmal-core/nirmal/muxer/frame_mux.py`
- `nirmal-core/nirmal/muxer/smart_splice.py`
- `nirmal-core/nirmal/muxer/subtitles.py`
- `nirmal-core/nirmal/restore/mosaic_recover.py`
- `nirmal-core/nirmal/restore/multi_specialist.py`
- `nirmal-core/nirmal/restore/roi.py`
- `nirmal-core/nirmal/restore/stage.py`
- `nirmal-core/nirmal/scanner/gpu_kernels.py`
- `nirmal-core/nirmal/scanner/grouping.py`
- `nirmal-core/nirmal/scanner/multi_pattern.py`
- `nirmal-core/nirmal/scanner/scan.py`
- `nirmal-core/nirmal/scheduler/dispatcher.py`
- `nirmal-core/nirmal/scheduler/resources.py`
- `nirmal-core/nirmal/subtitles/engine.py`
- `nirmal-core/nirmal/upscale/decode.py`
- `nirmal-core/tests/test_wave2_pipeline_media_fixes.py`
- `docs/handoffs/s6-wave2-pipeline-media-fixes.md`

The worktree was committed after this verification; the commit hash and final clean status are recorded in the completion message.
