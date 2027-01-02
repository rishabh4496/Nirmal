# Wave 9 FIX-3 handoff

## Scope and gates

- Branch: `t3/wave-9-fix-3-multi-stage-convert`, based on `0bd03966acb48f64975fe5b57ab03771d5550848`.
- Phase 0 pickup: clean isolated worktree; frozen contract files unchanged.
- Phase 1 audit: existing targeted tests passed before edits (103 passed, 1 warning).
- Phase 1.5: the wave worktree was already provisioned and isolated. No contract owner files were changed.
- Changes stay within the six Wave 9 files listed for this task. No ports were opened.

## Changes

- `nirmal-core/nirmal/api/v2_executor.py`: treats any non-null conversion payload as a requested final stage, rejects malformed payloads rather than silently skipping them, and computes conversion input metrics from the assembled candidate. The upscaler now uses BT.601, BT.709, or BT.2020 matrix conversion selected from source metadata when `color_policy` is `preserve_source`; part color tags continue to come from the probed source stream.
- `nirmal-core/nirmal/restore/image_restorer.py`: runs the verified local Spandrel model before encoding, fits native model output to the requested scale, resizes alpha, validates the encoded target geometry, and clears model references and CUDA allocations. With general restoration disabled, it passes only localized blur detections through the blur stage. Detection scores below `detect_threshold` are filtered even if a scanner returns them.
- `nirmal-core/nirmal/api/preview.py`: adds backward-compatible `demosaic_enabled=None` to the Instant Frame WebSocket request and lets `multi` previews skip demosaic while keeping deblur and upscale enabled.
- `nirmal-core/nirmal/core/gpu_preflight.py`: records module installation separately from TensorRT-RTX import/runtime initialization, and only promotes the observed runtime to the TensorRT-RTX rung after initialization succeeds.
- `nirmal-core/tests/test_wave9_multistage_and_image_upscale.py`: adds real local Spandrel inference, a real FFmpeg post-assembly conversion with audio and subtitle retention, request-model acceptance, and blur routing, threshold, preview, matrix, and TensorRT runtime regressions.

## Verification

On this Windows host, `fast.span` was available as a verified local model. The new image test executed actual inference and wrote an 80×64 PNG from a 40×32 source. The conversion integration test ran the local FFmpeg encoder and retained the source audio and `mov_text` subtitle streams.

The requested shell command used wildcard test paths. PowerShell passed those paths literally to pytest, so the successful run used the explicit files that exist in this checkout:

```powershell
$env:PYTHONPATH = "$PWD\nirmal-core"; & 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q nirmal-core/tests/test_wave9_multistage_and_image_upscale.py nirmal-core/tests/test_instant_frame_ws_v2.py nirmal-core/tests/test_wave7_instant_frame_hotpath.py nirmal-core/tests/test_wave8_v2_fullclip_rfdetr.py nirmal-core/tests/test_image_restorer.py nirmal-core/tests/test_gpu_preflight_ladder.py --tb=short
```

Result: exit code 0; 113 passed, 1 warning in 17.69s. The warning is Starlette's existing `httpx` deprecation warning.

`git diff --check` passed after the source and test changes. The final staged cleanup and commit result are recorded in the task completion report.

## Request compatibility

`BatchCreateRequest` and `JobCreateV2Request` accept the optional `convert` field alongside restoration and upscale modes. The new request-model regression validates a real JSON `restore_only + convert` batch payload, and the executor integration regression confirms conversion runs on the assembled output.
