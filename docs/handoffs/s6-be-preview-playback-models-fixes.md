# S6 backend preview, playback, and model discovery fixes

## Gate record

Phase 0 pickup and safety setup, Phase 1 read-only handler audit, and Phase 1.5 shared-contract/worktree setup were green before source edits. The frozen shared contract files were not changed. Work stayed within the assigned preview, model hub, capabilities, registry, test, and handoff scope.

The read-only baseline command completed with exit code 0:

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest nirmal-core/tests/test_instant_frame_ws_v2.py nirmal-core/tests/test_preview_api.py nirmal-core/tests/test_preview_lifecycle_smoke.py nirmal-core/tests/test_preview_media_and_instant.py nirmal-core/tests/test_model_hub.py nirmal-core/tests/test_standalone_model_hub.py nirmal-core/tests/test_capabilities.py nirmal-core/tests/test_lora_api.py nirmal-core/tests/test_nemo_lora.py nirmal-core/tests/test_specialist_registry.py -q
```

Result: `186 passed, 2 skipped, 1 warning in 20.55s`.

## Changes

- Hardened media tickets with bounded FFmpeg bitrate/buffer values, compatibility H.264/yuv420p/AAC retry transcodes, playable-file media types, polling ticket reuse and promotion, protected proxy cache entries, process tracking/shutdown, and bounded byte-range parsing.
- Added raw browser upload staging with safe filename handling, a 512 MiB stream cap, atomic placement under the resolved temp root, and bounded staged-file cleanup.
- Fixed temporal frame selection and cache snapshots; padded short LTX windows, clamped LTX strength and spatial work, forwarded verified LoRA adapters, and mapped worker cancellation into preview cancellation.
- Added and wired WS convert preview, request validation and sensitivity settings, HTTP manual coverage fields, face fidelity and crop blending, subtitle engine signature binding, scale-factor validation, and unload cache clearing.
- Routed restoration/upscale discovery through `LocalRuntime`, including adopted `models/restoration` and `models/upscale` children with autodiscovery disabled. Capabilities and specialist registry resolution now handle roots ending in `restoration`; Model Hub LTX readiness requires verified weights in its active root.
- Added 35 focused regression tests in `test_preview_all_models_and_playback_fixes.py`.

## Verification

The focused regression module completed with exit code 0:

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest nirmal-core/tests/test_preview_all_models_and_playback_fixes.py -q
```

Result: `35 passed, 1 warning in 2.17s`.

The full required preview, model hub, capabilities, LoRA, specialist, and new regression suite completed with exit code 0:

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest nirmal-core/tests/test_preview_all_models_and_playback_fixes.py nirmal-core/tests/test_instant_frame_ws_v2.py nirmal-core/tests/test_preview_api.py nirmal-core/tests/test_preview_lifecycle_smoke.py nirmal-core/tests/test_preview_media_and_instant.py nirmal-core/tests/test_model_hub.py nirmal-core/tests/test_standalone_model_hub.py nirmal-core/tests/test_capabilities.py nirmal-core/tests/test_lora_api.py nirmal-core/tests/test_nemo_lora.py nirmal-core/tests/test_specialist_registry.py -q
```

Result: `221 passed, 2 skipped, 1 warning in 13.77s`. The warning is the existing Starlette/httpx TestClient deprecation notice.

Syntax compilation completed with exit code 0:

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -m compileall -q nirmal-core/nirmal/api/preview.py nirmal-core/nirmal/api/model_hub.py nirmal-core/nirmal/api/capabilities.py nirmal-core/nirmal/api/registry.py nirmal-core/tests/test_preview_all_models_and_playback_fixes.py
```

## Cleanup and commit record

The pre-commit changed-file set was exactly:

- `nirmal-core/nirmal/api/capabilities.py`
- `nirmal-core/nirmal/api/model_hub.py`
- `nirmal-core/nirmal/api/preview.py`
- `nirmal-core/nirmal/api/registry.py`
- `nirmal-core/tests/test_preview_all_models_and_playback_fixes.py`
- `docs/handoffs/s6-be-preview-playback-models-fixes.md`

`git diff --check` completed with exit code 0 and no whitespace findings. The staged diff was checked before commit. After commit, `git status --short` completed with exit code 0 and no output.
