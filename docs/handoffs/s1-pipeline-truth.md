# Stage 1 handoff: pipeline truth

## Gate and scope

Phase 0 pickup/safety setup, the read-only Phase 1 integration audit, and Phase 1.5
contract/worktree checks were recorded green before source edits. The frozen files
under `contracts/` were not modified. The V2 audit confirmed that the application
dispatches production jobs through `V2JobDispatcher` and `ProductionV2Executor`;
the older `api/jobs.py` path remains a compatibility route.

The edit stayed within SA-07 owned paths. No sibling-owned worker protocol, scanner,
decoder, encoder, or shared contract files were changed.

## Implemented

- Stage 4 defaults to `telemetry_only`, keeps restored replacements, validates source
  identity and replacement coverage, and carries per-span metric scores and review
  badges. `strict_auto_revert=True` retains the strict quality rejection gate.
- Stage 3 records the selected verification policy. The V2 executor keeps failed
  quality evidence as review telemetry by default and does not retry or discard those
  restored spans. Strict mode still rejects them. Detector load failure becomes an
  unavailable quality score under telemetry-only mode.
- The unified temporal path sends original RGB crop pixels at native dimensions,
  builds a dilated/soft ROI mask, and passes it to compatible restorers. Kiyo v4 now
  pads to its model alignment without downscaling and applies the mask at output
  compositing. Native-resolution LTX crops and temporal frames are retained.
- Kiyo and Spandrel stages retry CUDA OOM with smaller native-resolution tiles. The
  Spandrel, blur, and face CNN inputs use RGB float normalization and channels-last
  tensors where applicable. Face fidelity blending now stays on the model device.
- VRAM tiers and resident-model budgets cover legacy RTX tiers and 8/12/16/24+ GB
  tiers. V2 settings now include coverage, manual brush, face fidelity/reference,
  LoRA module, and strict verification fields. Full-frame/manual coverage and local
  LoRA routing use the canonical V2 specialist path; unsupported LoRA stacking or
  strength values fail with typed errors instead of becoming silent no-ops.

## Verification evidence

- `py -3.12 -m py_compile nirmal-core/nirmal/api/v2_dispatch.py nirmal-core/nirmal/api/v2_executor.py nirmal-core/nirmal/core/models_v2.py nirmal-core/nirmal/engines/blur_restorer.py nirmal-core/nirmal/engines/face_identity.py nirmal-core/nirmal/engines/face_restorer.py nirmal-core/nirmal/engines/kiyo_v4_engine.py nirmal-core/nirmal/muxer/verified.py nirmal-core/nirmal/restore/image_restorer.py nirmal-core/nirmal/restore/multi_specialist.py nirmal-core/nirmal/scheduler/resources.py nirmal-core/nirmal/upscale/spandrel_adapter.py nirmal-core/nirmal/verifier/stage.py nirmal-core/tests/test_pipeline_truth_revamp.py` — exit 0.
- `uv run --project . --extra test --extra video python -m pytest tests/test_pipeline_truth_revamp.py -q` from `nirmal-core/` — exit 0; 8 passed, 1 skipped. The skipped case needs PyTorch, which is not installed in this test environment.
- `uv run --project . --extra test --extra video --with pillow --with scipy python -m pytest tests/test_api_v2_restoration_toggles.py tests/test_image_restorer.py tests/test_v2_kiyo_v4_routing.py tests/test_pipeline_truth_revamp.py -q` from `nirmal-core/` — exit 0; 100 passed, 2 skipped, 1 upstream Starlette/httpx deprecation warning.
- `uv run --project . --extra test --extra video python -m pytest tests/test_multi_specialist.py tests/test_v2_kiyo_v4_routing.py tests/test_muxer_verified_gate.py -q` — exit 1; 77 passed, 11 failed. Failures include the old Stage 4 tests that require strict-by-default rejection and the old prior-demosaic test that expects guided re-anchoring before LTX; both assert behavior this Stage 1 request changes. One unrelated proof test could not import optional SciPy in that command; the later command above installed SciPy and passed its scoped tests.

The `uv` environment selected CPython 3.13.5 for pytest. Python 3.12 syntax compilation
was run separately. No model weights or PyTorch CUDA runtime were available, so no
real restoration/GPU media run was performed.

## Remaining contract limits

- `ltx_protocol.py` is sibling-owned and its frozen request schema has no mask field.
  The LTX worker therefore receives the native temporal crop stack but cannot receive
  the soft mask as model conditioning without a separate contract change. The current
  LTX path applies the mask during spatial compositing; Kiyo accepts the mask and
  preserves source pixels outside it.
- The existing `MultiSpecialist` stage interfaces still exchange RGB `uint8` HWC
  arrays and memory-mapped frames. This patch removes avoidable model-local round
  trips and adds channels-last inference, but does not convert the entire specialist
  graph to an all-GPU float tensor pipeline.
- The local LTX worker contract supports one adapter at strength 1.0. Multiple adapters
  and non-default module strength are surfaced as explicit errors. Manual brush
  optical-flow propagation is also explicitly unavailable; `none` and `bbox_track`
  are supported.

## Changed paths

- `nirmal-core/nirmal/api/v2_dispatch.py`
- `nirmal-core/nirmal/api/v2_executor.py`
- `nirmal-core/nirmal/core/models_v2.py`
- `nirmal-core/nirmal/engines/blur_restorer.py`
- `nirmal-core/nirmal/engines/face_identity.py`
- `nirmal-core/nirmal/engines/face_restorer.py`
- `nirmal-core/nirmal/engines/kiyo_v4_engine.py`
- `nirmal-core/nirmal/muxer/verified.py`
- `nirmal-core/nirmal/restore/image_restorer.py`
- `nirmal-core/nirmal/restore/multi_specialist.py`
- `nirmal-core/nirmal/scheduler/resources.py`
- `nirmal-core/nirmal/upscale/spandrel_adapter.py`
- `nirmal-core/nirmal/verifier/stage.py`
- `nirmal-core/tests/test_pipeline_truth_revamp.py`
- `docs/handoffs/s1-pipeline-truth.md`
