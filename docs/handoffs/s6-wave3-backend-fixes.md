# S6 Wave 3 backend, verifier, LoRA, and benchmark fixes

## Gate record

- Phase 0 was green at pickup: this worker was on the isolated `t3/wave-3-fix-trt-cache-verifier-roi` worktree at `23693ec457606553a2c227cef7994eedac2ec5fb`, with no local changes.
- Phase 1 was green after a read-only audit of the affected engine, restore, verifier, muxer, executor, benchmark, and existing test paths. No V2 test asserts `lora_strength_unsupported` or `lora_stacking_unsupported`.
- Phase 1.5 was green: the four frozen contracts were unchanged and this checkout was already provisioned as an isolated worktree. No files outside the assigned scope were changed.

## Changes

- TensorRT JIT temp paths now stay cache-local for custom roots; environment changes use a re-entrant lock and nesting depth. CUDA artifact tags are normalized consistently and runtime identity path segments are compact.
- Temporal verifier excess uses the union of adjacent-frame ROIs. Missing or unmeasurable seam coverage returns an unavailable metric. Escalation forwards calibration and strict policy while preserving the existing calibrated default required by the current escalation regression test.
- Verified assembly derives strict mode from either the call or result policy. Long absolute Windows source paths use the extended path form for `CreateFileW`.
- Prior-Demosaic Rescue checks Stage B availability before Stage A. Its unset strength remains 1.15 for guided re-anchor and 1.05 for direct diffusion; explicitly supplied values survive direct mode. Feathering telemetry follows whether the compositing mask has fractional alpha.
- V2 validates local `.safetensors` adapter files and checks Model Hub path/hash pins for supplied module IDs. LoRA strengths and module lists reach both `MultiSpecialistConfig` and the Stage 2 worker.
- LTX workers preserve `PYTORCH_CUDA_ALLOC_CONF` and avoid creating the superseded cache temp directory. Benchmark timeout cleanup terminates descendants before the root process, and sensitive command values are redacted for dry runs, stored records, and rendered reports.
- Added `nirmal-core/tests/test_wave3_engines_verifier_lora_fixes.py` for the regression cases above.

## Verification

All commands ran on the Windows host from this worktree.

| Command | Exit | Result |
| --- | ---: | --- |
| `$env:PYTHONPATH = (Resolve-Path .\nirmal-core).Path; & 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q nirmal-core/tests/test_wave3_engines_verifier_lora_fixes.py nirmal-core/tests/test_gpu_preflight_ladder.py nirmal-core/tests/test_be_pipeline_bugfixes.py nirmal-core/tests/test_api_v2_restoration_toggles.py nirmal-core/tests/test_api_v2_production_executor.py` | 0 | `80 passed, 3 skipped, 1 warning in 3.62s` |
| `$env:PYTHONPATH = (Resolve-Path .\nirmal-core).Path; & 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q nirmal-core/tests/test_multi_model_engines.py::test_calibrated_verifier_anti_repeat_sharpness_and_escalation_retry_loop` | 0 | `1 passed in 0.25s`; confirms existing calibrated escalation behavior |
| `& 'F:\Nirmal\.venv\Scripts\python.exe' benchmarks/run_benchmark.py validate` | 1 | CLI usage: `validate` requires one or more JSON paths |
| Generated a temporary plan with `benchmarks/run_benchmark.py plan --out <unique %TEMP% JSON path>`, then ran `benchmarks/run_benchmark.py validate <that path>` | 0 | Plan generation succeeded; strict schema validation returned `valid: true` for 11 records. The temporary file was removed. |
| `git diff --check` | 0 | No whitespace errors |

## Changed files

- `benchmarks/benchmark_measure.py`
- `benchmarks/run_benchmark.py`
- `nirmal-core/nirmal/api/v2_executor.py`
- `nirmal-core/nirmal/engines/ltx_env.py`
- `nirmal-core/nirmal/engines/prior_demosaic_rescue.py`
- `nirmal-core/nirmal/engines/trt_cache.py`
- `nirmal-core/nirmal/muxer/verified.py`
- `nirmal-core/nirmal/restore/stage.py`
- `nirmal-core/nirmal/verifier/stage.py`
- `nirmal-core/tests/test_wave3_engines_verifier_lora_fixes.py`
- `docs/handoffs/s6-wave3-backend-fixes.md`
