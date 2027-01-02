# Wave 8 FIX-1: V2 full-clip RF-DETR worker

## Phase gates and scope

- Phase 0 passed: the Wave 8 worktree was clean at pickup on `t3/wave-8-fix-1-full-clip-rf-detr-worker-v2`.
- Phase 1 passed: the read-only audit traced detector loading and cleanup in V2, model readiness and specialist routing, audio packet/sample/timing verification, and specialist stage VRAM metrics before source edits.
- The baseline Turbo routing regression was reproduced before edits. The existing test expected `kiyo-v4` but `_restoration_status_model_id` returned `kiyo-ltx-v1.2`.
- Phase 1.5 passed: this is an isolated Wave 8 worktree. The frozen contract files were unchanged and matched the recorded hashes:

Baseline command from `nirmal-core`:

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -B -m pytest -q tests/test_api_v2_restoration_toggles.py::test_turbo_executor_skips_ltx_license_and_legacy_worker_gates
```

Exit code: `1`. The failing assertion showed `assert 'kiyo-ltx-v1.2' == 'kiyo-v4'` at `tests/test_api_v2_restoration_toggles.py:566`.

| Frozen contract | SHA-256 |
| --- | --- |
| `contracts/ipc_schema.json` | `2D05E607E2D66EEF2577DB9D0D10E2E58286532A42F559CC724A8140E71FB177` |
| `contracts/pipeline_types.py` | `763DC4F04C900BF459C919686F01E76F2FFCA530D7E27065237B1BE24E1317E8` |
| `nirmal-studio/src/lib/telemetry_types.ts` | `7AA29BF6DB63D01AC7D4B46E64DBBD4AFE799F16EBE5DA70AE26F433B89FAA21` |
| `contracts/job_state_machine.md` | `050903B7A5EFE965554C7625EE8F5D48198A4111B94BDF2E8279BB222DC3B3AF` |

No frozen contracts, external model folders, or ports `4789`, `1420`, and `4420` were modified or used.

## Changes

- `RfdetrDetector` falls back to a verified persistent `LtxWorkerClient` session when ONNX Runtime and the host `rfdetr` package are unavailable. CUDA frames are copied to host memory before crossing the process boundary. Missing all verified backends raises `DetectorGateError`; V2 closes the detector in `finally`, including probe and scan failures.
- V2 uses one effective restoration model ID for readiness and `MultiSpecialistConfig`: Turbo maps an unadapted `kiyo-ltx-v1.2` selection to `kiyo-v4`; Balanced and Cinema preserve explicit LTX selection. Turbo with an explicitly selected adapter keeps LTX routing.
- Full-stream mux verification permits at most one 1024-sample AAC access-unit difference on the terminal packet, only when decoded sample hashes and decoded audio frame timing match exactly. Interior duration checks remain strict.
- Specialist stage metrics record `vram_cap_exceeded`; over-cap stages emit a structured warning. The comparison includes the configured percentage and the RTX 3060 6 GiB profile limit.
- Updated four fake specialist constructors to accept `local_runtime=None` and updated the optional kwargs expectation.

## Changed files

- `nirmal-core/nirmal/scanner/detector.py`
- `nirmal-core/nirmal/api/v2_executor.py`
- `nirmal-core/nirmal/restore/multi_specialist.py`
- `nirmal-core/nirmal/muxer/planner.py`
- `nirmal-core/tests/test_wave8_v2_fullclip_rfdetr.py`
- `nirmal-core/tests/test_artifact_sampler_and_selection.py`
- `nirmal-core/tests/test_be_pipeline_bugfixes.py`
- `nirmal-core/tests/test_wave4_gpu_executor_and_trim.py`
- `nirmal-core/tests/test_api_v2_restoration_toggles.py`
- `docs/handoffs/s8-v2-fullclip-rfdetr.md`

## Verification

All commands below ran in PowerShell on Windows from `nirmal-core` unless noted.

### Targeted regression batch

Command:

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -B -m pytest -p no:cacheprovider -q tests/test_wave8_v2_fullclip_rfdetr.py tests/test_api_v2_restoration_toggles.py tests/test_artifact_sampler_and_selection.py tests/test_be_pipeline_bugfixes.py tests/test_wave4_gpu_executor_and_trim.py
```

Exit code: `0`.

```text
82 passed, 1 skipped, 1 warning in 6.47s
```

### Required Wave 8 pytest batch

Command:

```powershell
$env:NIRMAL_FFMPEG='D:\ffmpeg\bin\ffmpeg.exe'
$env:NIRMAL_FFPROBE='D:\ffmpeg\bin\ffprobe.exe'
$wave8Tests = @(
  'tests/test_wave8_v2_fullclip_rfdetr.py',
  'tests/test_stage2_muxer_media.py',
  'tests/test_artifact_sampler_and_selection.py',
  'tests/test_be_pipeline_bugfixes.py',
  'tests/test_wave4_gpu_executor_and_trim.py',
  'tests/test_wave7_all_modes_pipeline_fixes.py',
  'tests/test_wave7_demosaic_rfdetr_warm_engines.py',
  'tests/test_api_v2_restoration_toggles.py'
)
$wave8Tests += Get-ChildItem tests -Filter 'test_v2_executor*.py' -File | ForEach-Object { $_.FullName }
$wave8Tests += Get-ChildItem tests -Filter 'test_multi_specialist*.py' -File | ForEach-Object { $_.FullName }
$wave8Tests = $wave8Tests | Sort-Object -Unique
& 'F:\Nirmal\.venv\Scripts\python.exe' -B -m pytest -p no:cacheprovider -q $wave8Tests
exit $LASTEXITCODE
```

There were no `test_v2_executor*.py` files in this worktree. The matching `test_multi_specialist.py` file was included.

Exit code: `0`.

```text
151 passed, 1 skipped, 1 warning in 9.28s
```

The warning was Starlette's deprecation notice about `httpx` with `starlette.testclient`.

### Syntax check

Command:

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -B -m py_compile nirmal/scanner/detector.py nirmal/api/v2_executor.py nirmal/restore/multi_specialist.py nirmal/muxer/planner.py tests/test_wave8_v2_fullclip_rfdetr.py tests/test_api_v2_restoration_toggles.py tests/test_artifact_sampler_and_selection.py tests/test_be_pipeline_bugfixes.py tests/test_wave4_gpu_executor_and_trim.py
```

Exit code: `0`, no output.

### Real full-clip worker inference

The local environment had no `onnxruntime` or host `rfdetr` package. `LocalRuntime` reported the local Kiyo v4 detector stack ready and resolved `F:\kukkiri\python.exe`. The actual 24-second local sample was decoded and all 577 frames were sent through one persistent worker-backed `RfdetrDetector` session. No model artifacts were changed.

Command:

```powershell
@'
import json, tempfile, time
from pathlib import Path
import av
from nirmal.api.model_hub import LocalRuntime
from nirmal.scanner.detector import RfdetrDetector

source = Path(r'F:\sample mosaic\First video mosaic revised.mp4')
runtime = LocalRuntime()
status = runtime.restoration_status({'model_id': 'kiyo-v4'})
if not status.ready or status.weights_root is None:
    raise RuntimeError(f'Kiyo v4 local detector stack is not ready: {status.reason_code}')
with tempfile.TemporaryDirectory(prefix='nirmal-wave8-live-detector-') as temp:
    detector = RfdetrDetector.load_verified(
        status.weights_root,
        device='cuda',
        temp_dir=temp,
        local_runtime=runtime,
    )
    started = time.perf_counter()
    frame_count = 0
    detection_count = 0
    detected_frames = 0
    try:
        with av.open(str(source), mode='r') as container:
            stream = next(item for item in container.streams if item.type == 'video')
            for frame_index, frame in enumerate(container.decode(streams=stream.index)):
                detections = detector.detect(frame_index, frame.to_ndarray(format='rgb24'), threshold=0.35)
                frame_count += 1
                detection_count += len(detections)
                detected_frames += bool(detections)
        elapsed = time.perf_counter() - started
        print(json.dumps({
            'backend': detector.detector_backend,
            'frames_processed': frame_count,
            'frames_with_detections': detected_frames,
            'detections': detection_count,
            'elapsed_seconds': round(elapsed, 3),
            'worker_inference_ms_last': detector._model._daemon.last_detect_runtime.get('inference_ms'),
        }, indent=2))
    finally:
        detector.close()
'@ | & 'F:\Nirmal\.venv\Scripts\python.exe' -B -
```

Exit code: `0`. Worker startup emitted PyTorch JIT deprecation warnings and RF-DETR positional-encoding/checkpoint-class warnings. The measured result was:

```json
{
  "backend": "rfdetr_worker",
  "frames_processed": 577,
  "frames_with_detections": 577,
  "detections": 702,
  "elapsed_seconds": 37.939,
  "worker_inference_ms_last": 26.207
}
```

### Cleanup

Command from the worktree root:

```powershell
git diff --check
```

Exit code: `0`, no diagnostics.

After the local commit, `git status --short` exited `0` and printed no lines. The commit remains local; it was not merged or pushed.
