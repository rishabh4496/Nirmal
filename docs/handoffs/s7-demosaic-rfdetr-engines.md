# Wave 7 FIX-1: demosaic RF-DETR and warm engines

## Implemented

- Added `restoration_artifact_candidates()` and used it for Kiyo v4, RF-DETR, LTX model roots, shared LTX files, and subprocess-side resolution. Both an installed-model parent and its `restoration` directory resolve cleanly.
- Added verified RF-DETR ONNX Runtime inference with CUDA and TensorRT execution providers. It uses square bilinear resize, `[0, 1]` RGB scaling, ImageNet normalization, sigmoid class scoring, normalized `cxcywh` boxes, and native boolean segmentation masks.
- Added `detect_mosaic_regions_fast()` in the scanner and verifier. It tries in-process ONNX, in-process RF-DETR, a persistent LTX worker, then returns `unavailable`.
- Added a `detect` operation to the persistent worker. Host frames use a reused shared-memory ring. The worker maps the frame directly from shared memory, lazily loads verified Kukkiri RF-DETR weights into CUDA memory, and returns packed masks that the host decodes to boolean arrays.
- Added Kiyo checkpoint prefix cleanup and training-only key filtering before strict load. `close()` and `unload()` release a kept model. `restore_region_canvas()` makes a square edge-padded canvas, restores it, unpads and resizes it back, and preserves the existing `[0, 1]` strength clamp.
- Added Windows Wave 7 coverage in `nirmal-core/tests/test_wave7_demosaic_rfdetr_warm_engines.py`.

## Phase gates and scope

- Phase 0: clean pickup on `t3/wave-7-fix-1-kiyo-v4-rf-detr-fast-gpu`.
- Phase 1: read-only handler and integration audit completed before source edits.
- Phase 1.5: frozen contracts (`contracts/ipc_schema.json`, `contracts/pipeline_types.py`, `nirmal-studio/src/lib/telemetry_types.ts`, and `contracts/job_state_machine.md`) were present and unchanged. The worktree is isolated from the sibling Wave 7 worktrees.
- No frozen contract was edited. No external model folder or protected port was written or used.

## Real worker benchmark

The following PowerShell command ran the real persistent-worker benchmark. Frame 30 was decoded by the Kukkiri interpreter and passed to `detect_mosaic_regions_fast()` eight times inside one `LtxWorkerClient.persistent_session()`:

```powershell
$script = @"
import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "nirmal-core"))
from nirmal.engines.ltx_worker import LtxWorkerClient, LtxWorkerConfig
from nirmal.scanner.detector import detect_mosaic_regions_fast

video = r"F:\sample mosaic\First video mosaic revised.mp4"
reader = r"F:\kukkiri\python.exe"
read_script = "import cv2, numpy as np, sys; c=cv2.VideoCapture(sys.argv[1]); c.set(cv2.CAP_PROP_POS_FRAMES, 30); ok,f=c.read(); c.release(); assert ok, 'could not read frame 30'; np.save(sys.stdout.buffer, cv2.cvtColor(f, cv2.COLOR_BGR2RGB), allow_pickle=False)"
frame_bytes = subprocess.run([reader, "-B", "-c", read_script, video], check=True, capture_output=True).stdout
frame = np.load(io.BytesIO(frame_bytes), allow_pickle=False)
with tempfile.TemporaryDirectory(prefix="nirmal-wave7-benchmark-") as temp:
    temp_root = Path(temp)
    client = LtxWorkerClient(LtxWorkerConfig(
        enabled=True,
        python_executable=reader,
        weights_root=Path(r"F:\nirmal installed models"),
        weights_version="ltx-v1.2",
        cache_root=temp_root / "cache",
        temp_root=temp_root / "temp",
        device="cuda",
        compile=False,
    ))
    helper_ms = []
    worker_ms = []
    with client.persistent_session() as daemon:
        results = []
        for _ in range(8):
            started = time.perf_counter()
            result = detect_mosaic_regions_fast(
                frame,
                weights_roots=(Path(r"F:\nirmal installed models"),),
                threshold=0.35,
                worker_daemon=daemon,
            )
            helper_ms.append((time.perf_counter() - started) * 1000.0)
            worker_ms.append(float(daemon.last_detect_runtime.get("inference_ms", 0.0)))
            results.append(result)
        final = results[-1]
        payload = {
            "frame_index": 30,
            "frame_shape": list(frame.shape),
            "first_ms_including_model_load": round(helper_ms[0], 3),
            "steady_ms": [round(value, 3) for value in helper_ms[1:]],
            "steady_median_ms": round(float(np.median(helper_ms[1:])), 3),
            "worker_inference_ms": [round(value, 3) for value in worker_ms[1:]],
            "backend": final["detector_backend"],
            "detections": [
                {
                    "box": detection["box"],
                    "score": round(float(detection["score"]), 6),
                    "mask_shape": None if detection["mask"] is None else list(detection["mask"].shape),
                }
                for detection in final["detections"]
            ],
        }
        print(json.dumps(payload, indent=2))
"@
$script | & 'F:\Nirmal\.venv\Scripts\python.exe' -B -
```

The helper selected `rfdetr_worker`. Exact stdout from the successful run (exit code 0):

```json
{
  "frame_index": 30,
  "frame_shape": [
    720,
    1280,
    3
  ],
  "first_ms_including_model_load": 13868.523,
  "steady_ms": [
    33.866,
    33.569,
    34.224,
    33.217,
    35.623,
    33.538,
    34.43
  ],
  "steady_median_ms": 33.866,
  "worker_inference_ms": [
    28.968,
    29.603,
    30.185,
    29.4,
    30.596,
    29.696,
    30.552
  ],
  "backend": "rfdetr_worker",
  "detections": [
    {
      "box": [
        600,
        98,
        694,
        211
      ],
      "score": 0.935547,
      "mask_shape": [
        96,
        96
      ]
    },
    {
      "box": [
        503,
        428,
        793,
        718
      ],
      "score": 0.901855,
      "mask_shape": [
        96,
        96
      ]
    }
  ]
}
```

The seven steady end-to-end calls had a 33.866 ms median. Worker inference ranged from 28.968 to 30.596 ms. Both mosaic regions were found with exact `(96, 96)` masks.

## Verification record

Final requested pytest command (exit code 0):

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -B -m pytest -p no:cacheprovider nirmal-core/tests/test_wave7_demosaic_rfdetr_warm_engines.py nirmal-core/tests/test_kiyo_v4_engine.py nirmal-core/tests/test_kiyo_v4_bugfixes.py nirmal-core/tests/test_ltx_worker.py nirmal-core/tests/test_ltx_subprocess_entry.py nirmal-core/tests/test_ltx_daemon_and_tiers.py nirmal-core/tests/test_verifier_rfdetr.py nirmal-core/tests/test_stage2_detector_contracts.py nirmal-core/tests/test_multi_pattern_detector.py nirmal-core/tests/test_api_model_registry_licenses.py nirmal-core/tests/test_upscale_registry_loader.py nirmal-core/tests/test_specialist_registry.py
```

```text
================= 180 passed, 5 skipped, 1 warning in 34.85s ==================
```

`git diff --cached --check` exited 0 with no output. After commit, `git status --short` exited 0 and printed no lines.
