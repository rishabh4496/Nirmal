# S6 Engines, Shared Memory, and Local Models

## Result

Implemented the scoped engine changes on the isolated worktree. The frozen contract files were not changed. The host uses shared memory for the built-in LTX worker, retains file transport for custom legacy entry scripts and SHM allocation failures, and removes the owner segment in `finally`; cleanup failures now surface as `CLEANUP_FAILED`. LTX requests carry `lora_strength` in `[0, 2]`, per-adapter `lora_modules`, and an optional CUDA memory cap. Legacy `adapter_path` plus `strength` requests still use the existing single-adapter runtime call.

Blur restoration now falls back to a CUDA tensor deconvolution pass (multi-scale Richardson–Lucy, regularized Wiener frequency estimate, and detail enhancement) when local Restormer weights are absent. Face restoration discovers local GPEN ONNX files when ONNX Runtime is installed and otherwise uses a CUDA bilateral/detail fallback with fidelity control. Face identity model discovery recognizes `buffalo_l` ArcFace, SCRFD detector, and `xseg.onnx` filenames. Kiyo letterboxes arbitrary input crops onto the 256px BasicVSR++ canvas with aspect ratio preserved. MultiSpecialist passes LoRA and VRAM cap settings through and accepts tensor-native specialist batches; Spandrel exposes the matching float RGB tensor path while preserving its uint8 frame API and OOM tile step-down.

## Verification

Commands were run from `F:\T3-worktrees\Nirmal\t3-6158bba5-d7158ab3e8505b61\nirmal-core` with the shared GPU mutex held at `F:\Nirmal\docs\.gpu_bench.lock`.

| Command | Exit | Result |
| --- | ---: | --- |
| `F:/Nirmal/.venv/Scripts/python.exe -m pytest -q tests/test_engines_and_models_all_features.py` | 0 | `13 passed in 4.93s` |
| `F:/Nirmal/.venv/Scripts/python.exe -m pytest -q tests/test_v2_kiyo_v4_routing.py tests/test_upscale_spandrel_adapter.py tests/test_subtitles_engine.py tests/test_restore_stage.py tests/test_multi_specialist.py tests/test_multi_model_engines.py tests/test_ltx_worker.py tests/test_ltx_subprocess_entry.py tests/test_ltx_daemon_and_tiers.py tests/test_kiyo_v4_engine.py tests/test_kiyo_v4_bugfixes.py tests/test_image_restorer.py tests/test_face_restorer.py tests/test_face_identity.py tests/test_blur_restorer.py tests/test_converter_engine.py tests/test_engines_and_models_all_features.py` | 0 | `329 passed, 28 skipped in 66.17s` |
| `F:/Nirmal/.venv/Scripts/python.exe -m compileall -q nirmal/engines/ltx_protocol.py nirmal/engines/ltx_worker.py nirmal/engines/ltx_subprocess_entry.py nirmal/engines/blur_restorer.py nirmal/engines/face_restorer.py nirmal/engines/face_identity.py nirmal/engines/kiyo_v4_engine.py nirmal/restore/multi_specialist.py nirmal/upscale/spandrel_adapter.py` | 0 | No compile errors |
| `git diff --check` | 0 | No whitespace errors |
| `nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader` | 0 | `NVIDIA GeForce RTX 4070, 12282 MiB, 7481 MiB, 72 %` (system snapshot after the suite; includes other desktop processes) |

The target tests prove shared-memory round-trip and unlink, SHM-default host transport and file fallback, multiple LoRA strengths in the request, three CUDA blur modes, face fidelity `0.0/0.7/1.0`, and tensor chaining through the orchestrator helper. A separate CUDA measurement pass reported:

| Stage | Peak allocated | Peak reserved | Output/runtime evidence |
| --- | ---: | ---: | --- |
| `cuda_tensor_deconvolution:restormer_defocus` | 0.7 MiB | 2.0 MiB | 64×80 RGB output; 15,127 pixels changed |
| `cuda_tensor_bilateral_detail` | 96.0 MiB | 108.0 MiB | 512×512 RGB output; 144,034 pixels changed |
| `kiyo_v4_basicvsrpp` | 66.6 MiB | 88.0 MiB | CUDA FP16, 1.422 s, 39,085,084-byte checkpoint, RGB input/output, padded still inference |

Exact PowerShell command for that CUDA pass (exit 0):

```powershell
@'
import json
from pathlib import Path
import numpy as np
import torch
from nirmal.engines.blur_restorer import BlurRestoreConfig, BlurRestorerClient
from nirmal.engines.face_restorer import FaceRestoreConfig, FaceRestorerClient
from nirmal.engines.kiyo_v4_engine import KiyoV4WorkerClient

torch.cuda.synchronize()
results = []
def record(name, runtime=None):
    torch.cuda.synchronize()
    results.append({"stage": name, "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1), "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 1), "runtime": runtime or {}})
    torch.cuda.empty_cache()

blur = BlurRestorerClient(BlurRestoreConfig(backend="restormer_defocus", device="cuda"), model_path="Z:/missing/restormer.pth")
torch.cuda.reset_peak_memory_stats()
img = np.random.default_rng(1).integers(0, 256, (64, 80, 3), dtype=np.uint8)
blur_out = blur.restore_blur_crop(img)
record(blur.active_backend, {"shape": list(blur_out.shape), "changed_pixels": int(np.count_nonzero(blur_out != img))})
blur.close()

face = FaceRestorerClient(FaceRestoreConfig(backend="auto", device="cuda", fidelity_weight=0.7), checkpoint_dir="Z:/missing/face-weights")
torch.cuda.reset_peak_memory_stats()
face_img = np.random.default_rng(2).integers(0, 256, (512, 512, 3), dtype=np.uint8)
face_out = face.restore_aligned_face(face_img, fidelity_weight=0.7)
record(face.backend, {"shape": list(face_out.shape), "changed_pixels": int(np.count_nonzero(face_out != face_img))})
face.close()

checkpoint = Path("F:/kukkiri/models/v4/restorer.safetensors")
kiyo = KiyoV4WorkerClient(weights_path=checkpoint, device="cuda")
torch.cuda.reset_peak_memory_stats()
kiyo_img = np.zeros((1, 73, 91, 3), dtype=np.uint8)
kiyo_img[..., 0], kiyo_img[..., 1], kiyo_img[..., 2] = 210, 90, 20
kiyo_result = kiyo.restore(kiyo_img, input_color_order="RGB", output_color_order="RGB", strength=0.0, gpu_memory_cap_percent=90)
record("kiyo_v4_basicvsrpp", kiyo_result.runtime)
kiyo.release()
print(json.dumps(results, sort_keys=True))
'@ | F:/Nirmal/.venv/Scripts/python.exe -
```

The Kiyo run used the read-only `F:\kukkiri\models\v4\restorer.safetensors` file, SHA-256 `c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766`. Strength was set to `0.0` for exact RGB round-trip verification; the BasicVSR++ model still executed on CUDA.

The installed test interpreter does not have `onnxruntime`. The external model directory was inspected read-only and contains `GPEN-BFR-256.onnx` (75,792,988 bytes) and `GPEN-BFR-1024.onnx` (285,203,703 bytes), but ONNX inference was therefore not exercised. The face CUDA fallback was exercised. No local Restormer `.pth` checkpoint was found, so all three requested blur configurations used the CUDA tensor fallback. LTX shared-memory and multi-LoRA host/protocol behavior were verified with worker stubs; a real 22B LTX inference was not run in this pass.

SHM tests verify the name is no longer attachable after cleanup and that request temp roots are empty. The complete focused engine/restore/Spandrel suite finished with no failures.

## Changed files

- `nirmal-core/nirmal/engines/blur_restorer.py`
- `nirmal-core/nirmal/engines/face_identity.py`
- `nirmal-core/nirmal/engines/face_restorer.py`
- `nirmal-core/nirmal/engines/kiyo_v4_engine.py`
- `nirmal-core/nirmal/engines/ltx_protocol.py`
- `nirmal-core/nirmal/engines/ltx_subprocess_entry.py`
- `nirmal-core/nirmal/engines/ltx_worker.py`
- `nirmal-core/nirmal/restore/multi_specialist.py`
- `nirmal-core/nirmal/upscale/spandrel_adapter.py`
- `nirmal-core/tests/test_engines_and_models_all_features.py`

\n