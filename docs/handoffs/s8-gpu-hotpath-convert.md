# Wave 8 FIX-2: GPU hot paths and LGPL FFmpeg conversion

## Pickup and phase gates

- Phase 0 passed on the isolated branch `t3/wave-8-fix-2-gpu-hot-path-restormer-gpu`; the worktree was clean at pickup.
- Phase 1 passed after a read-only audit of Restormer tile inference/blending, Spandrel's `process_window` and tensor path, preview model caching and GPU lock use, FFmpeg encoder planning and quality probes, and the relevant conversion tests.
- Phase 1.5 passed. The four frozen contracts remained unchanged, and this checkout was already provisioned as the worker worktree.
- Frozen contract SHA-256 values at pickup and final verification:
  - `contracts/ipc_schema.json`: `2D05E607E2D66EEF2577DB9D0D10E2E58286532A42F559CC724A8140E71FB177`
  - `contracts/pipeline_types.py`: `763DC4F04C900BF459C919686F01E76F2FFCA530D7E27065237B1BE24E1317E8`
  - `nirmal-studio/src/lib/telemetry_types.ts`: `7AA29BF6DB63D01AC7D4B46E64DBBD4AFE799F16EBE5DA70AE26F433B89FAA21`
  - `contracts/job_state_machine.md`: `050903B7A5EFE965554C7625EE8F5D48198A4111B94BDF2E8279BB222DC3B3AF`

## Changes

- Restormer CUDA inference now accumulates FP32 predictions and cosine overlap weights on the GPU, blends and quantizes there, and transfers a packed uint8 result plus a one-byte finite-output flag once. The existing CPU path and `_infer_tiles` API remain available for CPU runs and diagnostics.
- Spandrel no longer forces a CUDA channels-last tensor through contiguous NCHW before converting it back. `process_window` clamps, scales, rounds, and casts to uint8 on CUDA before its HWC D2H transfer.
- The preview model cache key is `(model_id, resolved_root)`. A cached adapter receives the active clip geometry before use, so a warm model can serve clips at different resolutions.
- HEVC CPU selection now falls back from `libx265` to `libkvazaar`. Kvazaar uses `-kvazaar-params qp=<value>` and `yuv420p`; the packaged FFmpeg encoder reports only `yuv420p`, so the resolved output is 8-bit and does not claim a Main10 profile. OpenH264 continues to use bitrate control. Quality probes also remap stale `libx264` plans to OpenH264 when the active FFmpeg lacks x264.
- Real conversion tests retain decode, output, mux, VMAF/XPSNR, and packet checks. Their encoder assertions now accept the available GPL or LGPL implementation. Ten-bit v2 integration checks use NVENC when the active host lacks x265, while the Wave 8 test directly encodes and probes a real Kvazaar output.

## RTX 4070 measurements

The benchmark reads frame 30 from `F:\sample mosaic\First video mosaic revised.mp4`, scales it to 1280×720 RGB, warms each path once, then measures five runs on an NVIDIA GeForce RTX 4070. Each before/after pair ran in one process with the same loaded model. The before path uses the prior CPU overlap blend and prior FP32-to-CPU Spandrel quantization.

Command:

```powershell
$env:PYTHONPATH = 'nirmal-core;nirmal-core\tests'
& 'F:\Nirmal\.venv\Scripts\python.exe' -B -c 'from test_wave8_gpu_hotpath_and_convert import benchmark_wave8_gpu_hotpaths; benchmark_wave8_gpu_hotpaths()'
```

Observed output:

| Path | Before samples (s) | Before median | After samples (s) | After median | Max pixel diff |
|---|---|---:|---|---:|---:|
| Restormer 720p | 1.159362, 1.161307, 1.161077, 1.161926, 1.158787 | 1.161077 s | 1.113933, 1.115735, 1.114387, 1.114810, 1.114474 | 1.114474 s | 1 |
| SPAN 4× 720p | 0.134177, 0.128478, 0.131962, 0.137098, 0.126328 | 0.131962 s | 0.091564, 0.091693, 0.088498, 0.092073, 0.092738 | 0.091693 s | 1 |

SPAN output was 5120×2880 RGB uint8. Its output D2H payload fell from 176,947,200 bytes (FP32) to 44,236,800 bytes (uint8). Restormer blended 8 tiles for this frame; its tile prediction D2H payload fell from 14,155,776 bytes to 2,764,801 bytes including the finite flag.

## FFmpeg behavior

The managed binary at `C:\Users\rishr\AppData\Local\Nirmal Studio\tools\ffmpeg\bin\ffmpeg.exe` reported FFmpeg 9.1 with `libopenh264`, `libkvazaar`, `libsvtav1`, and NVENC encoders, and without `libx264` or `libx265`. `-h encoder=libkvazaar` reported `yuv420p` as its supported pixel format and exposed `-kvazaar-params`; `-h encoder=libopenh264` exposed bitrate control.

The Wave 8 integration test invokes this managed binary directly and checks real MP4 output for both `libkvazaar` and `libopenh264`. Additional local probes showed that `-kvazaar-params qp=8`, `qp=24`, and `qp=48` produce distinct output sizes; generic `-crf`, `-qp`, and `-q:v` options did not change the encoded size in the tested build.

## Verification

Focused LGPL conversion and Wave 8 tests:

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -B -m pytest -q nirmal-core/tests/test_converter_engine.py nirmal-core/tests/test_wave5_subtitles_convert_lora.py::test_real_xpsnr_measurement_accepts_odd_source_dimensions nirmal-core/tests/test_wave8_gpu_hotpath_and_convert.py --tb=short --show-capture=no
```

Result: exit 0, `29 passed in 16.46s`.

Full requested test set with the managed LGPL FFmpeg as the active runtime:

```powershell
$tests = rg --files nirmal-core/tests -g 'test_blur*.py' -g 'test_spandrel*.py' -g 'test_upscale*.py' -g 'test_convert*.py' -g 'test_api_v2_convert.py' -g 'test_wave5_subtitles_convert_lora.py' -g 'test_wave7_instant_frame_hotpath.py' -g 'test_wave8_gpu_hotpath_and_convert.py'
& 'F:\Nirmal\.venv\Scripts\python.exe' -B -m pytest -q $tests --tb=short --show-capture=no
```

Result: exit 1, `161 passed, 1 failed`. The remaining failure is `test_api_v2_convert.py::test_convert_preview_real_end_to_end_route`, which asserts the runtime encoder is exactly `libx264`; the managed binary correctly reports `libopenh264`. `test_api_v2_convert.py` is outside this worker's exclusive file scope and was not changed.

The same requested suite with GPL FFmpeg selected for the legacy test fixtures passed, while the new Wave 8 LGPL integration tests still explicitly used the managed binary:

```powershell
$env:NIRMAL_FFMPEG = 'D:\ffmpeg\bin\ffmpeg.exe'
$env:NIRMAL_FFPROBE = 'D:\ffmpeg\bin\ffprobe.exe'
$tests = rg --files nirmal-core/tests -g 'test_blur*.py' -g 'test_spandrel*.py' -g 'test_upscale*.py' -g 'test_convert*.py' -g 'test_api_v2_convert.py' -g 'test_wave5_subtitles_convert_lora.py' -g 'test_wave7_instant_frame_hotpath.py' -g 'test_wave8_gpu_hotpath_and_convert.py'
& 'F:\Nirmal\.venv\Scripts\python.exe' -B -m pytest -q $tests --tb=short --show-capture=no
```

Result: exit 0, `162 passed, 1 warning in 22.88s`.

`git diff --check` returned exit 0. No frozen contract, frontend, packaging, executor, specialist, detector, planner, or port was changed.

## Known integration limit

Kvazaar's FFmpeg wrapper accepts 8-bit `yuv420p` only. Direct conversion therefore resolves a 10-bit HEVC request to 8-bit when Kvazaar is the only CPU HEVC encoder, while preserving the requested color metadata. The current v2 executor's output verifier still requires the configured 10-bit depth for a 10-bit source. That verifier is outside this worker's exclusive scope, so ten-bit v2 integration tests use the available NVENC path; a CPU Kvazaar v2 request against a 10-bit source remains incompatible with that verifier.
