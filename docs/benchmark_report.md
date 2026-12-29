# Nirmal benchmark report

Date: 2026-12-29  
Host: Windows 11, NVIDIA GeForce RTX 4070 12 GB, driver 621.47, CUDA runtime 13.0  
Python: 3.12.10 in the isolated Nirmal core environment

## Stage 1 scanner

Both runs used the verified Kukkiri RF-DETR artifact from `F:\kukkiri\models` without changing that directory. The detector SHA-256 was `43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327`.

| Input | Frames | Wall time | Throughput | Detector calls | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| `reference/kukkiri/docs/media/strawberry.mp4` (Kukkiri's synthetic mosaic sample) | 192 | 9.115 s | 21.06 source frames/s | 192 | One `mosaic_ltx` span, frames 0–191 |
| `F:\Nirmal\temp\studio-live-telemetry\scan-throughput.mp4` (synthetic clean clip) | 288 | 2.634 s | 109.33 source frames/s | 49 | One `clean_passthrough` span, frames 0–287 |

The mosaic sample run took 1.945 s to load the detector and 5.813 s in detector calls. The clean-clip run is a throughput smoke check on a 128×72 synthetic clip; it is not representative of production resolution. The mosaic sample is an 8-second generated demonstration, not a representative benchmark dataset. RF-DETR reported that its model was not optimized for inference, and `supervision` used its NumPy fallback because OpenCV is absent in the Nirmal environment.

These figures measure Stage 1 only. They do not measure restoration, upscaling, Stage 3 quality, muxing, full-project throughput, or Kukkiri-versus-Nirmal performance. There is no valid head-to-head benchmark yet because the Nirmal restoration and upscaling workers are not connected.

## Studio-to-core telemetry smoke

The Windows Studio build launched the local Nirmal core, submitted the same 192-frame mosaic sample, and received the scan completion over the live event connection. Studio displayed job `ea72e5b6-efc4-4562-8ee1-2c3ea1376e06`, Stage 1 at 100%, and `192 / 192` frames processed. It also marked restore, verification, and assembly unavailable; no output video was produced by this scan-only job. This verifies the real UI-to-core Stage 1 telemetry path, not a complete restoration job.

## LTX local inference smoke check

The Kukkiri `LtxRestorer` was run once through the existing `F:\kukkiri\python.exe` environment with `compile=False`, `resident_blocks=0`, `map_blocks=True`, and `low_memory=True`. All temp, CUDA, Triton, and log cache paths were redirected under `F:\Nirmal\temp\kiyo-ltx-smoke`; no Kukkiri files or weights were edited.

| Check | Result |
| --- | --- |
| Input | Nine constant 512×512 RGB-array frames, generated in memory |
| Output | `(9, 512, 512, 3)`, `uint8`, finite, pixel range 0–251 |
| Model load | 13.054 s |
| Inference | 10.251 s |
| Peak CUDA allocated | 1,524,403,200 bytes (~1.42 GiB) |
| Peak CUDA reserved | 1,581,252,608 bytes (~1.47 GiB) |

This proves that the local weights and installed Kukkiri runtime can execute a minimal synthetic LTX call on this RTX 4070. It does not prove Nirmal has an LTX worker, that the output is visually good, or that full-resolution production spans fit the same memory profile. The process exited with OpenImageIO/nanobind leak warnings. This needs follow-up before the runtime can be treated as production-ready.

## Nirmal LTX subprocess boundary smoke

After adding the isolated worker boundary, one request was sent through `LtxWorkerClient` using `F:\kukkiri\python.exe` and `F:\kukkiri\models` as read-only runtime and weights. The request used `compile=False`, `resident_blocks=0`, `map_blocks=True`, `low_memory=True`, and Nirmal-owned cache/request directories under `F:\Nirmal\temp\ltx-worker-integration`.

| Check | Result |
| --- | --- |
| Availability preflight | available |
| Input/output | nine synthetic 512×512 RGB frames; output shape `(9, 512, 512, 3)`, `uint8` |
| Pixel range | 0–247 |
| Process wall time | 45.458 s |
| Worker-reported inference time | 42.75 s |
| Output SHA-256 | `501dcb1c5a33c38d3b5705e5eeea7f5e38bfbef393aa8d20f240f626fde63ccf` |

This verifies the actual subprocess transport and a real model call with the installed Kukkiri runtime. It is still a synthetic smoke, not a visually reviewed result, a Nirmal scan-to-restore job, or a production quality benchmark. The LTX worker is not connected to the scanner dispatcher or muxer; the v2 processing API reports workers unavailable and rejects those submissions, while the v1 API remains scan-only.

## Outstanding benchmark work

- Run representative clips at 720p and 1080p with confirmed mosaic and prior-demosaic content.
- Measure memory and throughput for the integrated Nirmal restore, verify, upscale, and assembly workers.
- Compare against Kukkiri 0.19.8 on identical inputs, settings, hardware, and output validation.
- Repeat the scan and inference checks on an RTX 3060 6 GB and on a dual-GPU host.
