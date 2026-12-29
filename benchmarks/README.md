# Stage 1 scanner benchmark

`run_stage1_scan.py` runs the real Stage 1 RF-DETR scanner against a local video and writes one JSON record. It loads the detector through `RfdetrDetector.load_verified`, so the registry license, artifact size, and SHA-256 checks must pass before inference. It never downloads, copies, or edits the source video or detector weights. The benchmark artifact is the requested result JSON; the SQLite scan journal and temporary checkpoint conversion are kept in temporary directories and removed when the run ends.

Run from the repository root with the locked Nirmal Python project and the detector/video extras installed:

```powershell
uv run --project nirmal-core --extra detect --extra video python benchmarks/run_stage1_scan.py `
  --input "D:\media\sample.mkv" `
  --weights-root "F:\kukkiri\models" `
  --output-json "D:\benchmarks\sample-stage1.json"
```

The existing artifact is not overwritten unless `--force` is supplied. `--weights-root` may be a model directory or the verified `detector.safetensors` file. The output path must be outside the read-only weights tree and cannot be the input video.

Use `--help` for all options. Defaults are coarse stride 6, RF-DETR confidence threshold 0.35, normal prior-demosaic sensitivity, an 18-frame gap bridge, 12 frames of context padding, and 2% minimum ROI area. The scanner always respects hard cuts. `--device` accepts `cuda`, `cuda:<index>`, or `cpu`; `cuda` is the default.

The result JSON includes:

- Input and verified detector SHA-256 identities.
- Probe metadata for the video and every media stream, including frame count/rate, dimensions, codec, VFR and timestamp-discontinuity flags.
- Requested scan settings, load/scan timings, measured source-frame throughput, actual detector call count/rate, and span counts/details.
- PyTorch GPU name, VRAM capacity, compute capability and driver version when exposed by the local runtime, plus OS/Python and installed library versions.
- Progress observations emitted by the scanner, grouped by phase.

`frames_per_second_including_probe_decode_and_scan` is the source frame count divided by scanner wall time (model loading is excluded). `detector_calls_per_second_excluding_decode` measures only actual calls into the loaded RF-DETR detector. These are distinct rates and should not be compared as if they measure the same work.

This harness measures Stage 1 only. It does not run restoration, verification, muxing, or the Nirmal Studio UI, and it does not claim a Kukkiri head-to-head benchmark or performance on a different GPU. Preserve the generated JSON with any published figures; report the exact command, host, and input identity from that record. Do not infer values for runs that were not executed.
