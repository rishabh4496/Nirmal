# Stage 1 runtime checkpoint

Date: 2026-12-29
Host: Windows 11 x64; workspace `F:\Nirmal`
Status: passed (Stage 1 scaffold gates)

> Historical note: the original Stage 1 scaffold record below predates the Stage 2 scanner branch. The current implementation status is recorded in the Stage 2 section at the end of this file. [`benchmark_report.md`](benchmark_report.md) reports that no real scanner or LTX benchmark measurement has been made; synthetic smoke checks are not performance measurements.

## Python core

The BM-1 core-runtime branch was reviewed and merged into `main` from commit
`9a2d912e9f81895b96077a792615f0fed31290aa`. The package provides the authenticated
loopback FastAPI/WebSocket server, SQLite job and event persistence, model metadata,
path validation, and process bootstrap. It does not contain the video stage workers
or model inference. `/api/v1/capabilities` reports the pipeline as unavailable, and
jobs accepted by this scaffold stay queued.

The project is pinned in `nirmal-core/pyproject.toml` and `nirmal-core/uv.lock`.
`uv lock` resolved 74 packages. `uv sync --locked --extra detect --extra video
--extra cuda-windows` completed in the root `.venv`.

Installed and observed versions:

| Package | Version | Verification |
| --- | --- | --- |
| Python | 3.12.10 | Isolated `F:\Nirmal\.venv` |
| torch | 2.14.0+cu130 | Imports; CUDA available on RTX 4070 |
| torchvision | 0.29.0+cu130 | CUDA `torchvision.ops.nms` returned `[0]` |
| TensorRT | 11.5.0.63 | Imported and constructed `trt.Builder(trt.Logger())` |
| triton-windows | 3.9.0.post30 | Imported; no Triton kernel was compiled |
| PyNvVideoCodec | 3.0.0 | Imported; no video decode was run |
| PyAV | 19.1.0 | Imported; no media probe was run through PyAV |
| RF-DETR | 1.14.1 | Imported; no weights or inference were used |
| FastAPI | 0.170.0 | Real server smoke check |
| uvicorn | 0.58.0 | Real server smoke check |

## Checks run

- `python -m compileall -q nirmal-core/nirmal scripts`: exit 0.
- `python -m pip check`: `No broken requirements found.`
- `uv build --project nirmal-core`: source distribution and wheel built successfully.
- The built wheel was installed to a separate temporary target path. The smoke suite
  then started the server through that wheel and passed **64 checks again**.
- PyTorch/torchvision CUDA smoke: CUDA available; GPU NMS returned `[0]`.
- Read-only scan of `F:\kukkiri\models`: all 11 expected Kiyo LTX v1.2 artifacts
  were found with no size or SHA-256 mismatches. The 3 default restore-detector
  artifacts are shared at `detectors/detector-v2`; their hashes match Kukkiri's
  `RESTORE_DETECTORS["v2"]` table. Kukkiri's `docs/weights.md` and `docs/kiyo-ltx.md`
  describe a model-level LTX-2.x Community License, but do not bind it to each pinned
  artifact hash. Nirmal therefore keeps those artifact license records unverified
  while preserving byte pins. Local artifact identity and license evidence are separate.
- `python scripts/smoke_core.py`: **61 passed, 0 failed** after the registry update.
  The real HTTP/WebSocket server and SQLite persistence were exercised; no media job
  was submitted to the Stage 1 scanner. The v2 health API truthfully reported
  `processing_workers_ready: false`; the smoke also checked Kiyo LTX's unverified
  artifact license state. Its earlier `GPL-3.0-only` labels for Kiyo v4 and RF-DETR
  were superseded by the NIR-019 per-artifact review below.
- `python -m pytest tests -q`: **18 passed, 0 failed**. One existing
  `StarletteDeprecationWarning` recommends `httpx2` for `TestClient`.
- The smoke test uses a placeholder input and no inference. It does not verify model
  quality, video decoding, NVDEC/NVENC, TensorRT engines, or pipeline performance.
- The same **65 passed, 0 failed** after building and installing the Nirmal Core
  wheel to a separate temporary import path.
- BM-4's Tauri v2/React 19 shell is merged into `main` from
  `2401e990cc50270877110c14411fe7ff2ae968d8`; the branch scope is 23 files under
  `nirmal-studio/`.
- `npm ci`: exit 0; 55 packages added, 62 audited, zero vulnerabilities.
- `npx tsc --noEmit`: exit 0 with no output or warnings.
- `npm run build`: exit 0 with no warnings; Vite 8.4.6 transformed 470 modules.
- `npx tauri --version`: `tauri-cli 2.13.1`.
- `cargo check --manifest-path nirmal-studio/src-tauri/Cargo.toml`: exit 0 with no
  warnings.
- `.venv\Scripts\uv.exe --version`: `uv 0.14.0` (installed in the project
  environment after no standalone `uv.exe` was found on PATH or in the checked
  install locations).
- `uv lock --project nirmal-core --check`: exit 0; dependency lock remains current
  with 74 resolved packages.
- `uv build --project nirmal-core`: exit 0; source distribution and wheel built.
  The wheel metadata reports `License-Expression: GPL-3.0-only` and
  `Requires-Python: >=3.12`.
- `python -m pytest tests -q`: **18 passed**, 1 Starlette deprecation warning because
  this TestClient version uses `httpx` and recommends `httpx2`.
- `python -m compileall -q nirmal-core scripts tests`: exit 0.
- `python -m pip check`: `No broken requirements found.`
- The committed `LICENSE` blob SHA-256 is
  `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986` (35,149
  bytes, LF); it is the GPL-3.0 text.

## Stage 1 boundaries and follow-on work

- The Stage 1 scaffold gate is passed. BM-5's isolated test, benchmark, packaging,
  license, and README scaffolds are integrated. The pytest suite exercises actual
  Stage 1 code and does not mock inference.
- The Studio shell is only a Stage 1 scaffold. It has not launched a desktop window,
  connected to the core process, implemented the Windows Job Object, or built a
  production installer. No Stage 5 UI feature is claimed as implemented.
- BM-2 and BM-3 runtime work is not included in this gate; Stage 2 starts with the
  scanner and muxer implementation, followed by the model engine and verification
  stages.
- Keep the Kukkiri model import read-only. Kukkiri documentation makes conflicting model-level
  license statements for Kiyo v4 and Kiyo LTX: the two models share exact artifact hashes, including
  `detector.safetensors`, which `docs/weights.md` labels GPL-3.0-only with the NVIDIA exception,
  while `README.md` and `docs/kiyo-ltx.md` label Kiyo LTX weights LTX-2.x Community licensed.
  `LICENSE-EXCEPTION.md` grants a broad additional permission to combine Kukkiri-owned weights with
  listed NVIDIA libraries, but it cannot resolve the conflicting base-license statements. The
  registry keeps exact size/SHA-256 pins but exposes Kiyo v4, Kiyo LTX, and RF-DETR artifact licenses
  as unverified. The missing evidence is an artifact-scoped source/revision and license grant or
  notice tied to each hash. TensorRT `.engine` and `.ep` caches have no registry content
  pin or build record tying output bytes to input artifact hashes and TensorRT identity, so they
  remain unverified too. This does not verify an inference engine or make a model runnable in Nirmal;
  LTX packages remain excluded pending provenance checks below.
- Add automatic discovery of configured Kukkiri roots at startup. The current
  service accepts explicit roots and an import request; no default F: path is
  hard-coded or auto-discovered.
- Keep the `ltx-core` and `ltx-pipelines` Python packages excluded until their
  source provenance and distribution metadata are verified. This does not block
  retaining Kukkiri model byte pins, whose license records remain unverified.

The host reports one RTX 4070. No RTX 3060 is currently visible, so dual-GPU and
6-GB profile checks remain unverified on this machine.

## Stage 2 branch checkpoint — 2026-12-29

The feature branch `t3/advance-stage-2-scanner-and-muxer` adds a real Stage 1
continuous scanner and standalone timestamp-aware Stage 4 muxer primitives. The scanner loads Kukkiri's
verified RF-DETR artifact read-only, probes media with PyAV/ffprobe, checkpoints
scans in SQLite, and emits durable telemetry. A scanner smoke check on Kukkiri's
synthetic mosaic sample detected one continuous 192-frame mosaic span. This was
a functional smoke check on a synthetic sample, not a representative benchmark
measurement. The benchmark report records no real scanner or LTX performance
measurement.

Persisted v1 jobs still in `queued` state are resubmitted to the Stage 1
dispatcher on core startup. Jobs interrupted after entering probe or scan are
recovered as paused and can be resumed. Neither path advances a job beyond the
scan stage.

The isolated Nirmal LTX subprocess boundary now calls Kukkiri's real
`LtxRestorer` in the separate `F:\kukkiri\python.exe` environment, and a synthetic
9-frame smoke request passed through that boundary. This validates the subprocess
path only; it is not an LTX benchmark measurement. Its API jobs are still
not connected to scan manifests, ROI extraction/compositing, verification, or the
muxer. Stage 3 verification orchestration and integrated upscaler inference remain
open. The API exposes v1 and v2, but v2 processing reports
`processing_workers_ready: false` and refuses new submissions instead of leaving
them queued. Full Studio-to-core processing and release packaging remain open.

The current feature branch also contains the v2 batch preflight and upscaler
registry, but the advertised model checkpoints remain unverified and no upscaler
inference has run. The Stage 2 branch is not merged to `main` in this checkpoint.
