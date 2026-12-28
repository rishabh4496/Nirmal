# Stage 1 runtime checkpoint

Date: 2026-12-28
Host: Windows 11 x64; workspace `F:\Nirmal`
Status: in progress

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
- `python scripts/smoke_core.py`: **64 passed, 0 failed**. It started the actual
  server process, exercised authenticated HTTP and WebSocket behavior, checked
  SQLite recovery, and confirmed credentials do not appear in logs or data files.
- The smoke test uses a placeholder input and no inference. It does not verify model
  quality, video decoding, NVDEC/NVENC, TensorRT engines, or pipeline performance.

## Remaining Stage 1 gates

- Add the remaining monorepo scaffold: `nirmal-studio/`, `tests/`, `benchmarks/`,
  `packaging/`, and their real project configuration.
- Run the requested `pytest`, TypeScript, Vite, and Cargo checks after their project
  files exist. None of those checks is claimed as passed yet.
- Create the remaining isolated branch-manager worktrees from the published main
  checkpoint and record their status in `docs/swarm_state.json`.
- Resolve the Kukkiri model artifact paths through the read-only import flow. The
  initial registry currently reports some of the eleven Kiyo LTX artifacts missing.
- Keep LTX integration blocked on verified official source and license evidence;
  the unverified PyPI uploads remain excluded.

The host reports one RTX 4070. No RTX 3060 is currently visible, so dual-GPU and
6-GB profile checks remain unverified on this machine.
