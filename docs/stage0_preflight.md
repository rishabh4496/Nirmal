# Stage 0 preflight and audit status

Date: 2026-12-28
Host: Windows 11 x64; workspace `F:\Nirmal`

## Environment checks

| Check | Observed result | Status |
| --- | --- | --- |
| Python | `Python 3.12.10`, installed at `C:\Users\rishr\AppData\Local\Programs\Python\Python312\python.exe`; Nirmal `.venv` created from it | Pass |
| uv | `uv 0.14.0`, installed at `C:\Users\rishr\AppData\Local\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe` | Pass; explicit path is used by this live T3 process |
| GPU | NVIDIA RTX 4070; `nvidia-smi` available | Pass; RTX 3060 is not enumerated on this host |
| CUDA compiler | `nvcc` 12.1 was found initially | In progress: CUDA 13.0 compiler/runtime installation was started from NVIDIA's winget package using its documented subpackage names |
| FFmpeg | `ffmpeg` and `ffprobe` available from `D:\ffmpeg\bin` | Pass |
| Node/npm | Node `v26.15.1`, npm `11.21.3` | Pass |
| Rust/Cargo | `rustc 1.101.0`, `cargo 1.101.0` | Pass |
| GitHub CLI | `gh 2.108.0`; authenticated as `rishabh4496` with `repo` scope | Pass |
| GitHub repository | Private repository `rishabh4496/Nirmal`; initial scaffold commit already exists on `origin/main` | Pass |
| REA | `rea-agents@latest doctor --client codex --json`: `healthy: true`, Codex registration aligned, Node 26.15.1 detected | Pass for this client; optional native-provider diagnostics leave `environment_healthy: false` |

The `uv` and Python install did not modify `F:\kukkiri` or its embedded Python. Existing Kukkiri files and weights remain read-only.

## Verified Python package index availability

`pip index versions` against the configured indexes returned distributions for `torch==2.14.0+cu130` (CUDA 13.0 PyTorch index), `tensorrt-cu13`, `triton-windows`, `PyNvVideoCodec`, `av`, `rfdetr`, `ltx-core`, `ltx-pipelines`, `fastapi`, and `uvicorn`. Availability was verified; package installation and runtime compatibility remain separate gates.

## Kukkiri and REA audit

The source and installed layout audit is recorded in `kukkiri_architecture_audit.md`. REA evidence covers the installed application tree, its bundled Python PE imports/resources, and a focused package inventory. The installed-tree scan is marked partial; the Python package inventory is complete. No model weights were copied or modified.

## Stage gate

Stage 0 is in progress until CUDA 13.0 compiler/runtime verification and the audit/RFC checkpoint commit complete. Current machine inventory and tool outputs are recorded above; no build or inference result is claimed here.
