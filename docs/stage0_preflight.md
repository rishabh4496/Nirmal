# Stage 0 preflight and audit status

Date: 2026-12-28
Host: Windows 11 x64; workspace `F:\Nirmal`

## Environment checks

| Check | Observed result | Status |
| --- | --- | --- |
| Python | `Python 3.12.10`, installed at `C:\Users\rishr\AppData\Local\Programs\Python\Python312\python.exe`; Nirmal `.venv` created from it | Pass |
| uv | `uv 0.14.0`, installed at `C:\Users\rishr\AppData\Local\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe` | Pass; explicit path is used by this live T3 process |
| GPU | NVIDIA RTX 4070; `nvidia-smi` available | Pass; RTX 3060 is not enumerated on this host |
| CUDA compiler/runtime | `nvcc` 13.0.88 at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\nvcc.exe`; `cudart64_13.dll` is installed under `bin\x64` | Pass |
| FFmpeg | `ffmpeg` and `ffprobe` available from `D:\ffmpeg\bin` | Pass |
| Node/npm | Node `v26.15.1`, npm `11.21.3` | Pass |
| Rust/Cargo | `rustc 1.101.0`, `cargo 1.101.0`; installed target `x86_64-pc-windows-msvc` | Pass |
| MSVC/WebView2 | Visual Studio Build Tools `18\BuildTools`, MSVC `14.52.37025` (`cl.exe` present); WebView2 runtime `159.0.4402.78` | Pass |
| GitHub CLI | `gh 2.108.0`; authenticated as `rishabh4496` with `repo` scope | Pass |
| GitHub repository | Private repository `rishabh4496/Nirmal`; initial scaffold commit already exists on `origin/main` | Pass |
| REA | `rea-agents@latest doctor --client codex --json`: `healthy: true`, Codex registration aligned, Node 26.15.1 detected | Pass for this client; optional native-provider diagnostics leave `environment_healthy: false` |

The `uv` and Python install did not modify `F:\kukkiri` or its embedded Python. Existing Kukkiri files and weights remain read-only.

## Verified Python package index availability

`pip index versions` against the configured indexes returned distributions for `torch==2.14.0+cu130` (CUDA 13.0 PyTorch index), `tensorrt-cu13`, `triton-windows`, `PyNvVideoCodec`, `av`, `rfdetr`, `ltx-core`, `ltx-pipelines`, `fastapi`, and `uvicorn`. Availability was verified; package installation and runtime compatibility remain separate gates.

### LTX package provenance

The PyPI names `ltx-core` and `ltx-pipelines` resolve to version `1.0.0`, but the PyPI JSON metadata has no license or project URLs. Lightricks' open issue #228 asks whether those releases were officially published; it reports missing maintainer/project metadata and Trusted Publishing attestations, and remains open. These artifacts are not installed or approved as dependencies. Lightricks documents the LTX-2 source repository as Apache-2.0 and its LTX-2.5 model weights under the separate LTX-2.x Community License. Any LTX integration must come from verified official source at a pinned commit, with the model license tracked separately.

## Stage 1 CUDA runtime smoke check

In the isolated `F:\Nirmal\.venv`, installed `torch==2.14.0+cu130` and `numpy==2.5.5` from verified indexes. A real CUDA tensor matrix multiplication completed on `NVIDIA GeForce RTX 4070`; PyTorch reported CUDA runtime `13.0` and `torch.cuda.is_available() == True`. The printed checksum was `8662556672.0`. `python -m pip check` reported `No broken requirements found.` This verifies the base CUDA runtime only; it is not an inference, TensorRT, or video decode/encode test.

## Native CUDA compiler smoke gate

After adding NVIDIA's documented `crt_13.0`, `nvvm_13.0`, `nvptxcompiler_13.0`, and `nvfatbin_13.0` components, the CUDA 13.0.88 NVCC compile-and-run check passed with the supported VS 2022 MSVC 14.44.35207 host compiler. The test compiled for `sm_89`, launched a one-thread kernel on the RTX 4070, copied back the value, and printed `cuda_kernel_result=42`; NVCC and the test executable both returned 0. The VS environment script printed a `vswhere.exe` lookup warning but completed initialization, and the compiler/runtime test passed. This is a native toolchain smoke check, not an application inference or video pipeline benchmark.

## Kukkiri and REA audit

The source and installed layout audit is recorded in `kukkiri_architecture_audit.md`. REA evidence covers the installed application tree, its bundled Python PE imports/resources, and a focused package inventory. The installed-tree scan is marked partial; the Python package inventory is complete. No model weights were copied or modified.

## Stage gate

Stage 0 passed on 2026-12-28: the private repository and initial push are verified; Python/uv and the isolated Python 3.12 environment are present; Node, Rust/Cargo, FFmpeg, CUDA 13.0 compiler/runtime, NVIDIA GPU, GitHub auth, REA registration, and the source/installed Kukkiri audit are recorded above. REA optional native-provider warnings remain informational for this Codex client. Python package installation and all later build/test gates are tracked separately; no inference or build result is claimed here.
