# Third-Party Software & Model-Weight Notices

## Project License

**Nirmal** is licensed under the **GNU General Public License v3.0 only (`GPL-3.0-only`)**. See [`LICENSE`](LICENSE) for the full license text.

---

## Core & AI Runtime Dependencies

Pinned by [`nirmal-core/pyproject.toml`](nirmal-core/pyproject.toml) and `nirmal-core/uv.lock` (Python 3.12.10, Windows x64):

| Component | Pinned Version | License | Notes |
| --- | --- | --- | --- |
| FastAPI | `0.170.0` | MIT | Local loopback HTTP/WS API |
| Pydantic | `2.14.4` | MIT | Strict wire/contract validation |
| Uvicorn | `0.58.0` | BSD-3-Clause | ASGI server |
| websockets | `17.4` | BSD-3-Clause | Real-time telemetry stream |
| PyTorch / torchvision | `2.14.0+cu130` / `0.29.0+cu130` | BSD-3-Clause | CUDA 13.0 GPU execution |
| Spandrel | `0.4.2` | MIT | Safetensors image upscaler architecture loader |
| safetensors | `0.8.0` | Apache-2.0 | Safe tensor weight deserialization |
| RF-DETR | `1.14.1` | Apache-2.0 | Mosaic detection & residual verification |
| faster-whisper | `1.2.1` @ `2ce7f9d7a9fbe315a5804a33bf7224d42e101174` | MIT | Pinned git commit with PyAV 19 compatibility fix (Copyright (c) 2023 SYSTRAN) |
| CTranslate2 | `4.9.5` | MIT | Fast Whisper inference engine (OpenNMT/CTranslate2) |
| PyAV (`av`) | `19.1.0` | BSD-3-Clause | Packet-level timestamp indexing & muxing |
| PyNvVideoCodec | `3.0.0` | MIT (over NVIDIA Video Codec SDK license) | GPU NVDEC/NVENC media path |
| TensorRT (`tensorrt-cu13`) | `11.5.0.63` | NVIDIA TensorRT License (Proprietary) | Optional acceleration; not bundled |
| Triton (`triton-windows`) | `3.9.0.post30` | MIT | Optional Windows kernel compilation; not bundled |
| Tauri v2 / React 19 / Three.js / Framer Motion / rfd | Pinned in `package-lock.json` & `Cargo.lock` | MIT / Apache-2.0 | Desktop shell & Material 3 3D UI |
| FFmpeg / ffprobe | External system binary | LGPL-2.1+ / GPL-2+ | Invoked as subprocess for probing and muxing |

---

## Model Weights & Upstream Provenance

Model-weight binaries are **never** bundled in this repository or in Windows installer assets. Every downloaded or locally adopted artifact is verified locally by byte length and SHA-256 against Nirmal's pinned registries before execution.

### 1. Subtitles (`faster-whisper-small`)
- **Upstream:** `Systran/faster-whisper-small` @ commit `536b0662742c02347bc0e980a01041f333bce120`
- **License:** **MIT** (declared in model card `README.md` at pinned revision; upstream `openai/whisper-small` conversion source declares `Apache-2.0`).
- **Verification:** All 5 checkpoint files (`README.md`, `config.json`, `model.bin`, `tokenizer.json`, `vocabulary.txt`) are SHA-256 pinned in `nirmal-core/nirmal/subtitles/engine.py`.

### 2. Verified 4× `.safetensors` Upscalers
- **`fast.realesrgan-x4plus` (`RealESRGAN_x4plus.safetensors`):**
  - Upstream: `Comfy-Org/Real-ESRGAN` @ `5fd49b7b278836f48af63ecd314d0f98ab336105` (derived from `xinntao/Real-ESRGAN`, Tencent ARC Lab).
  - License: **BSD-3-Clause** (code & checkpoint).
  - Pin: `66,857,836` bytes, SHA-256 `37f9a931c215f040aa6d50f711f2cb115f713c46df1d0d6469a8bd7bfe9a60bb`.
- **`fast.span` (`4xNomosUni_span_multijpg.safetensors`):**
  - Upstream: `Phips/4xNomosUni_span_multijpg` @ `eb7c9845fb088203dcc9b5d94735c2a5f6b6213a` (Philip Hofmann; SPAN architecture `Apache-2.0`).
  - License: **CC-BY-4.0** (checkpoint) / **Apache-2.0** (code).
  - Pin: `4,492,232` bytes, SHA-256 `3bedff643a1ba51b12e0174ebca62649a930ae3e7b0868be9706d8659d4d32a2`.
- **`fast.realplksr` (`4x_webphoto_realplksr.safetensors`):**
  - Upstream: `xocialize/4x_webphoto_realplksr` @ `78bd813463479cd151a078d60474ebc11d837cab` (clean-provenance `neosr` training).
  - License: **Apache-2.0** (code & checkpoint).
  - Pin: `29,590,616` bytes, SHA-256 `6bbd7a8f87f1b3b214b93bbb2d06ea966354342ad10f33295f60bfc8f9c5a47e`.

### 3. Kukkiri Restoration, Detector & LTX-2.5 Artifacts (`treehog/kukkiri`)
- **Upstream:** `treehog/kukkiri` @ `45e2a45fc8d1d87e624a6474c1c96c9191c9dedc` and `treehog2/kukkiri`.
- **Detector & BasicVSR++ artifacts (`detector.safetensors`, `detector.json`, `detector-b32-fp16.onnx`, `detector-restore.*`, `restorer.safetensors`):**
  - License: **GPL-3.0-only** with Kukkiri's NVIDIA Library Exception (`LICENSE-EXCEPTION.md`), fine-tuned from Apache-2.0 RF-DETR (`roboflow/rf-detr`) and OpenMMLab MMagic BasicVSR++ (`Apache-2.0`).
- **LTX-2.5 transformer, VAE, prompt, and 128-rank LoRA artifacts (`ltx-transformer.safetensors`, `ltx-vae.safetensors`, `ltx-prompt.safetensors`, `ltx-v1.2-lora.safetensors`):**
  - License: **LTX-2.x Community License (Non-Commercial)** per `treehog/kukkiri` `ltx-v1.2/NOTICE.md` and `shared/ltx-2.5-22b-distilled/NOTICE.md` (Lightricks LTX-2.5 derivative). Non-commercial local use permitted; commercial use and commercial fine-tuning/distillation are restricted by LTX-2.x §2.2.
- Full provenance analysis is preserved in [`docs/model_license_review.md`](docs/model_license_review.md).

### 4. Alternate Open-Weight Diffusion & VSR Engines
- **`seedvr2-3b` (`ByteDance-Seed/SeedVR2-3B` @ `37255ff8cccfb01071b87f635a5948ca8d53117c`):** **Apache-2.0** (`seedvr2_ema_3b.pth`, `ema_vae.pth`).
- **`flashvsr-plus` (`ruchangyao/FlashVSR_plus` @ `1168fe35adad72cd7d4d51a0289591d6b0186f3e`):** **Apache-2.0** (`turbo/dit.safetensors`, `turbo/lq_proj_in.safetensors`, `base/*`, `Wan2.1_VAE.pth`).
- **`open-jasna-ltx` (`ppphhh26/PH-SR-Studio` @ `fe7b38bc33f795f8775a42265fdd603959c4a440`):** **LTX-2.x Community License (Non-Commercial)** (`Base.safetensors`, `Free.safetensors`, `Video.safetensors`).
- **`ltx-2.5-ic-loras` (`Lightricks/LTX-2.5` IC-LoRAs):** **LTX-2.x Community License (Non-Commercial)**; gated Hugging Face repositories requiring user-supplied `HF_TOKEN`.

---

## Reference Checkout Note

The optional `reference/kukkiri` directory is gitignored and excluded from all Nirmal source distributions, portable archives, and Windows installers.
