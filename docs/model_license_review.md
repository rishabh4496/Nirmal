# Model License and Provenance Review

**Date:** 2026-12-29
**Baseline Nirmal commit:** `f1d0be3` (`docs: refresh runtime and package verification evidence`)
**Reference Kukkiri checkout:** `reference/kukkiri` tag `v0.19.8` (`8de1e03af4b005162c5c0f008a30e6b18962df8f`)
**Scope:** Read-only audit of Nirmal's current and planned model catalog, local files under `F:\kukkiri\models`, and upstream primary sources. No model weights were downloaded, and no registry entries, code, or fail-closed license gates were modified.

> **Evidence boundary:** This document records published license identifiers, short exact quotes, and verifiable file/revision provenance. It does **not** draw legal conclusions beyond the published evidence, does **not** certify redistribution or commercial compliance, and does **not** authorize relaxing any fail-closed gate in Nirmal.

## Status Definitions

| License evidence status | Meaning in this review |
| --- | --- |
| `VERIFIED` | Exact upstream code and weight licenses, immutable source revision, and artifact-scoped license binding to verified SHA-256 digests are all confirmed with no unresolved conflicts or gaps. |
| `UNVERIFIED` | The candidate's source/revision, license scope, hash binding, derivative lineage, or required notices remain unresolved, whether or not its bytes are present locally. Fail-closed gates stay closed. |

`Local Presence` is a separate inventory fact (`Present`, `Absent`, or a qualified path/inventory note); it does not imply license status. The current gates fail closed on license evidence: the RF-DETR detector gate (`nirmal-core/nirmal/scanner/detector.py`) refuses to load unless the registry license is `verified`, and `_model_verification` (`nirmal-core/nirmal/api/app.py`) reports `verified` only when the license is verified and every pinned artifact is locally verified. This review did not trace every restoration-model runtime path.

*(No catalog entry currently meets the strict `VERIFIED` bar for Nirmal runtime selection. Exact candidates are either absent locally or present with unresolved artifact-specific evidence; see local-presence and license-evidence columns separately.)*

---

## 1. Local Inventory & Primary-Source License Matrix

### 1.1 Kiyo LTX v1.2, Kiyo v4, RF-DETR, and local derived files (`F:\kukkiri\models`)

Local read-only SHA-256 computation covered all 19 non-`inductor` files in `F:\kukkiri\models` (the `ltx-v1.2\inductor\` compiler cache was excluded from hashing). All 11 artifacts pinned by [`nirmal-core/nirmal/api/registry.py`](../nirmal-core/nirmal/api/registry.py) matched their expected byte counts and SHA-256 digests. The local root `LICENSE`, `LICENSE-EXCEPTION.md`, `NOTICE.md`, and `licenses/APACHE-2.0.txt` copies are byte-identical (SHA-256 match) to the tag copies; hashes below are attributed to the actual HF notice/license files, not normalized local copies. No `LICENSE`, `NOTICE.md`, or `LICENSE-LTX-2.x.txt` file exists inside `F:\kukkiri\models`, though `F:\kukkiri\` root holds copies of `LICENSE`, `LICENSE-EXCEPTION.md` (SHA-256 `41d3c5f0419f8686c369579a461aaba425dc118a06828628556e1831c18e5ac3`), `NOTICE.md` (SHA-256 `b065962acf8aae1499c90d0e1773a13f5b6dbb7f75433d633da86735eb9949f7`), and `licenses/APACHE-2.0.txt` matching `reference/kukkiri` tag `v0.19.8`.

Upstream HF reference: [`treehog/kukkiri`](https://huggingface.co/treehog/kukkiri) at immutable revision `45e2a45fc8d1d87e624a6474c1c96c9191c9dedc` (repo `cardData.license: "gpl-3.0"`).
Upstream code reference: [`treehog2/kukkiri`](https://github.com/treehog2/kukkiri) tag `v0.19.8` (`8de1e03af4b005162c5c0f008a30e6b18962df8f`; HEAD `22c3928ffd0562c3400c0b6467c95f126c0d35a0`).

| Artifact / Group | Local Presence | Code License | Published Weight License (exact short quote / ID) | Source URL + Revision / File Identity (bytes, SHA-256) | Evidence Binds to Hash? | License Evidence Status |
| --- | --- | --- | --- | --- | --- | --- |
| `ltx-v1.2/detector.safetensors`, `detector.json`, `export_b32_fp16/rfdetr-seg-medium.h16.onnx` *(also pinned for `kiyo-v4` & `rfdetr-seg-medium`)* | Present | Kukkiri: `GPL-3.0-only` + `LICENSE-EXCEPTION.md`; upstream `roboflow/rf-detr` (`6baee393...`): `Apache-2.0` (LICENSE file: `"Apache License Version 2.0"`) | `ltx-v1/NOTICE.md`: `"not LTX derivatives; they are under the repository's GPL-3.0 licence (../LICENSE), like v4/."` Upstream RF-DETR `README.md` (line 23): every RF-DETR-Seg size, including Medium, is `"released under the Apache 2.0 license"`. | HF `treehog/kukkiri@45e2a45f...` (`ltx-v1/kiyo-ltx-v1-*` & `v4/kiyo-v4-*`): `detector.safetensors` (141,176,868 B, `43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327`); `detector.json` (2,326 B, `c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429`); `.onnx` (65,103,632 B, `a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0`). | Partial: `ltx-v1/SHA256SUMS` & `v4/SHA256SUMS` bind filenames to hashes, but `v4/` has no `NOTICE.md`, `ltx-v1/NOTICE.md` omits `LICENSE-EXCEPTION.md`, and `detector.json` records `"pretrain_weights": "none"` with no base-weight/dataset notice. | `UNVERIFIED` |
| `ltx-v1.2/restorer.safetensors` *(also pinned for `kiyo-v4`)* | Present | Kukkiri: `GPL-3.0-only` + `LICENSE-EXCEPTION.md`; vendored BasicVSR++ from `open-mmlab/mmagic@c749dcc7...`: `Apache-2.0` | `ltx-v1/NOTICE.md`: `"under the repository's GPL-3.0 licence (../LICENSE), like v4/."` | HF `treehog/kukkiri@45e2a45f...` (`ltx-v1/kiyo-ltx-v1-restorer.safetensors` & `v4/kiyo-v4-restorer.safetensors`): 39,085,084 B, `c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766`. | Partial: listed in `ltx-v1/SHA256SUMS` & `v4/SHA256SUMS`, but no `v4/NOTICE.md`, no training-data/pretrain provenance, and local `reference/kukkiri` docs do not bind license to hash. | `UNVERIFIED` |
| `shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors` | Present | `Lightricks/LTX-2` (`f0f2f860...` / `c3a7efb1...`): `Apache-2.0` (README: `"open source under the Apache License 2.0"`; `"Apache Code"` is a defined term in `LICENSE-2_x`, which excludes it from LTX-2.x model terms) | `shared/ltx-2.5-22b-distilled/NOTICE.md` (970 B, SHA-256 `8ff3869b33423fa39b655ad41c72d6aea4a7121172c72c3c7af535e78f2ce0bb`) says `"exclusively under the LTX-2.x Community License Agreement"`; separate `LICENSE-LTX-2.x.txt` is the Nov 11, 2026 text (36,002 B, SHA-256 `f0a06b1bf9228b2964477f0964e83ab1fd4f0c69807350fd1914de86c2543961`). | HF `treehog/kukkiri@45e2a45f...` `shared/ltx-2.5-22b-distilled/ltx-2.5-22b-distilled-transformer-int8.safetensors`: 13,364,075,432 B, `43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09`. | No `SHA256SUMS` in folder; digest matches HF LFS `oid` and local registry. The shared INT8 artifact is present and pinned, but no verified lineage connects it to gated official BF16 LTX-2.5; `cardData` says `gpl-3.0`. | `UNVERIFIED` |
| `shared/ltx-2.5-22b-distilled/ltx-vae.safetensors`, `ltx-prompt.safetensors` | Present | `Lightricks/LTX-2`: `Apache-2.0` | `ltx-v1/NOTICE.md` (1,429 B, SHA-256 `4c2e42e35fd5c007aa534a1c4ecd05c1b6bacbf47b4926f44697fd0e3f948b45`) says these derivatives are under the LTX-2.x Community License; separate `LICENSE-LTX-2.x.txt` is the Oct 29, 2026 text (35,945 B, SHA-256 `58e2990d582d68c369b3cf49a809806bd372c42b91bf991f6dd1894a6f46b5aa`). | HF `treehog/kukkiri@45e2a45f...` `ltx-v1/`: `vae` (1,452,269,922 B, `685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d`); `prompt` (8,388,704 B, `46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511`). | Partial: listed in `ltx-v1/SHA256SUMS`. The license text differs from the Nov 11, 2026 text referenced by `ltx-v1.2/` and `shared/`. | `UNVERIFIED` |
| `ltx-v1.2/ltx-v1.2-lora.safetensors` | Present | LTX source implementation: `Apache-2.0`; Kukkiri wrapper/distribution code: `GPL-3.0-only` plus separate NVIDIA exception, whose scope does not bind this file hash. | `ltx-v1.2/NOTICE.md` (1,043 B, SHA-256 `e9a8348561848a90cd4f4b835ca0302931b94e8199942d23e54f2e94ff19d341`) says `"exclusively under the LTX-2.x Community License Agreement"`; separate `LICENSE-LTX-2.x.txt` is Nov 11, 2026 (36,002 B, SHA-256 `f0a06b1bf9228b2964477f0964e83ab1fd4f0c69807350fd1914de86c2543961`). | HF `treehog/kukkiri@45e2a45f...` `ltx-v1.2/kiyo-ltx-v1.2-lora.safetensors`: 1,308,756,368 B, `78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4`. | No `SHA256SUMS` in folder; digest matches HF LFS `oid` and local registry. | `UNVERIFIED` |
| `detectors/detector-v2/*` (`detector.safetensors`, `detector.json`, `rfdetr-seg-medium.h16.onnx`) | Present | Kukkiri: `GPL-3.0-only` + `LICENSE-EXCEPTION.md`; upstream `roboflow/rf-detr`: `Apache-2.0` | No `LICENSE` or `NOTICE.md` in HF `detectors/detector-v2/`. Repo root `cardData` says `gpl-3.0`; `docs/weights.md` says kiyo weights are `GPL-3.0-only` with NVIDIA exception. | HF `treehog/kukkiri@45e2a45f...` `detectors/detector-v2/`: `.safetensors` (141,176,868 B, `7b312f555dbe758cd97dfb7ee2ca3dc13b3c4017aa3138509ab944eb5c3e2ee4`); `.json` (2,552 B, `8243d669afe2c1930f6f78347c1071aefe81cdf7c4196c229ffbfd3d991029a8`); `.onnx` (65,103,632 B, `72aa2d0c42accca5a5fa16b1e2e4a237b1dccd654c139aec10af92628681b51a`). | **No.** Folder has no `SHA256SUMS`, `LICENSE`, or `NOTICE.md`. `detector.json` references `/hdd/SSDA4/ml_data/mosaic/coco_det_face_r23` with no dataset/base-weight license notice. | `UNVERIFIED` |
| Local derived/sidecar files (`detectors/detector-v2/detector.pth`, `det_b32_h16_trt11_sm89.engine`, `*.sha256`, `ltx-v1.2/primary_steps/*.ep`, `inductor/`) | Present | Generated by Kukkiri / PyTorch / TensorRT (TensorRT is proprietary NVIDIA) | Kukkiri `NOTICE.md`: `"TensorRT engines are built locally on first run and contain converted model weights; they fall under the terms of the weights they were built from."` | Local only under `F:\kukkiri\models`: `detector.pth` (141,300,884 B, `7e7f1a7df573c7cea52870f75e4b56a266bc69d6641aa72eef8d9f013f28d982`); `.engine` (128,465,436 B, `f39b21cc39eb93f7ac7eccaa2643e6feae839675d94fff2e79d3bd6160bcb585`); `step_backward_1` (28,679,869 B, `d410470d7d8fd0669815c51b171e383f71ef9753750372a433dba7f8f6cb3a3c`); `step_backward_2` (8,044,221 B, `b6161c6d4f38fba633ac9fb1ccecebeebf82ff8009d779f59d25a395b365d708`); `step_forward_1` (7,419,965 B, `38bc6fb82860a60add830204124218b4772ca5ff745c7f5cc41f84a898eef362`); `step_forward_2` (8,517,757 B, `ba0977e9989dc89dc44d07f278e8ca8945e6cc90a2ebeebbac4dbb7ff268aee2`); sidecars `detectors/detector-v2/detector.sha256` and `ltx-v1.2/detector.sha256` (both named `detector.sha256`, not `detector-v2.sha256`) have file hashes `9d9c86cf...` and `10b79cb8...` respectively; their contents are model hashes `7b312f55...` and `43a37ca6...` respectively (file hash and file content are distinct). | **No.** Unpinned in Nirmal `registry.py`; no build manifest linking output hashes to input artifact hashes and TensorRT/CUDA versions. | `UNVERIFIED` |
| `kiyo-v4` standalone folder (`v4/*`) and Kukkiri's shipped `v1` restore detector (`restore/*`) | Standalone `F:\kukkiri\models\v4\` folder and shipped `v1` restore detector absent; four artifact byte sets used by Nirmal's composite v4 registry are present at `ltx-v1.2/` and `detectors/detector-v2/` paths | Same Kukkiri code/license conflict as above | `ltx-v1/NOTICE.md` describes non-LTX detector/restorer files as GPL-3.0 like v4; no HF `v4/NOTICE.md`. | `v4/SHA256SUMS` lists three separate v1 restore artifacts (`97a73959...`, `4b6536e9...`, `a4dfc5ad...`); none is the detector-v2 digest. Nirmal's composite v4 registry instead references shared ltx-v1.2 and detector-v2 bytes. | Partial upstream file hashes only; do not infer a local v4 directory or artifact-specific license from shared byte identities. | `UNVERIFIED` |

### 1.2 Planned Restoration, Diffusion, Subtitle, and Upscaler Catalog

| Model / Family | Local Presence | Code License | Published Weight License (exact short quote / ID) | Source URL + Revision / File Identity | Evidence Binds to Hash? | License Evidence Status |
| --- | --- | --- | --- | --- | --- | --- |
| **LTX-2.5 base** (`Lightricks/LTX-2.5`) | Official Lightricks checkpoint files absent locally and not pinned; Nirmal separately pins Kiyo shared LTX artifacts listed in §1.1 | [`Lightricks/LTX-2`](https://github.com/Lightricks/LTX-2) (`c3a7efb18256cba2d76cc32f5b47811d7c9ad642`): `Apache-2.0` (`packages/ltx-core/pyproject.toml`: `license = "Apache-2.0"`) | `cardData.license_name`: `"ltx-2.x-community-license-agreement"`; [`LICENSE-2_x`](https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/LICENSE-2_x): `"License date: August 11, 2026"`, `"As amended: November 11, 2026"`. Commercial Entities (`"$10,000,000"` annual revenue) need a paid license except under the narrow §2.2 "Non-Commercial Purpose" (personal, hobby or research use, or testing, evaluation and non-production R&D, each without direct or indirect payment; §2.2 excludes revenue-generating use, end-user-facing use, and fine-tuning or distilling any model for commercial use); Attachment A item 5 requires disclaiming content is `"machine generated"`. | [`Lightricks/LTX-2.5`](https://huggingface.co/Lightricks/LTX-2.5) rev `69ecadd4932572caf956135d41cbcdbd697aa442` (`gated: "auto"`). Key files: `diffusion_models/ltx-2.5-22b-distilled-transformer-{bf16,comfy-int8-convrot,nvfp4}.safetensors`, `vae/ltx-2.5-video-vae-bf16.safetensors`, etc. | **No.** Repo is `gated: auto`; LFS SHA-256 values are masked (`***`) to unauthenticated callers. Also note PyPI `ltx-core`/`ltx-pipelines` provenance warning in [`docs/stage0_preflight.md`](stage0_preflight.md). | `UNVERIFIED` |
| **LTX-2.5 IC-LoRAs** (`ltx-2.5-ic-loras`) | Official IC-LoRA checkpoint files absent locally and unpinned in Nirmal | `Lightricks/LTX-2`: `Apache-2.0` | `cardData.license_name`: `"ltx-2.x-community-license"`, linking `Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/LICENSE-2_x` (`As amended: November 11, 2026`). | Example official HF repos (all `gated: "auto"`): [`Pixel-Spatial-Upscaler`](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler) (`0d85601add8298d431507144d370c9aa00ac7863`, 327,322,640 B); [`Refine-Details`](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details) (`92ff73686c0d6c69a7202caad7e22d1aaa309b9d`); [`Decompression`](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Decompression) (`34d894589c9ae0e4e62646c8d3e24fe95862a033`); [`Restore`](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Restore) (`edcc59233ba034620962fd0fd554a37abaf64c23`); [`Deblur`](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Deblur) (`3cb83280c7559fbfd85a499a888f16728f548090`). | **No.** All checked repos are `gated: auto` with masked LFS SHA-256 values and no Nirmal artifact pins. | `UNVERIFIED` |
| **SeedVR2-3B** (`seedvr2-3b`, `generative.seedvr2-3b`) | Absent (unpinned in Nirmal) | [`ByteDance-Seed/SeedVR`](https://github.com/ByteDance-Seed/SeedVR) (`e4de8c24441a67e1b7df56abea10645059bb1185`): `Apache-2.0` | HF card `license: apache-2.0`; README: `"SeedVR and SeedVR2 are licensed under the Apache 2.0."` | [`ByteDance-Seed/SeedVR2-3B`](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) rev `37255ff8cccfb01071b87f635a5948ca8d53117c`: `seedvr2_ema_3b.pth` (13,566,090,228 B, `6bcc5ac59447e97b100477480aebb01be2ec724c8340bb83faae21f64848604b`); `ema_vae.pth` (1,002,691,902 B, `c7df8a67e68b7f9aca3d5d2153d2ce8ab4373687741a0f9ce87cb356ace51cac`); `pos_emb.pt`, `neg_emb.pt` (`.pth`/`.pt` pickle formats). | Partial upstream: HF LFS `oid` binds bytes at `37255ff8...`, but the HF weight repo has no standalone `LICENSE` or `SHA256SUMS` file. No local weights or Nirmal pin. | `UNVERIFIED` |
| **FlashVSR+** (`flashvsr-plus`, `generative.flashvsr-plus`) | Absent (unpinned in Nirmal) | [`OpenImagingLab/FlashVSR_Plus`](https://github.com/OpenImagingLab/FlashVSR_Plus) (`b515ffc6dba57fdc9ad84c66cadd87d05f27590a`): `Apache-2.0` (`LICENSE` verified). README lists `Linux`. | HF card `license: apache-2.0`; base model [`Wan-AI/Wan2.1-T2V-1.3B`](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) (`37ec512624d61f7aa208f7ea8140a131f93afc9a`): `Apache-2.0` (`LICENSE.txt` verified). | [`ruchangyao/FlashVSR_plus`](https://huggingface.co/ruchangyao/FlashVSR_plus) rev `1168fe35adad72cd7d4d51a0289591d6b0186f3e`: `base/dit.safetensors` (5,676,070,392 B, `58d64c1f1b3a559bafb69bb014f3ab2745e800c89435afdc154966eb96bc7459`); `base/lq_proj_in.safetensors` (1,151,384,272 B, `a1fe997f19060171db8dd4d58c30debc78ddfcc357b63481798792a38a356d8d`); `turbo/dit.safetensors` (5,676,070,392 B, `7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b`); `turbo/lq_proj_in.safetensors` (1,151,384,272 B, `e77b378ae12342eefbb58f924256f362a151b93ce73dd32808fcdaca9c051496`); `TCDecoder.ckpt` (189,018,333 B, `e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161`); `Wan2.1_VAE.pth` (507,609,880 B, `38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981`, identical to Wan2.1 LFS `oid`). | Partial upstream: HF LFS `oid` binds bytes at `1168fe35...`, no standalone `LICENSE` or `TCDecoder.ckpt` provenance file inside HF repo. No local weights or Nirmal pin. | `UNVERIFIED` |
| **FlashVSR v1.1** (`generative.flashvsr-v1-1`) | Absent (unpinned in Nirmal) | [`OpenImagingLab/FlashVSR`](https://github.com/OpenImagingLab/FlashVSR) (`0d403ee351905cb1d5eb802855cc4c1f0f4cf929`): `Apache-2.0` (`LICENSE` verified) | HF card `license: apache-2.0` | [`JunhaoZhuang/FlashVSR-v1.1`](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1) rev `2aa7e1f3ab50e743537d1eca243fb0bff442b336`: `diffusion_pytorch_model_streaming_dmd.safetensors` (5,676,070,392 B, `bd28180edcf3446c028e32fc6b731a80bf7e4da2ab4caac3186b9499964d37be`); `LQ_proj_in.ckpt`, `TCDecoder.ckpt`, `Wan2.1_VAE.pth` (`38071ab5...`). | Partial upstream: HF LFS `oid` binds bytes; no standalone `LICENSE` in HF repo. No local weights or Nirmal pin. | `UNVERIFIED` |
| **Open-Jasna / PH-SR Studio** (`open-jasna-ltx`) *(distinct from [`Kruk2/jasna`](https://github.com/Kruk2/jasna))* | Absent locally and unpinned in Nirmal | [`ppph-studio/open-jasna-ltx`](https://github.com/ppph-studio/open-jasna-ltx) (`ac5a510fd261b987688ec42eb1366ce7fbafb08f`): GitHub reports `NOASSERTION` (`LTX-LICENSE.txt` only; no `LICENSE`/`NOTICE`). *(Related project `Kruk2/jasna@187a28a1...` is separate: `AGPL-3.0-only` code + proprietary supporter component + per-model `assets/THIRD_PARTY_MODELS.md`.)* | HF `README.en.md` states the bundle contains `"modified and packaged these derivatives of LTX-2.x by Lightricks Ltd."` and identifies the LTX-2.x Community License Agreement ([`LICENSE`](https://huggingface.co/ppphhh26/PH-SR-Studio/blob/fe7b38bc33f795f8775a42265fdd603959c4a440/LICENSE): `"License date: August 11, 2026"`, no Nov 11 amendment line). The README lists `Studio.dsm` (line 54) and documents entering an activation code under `Latest` -> `License` (line 62); it does not state a separate license scope for `Studio.dsm` or explicitly tie that file to the activation gate. The bundled `ComfyUI/PH-SR-Hand-ComfyUI/LTX-LICENSE.txt` is byte-identical to the root `LICENSE` (34,563 B, SHA-256 `4912471e6a71cc465ab7d0704957b077c69bfdf6f856845030585a5f1e48678e`): dated August 11, 2026 with no "As amended" line, so it matches neither the Oct 29, 2026 (`58e2990d...`) nor the Nov 11, 2026 (`f0a06b1b...`) LTX-2.x text. | [`ppphhh26/PH-SR-Studio`](https://huggingface.co/ppphhh26/PH-SR-Studio) rev `fe7b38bc33f795f8775a42265fdd603959c4a440`: `Base.safetensors` (13,789,018,336 B, `b7f31b23fcaa5285b614efa5db8bc86dfb9b984ac1466cb3869b4b84b1f7d6f8`); `Video.safetensors` (1,327,910,922 B, `04690af9832b1fa1ec9bd2118e5870b858fbc526998b41cfec9b0017d309edfc`); `Free.safetensors` (654,495,848 B, `1cafe1d0f5681d27a77e5c13206f9b2dedad4827762034e69de425dd8635f6b2`); `Studio.dsm` (654,319,132 B, `81dfc0d9cebc87e48418989793bc86dd6b16fdcfaa58384f82d21aee1be61bee`). Also `ComfyUI/PH-SR-Hand-ComfyUI/manifest.json` records `Base`/`Video`/`Free` SHA-256s. | Partial for `Base`/`Video`/`Free` (`manifest.json` + HF LFS); **no** separate license scope for `Studio.dsm`, no `NOTICE` mapping modified files, and bundled `LTX-LICENSE.txt` is an unamended Aug 11, 2026 text that differs from both the Oct 29 and Nov 11, 2026 LTX-2.x texts. | `UNVERIFIED` |
| **`faster-whisper-small`** (subtitle checkpoint) | Absent (`nirmal-core/models/subtitles/` does not exist) | [`SYSTRAN/faster-whisper`](https://github.com/SYSTRAN/faster-whisper) pinned commit `2ce7f9d7a9fbe315a5804a33bf7224d42e101174`: `MIT` (`"Copyright (c) 2023 SYSTRAN"`). | `Systran/faster-whisper-small` card: `"license: mit"`. **Note:** conversion source [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) (`973afd24965f72e36ca33b3055d56a652f456b4d`) declares `license: apache-2.0`. | [`Systran/faster-whisper-small`](https://huggingface.co/Systran/faster-whisper-small) rev `536b0662742c02347bc0e980a01041f333bce120`. All 5 hashes in [`nirmal-core/nirmal/subtitles/engine.py`](../nirmal-core/nirmal/subtitles/engine.py) matched upstream raw/LFS bytes: `model.bin` (483,546,902 B, `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671`), `README.md` (`32937348...`), `config.json` (`b55496ac...`), `tokenizer.json` (`fb7b6319...`), `vocabulary.txt` (`34ce3fe1...`). | Byte-pinned upstream at immutable rev `536b0662...`, though repo has no standalone `LICENSE` file and differs from `openai/whisper-small` (`apache-2.0`). Local weights absent. | `UNVERIFIED` |
| **Real-ESRGAN x4plus** (`fast.realesrgan-x4plus`, Spandrel candidate) | Absent (no revision/size/hash pin in `upscale/registry.py`) | [`chaiNNer-org/spandrel`](https://github.com/chaiNNer-org/spandrel) (`e1f2ea14...`): `MIT`; [`xinntao/Real-ESRGAN`](https://github.com/xinntao/Real-ESRGAN) (`a4abfb29...`): `BSD-3-Clause` (`"Copyright (c) 2021, Xintao Wang"`). | [`amd/realesrgan-x4plus`](https://huggingface.co/amd/realesrgan-x4plus) `LICENSE` + card: `"BSD 3-Clause License"` / `license: bsd-3-clause`. | HF mirror `amd/realesrgan-x4plus@bda69abcaf525425b371622349e975245ae090c2` (`RealESRGAN_x4plus.pth`, 67,040,989 B, `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1`). Original release: [`xinntao/Real-ESRGAN` `v0.1.0`](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) (67,040,989 B; GitHub API `digest` field is null). | Upstream HF mirror LFS `oid` matches size of GitHub v0.1.0 asset, but Nirmal's registry has no pinned revision/size/hash and its loader refuses `.pth` (requires `.safetensors`). | `UNVERIFIED` |
| **Other registered Spandrel/OpenModelDB candidates** (`fast.span`, `fast.realplksr`, `temporal.realbasicvsr`, `temporal.realviformer`, `generative.vovr-fast`, `generative.infvsr`, `generative.dove`) | Absent (no repo/revision/hash/license fields in [`nirmal/upscale/registry.py`](../nirmal-core/nirmal/upscale/registry.py)) | `spandrel`: `MIT`. Checked `hongyuanyu/SPAN` (`c77a5917...`): `Apache-2.0`. Other candidate code repos not yet pinned in registry. | No checkpoint license recorded in Nirmal registry. [OpenModelDB license docs](https://openmodeldb.info/docs/licenses) note individual model artifacts carry distinct author-chosen licenses. | None pinned in `nirmal-core/nirmal/upscale/registry.py`. | **No.** No source repo, revision, filename, byte count, or SHA-256 recorded. | `UNVERIFIED` |

---

## 2. Kukkiri Contradictory License Descriptions — Can They Be Resolved?

**Decision: No — leave Kiyo v4, Kiyo LTX v1.2, and fine-tuned RF-DETR artifacts `UNVERIFIED` and keep all fail-closed gates active.**

Primary evidence on Hugging Face (`treehog/kukkiri@45e2a45fc8d1d87e624a6474c1c96c9191c9dedc`) **partially clarifies** Kukkiri's author intent at the folder level:

- `ltx-v1/NOTICE.md` separates the four LTX derivative files (`transformer`, `vae`, `prompt`, `lora`, `"exclusively under the LTX-2.x Community License Agreement"`) from the non-LTX detector/restorer files (`"not LTX derivatives; they are under the repository's GPL-3.0 licence (../LICENSE), like v4/"`).
- `ltx-v1.2/NOTICE.md` and `shared/ltx-2.5-22b-distilled/NOTICE.md` confirm the same separation for `kiyo-ltx-v1.2-lora.safetensors` and `ltx-2.5-22b-distilled-transformer-int8.safetensors`.
- `ltx-v1/SHA256SUMS` and `v4/SHA256SUMS` confirm exact byte identity for those folders' files.

However, **eight unresolved gaps prevent upgrading any Kukkiri artifact to `VERIFIED`**:

1. **Missing `NOTICE.md`, `LICENSE`, and `SHA256SUMS` for `detectors/detector-v2/`:** The default `v2` restore detector pinned by Nirmal (`7b312f55...`, `8243d669...`, `72aa2d0c...`) has no license file, notice file, or checksum manifest in its Hugging Face folder.
2. **Missing `SHA256SUMS` in `ltx-v1.2/` and `shared/ltx-2.5-22b-distilled/`:** Only HF LFS `oid` metadata covers `kiyo-ltx-v1.2-lora.safetensors` and `ltx-2.5-22b-distilled-transformer-int8.safetensors`.
3. **Conflicting amended `LICENSE-LTX-2.x.txt` texts inside one composite model:** `ltx-v1/LICENSE-LTX-2.x.txt` (35,945 B, SHA-256 `58e2990d...`) states `"As amended: October 29, 2026"` (matching `Lightricks/LTX-2@f0f2f860...`), whereas `ltx-v1.1/`, `ltx-v1.2/`, and `shared/ltx-2.5-22b-distilled/` ship `LICENSE-LTX-2.x.txt` (36,002 B, SHA-256 `f0a06b1b...`) stating `"As amended: November 11, 2026"` (matching `Lightricks/LTX-2@c3a7efb1...`). The survival provision in Section 13 (Term and Termination) differs: Oct 29 says `Sections 2, 3, 4, 6-16 and Attachment A shall survive`; Nov 11 says `Sections 1, 2.1 (solely with respect to payment obligations), 3.5, 4-16 and Attachment A shall survive`. Because `ltx-v1.2/NOTICE.md` pulls `vae` and `prompt` from `../ltx-v1/`, a single model references two distinct license texts.
4. **Conflicting repo-level declarations & absent local notices:** `treehog/kukkiri` HF `README.md`/`cardData` lists only `license: gpl-3.0`. Local `reference/kukkiri` (`v0.19.8`) docs (`README.md:179-184`, `docs/weights.md:3-4`, `docs/kiyo-ltx.md:67-69`) remain unchanged in upstream `docs/weights.md` and `README.md` at HEAD (`22c3928f...`); `docs/kiyo-ltx.md` changed only in its VRAM text and its license block is unchanged. `kukkiri/weights.py` gained a helper but no model release/license manifest was added. The root `README.md` also says `"The model weights are released under the same license."` (GPL) in the same section that says `"The kiyo-ltx weights are not GPL"`, so the root README conflicts with itself. The checkout lacks the HF `LICENSE-LTX-2.x.txt` copies and folder `NOTICE.md` files.
5. **Ambiguous `LICENSE-EXCEPTION.md` and missing upstream derivative notices:** `ltx-v1/NOTICE.md` does not reference `LICENSE-EXCEPTION.md`, and `v4/` has no `NOTICE.md`. Kukkiri's root `NOTICE.md` says the RF-DETR detector is fine-tuned from its published COCO checkpoint, while the 2,326-byte `detector.json` shared by `ltx-v1.2/` and `v4/` says `"pretrain_weights": "none"`; `detectors/detector-v2/detector.json` (2,552 B) has no `pretrain_weights` key at all. No checkpoint revision/hash reconciles these statements. `detector-v2/detector.json` also names `/hdd/SSDA4/ml_data/mosaic/coco_det_face_r23` without dataset terms. Apache-2.0 applies to upstream RF-DETR and MMagic implementation code recorded by Kukkiri; it does not by itself establish the license or provenance of Kukkiri's trained weights. `ltx-v1.2/detector.json` also lists `pretrain_weights: none`.
6. **Unpinned derived runtime artifacts:** `detector.pth`, `det_b32_h16_trt11_sm89.engine`, and `primary_steps/*.ep` have no build manifest binding them to input artifact hashes and TensorRT/PyTorch runtime versions.
7. **Conflicting transformer bytes and descriptions:** `ltx-v1/kiyo-ltx-v1-transformer.safetensors` (13,364,075,432 B, LFS `9712079e...`, listed in `ltx-v1/SHA256SUMS`) has the same size as the pinned shared INT8 transformer (`43e7d04b...`) but different bytes. `ltx-v1/NOTICE.md` describes its file as "fine-tuned by the kukkiri authors to restore mosaics", while `shared/ltx-2.5-22b-distilled/NOTICE.md` describes the shared file as "unchanged weights". Nirmal pins only the shared digest; the relationship between the two files is not established.
8. **Sibling LoRA digests:** `ltx-v1/kiyo-ltx-v1-lora.safetensors` (1,308,756,832 B, `806ea78f...`, per `ltx-v1/SHA256SUMS`) differs from the pinned `ltx-v1.2/ltx-v1.2-lora.safetensors` (1,308,756,368 B, `78a98c2f...`). No notice maps one to the other, and Nirmal pins only the `ltx-v1.2/` file.
---

## 3. Recommended Artifact Evidence Manifest Schema

To move any artifact from `UNVERIFIED` to `VERIFIED` without weakening fail-closed checks, Nirmal should require one immutable JSON manifest record per artifact (checked into Git alongside the registry, with no weight bytes):

```json
{
  "schema_version": 1,
  "artifact_id": "kiyo-ltx-v1.2/ltx-v1.2-lora.safetensors",
  "expected_bytes": 1308756368,
  "sha256": "78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4",
  "format": "safetensors",
  "source": {
    "repository_url": "https://huggingface.co/treehog/kukkiri",
    "revision": "45e2a45fc8d1d87e624a6474c1c96c9191c9dedc",
    "remote_path": "ltx-v1.2/kiyo-ltx-v1.2-lora.safetensors",
    "checksum_manifest_path": null,
    "checksum_manifest_sha256": null
  },
  "code_license": {
    "spdx_or_id": "GPL-3.0-only",
    "repository_url": "https://github.com/treehog2/kukkiri",
    "revision": "8de1e03af4b005162c5c0f008a30e6b18962df8f",
    "license_file_path": "LICENSE",
    "license_file_sha256": "<64-hex>",
    "exception_file_path": "LICENSE-EXCEPTION.md",
    "exception_scope_status": "unverified for this artifact hash"
  },
  "weight_license": {
    "spdx_or_id": "LicenseRef-LTX-2.x-Community-2026-11-11",
    "license_file_url": "https://huggingface.co/treehog/kukkiri/raw/45e2a45fc8d1d87e624a6474c1c96c9191c9dedc/ltx-v1.2/LICENSE-LTX-2.x.txt",
    "license_file_sha256": "f0a06b1bf9228b2964477f0964e83ab1fd4f0c69807350fd1914de86c2543961",
    "notice_file_url": "https://huggingface.co/treehog/kukkiri/raw/45e2a45fc8d1d87e624a6474c1c96c9191c9dedc/ltx-v1.2/NOTICE.md",
    "notice_file_sha256": "e9a8348561848a90cd4f4b835ca0302931b94e8199942d23e54f2e94ff19d341",
    "artifact_listed_in_notice": true,
    "commercial_or_use_restrictions": true,
    "output_disclosure_required": true
  },
  "lineage": {
    "parent_artifacts": [
      {
        "repository_url": "https://huggingface.co/treehog/kukkiri",
        "revision": "45e2a45fc8d1d87e624a6474c1c96c9191c9dedc",
        "remote_path": "shared/ltx-2.5-22b-distilled/ltx-2.5-22b-distilled-transformer-int8.safetensors",
        "sha256": "43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09"
      }
    ],
    "training_or_conversion_notes": "Kukkiri shared INT8 transformer is the byte-pinned parent in this inventory; exact training/merge lineage to the gated official LTX-2.5 BF16 checkpoint is not established.",
    "derived_build": null
  },
  "review": {
    "reviewed_at": "2026-12-29T00:00:00Z",
    "reviewer": "<name-or-team>",
    "status": "unverified",
    "open_blockers": [
      "No SHA256SUMS in ltx-v1.2/",
      "Composite model mixes Oct 29 and Nov 11 LICENSE-LTX-2.x.txt texts",
      "Kukkiri wrapper license conflict and exception scope are not bound to this LoRA hash",
      "No verified training/merge lineage to the gated official BF16 checkpoint"
    ]
  }
}
```

For locally derived artifacts (`.pth`, `.onnx`, `.engine`, `.ep`, or `.pth` → `.safetensors` conversions), populate `lineage.derived_build` with `tool_name`, `tool_version`, `command_or_script_sha256`, `input_artifact_sha256s`, `target_arch` (e.g., `sm_89`), and `created_at`. Fail closed whenever any required field is `null`, placeholder, or mismatched, or when `open_blockers` is non-empty.

---

## 4. Primary Sources Cited

- **Local Nirmal files:** [`NOTICE.md`](../NOTICE.md), [`BACKLOG.md`](../BACKLOG.md), [`nirmal-core/pyproject.toml`](../nirmal-core/pyproject.toml), [`nirmal-core/nirmal/api/registry.py`](../nirmal-core/nirmal/api/registry.py), [`nirmal-core/nirmal/models/kukkiri_weights.py`](../nirmal-core/nirmal/models/kukkiri_weights.py), [`nirmal-core/nirmal/upscale/registry.py`](../nirmal-core/nirmal/upscale/registry.py), [`nirmal-core/nirmal/upscale/loader.py`](../nirmal-core/nirmal/upscale/loader.py), [`nirmal-core/nirmal/upscale/README.md`](../nirmal-core/nirmal/upscale/README.md), [`nirmal-core/nirmal/subtitles/engine.py`](../nirmal-core/nirmal/subtitles/engine.py), [`nirmal-core/nirmal/subtitles/README.md`](../nirmal-core/nirmal/subtitles/README.md), [`docs/stage0_preflight.md`](stage0_preflight.md), [`docs/kukkiri_architecture_audit.md`](kukkiri_architecture_audit.md), [`docs/upscaler_design_proposal.md`](upscaler_design_proposal.md).
- **Local Kukkiri files:** `reference/kukkiri/` (`README.md`, `NOTICE.md`, `LICENSE-EXCEPTION.md`, `licenses/APACHE-2.0.txt`, `docs/weights.md`, `docs/kiyo-ltx.md`, `kukkiri/weights.py`); `F:\kukkiri\models\` (read-only metadata & SHA-256; `detectors/detector-v2/detector.json`, `ltx-v1.2/detector.json`, `*.sha256`).
- **Upstream GitHub:**
  - `treehog2/kukkiri` (`v0.19.8` `8de1e03af4b005162c5c0f008a30e6b18962df8f`; HEAD `22c3928ffd0562c3400c0b6467c95f126c0d35a0`)
  - `Lightricks/LTX-2` (`f0f2f8607189c78a72420b2b63cb1975b5eca179`; HEAD `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`)
  - `ByteDance-Seed/SeedVR` (`e4de8c24441a67e1b7df56abea10645059bb1185`)
  - `OpenImagingLab/FlashVSR_Plus` (`b515ffc6dba57fdc9ad84c66cadd87d05f27590a`) and `OpenImagingLab/FlashVSR` (`0d403ee351905cb1d5eb802855cc4c1f0f4cf929`)
  - `ppph-studio/open-jasna-ltx` (`ac5a510fd261b987688ec42eb1366ce7fbafb08f`) and release `v1.2.3`
  - `Kruk2/jasna` (`187a28a1a68727ddc6b2ba2a5ab7f3bee08acdef`, `LICENSING.md`, `NOTICE`) — cited strictly as a separate project
  - `SYSTRAN/faster-whisper` (`2ce7f9d7a9fbe315a5804a33bf7224d42e101174`)
  - `roboflow/rf-detr` (`6baee393814a650668608a75558abb12ba4a6102`)
  - `open-mmlab/mmagic` (`v1.2.0`, `c749dcc7172d198ac2a27c3e5a4d2181640f0fd5`)
  - `xinntao/Real-ESRGAN` (`a4abfb2979a7bbff3f69f58f58ae324608821e27`, release `v0.1.0`)
  - `chaiNNer-org/spandrel` (`e1f2ea14b2eb9dc912bdf335803f8a3d481c45b8`)
  - `hongyuanyu/SPAN` (`c77a5917759f09e66fbc7124220c5afc5ee221e5`)
- **Upstream Hugging Face & other official pages:**
  - `treehog/kukkiri@45e2a45fc8d1d87e624a6474c1c96c9191c9dedc` (`README.md`, `LICENSE-EXCEPTION.md`, `v4/SHA256SUMS`, `ltx-v1/SHA256SUMS`, `ltx-v1/NOTICE.md`, `ltx-v1.1/NOTICE.md`, `ltx-v1.2/NOTICE.md`, `shared/ltx-2.5-22b-distilled/NOTICE.md`, `LICENSE-LTX-2.x.txt` files)
  - `Lightricks/LTX-2.5@69ecadd4932572caf956135d41cbcdbd697aa442` and `Lightricks/LTX-2.5-22b-IC-LoRA-*` repos listed above
  - `ByteDance-Seed/SeedVR2-3B@37255ff8cccfb01071b87f635a5948ca8d53117c`
  - `ruchangyao/FlashVSR_plus@1168fe35adad72cd7d4d51a0289591d6b0186f3e`, `JunhaoZhuang/FlashVSR-v1.1@2aa7e1f3ab50e743537d1eca243fb0bff442b336`, `Wan-AI/Wan2.1-T2V-1.3B@37ec512624d61f7aa208f7ea8140a131f93afc9a`
  - `ppphhh26/PH-SR-Studio@fe7b38bc33f795f8775a42265fdd603959c4a440` (`README.en.md`, `LICENSE`, `ComfyUI/PH-SR-Hand-ComfyUI/manifest.json`)
  - `Systran/faster-whisper-small@536b0662742c02347bc0e980a01041f333bce120` and `openai/whisper-small@973afd24965f72e36ca33b3055d56a652f456b4d`
  - `amd/realesrgan-x4plus@bda69abcaf525425b371622349e975245ae090c2`
  - [OpenModelDB license documentation](https://openmodeldb.info/docs/licenses)

---

## 5. Limits

- No weights were downloaded, and no `.safetensors`, `.pth`, `.onnx`, `.engine`, `.ep`, or `.dsm` binary payloads were parsed or executed.
- Unauthenticated Hugging Face API calls cannot inspect LFS SHA-256 digests on `gated: "auto"` repositories (`Lightricks/LTX-2.5` and IC-LoRA repos).
- Upstream `LICENSE-LTX-2.x.txt` full clauses (e.g., all items in Attachment A and the external Acceptable Use Policy PDF) were not audited clause-by-clause; only headers, §2.1/§2.2 revenue terms, amendment diffs, and Attachment A item 5 were excerpted.
- No implementation tests, inference checks, or legal reviews were performed.
- Existing Nirmal license/provenance gates in `nirmal/api/registry.py`, `nirmal/models/kukkiri_weights.py`, `nirmal/upscale/registry.py`, and `nirmal/subtitles/engine.py` remain unchanged.
