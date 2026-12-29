# Third-party and model-weight notices

## Project license

Nirmal is licensed under GPL-3.0-only. See [`LICENSE`](LICENSE) for the license text.

## Stage 1 runtime dependencies

The direct runtime dependencies pinned by [`nirmal-core/pyproject.toml`](nirmal-core/pyproject.toml) are listed below. The licenses were read from the installed distributions in this checkout's Python 3.12.10 `.venv` (`License-Expression` in each wheel's `METADATA`, and the license file shipped in each `dist-info`). The same versions are the pins in `nirmal-core/uv.lock`.

| Package | Pinned version | License (`License-Expression`) | License file shipped in the distribution |
| --- | --- | --- | --- |
| FastAPI | `0.170.0` | MIT | `fastapi-0.170.0.dist-info/licenses/LICENSE` (The MIT License, Copyright (c) 2018 Sebastián Ramírez) |
| Pydantic | `2.14.4` | MIT | `pydantic-2.14.4.dist-info/licenses/LICENSE` (The MIT License, Copyright (c) 2017 to present Pydantic Services Inc. and individual contributors) |
| Uvicorn | `0.58.0` | BSD-3-Clause | `uvicorn-0.58.0.dist-info/licenses/LICENSE.md` (Copyright © 2017-present, Encode OSS Ltd) |
| websockets | `17.4` | BSD-3-Clause | `websockets-17.4.dist-info/licenses/LICENSE` (Copyright (c) Aymeric Augustin and contributors) |

The PyPI JSON release record for each of these versions reports `info.license = null` and no `License ::` classifier. The license above comes from the distribution's own metadata and bundled license file, not from the PyPI JSON `info.license` field.

## Optional and planned dependencies

The following are declared in optional extras in `nirmal-core/pyproject.toml` for later stages. Stage 1 does not use these packages. Their package metadata and licenses have not been checked for this notice, and these declarations do not establish that they are installed or bundled:

- `detect`: `rfdetr==1.14.1`, `torch==2.14.0`, and `torchvision==0.29.0`.
- `video`: `av==19.1.0` and `PyNvVideoCodec==3.0.0`.
- `subtitle`: `faster-whisper` from git commit `2ce7f9d7a9fbe315a5804a33bf7224d42e101174` (version string `1.2.1`; MIT, `LICENSE` at that commit, "Copyright (c) 2023 SYSTRAN"), `av==19.1.0` (PyAV, BSD-3-Clause, `LICENSE.txt` shipped in the wheel), and `ctranslate2==4.9.5` (MIT; the wheel ships no license file or license metadata, so the upstream `LICENSE` in the `OpenNMT/CTranslate2` repository, "Copyright 2018- SYSTRAN", is the reference). The pinned source revision gates `metadata_errors` to PyAV versions below 19. The PyPI `faster-whisper==1.2.1` release passes it unconditionally and fails with `av==19.1.0`, so it is not an acceptable substitute. Other transitive packages of this extra (for example `onnxruntime`, `tokenizers`, `huggingface-hub`) are not reviewed in this notice.
- `upscale`: `av==19.1.0`, `numpy==2.5.5`, `spandrel==0.4.2`, `torch==2.14.0`, and `torchvision==0.29.0`.
- `cuda-windows`: `tensorrt-cu13==11.5.0.63` and `triton-windows==3.9.0.post30`.

`ltx-core` and `ltx-pipelines` are excluded from the project dependencies. Their code provenance and distribution metadata still need review before integration. The Kukkiri model-weight terms below are independently documented by the checked-out Kukkiri v0.19.8 source; this does not establish a license for those Python packages.

## Model weights

Model-weight files are not included in this repository. The following license records are based on the checked-out Kukkiri v0.19.8 source and its declared release artifact table. They are separate from local file integrity: inference is available only after every required artifact's size and SHA-256 are checked.

- Kukkiri's `README.md` and `docs/kiyo-ltx.md` describe Kiyo LTX at the model level as LTX-2.x Community licensed, but that conflicts with `docs/weights.md` for detector bytes shared with Kiyo v4 and does not bind terms to each artifact hash. Nirmal therefore reports Kiyo LTX artifact licenses as unverified and exposes no license ID until artifact-specific evidence is checked in.
- `faster-whisper-small` is the `Systran/faster-whisper-small` checkpoint at revision `536b0662742c02347bc0e980a01041f333bce120`. Its model card at that revision declares `license: mit` (fetched 2026-12-29 from `huggingface.co/Systran/faster-whisper-small/raw/536b0662742c02347bc0e980a01041f333bce120/README.md`). The five checked checkpoint files and their SHA-256 values are pinned in `nirmal-core/nirmal/subtitles/engine.py`; `nirmal-core/nirmal/subtitles/README.md` describes the file list. Model weights are not included in this repository. The upstream conversion-source card (`openai/whisper-small`) declares `apache-2.0`; this is recorded as separate provenance evidence and this notice does not decide whether those terms apply to the Systran derivative. See `docs/model_license_review.md`.
- Kukkiri's model docs conflict about the Kiyo v4 detector bytes shared with Kiyo LTX: `docs/weights.md` labels Kiyo weights GPL-3.0-only with the NVIDIA exception, while `README.md` and `docs/kiyo-ltx.md` label Kiyo LTX weights LTX-2.x Community licensed. The root `README.md` also says the model weights are released under the same (GPL) license, in the same section that calls the kiyo-ltx weights "not GPL". `LICENSE-EXCEPTION.md` grants broad additional permission to combine Kukkiri-owned parts, including model weights, with listed NVIDIA libraries, but it does not resolve that conflict. Nirmal therefore exposes the Kiyo v4, Kiyo LTX, and fine-tuned RF-DETR artifact licenses as unverified. The upstream RF-DETR library is Apache-2.0, as separately recorded in Kukkiri's `NOTICE.md`; that library license does not establish a license for Kukkiri's fine-tuned artifact.
- `open-jasna-ltx`, `seedvr2-3b`, `flashvsr-plus`, and `ltx-2.5-ic-loras` have no registry license id and status `unknown`.

A `verified` license status requires complete, artifact-specific license evidence in Nirmal's registry. A matching SHA-256 only establishes byte identity and does not establish license terms. Local file integrity is checked separately against both the declared size and SHA-256 during read-only import.

## Vendored source and reference checkout

No third-party source code was found vendored into the tracked `nirmal-core/` or `scripts/` files. Searches for vendoring and attribution markers and for MMagic/BasicVSR/SPyNet names returned no matches in those paths.

The local `reference/kukkiri` checkout is gitignored and is not part of Nirmal's tracked source. Its v0.19.8 `docs/weights.md`, `README.md`, and `docs/kiyo-ltx.md` contain conflicting model-level statements for identical Kiyo v4 and Kiyo LTX detector bytes; `LICENSE-EXCEPTION.md` does not settle the base license. Its release artifact table supplies byte identities but no artifact-specific license provenance, so the corresponding Nirmal registry records remain unverified. Its `NOTICE.md` describes Apache-2.0 MMagic-derived files and other third-party components for that separate checkout. No such MMagic code was found copied into Nirmal's tracked `nirmal-core/` or `scripts/` paths.
