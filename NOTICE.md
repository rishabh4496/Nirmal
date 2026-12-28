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
- `cuda-windows`: `tensorrt-cu13==11.5.0.63` and `triton-windows==3.9.0.post30`.

`ltx-core` and `ltx-pipelines` are excluded from the project dependencies. The project file describes their PyPI uploads as having no license or project URL and says their provenance and the separate model-weight license need review. LTX remains planned, unverified, and blocked; this notice does not verify an LTX code or weights license.

## Model weights

Model-weight files are not included in this repository. The Stage 1 registry in `nirmal-core/nirmal/api/registry.py` records metadata, not a repository verification of those weights' licenses:

- `kiyo-ltx-v1.2` has registry license id `ltx-community-non-commercial`, label `LTX-2.x Community — Non-Commercial`, and status `unverified`. Its registry evidence says the weights' separate `NOTICE.md` is not present and their terms were not checked.
- `kiyo-v4` has no registry license id and status `unknown`.
- `rfdetr-seg-medium` has no registry license id and status `unknown`. Its registry evidence says the reference notice identifies the RF-DETR library as Apache-2.0 but does not establish a license for this fine-tuned weight artifact.
- `open-jasna-ltx`, `seedvr2-3b`, `flashvsr-plus`, and `ltx-2.5-ic-loras` have no registry license id and status `unknown`.

The registry's license ids and labels are quoted as recorded; this repository has not verified the model-weight licenses.

## Vendored source and reference checkout

No third-party source code was found vendored into the tracked `nirmal-core/` or `scripts/` files. Searches for vendoring and attribution markers and for MMagic/BasicVSR/SPyNet names returned no matches in those paths.

The local `reference/kukkiri` checkout is gitignored and is not part of Nirmal's tracked source. Its `NOTICE.md` describes Apache-2.0 MMagic-derived files and other third-party components for that separate checkout. No such MMagic code was found copied into Nirmal's tracked `nirmal-core/` or `scripts/` paths. The reference checkout's `NOTICE.md`, `pyproject.toml`, and `LICENSE-EXCEPTION.md` are attribution sources for the local reference only; they are not authoritative evidence of upstream licenses.
