# Third-party and model-weight notices

## Project license

Nirmal is licensed under GPL-3.0-only. See [`LICENSE`](LICENSE) for the license text.

## Stage 1 runtime dependencies

The direct runtime dependencies pinned by [`nirmal-core/pyproject.toml`](nirmal-core/pyproject.toml) are listed below. The PyPI JSON release metadata was checked for each pinned version. In every case, `info.license` is `null` and `info.classifiers` contains no `License ::` classifier. That metadata does not identify a license, so the license is unresolved here; no license is inferred.

| Package | Pinned version | PyPI release metadata |
| --- | --- | --- |
| FastAPI | `0.170.0` | [`PyPI JSON`](https://pypi.org/pypi/fastapi/0.170.0/json): `info.license = null`; no `License ::` classifier |
| Pydantic | `2.14.4` | [`PyPI JSON`](https://pypi.org/pypi/pydantic/2.14.4/json): `info.license = null`; no `License ::` classifier |
| Uvicorn | `0.58.0` | [`PyPI JSON`](https://pypi.org/pypi/uvicorn/0.58.0/json): `info.license = null`; no `License ::` classifier |
| websockets | `17.4` | [`PyPI JSON`](https://pypi.org/pypi/websockets/17.4/json): `info.license = null`; no `License ::` classifier |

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

No third-party source code was found vendored into the tracked `nirmal-core/` or `scripts/` files. Searches for vendoring and attribution markers and for MMagic/BasicVSR/SPyNet names returned no matches in those paths; the tracked file list contains the Nirmal core modules and two project scripts only.

The local `reference/kukkiri` checkout is gitignored and is not part of Nirmal's tracked source. Its `NOTICE.md` describes Apache-2.0 MMagic-derived files and other third-party components for that separate checkout. No such MMagic code was found copied into Nirmal's tracked `nirmal-core/` or `scripts/` paths. The reference checkout's `NOTICE.md`, `pyproject.toml`, and `LICENSE-EXCEPTION.md` are attribution sources for the local reference only; they are not authoritative evidence of upstream licenses.
