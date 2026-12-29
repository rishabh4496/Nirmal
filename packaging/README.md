# Windows Runtime Bootstrap & Packaging

Updated: 2026-12-29 (NIR-007 packaged-core bootstrap implementation)

## Packaging policy

- **No CUDA via PyInstaller.** The Python core runs in an isolated Python 3.12 environment; optional GPU/AI stacks (`detect`, `video`, `upscale`, `cuda-windows`) are not bundled into the desktop app or PyInstaller archives.
- **No model weights in assets.** Weights are never downloaded by packaging scripts or copied into staged outputs, ZIP archives, or Tauri bundles.
- **No secrets or credentials in assets.** `.env*`, tokens, private keys, signing certificates, `.sqlite3` databases, caches, and media files are rejected by [`validate_windows_assets.ps1`](validate_windows_assets.ps1).
- **Truthful build claims only.** Do not claim a Windows installer (`.msi` or NSIS setup `.exe`) exists unless `tauri build` actually produces it and it passes asset validation.

## Tauri configuration

- [`nirmal-studio/src-tauri/tauri.conf.json`](../nirmal-studio/src-tauri/tauri.conf.json) carries GPL-3.0-only bundle metadata (`license`, `licenseFile`, `publisher`, `copyright`, `category`, `shortDescription`, `longDescription`).
- [`nirmal-studio/src-tauri/tauri.windows.conf.json`](../nirmal-studio/src-tauri/tauri.windows.conf.json) configures Windows targets (`["nsis", "msi"]`), the staged source payload at `nirmal-core-runtime/`, `webviewInstallMode: { type: "downloadBootstrapper", silent: true }` (requires internet access if WebView2 Runtime is absent on the target machine), `allowDowngrades: false`, `nsis.installMode: "currentUser"`, and `wix.language: "en-US"`.
- Windows Tauri builds run `npm run build:windows`, which stages the allowlisted core before the bundle collects resources. On launch, the app recomputes and checks the staged `uv.lock` and core/setup payload SHA-256 digests before using or creating the isolated environment. It then resolves that payload from `resource_dir()/nirmal-core-runtime/`, creates a private version-, lock-, and payload-specific environment under Tauri's app-data directory, and invokes the staged `scripts/setup_core.ps1` with `-Installer uv -NoEditable`. The setup script uses `uv sync --locked --no-default-groups` from a writable copy under that runtime's `build/` directory, so packaging build metadata stays outside the hashed source payload; it never takes the unpinned pip fallback. The venv, build copy, uv cache, and any uv-managed Python interpreter stay in Nirmal Studio's app-data tree, separate from Kukkiri and Pinokio directories.
- First-run bootstrap needs `uv` on `PATH` and a usable 64-bit Python 3.12 runtime (installed or one uv can obtain). If uv, Python, the staged payload, or its dependencies are unavailable, startup remains disconnected and Studio reports a diagnostic. The Python runtime and model weights are not bundled.
- A `--no-bundle` binary build is **shell-only**. It stages files as part of its pre-build hook, but does not produce an installer/resource bundle and does not verify the packaged first-run path.

## Commands

### 1. Audit Windows prerequisites

```powershell
powershell -ExecutionPolicy Bypass -File packaging\check_windows_prereqs.ps1
```

Pass `-Json` for machine-readable output, `-RequireBuildTools` to fail if compiler/CLI tools are missing, or `-RequireBundlers` to fail if NSIS/WiX are not preinstalled.

### 2. Bootstrap and smoke-test the isolated Python 3.12 core

```powershell
# Default: creates/updates .venv with Stage 1 core dependencies only (no AI/CUDA stack)
powershell -ExecutionPolicy Bypass -File scripts\setup_core.ps1

# Isolated non-editable check with bootstrap smoke test
powershell -ExecutionPolicy Bypass -File scripts\setup_core.ps1 -VenvDir <path> -Installer uv -NoEditable -RunSmoke

# Verify an existing environment without modifying it
powershell -ExecutionPolicy Bypass -File scripts\setup_core.ps1 -VenvDir <path> -NoEditable -VerifyOnly
```

`setup_core.ps1` recommends `-Installer uv` and prefers `uv sync --locked --no-default-groups` when `uv` and `nirmal-core/uv.lock` are present. **Only the `uv` path is lockfile-pinned** (`nirmal-core/uv.lock` resolves 15 third-party core dependencies; 16 packages total including `nirmal-core`). The `pip install` fallback is **not** lockfile-pinned and emits a warning when used. It requires 64-bit Python 3.12 and verifies `import nirmal, nirmal.api.app, nirmal.api.server` (matching `core_runtime.rs`).

> Note: `-RunSmoke` executes [`scripts/smoke_core_bootstrap.py`](../scripts/smoke_core_bootstrap.py) (`--expect-core-only`). The older Stage 1 [`scripts/smoke_core.py`](../scripts/smoke_core.py) is **deprecated** and excluded from the portable core payload because it expects a 4-key `NIRMAL_READY` payload without `protocol_versions: [1, 2]` and assumes queued placeholder jobs stay `queued` instead of being dispatched to the scan worker.

### 3. Stage the clean core payload and optional portable ZIP

```powershell
powershell -ExecutionPolicy Bypass -File packaging\stage_core_bundle.ps1 -CreateZip
```

Outputs under `packaging\out\` (gitignored):
- `nirmal-core-stage\` — allowlisted `nirmal-core/nirmal` package source (`.py`, `.json`, `.sql`, `.md`, `.txt` only), `pyproject.toml`, `uv.lock`, `README.md`, `LICENSE`, `NOTICE.md`, `scripts\setup_core.ps1`, `scripts\smoke_core_bootstrap.py`, and `stage-manifest.json` (deprecated `scripts\smoke_core.py` is excluded).
- `portable\nirmal-core-portable-0.1.0.zip` — deterministic portable core **source payload** archive (normalized `/` entry names, ordinal entry sort, fixed `2026-01-01T00:00:00` timestamp; requires 64-bit Python 3.12 to bootstrap; not a standalone Windows installer).
- `nirmal-core-stage.sha256` and `portable-core.sha256` — ordinal-sorted LF SHA-256 manifests.

### 4. Validate release assets or staged payloads

```powershell
# Release installers / ZIPs (fails on weights, CUDA DLLs, PyInstaller specs, secrets, debris, symlinks, >=2 GiB)
powershell -ExecutionPolicy Bypass -File packaging\validate_windows_assets.ps1 -Mode release -StagingDirectory <dir> -ExpectedExtensions .exe,.msi -ManifestPath <manifest>

# Staged core source payload
powershell -ExecutionPolicy Bypass -File packaging\validate_windows_assets.ps1 -Mode core-stage -StagingDirectory packaging\out\nirmal-core-stage -ManifestPath packaging\out\nirmal-core-stage.sha256
```

### 5. Test the staged Windows first-run bootstrap

```powershell
powershell -ExecutionPolicy Bypass -File packaging\test_windows_packaged_core.ps1
```

This validates the Tauri resource mapping and stage manifest, bootstraps the staged source payload into a temporary isolated venv with the pinned lock file, runs the 15-check core smoke test, verifies the existing venv, and confirms setup fails before creating an environment when `uv` is absent. Temporary outputs remain under `packaging\out` on failure and are removed after success.

### 6. Run combined packaging verification

```powershell
# Shell-only binary check (no installer or packaged-resource evidence)
powershell -ExecutionPolicy Bypass -File packaging\build_windows_check.ps1 -BootstrapCore -CoreVenvDir <tmp-venv> -NoEditable -RunSmoke -CreateCoreZip -TauriMode binary-only

# Full installer build (requires preinstalled NSIS/WiX, or pass -AllowBundlerDownload to allow Tauri CLI to fetch them)
powershell -ExecutionPolicy Bypass -File packaging\build_windows_check.ps1 -TauriMode installers -Bundles nsis,msi -AllowBundlerDownload
```

## Observed verification results (2026-12-29)

### Toolchain detected (`check_windows_prereqs.ps1`)

| Prerequisite | Status | Observed |
| --- | --- | --- |
| PowerShell | Present | `5.1.26100.10248` |
| Python 3.12 | Present | `3.12.10` (`py -3.12`) |
| `uv` | Present | `uv 0.14.0` |
| Node.js / npm | Present | `v26.15.1` / `11.21.3` |
| `rustc` / `cargo` | Present | `1.101.0` / `1.101.0` (`stable-x86_64-pc-windows-msvc`) |
| MSVC Build Tools | Present | Visual Studio Build Tools 2019, 2022, 2026 |
| WebView2 Runtime | Present | `159.0.4402.78` |
| Global `cargo-tauri` | **Missing** | Not installed in `~/.cargo/bin` |
| Local `@tauri-apps/cli` | Present | `tauri-cli 2.13.1` (`nirmal-studio\node_modules\.bin\tauri.cmd`) |
| NSIS (`makensis.exe`) | **Not preinstalled** | Absent from PATH, Program Files, and `%LOCALAPPDATA%\tauri` |
| WiX (`candle.exe`/`wix.exe`) | **Not preinstalled** | Absent from PATH, Program Files, and `%LOCALAPPDATA%\tauri` |
| `signtool.exe` (x64) | Present | Windows SDK `10.0.26100.0` |
| Signing env vars | **Not configured** | Neither `WINDOWS_CERTIFICATE_THUMBPRINT` nor `TAURI_SIGNING_PRIVATE_KEY` set |
| `ffmpeg` / `ffprobe` | Present | Found on PATH (`D:\ffmpeg\bin`) |

### Artifacts actually produced and verified

- **Tauri release executable (binary-only, unsigned, `--no-bundle`):**
  - `nirmal-studio\src-tauri\target\release\nirmal-studio.exe` (`9,155,072` bytes, SHA-256 `c37e8b2d5e8f6026339b7c58554849219fd00d75b648316182f62361c9fbe162`)
  - Built via `nirmal-studio\node_modules\.bin\tauri.cmd build --ci --no-sign --no-bundle`. This is a **shell-only** executable; it contains no Tauri packaged core resource and is not an installer.
- **Portable core source payload ZIP (no CUDA, no weights, no Python runtime):**
  - The last inspected file at `packaging\out\portable\nirmal-core-portable-0.1.0.zip` was `425,171` bytes, SHA-256 `9d448c2035a58b6f739c69fbf965a75f927f546a1a48b98e20c99ed86e3c8bbc`, with 77 ZIP entries (72 under `nirmal-core/`). It is stale relative to current `main` and must be regenerated. The earlier `396,972`-byte hash is no longer the observed file.
  - The last installer-stage manifest had 81 files total (76 under `nirmal-core/`); it predates later `main` changes and is not the final payload.
- **Isolated bootstrap checks:**
  - `setup_core.ps1 -Installer uv -NoEditable -RunSmoke` from repo into temp venv: `15 passed, 0 failed` (`torch` and `tensorrt` confirmed absent).
  - Extracted `nirmal-core-portable-0.1.0.zip` bootstrap + `smoke_core_bootstrap.py --expect-core-only`: `15 passed, 0 failed`.
  - `test_windows_packaged_core.ps1`: staged payload validation and lock digest passed; staged uv bootstrap, smoke, and `VerifyOnly` passed; missing-uv setup failed before venv creation.
- **Negative asset-validator checks:**
  - Confirmed rejection of `.safetensors`, `cudart64_12.dll`, `c10_cuda.dll`, `cupti64_2024.dll`, `nvToolsExt64_1.dll`, `nccl.dll`, `nvcuda.dll`, `onnxruntime_providers_cuda.dll`, `nirmal.spec`, `.env`, `hf_token.txt`, `apikey.txt`, `mytoken.txt`, `.npmrc`, `.pypirc`, `.netrc`, `id_ecdsa`, `.mp4`, `__pycache__`, empty `.exe`, unexpected `.txt` in release mode, missing expected `.msi`, root directory reparse points, and malicious ZIP entries (Zip Slip `../evil.txt`, rooted `/etc/passwd`, drive-qualified `C:\Windows\evil.txt`, Unix symlink mode, empty file, nested `inner.zip`, `cudnn64_9.dll`, `c10_cuda.dll`, and `.dll`/`.so`/`.pyd` inside core portable ZIPs).

### Windows installer status

An unsigned Nirmal Studio `0.1.0` NSIS setup and MSI were built with the staged core payload and passed `validate_windows_assets.ps1` in release mode. The Tauri CLI fetched the missing NSIS/WiX bundlers because the build used `-AllowBundlerDownload`.

- `nirmal-studio/src-tauri/target/release/bundle/nsis/Nirmal Studio_0.1.0_x64-setup.exe` — 2,596,914 bytes; SHA-256 `b2f454ba2bf2e7ff93485f0f12d5a1a0a8969b0ab1711c2b9dbcbccb97f5a9b6`.
- `nirmal-studio/src-tauri/target/release/bundle/msi/Nirmal Studio_0.1.0_x64_en-US.msi` — 3,706,880 bytes; SHA-256 `a97c7405b9b845ce301ee07396ffa0fed9a42a659ac2994a1ee9ccb398ce20c2`.

These are unsigned build artifacts, not a clean-machine install or published release. The staged-core bootstrap script passed separately; an actual installed bundle still needs first-run and uninstall validation.

An independent MSI payload audit matched all 81 staged files to its manifest and found no model weights, media, CUDA DLLs, or credential-pattern matches in the extracted payload. The MSI is per-machine and needs elevation; NSIS is per-user. The MSI's packaged executable differed in three `.rdata` bytes from the post-bundle target executable. These installer files were built from an older source revision and are stale; do not distribute them.

## Release blockers

1. **Bundler provenance:** Global `cargo-tauri` is absent. The local `@tauri-apps/cli` 2.13.1 produced both bundles after fetching NSIS and WiX; repeat builds need network access unless those tools are installed or cached.
2. **No code-signing certificate configured:** Builds run with `--no-sign`; signed release distribution requires a Windows code-signing certificate and configured signing environment.
3. **Packaged first-run bootstrap needs a clean-machine check:** the Windows Tauri resource mapping and isolated uv bootstrap are implemented and exercised against a staged payload, but an actual NSIS/MSI install and first launch have not been verified on a clean machine.
4. **Python and uv are external prerequisites:** the installer carries source and pinned dependency metadata, not a Python interpreter or model weights. First-run environment creation needs uv on PATH, 64-bit Python 3.12 (installed or obtainable by uv), and access to dependency indexes or an appropriate uv cache/index mirror.
5. **Single-drive Windows machines fail `resolve_temp_root()`:** In `nirmal-core/nirmal/core/paths.py`, `resolve_temp_root()` dynamically selects the non-system fixed local drive with the most free space and appends `NirmalTemp` — on single-drive (system-drive-only) Windows machines it raises `PrerequisiteUnavailableError` (out of scope for NIR-007 packaging edits).
6. **WebView2 bootstrapper & clean-machine install untested:** `tauri.windows.conf.json` uses `downloadBootstrapper` (requires internet access if WebView2 Runtime is absent on the target machine), and no clean-machine install/uninstall test has run yet.
7. **Deprecated Stage 1 `scripts/smoke_core.py`:** Expects the pre-Stage-2 `NIRMAL_READY` schema and assumes queued placeholder jobs remain `queued`; it is excluded from the portable core payload in favor of `scripts/smoke_core_bootstrap.py`.
8. **Core processing/model readiness remains gated:** Per `BACKLOG.md`, `processing_workers_ready` is false and no verified selectable upscaler model artifact is registered.
