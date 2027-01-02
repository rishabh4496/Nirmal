# Windows Runtime Bootstrap & Packaging

Updated: 2027-01-02 (v2.0.0 Optical Prism bootstrapper & installer release)

## Packaging policy

- **The Tauri core payload stays source-only.** `stage_core_bundle.ps1` does not include CUDA, a Python runtime, or model weights in the desktop app's resource payload or portable core ZIP.
- **The separate Windows bootstrapper has pinned baseline assets.** Its runtime and model catalogs support online installation and an explicitly staged offline bundle. The Tauri core source payload flow remains independent of those assets.
- **The Studio model setup remains available.** After the managed core connects, users can select supported models. The Studio shows per-model and aggregate progress, active/selected counts, observed transfer rate, and ETA when enough transfer samples and byte totals are available; SHA-256 verification has its own status. The runtime Model Hub downloader verifies selected network downloads.
- **No secrets or credentials in assets.** `.env*`, tokens, private keys, signing certificates, `.sqlite3` databases, caches, and media files are rejected by [`validate_windows_assets.ps1`](validate_windows_assets.ps1).
- **Truthful build claims only.** Do not claim a Windows installer (`.msi` or NSIS setup `.exe`) exists unless `tauri build` actually produces it and it passes asset validation.

## Tauri configuration

- [`nirmal-studio/src-tauri/tauri.conf.json`](../nirmal-studio/src-tauri/tauri.conf.json) carries GPL-3.0-only bundle metadata (`license`, `licenseFile`, `publisher`, `copyright`, `category`, `shortDescription`, `longDescription`).
- [`nirmal-studio/src-tauri/tauri.windows.conf.json`](../nirmal-studio/src-tauri/tauri.windows.conf.json) configures Windows targets (`["nsis", "msi"]`), the staged source payload at `nirmal-core-runtime/`, `webviewInstallMode: { type: "downloadBootstrapper", silent: true }` (requires internet access if WebView2 Runtime is absent on the target machine), `allowDowngrades: false`, `nsis.installMode: "currentUser"`, and `wix.language: "en-US"`.
- Windows Tauri builds run `npm run build:windows`, which stages the allowlisted core before the bundle collects resources. On launch, the app recomputes and checks the staged `uv.lock` and core/setup payload SHA-256 digests before using or creating the isolated environment. It then resolves that payload from `resource_dir()/nirmal-core-runtime/`, creates a private version-, lock-, and payload-specific environment under Tauri's app-data directory, and invokes the staged `scripts/setup_core.ps1` with `-Installer uv -NoEditable`. The setup script uses `uv sync --locked --no-default-groups` from a writable copy under that runtime's `build/` directory, so packaging build metadata stays outside the hashed source payload; it never takes the unpinned pip fallback. The venv, build copy, uv cache, and any uv-managed Python interpreter stay in Nirmal Studio's app-data tree, separate from Kukkiri and Pinokio directories.
- First-run bootstrap needs `uv` on `PATH` and a usable 64-bit Python 3.12 runtime (installed or one uv can obtain). If uv, Python, the staged payload, or its dependencies are unavailable, startup remains disconnected and Studio reports a diagnostic. The Python runtime and model weights are not bundled.
- A `--no-bundle` binary build is **shell-only**. It stages files as part of its pre-build hook, but does not produce an installer/resource bundle and does not verify the packaged first-run path.

## Commands

### Optical Prism WPF setup

The Windows x64 bootstrapper uses the .NET Framework 4.8 C# compiler and WPF. It embeds XAML, license text, the app icon, a per-monitor DPI manifest and pinned catalogs. The .NET 8 Windows project remains available as an alternate preview build. The framework preview and tests work without an SDK or Inno Setup.

Run from the repository root in Windows PowerShell.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\compile_bootstrapper.ps1 -SkipInno
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\tests\run.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\build_windows_check.ps1 -BootstrapperOnly

# Preview only. The stub rejects a fresh install.
$exe = Resolve-Path packaging\bootstrapper\dist\NirmalBootstrapper.exe
& $exe --ui-demo
& $exe --ui-demo=fail
& $exe --ui-demo '--demo-gpu=NVIDIA RTX 3060,6144,621.47,WDDM'
Start-Process -FilePath $exe -ArgumentList ('"--ui-shots=' + $env:TEMP + '\NirmalShots"') -WindowStyle Hidden -Wait
```

The tests compile the production engine and XAML, exercise local transfer fixtures, validate a portable cache, and decode the exported PNGs. Pass `-SkipShots` for the quick test loop. The screenshot demo uses sample transfers, hardware and outcomes. See [Welcome](windows/art/previews/01-welcome@100.png), [Options](windows/art/previews/02-options@100.png), [Custom](windows/art/previews/03-options-extras@100.png), [Installing](windows/art/previews/05-installing@100.png) and [Finished](windows/art/previews/10-finished@100.png).

#### Building a distributable installer

First stage the core with `stage_core_bundle.ps1` and build the Tauri release binary. The full build requires Inno Setup 6 with x64compatible support. Override its location with `-InnoCompiler` or pass alternate inputs with `-StudioExe` and `-CoreStage`. The normal build compiles an inner maintenance executable, wraps the shell, source payload, notices and maintenance tool in Inno, then embeds that installer in the outer WPF executable. The Inno bootstrap mode skips nested launches. Patches check the previous per-user version and folder. Offline Inno builds use a standalone installer and disk slices. Ship every slice together.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\build.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\build.ps1 -IsPatch yes -PatchFromVersion 1.7.1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\build.ps1 -IncludeRuntime yes -IncludeOfflineModels yes -PayloadDirectory D:\NirmalBundle\payloads
```

#### Installation and offline reuse

- Use the **Mode** button or `--mode=auto|online|offline|patch`. Auto detects adjacent offline bundles. Offline never sends an HTTP request. Patch checks installed file hashes before reuse. The installer uses embedded HTTPS URLs and pins, including when loading a staged selection.
- **Starter Fast** includes Kiyo v4, RF-DETR and SPAN. **Pro Studio** adds LTX, Restormer and RealPLKSR. **Full Cinema & Identity** adds CodeFormer, GFPGAN, Faster-Whisper Small weights (Python runtime wheel is an optional post-install extra) and RealESRGAN. **Custom Selection** shows individual models and live model size. YuNet is always included. Kiyo brings in RF-DETR. VRAM badges describe the target profile.
- **Read terms** opens the license summary and selected upstream links (Escape to close). Required runtime consent and applicable model restrictions are separate. For unattended maintenance, `--silent` requires `--accept-licenses` and, for restricted selections, `--accept-restricted`. It writes any failure reason to stderr and `%LOCALAPPDATA%\Nirmal\data\logs\setup.log` before exiting nonzero.
- Choose **Adopt existing weights folder**, pass `--adopt=D:\Weights`, or set `NIRMAL_ADOPT_WEIGHTS`. A populated saved model destination is scanned automatically. Size and SHA-256 decide reuse even for renamed files. Known but invalid filenames are reported. Matching GPEN files are imported locally, independently of the selected face backends. If another checkpoint occupies a destination, choose another model folder. Setup leaves the original untouched.
- The HTTPS mirror field accepts a credential-free base URL serving each catalog `file_name` directly. An HTTPS reverse proxy can serve the same layout. Query strings, credentials and HTTP redirects are rejected. Pause stops stream consumption. Cancel retains resumable parts. The speed limit is in decimal MB/s.
- **Keep offline installer cache for air-gapped PCs** writes a selection-specific directory under the download cache with both manifests, payloads and SHA256SUMS. Copy it and the matching full installer separately. Run `NirmalBootstrapper.exe --mode=offline --bundle=D:\NirmalBundle` on the destination. The cache holds the selected assets only. For a bundle of the entire catalog, use the offline stager below.
- Setup saves UTF-8 `models.path`, `initial-model-picks.txt` and the verified asset ledger under `%LOCALAPPDATA%\Nirmal`. It checks WDDM and WebView2, probes the installed Python 3.12 CUDA runtime (including `tensorrt_rtx` and `tensorrt_rtx_libs` DLL paths) and core imports, runs FFmpeg and FFprobe, and rechecks model pins. Existing Studio `runtime_config.json` interpreter fields (`pythonExecutable`, `ltxWorkerPython`) are preserved while merging the installed/adopted `modelsDir` into `weightsRoots`. Review warnings in the setup log if they differ. These checks do not establish that an inference worker ran or that optional LTX and subtitle environments are ready.
- Single-instance mutex (`Local\NirmalOnlineSetup`) prevents concurrent real setup runs while allowing parallel `--ui-shots`, `--ui-demo`, and `--help` invocations.
- Uninstalling interactively reads `%LOCALAPPDATA%\Nirmal\models.path`, lists the resolved custom/default folders, and deletes them safely (never drive roots or `{app}` parent) only when the user declines cache retention.

```powershell
# Confirm all offline source archives match the two catalogs without writing an output bundle.
powershell -ExecutionPolicy Bypass -File packaging\stage_offline_bundle.ps1 -PayloadDirectory <payload-dir> -OutputDirectory packaging\out\nirmal-offline -DryRun

# Stage a standalone bundle containing payloads/, both catalogs, and SHA256SUMS.
powershell -ExecutionPolicy Bypass -File packaging\stage_offline_bundle.ps1 -PayloadDirectory <payload-dir> -OutputDirectory packaging\out\nirmal-offline

# Validate an already staged offline bundle without changing it.
powershell -ExecutionPolicy Bypass -File packaging\stage_offline_bundle.ps1 -PayloadDirectory <payload-dir> -OutputDirectory packaging\out\nirmal-offline -ValidateOnly
```

The input `<payload-dir>` must contain each catalogued archive under its exact `file_name`. The stager verifies the recorded size and SHA-256 before copying. It never downloads payloads, and it refuses to replace an existing output folder. Inno Setup's optional `offline` and `patch` tasks pass `--mode=offline` and `--mode=patch`; the default launch uses `--mode=auto`.

`generate_update_manifest.ps1` keeps the Tauri updater's strict `update-manifest.json` shape. When `-BootstrapperMetadataPath`, `-RuntimeAssetsManifestPath`, and `-ModelAssetsManifestPath` are supplied together, it also writes a separate patch-reuse sidecar with pinned reuse metadata.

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
  - Current file: `packaging\out\portable\nirmal-core-portable-0.1.0.zip`, `477,512` bytes, SHA-256 `9af8dbdee8125284aa68578cb9776731e3d50f795d793bc80da3771a524e363b`, with 81 ZIP entries (76 under `nirmal-core/`). It was rebuilt from current main on 2026-12-29.
  - Current installer-stage manifest has 81 files total (73 staged package source files); `core_payload_sha256` is `1841a55d371214ef20caa5234424e5da2c32f84b3823aac932381daddf7b83b4`.
- **Isolated bootstrap checks:**
  - `setup_core.ps1 -Installer uv -NoEditable -RunSmoke` from repo into temp venv: `15 passed, 0 failed` (`torch` and `tensorrt` confirmed absent).
  - Extracted `nirmal-core-portable-0.1.0.zip` bootstrap + `smoke_core_bootstrap.py --expect-core-only`: `15 passed, 0 failed`.
  - `test_windows_packaged_core.ps1`: staged payload validation and lock digest passed; staged uv bootstrap, smoke, and `VerifyOnly` passed; missing-uv setup failed before venv creation.
- **Negative asset-validator checks:**
  - Confirmed rejection of `.safetensors`, `cudart64_12.dll`, `c10_cuda.dll`, `cupti64_2024.dll`, `nvToolsExt64_1.dll`, `nccl.dll`, `nvcuda.dll`, `onnxruntime_providers_cuda.dll`, `nirmal.spec`, `.env`, `hf_token.txt`, `apikey.txt`, `mytoken.txt`, `.npmrc`, `.pypirc`, `.netrc`, `id_ecdsa`, `.mp4`, `__pycache__`, empty `.exe`, unexpected `.txt` in release mode, missing expected `.msi`, root directory reparse points, and malicious ZIP entries (Zip Slip `../evil.txt`, rooted `/etc/passwd`, drive-qualified `C:\Windows\evil.txt`, Unix symlink mode, empty file, nested `inner.zip`, `cudnn64_9.dll`, `c10_cuda.dll`, and `.dll`/`.so`/`.pyd` inside core portable ZIPs).

### Windows installer status

Current unsigned Nirmal Studio `0.1.0` NSIS setup and MSI were rebuilt from main with the staged core payload and passed `validate_windows_assets.ps1` in release mode. The Tauri CLI fetched the missing NSIS/WiX bundlers because the build used `-AllowBundlerDownload`.

- `nirmal-studio/src-tauri/target/release/bundle/nsis/Nirmal Studio_0.1.0_x64-setup.exe` — 2,605,436 bytes; SHA-256 `f69f12b08b2bc4d5ce6d1daaa316e87245a1002c42decf00b31ba22a7629ca7e`.
- `nirmal-studio/src-tauri/target/release/bundle/msi/Nirmal Studio_0.1.0_x64_en-US.msi` — 3,715,072 bytes; SHA-256 `1da9d8e15bc5f66d2405818b5652dfca6a9ba09d81a48eb5d86f0100b8b8df67`.

These are unsigned build artifacts, not a clean-machine install or published release. The staged-core bootstrap script passed with write access denied to its source payload; an actual installed bundle still needs first-run and uninstall validation. No private GitHub release was published.

The earlier MSI payload audit matched all 81 staged files to its manifest and found no model weights, media, CUDA DLLs, or credential-pattern matches in the extracted payload. The MSI is per-machine and needs elevation; NSIS is per-user. The current installer build passed release asset validation, but installed launch and uninstall behavior have not been verified.

## Release blockers

1. **Bundler provenance:** Global `cargo-tauri` is absent. The local `@tauri-apps/cli` 2.13.1 produced both bundles after fetching NSIS and WiX; repeat builds need network access unless those tools are installed or cached.
2. **No code-signing certificate configured:** Builds run with `--no-sign`; signed release distribution requires a Windows code-signing certificate and configured signing environment.
3. **Packaged first-run bootstrap needs a clean-machine check:** the Windows Tauri resource mapping and isolated uv bootstrap are implemented and exercised against a staged payload, but an actual NSIS/MSI install and first launch have not been verified on a clean machine.
4. **Python and uv are external prerequisites:** the installer carries source and pinned dependency metadata, not a Python interpreter or model weights. First-run environment creation needs uv on PATH, 64-bit Python 3.12 (installed or obtainable by uv), and access to dependency indexes or an appropriate uv cache/index mirror.
5. **Single-drive Windows machines fail `resolve_temp_root()`:** In `nirmal-core/nirmal/core/paths.py`, `resolve_temp_root()` dynamically selects the non-system fixed local drive with the most free space and appends `NirmalTemp` — on single-drive (system-drive-only) Windows machines it raises `PrerequisiteUnavailableError` (out of scope for NIR-007 packaging edits).
6. **WebView2 bootstrapper & clean-machine install untested:** `tauri.windows.conf.json` uses `downloadBootstrapper` (requires internet access if WebView2 Runtime is absent on the target machine), and no clean-machine install/uninstall test has run yet.
7. **Deprecated Stage 1 `scripts/smoke_core.py`:** Expects the pre-Stage-2 `NIRMAL_READY` schema and assumes queued placeholder jobs remain `queued`; it is excluded from the portable core payload in favor of `scripts/smoke_core_bootstrap.py`.
8. **Core processing/model readiness remains gated:** Per `BACKLOG.md`, `processing_workers_ready` is false and no verified selectable upscaler model artifact is registered.
