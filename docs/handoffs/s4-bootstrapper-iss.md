# Stage 4 Windows bootstrapper handoff

Date: 2027-01-02
Task: `s4-bootstrapper-iss`
Worktree branch: `t3/sa-08-codex2b-stage-4-windows`

## Gate and scope

Phase 0 pickup, Phase 1 read-only packaging/updater audit, and Phase 1.5 contract freeze/worktree setup were green before source changes. The frozen contract files were not changed. The updater's existing manifest uses strict `deny_unknown_fields`, so bootstrapper patch reuse metadata is written as a separate sidecar; the updater manifest shape stays unchanged.

The edits are limited to the assigned Stage 4 paths: `packaging/bootstrapper/`, `packaging/windows/nirmal.iss`, `packaging/stage_offline_bundle.ps1`, the three assigned packaging scripts and README, the Stage 4 pytest file, and this handoff. No `packaging/windows/art/`, Studio splash/source, Tauri source, or `nirmal-core/nirmal/` files were edited.

## Delivered

- Added a self-contained .NET 8 WinForms bootstrapper with a frameless obsidian/cyan UI and optional `bootstrapper-theme.json` tokens.
- Added strict Windows x64 runtime/model asset catalogs with pinned HTTPS URLs, sizes, SHA-256 digests, target paths, and license metadata where acceptance is required. The model catalog includes YuNet and Restormer entries and no ReCast model.
- Added NVIDIA `nvidia-smi` plus DXGI GPU detection, driver/WDDM checks, WebView2 Evergreen registry checks, and install-drive free-space preflight.
- Added online HTTP Range resume and SHA-256 verification, local offline payload detection and verification, and patch reuse after installed-file hash checks. Patch progress advances for reused assets.
- Added an Inno Setup script with x64 modern setup, dark styling, optional SignTool hook, auto/offline/patch launch modes, and an uninstall prompt to retain or remove model and TensorRT cache folders.
- Added offline staging with `-DryRun`, `-ValidateOnly`, pinned-file verification, manifests, and `SHA256SUMS` generation. Hardened source/offline asset validation and added separate patch-reuse metadata generation.
- Added pytest coverage for manifest shape/pins, bootstrapper source invariants, Inno settings, PowerShell AST parsing, live update-manifest generation, and live offline staging.

## Verification

### Stage 4 test suite

Command:

```text
F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_packaging_stage4.py
```

Exit code: `0`

Output:

```text
......                                                                   [100%]
6 passed in 2.21s
```

This suite parses all seven `packaging/*.ps1` files through PowerShell's AST parser, and executes the update-manifest and offline-stager scripts against temporary fixtures.

### Existing packaged-core integration check

Command:

```text
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\test_windows_packaged_core.ps1
```

Exit code: `1`

The existing integration check staged and validated the 110-file core payload, then installed its locked dependencies into its temporary venv. It failed in the existing `scripts/setup_core.ps1` ONNX distribution probe. Captured output (the package list is included as emitted):

```text
WARNING: Installer artwork pending from the Stage 4 asset worktree: wizard-banner.bmp
WARNING: Installer artwork pending from the Stage 4 asset worktree: wizard-small.bmp
WARNING: Bootstrapper compile pending: no .NET SDK is installed (manifest/source validation passed).
WARNING: Inno compile pending: ISCC.exe is not installed (manifest/source validation passed).
Validated Stage 4 source packaging: 8 runtime assets, 2 model assets, 6 PNG/ICO icon checks
SHA-256 manifest: F:\T3-worktrees\Nirmal\t3-d8bf70d3-d5de7d83942b5a9a\packaging\out\packaged-core-validation-155d8a3032aa42cc9a20557839e27841\stage-output\nirmal-core-stage.sha256
Validated 110 file(s) in core-stage mode under F:\T3-worktrees\Nirmal\t3-d8bf70d3-d5de7d83942b5a9a\packaging\out\packaged-core-validation-155d8a3032aa42cc9a20557839e27841\stage-output\nirmal-core-stage
Staged clean core payload: F:\T3-worktrees\Nirmal\t3-d8bf70d3-d5de7d83942b5a9a\packaging\out\packaged-core-validation-155d8a3032aa42cc9a20557839e27841\stage-output\nirmal-core-stage (102 package files)
Validated Stage 4 source packaging: 8 runtime assets, 2 model assets, 6 PNG/ICO icon checks
Validated 110 file(s) in core-stage mode under F:\T3-worktrees\Nirmal\t3-d8bf70d3-d5de7d83942b5a9a\packaging\out\packaged-core-validation-155d8a3032aa42cc9a20557839e27841\stage-output\nirmal-core-stage
Creating isolated Python 3.12 virtual environment at: F:\T3-worktrees\Nirmal\t3-d8bf70d3-d5de7d83942b5a9a\packaging\out\packaged-core-validation-155d8a3032aa42cc9a20557839e27841\runtime-venv
Syncing core dependencies with uv (--locked, no AI/CUDA extras)...
Resolved 101 packages in 26ms
   Building nirmal-core @ file:///F:/T3-worktrees/Nirmal/t3-d8bf70d3-d5de7d83942b5a9a/packaging/out/packaged-core-validation-155d8a3032aa42cc9a20557839e27841/runtime-build/nirmal-core
      Built nirmal-core @ file:///F:/T3-worktrees/Nirmal/t3-d8bf70d3-d5de7d83942b5a9a/packaging/out/packaged-core-validation-155d8a3032aa42cc9a20557839e27841/runtime-build/nirmal-core
Prepared 1 package in 2.73s
warning: Failed to hardlink files; falling back to full copy. This may lead to degraded performance.
         If the cache and target directories are on different filesystems, hardlinking may not be supported.
         If this is intentional, set `export UV_LINK_MODE=copy` or use `--link-mode=copy` to suppress this warning.
Installed 16 packages in 214ms
 + annotated-doc==0.0.7
 + annotated-types==0.9.0
 + anyio==4.16.0
 + click==8.5.1
 + fastapi==0.170.0
 + h11==0.16.0
 + idna==3.22
 + nirmal-core==1.6.0 (from file:///F:/T3-worktrees/Nirmal/t3-d8bf70d3-d5de7d83942b5a9a/packaging/out/packaged-core-validation-155d8a3032aa42cc9a20557839e27841/runtime-build/nirmal-core)
 + opentelemetry-api==1.46.2
 + pydantic==2.14.4
 + pydantic-core==2.50.5
 + starlette==1.11.2
 + typing-extensions==4.16.0
 + typing-inspection==0.4.5
 + uvicorn==0.58.0
 + websockets==17.4
No broken requirements found.
  File "<string>", line 13
    print(fConflicting
         ^
SyntaxError: '(' was never closed
WARNING: Validation output was preserved for diagnosis:
F:\T3-worktrees\Nirmal\t3-d8bf70d3-d5de7d83942b5a9a\packaging\out\packaged-core-validation-155d8a3032aa42cc9a20557839e27841
ONNX Runtime CPU/GPU distribution conflict detected (exit code 1)
At F:\T3-worktrees\Nirmal\t3-d8bf70d3-d5de7d83942b5a9a\scripts\setup_core.ps1:93 char:9
+         throw "$FailureMessage (exit code $LASTEXITCODE)"
+         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
+ CategoryInfo          : OperationStopped: (ONNX Runtime CPU/GPU distribution check failed (exit code 1):String) [], RuntimeException
+ FullyQualifiedErrorId : ONNX Runtime CPU/GPU distribution check failed (exit code 1)
```

The failed check preserved its generated diagnostic directory at the path shown above. It remains available for inspection. No files under `scripts/` or `nirmal-core/nirmal/` were changed.

### Cleanup and compiler availability

Command: `git diff --check`
Exit code: `0`
Output: no whitespace errors.

Prerequisite probe output:

```text
dotnet=C:\Program Files\dotnet\dotnet.exe
dotnet_list_sdks_exit=0
ISCC.exe=absent
signtool_exists=True
Python 3.12.16
```

`dotnet --list-sdks` returned no SDK lines. The source validator therefore reported bootstrapper compilation pending. It also reported Inno compilation pending because `ISCC.exe` is absent. The sibling-owned `wizard-banner.bmp` and `wizard-small.bmp` were not present in this worktree during the check; the validator warned and continued under the configured `VALIDATE_SCRIPTS_MANIFESTS_AND_FLAG` policy. No bootstrapper or Inno binary was claimed as built.

## Changed files

- `packaging/bootstrapper/AssetManifest.cs`
- `packaging/bootstrapper/BootstrapInstaller.cs`
- `packaging/bootstrapper/NirmalBootstrapper.csproj`
- `packaging/bootstrapper/OpticalPrismForm.cs`
- `packaging/bootstrapper/PreflightChecker.cs`
- `packaging/bootstrapper/Program.cs`
- `packaging/bootstrapper/model-assets.json`
- `packaging/bootstrapper/runtime-assets.json`
- `packaging/windows/nirmal.iss`
- `packaging/stage_offline_bundle.ps1`
- `packaging/generate_update_manifest.ps1`
- `packaging/stage_core_bundle.ps1`
- `packaging/validate_windows_assets.ps1`
- `packaging/README.md`
- `nirmal-core/tests/test_packaging_stage4.py`
- `docs/handoffs/s4-bootstrapper-iss.md`
