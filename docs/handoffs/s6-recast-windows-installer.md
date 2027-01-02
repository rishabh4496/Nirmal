# Nirmal Studio Windows installer handoff

2027-01-02 · SA-INSTALLER-RECAST · `t3/build-recast-grade-wpf-windows-installer` · base `114609e`

## Scope and release status

The isolated checkout was clean at pickup. The earlier [Stage 4 packaging handoff](s4-bootstrapper-iss.md) records green Phase 0, 1 and 1.5 gates. Reviewed packaging, model registries, Tauri runtime paths and source validation before editing. The existing shared contracts stayed frozen. The ReCast bootstrapper and Windows packaging directories were inspected read-only. The WPF layout, motion, controls, status queue, process helper, picker and screenshot flow adapt that reference. Nirmal supplies the prism geometry, catalogs and install engine.

The signed release, Inno installation, patch and uninstall flows remain unverified. ISCC is absent. The tested Framework executable contains a deliberate preview stub and refuses a fresh install. The test suite exercises real WPF rendering, the host GPU probe, file integrity, a local HTTP handler with a resumable byte fixture and the PowerShell offline validator. No external models were downloaded, no Windows installation was performed and no inference result is claimed.

The installer uses the existing model and subtitle registries and Windows wheels from the core lockfile. Only pinned matches count toward adoption. A familiar filename with the wrong digest cannot bypass verification. Matching GPEN files are local imports. The mirror setting supports an HTTPS base URL or reverse proxy. Setup preserves existing Studio runtime settings and reports a mismatch. Finished checks cover shell prerequisites, local CUDA and Python imports, media tools and selected checkpoint pins. Feature-specific workers and media processing still need release testing. The six GB tier was exercised through deterministic inputs. The physical host has a 12 GB card.

## Commands and measured results

Working directory was `F:\T3-worktrees\Nirmal\t3-d488f0a9-52e40c52c4ef499d`. The preview compiler is `C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe`. The source validator checks for an SDK separately and prints its existing SDK warning even when the Framework build succeeds.

**Exit 0**

```powershell
nvidia-smi --query-gpu=name,memory.total,driver_version,driver_model.current --format=csv,noheader,nounits
```

```text
NVIDIA GeForce RTX 4070, 12282, 621.47, WDDM
```

**Exit 0**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\compile_bootstrapper.ps1 -SkipInno
```

```text
Compiled F:\T3-worktrees\Nirmal\t3-d488f0a9-52e40c52c4ef499d\packaging\bootstrapper\dist\NirmalBootstrapper.exe (354816 bytes)
```

**Exit 0**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\tests\run.ps1
```

```text
Compiled F:\T3-worktrees\Nirmal\t3-d488f0a9-52e40c52c4ef499d\packaging\bootstrapper\dist\test-b7796b45261e4e4b8ee496bfd66e6ba9\Bootstrapper.Tests.exe (370688 bytes)
PASS catalog, profiles, consent and path boundaries
Live probe: NVIDIA GeForce RTX 4070  ·  12.0 GB VRAM  ·  Pro Studio recommended | 621.47 | WDDM | WebView2 True
PASS SHA-256 adoption, renamed weights, damaged files, cancellation, UTF-8
PASS resumed 1800000 bytes at 5 MB/s with 170 ms pause in 536 ms
PASS archive extraction, patch state, traversal rejection and offline readiness
PASS portable cache and Auto offline selection
PASS WPF welcome, packs, terms, cache, mirror, install, taskbar, terminal, cancel, failure, retry, finished
PASS: 77 assertions
WARNING: Bootstrapper compile pending: no .NET SDK is installed (manifest/source validation passed).
WARNING: Inno compile pending: ISCC.exe is not installed (manifest/source validation passed).
Validated Stage 4 source packaging: 61 runtime assets, 27 model assets, 6 PNG/ICO icon checks
Validated offline bundle: 2 payload file(s), 2 pinned manifests, SHA256SUMS verified
Compiled F:\T3-worktrees\Nirmal\t3-d488f0a9-52e40c52c4ef499d\packaging\bootstrapper\dist\test-b7796b45261e4e4b8ee496bfd66e6ba9\NirmalBootstrapper.exe (354816 bytes)
PASS decoded 30 WPF screenshots at 100%, 150%, 200% and 760x480
```

The combined check also passed before the final five assertions were added. Output excerpt follows.

**Exit 0**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\build_windows_check.ps1 -BootstrapperOnly
```

```text
PASS: 72 assertions
PASS decoded 30 WPF screenshots at 100%, 150%, 200% and 760x480
Validated 1 file(s) in release mode under F:\T3-worktrees\Nirmal\t3-d488f0a9-52e40c52c4ef499d\packaging\bootstrapper\dist
```

**Exit 0**

```powershell
$files = @(Get-ChildItem -LiteralPath packaging\bootstrapper -Recurse -File -Filter *.ps1); foreach ($file in $files) { $tokens = $null; $errors = $null; [void][Management.Automation.Language.Parser]::ParseFile($file.FullName, [ref]$tokens, [ref]$errors); if ($errors.Count) { throw $errors[0] } }; Write-Output "Parsed $($files.Count) bootstrapper scripts with 0 errors"
```

```text
Parsed 3 bootstrapper scripts with 0 errors
```

**Exit 0**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\validate_windows_assets.ps1 -Mode release -StagingDirectory packaging\bootstrapper\dist -ExpectedExtensions .exe
```

```text
WARNING: Bootstrapper compile pending: no .NET SDK is installed (manifest/source validation passed).
WARNING: Inno compile pending: ISCC.exe is not installed (manifest/source validation passed).
Validated Stage 4 source packaging: 61 runtime assets, 27 model assets, 6 PNG/ICO icon checks
Validated 1 file(s) in release mode under F:\T3-worktrees\Nirmal\t3-d488f0a9-52e40c52c4ef499d\packaging\bootstrapper\dist
```

**Exit 0**

```powershell
F:\Nirmal\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q nirmal-core/tests/test_packaging_stage4.py
```

```text
........                                                                 [100%]
8 passed in 2.07s
```

**Full build prerequisite failure** — first diagnostic line.

**Exit 1**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\build.ps1
```

```text
ISCC.exe is required for a release. For UI verification run compile_bootstrapper.ps1 -SkipInno.
```

## Screenshot evidence

The full WPF demo export is in `C:\Users\rishr\AppData\Local\Temp\nirmal-setup-s6-52e40c52` on the test host. The renderer captures layout variants at 96, 144 and 192 DPI plus a 760 × 480 window. The demo deliberately simulates failure, retry and completion. These PNGs show the interface using demonstration values. The screenshots do not verify a working production installation.

**Exit 0**

```powershell
$shots = Join-Path $env:TEMP 'nirmal-setup-s6-52e40c52'; $exe = Resolve-Path packaging\bootstrapper\dist\NirmalBootstrapper.exe; $proc = Start-Process -FilePath $exe -ArgumentList ('"--ui-shots=' + $shots + '"') -WindowStyle Hidden -PassThru -Wait; Write-Output "shots=$shots exit=$($proc.ExitCode)"; Get-ChildItem -LiteralPath $shots | Format-Table Name,Length; if (Test-Path "$shots\error.txt") { Get-Content "$shots\error.txt" }; exit $proc.ExitCode
```

```text
shots=C:\Users\rishr\AppData\Local\Temp\nirmal-setup-s6-52e40c52 exit=0
```

**Exit 0**

```powershell
$images = @(Get-ChildItem -LiteralPath "$env:TEMP\nirmal-setup-s6-52e40c52" -Filter *.png -File); if ($images.Count -ne 30 -or @($images | Where-Object Length -lt 4096).Count) { throw "Invalid export" }; $images | Measure-Object -Property Length -Minimum -Sum | Select-Object Count,Minimum,Sum; Get-ChildItem -LiteralPath packaging\bootstrapper\dist | Select-Object Name,Length
```

```text
Count Minimum     Sum
----- -------     ---
   30  108784 8246145
```

**Exit 0**

```powershell
$shots = Join-Path $env:TEMP 'nirmal-setup-s6-52e40c52'; $previews = 'packaging\windows\art\previews'; [void][IO.Directory]::CreateDirectory((Join-Path $PWD $previews)); foreach ($name in @('01-welcome','02-options','03-options-extras','05-installing','10-finished')) { $file = Get-Item -LiteralPath "$shots\$name@100.png"; if ($file.Length -lt 4096) { throw "Missing preview $name" }; Copy-Item -LiteralPath $file.FullName -Destination $previews }; Get-ChildItem $previews | Select-Object Name,Length
```

```text
Name                      Length
----                      ------
01-welcome@100.png        266362
02-options@100.png        221029
03-options-extras@100.png 224268
05-installing@100.png     244309
10-finished@100.png       173874
```

- [packaging/windows/art/previews/01-welcome@100.png](../../packaging/windows/art/previews/01-welcome@100.png)
- [packaging/windows/art/previews/02-options@100.png](../../packaging/windows/art/previews/02-options@100.png)
- [packaging/windows/art/previews/03-options-extras@100.png](../../packaging/windows/art/previews/03-options-extras@100.png)
- [packaging/windows/art/previews/05-installing@100.png](../../packaging/windows/art/previews/05-installing@100.png)
- [packaging/windows/art/previews/10-finished@100.png](../../packaging/windows/art/previews/10-finished@100.png)

## Cleanup and changed files

The test runner removes its own temporary fixture tree. The only remaining build product in the worktree is the ignored preview executable. The following check produced no whitespace errors or changes under contracts, Studio or the core package.

**Exit 0**

```powershell
git -c core.safecrlf=false add -- packaging/windows/art/previews; git diff --cached --check; if ($LASTEXITCODE) { exit $LASTEXITCODE }; git diff --cached --name-only -- contracts nirmal-studio nirmal-core/nirmal; git check-ignore packaging/bootstrapper/dist/NirmalBootstrapper.exe; Get-ChildItem -LiteralPath packaging\bootstrapper\dist -Force | Format-Table Name,Length; Get-FileHash -LiteralPath packaging\bootstrapper\dist\NirmalBootstrapper.exe | Select-Object -ExpandProperty Hash
```

```text
packaging/bootstrapper/dist/NirmalBootstrapper.exe

Name                   Length
----                   ------
NirmalBootstrapper.exe 354816


7531FE73B7E623E84E925A866DC328E6F81027D5350C83DB84861EF6F370A821
```

`git diff --cached --name-only` returned the following 37 paths before this handoff was added. Exit 0.

```text
nirmal-core/tests/test_packaging_stage4.py
packaging/README.md
packaging/bootstrapper/AssetManifest.cs
packaging/bootstrapper/BootstrapInstaller.cs
packaging/bootstrapper/Bootstrapper.Core.cs
packaging/bootstrapper/LocalWeights.cs
packaging/bootstrapper/NirmalBootstrapper.csproj
packaging/bootstrapper/OpticalPrismForm.cs
packaging/bootstrapper/PreflightChecker.cs
packaging/bootstrapper/Program.cs
packaging/bootstrapper/Readiness.cs
packaging/bootstrapper/Transfer.cs
packaging/bootstrapper/build.ps1
packaging/bootstrapper/compile_bootstrapper.ps1
packaging/bootstrapper/model-assets.json
packaging/bootstrapper/preview.stub
packaging/bootstrapper/runtime-assets.json
packaging/bootstrapper/tests/Bootstrapper.Tests.cs
packaging/bootstrapper/tests/Bootstrapper.UiTests.cs
packaging/bootstrapper/tests/run.ps1
packaging/bootstrapper/ui/Options.cs
packaging/bootstrapper/ui/Preflight.cs
packaging/bootstrapper/ui/Rows.cs
packaging/bootstrapper/ui/Runner.cs
packaging/bootstrapper/ui/SetupWindow.cs
packaging/bootstrapper/ui/SetupWindow.xaml
packaging/bootstrapper/ui/Theme.xaml
packaging/bootstrapper/ui/UiDemo.cs
packaging/bootstrapper/ui/Visuals.cs
packaging/bootstrapper/ui/app.manifest
packaging/build_windows_check.ps1
packaging/windows/art/previews/01-welcome@100.png
packaging/windows/art/previews/02-options@100.png
packaging/windows/art/previews/03-options-extras@100.png
packaging/windows/art/previews/05-installing@100.png
packaging/windows/art/previews/10-finished@100.png
packaging/windows/nirmal.iss
```

The final changed file is `docs/handoffs/s6-recast-windows-installer.md`.
