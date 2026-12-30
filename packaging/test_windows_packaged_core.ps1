<#
.SYNOPSIS
Validates the Windows Tauri resource mapping and exercises the staged first-run core bootstrap.

.DESCRIPTION
Stages only the allowlisted core source, checks its manifest and locked dependency hash,
bootstraps a non-editable Python 3.12 environment with uv from a write-denied staged core,
runs the core smoke check, revalidates the original manifest, and verifies the completed
environment. Temporary output stays under packaging/out and is removed after a successful run.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$stageScript = Join-Path $PSScriptRoot 'stage_core_bundle.ps1'
$validateScript = Join-Path $PSScriptRoot 'validate_windows_assets.ps1'
$buildCheckPath = Join-Path $PSScriptRoot 'build_windows_check.ps1'
$windowsConfigPath = Join-Path $root 'nirmal-studio\src-tauri\tauri.windows.conf.json'
$packagedConfigPath = Join-Path $root 'nirmal-studio\src-tauri\tauri.windows.packaged.conf.json'
$packagePath = Join-Path $root 'nirmal-studio\package.json'
$outRoot = Join-Path $PSScriptRoot 'out'
$workDir = Join-Path $outRoot ('packaged-core-validation-' + [guid]::NewGuid().ToString('N'))
$successful = $false
$readOnlyCoreDir = $null
$coreAclRestricted = $false

function Set-CoreStageReadOnly {
    param([Parameter(Mandatory = $true)][string]$CoreDirectory)

    $icacls = Get-Command icacls.exe -ErrorAction Stop
    $userSid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $grant = '*{0}:(OI)(CI)(RX)' -f $userSid
    & $icacls.Source $CoreDirectory '/inheritance:r' '/grant:r' $grant '/Q' *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "Could not make the staged core read-only with icacls (exit code $LASTEXITCODE)."
    }

    $probeFile = Get-ChildItem -LiteralPath $CoreDirectory -File -Force -Recurse | Select-Object -First 1
    if ($null -eq $probeFile) {
        throw 'The staged core has no file for the read-only ACL probe.'
    }
    $writeWasBlocked = $false
    $stream = $null
    try {
        $stream = [System.IO.File]::Open($probeFile.FullName, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Write, [System.IO.FileShare]::Read)
    }
    catch {
        $writeWasBlocked = $true
    }
    finally {
        if ($null -ne $stream) { $stream.Dispose() }
    }
    if (-not $writeWasBlocked) {
        throw 'The staged core ACL still permits opening source files for writing.'
    }
}

function Reset-CoreStageAcl {
    param([Parameter(Mandatory = $true)][string]$CoreDirectory)

    if (-not (Test-Path -LiteralPath $CoreDirectory -PathType Container)) {
        return
    }
    $icacls = Get-Command icacls.exe -ErrorAction Stop
    & $icacls.Source $CoreDirectory '/reset' '/T' '/C' '/Q' *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "Could not restore staged core ACLs with icacls (exit code $LASTEXITCODE)."
    }
}

try {
    New-Item -ItemType Directory -Path $workDir -Force | Out-Null
    $stageOutput = Join-Path $workDir 'stage-output'
    $venvDir = Join-Path $workDir 'runtime-venv'
    $buildDir = Join-Path $workDir 'runtime-build'

    $windowsConfig = Get-Content -LiteralPath $windowsConfigPath -Raw | ConvertFrom-Json
    $ordinaryResources = $windowsConfig.bundle.PSObject.Properties['resources']
    if ($null -ne $ordinaryResources -and $null -ne $ordinaryResources.Value) {
        throw 'Ordinary Windows Cargo and Tauri development config must not require a staged core directory.'
    }
    $packagedConfig = Get-Content -LiteralPath $packagedConfigPath -Raw | ConvertFrom-Json
    $resources = $packagedConfig.bundle.resources
    $resourceSource = '../../packaging/out/nirmal-core-stage/'
    $resourceProperty = $resources.PSObject.Properties[$resourceSource]
    if ($null -eq $resourceProperty -or $resourceProperty.Value -ne 'nirmal-core-runtime/') {
        throw 'Installer-only Tauri config must map the staged core payload to nirmal-core-runtime/. '
    }
    if ($windowsConfig.build.beforeBuildCommand -ne 'npm run build:windows') {
        throw 'Windows Tauri builds must stage core resources through npm run build:windows.'
    }
    $package = Get-Content -LiteralPath $packagePath -Raw | ConvertFrom-Json
    if ($package.scripts.'build:windows' -notmatch 'stage_core_bundle\.ps1') {
        throw 'The Windows build script does not invoke the allowlisted core stager.'
    }
    $buildCheck = [System.IO.File]::ReadAllText($buildCheckPath)
    if ($buildCheck -notmatch "'--config'\s*,\s*'src-tauri/tauri.windows.packaged.conf.json'") {
        throw 'Installer builds must explicitly load the packaged resource overlay.'
    }

    & $stageScript -OutputDir $stageOutput
    if ($LASTEXITCODE -ne 0) {
        throw "Core payload staging failed (exit code $LASTEXITCODE)."
    }
    $stageDir = Join-Path $stageOutput 'nirmal-core-stage'
    & $validateScript -Mode core-stage -StagingDirectory $stageDir
    if ($LASTEXITCODE -ne 0) {
        throw "Core payload validation failed (exit code $LASTEXITCODE)."
    }

    $stageManifest = Get-Content -LiteralPath (Join-Path $stageDir 'stage-manifest.json') -Raw | ConvertFrom-Json
    if ($stageManifest.weights_bundled -ne $false -or $stageManifest.python_runtime_bundled -ne $false) {
        throw 'The staged payload makes an invalid weights or Python-runtime bundling claim.'
    }
    # Cross-check the PowerShell-staged payload hash against an independent Python
    # UTF-8 ordinal sort matching nirmal-studio/src-tauri/src/core_runtime.rs.
    $pyExe = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pyExe -PathType Leaf)) {
        $pyCmd = Get-Command python -ErrorAction SilentlyContinue
        if ($null -ne $pyCmd) { $pyExe = $pyCmd.Source }
    }
    if (Test-Path -LiteralPath $pyExe -PathType Leaf) {
        $parityScript = "import hashlib, json, pathlib, sys; root=pathlib.Path(sys.argv[1]); m=json.loads((root/'stage-manifest.json').read_text(encoding='utf-8-sig')); core=root/'nirmal-core'; files=[p for p in core.rglob('*') if p.is_file()] + [root/'scripts'/'setup_core.ps1']; entries=sorted((p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()) for p in files); payload=('\n'.join(f'{digest}  {rel}' for rel, digest in entries) + '\n').encode('utf-8'); actual=hashlib.sha256(payload).hexdigest(); expected=m['core_payload_sha256'].lower(); assert actual==expected, f'Rust/Python ordinal hash mismatch: expected={expected} actual={actual}'"
        & $pyExe -c $parityScript $stageDir
        if ($LASTEXITCODE -ne 0) {
            throw "Cross-language ordinal SHA-256 parity check failed (exit code $LASTEXITCODE)."
        }
    }
    $readOnlyCoreDir = Join-Path $stageDir 'nirmal-core'
    $stageManifestHashBefore = (Get-FileHash -LiteralPath (Join-Path $stageDir 'stage-manifest.json') -Algorithm SHA256).Hash
    $payloadHashBefore = $stageManifest.core_payload_sha256
    $coreAclRestricted = $true
    Set-CoreStageReadOnly -CoreDirectory $readOnlyCoreDir

    $stagedSetup = Join-Path $stageDir 'scripts\setup_core.ps1'
    & $stagedSetup -Installer uv -NoEditable -VenvDir $venvDir -BuildDir $buildDir -RunSmoke
    if ($LASTEXITCODE -ne 0) {
        throw "First-run staged core bootstrap/smoke failed (exit code $LASTEXITCODE)."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $buildDir 'nirmal-core\pyproject.toml') -PathType Leaf)) {
        throw 'The staged setup did not create the private runtime build copy.'
    }
    $payloadArtifacts = @(Get-ChildItem -LiteralPath $readOnlyCoreDir -Force -Recurse | Where-Object {
        $_.Name -match '(?i)(?:\.egg-info$|^build$)'
    })
    if ($payloadArtifacts.Count -gt 0) {
        throw "The read-only staged payload contains build artifacts after bootstrap: $($payloadArtifacts[0].FullName)"
    }
    $stageManifestHashAfter = (Get-FileHash -LiteralPath (Join-Path $stageDir 'stage-manifest.json') -Algorithm SHA256).Hash
    if (-not [string]::Equals($stageManifestHashBefore, $stageManifestHashAfter, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'The staged core manifest changed during bootstrap.'
    }
    & $validateScript -Mode core-stage -StagingDirectory $stageDir
    if ($LASTEXITCODE -ne 0) {
        throw 'The staged core payload SHA-256 no longer matches its original manifest after bootstrap.'
    }
    $manifestAfterBootstrap = Get-Content -LiteralPath (Join-Path $stageDir 'stage-manifest.json') -Raw | ConvertFrom-Json
    if (-not [string]::Equals($payloadHashBefore, $manifestAfterBootstrap.core_payload_sha256, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'The staged core payload SHA-256 changed during bootstrap.'
    }
    & $stagedSetup -Installer uv -NoEditable -VenvDir $venvDir -BuildDir $buildDir -VerifyOnly
    if ($LASTEXITCODE -ne 0) {
        throw "Staged core runtime verification failed (exit code $LASTEXITCODE)."
    }

    # Simulate a prior interrupted venv creation that left a broken python.exe.
    # The packaged launcher passes -RepairBrokenVenv on the next launch.
    $retryVenv = Join-Path $workDir 'retry\.venv'
    New-Item -ItemType Directory -Path (Join-Path $retryVenv 'Scripts') -Force | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $retryVenv 'Scripts\python.exe'), 'partial venv')
    & $stagedSetup -Installer uv -NoEditable -VenvDir $retryVenv -BuildDir (Join-Path $workDir 'retry-build') -RepairBrokenVenv
    if ($LASTEXITCODE -ne 0) {
        throw "Partial venv recovery failed (exit code $LASTEXITCODE)."
    }
    & $stagedSetup -Installer uv -NoEditable -VenvDir $retryVenv -BuildDir (Join-Path $workDir 'retry-build') -VerifyOnly
    if ($LASTEXITCODE -ne 0) {
        throw "Recovered core runtime verification failed (exit code $LASTEXITCODE)."
    }

    # The packaged launcher explicitly requests uv. Confirm the setup script fails
    # before creating a venv if uv is absent, instead of taking the unpinned pip path.
    $savedPath = $env:PATH
    $env:PATH = $workDir
    $blockedVenv = Join-Path $workDir 'must-not-be-created'
    $uvFailure = $null
    try {
        & $stagedSetup -Installer uv -NoEditable -VenvDir $blockedVenv -BuildDir (Join-Path $workDir 'blocked-build') *> $null
    }
    catch {
        $uvFailure = $_.Exception.Message
    }
    finally {
        $env:PATH = $savedPath
    }
    if ($null -eq $uvFailure -or $uvFailure -notmatch "'uv' was not found in PATH") {
        throw 'The staged setup did not fail clearly when uv was unavailable.'
    }
    if (Test-Path -LiteralPath $blockedVenv) {
        throw 'The staged setup created a Python environment without uv.'
    }

    Write-Output 'PASS: Windows Tauri config maps the staged payload into nirmal-core-runtime/.'
    Write-Output 'PASS: ordinary Windows config has no resource dependency on packaging/out/nirmal-core-stage/.'
    Write-Output 'PASS: source-only stage passed the asset validator and lock/payload digest checks.'
    Write-Output 'PASS: staged uv --locked bootstrap, core smoke, and VerifyOnly checks completed.'
    Write-Output 'PASS: bootstrap succeeds with a write-denied staged core; payload and manifest hashes remain valid.'
    Write-Output 'PASS: a partial venv/python.exe is removed and rebuilt on the next bootstrap attempt.'
    Write-Output 'PASS: missing uv fails before environment creation; pip fallback is not used.'
    $successful = $true
}
finally {
    if ($coreAclRestricted -and $null -ne $readOnlyCoreDir) {
        Reset-CoreStageAcl -CoreDirectory $readOnlyCoreDir
    }
    if ($successful -and (Test-Path -LiteralPath $workDir -PathType Container)) {
        $fullOutRoot = [System.IO.Path]::GetFullPath($outRoot).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
        $fullWorkDir = [System.IO.Path]::GetFullPath($workDir)
        if (-not $fullWorkDir.StartsWith($fullOutRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw 'Refusing to remove validation output outside packaging/out.'
        }
        $workItem = Get-Item -LiteralPath $fullWorkDir -Force
        if (($workItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw 'Refusing to remove validation output through a reparse point.'
        }
        Remove-Item -LiteralPath $fullWorkDir -Recurse -Force
    }
    elseif (-not $successful) {
        Write-Warning "Validation output was preserved for diagnosis: $workDir"
    }
}
