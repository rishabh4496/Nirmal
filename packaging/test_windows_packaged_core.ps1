<#
.SYNOPSIS
Validates the Windows Tauri resource mapping and exercises the staged first-run core bootstrap.

.DESCRIPTION
Stages only the allowlisted core source, checks its manifest and locked dependency hash,
bootstraps a non-editable Python 3.12 environment with uv, runs the core smoke check, and
verifies the completed environment without changing it. Temporary output stays under
packaging/out and is removed after a successful run.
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

try {
    New-Item -ItemType Directory -Path $workDir -Force | Out-Null
    $stageOutput = Join-Path $workDir 'stage-output'
    $venvDir = Join-Path $workDir 'runtime-venv'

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
    $stagedSetup = Join-Path $stageDir 'scripts\setup_core.ps1'
    & $stagedSetup -Installer uv -NoEditable -VenvDir $venvDir -RunSmoke
    if ($LASTEXITCODE -ne 0) {
        throw "First-run staged core bootstrap/smoke failed (exit code $LASTEXITCODE)."
    }
    & $stagedSetup -Installer uv -NoEditable -VenvDir $venvDir -VerifyOnly
    if ($LASTEXITCODE -ne 0) {
        throw "Staged core runtime verification failed (exit code $LASTEXITCODE)."
    }

    # Simulate a prior interrupted venv creation that left a broken python.exe.
    # The packaged launcher passes -RepairBrokenVenv on the next launch.
    $retryVenv = Join-Path $workDir 'retry\.venv'
    New-Item -ItemType Directory -Path (Join-Path $retryVenv 'Scripts') -Force | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $retryVenv 'Scripts\python.exe'), 'partial venv')
    & $stagedSetup -Installer uv -NoEditable -VenvDir $retryVenv -RepairBrokenVenv
    if ($LASTEXITCODE -ne 0) {
        throw "Partial venv recovery failed (exit code $LASTEXITCODE)."
    }
    & $stagedSetup -Installer uv -NoEditable -VenvDir $retryVenv -VerifyOnly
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
        & $stagedSetup -Installer uv -NoEditable -VenvDir $blockedVenv *> $null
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
    Write-Output 'PASS: a partial venv/python.exe is removed and rebuilt on the next bootstrap attempt.'
    Write-Output 'PASS: missing uv fails before environment creation; pip fallback is not used.'
    $successful = $true
}
finally {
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
