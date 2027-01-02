<#
.SYNOPSIS
Runs Nirmal Windows runtime bootstrap and Tauri packaging verification checks.

.DESCRIPTION
-BootstrapperOnly compiles the WPF preview, runs offline C# and screenshot tests, then validates the executable.
The default workflow coordinates:
1. Toolchain prerequisite audit (`packaging/check_windows_prereqs.ps1`)
2. Optional isolated Python 3.12 core bootstrap + smoke check (`scripts/setup_core.ps1`)
3. Clean Python core payload staging + validation + portable ZIP (`packaging/stage_core_bundle.ps1`)
4. Optional Studio frontend build and Tauri release binary/installer build check

Does not bundle CUDA through PyInstaller, download model weights, or claim an installer
exists unless `tauri build` actually produces `.exe` / `.msi` outputs that pass validation.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\build_windows_check.ps1 -BootstrapCore -RunSmoke -TauriMode binary-only

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\build_windows_check.ps1 -TauriMode installers
#>
[CmdletBinding()]
param(
    [switch]$BootstrapperOnly,
    [switch]$BootstrapCore,
    [string]$CoreVenvDir = '',
    [switch]$NoEditable,
    [switch]$RunSmoke,
    [switch]$CreateCoreZip,
    [ValidateSet('none', 'binary-only', 'installers')]
    [string]$TauriMode = 'binary-only',
    [string]$Bundles = 'nsis,msi',
    [switch]$AllowBundlerDownload,
    [string]$OutputDir = ''
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

if ($BootstrapperOnly) {
    $bootstrapper = Join-Path $PSScriptRoot 'bootstrapper'
    & "$bootstrapper\compile_bootstrapper.ps1" -SkipInno
    & "$bootstrapper\tests\run.ps1"
    & "$PSScriptRoot\validate_windows_assets.ps1" -Mode release -StagingDirectory "$bootstrapper\dist" -ExpectedExtensions '.exe'
    if ($LASTEXITCODE -ne 0) { throw "WPF build verification failed ($LASTEXITCODE)" }
    exit 0
}

$bundleList = @()
if ($TauriMode -eq 'installers') {
    foreach ($rawToken in ($Bundles -split ',')) {
        $token = $rawToken.Trim().ToLowerInvariant()
        if ([string]::IsNullOrWhiteSpace($token)) {
            continue
        }
        if (@('nsis', 'msi') -notcontains $token) {
            throw "Unsupported bundle target '$rawToken'. Choose only from: nsis, msi."
        }
        if ($bundleList -notcontains $token) {
            $bundleList += $token
        }
    }
    if ($bundleList.Count -eq 0) {
        throw 'No valid bundle targets specified. Choose from: nsis, msi.'
    }
}

$root = Split-Path -Parent $PSScriptRoot
$studioDir = Join-Path $root 'nirmal-studio'
$prereqScript = Join-Path $PSScriptRoot 'check_windows_prereqs.ps1'
$setupScript = Join-Path $root 'scripts\setup_core.ps1'
$stageScript = Join-Path $PSScriptRoot 'stage_core_bundle.ps1'
$validateScript = Join-Path $PSScriptRoot 'validate_windows_assets.ps1'

if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $outDir = Join-Path $PSScriptRoot 'out'
} elseif ([System.IO.Path]::IsPathRooted($OutputDir)) {
    $outDir = [System.IO.Path]::GetFullPath($OutputDir)
} else {
    $outDir = [System.IO.Path]::GetFullPath((Join-Path $root $OutputDir))
}

Write-Output '=== [1/4] Windows Prerequisite Audit ==='
& $prereqScript
if ($LASTEXITCODE -ne 0) {
    throw "Prerequisite audit failed (exit code $LASTEXITCODE)"
}

Write-Output ''
Write-Output '=== [2/4] Isolated Python 3.12 Core Bootstrap ==='
if ($BootstrapCore) {
    $setupArgs = @{}
    if (-not [string]::IsNullOrWhiteSpace($CoreVenvDir)) {
        $setupArgs['VenvDir'] = $CoreVenvDir
    }
    if ($NoEditable) {
        $setupArgs['NoEditable'] = $true
    }
    if ($RunSmoke) {
        $setupArgs['RunSmoke'] = $true
    }
    & $setupScript @setupArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Isolated core bootstrap failed (exit code $LASTEXITCODE)"
    }
} else {
    Write-Output 'Skipped (pass -BootstrapCore to create/verify isolated Python 3.12 core venv).'
}

Write-Output ''
Write-Output '=== [3/4] Clean Core Payload Staging & Asset Validation ==='
$stageArgs = @{ OutputDir = $outDir }
if ($CreateCoreZip) {
    $stageArgs['CreateZip'] = $true
}
& $stageScript @stageArgs
if ($LASTEXITCODE -ne 0) {
    throw "Core payload staging failed (exit code $LASTEXITCODE)"
}

Write-Output ''
Write-Output ("=== [4/4] Studio & Tauri Build Check (mode={0}) ===" -f $TauriMode)
if ($TauriMode -eq 'none') {
    Write-Output 'Skipped (TauriMode=none).'
    exit 0
}

$prereqs = (& $prereqScript -Json) | ConvertFrom-Json
if (-not $prereqs.build_tools_ready) {
    throw ("Cannot run Tauri build; missing prerequisites: {0}" -f ($prereqs.missing_build_tools -join ', '))
}
if ($TauriMode -eq 'installers' -and -not $prereqs.bundlers_ready -and -not $AllowBundlerDownload) {
    throw ("Bundlers are not preinstalled ({0}). Install NSIS/WiX locally or pass -AllowBundlerDownload to allow Tauri CLI to fetch them." -f ($prereqs.missing_bundlers -join ', '))
}

# Prefer global cargo-tauri if present; otherwise use local @tauri-apps/cli.
$useCargoTauri = [bool]$prereqs.cargo_tauri_global.found
$tauriCmd = $null
if ($useCargoTauri) {
    $tauriCmd = $prereqs.cargo_tauri_global.path
} else {
    $tauriCmd = $prereqs.tauri_cli_local.path
}

Push-Location -LiteralPath $studioDir
try {
    & npm run typecheck
    if ($LASTEXITCODE -ne 0) {
        throw "Studio typecheck failed (exit code $LASTEXITCODE)"
    }

    $tauriArgs = @('build', '--ci', '--no-sign')
    if ($TauriMode -eq 'binary-only') {
        $tauriArgs += '--no-bundle'
    } else {
        $tauriArgs += @(
            '--bundles', ($bundleList -join ','),
            '--config', 'src-tauri/tauri.windows.packaged.conf.json'
        )
    }

    Write-Output ("Running: {0} {1}" -f $tauriCmd, ($tauriArgs -join ' '))
    & $tauriCmd @tauriArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Tauri build failed (exit code $LASTEXITCODE)"
    }
}
finally {
    Pop-Location
}

if ($TauriMode -eq 'binary-only') {
    $releaseExe = Join-Path $studioDir 'src-tauri\target\release\nirmal-studio.exe'
    if (-not (Test-Path -LiteralPath $releaseExe -PathType Leaf)) {
        throw "Expected release executable was not produced: $releaseExe"
    }
    $exeInfo = Get-Item -LiteralPath $releaseExe
    Write-Output ("Verified release executable: {0} ({1} bytes)" -f $exeInfo.FullName, $exeInfo.Length)
    Write-Output 'Shell-only build: no installer or packaged resource bundle was produced; this executable does not verify first-run core bootstrap.'
} else {
    $bundleRoot = Join-Path $studioDir 'src-tauri\target\release\bundle'
    if (-not (Test-Path -LiteralPath $bundleRoot -PathType Container)) {
        throw "Tauri bundle output directory was not produced: $bundleRoot"
    }
    $expectedExts = @()
    foreach ($t in $bundleList) {
        if ($t -eq 'nsis' -and $expectedExts -notcontains '.exe') { $expectedExts += '.exe' }
        if ($t -eq 'msi' -and $expectedExts -notcontains '.msi') { $expectedExts += '.msi' }
    }
    $manifestPath = Join-Path $outDir 'tauri-installers.sha256'
    & $validateScript -Mode 'release' -StagingDirectory $bundleRoot -ExpectedExtensions $expectedExts -ManifestPath $manifestPath
    if ($LASTEXITCODE -ne 0) {
        throw "Tauri installer validation failed (exit code $LASTEXITCODE)"
    }
}
