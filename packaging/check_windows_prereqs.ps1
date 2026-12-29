<#
.SYNOPSIS
Audits Windows build, runtime, and installer prerequisites for Nirmal Studio and Nirmal Core.

.DESCRIPTION
Read-only probe that reports exact installed versions and missing prerequisites.
Does not install tools, download model weights, or print secret values.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\check_windows_prereqs.ps1

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\check_windows_prereqs.ps1 -Json
#>
[CmdletBinding()]
param(
    [switch]$Json,
    [switch]$RequireBuildTools,
    [switch]$RequireBundlers
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$studioDir = Join-Path $root 'nirmal-studio'

function Get-FirstLine {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )
    $prevPref = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $out = & $FilePath @Arguments 2>&1
        if ($LASTEXITCODE -ne 0) {
            return $null
        }
        $lines = @($out | ForEach-Object { $_.ToString().Trim() } | Where-Object { $_ -ne '' })
        if ($lines.Count -eq 0) {
            return ''
        }
        return $lines[0]
    }
    catch {
        return $null
    }
    finally {
        $ErrorActionPreference = $prevPref
    }
}

function Find-FirstPath {
    param(
        [string[]]$CommandNames = @(),
        [string[]]$CandidatePaths = @()
    )
    foreach ($name in $CommandNames) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($null -ne $cmd -and -not [string]::IsNullOrWhiteSpace($cmd.Source)) {
            return $cmd.Source
        }
    }
    foreach ($path in $CandidatePaths) {
        if (-not [string]::IsNullOrWhiteSpace($path) -and (Test-Path -LiteralPath $path -PathType Leaf)) {
            return $path
        }
    }
    return $null
}

# Python 3.12 (required by core_runtime.rs and nirmal-core/pyproject.toml)
$pyLauncher = Get-Command py -ErrorAction SilentlyContinue
$python312Version = $null
$python312Path = $null
if ($null -ne $pyLauncher) {
    $ver = Get-FirstLine -FilePath $pyLauncher.Source -Arguments @('-3.12', '-c', 'import sys; print(sys.version.split()[0])')
    if (-not [string]::IsNullOrWhiteSpace($ver) -and $ver -match '^3\.12\.\d+$') {
        $python312Version = $ver
        $python312Path = Get-FirstLine -FilePath $pyLauncher.Source -Arguments @('-3.12', '-c', 'import sys; print(sys.executable)')
    }
}

# uv
$uvPath = Find-FirstPath -CommandNames @('uv')
$uvVersion = if ($uvPath) { Get-FirstLine -FilePath $uvPath -Arguments @('--version') } else { $null }

# Node & npm
$nodePath = Find-FirstPath -CommandNames @('node')
$nodeVersion = if ($nodePath) { Get-FirstLine -FilePath $nodePath -Arguments @('--version') } else { $null }
$npmPath = Find-FirstPath -CommandNames @('npm')
$npmVersion = if ($npmPath) { Get-FirstLine -FilePath $npmPath -Arguments @('--version') } else { $null }

# Rust & Cargo
$rustcPath = Find-FirstPath -CommandNames @('rustc')
$rustcVersion = if ($rustcPath) { Get-FirstLine -FilePath $rustcPath -Arguments @('--version') } else { $null }
$cargoPath = Find-FirstPath -CommandNames @('cargo')
$cargoVersion = if ($cargoPath) { Get-FirstLine -FilePath $cargoPath -Arguments @('--version') } else { $null }

# Tauri CLI: global cargo-tauri vs local @tauri-apps/cli
$cargoTauriPath = Find-FirstPath -CommandNames @('cargo-tauri')
$cargoTauriVersion = if ($cargoTauriPath) { Get-FirstLine -FilePath $cargoTauriPath -Arguments @('--version') } else { $null }

$localTauriCmd = Join-Path $studioDir 'node_modules\.bin\tauri.cmd'
$localTauriVersion = $null
if (Test-Path -LiteralPath $localTauriCmd -PathType Leaf) {
    $localTauriVersion = Get-FirstLine -FilePath $localTauriCmd -Arguments @('--version')
}

# Visual Studio Build Tools (MSVC)
$msvcInstallations = @()
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
    $prevPref = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $vsOut = & $vswhere -products * -all -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property displayName 2>$null
        if ($LASTEXITCODE -ne 0) {
            $vsOut = & $vswhere -products * -all -property displayName 2>$null
        }
        if ($LASTEXITCODE -eq 0 -and $null -ne $vsOut) {
            $msvcInstallations = @($vsOut | Where-Object { $null -ne $_ } | ForEach-Object { $_.ToString().Trim() } | Where-Object { $_ -ne '' })
        }
    }
    finally {
        $ErrorActionPreference = $prevPref
    }
}

# WebView2 runtime
$webview2Version = $null
$wv2Keys = @(
    'HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}',
    'HKLM:\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}',
    'HKCU:\Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}'
)
foreach ($key in $wv2Keys) {
    if (Test-Path -LiteralPath $key) {
        $prop = Get-ItemProperty -LiteralPath $key -Name pv -ErrorAction SilentlyContinue
        if ($null -ne $prop -and -not [string]::IsNullOrWhiteSpace($prop.pv)) {
            $webview2Version = $prop.pv
            break
        }
    }
}

# NSIS bundler
$nsisPath = Find-FirstPath -CommandNames @('makensis') -CandidatePaths @(
    (Join-Path $env:LOCALAPPDATA 'tauri\NSIS\makensis.exe'),
    "${env:ProgramFiles(x86)}\NSIS\makensis.exe",
    "$env:ProgramFiles\NSIS\makensis.exe"
)

# WiX bundler (v3/v4/v5)
$wixPath = Find-FirstPath -CommandNames @('candle', 'wix') -CandidatePaths @(
    (Join-Path $env:USERPROFILE '.dotnet\tools\wix.exe'),
    "$env:ProgramFiles\WiX Toolset v5.0\bin\wix.exe",
    "$env:ProgramFiles\WiX Toolset v4.0\bin\wix.exe",
    "${env:ProgramFiles(x86)}\WiX Toolset v5.0\bin\wix.exe",
    "${env:ProgramFiles(x86)}\WiX Toolset v4.0\bin\wix.exe",
    (Join-Path $env:LOCALAPPDATA 'tauri\WixTools314\candle.exe'),
    (Join-Path $env:LOCALAPPDATA 'tauri\WixTools311\candle.exe'),
    "${env:ProgramFiles(x86)}\WiX Toolset v3.14\bin\candle.exe",
    "${env:ProgramFiles(x86)}\WiX Toolset v3.11\bin\candle.exe"
)

# signtool.exe (Windows SDK)
$signtoolPath = Find-FirstPath -CommandNames @('signtool')
if ($null -eq $signtoolPath) {
    $kitsBin = "${env:ProgramFiles(x86)}\Windows Kits\10\bin"
    if (Test-Path -LiteralPath $kitsBin -PathType Container) {
        $foundSignTool = Get-ChildItem -LiteralPath $kitsBin -Recurse -Filter 'signtool.exe' -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match '\\x64\\signtool\.exe$' } |
            Sort-Object -Property FullName -Descending |
            Select-Object -First 1
        if ($null -ne $foundSignTool) {
            $signtoolPath = $foundSignTool.FullName
        }
    }
}

# Signing configuration presence ONLY (never read or display secret values)
$signingConfigured = (-not [string]::IsNullOrWhiteSpace($env:WINDOWS_CERTIFICATE_THUMBPRINT)) -or
    (-not [string]::IsNullOrWhiteSpace($env:TAURI_SIGNING_PRIVATE_KEY))

# Optional media tools
$ffmpegPath = Find-FirstPath -CommandNames @('ffmpeg')
$ffprobePath = Find-FirstPath -CommandNames @('ffprobe')

# Existing local studio deps and isolated venvs
$studioNodeModules = Test-Path -LiteralPath (Join-Path $studioDir 'node_modules') -PathType Container
$rootVenvPython = Join-Path $root '.venv\Scripts\python.exe'
$coreVenvPython = Join-Path $root 'nirmal-core\.venv\Scripts\python.exe'

$buildToolsReady = ($null -ne $python312Version) -and ($null -ne $nodeVersion) -and ($null -ne $npmVersion) -and
    ($null -ne $rustcVersion) -and ($null -ne $cargoVersion) -and ($msvcInstallations.Count -gt 0) -and
    ($null -ne $webview2Version) -and (($null -ne $cargoTauriVersion) -or ($null -ne $localTauriVersion))
$bundlersReady = ($null -ne $nsisPath) -and ($null -ne $wixPath)

$missingBuildTools = @()
if ($null -eq $python312Version) { $missingBuildTools += 'Python 3.12 (py -3.12)' }
if ($null -eq $nodeVersion) { $missingBuildTools += 'Node.js' }
if ($null -eq $npmVersion) { $missingBuildTools += 'npm' }
if ($null -eq $rustcVersion) { $missingBuildTools += 'rustc' }
if ($null -eq $cargoVersion) { $missingBuildTools += 'cargo' }
if ($msvcInstallations.Count -eq 0) { $missingBuildTools += 'Visual Studio C++ Build Tools' }
if ($null -eq $webview2Version) { $missingBuildTools += 'Microsoft Edge WebView2 Runtime' }
if ($null -eq $cargoTauriVersion -and $null -eq $localTauriVersion) { $missingBuildTools += 'Tauri CLI (cargo-tauri or nirmal-studio npm ci)' }

$missingBundlers = @()
if ($null -eq $nsisPath) { $missingBundlers += 'NSIS (makensis.exe)' }
if ($null -eq $wixPath) { $missingBundlers += 'WiX Toolset (candle.exe / wix.exe)' }

$report = [ordered]@{
    powershell_version = $PSVersionTable.PSVersion.ToString()
    python_312 = [ordered]@{ found = ($null -ne $python312Version); version = $python312Version; path = $python312Path }
    uv = [ordered]@{ found = ($null -ne $uvPath); version = $uvVersion; path = $uvPath }
    node = [ordered]@{ found = ($null -ne $nodePath); version = $nodeVersion; path = $nodePath }
    npm = [ordered]@{ found = ($null -ne $npmPath); version = $npmVersion; path = $npmPath }
    rustc = [ordered]@{ found = ($null -ne $rustcPath); version = $rustcVersion; path = $rustcPath }
    cargo = [ordered]@{ found = ($null -ne $cargoPath); version = $cargoVersion; path = $cargoPath }
    cargo_tauri_global = [ordered]@{ found = ($null -ne $cargoTauriPath); version = $cargoTauriVersion; path = $cargoTauriPath }
    tauri_cli_local = [ordered]@{ found = ($null -ne $localTauriVersion); version = $localTauriVersion; path = $(if ($localTauriVersion) { $localTauriCmd } else { $null }) }
    msvc_build_tools = [ordered]@{ found = ($msvcInstallations.Count -gt 0); installations = $msvcInstallations }
    webview2 = [ordered]@{ found = ($null -ne $webview2Version); version = $webview2Version }
    nsis = [ordered]@{ found = ($null -ne $nsisPath); path = $nsisPath }
    wix = [ordered]@{ found = ($null -ne $wixPath); path = $wixPath }
    signtool = [ordered]@{ found = ($null -ne $signtoolPath); path = $signtoolPath }
    signing_env_configured = $signingConfigured
    ffmpeg = [ordered]@{ found = ($null -ne $ffmpegPath); path = $ffmpegPath }
    ffprobe = [ordered]@{ found = ($null -ne $ffprobePath); path = $ffprobePath }
    studio_node_modules_present = $studioNodeModules
    root_venv_present = (Test-Path -LiteralPath $rootVenvPython -PathType Leaf)
    core_venv_present = (Test-Path -LiteralPath $coreVenvPython -PathType Leaf)
    build_tools_ready = $buildToolsReady
    bundlers_ready = $bundlersReady
    missing_build_tools = $missingBuildTools
    missing_bundlers = $missingBundlers
}

if ($Json) {
    Write-Output ($report | ConvertTo-Json -Depth 5)
} else {
    Write-Output 'Nirmal Windows packaging prerequisite audit'
    Write-Output '-------------------------------------------'
    Write-Output ("PowerShell          : {0}" -f $report.powershell_version)
    Write-Output ("Python 3.12         : {0}" -f $(if ($python312Version) { "$python312Version ($python312Path)" } else { 'MISSING' }))
    Write-Output ("uv                  : {0}" -f $(if ($uvVersion) { "$uvVersion ($uvPath)" } else { 'NOT FOUND (optional; pip fallback available)' }))
    Write-Output ("Node.js             : {0}" -f $(if ($nodeVersion) { "$nodeVersion ($nodePath)" } else { 'MISSING' }))
    Write-Output ("npm                 : {0}" -f $(if ($npmVersion) { "$npmVersion ($npmPath)" } else { 'MISSING' }))
    Write-Output ("rustc               : {0}" -f $(if ($rustcVersion) { "$rustcVersion" } else { 'MISSING' }))
    Write-Output ("cargo               : {0}" -f $(if ($cargoVersion) { "$cargoVersion" } else { 'MISSING' }))
    Write-Output ("cargo-tauri (global): {0}" -f $(if ($cargoTauriVersion) { "$cargoTauriVersion ($cargoTauriPath)" } else { 'NOT INSTALLED' }))
    Write-Output ("tauri CLI (local)   : {0}" -f $(if ($localTauriVersion) { "$localTauriVersion ($localTauriCmd)" } else { 'NOT INSTALLED (run npm ci in nirmal-studio)' }))
    Write-Output ("MSVC Build Tools    : {0}" -f $(if ($msvcInstallations.Count -gt 0) { $msvcInstallations -join '; ' } else { 'MISSING' }))
    Write-Output ("WebView2 Runtime    : {0}" -f $(if ($webview2Version) { $webview2Version } else { 'MISSING' }))
    Write-Output ("NSIS (makensis)     : {0}" -f $(if ($nsisPath) { $nsisPath } else { 'NOT PREINSTALLED' }))
    Write-Output ("WiX (candle/wix)    : {0}" -f $(if ($wixPath) { $wixPath } else { 'NOT PREINSTALLED' }))
    Write-Output ("signtool.exe (x64)  : {0}" -f $(if ($signtoolPath) { $signtoolPath } else { 'NOT FOUND' }))
    Write-Output ("Signing env set     : {0}" -f $(if ($signingConfigured) { 'YES (values redacted)' } else { 'NO' }))
    Write-Output ("ffmpeg / ffprobe    : ffmpeg={0}, ffprobe={1}" -f $(if ($ffmpegPath) { 'found' } else { 'missing' }), $(if ($ffprobePath) { 'found' } else { 'missing' }))
    Write-Output ("Studio node_modules : {0}" -f $studioNodeModules)
    Write-Output ("Isolated .venv      : root={0}, nirmal-core={1}" -f $report.root_venv_present, $report.core_venv_present)
    Write-Output ''
    Write-Output ("Build tools ready   : {0}" -f $buildToolsReady)
    if ($missingBuildTools.Count -gt 0) {
        Write-Output ("  Missing           : {0}" -f ($missingBuildTools -join ', '))
    }
    Write-Output ("Bundlers preinstall : {0}" -f $bundlersReady)
    if ($missingBundlers.Count -gt 0) {
        Write-Output ("  Missing           : {0}" -f ($missingBundlers -join ', '))
    }
}

if ($RequireBuildTools -and -not $buildToolsReady) {
    exit 1
}
if ($RequireBundlers -and -not $bundlersReady) {
    exit 1
}
exit 0
