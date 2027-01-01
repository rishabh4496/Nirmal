<#
.SYNOPSIS
Creates or validates the isolated Python 3.12 environment for the Nirmal core API service.

.DESCRIPTION
Bootstraps only the Stage 1 loopback HTTP/WebSocket core dependencies (no AI stack,
no CUDA wheels, no PyInstaller bundling, and no model weight downloads).
Non-editable installs are built from a writable copy under the private runtime build directory.

By default this creates `<repo>\.venv` (one of the candidates checked by
`nirmal-studio/src-tauri/src/core_runtime.rs`). Pass `-VenvDir` to target another
isolated directory such as `nirmal-core\.venv` or a temporary verification path.
Pass `-BuildDir` to place the writable non-editable install copy elsewhere under the private runtime root.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\setup_core.ps1

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\setup_core.ps1 -Installer uv -WithTest -RunSmoke

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\setup_core.ps1 -VenvDir nirmal-core\.venv -NoEditable -VerifyOnly
#>
[CmdletBinding()]
param(
    [string]$VenvDir = '',

    [string]$BuildDir = '',

    [ValidateSet('auto', 'uv', 'pip')]
    [string]$Installer = 'auto',

    [switch]$WithTest,

    [switch]$NoEditable,

    [switch]$VerifyOnly,

    [switch]$RunSmoke,

    [switch]$RepairBrokenVenv
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$coreDir = Join-Path $root 'nirmal-core'
if (-not (Test-Path -LiteralPath (Join-Path $coreDir 'pyproject.toml') -PathType Leaf)) {
    throw "nirmal-core/pyproject.toml was not found under '$root'."
}

if ([string]::IsNullOrWhiteSpace($VenvDir)) {
    $venvPath = [System.IO.Path]::GetFullPath((Join-Path $root '.venv'))
} elseif ([System.IO.Path]::IsPathRooted($VenvDir)) {
    $venvPath = [System.IO.Path]::GetFullPath($VenvDir)
} else {
    $venvPath = [System.IO.Path]::GetFullPath((Join-Path $root $VenvDir))
}

if ([string]::IsNullOrWhiteSpace($BuildDir)) {
    $buildPath = [System.IO.Path]::GetFullPath((Join-Path $venvPath 'build'))
} elseif ([System.IO.Path]::IsPathRooted($BuildDir)) {
    $buildPath = [System.IO.Path]::GetFullPath($BuildDir)
} else {
    $buildPath = [System.IO.Path]::GetFullPath((Join-Path $root $BuildDir))
}

$python = Join-Path $venvPath 'Scripts\python.exe'
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$useUv = $false
if ($Installer -eq 'uv') {
    if ($null -eq $uvCmd) {
        throw "Requested -Installer uv, but 'uv' was not found in PATH."
    }
    $useUv = $true
} elseif ($Installer -eq 'auto') {
    $lockFile = Join-Path $coreDir 'uv.lock'
    $useUv = ($null -ne $uvCmd) -and (Test-Path -LiteralPath $lockFile -PathType Leaf)
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,
        [Parameter(Mandatory = $true)]
        [string]$FailureMessage
    )
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit code $LASTEXITCODE)"
    }
}

function Test-Python312 {
    param([Parameter(Mandatory = $true)][string]$ExePath)
    if (-not (Test-Path -LiteralPath $ExePath -PathType Leaf)) {
        return $null
    }
    $prevPref = $ErrorActionPreference
    $out = $null
    try {
        $ErrorActionPreference = 'Continue'
        $out = & $ExePath -c "import struct, sys; print('{}.{}.{}|{}'.format(sys.version_info[0], sys.version_info[1], sys.version_info[2], struct.calcsize('P') * 8))" 2>$null
        if ($LASTEXITCODE -ne 0) {
            return $null
        }
    }
    catch {
        return $null
    }
    finally {
        $ErrorActionPreference = $prevPref
    }
    $first = $out | Select-Object -First 1
    if ($null -eq $first) {
        return $null
    }
    $line = $first.ToString().Trim()
    if ([string]::IsNullOrWhiteSpace($line)) {
        return $null
    }
    $parts = $line -split '\|', 2
    $version = $parts[0]
    $bits = if ($parts.Count -ge 2) { $parts[1] } else { '' }
    if ($version -notmatch '^3\.12\.\d+$') {
        return "UNSUPPORTED:$version"
    }
    if ($bits -ne '64') {
        return "UNSUPPORTED:$version (${bits}-bit; 64-bit Python required)"
    }
    return $version
}

function Remove-BrokenVenv {
    if (-not $RepairBrokenVenv -or $VerifyOnly) {
        throw "Existing virtual environment Python is incomplete or incompatible: $python"
    }
    if ([System.IO.Path]::GetFileName($venvPath) -ne '.venv') {
        throw "Refusing to repair an existing environment that is not named .venv: $venvPath"
    }
    if (Test-Path -LiteralPath $venvPath) {
        $venvItem = Get-Item -LiteralPath $venvPath -Force
        if (-not $venvItem.PSIsContainer -or (($venvItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            throw "Refusing to repair a file or reparse-point virtual environment: $venvPath"
        }
        Remove-Item -LiteralPath $venvPath -Recurse -Force
    }
}

function Ensure-Python312Venv {
    if (Test-Path -LiteralPath $python -PathType Leaf) {
        $existing = Test-Python312 -ExePath $python
        if ($null -eq $existing) {
            Remove-BrokenVenv
        } elseif ($existing.StartsWith('UNSUPPORTED:')) {
            Remove-BrokenVenv
        } else {
            return $existing
        }
    } elseif ((Test-Path -LiteralPath $venvPath) -and $RepairBrokenVenv -and -not $VerifyOnly) {
        # An interrupted venv creation can leave Scripts/ or pyvenv.cfg without python.exe.
        Remove-BrokenVenv
    }

    if ($VerifyOnly) {
        throw "Virtual environment Python not found at '$python' (-VerifyOnly does not create environments)."
    }

    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $pyLauncher) {
        $pyCheckExit = 1
        $prevPref = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & $pyLauncher.Source -3.12 -c "import struct, sys; raise SystemExit(0 if (sys.version_info[:2] == (3, 12) and struct.calcsize('P') * 8 == 64) else 1)" 2>$null
            $pyCheckExit = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $prevPref
        }
        if ($pyCheckExit -eq 0) {
            Write-Host "Creating isolated Python 3.12 virtual environment at: $venvPath"
            Invoke-Checked -FilePath $pyLauncher.Source -Arguments @('-3.12', '-m', 'venv', $venvPath) -FailureMessage 'Python 3.12 venv creation failed'
            return (Test-Python312 -ExePath $python)
        }
    }

    if ($useUv) {
        Write-Host "Creating isolated Python 3.12 virtual environment via uv at: $venvPath"
        Invoke-Checked -FilePath $uvCmd.Source -Arguments @('venv', '--python', '3.12', $venvPath) -FailureMessage 'uv venv creation for Python 3.12 failed'
        $created = Test-Python312 -ExePath $python
        if ($null -eq $created -or $created.StartsWith('UNSUPPORTED:')) {
            throw "uv created an unexpected Python version at '$python': $created"
        }
        return $created
    }

    throw 'Python 3.12 was not found via the Windows py launcher (py -3.12) or uv. Install Python 3.12 x64 and retry.'
}

function New-WritableCoreBuildCopy {
    param([Parameter(Mandatory = $true)][string]$DestinationRoot)

    $sourcePath = [System.IO.Path]::GetFullPath($coreDir).TrimEnd('\', '/')
    $sourceItem = Get-Item -LiteralPath $sourcePath -Force -ErrorAction Stop
    if (-not $sourceItem.PSIsContainer -or (($sourceItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
        throw "Refusing to build from a file or reparse-point core source: $sourcePath"
    }
    foreach ($item in @(Get-ChildItem -LiteralPath $sourcePath -Force -Recurse -ErrorAction Stop)) {
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Refusing to build from a core source containing a reparse point: $($item.FullName)"
        }
    }

    $destinationPath = [System.IO.Path]::GetFullPath($DestinationRoot).TrimEnd('\', '/')
    $separator = [System.IO.Path]::DirectorySeparatorChar
    $sourcePrefix = $sourcePath + $separator
    $destinationPrefix = $destinationPath + $separator
    if ([string]::Equals($sourcePath, $destinationPath, [System.StringComparison]::OrdinalIgnoreCase) -or
        $sourcePath.StartsWith($destinationPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or
        $destinationPath.StartsWith($sourcePrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "The private build directory must be separate from nirmal-core: $destinationPath"
    }

    if (Test-Path -LiteralPath $destinationPath) {
        $destinationItem = Get-Item -LiteralPath $destinationPath -Force
        if (-not $destinationItem.PSIsContainer -or (($destinationItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            throw "Refusing to use a file or reparse-point private build directory: $destinationPath"
        }
    } else {
        New-Item -ItemType Directory -Path $destinationPath -Force | Out-Null
    }

    $buildCorePath = Join-Path $destinationPath 'nirmal-core'
    if (Test-Path -LiteralPath $buildCorePath) {
        $buildCoreItem = Get-Item -LiteralPath $buildCorePath -Force
        if (-not $buildCoreItem.PSIsContainer -or (($buildCoreItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            throw "Refusing to replace a file or reparse-point core build copy: $buildCorePath"
        }
        foreach ($item in @(Get-ChildItem -LiteralPath $buildCorePath -Force -Recurse -ErrorAction Stop)) {
            if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Refusing to replace a private core build copy containing a reparse point: $($item.FullName)"
            }
        }
        Remove-Item -LiteralPath $buildCorePath -Recurse -Force
    }

    Copy-Item -LiteralPath $coreDir -Destination $buildCorePath -Recurse -Force | Out-Null
    $copiedItems = @((Get-Item -LiteralPath $buildCorePath -Force)) + @(Get-ChildItem -LiteralPath $buildCorePath -Force -Recurse -ErrorAction Stop)
    foreach ($item in $copiedItems) {
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Refusing a private core build copy containing a reparse point: $($item.FullName)"
        }
        if (($item.Attributes -band [System.IO.FileAttributes]::ReadOnly) -ne 0) {
            $item.Attributes = $item.Attributes -bxor [System.IO.FileAttributes]::ReadOnly
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $buildCorePath 'pyproject.toml') -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $buildCorePath 'uv.lock') -PathType Leaf)) {
        throw "The private core build copy is incomplete: $buildCorePath"
    }
    return $buildCorePath
}

$pyVersion = Ensure-Python312Venv
if ($null -eq $pyVersion -or $pyVersion.StartsWith('UNSUPPORTED:')) {
    throw "Python 3.12 verification failed for '$python': $pyVersion"
}

if (-not $VerifyOnly) {
    $installCoreDir = $coreDir
    if ($NoEditable) {
        $installCoreDir = New-WritableCoreBuildCopy -DestinationRoot $buildPath
    }
    if ($useUv) {
        Write-Output "Syncing core dependencies with uv (--locked, no AI/CUDA extras)..."
        $previousUvEnv = $env:UV_PROJECT_ENVIRONMENT
        try {
            $env:UV_PROJECT_ENVIRONMENT = $venvPath
            $uvArgs = @('sync', '--project', $installCoreDir, '--locked', '--no-default-groups', '--python', $python)
            if ($NoEditable) {
                $uvArgs += '--no-editable'
            }
            if ($WithTest) {
                $uvArgs += @('--extra', 'test')
            }
            Invoke-Checked -FilePath $uvCmd.Source -Arguments $uvArgs -FailureMessage 'uv sync failed'
        }
        finally {
            if ($null -eq $previousUvEnv) {
                Remove-Item Env:UV_PROJECT_ENVIRONMENT -ErrorAction SilentlyContinue
            } else {
                $env:UV_PROJECT_ENVIRONMENT = $previousUvEnv
            }
        }
    } else {
        Write-Warning 'Using pip fallback: dependencies are NOT lockfile-pinned. Use -Installer uv with nirmal-core/uv.lock for reproducible, pinned installs.'
        Write-Output "Installing core dependencies with pip (unpinned fallback; no AI/CUDA extras)..."
        $targetSpec = $installCoreDir
        if ($WithTest) {
            $targetSpec = "${installCoreDir}[test]"
        }
        $pipArgs = @('-m', 'pip', 'install', '--disable-pip-version-check')
        if (-not $NoEditable) {
            $pipArgs += '-e'
        }
        $pipArgs += $targetSpec
        Invoke-Checked -FilePath $python -Arguments $pipArgs -FailureMessage 'pip install failed'
    }
}

# Validate dependency consistency and import contract matching core_runtime.rs probe_python().
if ($useUv -and -not (Test-Path -LiteralPath (Join-Path $venvPath 'Lib\site-packages\pip') -PathType Container)) {
    Invoke-Checked -FilePath $uvCmd.Source -Arguments @('pip', 'check', '--python', $python) -FailureMessage 'uv pip check failed'
} else {
    Invoke-Checked -FilePath $python -Arguments @('-m', 'pip', 'check') -FailureMessage 'pip check failed'
}

$ortDistributionCheck = @'
import importlib.metadata as metadata
import sys

def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None

cpu = installed("onnxruntime")
gpu = installed("onnxruntime-gpu")
if cpu and gpu:
    print(f"Conflicting ONNX Runtime distributions are installed: onnxruntime {cpu} and onnxruntime-gpu {gpu}", file=sys.stderr)
    raise SystemExit(1)
print(f"ONNX Runtime distribution check passed (CPU={cpu or 'absent'}, GPU={gpu or 'absent'}).")
'@
$ortDistributionCheck | & $python -
if ($LASTEXITCODE -ne 0) {
    throw "ONNX Runtime CPU/GPU distribution conflict detected (exit code $LASTEXITCODE)"
}

$probeScript = @'
import json
import struct
import sys
from pathlib import Path

assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"
assert struct.calcsize("P") * 8 == 64, f"Expected 64-bit Python, got {struct.calcsize('P') * 8}-bit"
import nirmal
import nirmal.api.app
import nirmal.api.server

print(json.dumps({
    "python": sys.executable,
    "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    "python_bits": struct.calcsize("P") * 8,
    "nirmal_version": nirmal.__version__,
    "nirmal_file": str(Path(nirmal.__file__).resolve()),
    "server_file": str(Path(nirmal.api.server.__file__).resolve()),
}))
'@

$probeCwd = if ($NoEditable) { $venvPath } else { $coreDir }
$prevLocation = Get-Location
try {
    Set-Location -LiteralPath $probeCwd
    $probeOut = $probeScript | & $python -
    if ($LASTEXITCODE -ne 0) {
        throw "nirmal-core import probe failed (exit code $LASTEXITCODE)"
    }
}
finally {
    Set-Location -LiteralPath $prevLocation
}

$probe = ($probeOut | Select-Object -Last 1) | ConvertFrom-Json
if ($NoEditable) {
    $resolvedModule = [System.IO.Path]::GetFullPath($probe.nirmal_file)
    $sourcePkgPrefix = [System.IO.Path]::GetFullPath((Join-Path $coreDir 'nirmal')).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
    if ($resolvedModule.StartsWith($sourcePkgPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Expected non-editable install in '$venvPath', but nirmal imported from source tree: $resolvedModule"
    }
}
Write-Output ("Verified core bootstrap: Python {0} | nirmal-core {1}" -f $probe.python_version, $probe.nirmal_version)
Write-Output ("  NIRMAL_CORE_PYTHON={0}" -f $probe.python)
Write-Output ("  NIRMAL_CORE_DIR={0}" -f $coreDir)
Write-Output ("  nirmal module={0}" -f $probe.nirmal_file)
Write-Output ("  installer={0} | editable={1} | with_test={2} | verify_only={3}" -f $(if ($useUv) { 'uv' } else { 'pip' }), (-not $NoEditable), $WithTest.IsPresent, $VerifyOnly.IsPresent)

if ($RunSmoke) {
    $smokeScript = Join-Path $root 'scripts\smoke_core_bootstrap.py'
    if (-not (Test-Path -LiteralPath $smokeScript -PathType Leaf)) {
        throw "Smoke script not found: $smokeScript"
    }
    Write-Output "Running isolated core bootstrap smoke check: $smokeScript"
    $previousUnbuffered = $env:PYTHONUNBUFFERED
    try {
        $env:PYTHONUNBUFFERED = '1'
        Invoke-Checked -FilePath $python -Arguments @($smokeScript, '--expect-core-only') -FailureMessage 'smoke_core_bootstrap.py failed'
    }
    finally {
        if ($null -eq $previousUnbuffered) {
            Remove-Item Env:PYTHONUNBUFFERED -ErrorAction SilentlyContinue
        } else {
            $env:PYTHONUNBUFFERED = $previousUnbuffered
        }
    }
}
