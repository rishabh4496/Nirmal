<#
.SYNOPSIS
Stages a clean, allowlisted Nirmal Core source payload (no CUDA, no weights, no secrets).

.DESCRIPTION
Copies only the Python core package source, dependency metadata, legal notices, and
bootstrap/smoke scripts into a clean staging directory. Never runs PyInstaller, never
bundles CUDA DLLs, never copies .venv, __pycache__, model weights, media, or secrets.

Optionally creates a portable core ZIP archive and SHA-256 manifest, and validates
the staged output with packaging/validate_windows_assets.ps1.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\stage_core_bundle.ps1 -CreateZip
#>
[CmdletBinding()]
param(
    [string]$OutputDir = '',
    [switch]$CreateZip
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$coreDir = Join-Path $root 'nirmal-core'
$validatorPath = Join-Path $PSScriptRoot 'validate_windows_assets.ps1'

function Assert-NotReparsePoint {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Label
    )
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing to use reparse point/symlink for ${Label}: $Path"
    }
}

function Assert-NoReparseInLineage {
    param(
        [Parameter(Mandatory = $true)][string]$TargetPath,
        [string]$Label = 'path'
    )
    if ([string]::IsNullOrWhiteSpace($TargetPath)) {
        return
    }
    $rawTrimmed = $TargetPath.Trim()
    $rawCandidate = if ([System.IO.Path]::IsPathRooted($rawTrimmed)) {
        $rawTrimmed
    } else {
        Join-Path $root $rawTrimmed
    }
    $candidates = New-Object 'System.Collections.Generic.List[string]'
    if ($rawCandidate -match '(?:^|[\\/])\.\.(?:[\\/]|$)') {
        $rawRoot = [System.IO.Path]::GetPathRoot($rawCandidate)
        if (-not [string]::IsNullOrEmpty($rawRoot)) {
            $rawRest = $rawCandidate.Substring($rawRoot.Length).TrimStart('\', '/')
            $acc = $rawRoot
            foreach ($seg in ($rawRest -split '[\\/]+')) {
                if ([string]::IsNullOrEmpty($seg) -or $seg -eq '.') {
                    continue
                }
                if ($seg -eq '..') {
                    $parent = [System.IO.Path]::GetDirectoryName($acc.TrimEnd('\', '/'))
                    if (-not [string]::IsNullOrEmpty($parent)) {
                        $acc = $parent
                    }
                    continue
                }
                $acc = Join-Path $acc $seg
                [void]$candidates.Add($acc)
            }
        }
    }
    $full = [System.IO.Path]::GetFullPath($rawCandidate)
    [void]$candidates.Add($full)

    $checked = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($candidate in $candidates) {
        $pathRoot = [System.IO.Path]::GetPathRoot($candidate)
        if ([string]::IsNullOrEmpty($pathRoot)) {
            throw "Refusing to use unrooted path for ${Label}: $TargetPath"
        }
        $curr = $pathRoot
        $rest = $candidate.Substring($pathRoot.Length).TrimStart('\', '/')
        $steps = New-Object 'System.Collections.Generic.List[string]'
        [void]$steps.Add($curr)
        if (-not [string]::IsNullOrEmpty($rest)) {
            foreach ($part in ($rest -split '[\\/]+')) {
                if ([string]::IsNullOrEmpty($part) -or $part -eq '.') {
                    continue
                }
                $curr = Join-Path $curr $part
                [void]$steps.Add($curr)
            }
        }
        foreach ($step in $steps) {
            if (-not $checked.Add($step)) {
                continue
            }
            if (-not (Test-Path -LiteralPath $step)) {
                break
            }
            $item = Get-Item -LiteralPath $step -Force -ErrorAction Stop
            $attrs = [System.IO.File]::GetAttributes($step)
            if ((($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) -or
                (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
                throw "Security violation: refusing to use reparse point/symlink/junction in ${Label} lineage: $step (target: $TargetPath)"
            }
        }
    }
}

function Assert-NoReparseWithinRoot {
    param(
        [Parameter(Mandatory = $true)][string]$BaseDir,
        [Parameter(Mandatory = $true)][string]$TargetPath,
        [string]$Label = 'source path'
    )
    $baseFull = [System.IO.Path]::GetFullPath($BaseDir).TrimEnd('\', '/')
    $baseCheckPath = if ($baseFull -match '\A[A-Za-z]:\z') { $baseFull + '\' } else { $baseFull }
    $targetFull = [System.IO.Path]::GetFullPath($TargetPath)
    $basePrefix = $baseFull + [System.IO.Path]::DirectorySeparatorChar
    if (-not $targetFull.StartsWith($basePrefix, [System.StringComparison]::OrdinalIgnoreCase) -and
        -not [string]::Equals($targetFull.TrimEnd('\', '/'), $baseFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Security violation: ${Label} resolves outside repository root: $TargetPath"
    }
    Assert-NotReparsePoint -Path $baseCheckPath -Label 'repository root'
    if ([string]::Equals($targetFull.TrimEnd('\', '/'), $baseFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        return
    }
    $relative = $targetFull.Substring($basePrefix.Length)
    $curr = $baseFull
    foreach ($part in ($relative -split '[\\/]+')) {
        if ([string]::IsNullOrEmpty($part) -or $part -eq '.') {
            continue
        }
        $curr = Join-Path $curr $part
        if (-not (Test-Path -LiteralPath $curr)) {
            break
        }
        $item = Get-Item -LiteralPath $curr -Force -ErrorAction Stop
        $attrs = [System.IO.File]::GetAttributes($curr)
        if ((($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) -or
            (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            throw "Security violation: refusing to stage reparse point/symlink/junction in ${Label}: $curr (target: $TargetPath)"
        }
    }
}

function Get-CorePayloadHash {
    param([Parameter(Mandatory = $true)][string]$StageDirectory)

    $stagePrefix = [System.IO.Path]::GetFullPath($StageDirectory).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
    $sourceFiles = @(
        Get-ChildItem -LiteralPath (Join-Path $StageDirectory 'nirmal-core') -Recurse -File -Force
        Get-Item -LiteralPath (Join-Path $StageDirectory 'scripts\setup_core.ps1') -Force
    )
    $byPath = New-Object 'System.Collections.Generic.Dictionary[string, object]' ([System.StringComparer]::Ordinal)
    foreach ($file in $sourceFiles) {
        $relative = [System.IO.Path]::GetFullPath($file.FullName).Substring($stagePrefix.Length).Replace('\', '/')
        $byPath[$relative] = [pscustomobject]@{
            RelativePath = $relative
            Hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    }
    $sortKeys = New-Object 'System.Collections.Generic.List[string]'
    foreach ($k in $byPath.Keys) { [void]$sortKeys.Add($k) }
    $sortKeys.Sort([System.StringComparer]::Ordinal)
    $lines = foreach ($key in $sortKeys) {
        $rec = $byPath[$key]
        "$($rec.Hash)  $($rec.RelativePath)"
    }
    $material = ($lines -join "`n") + "`n"
    $algorithm = [System.Security.Cryptography.SHA256]::Create()
    try {
        return [System.BitConverter]::ToString($algorithm.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($material))).Replace('-', '').ToLowerInvariant()
    }
    finally {
        $algorithm.Dispose()
    }
}

$secretNamePattern = '(?i)(?:^\.env(?:\..*)?$|^\.(?:npmrc|pypirc|netrc)$|(?:^|[._-])(?:secret|secrets|credential|credentials|password|access[-_]?token|auth[-_]?token|refresh[-_]?token|client[-_]?secret|private[-_]?key|id_rsa|id_ed25519|id_ecdsa)(?:[._-]|$)|api[-_]?key|token)'

if (-not (Test-Path -LiteralPath $coreDir -PathType Container)) {
    throw "Missing nirmal-core directory: $coreDir"
}
Assert-NoReparseWithinRoot -BaseDir $root -TargetPath $coreDir -Label 'nirmal-core directory'

if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $stageBase = Join-Path $PSScriptRoot 'out'
} elseif ([System.IO.Path]::IsPathRooted($OutputDir)) {
    Assert-NoReparseInLineage -TargetPath $OutputDir -Label 'OutputDir'
    $stageBase = [System.IO.Path]::GetFullPath($OutputDir)
} else {
    Assert-NoReparseInLineage -TargetPath $OutputDir -Label 'OutputDir'
    $stageBase = [System.IO.Path]::GetFullPath((Join-Path $root $OutputDir))
}

Assert-NoReparseInLineage -TargetPath $stageBase -Label 'staging output base'

$stageDir = Join-Path $stageBase 'nirmal-core-stage'
Assert-NoReparseInLineage -TargetPath $stageDir -Label 'stage directory'

$initFile = Join-Path $coreDir 'nirmal\__init__.py'
if (-not (Test-Path -LiteralPath $initFile -PathType Leaf)) {
    throw "Missing nirmal package version file: $initFile"
}
Assert-NoReparseWithinRoot -BaseDir $root -TargetPath $initFile -Label 'nirmal package version file'
$initText = [System.IO.File]::ReadAllText($initFile)
$versionMatch = [regex]::Match($initText, '__version__\s*=\s*"([^"]+)"')
if (-not $versionMatch.Success) {
    throw "Could not parse __version__ from $initFile"
}
$coreVersion = $versionMatch.Groups[1].Value

# Reset only the dedicated nirmal-core-stage subfolder (never delete arbitrary caller roots).
Assert-NoReparseInLineage -TargetPath $stageDir -Label 'stage directory'
if (Test-Path -LiteralPath $stageDir) {
    Remove-Item -LiteralPath $stageDir -Recurse -Force
}
New-Item -ItemType Directory -Path $stageDir -Force | Out-Null

# Allowlisted top-level core files
$coreTarget = Join-Path $stageDir 'nirmal-core'
$scriptsTarget = Join-Path $stageDir 'scripts'
New-Item -ItemType Directory -Path $coreTarget -Force | Out-Null
New-Item -ItemType Directory -Path $scriptsTarget -Force | Out-Null

foreach ($name in @('pyproject.toml', 'uv.lock', 'README.md')) {
    $src = Join-Path $coreDir $name
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Required core metadata file missing: $src"
    }
    Assert-NoReparseWithinRoot -BaseDir $root -TargetPath $src -Label "core metadata file $name"
    Copy-Item -LiteralPath $src -Destination (Join-Path $coreTarget $name) -Force
}

foreach ($name in @('LICENSE', 'NOTICE.md')) {
    $src = Join-Path $root $name
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Required legal file missing: $src"
    }
    Assert-NoReparseWithinRoot -BaseDir $root -TargetPath $src -Label "legal file $name"
    Copy-Item -LiteralPath $src -Destination (Join-Path $stageDir $name) -Force
}

# Note: scripts/smoke_core.py (Stage 1) is intentionally excluded from the portable payload
# because it is deprecated in favor of scripts/smoke_core_bootstrap.py.
foreach ($name in @('setup_core.ps1', 'smoke_core_bootstrap.py')) {
    $src = Join-Path $root (Join-Path 'scripts' $name)
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Required bootstrap script missing: $src"
    }
    Assert-NoReparseWithinRoot -BaseDir $root -TargetPath $src -Label "bootstrap script $name"
    Copy-Item -LiteralPath $src -Destination (Join-Path $scriptsTarget $name) -Force
}

# Allowlisted recursive copy of nirmal-core/nirmal (code + json/sql data only; skip bytecode/caches).
$packageSrc = Join-Path $coreDir 'nirmal'
if (-not (Test-Path -LiteralPath $packageSrc -PathType Container)) {
    throw "Missing nirmal package directory: $packageSrc"
}
Assert-NoReparseWithinRoot -BaseDir $root -TargetPath $packageSrc -Label 'nirmal package directory'
$packageDst = Join-Path $coreTarget 'nirmal'
$packagePrefix = [System.IO.Path]::GetFullPath($packageSrc).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
$allowedPackageExtensions = @('.py', '.json', '.sql', '.md', '.txt')

$copiedCount = 0
$items = @(Get-ChildItem -LiteralPath $packageSrc -Recurse -Force -ErrorAction Stop)
foreach ($item in $items) {
    if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing to stage reparse point/symlink: $($item.FullName)"
    }
    $rel = [System.IO.Path]::GetFullPath($item.FullName).Substring($packagePrefix.Length)
    $relNorm = $rel.Replace('\', '/')
    $segments = @($rel -split '[\\/]')
    # Only the flat Python source package nirmal/models/*.py is allowed under a models folder.
    # Every other models/ or weights/ path is blocked: folders are skipped, and any file fails closed.
    $isAllowedModelsSource = ($relNorm -match '(?i)^models/[^/]+\.py$')
    $skip = $false
    $blockedModelPath = $false
    foreach ($seg in $segments) {
        if ($seg -match '^(?i)(__pycache__|\.pytest_cache|\.mypy_cache|\.ruff_cache|\.venv|venv)$') {
            $skip = $true
            break
        }
        if ($seg -match '^(?i)(models|weights)$' -and -not $isAllowedModelsSource) {
            $blockedModelPath = $true
        }
        if ($seg -match $secretNamePattern) {
            throw "Refusing to stage secret or credential-like path: $rel"
        }
    }
    if ($skip) {
        continue
    }
    if ($blockedModelPath) {
        if ($item.PSIsContainer) {
            continue
        }
        throw "Refusing to stage model-weight or non-source path (only nirmal/models/*.py is allowed): $rel"
    }
    if ($item.PSIsContainer) {
        continue
    }
    $ext = [System.IO.Path]::GetExtension($item.Name).ToLowerInvariant()
    if ($allowedPackageExtensions -notcontains $ext) {
        if ($ext -in @('.pyc', '.pyo', '.pyd')) {
            continue
        }
        throw "Unexpected file extension in nirmal-core/nirmal package: $rel"
    }
    $destFile = Join-Path $packageDst $rel
    $destParent = [System.IO.Path]::GetDirectoryName($destFile)
    if (-not (Test-Path -LiteralPath $destParent -PathType Container)) {
        New-Item -ItemType Directory -Path $destParent -Force | Out-Null
    }
    Copy-Item -LiteralPath $item.FullName -Destination $destFile -Force
    $copiedCount++
}

# Fail closed: the Python source package nirmal/models must be fully staged. The runtime imports
# nirmal.models (kukkiri_weights, downloader), so a missing module would surface only at run time.
$modelsSrc = Join-Path $packageSrc 'models'
if (-not (Test-Path -LiteralPath $modelsSrc -PathType Container)) {
    throw "Missing nirmal/models source package: $modelsSrc"
}
Assert-NoReparseWithinRoot -BaseDir $root -TargetPath $modelsSrc -Label 'nirmal/models directory'
$modelsDst = Join-Path $packageDst 'models'
$sourceModelModules = @(Get-ChildItem -LiteralPath $modelsSrc -File -Force | Where-Object { $_.Extension -eq '.py' } | ForEach-Object { $_.Name })
foreach ($required in @('__init__.py', 'downloader.py', 'kukkiri_weights.py')) {
    if ($sourceModelModules -notcontains $required) {
        throw "Required nirmal/models source module missing from source tree: $required"
    }
}
foreach ($name in $sourceModelModules) {
    $stagedModel = Join-Path $modelsDst $name
    if (-not (Test-Path -LiteralPath $stagedModel -PathType Leaf)) {
        throw "nirmal/models source module was not staged: $name"
    }
}
Write-Verbose ("Verified {0} nirmal/models source module(s) staged." -f $sourceModelModules.Count)

# Write truthful staging manifest (explicitly records what is NOT bundled).
$manifestObj = [ordered]@{
    schema_version = 2
    artifact_kind = 'nirmal-core-source-stage'
    core_version = $coreVersion
    license = 'GPL-3.0-only'
    python_requirement = '>=3.12 (3.12 verified)'
    uv_lock_sha256 = (Get-FileHash -LiteralPath (Join-Path $coreDir 'uv.lock') -Algorithm SHA256).Hash.ToLowerInvariant()
    core_payload_sha256 = Get-CorePayloadHash -StageDirectory $stageDir
    staged_package_files = $copiedCount
    cuda_bundled = $false
    weights_bundled = $false
    pyinstaller_used = $false
    python_runtime_bundled = $false
    installer_produced = $false
    update_reuse = [ordered]@{
        strategy = 'reuse-only-after-payload-sha256-verification'
        payload_sha256 = Get-CorePayloadHash -StageDirectory $stageDir
        weights_location = '%LOCALAPPDATA%\Nirmal\models'
        preserve_existing_weights = $true
        redownload_unchanged_payloads = $false
    }
    note = 'Clean Python core source payload only. Requires an isolated Python 3.12 environment via scripts/setup_core.ps1; does not contain model weights, CUDA runtimes, or secrets.'
}
$manifestJson = ($manifestObj | ConvertTo-Json -Depth 4) -replace "`r`n", "`n"
[System.IO.File]::WriteAllText((Join-Path $stageDir 'stage-manifest.json'), $manifestJson + "`n", (New-Object System.Text.UTF8Encoding($false)))

# Validate the staged directory immediately.
& $validatorPath -Mode 'core-stage' -StagingDirectory $stageDir -ManifestPath (Join-Path $stageBase 'nirmal-core-stage.sha256')
if ($LASTEXITCODE -ne 0) {
    throw "Core stage validation failed (exit code $LASTEXITCODE)"
}

Write-Output ("Staged clean core payload: {0} ({1} package files)" -f $stageDir, $copiedCount)

if ($CreateZip) {
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zipDir = Join-Path $stageBase 'portable'
    Assert-NoReparseInLineage -TargetPath $zipDir -Label 'portable ZIP output directory'
    New-Item -ItemType Directory -Path $zipDir -Force | Out-Null
    Assert-NoReparseInLineage -TargetPath $zipDir -Label 'portable ZIP output directory'
    $zipPath = Join-Path $zipDir ("nirmal-core-portable-{0}.zip" -f $coreVersion)
    Assert-NoReparseInLineage -TargetPath $zipPath -Label 'portable ZIP file'
    if (Test-Path -LiteralPath $zipPath) {
        Remove-Item -LiteralPath $zipPath -Force
    }

    $stagePrefix = [System.IO.Path]::GetFullPath($stageDir).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
    $stageFiles = @(Get-ChildItem -LiteralPath $stageDir -Recurse -File -Force | ForEach-Object {
        $rel = [System.IO.Path]::GetFullPath($_.FullName).Substring($stagePrefix.Length).Replace('\', '/')
        [pscustomobject]@{ FullPath = $_.FullName; EntryName = $rel }
    })
    $byEntry = New-Object 'System.Collections.Generic.Dictionary[string, object]' ([System.StringComparer]::Ordinal)
    foreach ($item in $stageFiles) {
        $byEntry[$item.EntryName] = $item
    }
    $sortKeys = New-Object 'System.Collections.Generic.List[string]'
    foreach ($k in $byEntry.Keys) { [void]$sortKeys.Add($k) }
    $sortKeys.Sort([System.StringComparer]::Ordinal)
    $sortedFiles = @($sortKeys | ForEach-Object { $byEntry[$_] })
    $fixedTimestamp = New-Object System.DateTimeOffset(2026, 1, 1, 0, 0, 0, [System.TimeSpan]::Zero)

    $zipStream = $null
    $zipArchive = $null
    try {
        $zipStream = [System.IO.File]::Open($zipPath, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write)
        $zipArchive = New-Object System.IO.Compression.ZipArchive($zipStream, [System.IO.Compression.ZipArchiveMode]::Create, $false)
        foreach ($fileItem in $sortedFiles) {
            $zipEntry = $zipArchive.CreateEntry($fileItem.EntryName, [System.IO.Compression.CompressionLevel]::Optimal)
            $zipEntry.LastWriteTime = $fixedTimestamp
            $entryStream = $null
            $inputStream = $null
            try {
                $entryStream = $zipEntry.Open()
                $inputStream = [System.IO.File]::OpenRead($fileItem.FullPath)
                $inputStream.CopyTo($entryStream)
            }
            finally {
                if ($null -ne $inputStream) { $inputStream.Dispose() }
                if ($null -ne $entryStream) { $entryStream.Dispose() }
            }
        }
    }
    finally {
        if ($null -ne $zipArchive) { $zipArchive.Dispose() }
        if ($null -ne $zipStream) { $zipStream.Dispose() }
    }

    & $validatorPath -Mode 'release' -StagingDirectory $zipDir -ExpectedExtensions @('.zip') -ManifestPath (Join-Path $stageBase 'portable-core.sha256')
    if ($LASTEXITCODE -ne 0) {
        throw "Portable core ZIP validation failed (exit code $LASTEXITCODE)"
    }
    Write-Output ("Created portable core payload ZIP: {0}" -f $zipPath)
}
