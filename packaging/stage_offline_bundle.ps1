<#
.SYNOPSIS
Stages a verified, air-gapped Nirmal Windows bootstrap bundle.

.DESCRIPTION
Copies exactly the files pinned by runtime-assets.json and model-assets.json into
payloads/, includes both manifests, and writes an ordinal SHA256SUMS file. The
script never downloads assets and never overwrites an existing output directory.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][ValidateNotNullOrEmpty()][string]$PayloadDirectory,
    [Parameter(Mandatory = $true)][ValidateNotNullOrEmpty()][string]$OutputDirectory,
    [string]$RuntimeManifestPath = (Join-Path $PSScriptRoot 'bootstrapper\runtime-assets.json'),
    [string]$ModelManifestPath = (Join-Path $PSScriptRoot 'bootstrapper\model-assets.json'),
    [switch]$DryRun,
    [switch]$ValidateOnly
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

function Assert-NotReparsePoint {
    param([Parameter(Mandatory = $true)][string]$Path, [Parameter(Mandatory = $true)][string]$Label)
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing to use a symbolic link or reparse point for ${Label}: $Path"
    }
}

function Resolve-InputPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) { return [System.IO.Path]::GetFullPath($Path) }
    return [System.IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $PSScriptRoot) $Path))
}

function Read-AssetManifest {
    param([Parameter(Mandatory = $true)][string]$Path, [Parameter(Mandatory = $true)][string]$Kind)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Manifest not found: $Path" }
    Assert-NotReparsePoint -Path $Path -Label 'asset manifest'
    try { $manifest = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json }
    catch { throw "Invalid JSON manifest: $Path" }
    $topKeys = @($manifest.PSObject.Properties.Name | Sort-Object -CaseSensitive)
    if (($topKeys -join ',') -cne 'assets,minimum_free_bytes,platform,schema_version') {
        throw "Manifest has unknown or missing top-level fields: $Path"
    }
    if ($manifest.schema_version -ne 1 -or $manifest.platform -cne 'windows-x64' -or [int64]$manifest.minimum_free_bytes -le 0) {
        throw "Manifest header is invalid: $Path"
    }
    if ($null -eq $manifest.assets -or @($manifest.assets).Count -eq 0) { throw "Manifest has no assets: $Path" }
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($asset in $manifest.assets) {
        $keys = @($asset.PSObject.Properties.Name | Sort-Object -CaseSensitive)
        $requiredKeys = @('archive_format', 'file_name', 'id', 'kind', 'required', 'requires_acceptance', 'sha256', 'size_bytes', 'target_path', 'url', 'version')
        $optionalKeys = @('license_name', 'license_url', 'model_id')
        foreach ($key in $requiredKeys) { if ($keys -cnotcontains $key) { throw "Asset in $Path is missing '$key'." } }
        foreach ($key in $keys) { if (($requiredKeys + $optionalKeys) -cnotcontains $key) { throw "Asset in $Path has unknown field '$key'." } }
        if ($asset.kind -cne $Kind -or [string]::IsNullOrWhiteSpace([string]$asset.id) -or -not $seen.Add([string]$asset.id)) {
            throw "Asset ID or kind is invalid in $Path."
        }
        if ([string]$asset.file_name -ne [System.IO.Path]::GetFileName([string]$asset.file_name)) { throw "Unsafe payload file name: $($asset.file_name)" }
        if ([string]$asset.sha256 -cnotmatch '\A[0-9a-f]{64}\z') { throw "Asset $($asset.id) has an invalid SHA-256 pin." }
        if ([int64]$asset.size_bytes -le 0) { throw "Asset $($asset.id) must have a positive pinned size." }
        $uri = $null
        if (-not [Uri]::TryCreate([string]$asset.url, [UriKind]::Absolute, [ref]$uri) -or $uri.Scheme -cne 'https' -or -not [string]::IsNullOrEmpty($uri.UserInfo)) {
            throw "Asset $($asset.id) must use a credential-free HTTPS URL."
        }
        if ([string]$asset.archive_format -cnotin @('zip', 'wheel', 'file')) { throw "Unsupported asset format for $($asset.id)." }
        if ([string]$asset.target_path -match '(^[\\/]|^[A-Za-z]:|(^|[\\/])\.\.([\\/]|$))') { throw "Unsafe target path for $($asset.id)." }
        if ($asset.requires_acceptance -and ([string]::IsNullOrWhiteSpace([string]$asset.license_name) -or [string]$asset.license_url -notmatch '\Ahttps://')) {
            throw "Asset $($asset.id) requires a license name and HTTPS license URL."
        }
    }
    return $manifest
}

try {
    $payloadRoot = Resolve-InputPath -Path $PayloadDirectory
    if (-not (Test-Path -LiteralPath $payloadRoot -PathType Container)) { throw "Payload source directory not found: $payloadRoot" }
    Assert-NotReparsePoint -Path $payloadRoot -Label 'payload source directory'
    $runtimeFull = Resolve-InputPath -Path $RuntimeManifestPath
    $modelFull = Resolve-InputPath -Path $ModelManifestPath
    $runtime = Read-AssetManifest -Path $runtimeFull -Kind 'runtime'
    $models = Read-AssetManifest -Path $modelFull -Kind 'model'

    $byName = New-Object 'System.Collections.Generic.Dictionary[string, object]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($asset in @($runtime.assets) + @($models.assets)) {
        $source = Join-Path $payloadRoot ([string]$asset.file_name)
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Pinned offline payload is missing: $source" }
        Assert-NotReparsePoint -Path $source -Label "payload $($asset.id)"
        $file = Get-Item -LiteralPath $source -Force
        if ([int64]$file.Length -ne [int64]$asset.size_bytes) { throw "Payload size mismatch for $($asset.id)." }
        $actual = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
        if (-not [string]::Equals($actual, [string]$asset.sha256, [System.StringComparison]::Ordinal)) { throw "Payload SHA-256 mismatch for $($asset.id)." }
        if ($byName.ContainsKey([string]$asset.file_name)) {
            $existing = $byName[[string]$asset.file_name]
            if ($existing.sha256 -cne [string]$asset.sha256 -or [int64]$existing.size_bytes -ne [int64]$asset.size_bytes) {
                throw "Two asset records name the same payload with different hashes or sizes: $($asset.file_name)"
            }
        }
        $byName[[string]$asset.file_name] = $asset
    }

    $outputFull = Resolve-InputPath -Path $OutputDirectory
    if ($ValidateOnly) {
        if (Test-Path -LiteralPath $outputFull -PathType Container) {
            $validator = Join-Path $PSScriptRoot 'validate_windows_assets.ps1'
            & $validator -Mode 'offline-bundle' -StagingDirectory $outputFull
            if ($LASTEXITCODE -ne 0) { throw "Existing offline bundle validation failed (exit code $LASTEXITCODE)." }
            Write-Output "Validated existing offline bundle: $outputFull"
        } else {
            Write-Output ("Validated {0} pinned payload file(s); output was not created." -f $byName.Count)
        }
        exit 0
    }

    if ($DryRun) {
        Write-Output ("Dry run: would stage {0} payload file(s) under {1}" -f $byName.Count, $outputFull)
        foreach ($name in @($byName.Keys | Sort-Object -CaseSensitive)) { Write-Output ("  payloads/{0}" -f $name) }
        exit 0
    }
    if (Test-Path -LiteralPath $outputFull) { throw "Refusing to overwrite an existing offline bundle directory: $outputFull" }
    $parent = Split-Path -Parent $outputFull
    if (-not (Test-Path -LiteralPath $parent -PathType Container)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    Assert-NotReparsePoint -Path $parent -Label 'offline bundle output parent'
    New-Item -ItemType Directory -Path $outputFull | Out-Null
    $payloadOutput = Join-Path $outputFull 'payloads'
    New-Item -ItemType Directory -Path $payloadOutput | Out-Null
    foreach ($name in @($byName.Keys | Sort-Object -CaseSensitive)) {
        Copy-Item -LiteralPath (Join-Path $payloadRoot $name) -Destination (Join-Path $payloadOutput $name)
    }
    Copy-Item -LiteralPath $runtimeFull -Destination (Join-Path $outputFull 'runtime-assets.json')
    Copy-Item -LiteralPath $modelFull -Destination (Join-Path $outputFull 'model-assets.json')

    $sumMap = New-Object 'System.Collections.Generic.Dictionary[string, string]' ([System.StringComparer]::Ordinal)
    foreach ($path in @(Get-ChildItem -LiteralPath $outputFull -File -Force) + @(Get-ChildItem -LiteralPath $payloadOutput -File -Force)) {
        $relative = [System.IO.Path]::GetFullPath($path.FullName).Substring($outputFull.TrimEnd('\').Length + 1).Replace('\', '/')
        $digest = (Get-FileHash -LiteralPath $path.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        $sumMap[$relative] = $digest
    }
    $sumKeys = New-Object 'System.Collections.Generic.List[string]'
    foreach ($k in $sumMap.Keys) { [void]$sumKeys.Add($k) }
    $sumKeys.Sort([System.StringComparer]::Ordinal)
    $sumLines = foreach ($name in $sumKeys) { "$($sumMap[$name])  $name" }
    [System.IO.File]::WriteAllText((Join-Path $outputFull 'SHA256SUMS'), (($sumLines -join "`n") + "`n"), (New-Object System.Text.UTF8Encoding($false)))

    $validatorPath = Join-Path $PSScriptRoot 'validate_windows_assets.ps1'
    & $validatorPath -Mode 'offline-bundle' -StagingDirectory $outputFull
    if ($LASTEXITCODE -ne 0) { throw "Staged offline bundle validation failed (exit code $LASTEXITCODE)." }
    Write-Output ("Staged offline bundle: {0} ({1} payload file(s))" -f $outputFull, $byName.Count)
    exit 0
}
catch {
    [Console]::Error.WriteLine("Offline bundle staging failed: {0}" -f $_.Exception.Message)
    exit 1
}
