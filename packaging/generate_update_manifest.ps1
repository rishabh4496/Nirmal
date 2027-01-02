<#
.SYNOPSIS
Writes the Nirmal Studio update manifest (update-manifest.json) for already-built release assets.

.DESCRIPTION
Hashes and sizes the NSIS installer and/or the portable ZIP that a release publishes, then writes a
schema_version 1 manifest matching UpdateManifest in nirmal-studio/src-tauri/src/updater.rs
(deny_unknown_fields). Only schema_version, version, published_at, release_notes,
min_supported_version, and assets { nsis_exe?, portable_zip? } are emitted.

At least one complete asset pair is required: -NsisPath with -NsisUrl, and/or -PortableZipPath with
-PortableZipUrl. Asset URLs must be HTTPS, or plain HTTP to 127.0.0.1 or localhost with an explicit
port for local testing. Whitespace, backslashes, and embedded credentials are rejected.

The manifest is written outside the folder that holds the release assets, so it never lands in a
folder that validate_windows_assets.ps1 has already approved. Nothing is uploaded, signed, or downloaded.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\generate_update_manifest.ps1 -OutputPath packaging\out\update-manifest.json -NsisPath <setup.exe> -NsisUrl https://example.com/Nirmal_setup.exe
#>
[CmdletBinding()]
param(
    [string]$Version = '',

    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$OutputPath,

    [string]$NsisPath = '',
    [string]$NsisUrl = '',
    [string]$PortableZipPath = '',
    [string]$PortableZipUrl = '',
    [string]$ReleaseNotes = '',
    [string]$MinSupportedVersion = '1.0.0',
    [string]$PublishedAt = '',
    [string]$BootstrapperMetadataPath = '',
    [string]$RuntimeAssetsManifestPath = '',
    [string]$ModelAssetsManifestPath = ''
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$tauriConfPath = Join-Path $root 'nirmal-studio\src-tauri\tauri.conf.json'
$strictSemverPattern = '\A(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\z'
$maxAssetBytes = 2147483648
$invariant = [System.Globalization.CultureInfo]::InvariantCulture

function Resolve-InputPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $root $Path))
}

function Assert-NotReparsePoint {
    param([Parameter(Mandatory = $true)][string]$Path, [Parameter(Mandatory = $true)][string]$Label)
    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }
    $item = Get-Item -LiteralPath $Path -Force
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

function Resolve-PhysicalPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (-not ([System.Management.Automation.PSTypeName]'NirmalPackagingNativePath').Type) {
        Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

public static class NirmalPackagingNativePath {
    private const uint FILE_READ_ATTRIBUTES = 0x0080;
    private const uint FILE_SHARE_READ = 0x00000001;
    private const uint FILE_SHARE_WRITE = 0x00000002;
    private const uint FILE_SHARE_DELETE = 0x00000004;
    private const uint OPEN_EXISTING = 3;
    private const uint FILE_FLAG_BACKUP_SEMANTICS = 0x02000000;

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern SafeFileHandle CreateFileW(
        string lpFileName,
        uint dwDesiredAccess,
        uint dwShareMode,
        IntPtr lpSecurityAttributes,
        uint dwCreationDisposition,
        uint dwFlagsAndAttributes,
        IntPtr hTemplateFile
    );

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern uint GetFinalPathNameByHandleW(
        SafeFileHandle hFile,
        StringBuilder lpszFilePath,
        uint cchFilePath,
        uint dwFlags
    );

    public static string GetFinalPath(string path) {
        using (SafeFileHandle handle = CreateFileW(
            path,
            FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            IntPtr.Zero,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            IntPtr.Zero
        )) {
            if (handle.IsInvalid) {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "Unable to open handle for physical path resolution: " + path);
            }
            StringBuilder sb = new StringBuilder(512);
            uint result = GetFinalPathNameByHandleW(handle, sb, (uint)sb.Capacity, 0);
            if (result == 0) {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "Unable to resolve final physical path: " + path);
            }
            if (result >= sb.Capacity) {
                sb = new StringBuilder((int)result + 1);
                result = GetFinalPathNameByHandleW(handle, sb, (uint)sb.Capacity, 0);
                if (result == 0 || result >= sb.Capacity) {
                    throw new Win32Exception(Marshal.GetLastWin32Error(), "Unable to resolve final physical path: " + path);
                }
            }
            string finalPath = sb.ToString();
            if (finalPath.StartsWith(@"\\?\UNC\", StringComparison.OrdinalIgnoreCase)) {
                return @"\\" + finalPath.Substring(8);
            }
            if (finalPath.StartsWith(@"\\?\", StringComparison.OrdinalIgnoreCase)) {
                return finalPath.Substring(4);
            }
            return finalPath;
        }
    }
}
'@
    }
    $normalizedInput = if ($Path -match '\A[A-Za-z]:\z') { $Path + '\' } else { $Path }
    $full = [System.IO.Path]::GetFullPath($normalizedInput)
    $existing = $full
    $tail = New-Object 'System.Collections.Generic.List[string]'
    while (-not (Test-Path -LiteralPath $existing)) {
        $leaf = [System.IO.Path]::GetFileName($existing.TrimEnd('\', '/'))
        $parent = [System.IO.Path]::GetDirectoryName($existing.TrimEnd('\', '/'))
        if ([string]::IsNullOrEmpty($parent) -or [string]::Equals($parent, $existing, [System.StringComparison]::OrdinalIgnoreCase)) {
            break
        }
        [void]$tail.Insert(0, $leaf)
        $existing = $parent
    }
    if (-not (Test-Path -LiteralPath $existing)) {
        return $full
    }
    $resolved = [NirmalPackagingNativePath]::GetFinalPath($existing)
    foreach ($segment in $tail) {
        $resolved = Join-Path $resolved $segment
    }
    return [System.IO.Path]::GetFullPath($resolved)
}

function Assert-OutsideAssetDirectories {
    param(
        [Parameter(Mandatory = $true)][string]$CandidateDir,
        [Parameter(Mandatory = $true)][string[]]$AssetDirectories,
        [Parameter(Mandatory = $true)][string]$Label
    )
    $physicalCandidate = (Resolve-PhysicalPath -Path $CandidateDir).TrimEnd('\', '/')
    foreach ($assetDir in $AssetDirectories) {
        $physicalAssetDir = (Resolve-PhysicalPath -Path $assetDir).TrimEnd('\', '/')
        if (($physicalCandidate -ieq $physicalAssetDir) -or
            $physicalCandidate.StartsWith($physicalAssetDir + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "$Label must be outside the validated release asset folder: $assetDir (physical: $physicalAssetDir)"
        }
    }
}

function Assert-StrictSemver {
    param([string]$Value, [string]$Label)
    if ($Value -cnotmatch $strictSemverPattern) {
        throw "$Label must be a strict x.y.z semantic version (no prerelease or build suffix): '$Value'"
    }
}

function Assert-AssetUrl {
    param([string]$Url, [string]$Label)
    if ($Url -match '\s' -or $Url.Contains('\')) {
        throw "$Label URL must not contain whitespace or backslashes."
    }
    if ($Url -match '\A[a-zA-Z][a-zA-Z0-9+.\-]*://[^/?#]*@') {
        throw "$Label URL must not embed credentials."
    }
    $uri = $null
    if (-not [System.Uri]::TryCreate($Url, [System.UriKind]::Absolute, [ref]$uri)) {
        throw "$Label URL is not an absolute URL: '$Url'"
    }
    if (-not [string]::IsNullOrEmpty($uri.UserInfo)) {
        throw "$Label URL must not embed credentials."
    }
    $isHttps = ($uri.Scheme -ieq 'https') -and (-not [string]::IsNullOrEmpty($uri.Host))
    $isLoopbackHttp = ($uri.Scheme -ieq 'http') -and
        ($Url -match '(?i)\Ahttp://(127\.0\.0\.1|localhost):[0-9]+(?:[/?#]|\z)') -and
        ($uri.Port -ge 1) -and ($uri.Port -le 65535)
    if (-not ($isHttps -or $isLoopbackHttp)) {
        throw "$Label URL must use HTTPS, or http://127.0.0.1:<port> / http://localhost:<port> for local testing: '$Url'"
    }
}

function New-AssetRecord {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$ExpectedExtension,
        [Parameter(Mandatory = $true)][string]$Label
    )
    Assert-NoReparseInLineage -TargetPath $Path -Label "$Label file"
    $full = Resolve-InputPath -Path $Path
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label file not found: $full"
    }
    Assert-NoReparseInLineage -TargetPath $full -Label "$Label file"
    $item = Get-Item -LiteralPath $full -Force
    if ([System.IO.Path]::GetExtension($item.Name).ToLowerInvariant() -ne $ExpectedExtension) {
        throw "$Label file must have the $ExpectedExtension extension: $full"
    }
    if ($item.Length -le 0) {
        throw "$Label file is empty: $full"
    }
    if ($item.Length -ge $maxAssetBytes) {
        throw "$Label file is at or above the 2 GiB limit: $full"
    }
    Assert-AssetUrl -Url $Url -Label $Label
    $hash = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    return [ordered]@{
        url = $Url
        sha256 = $hash
        size_bytes = [int64]$item.Length
    }
}

function Read-BootstrapperAssets {
    param([Parameter(Mandatory = $true)][string]$Path, [Parameter(Mandatory = $true)][string]$Kind)
    Assert-NoReparseInLineage -TargetPath $Path -Label 'bootstrapper asset manifest'
    $full = Resolve-InputPath -Path $Path
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) { throw "Bootstrapper asset manifest not found: $full" }
    Assert-NoReparseInLineage -TargetPath $full -Label 'bootstrapper asset manifest'
    try { $manifest = Get-Content -LiteralPath $full -Raw -Encoding UTF8 | ConvertFrom-Json }
    catch { throw "Bootstrapper asset manifest is invalid JSON: $full" }
    $topKeys = @($manifest.PSObject.Properties.Name | Sort-Object -CaseSensitive)
    if (($topKeys -join ',') -cne 'assets,minimum_free_bytes,platform,schema_version') {
        throw "Bootstrapper asset manifest has unknown or missing fields: $full"
    }
    if ($manifest.schema_version -ne 1 -or $manifest.platform -cne 'windows-x64' -or [int64]$manifest.minimum_free_bytes -le 0) {
        throw "Bootstrapper asset manifest header is invalid: $full"
    }
    if ($null -eq $manifest.assets -or @($manifest.assets).Count -eq 0) { throw "Bootstrapper asset manifest has no assets: $full" }
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($asset in $manifest.assets) {
        $keys = @($asset.PSObject.Properties.Name)
        $requiredKeys = @('archive_format', 'file_name', 'id', 'kind', 'required', 'requires_acceptance', 'sha256', 'size_bytes', 'target_path', 'url', 'version')
        $optionalKeys = @('license_name', 'license_url', 'model_id')
        foreach ($key in $requiredKeys) { if ($keys -cnotcontains $key) { throw "Bootstrapper asset in $full is missing '$key'." } }
        foreach ($key in $keys) { if (($requiredKeys + $optionalKeys) -cnotcontains $key) { throw "Bootstrapper asset in $full has unknown field '$key'." } }
        if ($asset.kind -cne $Kind -or [string]::IsNullOrWhiteSpace([string]$asset.id) -or -not $seen.Add([string]$asset.id)) {
            throw "Bootstrapper asset ID or kind is invalid in $full."
        }
        if ([string]$asset.sha256 -cnotmatch '\A[0-9a-f]{64}\z' -or [int64]$asset.size_bytes -le 0) {
            throw "Bootstrapper asset $($asset.id) has no pinned SHA-256 and size."
        }
        $assetUri = $null
        if (-not [Uri]::TryCreate([string]$asset.url, [UriKind]::Absolute, [ref]$assetUri) -or $assetUri.Scheme -cne 'https' -or -not [string]::IsNullOrEmpty($assetUri.UserInfo)) {
            throw "Bootstrapper asset $($asset.id) must use credential-free HTTPS."
        }
        if ([string]$asset.file_name -ne [System.IO.Path]::GetFileName([string]$asset.file_name) -or [string]$asset.target_path -match '(^[\\/]|^[A-Za-z]:|(^|[\\/])\.\.([\\/]|$))') {
            throw "Bootstrapper asset $($asset.id) has an unsafe path."
        }
        if ([string]$asset.archive_format -cnotin @('zip', 'wheel', 'file')) { throw "Bootstrapper asset $($asset.id) has an unsupported format." }
        if ($asset.requires_acceptance -and ([string]::IsNullOrWhiteSpace([string]$asset.license_name) -or [string]$asset.license_url -notmatch '\Ahttps://')) {
            throw "Bootstrapper asset $($asset.id) is missing license metadata."
        }
    }
    return @($manifest.assets)
}

try {
    $nsisPair = (-not [string]::IsNullOrWhiteSpace($NsisPath)) -and (-not [string]::IsNullOrWhiteSpace($NsisUrl))
    $nsisAny = (-not [string]::IsNullOrWhiteSpace($NsisPath)) -or (-not [string]::IsNullOrWhiteSpace($NsisUrl))
    $zipPair = (-not [string]::IsNullOrWhiteSpace($PortableZipPath)) -and (-not [string]::IsNullOrWhiteSpace($PortableZipUrl))
    $zipAny = (-not [string]::IsNullOrWhiteSpace($PortableZipPath)) -or (-not [string]::IsNullOrWhiteSpace($PortableZipUrl))
    if ($nsisAny -and -not $nsisPair) {
        throw '-NsisPath and -NsisUrl must be provided together.'
    }
    if ($zipAny -and -not $zipPair) {
        throw '-PortableZipPath and -PortableZipUrl must be provided together.'
    }
    if (-not ($nsisPair -or $zipPair)) {
        throw 'At least one asset is required: -NsisPath with -NsisUrl, and/or -PortableZipPath with -PortableZipUrl.'
    }
    $bootstrapperAssets = @()
    if (-not [string]::IsNullOrWhiteSpace($BootstrapperMetadataPath)) {
        if ([string]::IsNullOrWhiteSpace($RuntimeAssetsManifestPath) -or [string]::IsNullOrWhiteSpace($ModelAssetsManifestPath)) {
            throw '-RuntimeAssetsManifestPath and -ModelAssetsManifestPath are required with -BootstrapperMetadataPath.'
        }
        $bootstrapperAssets += Read-BootstrapperAssets -Path $RuntimeAssetsManifestPath -Kind 'runtime'
        $bootstrapperAssets += Read-BootstrapperAssets -Path $ModelAssetsManifestPath -Kind 'model'
        $bootstrapperIds = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($asset in $bootstrapperAssets) {
            if (-not $bootstrapperIds.Add([string]$asset.id)) { throw "Duplicate bootstrapper asset ID: $($asset.id)" }
        }
    }

    if ([string]::IsNullOrWhiteSpace($Version)) {
        if (-not (Test-Path -LiteralPath $tauriConfPath -PathType Leaf)) {
            throw "Missing tauri.conf.json to read the default version: $tauriConfPath"
        }
        $tauriConf = Get-Content -LiteralPath $tauriConfPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not ($tauriConf.PSObject.Properties.Name -contains 'version')) {
            throw "tauri.conf.json has no version field: $tauriConfPath"
        }
        $Version = [string]$tauriConf.version
    }
    Assert-StrictSemver -Value $Version -Label 'Version'
    Assert-StrictSemver -Value $MinSupportedVersion -Label 'MinSupportedVersion'
    if (([version]$MinSupportedVersion) -gt ([version]$Version)) {
        throw "MinSupportedVersion ($MinSupportedVersion) must not exceed Version ($Version)."
    }

    if ([string]::IsNullOrWhiteSpace($PublishedAt)) {
        $utcNow = [DateTime]::UtcNow
        $PublishedAt = $utcNow.ToString('yyyy-MM-dd', $invariant) + 'T' + $utcNow.ToString('HH:mm:ss', $invariant) + 'Z'
    } else {
        if ($PublishedAt -cnotmatch '\A[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,7})?Z\z') {
            throw "PublishedAt must be an ISO-8601 UTC timestamp such as 2027-01-01T00:00:00Z: '$PublishedAt'"
        }
        $parsedAt = [DateTimeOffset]::MinValue
        if (-not [DateTimeOffset]::TryParse($PublishedAt, $invariant, [System.Globalization.DateTimeStyles]::AssumeUniversal, [ref]$parsedAt)) {
            throw "PublishedAt is not a valid timestamp: '$PublishedAt'"
        }
    }

    # Hash every asset first: any failure aborts before a manifest is written or a folder is created.
    $assets = [ordered]@{}
    $assetFullPaths = @()
    if ($nsisPair) {
        $assets['nsis_exe'] = New-AssetRecord -Path $NsisPath -Url $NsisUrl -ExpectedExtension '.exe' -Label 'NSIS installer'
        $assetFullPaths += (Resolve-InputPath -Path $NsisPath)
    }
    if ($zipPair) {
        $assets['portable_zip'] = New-AssetRecord -Path $PortableZipPath -Url $PortableZipUrl -ExpectedExtension '.zip' -Label 'Portable ZIP'
        $assetFullPaths += (Resolve-InputPath -Path $PortableZipPath)
    }

    $outFull = Resolve-InputPath -Path $OutputPath
    Assert-NoReparseInLineage -TargetPath $OutputPath -Label 'output manifest'
    Assert-NoReparseInLineage -TargetPath $outFull -Label 'output manifest'
    $bootstrapperOutFull = if ([string]::IsNullOrWhiteSpace($BootstrapperMetadataPath)) { $null } else { Resolve-InputPath -Path $BootstrapperMetadataPath }
    if ($null -ne $bootstrapperOutFull) {
        Assert-NoReparseInLineage -TargetPath $BootstrapperMetadataPath -Label 'bootstrapper metadata output'
        Assert-NoReparseInLineage -TargetPath $bootstrapperOutFull -Label 'bootstrapper metadata output'
    }
    if ($null -ne $bootstrapperOutFull) {
        $physicalOut = Resolve-PhysicalPath -Path $outFull
        $physicalBoot = Resolve-PhysicalPath -Path $bootstrapperOutFull
        if ([string]::Equals($physicalBoot, $physicalOut, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw 'BootstrapperMetadataPath must be different from OutputPath.'
        }
    }
    if ([System.IO.Path]::GetExtension($outFull).ToLowerInvariant() -ne '.json') {
        throw "OutputPath must end in .json: $outFull"
    }
    if (Test-Path -LiteralPath $outFull -PathType Container) {
        throw "OutputPath is a directory: $outFull"
    }
    $outDir = [System.IO.Path]::GetDirectoryName($outFull)
    Assert-NoReparseInLineage -TargetPath $outDir -Label 'output directory'
    $assetDirs = @()
    foreach ($assetPath in $assetFullPaths) {
        $assetDir = [System.IO.Path]::GetDirectoryName($assetPath)
        Assert-NoReparseInLineage -TargetPath $assetDir -Label 'release asset directory'
        $assetDirs += $assetDir
    }
    Assert-OutsideAssetDirectories -CandidateDir $outDir -AssetDirectories $assetDirs -Label 'OutputPath'
    if ($null -ne $bootstrapperOutFull) {
        if ([System.IO.Path]::GetExtension($bootstrapperOutFull).ToLowerInvariant() -ne '.json') {
            throw 'BootstrapperMetadataPath must end in .json.'
        }
        if (Test-Path -LiteralPath $bootstrapperOutFull -PathType Container) { throw 'BootstrapperMetadataPath is a directory.' }
        $metadataDir = [System.IO.Path]::GetDirectoryName($bootstrapperOutFull)
        Assert-NoReparseInLineage -TargetPath $metadataDir -Label 'bootstrapper metadata output directory'
        Assert-OutsideAssetDirectories -CandidateDir $metadataDir -AssetDirectories $assetDirs -Label 'BootstrapperMetadataPath'
    }
    if (-not (Test-Path -LiteralPath $outDir -PathType Container)) {
        New-Item -ItemType Directory -Path $outDir -Force | Out-Null
    }
    Assert-NoReparseInLineage -TargetPath $outDir -Label 'output directory'
    Assert-OutsideAssetDirectories -CandidateDir $outDir -AssetDirectories $assetDirs -Label 'OutputPath'

    $manifest = [ordered]@{
        schema_version = 1
        version = $Version
        published_at = $PublishedAt
        release_notes = $ReleaseNotes
        min_supported_version = $MinSupportedVersion
        assets = $assets
    }
    $json = ($manifest | ConvertTo-Json -Depth 6) -replace "`r`n", "`n"
    [System.IO.File]::WriteAllText($outFull, $json + "`n", (New-Object System.Text.UTF8Encoding($false)))

    if ($null -ne $bootstrapperOutFull) {
        $bootstrapperOutDir = [System.IO.Path]::GetDirectoryName($bootstrapperOutFull)
        if (-not (Test-Path -LiteralPath $bootstrapperOutDir -PathType Container)) {
            New-Item -ItemType Directory -Path $bootstrapperOutDir -Force | Out-Null
        }
        Assert-NoReparseInLineage -TargetPath $bootstrapperOutDir -Label 'bootstrapper metadata output directory'
        Assert-OutsideAssetDirectories -CandidateDir $bootstrapperOutDir -AssetDirectories $assetDirs -Label 'BootstrapperMetadataPath'
        $reusableAssets = foreach ($asset in ($bootstrapperAssets | Sort-Object -Property id -CaseSensitive)) {
            [ordered]@{
                id = [string]$asset.id
                kind = [string]$asset.kind
                version = [string]$asset.version
                sha256 = [string]$asset.sha256
                size_bytes = [int64]$asset.size_bytes
                target_path = [string]$asset.target_path
                archive_format = [string]$asset.archive_format
            }
        }
        $bootstrapperManifest = [ordered]@{
            schema_version = 1
            version = $Version
            mode = 'patch'
            reuse_if_verified = $true
            reuse_existing_core_runtime = $true
            assets = @($reusableAssets)
        }
        $bootstrapperJson = ($bootstrapperManifest | ConvertTo-Json -Depth 6) -replace "`r`n", "`n"
        [System.IO.File]::WriteAllText($bootstrapperOutFull, $bootstrapperJson + "`n", (New-Object System.Text.UTF8Encoding($false)))
    }

    # Read the written file back and confirm it has exactly the keys the updater accepts.
    $written = [System.IO.File]::ReadAllText($outFull, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    $expectedTop = 'schema_version,version,published_at,release_notes,min_supported_version,assets'
    if ((@($written.PSObject.Properties.Name) -join ',') -ne $expectedTop) {
        throw 'Generated manifest has unexpected top-level keys.'
    }
    foreach ($assetName in @($written.assets.PSObject.Properties.Name)) {
        if (@('nsis_exe', 'portable_zip') -notcontains $assetName) {
            throw "Generated manifest has an unexpected asset key: $assetName"
        }
        if ((@($written.assets.$assetName.PSObject.Properties.Name) -join ',') -ne 'url,sha256,size_bytes') {
            throw "Generated manifest asset '$assetName' has unexpected keys."
        }
    }

    Write-Output ("Update manifest written: {0} (version {1}; assets: {2})" -f $outFull, $Version, (@($assets.Keys) -join ', '))
    if ($null -ne $bootstrapperOutFull) { Write-Output ("Bootstrapper reuse metadata written: {0} ({1} pinned runtime/model assets)" -f $bootstrapperOutFull, $bootstrapperAssets.Count) }
    exit 0
}
catch {
    [Console]::Error.WriteLine("Update manifest generation failed: {0}" -f $_.Exception.Message)
    exit 1
}
