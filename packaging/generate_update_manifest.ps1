<#
.SYNOPSIS
Writes the Nirmal Studio update manifest (update-manifest.json) for already-built release assets.

.DESCRIPTION
Hashes and sizes the NSIS installer and/or the portable ZIP that a release publishes, then writes a
schema_version 1 manifest matching UpdateManifest in nirmal-studio/src-tauri/src/updater.rs
(deny_unknown_fields). Only schema_version, version, published_at, release_notes,
min_supported_version, and assets { nsis_exe?, portable_zip? } are emitted.

At least one complete asset pair is required: -NsisPath with -NsisUrl, and/or -PortableZipPath with
-PortableZipUrl. By default -NsisPath must be the compiled NirmalBootstrapper.exe wrapper (which
supports --in-place-update, --wait-pid, and --relaunch and embeds app-setup.exe); pass -AllowRawInno
only when intentionally manifesting a raw Inno Setup executable or mock test fixture. Asset URLs
must be HTTPS, or plain HTTP to 127.0.0.1 or localhost with an explicit port for local testing.
Whitespace, backslashes, and embedded credentials are rejected.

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
    [string]$ModelAssetsManifestPath = '',
    [switch]$AllowRawInno
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$tauriConfPath = Join-Path $root 'nirmal-studio\src-tauri\tauri.conf.json'
$strictSemverPattern = '\A(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})(?:-((?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?\z'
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

function Parse-SemVer {
    param([Parameter(Mandatory = $true)][string]$Value, [Parameter(Mandatory = $true)][string]$Label)
    if ($Value -cnotmatch $strictSemverPattern) {
        throw "$Label must be a valid SemVer 2.0.0 version (x.y.z with optional -prerelease and +build): '$Value'"
    }
    $withoutBuild = ($Value -split '\+', 2)[0]
    $parts = $withoutBuild -split '-', 2
    $nums = $parts[0] -split '\.'
    $preIds = @()
    if ($parts.Length -eq 2 -and -not [string]::IsNullOrEmpty($parts[1])) {
        foreach ($id in ($parts[1] -split '\.')) {
            if ($id -cmatch '\A[0-9]+\z') {
                if ($id.Length -gt 1 -and $id.StartsWith('0')) {
                    throw "$Label has an invalid numeric prerelease identifier: '$Value'"
                }
                $numVal = [uint64]0
                if (-not [uint64]::TryParse($id, [System.Globalization.NumberStyles]::None, $invariant, [ref]$numVal)) {
                    throw "$Label has an out-of-range numeric prerelease identifier: '$Value'"
                }
                $preIds += [pscustomobject]@{ IsNumeric = $true; Numeric = $numVal; Text = $id }
            } else {
                $preIds += [pscustomobject]@{ IsNumeric = $false; Numeric = [uint64]0; Text = $id }
            }
        }
    }
    return [pscustomobject]@{
        Major = [int64]$nums[0]
        Minor = [int64]$nums[1]
        Patch = [int64]$nums[2]
        PreRelease = @($preIds)
    }
}

function Compare-SemVer {
    param([Parameter(Mandatory = $true)]$Left, [Parameter(Mandatory = $true)]$Right)
    if ($Left.Major -ne $Right.Major) { return $(if ($Left.Major -lt $Right.Major) { -1 } else { 1 }) }
    if ($Left.Minor -ne $Right.Minor) { return $(if ($Left.Minor -lt $Right.Minor) { -1 } else { 1 }) }
    if ($Left.Patch -ne $Right.Patch) { return $(if ($Left.Patch -lt $Right.Patch) { -1 } else { 1 }) }
    $leftEmpty = ($Left.PreRelease.Count -eq 0)
    $rightEmpty = ($Right.PreRelease.Count -eq 0)
    if ($leftEmpty -and $rightEmpty) { return 0 }
    if ($leftEmpty) { return 1 }
    if ($rightEmpty) { return -1 }
    $minCount = [Math]::Min($Left.PreRelease.Count, $Right.PreRelease.Count)
    for ($i = 0; $i -lt $minCount; $i++) {
        $a = $Left.PreRelease[$i]
        $b = $Right.PreRelease[$i]
        if ($a.IsNumeric -and $b.IsNumeric) {
            if ($a.Numeric -ne $b.Numeric) { return $(if ($a.Numeric -lt $b.Numeric) { -1 } else { 1 }) }
        } elseif ($a.IsNumeric -and -not $b.IsNumeric) {
            return -1
        } elseif (-not $a.IsNumeric -and $b.IsNumeric) {
            return 1
        } else {
            $cmp = [string]::CompareOrdinal($a.Text, $b.Text)
            if ($cmp -ne 0) { return $(if ($cmp -lt 0) { -1 } else { 1 }) }
        }
    }
    if ($Left.PreRelease.Count -eq $Right.PreRelease.Count) { return 0 }
    return $(if ($Left.PreRelease.Count -lt $Right.PreRelease.Count) { -1 } else { 1 })
}

function Assert-BootstrapperWrapper {
    param([Parameter(Mandatory = $true)][string]$FilePath)
    $fs = [System.IO.File]::Open($FilePath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        if ($fs.Length -lt 1024) {
            throw "NSIS installer is too small to be a valid NirmalBootstrapper wrapper: $FilePath"
        }
        $header = New-Object byte[] 64
        if ($fs.Read($header, 0, 64) -ne 64 -or $header[0] -ne 0x4D -or $header[1] -ne 0x5A) {
            throw "NSIS installer is not a valid Windows PE executable: $FilePath"
        }
        $peOffset = [BitConverter]::ToInt32($header, 0x3C)
        if ($peOffset -lt 64 -or ($peOffset + 8) -gt $fs.Length) {
            throw "NSIS installer has an invalid PE header offset: $FilePath"
        }
        [void]$fs.Seek($peOffset, [System.IO.SeekOrigin]::Begin)
        $peSig = New-Object byte[] 8
        if ($fs.Read($peSig, 0, 8) -ne 8 -or $peSig[0] -ne 0x50 -or $peSig[1] -ne 0x45 -or $peSig[2] -ne 0 -or $peSig[3] -ne 0) {
            throw "NSIS installer is missing a valid PE signature: $FilePath"
        }
        $numSections = [BitConverter]::ToUInt16($peSig, 6)
        if ($numSections -eq 0) {
            throw "NSIS installer PE executable has no sections: $FilePath"
        }

        # Stream-scan for bootstrapper metadata/resource markers without loading large installers into RAM.
        $latin1 = [System.Text.Encoding]::GetEncoding(28591)
        $foundPayload = $false
        $foundNs = $false
        $chunkSize = 4 * 1024 * 1024
        $overlap = 64
        $buffer = New-Object byte[] ($chunkSize + $overlap)
        $carry = 0
        [void]$fs.Seek(0, [System.IO.SeekOrigin]::Begin)
        while ($true) {
            $read = $fs.Read($buffer, $carry, $chunkSize)
            if ($read -le 0) { break }
            $total = $carry + $read
            $chunkText = $latin1.GetString($buffer, 0, $total)
            if (-not $foundPayload) {
                $foundPayload = $chunkText.IndexOf('app-setup.exe', [System.StringComparison]::Ordinal) -ge 0
            }
            if (-not $foundNs) {
                $foundNs = $chunkText.IndexOf('Nirmal.Bootstrapper', [System.StringComparison]::Ordinal) -ge 0
            }
            if ($foundPayload -and $foundNs) { break }
            if ($total -gt $overlap) {
                [Array]::Copy($buffer, $total - $overlap, $buffer, 0, $overlap)
                $carry = $overlap
            } else {
                $carry = $total
            }
        }
        if (-not ($foundPayload -and $foundNs)) {
            throw "Refusing raw Inno Setup executable for -NsisPath (missing NirmalBootstrapper wrapper markers 'Nirmal.Bootstrapper' and 'app-setup.exe'). Wrap it with packaging/bootstrapper/build.ps1 or pass -AllowRawInno explicitly."
        }
    } finally {
        $fs.Dispose()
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
    $parsedVersion = Parse-SemVer -Value $Version -Label 'Version'
    $parsedMinSupported = Parse-SemVer -Value $MinSupportedVersion -Label 'MinSupportedVersion'
    if ((Compare-SemVer -Left $parsedMinSupported -Right $parsedVersion) -gt 0) {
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
        $nsisResolved = Resolve-InputPath -Path $NsisPath
        if (-not $AllowRawInno) {
            Assert-NoReparseInLineage -TargetPath $NsisPath -Label 'NSIS installer file'
            Assert-NoReparseInLineage -TargetPath $nsisResolved -Label 'NSIS installer file'
            if (-not (Test-Path -LiteralPath $nsisResolved -PathType Leaf)) {
                throw "NSIS installer file not found: $nsisResolved"
            }
            Assert-BootstrapperWrapper -FilePath $nsisResolved
        }
        $assets['nsis_exe'] = New-AssetRecord -Path $NsisPath -Url $NsisUrl -ExpectedExtension '.exe' -Label 'NSIS installer'
        $assetFullPaths += $nsisResolved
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
