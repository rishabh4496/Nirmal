<#
.SYNOPSIS
Validates staged Nirmal Windows release assets or core payloads for safety and cleanliness.

.DESCRIPTION
Fails closed if any path contains:
- symbolic links / reparse points
- empty files or files >= 2 GiB
- secrets, tokens, keys, certificates, or .env files
- model weights (.safetensors, .pt, .pth, .onnx, .engine, .ckpt, .gguf, etc.)
- video/media files (.mp4, .mkv, .mov, .avi, .webm, .ts, etc.)
- CUDA/PyInstaller bundling artifacts (cudart*.dll, cublas*.dll, cudnn*.dll, nvinfer*.dll, torch_cuda*.dll, c10_cuda*.dll, cupti*.dll, nvToolsExt*.dll, nccl*.dll, nvcuda.dll, onnxruntime_providers_cuda.dll, *.spec)
- cache/venv/build debris (__pycache__, .venv, .git, node_modules, *.pyc, *.log, *.sqlite3)
- Zip Slip paths, Unix symlink entries, nested ZIP archives, cumulative ZIP size >= 2 GiB, and .dll/.pyd/.so inside core portable ZIPs

In `release` mode, only `.exe`, `.msi`, and `.zip` files are permitted and every
extension in `-ExpectedExtensions` must be present. ZIP contents are inspected recursively.
In `core-stage` mode, clean Python core source/metadata/notice/script files are permitted.
The Python source package nirmal-core/nirmal/models (flat *.py modules only) is the one allowed
models/ path; every other models/ or weights/ path and all weight extensions stay forbidden.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\validate_windows_assets.ps1 -Mode release -StagingDirectory nirmal-studio\src-tauri\target\release\bundle -ExpectedExtensions .exe,.msi -ManifestPath packaging\out\release.sha256
#>
[CmdletBinding()]
param(
    [ValidateSet('release', 'core-stage', 'offline-bundle')]
    [string]$Mode = 'release',

    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$StagingDirectory,

    [string]$ManifestPath = '',

    [string[]]$ExpectedExtensions = @('.exe', '.msi', '.zip'),

    [string]$SourceRoot = '',

    [switch]$SkipSourcePackagingChecks
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

function Read-OfflineAssetManifest {
    param([Parameter(Mandatory = $true)][string]$Path, [Parameter(Mandatory = $true)][string]$Kind)
    try { $manifest = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json }
    catch { throw "Offline asset manifest is invalid JSON: $Path" }
    $topKeys = @($manifest.PSObject.Properties.Name | Sort-Object -CaseSensitive)
    if (($topKeys -join ',') -cne 'assets,minimum_free_bytes,platform,schema_version') {
        throw "Offline asset manifest has unknown or missing fields: $Path"
    }
    if ($manifest.schema_version -ne 1 -or $manifest.platform -cne 'windows-x64' -or [int64]$manifest.minimum_free_bytes -le 0) {
        throw "Offline asset manifest header is invalid: $Path"
    }
    if ($null -eq $manifest.assets -or @($manifest.assets).Count -eq 0) { throw "Offline asset manifest has no assets: $Path" }
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($asset in $manifest.assets) {
        $requiredKeys = @('archive_format', 'file_name', 'id', 'kind', 'required', 'requires_acceptance', 'sha256', 'size_bytes', 'target_path', 'url', 'version')
        $optionalKeys = @('license_name', 'license_url', 'model_id')
        $keys = @($asset.PSObject.Properties.Name)
        foreach ($key in $requiredKeys) { if ($keys -cnotcontains $key) { throw "Offline asset in $Path is missing '$key'." } }
        foreach ($key in $keys) { if (($requiredKeys + $optionalKeys) -cnotcontains $key) { throw "Offline asset in $Path has unknown field '$key'." } }
        if ($asset.kind -cne $Kind -or [string]::IsNullOrWhiteSpace([string]$asset.id) -or -not $seen.Add([string]$asset.id)) {
            throw "Offline asset ID or kind is invalid in $Path."
        }
        if ([string]$asset.sha256 -cnotmatch '\A[0-9a-f]{64}\z' -or [int64]$asset.size_bytes -le 0) { throw "Offline asset $($asset.id) has an invalid pin." }
        if ([string]$asset.file_name -ne [System.IO.Path]::GetFileName([string]$asset.file_name)) { throw "Offline asset $($asset.id) has an unsafe file name." }
        if ([string]$asset.target_path -match '(^[\\/]|^[A-Za-z]:|(^|[\\/])\.\.([\\/]|$))') { throw "Offline asset $($asset.id) has an unsafe target path." }
        $uri = $null
        if (-not [Uri]::TryCreate([string]$asset.url, [UriKind]::Absolute, [ref]$uri) -or $uri.Scheme -cne 'https' -or -not [string]::IsNullOrEmpty($uri.UserInfo)) {
            throw "Offline asset $($asset.id) must use credential-free HTTPS."
        }
        if ([string]$asset.archive_format -cnotin @('zip', 'wheel', 'file')) { throw "Offline asset $($asset.id) has an unsupported format." }
        if ($asset.requires_acceptance -and ([string]::IsNullOrWhiteSpace([string]$asset.license_name) -or [string]$asset.license_url -notmatch '\Ahttps://')) {
            throw "Offline asset $($asset.id) is missing license metadata."
        }
    }
    return $manifest
}

function Invoke-OfflineBundleValidation {
    param([Parameter(Mandatory = $true)][string]$Directory)
    $root = [System.IO.Path]::GetFullPath($Directory)
    $item = Get-Item -LiteralPath $root -Force -ErrorAction Stop
    if (-not $item.PSIsContainer -or ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Offline bundle root must be a regular directory: $root"
    }
    $runtimePath = Join-Path $root 'runtime-assets.json'
    $modelsPath = Join-Path $root 'model-assets.json'
    $payloadRoot = Join-Path $root 'payloads'
    $sumsPath = Join-Path $root 'SHA256SUMS'
    foreach ($path in @($runtimePath, $modelsPath, $sumsPath)) { if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Offline bundle file is missing: $path" } }
    if (-not (Test-Path -LiteralPath $payloadRoot -PathType Container)) { throw "Offline bundle payloads directory is missing: $payloadRoot" }
    foreach ($path in @($runtimePath, $modelsPath, $sumsPath, $payloadRoot)) {
        $pathItem = Get-Item -LiteralPath $path -Force
        if (($pathItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { throw "Offline bundle contains a reparse point: $path" }
    }

    $runtime = Read-OfflineAssetManifest -Path $runtimePath -Kind 'runtime'
    $models = Read-OfflineAssetManifest -Path $modelsPath -Kind 'model'
    $expectedAssets = @($runtime.assets) + @($models.assets)
    $names = New-Object 'System.Collections.Generic.Dictionary[string, object]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($asset in $expectedAssets) {
        if ($names.ContainsKey([string]$asset.file_name)) {
            $existing = $names[[string]$asset.file_name]
            if ($existing.sha256 -cne [string]$asset.sha256 -or [int64]$existing.size_bytes -ne [int64]$asset.size_bytes) {
                throw "Two offline asset records disagree about payload $($asset.file_name)."
            }
        }
        $names[[string]$asset.file_name] = $asset
    }
    foreach ($name in $names.Keys) {
        $payload = Join-Path $payloadRoot $name
        if (-not (Test-Path -LiteralPath $payload -PathType Leaf)) { throw "Pinned offline payload is missing: payloads/$name" }
        $payloadItem = Get-Item -LiteralPath $payload -Force
        if (($payloadItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { throw "Offline payload is a reparse point: $name" }
        if ([int64]$payloadItem.Length -ne [int64]$names[$name].size_bytes) { throw "Offline payload size mismatch: $name" }
        $actual = (Get-FileHash -LiteralPath $payload -Algorithm SHA256).Hash.ToLowerInvariant()
        if (-not [string]::Equals($actual, [string]$names[$name].sha256, [System.StringComparison]::Ordinal)) { throw "Offline payload SHA-256 mismatch: $name" }
    }
    $actualPayloadNames = @(Get-ChildItem -LiteralPath $payloadRoot -File -Force | ForEach-Object { $_.Name })
    if ($actualPayloadNames.Count -ne $names.Count -or @($actualPayloadNames | Where-Object { -not $names.ContainsKey($_) }).Count -gt 0) {
        throw 'Offline payloads directory has missing or unexpected files.'
    }
    if (@(Get-ChildItem -LiteralPath $root -File -Force | ForEach-Object { $_.Name } | Where-Object { @('runtime-assets.json', 'model-assets.json', 'SHA256SUMS') -notcontains $_ }).Count -gt 0) {
        throw 'Offline bundle root has an unexpected file.'
    }
    if (@(Get-ChildItem -LiteralPath $root -Directory -Force | Where-Object { $_.Name -cne 'payloads' }).Count -gt 0) { throw 'Offline bundle root has an unexpected directory.' }

    $sumInputs = @(Get-ChildItem -LiteralPath $root -File -Force | Where-Object { $_.Name -cne 'SHA256SUMS' }) + @(Get-ChildItem -LiteralPath $payloadRoot -File -Force)
    $byRel = New-Object 'System.Collections.Generic.Dictionary[string, string]' ([System.StringComparer]::Ordinal)
    foreach ($file in $sumInputs) {
        $relative = if ($file.DirectoryName -ieq $root) { $file.Name } else { 'payloads/' + $file.Name }
        $byRel[$relative] = $file.FullName
    }
    $sumKeys = New-Object 'System.Collections.Generic.List[string]'
    foreach ($k in $byRel.Keys) { [void]$sumKeys.Add($k) }
    $sumKeys.Sort([System.StringComparer]::Ordinal)
    $expectedLines = foreach ($relative in $sumKeys) {
        "{0}  {1}" -f (Get-FileHash -LiteralPath $byRel[$relative] -Algorithm SHA256).Hash.ToLowerInvariant(), $relative
    }
    $actualLines = @(Get-Content -LiteralPath $sumsPath -Encoding UTF8)
    if (($actualLines -join "`n") -cne (@($expectedLines) -join "`n")) { throw 'SHA256SUMS does not match the offline bundle files.' }
    Write-Output ("Validated offline bundle: {0} payload file(s), 2 pinned manifests, SHA256SUMS verified" -f $names.Count)
}

function Get-BigEndianUInt32 {
    param([byte[]]$Bytes, [int]$Offset)
    return [uint32](([uint64]$Bytes[$Offset] -shl 24) -bor ([uint64]$Bytes[$Offset + 1] -shl 16) -bor ([uint64]$Bytes[$Offset + 2] -shl 8) -bor [uint64]$Bytes[$Offset + 3])
}

function Invoke-SourcePackagingValidation {
    param([Parameter(Mandatory = $true)][string]$Root)
    $iss = Join-Path $Root 'packaging\windows\nirmal.iss'
    $runtimeManifest = Join-Path $Root 'packaging\bootstrapper\runtime-assets.json'
    $modelManifest = Join-Path $Root 'packaging\bootstrapper\model-assets.json'
    $project = Join-Path $Root 'packaging\bootstrapper\NirmalBootstrapper.csproj'
    $bootstrapperDir = Join-Path $Root 'packaging\bootstrapper'
    foreach ($path in @($iss, $runtimeManifest, $modelManifest, $project)) { if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required source packaging file is missing: $path" } }
    $issText = Get-Content -LiteralPath $iss -Raw -Encoding UTF8
    foreach ($section in @('Setup', 'Files', 'Icons', 'Run', 'Code', 'UninstallDelete')) {
        if ($issText -notmatch ("(?m)^\[" + [regex]::Escape($section) + "\]")) { throw "Inno Setup script is missing [$section]." }
    }
    foreach ($token in @('Compression=lzma2/ultra64', 'SolidCompression=yes', 'x64compatible', '#090A0D', '--mode=auto', '--mode=offline', '--mode=patch', 'CurUninstallStepChanged')) {
        if ($issText.IndexOf($token, [System.StringComparison]::OrdinalIgnoreCase) -lt 0) { throw "Inno Setup script is missing required setting '$token'." }
    }
    $runtime = Read-OfflineAssetManifest -Path $runtimeManifest -Kind 'runtime'
    $models = Read-OfflineAssetManifest -Path $modelManifest -Kind 'model'
    [xml]$projectXml = Get-Content -LiteralPath $project -Raw -Encoding UTF8
    $hasDesktopUi = ($projectXml.Project.PropertyGroup.UseWPF -contains 'true') -or ($projectXml.Project.PropertyGroup.UseWindowsForms -contains 'true')
    if ($projectXml.Project.PropertyGroup.TargetFramework -notcontains 'net8.0-windows' -or -not $hasDesktopUi) {
        throw 'Bootstrapper project must target .NET 8 Windows (WPF or Windows Forms).'
    }
    foreach ($name in @('Program.cs', 'PreflightChecker.cs', 'AssetManifest.cs', 'BootstrapInstaller.cs', 'OpticalPrismForm.cs')) {
        if (-not (Test-Path -LiteralPath (Join-Path $bootstrapperDir $name) -PathType Leaf)) { throw "Bootstrapper source file is missing: $name" }
    }

    $icons = Join-Path $Root 'nirmal-studio\src-tauri\icons'
    foreach ($name in @('32x32.png', '64x64.png', '128x128.png', '128x128@2x.png', '256x256.png', '512x512.png', 'icon.ico')) {
        $path = Join-Path $icons $name
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Multi-DPI app icon is missing: $name" }
        $bytes = [System.IO.File]::ReadAllBytes($path)
        if ($name -eq 'icon.ico') {
            if ($bytes.Length -lt 22 -or $bytes[0] -ne 0 -or $bytes[1] -ne 0 -or $bytes[2] -ne 1 -or $bytes[3] -ne 0) { throw 'icon.ico has an invalid header.' }
            $count = [BitConverter]::ToUInt16($bytes, 4)
            if ($count -lt 7) { throw 'icon.ico must contain at least 7 DPI layers.' }
            $sizes = @()
            for ($index = 0; $index -lt $count; $index++) {
                $width = [int]$bytes[6 + ($index * 16)]
                if ($width -eq 0) { $width = 256 }
                $sizes += $width
            }
            foreach ($size in @(16, 24, 32, 48, 64, 128, 256)) { if ($sizes -notcontains $size) { throw "icon.ico is missing a ${size}px layer." } }
        } else {
            if ($bytes.Length -lt 24 -or $bytes[0] -ne 137 -or $bytes[1] -ne 80 -or $bytes[2] -ne 78 -or $bytes[3] -ne 71) { throw "Invalid PNG icon: $name" }
            $width = Get-BigEndianUInt32 -Bytes $bytes -Offset 16
            $height = Get-BigEndianUInt32 -Bytes $bytes -Offset 20
            $expectedSize = switch ($name) {
                '128x128@2x.png' { 256 }
                default { [int]([regex]::Match($name, '^(?<size>[0-9]+)x').Groups['size'].Value) }
            }
            if ($width -ne $expectedSize -or $height -ne $expectedSize) { throw "PNG icon dimensions do not match $name ($width x $height)." }
        }
    }
    $splash = Join-Path $Root 'nirmal-studio\splash\index.html'
    if (-not (Test-Path -LiteralPath $splash -PathType Leaf)) { throw 'First-boot splash HTML is missing.' }
    $splashText = Get-Content -LiteralPath $splash -Raw -Encoding UTF8
    if ($splashText -notmatch '(?i)#090a0d') { throw 'First-boot splash does not use the Optical Prism obsidian background.' }

    $artDir = Join-Path $Root 'packaging\windows\art'
    foreach ($name in @('wizard-banner.bmp', 'wizard-small.bmp')) {
        $path = Join-Path $artDir $name
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            $bytes = [System.IO.File]::ReadAllBytes($path)
            if ($bytes.Length -lt 54 -or $bytes[0] -ne 66 -or $bytes[1] -ne 77) { throw "Installer bitmap is invalid: $name" }
        } else {
            Write-Warning "Installer artwork pending from the Stage 4 asset worktree: $name"
        }
    }
    $dotnet = Get-Command dotnet -ErrorAction SilentlyContinue
    $sdkList = @()
    if ($dotnet) { $sdkList = @(& $dotnet.Source --list-sdks 2>$null) }
    $iscc = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    $isccPath = if ($iscc) { $iscc.Source } else { $null }
    if (-not $isccPath) {
        $isccCandidates = @()
        if ($env:LOCALAPPDATA) {
            $isccCandidates += (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe')
            $isccCandidates += (Join-Path $env:LOCALAPPDATA 'Programs\Antigravity IDE\resources\app\node_modules\innosetup\bin\ISCC.exe')
        }
        $programFilesX86 = [Environment]::GetFolderPath('ProgramFilesX86')
        if ($programFilesX86) { $isccCandidates += (Join-Path $programFilesX86 'Inno Setup 6\ISCC.exe') }
        if ($env:ProgramFiles) { $isccCandidates += (Join-Path $env:ProgramFiles 'Inno Setup 6\ISCC.exe') }
        $isccPath = $isccCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    }
    if ($sdkList.Count -eq 0) { Write-Warning 'Bootstrapper compile pending: no .NET SDK is installed (manifest/source validation passed).' }
    if (-not $isccPath) { Write-Warning 'Inno compile pending: ISCC.exe is not installed (manifest/source validation passed).' }
    Write-Output ("Validated Stage 4 source packaging: {0} runtime assets, {1} model assets, 6 PNG/ICO icon checks" -f $runtime.assets.Count, $models.assets.Count)
}

function Get-AssetIssue {
    param(
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [Parameter(Mandatory = $true)][string]$FileName,
        [Parameter(Mandatory = $true)][AllowEmptyString()][string]$Extension
    )

    $segments = @($RelativePath -split '[\\/]')
    $debrisPattern = '(?i)^(?:\.git|\.venv|venv|env|node_modules|target|dist|build|obj|temp|tmp|cache|\.cache|__pycache__|\.pytest_cache|\.mypy_cache|\.ruff_cache|\.tox|coverage|models|weights)$'
    $secretNamePattern = '(?i)(?:^\.env(?:\..*)?$|^\.(?:npmrc|pypirc|netrc)$|(?:^|[._-])(?:secret|secrets|credential|credentials|password|access[-_]?token|auth[-_]?token|refresh[-_]?token|client[-_]?secret|private[-_]?key|id_rsa|id_ed25519|id_ecdsa)(?:[._-]|$)|api[-_]?key|token)'
    $cudaPyInstallerPattern = '(?i)(?:^(?:cudart|cublas|cublaslt|cudnn|cufft|curand|cusolver|cusparse|nvrtc|nvjitlink|nvinfer|torch_cuda|c10_cuda|cupti|nvToolsExt|nccl|nvcuda|onnxruntime_providers_cuda|libcuda).*\.dll$|.*\.spec$|^pyinstaller)'

    # The Python source package nirmal-core/nirmal/models (directory and flat *.py modules only) is the
    # single allowed models/ path. Any other models/ or weights/ path, and any non-.py file under it,
    # remains forbidden. Accepts both separators because ZIP entries use backslashes.
    $allowedModelsSource = ($RelativePath -match '(?i)^nirmal-core[\\/]nirmal[\\/]models(?:[\\/][^\\/]+\.py)?$')

    foreach ($segment in $segments) {
        if ($segment -match $debrisPattern) {
            if ($allowedModelsSource -and $segment -match '(?i)^models$') {
                continue
            }
            return "forbidden directory/debris path: $RelativePath"
        }
        if ($segment -match $secretNamePattern) {
            return "secret or credential-like path: $RelativePath"
        }
    }

    if ($FileName -match $cudaPyInstallerPattern) {
        return "forbidden CUDA or PyInstaller bundling artifact: $RelativePath"
    }

    $modelExtensions = @('.safetensors', '.pt', '.pth', '.ckpt', '.onnx', '.gguf', '.ggml', '.tflite', '.pb', '.model', '.weights', '.engine', '.plan', '.h5', '.hdf5', '.ep')
    $videoExtensions = @('.mp4', '.mkv', '.mov', '.avi', '.webm', '.wmv', '.mpeg', '.mpg', '.m4v', '.flv', '.ts', '.mts', '.m2ts', '.mxf', '.3gp', '.3g2')
    $secretExtensions = @('.pem', '.key', '.p12', '.pfx', '.jks', '.keystore')
    $debrisExtensions = @('.tmp', '.temp', '.bak', '.old', '.log', '.dmp', '.pyc', '.pyo', '.pyd', '.pdb', '.obj', '.ilk', '.exp', '.idb', '.pch', '.sqlite3', '.db')

    if ($modelExtensions -contains $Extension) {
        return "model weight artifact: $RelativePath"
    }
    if ($videoExtensions -contains $Extension) {
        return "video/media file: $RelativePath"
    }
    if ($secretExtensions -contains $Extension) {
        return "secret or signing credential file: $RelativePath"
    }
    if ($debrisExtensions -contains $Extension) {
        return "temporary, bytecode, database, or build debris file: $RelativePath"
    }

    return $null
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

function Get-ZipEntryIssue {
    param(
        [Parameter(Mandatory = $true)][string]$ArchivePath,
        [string]$ValidationMode = 'release'
    )
    $archive = $null
    try {
        $archive = [System.IO.Compression.ZipFile]::OpenRead($ArchivePath)
        $archiveName = [System.IO.Path]::GetFileName($ArchivePath)
        $isCorePortable = ($archiveName -match '(?i)^nirmal-core-portable-.*\.zip$') -or (
            $null -ne ($archive.Entries | Where-Object {
                ($_.FullName -split '[\\/]')[-1] -eq 'stage-manifest.json'
            } | Select-Object -First 1)
        )
        [int64]$totalUncompressedBytes = 0
        foreach ($entry in $archive.Entries) {
            $rawName = $entry.FullName
            if ($rawName -match '^[/\\]' -or $rawName -match '^[A-Za-z]:' -or $rawName -match '^\\\\') {
                return "ZIP contains rooted path (Zip Slip): $rawName"
            }
            $entryPath = $rawName.Replace('/', '\')
            $segments = @($entryPath -split '[\\/]')
            if ($segments -contains '..') {
                return "ZIP contains parent-directory traversal (Zip Slip): $rawName"
            }
            $unixMode = (([int64]$entry.ExternalAttributes -band 0xFFFFFFFFL) -shr 16) -band 0xF000
            if ($unixMode -eq 0xA000) {
                return "ZIP contains symbolic link entry: $rawName"
            }

            $isDirEntry = $rawName.EndsWith('/') -or $rawName.EndsWith('\')
            $trimmedPath = $entryPath.TrimEnd('\')
            $leafName = if ($isDirEntry) {
                if ([string]::IsNullOrEmpty($trimmedPath)) { '' } else { @($trimmedPath -split '\\')[-1] }
            } else {
                @($entryPath -split '\\')[-1]
            }
            if ([string]::IsNullOrEmpty($leafName)) {
                if ($isDirEntry) {
                    continue
                }
                return "ZIP contains entry with empty file name: $rawName"
            }

            $entryExt = if ($isDirEntry) { '' } else { [System.IO.Path]::GetExtension($leafName).ToLowerInvariant() }
            $issue = Get-AssetIssue -RelativePath $trimmedPath -FileName $leafName -Extension $entryExt
            if ($null -ne $issue) {
                return "ZIP contains $issue"
            }
            if ($isDirEntry) {
                continue
            }

            if ($entryExt -eq '.zip') {
                return "ZIP contains nested ZIP archive: $rawName"
            }
            if ($isCorePortable -and @('.dll', '.pyd', '.so') -contains $entryExt) {
                return "Core portable ZIP contains native binary library ($entryExt): $rawName"
            }
            if ($entry.Length -eq 0) {
                if (-not (($ValidationMode -eq 'core-stage' -or $isCorePortable) -and $leafName -eq '__init__.py')) {
                    return "ZIP contains empty file: $rawName"
                }
            }
            if ($entry.Length -ge 2147483648) {
                return "ZIP contains a file at or above 2 GiB: $entryPath"
            }
            $totalUncompressedBytes += [int64]$entry.Length
            if ($totalUncompressedBytes -ge 2147483648) {
                return "ZIP cumulative uncompressed size is at or above 2 GiB"
            }
        }
    }
    finally {
        if ($null -ne $archive) {
            $archive.Dispose()
        }
    }
    return $null
}

try {
    $stageItem = Get-Item -LiteralPath $StagingDirectory -Force -ErrorAction Stop
    if (-not $stageItem.PSIsContainer) {
        throw "Staging path is not a directory: $StagingDirectory"
    }
    if (($stageItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Staging directory must not be a symbolic link or reparse point: $StagingDirectory"
    }
    $stageRoot = [System.IO.Path]::GetFullPath($stageItem.FullName).TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)

    $sourceRootFull = if ([string]::IsNullOrWhiteSpace($SourceRoot)) { [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')) } else { [System.IO.Path]::GetFullPath($SourceRoot) }
    if (-not $SkipSourcePackagingChecks) {
        if (-not (Test-Path -LiteralPath $sourceRootFull -PathType Container)) { throw "Source root does not exist: $sourceRootFull" }
        Invoke-SourcePackagingValidation -Root $sourceRootFull
    }
    if ($Mode -eq 'offline-bundle') {
        Invoke-OfflineBundleValidation -Directory $stageRoot
        exit 0
    }

    $stagePrefix = $stageRoot + [System.IO.Path]::DirectorySeparatorChar

    $manifestFullPath = $null
    if (-not [string]::IsNullOrWhiteSpace($ManifestPath)) {
        $manifestFullPath = [System.IO.Path]::GetFullPath($ManifestPath)
        $manifestParent = [System.IO.Path]::GetDirectoryName($manifestFullPath)
        if (-not (Test-Path -LiteralPath $manifestParent -PathType Container)) {
            throw "Manifest parent directory does not exist: $manifestParent"
        }
        if (Test-Path -LiteralPath $manifestFullPath -PathType Container) {
            throw "Manifest path is a directory: $manifestFullPath"
        }
        if ($Mode -eq 'release' -and @('.exe', '.msi', '.zip') -contains [System.IO.Path]::GetExtension($manifestFullPath).ToLowerInvariant()) {
            throw 'Manifest path must not use a release asset extension (.exe, .msi, or .zip).'
        }
        if (Test-Path -LiteralPath $manifestFullPath) {
            $manifestItem = Get-Item -LiteralPath $manifestFullPath -Force
            if (($manifestItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Manifest output must not be a symbolic link or reparse point: $manifestFullPath"
            }
        }
    }

    $expected = @()
    if ($Mode -eq 'release') {
        foreach ($rawExt in $ExpectedExtensions) {
            foreach ($extension in ($rawExt -split ',')) {
                $normalized = $extension.ToLowerInvariant().Trim()
                if ([string]::IsNullOrWhiteSpace($normalized)) {
                    continue
                }
                if (-not $normalized.StartsWith('.')) {
                    $normalized = ".$normalized"
                }
                if (@('.exe', '.msi', '.zip') -notcontains $normalized) {
                    throw "Unsupported expected extension '$extension'. Choose from .exe, .msi, and .zip."
                }
                if ($expected -notcontains $normalized) {
                    $expected += $normalized
                }
            }
        }
        if ($expected.Count -eq 0) {
            throw 'At least one expected extension is required in release mode.'
        }
    }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $allowedCoreStageNames = @('LICENSE', 'NOTICE.md', 'README.md', 'pyproject.toml', 'uv.lock', 'setup_core.ps1', 'smoke_core_bootstrap.py', 'smoke_core.py', 'stage-manifest.json')
    $allowedCoreStageExts = @('.py', '.json', '.sql', '.toml', '.lock', '.md', '.txt', '.ps1')

    $entries = @(Get-ChildItem -LiteralPath $stageRoot -Force -Recurse -ErrorAction Stop)
    $validatedFiles = @()
    foreach ($entry in $entries) {
        $entryFullPath = [System.IO.Path]::GetFullPath($entry.FullName)
        if ($null -ne $manifestFullPath -and [string]::Equals($entryFullPath, $manifestFullPath, [System.StringComparison]::OrdinalIgnoreCase)) {
            continue
        }
        $rel = $entryFullPath.Substring($stagePrefix.Length)
        $relDisplay = $rel.Replace('\', '/')

        if (($entry.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Symbolic links and other reparse points are not allowed: $relDisplay"
        }

        $ext = [System.IO.Path]::GetExtension($entry.Name).ToLowerInvariant()
        $issue = Get-AssetIssue -RelativePath $relDisplay -FileName $entry.Name -Extension $ext
        if ($null -ne $issue) {
            throw $issue
        }
        if ($entry.PSIsContainer) {
            continue
        }
        if ($entry.Length -eq 0) {
            # Empty __init__.py files are valid in Python packages.
            if (-not ($Mode -eq 'core-stage' -and $entry.Name -eq '__init__.py')) {
                throw "Empty file is not allowed: $relDisplay"
            }
        }
        if ($entry.Length -ge 2147483648) {
            throw "File is at or above GitHub's 2 GiB asset limit: $relDisplay"
        }

        if ($Mode -eq 'release') {
            if (@('.exe', '.msi', '.zip') -notcontains $ext) {
                throw "Unexpected file '$relDisplay' in release mode. Only .exe, .msi, and .zip are allowed."
            }
            if ($ext -eq '.zip') {
                $zipIssue = Get-ZipEntryIssue -ArchivePath $entryFullPath -ValidationMode $Mode
                if ($null -ne $zipIssue) {
                    throw "${relDisplay}: $zipIssue"
                }
            }
        } elseif ($Mode -eq 'core-stage') {
            if ($allowedCoreStageExts -notcontains $ext -and $allowedCoreStageNames -notcontains $entry.Name) {
                throw "Unexpected file '$relDisplay' in core-stage mode."
            }
        } else {
            throw "Unsupported validation mode '$Mode'."
        }

        $validatedFiles += [pscustomobject]@{
            FullPath = $entryFullPath
            RelativePath = $relDisplay
            Extension = $ext
        }
    }

    if ($Mode -eq 'release') {
        foreach ($extension in $expected) {
            if (-not ($validatedFiles | Where-Object { $_.Extension -eq $extension })) {
                throw "Expected release artifact missing: no $extension file found under '$stageRoot'."
            }
        }
    } elseif ($Mode -eq 'core-stage') {
        # The nirmal/models Python package is required: the runtime imports nirmal.models.
        foreach ($required in @('LICENSE', 'NOTICE.md', 'stage-manifest.json', 'nirmal-core/pyproject.toml', 'nirmal-core/nirmal/api/server.py', 'nirmal-core/nirmal/models/__init__.py', 'nirmal-core/nirmal/models/downloader.py', 'nirmal-core/nirmal/models/kukkiri_weights.py', 'scripts/setup_core.ps1', 'scripts/smoke_core_bootstrap.py')) {
            if (-not ($validatedFiles | Where-Object { $_.RelativePath -eq $required })) {
                throw "Required core-stage file missing: $required"
            }
        }
        $stageManifestPath = Join-Path $stageRoot 'stage-manifest.json'
        try {
            $stageManifest = Get-Content -LiteralPath $stageManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
        }
        catch {
            throw 'Core-stage manifest is missing or invalid JSON.'
        }
        if ($stageManifest.schema_version -ne 2) {
            throw 'Core-stage manifest schema version must be 2.'
        }
        if ($stageManifest.weights_bundled -ne $false -or $stageManifest.cuda_bundled -ne $false -or $stageManifest.python_runtime_bundled -ne $false) {
            throw 'Core-stage manifest must state that weights, CUDA, and the Python runtime are not bundled.'
        }
        if ($stageManifest.uv_lock_sha256 -notmatch '^[0-9a-fA-F]{64}$') {
            throw 'Core-stage manifest must contain the SHA-256 of nirmal-core/uv.lock.'
        }
        if ($stageManifest.core_payload_sha256 -notmatch '^[0-9a-fA-F]{64}$') {
            throw 'Core-stage manifest must contain the runtime source payload SHA-256.'
        }
        $lockPath = Join-Path $stageRoot 'nirmal-core/uv.lock'
        $actualLockHash = (Get-FileHash -LiteralPath $lockPath -Algorithm SHA256).Hash
        if (-not [string]::Equals($actualLockHash, $stageManifest.uv_lock_sha256, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw 'Core-stage manifest uv.lock SHA-256 does not match the staged lock file.'
        }
        $actualPayloadHash = Get-CorePayloadHash -StageDirectory $stageRoot
        if (-not [string]::Equals($actualPayloadHash, $stageManifest.core_payload_sha256, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw 'Core-stage manifest runtime source payload SHA-256 does not match staged files.'
        }
    }

    if ($null -ne $manifestFullPath) {
        $byRel = New-Object 'System.Collections.Generic.Dictionary[string, object]' ([System.StringComparer]::Ordinal)
        foreach ($item in $validatedFiles) {
            $byRel[$item.RelativePath] = $item
        }
        $sortKeys = New-Object 'System.Collections.Generic.List[string]'
        foreach ($k in $byRel.Keys) { [void]$sortKeys.Add($k) }
        $sortKeys.Sort([System.StringComparer]::Ordinal)
        $sortedFiles = @($sortKeys | ForEach-Object { $byRel[$_] })
        $manifestLines = @("# SHA-256 manifest for validated Nirmal Windows assets (mode=$Mode)")
        foreach ($item in $sortedFiles) {
            $hash = (Get-FileHash -LiteralPath $item.FullPath -Algorithm SHA256).Hash.ToLowerInvariant()
            $manifestLines += "$hash  $($item.RelativePath)"
        }
        $manifestText = ($manifestLines -join "`n") + "`n"
        [System.IO.File]::WriteAllText($manifestFullPath, $manifestText, (New-Object System.Text.UTF8Encoding($false)))
        Write-Output ("SHA-256 manifest: {0}" -f $manifestFullPath)
    }

    Write-Output ("Validated {0} file(s) in {1} mode under {2}" -f $validatedFiles.Count, $Mode, $stageRoot)
    exit 0
}
catch {
    [Console]::Error.WriteLine("Windows asset validation failed: {0}" -f $_.Exception.Message)
    exit 1
}
