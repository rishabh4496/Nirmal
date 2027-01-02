[CmdletBinding()]
param(
    [string]$InnoCompiler,
    [string]$OutputDir,
    [string]$StudioExe,
    [string]$CoreStage,
    [ValidateSet('yes','no')][string]$IncludeRuntime = 'no',
    [ValidateSet('yes','no')][string]$IncludeOfflineModels = 'no',
    [ValidateSet('yes','no')][string]$IsPatch = 'no',
    [string]$PatchFromVersion = '',
    [string]$PayloadDirectory,
    [string]$SignToolCommand = ''
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
if (!$OutputDir) { $OutputDir = Join-Path $PSScriptRoot 'dist' }
if (!$StudioExe) { $StudioExe = Join-Path $root 'nirmal-studio\src-tauri\target\release\nirmal-studio.exe' }
if (!$CoreStage) { $CoreStage = Join-Path $root 'packaging\out\nirmal-core-stage' }
if (!$InnoCompiler) {
    $command = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($command) { $InnoCompiler = $command.Source }
    $bases = @()
    if ($env:LOCALAPPDATA) { $bases += (Join-Path $env:LOCALAPPDATA 'Programs') }
    $programFilesX86 = [Environment]::GetFolderPath('ProgramFilesX86')
    if ($programFilesX86) { $bases += $programFilesX86 }
    if ($env:ProgramFiles) { $bases += $env:ProgramFiles }
    foreach ($base in $bases) {
        $candidate = Join-Path $base 'Inno Setup 6\ISCC.exe'
        if (!$InnoCompiler -and (Test-Path -LiteralPath $candidate)) { $InnoCompiler = $candidate }
    }
    if (!$InnoCompiler -and $env:LOCALAPPDATA) {
        $ideInno = Join-Path $env:LOCALAPPDATA 'Programs\Antigravity IDE\resources\app\node_modules\innosetup\bin\ISCC.exe'
        if (Test-Path -LiteralPath $ideInno) { $InnoCompiler = $ideInno }
    }
}
if (!$InnoCompiler -or !(Test-Path -LiteralPath $InnoCompiler -PathType Leaf)) {
    throw 'ISCC.exe is required for a release. For UI verification run compile_bootstrapper.ps1 -SkipInno.'
}
if ($IsPatch -eq 'yes' -and $PatchFromVersion -notmatch '^\d+\.\d+\.\d+$') { throw 'Specify -PatchFromVersion for a patch.' }
foreach ($required in @($StudioExe, "$CoreStage\stage-manifest.json", "$CoreStage\nirmal-core\nirmal\api\server.py")) {
    if (!(Test-Path -LiteralPath $required -PathType Leaf)) { throw "Missing release input: $required" }
}
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
$work = Join-Path $OutputDir ('stage-' + [guid]::NewGuid().ToString('N'))
$spanned = $IncludeRuntime -eq 'yes' -or $IncludeOfflineModels -eq 'yes'
$innoOut = if ($spanned) { Join-Path $OutputDir 'standalone' } else { $work }
[void][IO.Directory]::CreateDirectory($innoOut)
try {
    # The maintenance executable has no nested installer. /BOOTSTRAP=1 prevents recursion.
    & "$PSScriptRoot\compile_bootstrapper.ps1" -SkipInno -OutputDir $work
    foreach ($kind in @('runtime','model')) {
        if (($kind -eq 'runtime' -and $IncludeRuntime -eq 'no') -or ($kind -eq 'model' -and $IncludeOfflineModels -eq 'no')) { continue }
        if (!$PayloadDirectory) { throw 'Provide -PayloadDirectory for a spanned offline build.' }
        $folder = Join-Path $work $kind
        [void][IO.Directory]::CreateDirectory($folder)
        $manifest = Get-Content -LiteralPath "$PSScriptRoot\$kind-assets.json" -Raw -Encoding UTF8 | ConvertFrom-Json
        foreach ($asset in $manifest.assets) {
            $file = Get-Item -LiteralPath (Join-Path $PayloadDirectory $asset.file_name)
            if ($file.Length -ne $asset.size_bytes -or (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash -ne $asset.sha256) {
                throw "Mismatched offline file $($asset.file_name)"
            }
            Copy-Item -LiteralPath $file.FullName -Destination $folder
        }
    }
    $issPath = Join-Path $PSScriptRoot '..\windows\nirmal.iss'
    $issText = Get-Content -LiteralPath $issPath -Raw -Encoding UTF8
    $appVersion = if ($issText -match '#define\s+AppVersion\s+"([^"]+)"') { $Matches[1] } else { throw 'AppVersion not found in nirmal.iss' }
    $setupBaseName = "NirmalStudioSetup-$appVersion-x64"
    $setupExe = Join-Path $innoOut "$setupBaseName.exe"
    $flags = @("/DIncludeRuntime=$IncludeRuntime","/DIncludeOfflineModels=$IncludeOfflineModels","/DIsPatch=$IsPatch",
        "/DPatchFromVersion=$PatchFromVersion","/DStageDir=$work","/DStudioExe=$((Resolve-Path -LiteralPath $StudioExe).Path)",
        "/DCoreStage=$((Resolve-Path -LiteralPath $CoreStage).Path)","/O$innoOut","/F$setupBaseName")
    if ($SignToolCommand) {
        $flags += @('/DSignToolCommand=1', "/SSignToolCommand=$SignToolCommand")
    }
    & $InnoCompiler @flags $issPath
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $setupExe)) { throw "ISCC failed ($LASTEXITCODE)" }
    if ($spanned) {
        Write-Output "Standalone offline installer and required .bin slices: $innoOut"
    } else {
        & "$PSScriptRoot\compile_bootstrapper.ps1" -PayloadPath $setupExe -OutputDir $OutputDir
    }
}
finally {
    if ((Test-Path -LiteralPath $work) -and ((Resolve-Path -LiteralPath $work).Path -eq $work) -and
        ((Split-Path -Parent $work) -eq $OutputDir) -and ((Split-Path -Leaf $work) -match '^stage-[0-9a-f]{32}$')) {
        Remove-Item -LiteralPath $work -Force -Recurse
    }
}
