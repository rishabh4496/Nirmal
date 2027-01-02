[CmdletBinding()]
param([switch]$SkipShots)
$ErrorActionPreference = 'Stop'
$source = Split-Path -Parent $PSScriptRoot
$work = Join-Path $source ('dist\test-' + [guid]::NewGuid().ToString('N'))
try {
    & "$source\compile_bootstrapper.ps1" -SkipInno -Tests -OutputDir $work
    & "$work\Bootstrapper.Tests.exe" $work
    if ($LASTEXITCODE -ne 0) { throw "Bootstrapper tests failed ($LASTEXITCODE)" }
    $bundle = Get-ChildItem -LiteralPath $work -Directory -Filter 'NirmalOnlineSetup-*-offline-*' | Select-Object -First 1
    if (!$bundle) { throw 'The offline fixture was not created.' }
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$source\..\validate_windows_assets.ps1" -Mode offline-bundle -StagingDirectory $bundle.FullName
    if ($LASTEXITCODE -ne 0) { throw "Offline cache validation failed ($LASTEXITCODE)" }
    if (!$SkipShots) {
        & "$source\compile_bootstrapper.ps1" -SkipInno -OutputDir $work
        $shots = Join-Path $work 'shots'
        $process = Start-Process -FilePath "$work\NirmalBootstrapper.exe" -ArgumentList ('"--ui-shots=' + $shots + '"') -WindowStyle Hidden -PassThru -Wait
        if ($process.ExitCode -ne 0) { throw "Screenshot run failed ($($process.ExitCode)). $(Get-Content "$shots\error.txt" -Raw)" }
        Add-Type -AssemblyName System.Drawing
        $images = @(Get-ChildItem -LiteralPath $shots -Filter '*.png' -File)
        foreach ($name in @('01-welcome','02-options','03-options-extras','05-installing','08-error','10-finished')) {
            foreach ($size in @('100','150','200','small')) {
                if (!(Test-Path -LiteralPath "$shots\$name@$size.png")) { throw "Missing $name@$size" }
            }
        }
        if ($images.Count -lt 30 -or !(Test-Path -LiteralPath "$shots\06-cancel.png")) { throw 'Incomplete UI export' }
        foreach ($image in $images) {
            $bitmap = [Drawing.Image]::FromFile($image.FullName)
            try {
                if ($image.Length -lt 4096 -or $bitmap.Width -lt 760 -or $bitmap.Height -lt 480) { throw "Bad PNG: $image" }
                if ($image.Name -like '*@small.png' -and ($bitmap.Width -ne 760 -or $bitmap.Height -ne 480)) { throw "Unexpected small window: $image" }
            } finally { $bitmap.Dispose() }
        }
        Write-Output "PASS decoded $($images.Count) WPF screenshots at 100%, 150%, 200% and 760x480"
    }
}
finally {
    if ((Test-Path -LiteralPath $work) -and (Resolve-Path -LiteralPath $work).Path -eq $work -and
        (Split-Path -Parent $work) -eq (Join-Path $source 'dist') -and (Split-Path -Leaf $work) -match '^test-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $work -Force -Recurse
    }
}
