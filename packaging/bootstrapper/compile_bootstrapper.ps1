[CmdletBinding()]
param(
    [switch]$SkipInno,
    [string]$PayloadPath,
    [string]$OutputDir,
    [switch]$Tests
)
$ErrorActionPreference = 'Stop'
if (!$OutputDir) { $OutputDir = Join-Path $PSScriptRoot 'dist' }
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (!(Test-Path -LiteralPath $compiler)) { throw "Missing .NET Framework x64 compiler $compiler" }
if (!$SkipInno -and !$PayloadPath) {
    & "$PSScriptRoot\build.ps1" -OutputDir $OutputDir
    return
}
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
[void][IO.Directory]::CreateDirectory($OutputDir)
$framework = Split-Path -Parent $compiler
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..").Path
$target = Join-Path $OutputDir $(if ($Tests) { 'Bootstrapper.Tests.exe' } else { 'NirmalBootstrapper.exe' })
$arguments = @(
    '/nologo','/langversion:5','/codepage:65001','/platform:x64','/optimize+',"/out:$target","/lib:$framework\WPF",
    '/r:System.Net.Http.dll','/r:System.IO.Compression.dll','/r:System.IO.Compression.FileSystem.dll',
    '/r:System.Runtime.Serialization.dll','/r:Microsoft.CSharp.dll','/r:System.Xaml.dll','/r:PresentationCore.dll',
    '/r:PresentationFramework.dll','/r:WindowsBase.dll','/r:UIAutomationTypes.dll','/r:UIAutomationProvider.dll',
    "/win32manifest:$PSScriptRoot\ui\app.manifest","/win32icon:$root\nirmal-studio\src-tauri\icons\icon.ico",
    "/resource:$PSScriptRoot\ui\Theme.xaml,Theme.xaml","/resource:$PSScriptRoot\ui\SetupWindow.xaml,SetupWindow.xaml",
    "/resource:$PSScriptRoot\model-assets.json,model-assets.json","/resource:$PSScriptRoot\runtime-assets.json,runtime-assets.json",
    "/resource:$root\licenses\INSTALLER_LICENSE.txt,license.txt"
)
if ($Tests) {
    $arguments += @('/target:exe','/main:BootstrapperTests',"$PSScriptRoot\tests\*.cs")
} else { $arguments += '/target:winexe' }
if ($PayloadPath) {
    $payload = Get-Item -LiteralPath $PayloadPath
    if ($payload.Length -lt 1024 -or $payload.Length -ge 2GB) { throw 'Use a non-spanned Inno shell payload under 2 GiB.' }
    $arguments += "/resource:$($payload.FullName),app-setup.exe"
} else {
    $arguments += "/resource:$PSScriptRoot\preview.stub,app-setup.exe"
}
$arguments += @("$PSScriptRoot\*.cs","$PSScriptRoot\ui\*.cs")
& $compiler @arguments
if ($LASTEXITCODE -ne 0) { throw "C# compilation failed ($LASTEXITCODE)" }
Write-Output ("Compiled {0} ({1} bytes)" -f $target,(Get-Item -LiteralPath $target).Length)
