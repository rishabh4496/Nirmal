#Requires -Version 5.1
<#
.SYNOPSIS
Creates Nirmal's isolated Python 3.12 environment with the Windows AI extras.

.DESCRIPTION
Uses only Nirmal's own .venv, uv cache, Python install directory, and model folders.
The optional CPU-only mode skips TensorRT and Triton. The checked-in lock still pins
the CUDA 13.0 PyTorch wheels, which can run CPU inference when no NVIDIA GPU exists.

.EXAMPLE
pwsh -File scripts/bootstrap_cuda_env.ps1

.EXAMPLE
pwsh -File scripts/bootstrap_cuda_env.ps1 -CpuOnly -DownloadModels

.EXAMPLE
pwsh -File scripts/bootstrap_cuda_env.ps1 -AdoptKukkiriRoot
#>
[CmdletBinding()]
param(
    [switch]$CpuOnly,
    [switch]$DownloadModels,
    [switch]$AdoptKukkiriRoot,
    [switch]$RecreateVenv,
    [string]$KukkiriModelsRoot = 'F:\kukkiri\models'
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'bootstrap_cuda_env.ps1 is for Windows 11.'
}

$projectRoot = Split-Path -Parent $PSScriptRoot
$coreDir = Join-Path $projectRoot 'nirmal-core'
$venvDir = Join-Path $projectRoot '.venv'
$venvPython = Join-Path $venvDir 'Scripts\python.exe'
$uvCacheDir = Join-Path $projectRoot '.uv-cache'
$uvPythonDir = Join-Path $projectRoot '.uv-python'

if (-not (Test-Path -LiteralPath (Join-Path $coreDir 'pyproject.toml') -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $coreDir 'uv.lock') -PathType Leaf)) {
    throw "nirmal-core/pyproject.toml and uv.lock must exist under '$projectRoot'."
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$FailureMessage
    )
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit code $LASTEXITCODE)"
    }
}

function Get-PythonLauncher {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $launcher) {
        return $launcher.Source
    }
    return $null
}

function Test-Python312X64 {
    param([Parameter(Mandatory = $true)][string]$Launcher)
    try {
        $output = & $Launcher -3.12 -c "import struct,sys; print('{}.{}.{}|{}'.format(*sys.version_info[:3], struct.calcsize('P') * 8))" 2>$null
        if ($LASTEXITCODE -ne 0) {
            return $null
        }
        $value = ($output | Select-Object -Last 1).ToString().Trim()
        if ($value -match '^3\.12\.\d+\|64$') {
            return $value.Split('|')[0]
        }
    }
    catch {
        return $null
    }
    return $null
}

$pythonLauncher = Get-PythonLauncher
$pythonVersion = if ($null -ne $pythonLauncher) { Test-Python312X64 -Launcher $pythonLauncher } else { $null }
if ($null -eq $pythonVersion) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($null -eq $winget) {
        throw '64-bit Python 3.12 is not installed, and winget is unavailable. Install Python 3.12 x64 and rerun this script.'
    }
    Write-Host 'Installing Python 3.12 x64 for the current user with winget...'
    Invoke-Checked -FilePath $winget.Source -Arguments @(
        'install', '--exact', '--id', 'Python.Python.3.12', '--scope', 'user', '--silent',
        '--accept-source-agreements', '--accept-package-agreements'
    ) -FailureMessage 'Python 3.12 x64 installation failed'
    $pythonLauncher = Get-PythonLauncher
    if ($null -eq $pythonLauncher) {
        $candidateLauncher = Join-Path $env:LOCALAPPDATA 'Programs\Python\Launcher\py.exe'
        if (Test-Path -LiteralPath $candidateLauncher -PathType Leaf) {
            $pythonLauncher = $candidateLauncher
        }
    }
    if ($null -eq $pythonLauncher) {
        throw 'Python installation completed, but the Python launcher could not be found. Open a new terminal and rerun this script.'
    }
    $pythonVersion = Test-Python312X64 -Launcher $pythonLauncher
    if ($null -eq $pythonVersion) {
        throw 'Python 3.12 x64 is still unavailable after installation. Open a new terminal and rerun this script.'
    }
}
Write-Host "Verified Python $pythonVersion (64-bit) through the Windows Python launcher."

$uvCommand = Get-Command uv -ErrorAction SilentlyContinue
if ($null -eq $uvCommand) {
    Write-Host 'Installing uv into Python 3.12 user scripts (outside all existing app environments)...'
    Invoke-Checked -FilePath $pythonLauncher -Arguments @('-3.12', '-m', 'pip', 'install', '--user', 'uv') -FailureMessage 'uv installation failed'
    $pythonScripts = & $pythonLauncher -3.12 -c "import sysconfig; print(sysconfig.get_path('scripts', scheme='nt_user'))"
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace(($pythonScripts | Select-Object -Last 1))) {
        throw 'Could not resolve the Python 3.12 user scripts directory after installing uv.'
    }
    $pythonScripts = ($pythonScripts | Select-Object -Last 1).ToString().Trim()
    $env:PATH = "$pythonScripts;$env:PATH"
    $uvCommand = Get-Command uv -ErrorAction SilentlyContinue
}
if ($null -eq $uvCommand) {
    throw 'uv is unavailable after installation. Open a new terminal and rerun this script.'
}
$uvPath = $uvCommand.Source
Invoke-Checked -FilePath $uvPath -Arguments @('--version') -FailureMessage 'uv could not start'

if ($AdoptKukkiriRoot) {
    $kukkiriItem = Get-Item -LiteralPath $KukkiriModelsRoot -Force -ErrorAction SilentlyContinue
    if ($null -eq $kukkiriItem -or -not $kukkiriItem.PSIsContainer) {
        throw "Kukkiri model directory was not found: $KukkiriModelsRoot"
    }
    $nirmalModels = Join-Path $coreDir 'models'
    $adoptionLink = Join-Path $nirmalModels 'kukkiri'
    New-Item -ItemType Directory -Path $nirmalModels -Force | Out-Null
    if (Test-Path -LiteralPath $adoptionLink) {
        $linkItem = Get-Item -LiteralPath $adoptionLink -Force
        if ($linkItem.LinkType -eq 'Junction' -and
            [string]::Equals([System.IO.Path]::GetFullPath($linkItem.Target), [System.IO.Path]::GetFullPath($KukkiriModelsRoot), [System.StringComparison]::OrdinalIgnoreCase)) {
            Write-Host "Kukkiri model link already exists: $adoptionLink"
        } else {
            throw "Refusing to replace an existing Nirmal model path: $adoptionLink"
        }
    } else {
        New-Item -ItemType Junction -Path $adoptionLink -Target $KukkiriModelsRoot | Out-Null
        Write-Host "Linked the read-only Nirmal model view to $KukkiriModelsRoot at $adoptionLink"
    }
    Write-Host 'This option links only the model directory; it does not access or modify Kukkiri or Pinokio Python environments.'
}

$savedEnvironment = @{}
foreach ($name in @('UV_NO_CONFIG', 'UV_PROJECT_ENVIRONMENT', 'UV_CACHE_DIR', 'UV_PYTHON_INSTALL_DIR', 'PYTHONNOUSERSITE')) {
    $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    $env:UV_NO_CONFIG = '1'
    $env:UV_PROJECT_ENVIRONMENT = $venvDir
    $env:UV_CACHE_DIR = $uvCacheDir
    $env:UV_PYTHON_INSTALL_DIR = $uvPythonDir
    $env:PYTHONNOUSERSITE = '1'

    if (-not (Test-Path -LiteralPath $venvDir -PathType Container) -or $RecreateVenv) {
        $venvArgs = @('venv', '--python', '3.12')
        if ($RecreateVenv) {
            $venvArgs += '--clear'
        }
        $venvArgs += $venvDir
        Write-Host "Creating Nirmal's isolated environment at $venvDir..."
        Invoke-Checked -FilePath $uvPath -Arguments $venvArgs -FailureMessage 'uv could not create Nirmal .venv'
    } else {
        Write-Host "Reusing existing Nirmal environment at $venvDir (pass -RecreateVenv to clear and rebuild)."
    }

    $extras = @('detect', 'video', 'upscale', 'subtitle')
    if (-not $CpuOnly) {
        $extras += 'cuda-windows'
    } else {
        Write-Host 'CPU-only fallback selected: skipping cuda-windows (TensorRT and Triton). The locked PyTorch build is CUDA-enabled but supports CPU inference.'
    }
    $syncArguments = @('sync', '--locked', '--no-editable', '--no-dev')
    foreach ($extra in $extras) {
        $syncArguments += @('--extra', $extra)
    }
    Write-Host "Installing locked extras: $($extras -join ', ')"
    Push-Location -LiteralPath $coreDir
    try {
        Invoke-Checked -FilePath $uvPath -Arguments $syncArguments -FailureMessage 'uv sync failed'
    }
    finally {
        Pop-Location
    }
} finally {
    foreach ($name in $savedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name], 'Process')
    }
}

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "Nirmal's isolated Python executable was not created: $venvPython"
}
'import struct,sys; assert sys.version_info[:2] == (3, 12); assert struct.calcsize("P") * 8 == 64; print(sys.version)' | & $venvPython -
if ($LASTEXITCODE -ne 0) {
    throw "Nirmal .venv failed its Python 3.12 x64 probe (exit code $LASTEXITCODE)"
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
$ortDistributionCheck | & $venvPython -
if ($LASTEXITCODE -ne 0) {
    throw "ONNX Runtime CPU/GPU distribution conflict detected (exit code $LASTEXITCODE)"
}

if ($DownloadModels) {
    $subtitleTarget = Join-Path $coreDir 'models\subtitles\faster-whisper-small'
    $subtitleCode = @'
import hashlib, os, shutil, sys, tempfile
from pathlib import Path
from nirmal.subtitles import engine
from nirmal.subtitles.download import download_checkpoint

target = Path(sys.argv[1])
target.parent.mkdir(parents=True, exist_ok=True)
sizes = {
    "README.md": 1998,
    "config.json": 2370,
    "model.bin": 483546902,
    "tokenizer.json": 2203239,
    "vocabulary.txt": 459861,
}
def verify(root):
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"Subtitle checkpoint is not a regular directory: {root}")
    invalid = engine._validate_local_checkpoint(root)
    if invalid is not None:
        raise RuntimeError(f"Subtitle checkpoint failed Nirmal readiness validation: {invalid[1]}")
    for name, expected_hash in engine._PINNED_FILE_SHA256:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"Pinned subtitle file is missing or unsafe: {path}")
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        if hasher.hexdigest() != expected_hash or path.stat().st_size != sizes[name]:
            raise RuntimeError(f"Subtitle file failed size or SHA-256 verification: {name}")
    if (root / "nirmal-revision.txt").read_text(encoding="utf-8").strip() != engine.UPSTREAM_REVISION:
        raise RuntimeError("Subtitle checkpoint revision marker does not match Nirmal's pin")

if os.path.lexists(target):
    verify(target)
    print(f"Verified existing subtitle checkpoint: {target}")
else:
    with tempfile.TemporaryDirectory(prefix=".nirmal-subtitle-", dir=target.parent) as temp:
        result = download_checkpoint(model_root=temp)
        if not result.ready or result.model_path is None:
            raise RuntimeError(f"Nirmal subtitle downloader failed: {result.reason}")
        verify(result.model_path)
        try:
            os.rename(result.model_path, target)
        except FileExistsError:
            verify(target)
        print(f"Downloaded and verified subtitle checkpoint: {target}")
'@
    $subtitleCode | & $venvPython - $subtitleTarget
    if ($LASTEXITCODE -ne 0) {
        throw "Verified faster-whisper-small download failed (exit code $LASTEXITCODE)"
    }

    $upscaleTarget = Join-Path $coreDir 'models\upscale'
    $upscaleCode = @'
import hashlib, importlib, inspect, os, shutil, sys, tempfile, urllib.request
from pathlib import Path

pins = (
    {
        "model_id": "fast.realesrgan-x4plus",
        "repository": "Comfy-Org/Real-ESRGAN",
        "revision": "5fd49b7b278836f48af63ecd314d0f98ab336105",
        "filename": "RealESRGAN_x4plus.safetensors",
        "size": 66857836,
        "sha256": "37f9a931c215f040aa6d50f711f2cb115f713c46df1d0d6469a8bd7bfe9a60bb",
        "license": "BSD-3-Clause",
    },
    {
        "model_id": "fast.span",
        "repository": "Phips/4xNomosUni_span_multijpg",
        "revision": "eb7c9845fb088203dcc9b5d94735c2a5f6b6213a",
        "filename": "4xNomosUni_span_multijpg.safetensors",
        "size": 4492232,
        "sha256": "3bedff643a1ba51b12e0174ebca62649a930ae3e7b0868be9706d8659d4d32a2",
        "license": "CC-BY-4.0",
    },
    {
        "model_id": "fast.realplksr",
        "repository": "xocialize/4x_webphoto_realplksr",
        "revision": "78bd813463479cd151a078d60474ebc11d837cab",
        "filename": "4x_webphoto_realplksr.safetensors",
        "size": 29590616,
        "sha256": "6bbd7a8f87f1b3b214b93bbb2d06ea966354342ad10f33295f60bfc8f9c5a47e",
        "license": "Apache-2.0",
    },
)

target_root = Path(sys.argv[1])
target_root.mkdir(parents=True, exist_ok=True)

class HttpsRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        if not new_url.lower().startswith("https://"):
            raise RuntimeError("Refusing a non-HTTPS model download redirect")
        return super().redirect_request(request, file_pointer, code, message, headers, new_url)

def verify(path, pin):
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"Model artifact is missing or unsafe: {path}")
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
            count += len(chunk)
    if count != pin["size"] or digest.hexdigest() != pin["sha256"]:
        raise RuntimeError(f"Size or SHA-256 mismatch for {pin['filename']}; existing bytes were left untouched")

def try_nirmal_upscale_download(pin, staging_root):
    try:
        module = importlib.import_module("nirmal.upscale.download")
    except ModuleNotFoundError as exc:
        if exc.name in ("nirmal.upscale.download", "nirmal.upscale"):
            return False
        raise
    names = ("download_artifact", "download_pinned_model", "download_verified_model", "download_model", "download_checkpoint")
    function = next((getattr(module, name, None) for name in names if callable(getattr(module, name, None))), None)
    if function is None:
        return False
    supplied = {
        "model_id": pin["model_id"], "checkpoint": pin["model_id"],
        "repository": pin["repository"], "source_repository": pin["repository"],
        "revision": pin["revision"], "pinned_revision": pin["revision"],
        "filename": pin["filename"], "artifact_filename": pin["filename"],
        "expected_bytes": pin["size"], "size": pin["size"], "sha256": pin["sha256"],
        "model_root": staging_root, "weights_root": staging_root, "destination": staging_root,
        "destination_root": staging_root, "output_dir": staging_root,
    }
    signature = inspect.signature(function)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
        kwargs = supplied
    else:
        kwargs = {name: supplied[name] for name in signature.parameters if name in supplied}
    missing = [
        name for name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        and name not in kwargs
    ]
    if missing or any(parameter.kind == inspect.Parameter.POSITIONAL_ONLY for parameter in signature.parameters.values()):
        return False
    if not any(name in kwargs for name in ("model_root", "weights_root", "destination", "destination_root", "output_dir")):
        return False
    result = function(**kwargs)
    if hasattr(result, "ready") and not result.ready:
        raise RuntimeError(f"Nirmal upscaler downloader failed for {pin['filename']}: {result}")
    candidates = [staging_root / pin["filename"]]
    for attribute in ("model_path", "artifact_path", "path"):
        value = getattr(result, attribute, None)
        if isinstance(value, (str, os.PathLike)):
            candidates.append(Path(value))
    staging_resolved = staging_root.resolve()
    selected = None
    for path in candidates:
        try:
            path.resolve().relative_to(staging_resolved)
        except (OSError, ValueError):
            continue
        if path.is_file() and not path.is_symlink():
            selected = path
            break
    if selected is not None and selected != staging_root / pin["filename"]:
        os.replace(selected, staging_root / pin["filename"])
    return True

opener = urllib.request.build_opener(HttpsRedirects)
for pin in pins:
    final_path = target_root / pin["filename"]
    if os.path.lexists(final_path):
        verify(final_path, pin)
        print(f"Verified existing {pin['filename']} ({pin['license']})")
        continue
    with tempfile.TemporaryDirectory(prefix=".nirmal-upscale-", dir=target_root) as temp:
        staging_root = Path(temp)
        used_nirmal_downloader = try_nirmal_upscale_download(pin, staging_root)
        staged_path = staging_root / pin["filename"]
        if not used_nirmal_downloader:
            url = f"https://huggingface.co/{pin['repository']}/resolve/{pin['revision']}/{pin['filename']}?download=true"
            request = urllib.request.Request(url, headers={"User-Agent": "Nirmal-bootstrap/1.0"})
            part = staging_root / (pin["filename"] + ".part")
            digest = hashlib.sha256()
            count = 0
            with opener.open(request, timeout=60) as response, part.open("xb") as output:
                if not response.geturl().lower().startswith("https://"):
                    raise RuntimeError("Refusing a non-HTTPS model download URL")
                length = response.headers.get("Content-Length")
                if length is not None and length.isdigit() and int(length) != pin["size"]:
                    raise RuntimeError(f"Content-Length mismatch for {pin['filename']}")
                for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                    output.write(chunk)
                    digest.update(chunk)
                    count += len(chunk)
            if count != pin["size"] or digest.hexdigest() != pin["sha256"]:
                raise RuntimeError(f"Size or SHA-256 mismatch for {pin['filename']}; artifact was not installed")
            os.replace(part, staged_path)
        verify(staged_path, pin)
        try:
            os.rename(staged_path, final_path)
        except FileExistsError:
            verify(final_path, pin)
        print(f"Downloaded and verified {pin['filename']} ({pin['license']})")
'@
    $upscaleCode | & $venvPython - $upscaleTarget
    if ($LASTEXITCODE -ne 0) {
        throw "Verified upscaler model download failed (exit code $LASTEXITCODE)"
    }
}

Write-Host "Nirmal bootstrap complete. Python: $venvPython"
Write-Host "Locked extras: $($extras -join ', ')"
if ($DownloadModels) {
    Write-Host "Verified models: $(Join-Path $coreDir 'models')"
}
