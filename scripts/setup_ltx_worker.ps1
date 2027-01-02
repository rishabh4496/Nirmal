[CmdletBinding()]
param(
    [Parameter()]
    [string]$VenvDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'nirmal-core\.ltx-venv')
)

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($VenvDir)) {
    throw 'VenvDir must be a non-empty path.'
}

$resolvedVenvDir = [System.IO.Path]::GetFullPath($VenvDir)
# Reuse Studio's managed uv first. A standalone install also works on a clean
# Windows machine without the Python launcher, pip or Git.
$tools = Join-Path $env:LOCALAPPDATA 'Nirmal Studio\tools'
$uv = Join-Path $tools 'uv\uv.exe'
if (-not (Test-Path -LiteralPath $uv -PathType Leaf)) {
    $existing = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($existing) {
        $uv = $existing.Source
    } else {
        $tempDir = Join-Path $env:TEMP ([guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tempDir | Out-Null
        try {
            $archive = Join-Path $tempDir 'uv.zip'
            $url = 'https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip'
            $sha256 = '4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f'
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archive
            if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $sha256) {
                throw 'The Windows uv archive failed its SHA-256 check.'
            }
            Expand-Archive -LiteralPath $archive -DestinationPath $tempDir
            New-Item -ItemType Directory -Path (Split-Path -Parent $uv) -Force | Out-Null
            Move-Item -LiteralPath (Join-Path $tempDir 'uv.exe') -Destination $uv
        } finally {
            Remove-Item -LiteralPath $tempDir -Recurse -Force
        }
    }
}

$previousPythonDir = $env:UV_PYTHON_INSTALL_DIR
try {
    if (-not $previousPythonDir) {
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $tools 'python'
    }
    & $uv --no-config venv --managed-python --python 3.12 --allow-existing $resolvedVenvDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create the LTX worker virtual environment (exit $LASTEXITCODE)."
    }
} finally {
    $env:UV_PYTHON_INSTALL_DIR = $previousPythonDir
}

$workerPython = Join-Path $resolvedVenvDir 'Scripts\python.exe'
$packages = @(
    'torch @ https://download-r2.pytorch.org/whl/cu130/torch-2.14.0%2Bcu130-cp312-cp312-win_amd64.whl#sha256=6a20371bf5af2af933a6149e5ec13f7ea7ad506276137dae9386f98d236c02ff'
    'torchvision @ https://download-r2.pytorch.org/whl/cu130/torchvision-0.29.0%2Bcu130-cp312-cp312-win_amd64.whl#sha256=b33bbcaef5227b66de396163b7a8fb4d444072ffcc4d672774c7368db8f3a52a'
    'torchaudio @ https://download-r2.pytorch.org/whl/cu130/torchaudio-2.11.0%2Bcu130-cp312-cp312-win_amd64.whl#sha256=f74949f9ace1e4a6cf9468bdb3211b9cfa0af6ea348125471ac71c8621d6c77d'
    'safetensors==0.8.0'
    'numpy==2.5.5'
    'einops==0.8.2'
    'scipy==1.18.1'
    'accelerate==1.16.0'
    'colour-science==0.4.7'
    'transformers==5.14.1'
    'av==19.1.0'
    'tqdm==4.70.2'
    'pillow==13.0.0'
    'openimageio==3.2.4.0'
    'cloudpickle==3.1.3'
)
& $uv --no-config pip install --python $workerPython @packages
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install LTX worker Python dependencies (exit $LASTEXITCODE)."
}

$ltxRevision = 'f0f2f8607189c78a72420b2b63cb1975b5eca179'
$ltxArchive = "https://github.com/Lightricks/LTX-2/archive/$ltxRevision.zip"
$ltxCore = "ltx-core @ $ltxArchive#subdirectory=packages/ltx-core"
$ltxPipelines = "ltx-pipelines @ $ltxArchive#subdirectory=packages/ltx-pipelines"
& $uv --no-config pip install --python $workerPython --no-deps $ltxCore $ltxPipelines
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install the pinned Lightricks LTX packages (exit $LASTEXITCODE)."
}

$verifyImports = @'
import sys
import accelerate
import einops
import numpy
import scipy
import safetensors
import torch
import ltx_core
import ltx_pipelines
from ltx_core.model.transformer import LTXVideoOnlyModelConfigurator
from ltx_core.model.transformer.model import X0Model
from ltx_pipelines.utils.blocks import ImageConditioner, VideoDecoder
assert sys.version_info[:2] == (3, 12)
assert torch.version.cuda == "13.0", torch.version.cuda
print("LTX worker imports verified")
'@
$verifyImports | & $workerPython -
if ($LASTEXITCODE -ne 0) {
    throw "LTX worker import verification failed (exit $LASTEXITCODE)."
}

Write-Output "NIRMAL_LTX_WORKER_PYTHON=$workerPython"
