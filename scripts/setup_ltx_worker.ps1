[CmdletBinding()]
param(
    [Parameter()]
    [string]$VenvDir = (Join-Path $env:LOCALAPPDATA 'Nirmal\ltx-worker-venv')
)

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($VenvDir)) {
    throw 'VenvDir must be a non-empty path.'
}

$resolvedVenvDir = [System.IO.Path]::GetFullPath($VenvDir)
$pythonCommand = $null
$launcher = Get-Command 'py.exe' -ErrorAction SilentlyContinue
if ($null -ne $launcher) {
    $candidate = & $launcher.Source -3.12 -c 'import sys; print(sys.executable)'
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace(($candidate | Out-String).Trim())) {
        $pythonCommand = ($candidate | Out-String).Trim()
    }
}

if ($null -eq $pythonCommand) {
    foreach ($name in @('python3.12.exe', 'python.exe')) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($null -eq $command) {
            continue
        }
        $candidate = & $command.Source -c 'import sys; print(sys.executable if sys.version_info[:2] == (3, 12) else "")'
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace(($candidate | Out-String).Trim())) {
            $pythonCommand = ($candidate | Out-String).Trim()
            break
        }
    }
}

if ($null -eq $pythonCommand) {
    throw 'Python 3.12 was not found. Install Python 3.12 or make the py launcher available.'
}

& $pythonCommand -m venv $resolvedVenvDir
if ($LASTEXITCODE -ne 0) {
    throw "Failed to create the LTX worker virtual environment (exit $LASTEXITCODE)."
}

$workerPython = Join-Path $resolvedVenvDir 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $workerPython -PathType Leaf)) {
    throw "The virtual environment did not create its Python executable: $workerPython"
}

& $workerPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to update pip in the LTX worker environment (exit $LASTEXITCODE)."
}

& $workerPython -m pip install `
    --extra-index-url 'https://download.pytorch.org/whl/cu130' `
    'torch==2.14.0+cu130' `
    'torchvision==0.29.0+cu130' `
    'torchaudio==2.14.0+cu130'
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install the CUDA 13.0 PyTorch wheel (exit $LASTEXITCODE)."
}

& $workerPython -m pip install `
    'safetensors==0.8.0' `
    'numpy==2.5.5' `
    'einops' `
    'scipy' `
    'accelerate' `
    'colour-science' `
    'transformers>=5.8.0,<5.15' `
    'av' `
    'tqdm' `
    'pillow' `
    'openimageio' `
    'cloudpickle>=3.1'
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install LTX worker Python dependencies (exit $LASTEXITCODE)."
}

$ltxRevision = 'f0f2f8607189c78a72420b2b63cb1975b5eca179'
$ltxCore = "ltx-core @ git+https://github.com/Lightricks/LTX-2.git@$ltxRevision#subdirectory=packages/ltx-core"
$ltxPipelines = "ltx-pipelines @ git+https://github.com/Lightricks/LTX-2.git@$ltxRevision#subdirectory=packages/ltx-pipelines"
& $workerPython -m pip install --no-deps $ltxCore $ltxPipelines
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install the pinned Lightricks LTX packages (exit $LASTEXITCODE)."
}

$verifyImports = @'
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
$verifyImports = "import sys`n" + $verifyImports
& $workerPython -c $verifyImports
if ($LASTEXITCODE -ne 0) {
    throw "LTX worker import verification failed (exit $LASTEXITCODE)."
}

Write-Output "NIRMAL_LTX_WORKER_PYTHON=$workerPython"
