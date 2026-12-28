# Creates the repository .venv and installs the Stage 1 core (no AI stack).
# Usage: powershell -ExecutionPolicy Bypass -File scripts\setup_core.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'

if (-not (Test-Path $python)) {
    & py -3.12 -m venv (Join-Path $root '.venv')
    if ($LASTEXITCODE -ne 0) { throw "Python 3.12 venv creation failed ($LASTEXITCODE)" }
}
& $python -m pip install --disable-pip-version-check -e (Join-Path $root 'nirmal-core')
if ($LASTEXITCODE -ne 0) { throw "pip install failed ($LASTEXITCODE)" }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw "pip check failed ($LASTEXITCODE)" }
