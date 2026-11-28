param([switch]$WithOcr)

# One-time setup on Windows (PowerShell):  .\scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$venvName = if ($WithOcr) { ".venv-ocr" } else { ".venv" }
$python = Join-Path $venvName "Scripts\python.exe"
if ($WithOcr) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw "The Python launcher is required for the OCR environment. Install Python 3.12, then rerun this script."
    }
    if (-not (Test-Path $python)) {
        py -3.12 -m venv $venvName
        if ($LASTEXITCODE -ne 0) { throw "Could not create the Python 3.12 OCR environment." }
    }
    if (-not (Test-Path $python)) {
        throw "Python 3.12 was not found. Install Python 3.12, then rerun .\scripts\setup.ps1 -WithOcr."
    }
    $version = (& $python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
    if ($version -ne "3.12") {
        throw "$venvName uses Python $version, not 3.12. Remove or rename that environment before retrying."
    }
} elseif (-not (Test-Path $python)) {
    python -m venv $venvName
}

& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Could not upgrade pip in $venvName." }
$extras = if ($WithOcr) { ".[dev,ocr,face]" } else { ".[dev]" }
& $python -m pip install -e $extras
if ($LASTEXITCODE -ne 0) { throw "Could not install project dependencies in $venvName." }
Write-Host "Done. Put best.pt in .\models\ then run .\scripts\run.ps1$(if ($WithOcr) { ' -Ocr' } else { '' })"
