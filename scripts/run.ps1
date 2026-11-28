param([switch]$Ocr)

# Start the app; use the OCR environment automatically when it is installed.
Set-Location (Split-Path $PSScriptRoot -Parent)
$ocrPython = Join-Path ".venv-ocr" "Scripts\python.exe"
$venvName = if ($Ocr -or (Test-Path $ocrPython)) { ".venv-ocr" } else { ".venv" }
$python = Join-Path $venvName "Scripts\python.exe"
if (-not (Test-Path $python)) {
    if ($Ocr) {
        throw "OCR environment not found. Create it with .\scripts\setup.ps1 -WithOcr."
    }
    throw "Application environment not found. Create it with .\scripts\setup.ps1."
}
& $python -m privarcy
