# Run all tests:  .\scripts\test.ps1   (add -k name to filter)
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:QT_QPA_PLATFORM = "offscreen"
$ocrPython = Join-Path ".venv-ocr" "Scripts\python.exe"
$venvPython = Join-Path ".venv" "Scripts\python.exe"
$python = if (Test-Path $ocrPython) { $ocrPython } elseif (Test-Path $venvPython) { $venvPython } else { "python" }
& $python -m pytest @args
