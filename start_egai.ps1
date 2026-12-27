# Windows startup script for Engineering Graphics AI (uses the project .venv)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Error "Virtual environment not found at .\.venv\Scripts\python.exe"
}
Write-Host "Starting EG-AI server at http://127.0.0.1:8000 ..."
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
