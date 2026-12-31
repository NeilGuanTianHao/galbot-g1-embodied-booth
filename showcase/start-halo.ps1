param([int]$Port = 8765)
Set-Location $PSScriptRoot
$env:ROBOT_MODE="mock"
$env:SHOWCASE_DATA=Join-Path $PSScriptRoot "data"
& .\.venv\Scripts\python.exe -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port $Port
