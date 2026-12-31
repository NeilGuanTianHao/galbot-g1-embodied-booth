$ErrorActionPreference='Stop'
wsl.exe -d Ubuntu-22.04 -u louis --cd /home/louis/workspace/galbot/projects/galbot-toy-service -- bash scripts/stop_dev.sh
if ($LASTEXITCODE -ne 0) { throw "Could not stop showcase." }
