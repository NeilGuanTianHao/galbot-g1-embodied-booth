param([switch]$NoWindows)
$ErrorActionPreference='Stop'
$project='/home/louis/workspace/galbot/projects/galbot-toy-service'
$base='http://127.0.0.1:8765'
if ((Test-Path Env:ROBOT_MODE) -and $env:ROBOT_MODE -cne 'mock') { throw 'Only ROBOT_MODE=mock is supported.' }
function Test-ShowcaseBackend {
  try {
    $health=Invoke-RestMethod "$base/api/v1/health" -TimeoutSec 2
    return ($health.service -eq 'galbot-showcase' -and $health.mode -ceq 'mock')
  } catch { return $false }
}
$running = (wsl.exe --list --running --quiet | Out-String) -replace "\x00",""
if ($running -notmatch 'Ubuntu-22.04') { Write-Host 'Starting Ubuntu-22.04...' }
if (!(Test-ShowcaseBackend)) {
  $service=Start-Process wsl.exe -WindowStyle Hidden -PassThru -ArgumentList @('-d','Ubuntu-22.04','-u','louis','--cd',$project,'--','bash','scripts/start_backend.sh')
  for ($i=0; $i -lt 25; $i++){
    Start-Sleep -Milliseconds 500
    if (Test-ShowcaseBackend) { break }
    if ($service.HasExited) { break }
  }
}
if (!(Test-ShowcaseBackend)) { throw 'Backend unavailable. Run bash scripts/start_backend.sh in WSL to inspect startup.' }
if ((Invoke-WebRequest "$base/display" -UseBasicParsing).StatusCode -ne 200) { throw 'Build frontend first.' }
Write-Host "MOCK / SIMULATION   $base/operator   $base/display"
if (!$NoWindows) {
  Start-Process "$base/operator"
  & "$PSScriptRoot/open-public-display.ps1"
}
