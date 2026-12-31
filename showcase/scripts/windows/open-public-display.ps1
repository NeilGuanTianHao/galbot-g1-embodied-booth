param([switch]$CheckOnly)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Windows.Forms
$url='http://127.0.0.1:8765/display'
$screens=[System.Windows.Forms.Screen]::AllScreens
$screens | Select-Object DeviceName,Primary,Bounds | Format-Table | Out-Host
$screen=$screens | Where-Object { !$_.Primary } | Select-Object -First 1
$fallback="Open $url in a separate window. Move to TV with Win+Shift+Arrow, then press F11."
if (!$screen) {
  Write-Warning "No extended display detected. Connect HDMI and choose Win+P > Extend. $fallback"
  if (!$CheckOnly) { Start-Process $url }
  return
}
Write-Host $fallback
if ($CheckOnly) { return }
$browser=@("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe","$env:ProgramFiles\Google\Chrome\Application\chrome.exe","$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe") | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (!$browser) { Start-Process $url; return }
$b=$screen.Bounds
Start-Process -FilePath $browser -ArgumentList @('--new-window',"--window-position=$($b.X),$($b.Y)","--window-size=$($b.Width),$($b.Height)",'--start-fullscreen',$url)
