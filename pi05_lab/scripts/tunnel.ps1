$ErrorActionPreference = 'Stop'
$target = 'http://127.0.0.1:7860'
if (Get-NetTCPConnection -LocalPort 7860 -State Listen -ErrorAction SilentlyContinue) {
    $service = Invoke-RestMethod -Uri "$target/openapi.json" -TimeoutSec 4
    if ($service.info.title -ne 'PI0.5 LAB') { throw 'Another service occupies port 7860.' }
    Write-Output "PI0.5 LAB is already available at $target"
    return
}
Write-Output "After SSH authentication open $target and keep this window open. Ctrl+C disconnects the tunnel."
ssh.exe -N -T -o ExitOnForwardFailure=yes -o ForwardAgent=no -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=yes -L 127.0.0.1:7860:127.0.0.1:7860 root@192.168.31.37
