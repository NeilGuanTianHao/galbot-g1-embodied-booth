param(
    [ValidateSet('live','replay')][string]$Mode='live',
    [ValidateSet('4263','8526','12788')][string]$Step='12788',
    [ValidateSet('auto','cpu')][string]$Device='auto'
)
$ErrorActionPreference='Stop'
ssh.exe -o StrictHostKeyChecking=yes -o ConnectTimeout=8 root@192.168.31.37 /opt/pi05-g1/scripts/put_shadow.sh $Mode.ToLowerInvariant() $Step $Device.ToLowerInvariant()
exit $LASTEXITCODE
