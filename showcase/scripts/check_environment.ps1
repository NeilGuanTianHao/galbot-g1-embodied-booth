$ErrorActionPreference = 'Stop'
$env:WSL_UTF8 = '1'
function Invoke-LocalCheck {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program returned $LASTEXITCODE" }
}
Get-CimInstance Win32_OperatingSystem | Format-List Caption,Version,BuildNumber,FreePhysicalMemory
Get-CimInstance Win32_ComputerSystem | Format-List Model,HypervisorPresent,TotalPhysicalMemory
Get-NetAdapter | Format-Table Name,Status,LinkSpeed
Get-NetRoute -AddressFamily IPv4 -DestinationPrefix '0.0.0.0/0' | Format-Table InterfaceAlias,NextHop
Get-NetFirewallProfile | Format-Table Name,Enabled
Invoke-LocalCheck nvidia-smi.exe @('--query-gpu=name,memory.total,driver_version','--format=csv')
Invoke-LocalCheck git.exe @('--version')
Invoke-LocalCheck code.cmd @('--version')
Invoke-LocalCheck code.cmd @('--list-extensions','--show-versions')
if (Get-Command codex -ErrorAction SilentlyContinue) {
    codex mcp list --json | ConvertFrom-Json | ForEach-Object { $_ } | Select-Object name,enabled | Format-Table
}
Invoke-LocalCheck wsl.exe @('--version')
Invoke-LocalCheck wsl.exe @('-l','-v')
Invoke-LocalCheck wsl.exe @('-d','Ubuntu-22.04','-u','louis','--cd','/home/louis/workspace/galbot/projects/galbot-toy-service','--exec','bash','scripts/check_environment.sh')
