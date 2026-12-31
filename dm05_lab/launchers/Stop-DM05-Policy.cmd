@echo off
chcp 65001 >nul
setlocal
if exist "%~dp0..\config\g1_env.cmd" call "%~dp0..\config\g1_env.cmd"

set "HOST=%G1_GPU_IP%"
if "%HOST%"=="" set "HOST=192.168.31.37"
set "USER=%G1_GPU_USER%"
if "%USER%"=="" set "USER=root"
set "PORT=%G1_DM05_POLICY_PORT%"
if "%PORT%"=="" set "PORT=7891"

if not "%~1"=="" set "PORT=%~1"

echo ============================================================
echo   DM0.5-G1 策略推理服务 - 一键停止 (端口 %PORT%)
echo ============================================================
echo.

REM Uses passwordless SSH key authentication (configure ~/.ssh/id_ed25519)

ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 %USER%@%HOST% "/data2/dm05-lab/start_dm05_policy.sh stop --port %PORT%"

echo.
if not defined DM05_NO_PAUSE pause
endlocal
