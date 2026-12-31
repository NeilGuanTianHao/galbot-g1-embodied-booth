@echo off
chcp 65001 >nul
setlocal
call "%~dp0..\config\g1_env.cmd"
title DM0.5 LAB - Galbot G1 Training Console [%G1_DM05_LOCAL_PORT%]

set "CHECK_ONLY=0"
if /I "%~1"=="--check" set "CHECK_ONLY=1"

echo ====================================================================
echo   DM0.5 LAB · Galbot G1 训练与评估平台
echo   本地访问地址 : http://127.0.0.1:%G1_DM05_LOCAL_PORT%/
echo   远端训练主机 : %G1_GPU_HOST% [/data2/dm05-lab]
echo ====================================================================
echo.

where ssh >nul 2>&1
if errorlevel 1 (
  echo [ERROR] 未检测到 Windows OpenSSH [ssh.exe]，请先启用 Windows OpenSSH 客户端。
  if "%CHECK_ONLY%"=="0" pause
  exit /b 1
)

echo [1/3] 检测并确保远端 DM0.5 LAB 容器与目录服务运行中...
ssh -o BatchMode=yes -o ConnectTimeout=8 %G1_GPU_HOST% "bash /data2/dm05-lab/app/launch.sh"
if errorlevel 1 (
  echo [ERROR] 无法连通 %G1_GPU_HOST% 或启动 /data2/dm05-lab/app/launch.sh 失败！
  echo         请检查局域网连接与免密 SSH 密钥配置。
  if "%CHECK_ONLY%"=="0" pause
  exit /b 1
)

echo [2/3] 检测本地 SSH Unix-Socket 隧道 [127.0.0.1:%G1_DM05_LOCAL_PORT%]...
curl.exe -s --max-time 2 http://127.0.0.1:%G1_DM05_LOCAL_PORT%/api/v1/system >nul 2>&1
if errorlevel 1 (
  echo   正在建立常驻加密隧道 127.0.0.1:%G1_DM05_LOCAL_PORT% -^> /data2/dm05-lab/runs/lab.sock ...
  for /f "tokens=5" %%a in ('netstat -ano ^| findstr "127.0.0.1:%G1_DM05_LOCAL_PORT% " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1
  start "DM05-LAB-Tunnel-%G1_DM05_LOCAL_PORT%" /min cmd /c "ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -L 127.0.0.1:%G1_DM05_LOCAL_PORT%:/data2/dm05-lab/runs/lab.sock %G1_GPU_HOST%"
  timeout /t 2 /nobreak >nul
)

echo [3/3] 校验 DM0.5 LAB 健康状态...
curl.exe -sf --max-time 4 http://127.0.0.1:%G1_DM05_LOCAL_PORT%/api/v1/system
if errorlevel 1 (
  echo.
  echo [ERROR] 隧道连通校验失败！请确认端口 %G1_DM05_LOCAL_PORT% 未被其他程序占用。
  if "%CHECK_ONLY%"=="0" pause
  exit /b 1
)
echo.
echo [OK] DM0.5 LAB 服务连通正常！

if "%CHECK_ONLY%"=="0" (
  start "" "http://127.0.0.1:%G1_DM05_LOCAL_PORT%/"
  echo 已自动打开浏览器：http://127.0.0.1:%G1_DM05_LOCAL_PORT%/
  echo 请勿关闭最小化的隧道窗口 [DM05-LAB-Tunnel-%G1_DM05_LOCAL_PORT%]。
  echo.
  if not "%G1_NO_PAUSE%"=="1" pause
)
endlocal
