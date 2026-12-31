@echo off
chcp 65001 >nul
setlocal
call "%~dp0..\config\g1_env.cmd"
title PI0.5 LAB Data Studio Tunnel [%G1_PI05_LOCAL_PORT%]

echo ====================================================================
echo   PI0.5 LAB 数据工作台 [配套 DM0.5 LAB 原始 MCAP 导入与发布]
echo   本地访问地址 : http://127.0.0.1:%G1_PI05_LOCAL_PORT%/#studio
echo   远端训练主机 : %G1_GPU_HOST%
echo ====================================================================
echo.

curl.exe -s --max-time 2 http://127.0.0.1:%G1_PI05_LOCAL_PORT%/openapi.json >nul 2>&1
if errorlevel 1 (
  echo 正在建立加密隧道 127.0.0.1:%G1_PI05_LOCAL_PORT% -^> 127.0.0.1:7860 ...
  start "PI05-LAB-Tunnel-%G1_PI05_LOCAL_PORT%" /min cmd /c "ssh -NT -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -L 127.0.0.1:%G1_PI05_LOCAL_PORT%:127.0.0.1:7860 %G1_GPU_HOST%"
  timeout /t 2 /nobreak >nul
)

start "" "http://127.0.0.1:%G1_PI05_LOCAL_PORT%/#studio"
echo [OK] 已打开 PI0.5 数据工作台，请勿关闭最小化的隧道窗口。
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
