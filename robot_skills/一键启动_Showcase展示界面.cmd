@echo off
chcp 65001 >nul
setlocal
call "%~dp0..\config\g1_env.cmd"
title Galbot G1 Showcase Display and Operator [8765]
echo ====================================================================
echo   Galbot G1 Showcase Display + Operator Console [8765]
echo ====================================================================
echo.
if not exist "%G1_PY%" (
  call "%G1_BUNDLE_ROOT%\00_一键初始化环境.cmd"
  if not exist "%G1_PY%" exit /b 1
)
"%G1_PY%" -u "%~dp0g1_recover_video.py"
cd /d "%G1_SHOWCASE_DIR%"
set "ROBOT_MODE=mock"
start "" "http://127.0.0.1:%G1_SHOWCASE_PORT%/display"
start "" "http://127.0.0.1:%G1_SHOWCASE_PORT%/operator"
"%G1_PY%" -m uvicorn app.main:create_app --factory --host 0.0.0.0 --port %G1_SHOWCASE_PORT% --no-access-log
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
