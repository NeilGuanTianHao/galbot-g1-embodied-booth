@echo off
chcp 65001 >nul
setlocal
call "%~dp0..\config\g1_env.cmd"
title Xiaogai Standalone Voice Console [8788]
if not exist "%G1_PY%" (
  call "%G1_BUNDLE_ROOT%\00_一键初始化环境.cmd"
  if not exist "%G1_PY%" exit /b 1
)
cd /d "%G1_VOICE_DIR%"
start "" "http://127.0.0.1:%G1_VOICE_PORT%/"
"%G1_PY%" "%VOICE_SCRIPT_PATH%"
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
