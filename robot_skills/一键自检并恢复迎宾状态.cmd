@echo off
chcp 65001 >nul
setlocal
call "%~dp0..\config\g1_env.cmd"
title Galbot G1 Self-Check and Reception Recovery
if not exist "%G1_PY%" (
  echo [ERROR] Python venv missing. Run 00_一键初始化环境.cmd first.
  if not "%G1_NO_PAUSE%"=="1" pause
  exit /b 1
)
"%G1_PY%" -u "%~dp0g1_selfcheck_and_recover.py"
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
