@echo off
chcp 65001 >nul
setlocal
set "G1_BUNDLE_ROOT=%~dp0"
if "%G1_BUNDLE_ROOT:~-1%"=="\" set "G1_BUNDLE_ROOT=%G1_BUNDLE_ROOT:~0,-1%"
call "%G1_BUNDLE_ROOT%\config\g1_env.cmd"
title 校验 G1 封装包完整性
set "RUN_PY=%G1_PY%"
if not exist "%RUN_PY%" set "RUN_PY=python"
"%RUN_PY%" -u "%G1_SCRIPTS_DIR%\verify_bundle_integrity.py" %*
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
