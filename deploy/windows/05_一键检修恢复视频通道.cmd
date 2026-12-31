@echo off
chcp 65001 >nul
setlocal
set "G1_BUNDLE_ROOT=%~dp0"
if "%G1_BUNDLE_ROOT:~-1%"=="\" set "G1_BUNDLE_ROOT=%G1_BUNDLE_ROOT:~0,-1%"
call "%G1_BUNDLE_ROOT%\config\g1_env.cmd"
call "%G1_SCRIPTS_DIR%\一键检修恢复视频通道.cmd" %*
endlocal
