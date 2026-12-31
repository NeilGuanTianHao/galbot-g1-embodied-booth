@echo off
chcp 65001 >nul
setlocal
call "%~dp0..\config\g1_env.cmd"
call "%G1_BUNDLE_ROOT%\04_一键启动_全套展台系统.cmd"
endlocal
