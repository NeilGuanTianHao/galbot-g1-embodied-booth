@echo off
chcp 65001 >nul
setlocal
call "%~dp0..\config\g1_env.cmd"
call "%G1_BUNDLE_ROOT%\02_启动_G1操作台与观众展示屏.cmd"
endlocal
