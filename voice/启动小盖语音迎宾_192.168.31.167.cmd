@echo off
chcp 65001 >nul
setlocal
call "%~dp0..\config\g1_env.cmd"
title Start Xiaogai Upper-Body Reception on Robot
echo ====================================================================
echo   Starting Xiaogai Upper-Body Reception [%G1_ROBOT_HOST%:8799]
echo ====================================================================
echo.
ssh -o BatchMode=yes -o ConnectTimeout=8 %G1_ROBOT_HOST% "setsid -f bash /home/galbot/g1_tools/start_xiaogai_reception.sh </dev/null >/tmp/g1_upper_body_reception.log 2>&1; sleep 2; curl -s --max-time 3 http://127.0.0.1:8799/status || echo WAIT_8799"
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
