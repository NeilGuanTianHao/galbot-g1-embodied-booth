@echo off
chcp 65001 >nul
setlocal
call "%~dp0..\config\g1_env.cmd"
title Stop Xiaogai Upper-Body Reception on Robot
echo ====================================================================
echo   Stopping Xiaogai Upper-Body Reception [%G1_ROBOT_HOST%]
echo ====================================================================
echo.
ssh -o BatchMode=yes -o ConnectTimeout=8 %G1_ROBOT_HOST% "pkill -f '[g]1_upper_body_reception' 2>/dev/null || true; pkill -f '[g]albot_reception' 2>/dev/null || true; sleep 0.6; pkill -9 -f '[g]1_upper_body_reception' 2>/dev/null || true; echo RECEPTION_STOPPED"
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
