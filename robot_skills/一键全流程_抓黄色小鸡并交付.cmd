@echo off
chcp 65001 >nul
setlocal
call "%~dp0..\config\g1_env.cmd"
title Galbot G1 Full Pipeline - Yellow Chick
echo ====================================================================
echo   Galbot G1 Full Doll Delivery Pipeline: YELLOW CHICK
echo   1.Stop Motion -^> 2.Restore Pose -^> 3.B to A -^> 4.SAM3 Calibrated Grasp
echo   5.A to B -^> 6.Right-Arm Pose Delivery -^> 7.Resume Reception Motion
echo ====================================================================
echo.
if not exist "%G1_PY%" (
  echo [ERROR] Python venv missing. Run 00_一键初始化环境.cmd first.
  if not "%G1_NO_PAUSE%"=="1" pause
  exit /b 1
)
"%G1_PY%" -u "%~dp0run_doll_delivery_pipeline.py" --doll chick
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
