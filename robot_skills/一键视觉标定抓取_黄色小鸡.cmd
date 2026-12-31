@echo off
chcp 65001 >nul
title Galbot G1 Visual-Calibrated Yellow Chick Grasp

:menu
cls
echo ========================================================
echo   Galbot G1 Visual-Calibrated Yellow Chick Grasp
echo   Robot : 192.168.31.167   SAM3 : 192.168.31.37:8001
echo   Calib : Taught Relative Offset (-1.60cm, +6.06cm)
echo   Zone  : Right Tray Anti-Eggshell Classification
echo   Flow  : High Hover (+14cm) to Exact Relative Grasp
echo           to 22N Close to Safe Retreat (Hold Doll)
echo ========================================================
echo   [1] DRY-RUN Verify        (SAM3 + IK Check, NO motion)
echo   [2] LIVE Grasp Yellow Chick (Calibrated Relative Pose)
echo   [3] LIVE Grasp Yellow Chick + Place into Basket (Full)
echo   [4] Check / Start SAM 3 Server (192.168.31.37:8001)
echo   [0] Exit
echo ========================================================
set "CHOICE="
set /p CHOICE=Select option [0-4]: 

if "%CHOICE%"=="1" goto :dry_run
if "%CHOICE%"=="2" goto :live_chick
if "%CHOICE%"=="3" goto :live_full
if "%CHOICE%"=="4" goto :srv_sam3
if "%CHOICE%"=="0" goto :end
echo Invalid option.
pause
goto :menu

:dry_run
echo.
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :done
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_chick_grasp.py --dry-run"
goto :done

:live_chick
echo.
echo [1/2] Checking SAM 3 (:8001 GPU 0)...
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :done
echo [2/2] Running LIVE Calibrated Yellow Chick Grasp...
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_chick_grasp.py --live --max-retries 2"
goto :done

:live_full
echo.
echo [1/3] Checking SAM 3 (:8001 GPU 0)...
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :done
echo [2/3] Running LIVE Calibrated Yellow Chick Grasp...
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_chick_grasp.py --live --max-retries 2"
if errorlevel 1 goto :done
echo [3/3] Running LIVE Visual High-Clearance Basket Placement...
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_basket_place.py --live"
goto :done

:srv_sam3
echo.
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
goto :done

:done
echo.
pause
goto :menu

:end
exit /b 0
