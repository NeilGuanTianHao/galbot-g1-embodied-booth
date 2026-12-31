@echo off
chcp 65001 >nul
title Galbot G1 Visual High-Clearance Basket Placement

:menu
cls
echo ========================================================
echo   Galbot G1 Visual High-Clearance Basket Placement
echo   Robot : 192.168.31.167   SAM3 : 192.168.31.37:8001
echo   Order : Folded-High to Delivery Pose to Basket Drop
echo           to Open Gripper to High-Clearance Retreat
echo   Guard : Forearm/Elbow/EE min_z at least 0.930m always!
echo ========================================================
echo   [1] DRY-RUN Verify   (SAM3 Basket + Clearance Check, NO motion)
echo   [2] LIVE Place Doll  (SAM3 Adaptive + Release + Retreat)
echo   [3] LIVE Place Doll  (Fixed Calibrated Pose, NO Vision)
echo   [4] LIVE Delivery Pose Only (Stop at horizontal delivery pose)
echo   [5] Check / Start SAM 3 Server (192.168.31.37:8001 GPU 0)
echo   [0] Exit
echo ========================================================
set "CHOICE="
set /p CHOICE=Select option [0-5]: 

if "%CHOICE%"=="1" goto :dry_run
if "%CHOICE%"=="2" goto :live_vis
if "%CHOICE%"=="3" goto :live_fix
if "%CHOICE%"=="4" goto :live_deliv
if "%CHOICE%"=="5" goto :srv_sam3
if "%CHOICE%"=="0" goto :end
echo Invalid option.
pause
goto :menu

:dry_run
echo.
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :done
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_basket_place.py --dry-run"
goto :done

:live_vis
echo.
echo [1/2] Checking SAM 3 (:8001 GPU 0)...
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :done
echo [2/2] Running LIVE Visual High-Clearance Basket Placement...
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_basket_place.py --live"
goto :done

:live_fix
echo.
echo Running LIVE Fixed-Pose High-Clearance Basket Placement...
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_basket_place.py --live --no-vision"
goto :done

:live_deliv
echo.
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_basket_place.py --live --no-vision --delivery-only"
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
