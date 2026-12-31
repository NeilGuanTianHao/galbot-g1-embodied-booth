@echo off
chcp 65001 >nul
title Galbot G1 Visual-Calibrated 3-in-1 Grasp and Basket Place

:menu
cls
echo ============================================================
echo   Galbot G1 Visual-Calibrated 3-in-1 Grasp and Place Studio
echo   Robot : 192.168.31.167   SAM3 : 192.168.31.37:8001 (GPU 0)
echo   Mode  : Calibrated Relative Pose + 3-Way OR Grasp Verify
echo           + Near-2-Rows Priority + Row2 (+3cm) + High Retreat
echo ============================================================
echo   [1] LIVE Grasp Blue Cow      (Calibrated Relative Pose)
echo   [2] LIVE Grasp Red Tiger     (Calibrated Relative Pose)
echo   [3] LIVE Grasp Yellow Chick  (3-Pose Auto: Stand/Supine/Side)
echo   ----------------------------------------------------------
echo   [4] FULL LOOP: Grasp Blue Cow     + Place into Basket
echo   [5] FULL LOOP: Grasp Red Tiger    + Place into Basket
echo   [6] FULL LOOP: Grasp Yellow Chick + Place into Basket
echo   [7] PLACE ONLY: Visual Adaptive Place into Basket
echo   ----------------------------------------------------------
echo   [8] DRY-RUN Verify All 3 Toys (NO motion)
echo   [9] Check / Start SAM 3 Server (192.168.31.37:8001)
echo   [0] Exit
echo ============================================================
set "CHOICE="
set /p CHOICE=Select option [0-9]: 

if "%CHOICE%"=="1" (set "TASK=cow"   & set "DO_PLACE=0" & goto :run_grasp)
if "%CHOICE%"=="2" (set "TASK=tiger" & set "DO_PLACE=0" & goto :run_grasp)
if "%CHOICE%"=="3" (set "TASK=chick" & set "DO_PLACE=0" & goto :run_grasp)
if "%CHOICE%"=="4" (set "TASK=cow"   & set "DO_PLACE=1" & goto :run_grasp)
if "%CHOICE%"=="5" (set "TASK=tiger" & set "DO_PLACE=1" & goto :run_grasp)
if "%CHOICE%"=="6" (set "TASK=chick" & set "DO_PLACE=1" & goto :run_grasp)
if "%CHOICE%"=="7" goto :run_place_only
if "%CHOICE%"=="8" goto :dry_all
if "%CHOICE%"=="9" goto :srv_sam3
if "%CHOICE%"=="0" goto :end
echo Invalid option.
pause
goto :menu

:run_grasp
echo.
echo [1/2] Checking SAM 3 (:8001 GPU 0)...
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :done
echo [2/2] Running LIVE Calibrated Grasp (task=%TASK%)...
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_calibrated_grasp.py --task %TASK% --live --max-retries 2"
if errorlevel 1 goto :done
if "%DO_PLACE%"=="1" (
  echo.
  echo [3/3] Running LIVE Visual Adaptive Basket Placement...
  ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_basket_place.py --live"
)
goto :done

:run_place_only
echo.
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :done
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_basket_place.py --live"
goto :done

:dry_all
echo.
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :done
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/visual_calibrated_grasp.py --task cow --dry-run && python3 -u /home/galbot/g1_tools/visual_calibrated_grasp.py --task tiger --dry-run && python3 -u /home/galbot/g1_tools/visual_calibrated_grasp.py --task chick --dry-run"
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
