@echo off
chcp 65001 >nul
title Galbot G1 + Dexmal DM0.5 + SAM 3 Hybrid Grasp

:menu
cls
echo ========================================================
echo   Galbot G1 + Dexmal MaaS DM0.5 + SAM 3 Hybrid Grasp
echo   Robot : 192.168.31.167   SAM3 : 192.168.31.37:8001
echo   Model : ft:dm05-2026-12-21:24b0d3 (Cloud GPU)
echo ========================================================
echo   [1] DRY-RUN Verify        (Yellow Chick, NO motion)
echo   [2] LIVE Grasp Chick      (DM0.5 + SAM3 + D405 + Retry)
echo   [3] LIVE Grasp Blue Cow   (DM0.5 + SAM3 + D405 + Retry)
echo   [4] LIVE Grasp Red Tiger  (DM0.5 + SAM3 + D405 + Retry)
echo   [5] LIVE Pure DM0.5 Chick (NO SAM3, NO D405 Assist)
echo   [6] Check MaaS Model + SAM 3 Status
echo   [0] Exit
echo ========================================================
set "CHOICE="
set /p CHOICE=Select option [0-6]: 

if "%CHOICE%"=="1" goto :dry_chick
if "%CHOICE%"=="2" goto :live_chick
if "%CHOICE%"=="3" goto :live_cow
if "%CHOICE%"=="4" goto :live_tiger
if "%CHOICE%"=="5" goto :live_chick_pure
if "%CHOICE%"=="6" goto :probe
if "%CHOICE%"=="0" goto :end
echo Invalid option.
pause
goto :menu

:dry_chick
echo.
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :done
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/maas_g1_grasp_full.py --task chick --dry-run"
goto :done

:live_chick
set "TASK=chick"
goto :run_hybrid

:live_cow
set "TASK=cow"
goto :run_hybrid

:live_tiger
set "TASK=tiger"
goto :run_hybrid

:run_hybrid
echo.
echo [1/2] Checking SAM 3 (:8001 GPU 0)...
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :done
echo [2/2] Running LIVE Dexmal DM0.5 + SAM 3 Hybrid Grasp (task=%TASK%)...
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/maas_g1_grasp_full.py --task %TASK% --live --reset --max-retries 3"
goto :done

:live_chick_pure
echo.
ssh -t -o BatchMode=yes galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/maas_g1_grasp_full.py --task chick --live --reset --no-sam3 --prox-grasp-cm 0 --max-retries 1"
goto :done

:probe
echo.
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
ssh -o BatchMode=yes galbot@192.168.31.167 "DEXMAL_API_KEY=\"$(cat ~/.config/dexmal/maas_api_key)\" python3 -u /home/galbot/g1_tools/maas_model_probe.py 'ft:dm05-2026-12-21:24b0d3'"
goto :done

:done
echo.
pause
goto :menu

:end
exit /b 0
