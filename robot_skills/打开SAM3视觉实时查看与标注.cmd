@echo off
chcp 65001 >nul
title Galbot G1 SAM 3 Live Vision and Annotation Studio
echo ========================================================
echo   Galbot G1 SAM 3 Live Vision and Annotation Studio
echo   Web UI : http://192.168.31.167:8890
echo   SAM 3  : 192.168.31.37:8001 (GPU 0)
echo ========================================================
echo.
echo [1/3] Checking SAM 3 server (192.168.31.37:8001)...
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
if errorlevel 1 goto :err
echo.
echo [2/3] Checking/Starting SAM 3 Live Viewer on robot (192.168.31.167:8890)...
ssh -o BatchMode=yes galbot@192.168.31.167 "curl -sf http://127.0.0.1:8890/api/health >/dev/null || (nohup python3 -u /home/galbot/g1_tools/sam3_live_viewer.py --port 8890 >/tmp/sam3_live_viewer.log 2>&1 </dev/null & sleep 3)"
ssh -o BatchMode=yes galbot@192.168.31.167 "curl -sf http://127.0.0.1:8890/api/health && echo ''"
if errorlevel 1 goto :err
echo.
echo [3/3] Opening browser at http://192.168.31.167:8890 ...
start "" "http://192.168.31.167:8890"
echo.
echo Done. Keep browser open to view live SAM 3 detections and draw annotations.
pause
exit /b 0

:err
echo.
echo ERROR: Failed to start SAM 3 or Live Viewer service.
pause
exit /b 1
