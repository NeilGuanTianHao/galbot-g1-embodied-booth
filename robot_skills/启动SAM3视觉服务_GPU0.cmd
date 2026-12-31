@echo off
chcp 65001 >nul
title Galbot G1 SAM 3 Vision Service (GPU 0 :8001)
echo ========================================================
echo   Check / Start SAM 3 Vision Service on GPU 0
echo   Host: 192.168.31.37:8001 (Bound to GPU 0 UUID)
echo   Env : /home/user/sam3-deploy/venv
echo ========================================================
echo.
ssh -o BatchMode=yes root@192.168.31.37 "/home/user/sam3-deploy/ensure_sam3_server.sh"
echo.
pause
