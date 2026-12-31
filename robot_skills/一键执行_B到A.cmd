@echo off
chcp 65001 >nul
echo ========================================================
echo   Galbot G1 Move B to A (Vision-First ArUco 34)
echo   Host: 192.168.31.167  (Press Ctrl+C to Stop)
echo ========================================================
echo.
ssh -t galbot@192.168.31.167 "GALBOT_CONFIG_DIR=/userdata/config/pw1 LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib PYTHONPATH=/data/galbot/lib python3 -u /home/galbot/g1_tools/move_B_to_A.py"
echo.
pause
