@echo off
chcp 65001 >nul
echo ========================================================
echo   Galbot G1 Close Left Gripper (192.168.31.167 / 0706)
echo ========================================================
echo.
ssh -t -o BatchMode=yes -o ConnectTimeout=5 galbot@192.168.31.167 "GALBOT_CONFIG_DIR=/userdata/config/pw1 LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib PYTHONPATH=/data/galbot/lib python3 -u /home/galbot/g1_tools/left_gripper_close.py %*"
echo.
pause
