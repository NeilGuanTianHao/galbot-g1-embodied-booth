@echo off
chcp 65001 >nul
echo ========================================================
echo   Galbot G1 Wrist Torque Auto-Release (Left Arm / 0706)
echo   Keep doll still for 1s to auto-tare, then grip doll.
echo ========================================================
echo.
ssh -t -o BatchMode=yes -o ConnectTimeout=5 galbot@192.168.31.167 "GALBOT_CONFIG_DIR=/userdata/config/pw1 LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib PYTHONPATH=/data/galbot/lib python3 -u /home/galbot/g1_tools/torque_release_gripper.py --arm left --live %*"
echo.
pause
