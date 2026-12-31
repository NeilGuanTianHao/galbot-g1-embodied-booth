@echo off
chcp 65001 >nul
title Galbot G1 PI0.5 Grasp - Reset Pose Only
echo ========================================================
echo   Galbot G1 Left-Arm Reset to Grasp START_Q
echo   Robot : 192.168.31.167 (R001GBDDAAAE0706)
echo   Action: Open left_gripper (100mm) + move to START_Q
echo ========================================================
echo.
ssh -o BatchMode=yes -o ConnectTimeout=5 galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/pi05_robot_client.py --reset-only --speed 0.35"
echo.
echo Done.
if not "%G1_NO_PAUSE%"=="1" pause
