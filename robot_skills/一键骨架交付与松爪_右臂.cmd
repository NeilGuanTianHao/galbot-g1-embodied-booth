@echo off
chcp 65001 >nul
echo ========================================================
echo   Galbot G1 POSE-Track + Torque Auto-Release (RIGHT ARM)
echo   Robot: 192.168.31.167 (R001GBDDAAAE0706) / TensorRT FP16
echo   Keep doll still 1s for auto-tare, then hand-over.
echo ========================================================
echo.
ssh -t -o BatchMode=yes -o ConnectTimeout=5 galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/pose_track_and_release.py --arm right --live --speed 1.3 %* 2>&1 | grep -v --line-buffered NvMMLiteBlockCreate"
echo.
pause
