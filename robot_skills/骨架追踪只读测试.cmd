@echo off
chcp 65001 >nul
echo ========================================================
echo   Galbot G1 POSE-Track DRY-RUN (no arm motion, no release)
echo ========================================================
echo.
ssh -t -o BatchMode=yes -o ConnectTimeout=5 galbot@192.168.31.167 "python3 -u /home/galbot/g1_tools/pose_track_and_release.py --arm left --dry-run %* 2>&1 | grep -v --line-buffered NvMMLiteBlockCreate"
echo.
pause
