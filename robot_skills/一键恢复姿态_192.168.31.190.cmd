@echo off
chcp 65001 >nul
echo ========================================================
echo   Galbot G1 Restore Pose (192.168.31.167 / R001GBDDAAAE0706)
echo   Step 1: Stop Upper-Body Reception (Stay in Home Pose)
echo   Step 2: Restore head -^> left_arm -^> right_arm -^> leg
echo ========================================================
echo.
echo [1/2] Stopping upper-body reception so pose will NOT revert...
curl.exe -s --max-time 2 -X POST http://127.0.0.1:8788/api/motion/stop >nul 2>&1
ssh -o BatchMode=yes -o ConnectTimeout=5 galbot@192.168.31.167 "pkill -f '[g]1_upper_body_reception' 2>/dev/null || true; pkill -f '[g]albot_reception' 2>/dev/null || true; sleep 0.8; pkill -9 -f '[g]1_upper_body_reception' 2>/dev/null || true; if [ -f /userdata/log/Authority_arbitrator/gate_last_holder.toml ] && grep -q 'phase=granted' /userdata/log/Authority_arbitrator/gate_last_holder.toml 2>/dev/null; then LD_LIBRARY_PATH=/data/galbot/lib/reception/python3/lib:/data/galbot/lib:/usr/lib/aarch64-linux-gnu python3 /home/galbot/g1_tools/release_singorix_authority.py >/dev/null 2>&1 || true; fi; echo '[OK] Reception stopped.'"
echo.
echo [2/2] Restoring baseline home pose (0.2 rad/s, direct mode)...
ssh -o BatchMode=yes -o ConnectTimeout=5 galbot@192.168.31.167 "GALBOT_CONFIG_DIR=/userdata/config/pw1 LD_LIBRARY_PATH=/data/galbot/lib PYTHONPATH=/data/galbot/lib python3 -u /home/galbot/g1_tools/restore_pose_R001GBDDAAAE0706.py --yes"
echo.
echo [DONE] Robot is now held in baseline home pose.
echo        Reception pose will ONLY resume when you run One-Click Self-Check.
echo.
if not "%G1_NO_PAUSE%"=="1" pause
