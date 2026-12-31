@echo off
chcp 65001 >nul
setlocal
set "G1_BUNDLE_ROOT=%~dp0"
if "%G1_BUNDLE_ROOT:~-1%"=="\" set "G1_BUNDLE_ROOT=%G1_BUNDLE_ROOT:~0,-1%"
call "%G1_BUNDLE_ROOT%\config\g1_env.cmd"
title 同步本包脚本到机器人 167

echo ====================================================================
echo   一键同步最新机器人端脚本至 %G1_ROBOT_HOST%:/home/galbot/g1_tools/
echo ====================================================================
echo.
echo [1/3] 上传核心 .py 与示教位姿 .json ...
ssh -o BatchMode=yes -o ConnectTimeout=8 %G1_ROBOT_HOST% "mkdir -p /home/galbot/g1_tools"
if errorlevel 1 (
  echo [ERROR] 无法免密 SSH 连接 %G1_ROBOT_HOST%，请检查网络与 SSH 密钥！
  pause
  exit /b 1
)
scp -o BatchMode=yes -o ConnectTimeout=10 "%G1_SCRIPTS_DIR%\*.py" "%G1_SCRIPTS_DIR%\*.json" %G1_ROBOT_HOST%:/home/galbot/g1_tools/
if errorlevel 1 (
  echo [ERROR] 上传 .py / .json 失败！
  pause
  exit /b 1
)

echo [2/3] 上传机器人端配套辅助脚本 [robot_167_backup]...
if exist "%G1_SCRIPTS_DIR%\robot_167_backup\*" (
  scp -o BatchMode=yes -o ConnectTimeout=10 "%G1_SCRIPTS_DIR%\robot_167_backup\*" %G1_ROBOT_HOST%:/home/galbot/g1_tools/
)

echo [3/3] 修正可执行权限并在机器人端执行语法校验...
ssh -o BatchMode=yes -o ConnectTimeout=10 %G1_ROBOT_HOST% "chmod +x /home/galbot/g1_tools/*.sh /home/galbot/g1_tools/*.py 2>/dev/null || true; python3 -m py_compile /home/galbot/g1_tools/g1_upper_body_reception.py /home/galbot/g1_tools/g1_showcase_video_server.py /home/galbot/g1_tools/g1_fast_doll_pipeline.py /home/galbot/g1_tools/visual_calibrated_grasp.py /home/galbot/g1_tools/visual_basket_place.py /home/galbot/g1_tools/pose_track_and_release.py /home/galbot/g1_tools/restore_pose_R001GBDDAAAE0706.py && echo ROBOT_SYNC_AND_COMPILE_OK"
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
