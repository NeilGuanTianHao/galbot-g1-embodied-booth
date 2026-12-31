@echo off
chcp 65001 >nul
setlocal
if exist "%~dp0..\config\g1_env.cmd" call "%~dp0..\config\g1_env.cmd"

REM ============================================================
REM  DM0.5-G1 一键抓取执行脚本 v2 (Windows 双击运行)
REM  224x224 Letterbox 对齐 + 异步推理 + 30Hz 平滑控制 + 夹爪防抖
REM ============================================================
set "HOST=%G1_GPU_IP%"
if "%HOST%"=="" set "HOST=192.168.31.37"
set "USER=%G1_GPU_USER%"
if "%USER%"=="" set "USER=root"
set "STEP=14000"
set "GPU=0"
set "PORT=%G1_DM05_POLICY_PORT%"
if "%PORT%"=="" set "PORT=7891"
set "DURATION=45"
set "MAX_SPEED=0.90"

:SELECT
cls
echo ============================================================
echo   DM0.5-G1 训练策略 - 一键抓取执行 v3 (%HOST%)
echo   模型: checkpoint-%STEP% ^| 限时: %DURATION%s ^| 限速: %MAX_SPEED% rad/s
echo ============================================================
echo   [1] 一键抓取：蓝牛 (Grasp the blue cow with the left hand)
echo   [2] 一键抓取：红虎 (Grasp the red tiger with the left hand)
echo   [3] 一键抓取：黄鸡 (Grasp the yellow chick with the left hand)
echo   [4] 只读验证：读取真机相机与关节推理，不下发运动 (Dry-Run)
echo   [0] 退出
echo ============================================================
set "CHOICE="
set /p "CHOICE=请选择抓取目标 [1-4, 默认 1]: "
if "%CHOICE%"=="" set "CHOICE=1"
if "%CHOICE%"=="0" goto END

set "TASK=cow"
set "EXTRA="
if "%CHOICE%"=="1" set "TASK=cow"
if "%CHOICE%"=="2" set "TASK=tiger"
if "%CHOICE%"=="3" set "TASK=chick"
if "%CHOICE%"=="4" (
    set "TASK=cow"
    set "EXTRA=--dry-run"
)

echo.
echo [提示] 正在连接 %HOST% 并启动抓取任务 (task=%TASK% %EXTRA%) ...
echo [提示] 执行过程中按 Ctrl+C 可随时立即安全停止机器人！
echo.

REM Uses passwordless SSH key authentication (configure ~/.ssh/id_ed25519)

ssh -t -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 %USER%@%HOST% "DM05_STEP=%STEP% DM05_GPU=%GPU% DM05_PORT=%PORT% /data2/dm05-lab/run_dm05_grasp.sh --task %TASK% --duration %DURATION% --max-speed %MAX_SPEED% %EXTRA%"

echo.
pause
goto SELECT

:END
endlocal
