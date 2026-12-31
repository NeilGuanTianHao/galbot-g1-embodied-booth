@echo off
chcp 65001 >nul
setlocal
if exist "%~dp0..\config\g1_env.cmd" call "%~dp0..\config\g1_env.cmd"

REM ============================================================
REM  DM0.5-G1 新版 LoRA 一键抓取脚本 (step-2000 | arm=0.0553 rad 轨迹最准)
REM ============================================================
set "HOST=%G1_GPU_IP%"
if "%HOST%"=="" set "HOST=192.168.31.37"
set "USER=%G1_GPU_USER%"
if "%USER%"=="" set "USER=root"
set "RUN_ID=e264e643f2774b4382c7758da15dcdce"
set "STEP=2000"
set "GPU=0"
set "PORT=%G1_DM05_POLICY_PORT%"
if "%PORT%"=="" set "PORT=7891"
set "DURATION=45"
set "MAX_SPEED=0.90"

:SELECT
cls
echo ============================================================
echo   DM0.5-G1 新版 LoRA 一键抓取 - step-2000 (arm=0.0553 rad 轨迹最准)
echo   实验: e264e643 ^| 限时: %DURATION%s ^| 限速: %MAX_SPEED% rad/s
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
echo [提示] 正在连接 %HOST% 启动 LoRA step-%STEP% 并执行抓取 (task=%TASK% %EXTRA%) ...
echo [提示] 若当前加载的不是 step-%STEP%，会自动切换模型（约 30~50 秒）
echo [提示] 执行过程中按 Ctrl+C 可随时立即安全停止机器人！
echo.

REM Uses passwordless SSH key authentication (configure ~/.ssh/id_ed25519)

ssh -t -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 %USER%@%HOST% "DM05_RUN_ID=%RUN_ID% DM05_STEP=%STEP% DM05_GPU=%GPU% DM05_PORT=%PORT% /data2/dm05-lab/run_dm05_grasp.sh --task %TASK% --duration %DURATION% --max-speed %MAX_SPEED% %EXTRA%"

echo.
pause
goto SELECT

:END
endlocal
