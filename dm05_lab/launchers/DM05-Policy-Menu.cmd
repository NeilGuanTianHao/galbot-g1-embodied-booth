@echo off
chcp 65001 >nul
setlocal
if exist "%~dp0..\config\g1_env.cmd" call "%~dp0..\config\g1_env.cmd"

set "HOST=%G1_GPU_IP%"
if "%HOST%"=="" set "HOST=192.168.31.37"
set "USER=%G1_GPU_USER%"
if "%USER%"=="" set "USER=root"
set "STEP=14000"
set "GPU=0"
set "PORT=%G1_DM05_POLICY_PORT%"
if "%PORT%"=="" set "PORT=7891"

:MENU
cls
echo ============================================================
echo   DM0.5-G1 策略推理服务控制台 (%HOST%)
echo   当前配置: checkpoint-%STEP% ^| GPU %GPU% ^| 端口 %PORT%
echo ============================================================
echo   [1] 启动策略服务 (start)
echo   [2] 强制重启服务 (restart)
echo   [3] 查看运行状态与健康检查 (status)
echo   [4] 运行推理冒烟测试 (test)
echo   [5] 停止服务并释放显存 (stop)
echo   [6] 切换 Checkpoint 步数 (2000~14000)
echo   [7] 修改 GPU / 端口
echo   [0] 退出
echo ============================================================
set "CHOICE="
set /p "CHOICE=请选择操作 [0-7]: "

if "%CHOICE%"=="0" goto END
if "%CHOICE%"=="6" goto SET_STEP
if "%CHOICE%"=="7" goto SET_GPUPORT

set "REMOTE_CMD="
if "%CHOICE%"=="1" set "REMOTE_CMD=/data2/dm05-lab/start_dm05_policy.sh start --step %STEP% --gpu %GPU% --port %PORT%"
if "%CHOICE%"=="2" set "REMOTE_CMD=/data2/dm05-lab/start_dm05_policy.sh start --restart --step %STEP% --gpu %GPU% --port %PORT%"
if "%CHOICE%"=="3" set "REMOTE_CMD=/data2/dm05-lab/start_dm05_policy.sh status --port %PORT%"
if "%CHOICE%"=="4" set "REMOTE_CMD=/data2/dm05-lab/start_dm05_policy.sh test --port %PORT%"
if "%CHOICE%"=="5" set "REMOTE_CMD=/data2/dm05-lab/start_dm05_policy.sh stop --port %PORT%"

if "%REMOTE_CMD%"=="" goto MENU

echo.
REM Uses passwordless SSH key authentication (configure ~/.ssh/id_ed25519)

ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 %USER%@%HOST% "%REMOTE_CMD%"

echo.
pause
goto MENU

:SET_STEP
set "NEW_STEP="
set /p "NEW_STEP=输入步数 (2000/4000/6000/8000/10000/12000/14000) [当前 %STEP%]: "
if not "%NEW_STEP%"=="" set "STEP=%NEW_STEP%"
goto MENU

:SET_GPUPORT
set "NEW_GPU="
set /p "NEW_GPU=输入 GPU 编号 (0 或 1) [当前 %GPU%]: "
if not "%NEW_GPU%"=="" set "GPU=%NEW_GPU%"
set "NEW_PORT="
set /p "NEW_PORT=输入端口号 [当前 %PORT%]: "
if not "%NEW_PORT%"=="" set "PORT=%NEW_PORT%"
goto MENU

:END
endlocal
