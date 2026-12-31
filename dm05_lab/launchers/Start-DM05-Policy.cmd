@echo off
chcp 65001 >nul
setlocal
if exist "%~dp0..\config\g1_env.cmd" call "%~dp0..\config\g1_env.cmd"

REM ============================================================
REM  DM0.5-G1 训练策略一键启动脚本 (Windows 双击运行)
REM  可通过修改 config\g1_env.cmd 或下方变量切换 Checkpoint / GPU / 端口
REM ============================================================
set "HOST=%G1_GPU_IP%"
if "%HOST%"=="" set "HOST=192.168.31.37"
set "USER=%G1_GPU_USER%"
if "%USER%"=="" set "USER=root"
set "STEP=14000"
set "GPU=0"
set "PORT=%G1_DM05_POLICY_PORT%"
if "%PORT%"=="" set "PORT=7891"

if not "%~1"=="" set "STEP=%~1"
if not "%~2"=="" set "GPU=%~2"
if not "%~3"=="" set "PORT=%~3"

echo ============================================================
echo   DM0.5-G1 策略推理服务 - 一键启动
echo   服务器     : %USER%@%HOST%
echo   Checkpoint : checkpoint-%STEP%
echo   GPU / 端口 : GPU %GPU% / 端口 %PORT%
echo ============================================================
echo.

REM Uses passwordless SSH key authentication (configure ~/.ssh/id_ed25519)

ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 %USER%@%HOST% "/data2/dm05-lab/start_dm05_policy.sh start --step %STEP% --gpu %GPU% --port %PORT%"
set "RC=%ERRORLEVEL%"


echo.
if "%RC%"=="0" (
    echo [成功] DM0.5 策略服务已就绪:
    echo   推理接口: http://%HOST%:%PORT%/v1/infer
    echo   健康检查: http://%HOST%:%PORT%/health
) else (
    echo [失败] 启动返回错误码 %RC%，请检查上方日志。
)
echo.
if not defined DM05_NO_PAUSE pause
endlocal
