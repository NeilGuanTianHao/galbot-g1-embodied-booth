@echo off
chcp 65001 >nul
setlocal
set "G1_BUNDLE_ROOT=%~dp0"
if "%G1_BUNDLE_ROOT:~-1%"=="\" set "G1_BUNDLE_ROOT=%G1_BUNDLE_ROOT:~0,-1%"
call "%G1_BUNDLE_ROOT%\config\g1_env.cmd"
title Galbot G1 全套展台系统一键总启动

echo ====================================================================
echo   Galbot G1 全套展台系统一键启动 [封装版]
echo   [GPU 37]  SAM 3 [:8001] + 智元语音 [:8013] + vLLM Qwen [:8011]
echo   [Robot]   %G1_ROBOT_HOST% 上身迎宾 [:8799] + 三路视频 [:18104]
echo   [Local]   操作台/观众屏/脚本总控 [:8765] + 语音后端 [:8788]
echo ====================================================================
echo.

if not exist "%G1_PY%" (
  echo [0/5] 首次运行，自动初始化虚拟环境...
  set "G1_NO_PAUSE=1"
  call "%G1_BUNDLE_ROOT%\00_一键初始化环境.cmd"
  set "G1_NO_PAUSE="
  if not exist "%G1_PY%" exit /b 1
)

echo [1/5] 校验 GPU 37 服务 [SAM 3 + 智元语音 + vLLM]...
where ssh >nul 2>&1
if not errorlevel 1 (
  ssh -o BatchMode=yes -o ConnectTimeout=6 %G1_GPU_HOST% "/home/user/sam3-deploy/ensure_sam3_server.sh && /data2/g1-voice-37/ensure_voice_37.sh"
  if errorlevel 1 echo   [WARN] GPU 37 服务拉起返回告警，请核对 SSH 密钥或 GPU 显存。
) else (
  echo   [WARN] 未检测到 OpenSSH 客户端，跳过远端 GPU 服务拉起。
)

echo.
echo [2/5] 校验机器人上身迎宾 [:8799] 与三路视频通道 [:18104]...
where ssh >nul 2>&1
if not errorlevel 1 (
  ssh -o BatchMode=yes -o ConnectTimeout=6 %G1_ROBOT_HOST% "pgrep -f '[g]1_upper_body_reception.py' >/dev/null 2>&1 || setsid -f bash /home/galbot/g1_tools/start_xiaogai_reception.sh </dev/null >/tmp/g1_upper_body_reception.log 2>&1; echo ROBOT_RECEPTION_OK"
)
"%G1_PY%" -u "%G1_SCRIPTS_DIR%\g1_recover_video.py"

echo.
echo [3/5] 重启/拉起本机展示屏、操作台与脚本总控台 [%G1_SHOWCASE_PORT%]...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%G1_SHOWCASE_PORT% " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1
start "G1-Showcase-%G1_SHOWCASE_PORT%" /min cmd /k "cd /d ""%G1_SHOWCASE_DIR%"" && set ROBOT_MODE=mock && ""%G1_PY%"" -m uvicorn app.main:create_app --factory --host 0.0.0.0 --port %G1_SHOWCASE_PORT% --no-access-log"
timeout /t 2 /nobreak >nul

echo [4/5] 重启/拉起本机小盖语音后端 [%G1_VOICE_PORT%]...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%G1_VOICE_PORT% " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1
start "G1-Voice-%G1_VOICE_PORT%" /min cmd /k "cd /d ""%G1_VOICE_DIR%"" && ""%G1_PY%"" ""%VOICE_SCRIPT_PATH%"""
timeout /t 3 /nobreak >nul

echo [5/5] 打开三大核心页面...
start "" "http://127.0.0.1:%G1_SHOWCASE_PORT%/display"
start "" "http://127.0.0.1:%G1_SHOWCASE_PORT%/operator"
start "" "http://127.0.0.1:%G1_SHOWCASE_PORT%/scripts"

echo.
echo ====================================================================
echo   全套展台系统已启动完毕！
echo   - 观众展示屏 : http://127.0.0.1:%G1_SHOWCASE_PORT%/display
echo   - G1 操作台  : http://127.0.0.1:%G1_SHOWCASE_PORT%/operator
echo   - 脚本总控台 : http://127.0.0.1:%G1_SHOWCASE_PORT%/scripts
echo   - 备用语音页 : http://127.0.0.1:%G1_VOICE_PORT%/
echo ====================================================================
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
