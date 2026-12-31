@echo off
chcp 65001 >nul
setlocal
set "G1_BUNDLE_ROOT=%~dp0"
if "%G1_BUNDLE_ROOT:~-1%"=="\" set "G1_BUNDLE_ROOT=%G1_BUNDLE_ROOT:~0,-1%"
call "%G1_BUNDLE_ROOT%\config\g1_env.cmd"
title Galbot G1 操作台与观众展示屏 [8765]

echo ====================================================================
echo   Galbot G1 操作台 + 观众展示屏 + 集成语音迎宾
echo   操作台   : http://127.0.0.1:%G1_SHOWCASE_PORT%/operator
echo   观众屏   : http://127.0.0.1:%G1_SHOWCASE_PORT%/display
echo   脚本总控 : http://127.0.0.1:%G1_SHOWCASE_PORT%/scripts
echo ====================================================================
echo.

if not exist "%G1_PY%" (
  echo [0/4] 首次运行，自动初始化虚拟环境...
  set "G1_NO_PAUSE=1"
  call "%G1_BUNDLE_ROOT%\00_一键初始化环境.cmd"
  set "G1_NO_PAUSE="
  if not exist "%G1_PY%" exit /b 1
)

echo [1/4] 检查并恢复机器人三路视频通道 [18104]...
"%G1_PY%" -u "%G1_SCRIPTS_DIR%\g1_recover_video.py"

echo.
echo [2/4] 检查小盖语音后端 [%G1_VOICE_PORT%]...
curl.exe -s --max-time 2 http://127.0.0.1:%G1_VOICE_PORT%/api/state >nul 2>&1
if errorlevel 1 (
  echo   正在后台拉起语音后端 [%G1_VOICE_PORT%]...
  start "G1-Voice-%G1_VOICE_PORT%" /min cmd /c "cd /d ""%G1_VOICE_DIR%"" && ""%G1_PY%"" ""%VOICE_SCRIPT_PATH%"""
  timeout /t 3 /nobreak >nul
) else (
  echo   [OK] 语音后端 [%G1_VOICE_PORT%] 已在线。
)

echo [3/4] 检查操作台与展示屏服务 [%G1_SHOWCASE_PORT%]...
curl.exe -s --max-time 2 http://127.0.0.1:%G1_SHOWCASE_PORT%/api/v1/reception/status >nul 2>&1
if errorlevel 1 (
  echo   正在后台拉起操作台与观众展示屏服务 [%G1_SHOWCASE_PORT%]...
  start "G1-Showcase-%G1_SHOWCASE_PORT%" /min cmd /c "cd /d ""%G1_SHOWCASE_DIR%"" && set ROBOT_MODE=mock && ""%G1_PY%"" -m uvicorn app.main:create_app --factory --host 0.0.0.0 --port %G1_SHOWCASE_PORT% --no-access-log"
  timeout /t 3 /nobreak >nul
) else (
  echo   [OK] 操作台与观众展示屏服务 [%G1_SHOWCASE_PORT%] 已在线。
)

echo [4/4] 正在打开浏览器...
start "" "http://127.0.0.1:%G1_SHOWCASE_PORT%/display"
start "" "http://127.0.0.1:%G1_SHOWCASE_PORT%/operator"

echo.
echo [就绪] 请在操作台右上角选择麦克风 [推荐 37 自动远端无线麦] 并点击「一键启动迎宾」。
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
