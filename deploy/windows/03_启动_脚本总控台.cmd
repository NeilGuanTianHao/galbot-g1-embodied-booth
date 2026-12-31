@echo off
chcp 65001 >nul
setlocal
set "G1_BUNDLE_ROOT=%~dp0"
if "%G1_BUNDLE_ROOT:~-1%"=="\" set "G1_BUNDLE_ROOT=%G1_BUNDLE_ROOT:~0,-1%"
call "%G1_BUNDLE_ROOT%\config\g1_env.cmd"
title Galbot G1 脚本总控台 [8765/scripts]

echo ====================================================================
echo   Galbot G1 全功能脚本总控台
echo   访问地址: http://127.0.0.1:%G1_SHOWCASE_PORT%/scripts
echo ====================================================================
echo.

if not exist "%G1_PY%" (
  echo [0/2] 首次运行，自动初始化虚拟环境...
  set "G1_NO_PAUSE=1"
  call "%G1_BUNDLE_ROOT%\00_一键初始化环境.cmd"
  set "G1_NO_PAUSE="
  if not exist "%G1_PY%" exit /b 1
)

echo [1/2] 检查本地调度后端 [%G1_SHOWCASE_PORT%]...
curl.exe -s --max-time 2 http://127.0.0.1:%G1_SHOWCASE_PORT%/api/v1/scripts/audit >nul 2>&1
if errorlevel 1 (
  echo   正在后台拉起本地调度服务 [%G1_SHOWCASE_PORT%]...
  start "G1-Showcase-%G1_SHOWCASE_PORT%" /min cmd /c "cd /d ""%G1_SHOWCASE_DIR%"" && set ROBOT_MODE=mock && ""%G1_PY%"" -m uvicorn app.main:create_app --factory --host 0.0.0.0 --port %G1_SHOWCASE_PORT% --no-access-log"
  timeout /t 3 /nobreak >nul
) else (
  echo   [OK] 调度后端 [%G1_SHOWCASE_PORT%] 已在线。
)

echo [2/2] 打开脚本总控台...
start "" "http://127.0.0.1:%G1_SHOWCASE_PORT%/scripts"
echo.
echo [就绪] 若页面顶部显示绿色「检测通过」，即可直接一键调用全部脚本。
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
