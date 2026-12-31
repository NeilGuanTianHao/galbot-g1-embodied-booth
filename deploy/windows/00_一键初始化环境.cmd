@echo off
chcp 65001 >nul
setlocal
set "G1_BUNDLE_ROOT=%~dp0"
if "%G1_BUNDLE_ROOT:~-1%"=="\" set "G1_BUNDLE_ROOT=%G1_BUNDLE_ROOT:~0,-1%"
call "%G1_BUNDLE_ROOT%\config\g1_env.cmd"
title Galbot G1 Release Bundle - Environment Setup

echo ====================================================================
echo   Galbot G1 三大平台封装包 - 一键环境初始化与预检
echo   当前解压目录: %G1_BUNDLE_ROOT%
echo   机器人地址  : %G1_ROBOT_HOST%
echo   GPU 工作站  : %G1_GPU_HOST%
echo ====================================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
  echo [ERROR] 未检测到 Python 3.10+！
  echo 请先从 https://www.python.org/downloads/ 安装 Python 3.10~3.12
  echo 安装时务必勾选 "Add Python to PATH"。
  pause
  exit /b 1
)

for /f "delims=" %%v in ('python --version 2^>^&1') do echo [1/4] 检测到系统 Python: %%v

if not exist "%G1_PY%" (
  echo [2/4] 正在创建独立虚拟环境 .venv ...
  python -m venv "%G1_VENV_DIR%"
  if errorlevel 1 (
    echo [ERROR] 创建 .venv 失败，请检查目录写权限！
    pause
    exit /b 1
  )
) else (
  echo [2/4] 虚拟环境 .venv 已存在，跳过重建。
)

echo [3/4] 正在安装运行依赖 [优先离线 wheel，失败自动切清华镜像]...
"%G1_PY%" -m pip install --no-index --find-links "%G1_BUNDLE_ROOT%\offline_wheels" -r "%G1_BUNDLE_ROOT%\requirements-all.txt" >nul 2>&1
if errorlevel 1 (
  echo   离线 wheel 与当前 Python 版本不匹配，自动切换清华镜像在线安装...
  "%G1_PY%" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
  "%G1_PY%" -m pip install -r "%G1_BUNDLE_ROOT%\requirements-all.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
  if errorlevel 1 (
    echo [ERROR] 依赖安装失败，请检查网络连接！
    pause
    exit /b 1
  )
) else (
  echo   [OK] 离线 wheel 极速安装成功！
)

echo.
echo [4/4] 正在执行封装完整性与网络连通性预检...
"%G1_PY%" -u "%G1_SCRIPTS_DIR%\verify_bundle_integrity.py" --quick-net

echo.
echo ====================================================================
echo   环境初始化完成！您现在可以双击以下任意平台入口：
echo   - 01_启动_DM05Lab平台.cmd         [训练与评估平台 :7875]
echo   - 02_启动_G1操作台与观众展示屏.cmd  [操作台/展示屏/语音 :8765]
echo   - 03_启动_脚本总控台.cmd           [全功能脚本总控台 :8765/scripts]
echo ====================================================================
echo.
if not "%G1_NO_PAUSE%"=="1" pause
endlocal
