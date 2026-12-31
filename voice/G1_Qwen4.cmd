@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "exe=..\G1-Platform-20261220\01-Showcase\.venv\Scripts\python.exe"
if not exist "%exe%" (
  echo Run 01_Install_Test.cmd first.
  pause
  exit /b 1
)
if "%~1"=="" (
  echo No remote action selected. Use --check, --test or --chat.
  echo See 00_README.html for the separate authorized server startup procedure.
  pause
  exit /b 1
)
"%exe%" -B -X utf8 G1_Qwen4.py %*
set "rc=%ERRORLEVEL%"
if not "%G1_NO_PAUSE%"=="1" pause
exit /b %rc%
