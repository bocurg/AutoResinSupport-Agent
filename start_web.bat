@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" for /f "delims=" %%G in ('git rev-parse --path-format^=absolute --git-common-dir 2^>nul') do set "PY=%%G\..\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo 首次运行，请先双击 install_windows.bat 完成环境安装！
    pause
    exit /b 1
)
set "PYTHONPATH=%~dp0src"
echo 正在启动 mini-support 本地 AI 对话工作台 (http://127.0.0.1:8765) ...
"%PY%" scripts\web_app.py %*
pause
