@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo 首次运行，请先双击 install_windows.bat 完成环境安装！
    pause
    exit /b 1
)
set "PYTHONPATH=%~dp0src"
.venv\Scripts\python.exe scripts\cli_chat.py %*
pause
