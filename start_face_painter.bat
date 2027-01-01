@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" for /f "delims=" %%G in ('git rev-parse --path-format^=absolute --git-common-dir 2^>nul') do set "PY=%%G\..\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo 请先运行 install_windows.bat 完成环境安装
    pause
    exit /b 1
)
set "PYTHONPATH=%~dp0src"
"%PY%" scripts\face_painter.py %*
if errorlevel 1 pause
