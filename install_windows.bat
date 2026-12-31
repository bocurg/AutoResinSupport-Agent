@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === mini-support 一键环境初始化 (Windows) ===
where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python 3.11+，请先安装 64 位 Python（勾选 Add to PATH）：https://www.python.org/downloads/
    pause
    exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 (
    echo [错误] 当前 Python 版本低于 3.11，请升级至 Python 3.11+（推荐 64 位）。
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo [1/2] 创建独立虚拟环境 .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境 .venv 失败。
        pause
        exit /b 1
    )
)
echo [2/2] 安装 mini-support 及核心依赖 (numpy, scipy, msgpack) ...
.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
.venv\Scripts\python.exe -m pip install -e . --no-input
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络连接或配置镜像源。
    pause
    exit /b 1
)
echo.
echo 安装完成！现在可以直接双击 start_web.bat 打开 AI 对话工作台，或运行 CLI。
pause
