@echo off
setlocal EnableExtensions
chcp 65001 >nul
title LyricPulse

set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
cd /d "%PROJECT_DIR%" || exit /b 1

rem 强制从当前项目目录源码加载并禁用 .pyc 缓存，同时启用 UTF-8 编码，确保始终启动最新版本
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "QT_ENABLE_HIGHDPI_SCALING=1"
if defined PYTHONPATH (
    set "PYTHONPATH=%PROJECT_DIR%;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%PROJECT_DIR%"
)

rem 清理可能残留的旧字节码缓存，避免跨版本更新后加载旧 .pyc
for /d /r "%PROJECT_DIR%\app" %%D in (__pycache__) do @if exist "%%D" rd /s /q "%%D" 2>nul
for /d /r "%PROJECT_DIR%\ai_worker" %%D in (__pycache__) do @if exist "%%D" rd /s /q "%%D" 2>nul

rem 优先使用项目自带虚拟环境 .venv，其次 py -3，再尝试 PATH 中的有效 python
set "PYTHON_EXEC="
if exist "%PROJECT_DIR%\.venv\Scripts\python.exe" (
    set "PYTHON_EXEC=%PROJECT_DIR%\.venv\Scripts\python.exe"
    set "PATH=%PROJECT_DIR%\.venv\Scripts;%PATH%"
)
if not defined PYTHON_EXEC (
    for /f "usebackq delims=" %%P in (`py -3 -c "import sys; print(sys.executable)" 2^>nul`) do (
        if not defined PYTHON_EXEC set "PYTHON_EXEC=%%P"
    )
)
if not defined PYTHON_EXEC (
    for /f "usebackq delims=" %%P in (`where python 2^>nul`) do (
        if not defined PYTHON_EXEC (
            "%%P" -c "import sys" >nul 2>&1
            if not errorlevel 1 set "PYTHON_EXEC=%%P"
        )
    )
)

if not defined PYTHON_EXEC (
    echo ==================================================
    echo [错误] 未检测到可用的 Python 运行环境！
    echo 请先在项目根目录下创建 .venv 或安装 Python 3.11+。
    echo ==================================================
    pause
    exit /b 1
)

rem 校验依赖与新版 UI 模块，确认当前加载的是最新工作区源码
set "ENTRY_MODULE="
for /f "usebackq delims=" %%M in (`call "%PYTHON_EXEC%" -B -c "import os, PySide6, numpy, scipy, soundfile, pypinyin, app.i18n, app.ui.theme, app.ui.dialogs, app.ui.main_window as mw; print(os.path.realpath(mw.__file__))" 2^>nul`) do (
    set "ENTRY_MODULE=%%M"
)

if not defined ENTRY_MODULE (
    echo ==================================================
    echo [错误] 环境校验失败，无法启动最新版 LyricPulse。
    echo 项目路径: %PROJECT_DIR%
    echo Python:   %PYTHON_EXEC%
    echo 请确认已在虚拟环境中安装依赖（如 PySide6、numpy、scipy、soundfile、pypinyin 等）。
    echo ==================================================
    "%PYTHON_EXEC%" -B -c "import PySide6, numpy, scipy, soundfile, pypinyin, app.i18n, app.ui.theme, app.ui.dialogs, app.ui.main_window"
    pause
    exit /b 1
)

set "RUST_BRIDGE_STATUS=未编译 (纯 Python 兼容模式)"
for /f "usebackq delims=" %%R in (`call "%PYTHON_EXEC%" -B -c "import importlib.util; print('已启用' if importlib.util.find_spec('karaoke_pybridge') else '未编译 (纯 Python 兼容模式)')" 2^>nul`) do (
    set "RUST_BRIDGE_STATUS=%%R"
)

echo ==================================================
echo   LyricPulse (Dark Studio 最新工作区源码版)
echo   项目路径: %PROJECT_DIR%
for /f "usebackq delims=" %%V in (`call "%PYTHON_EXEC%" -V 2^>^&1`) do echo   运行环境: %%V
echo   Rust 核心: %RUST_BRIDGE_STATUS%
echo   入口模块: %ENTRY_MODULE%
echo ==================================================

"%PYTHON_EXEC%" -B -m app.main %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo ==================================================
    echo 程序异常退出，退出码: %EXIT_CODE%
    echo ==================================================
    pause
)

exit /b %EXIT_CODE%
