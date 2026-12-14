#!/bin/bash
# ==============================================================================
# LyricPulse 一键启动快捷脚本 (macOS 双击即开 - 实时加载工作区最新源码)
# ==============================================================================

set -u

# 1. 自动定位到当前脚本所在的项目根目录（解析真实路径，避免软链/相对路径异常）
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
cd "$PROJECT_DIR" || exit 1

# 2. 注入常见运行路径与源码优先环境变量（禁用 .pyc 缓存，确保始终加载最新代码）
export PATH="$PROJECT_DIR/.venv/bin:/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export QT_ENABLE_HIGHDPI_SCALING=1

# 清理可能残留的旧字节码缓存，避免跨版本更新后加载旧 .pyc
find "$PROJECT_DIR/app" "$PROJECT_DIR/ai_worker" -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true

# 3. 优先使用项目自带的 Python 虚拟环境
if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
    PYTHON_EXEC="$PROJECT_DIR/.venv/bin/python"
elif [ -x "$PROJECT_DIR/.venv/bin/python3" ]; then
    PYTHON_EXEC="$PROJECT_DIR/.venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_EXEC="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    PYTHON_EXEC="$(command -v python)"
else
    echo "=================================================="
    echo "[错误] 未检测到 Python 运行环境！"
    echo "请先在项目根目录下创建 .venv 或安装 Python 3.11+。"
    echo "=================================================="
    read -n 1 -s -r -p "按任意键退出..."
    echo ""
    exit 1
fi

# 4. 启动前校验依赖与最新 UI 模块来源，确保加载的是当前工作区新版界面
VERIFY_OUTPUT="$("$PYTHON_EXEC" -B -c "
import os, sys
try:
    import PySide6  # noqa: F401
    import app.i18n
    import app.ui.theme
    import app.ui.dialogs
    import app.ui.main_window as mw
    main_path = os.path.realpath(mw.__file__)
    proj_path = os.path.realpath(os.environ['PYTHONPATH'].split(os.pathsep)[0])
    if not main_path.startswith(proj_path):
        print('WARN: loaded outside workspace: ' + main_path)
    print(main_path)
except Exception as exc:
    print('ERR:' + repr(exc))
    sys.exit(2)
" 2>&1)"
VERIFY_STATUS=$?

if [ $VERIFY_STATUS -ne 0 ]; then
    echo "=================================================="
    echo "[错误] 环境校验失败，无法启动最新版 LyricPulse。"
    echo "项目路径: $PROJECT_DIR"
    echo "Python:   $PYTHON_EXEC"
    echo "详情:     $VERIFY_OUTPUT"
    echo ""
    echo "建议执行："
    echo "  $PYTHON_EXEC -m pip install -e ."
    echo "或确认 .venv 已安装 PySide6 等依赖。"
    echo "=================================================="
    read -n 1 -s -r -p "按任意键退出..."
    echo ""
    exit $VERIFY_STATUS
fi

echo "=================================================="
echo "  LyricPulse (Dark Studio 最新工作区源码版)"
echo "  项目路径: $PROJECT_DIR"
echo "  运行环境: $("$PYTHON_EXEC" -V 2>&1)"
echo "  入口模块: $VERIFY_OUTPUT"
echo "=================================================="

# 5. 使用 -B（不写入/不依赖旧缓存）直接从当前工作区源码启动最新版本
"$PYTHON_EXEC" -B -m app.main "$@"
EXIT_CODE=$?

# 6. 如果异常退出（非 0），暂停以让用户查看错误信息
if [ $EXIT_CODE -ne 0 ]; then
    echo ""
    echo "=================================================="
    echo "程序已退出（退出码: $EXIT_CODE）。"
    read -n 1 -s -r -p "按任意键关闭此窗口..."
    echo ""
fi

exit $EXIT_CODE
