@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Python，请先安装 Python 3.11 并加入 PATH。
    pause
    exit /b 1
)

echo 正在启动 Face Swap Studio：http://127.0.0.1:7861
python run_face_swap.py web %*
if errorlevel 1 (
    echo [错误] 程序异常退出，请查看上方错误信息。
    pause
    exit /b 1
)
