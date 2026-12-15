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

echo 正在安装依赖并下载模型，首次运行可能需要较长时间……
python face_swap_studio\install.py --with-models %*
if errorlevel 1 (
    echo [错误] 安装失败，请查看上方错误信息。
    pause
    exit /b 1
)

echo.
echo 安装完成。可以运行 start_face_swap.bat 启动网页界面。
pause
