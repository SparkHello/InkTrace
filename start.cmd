@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" app.py %*
) else (
  python app.py %*
)
if errorlevel 1 (
  echo.
  echo 如果未安装依赖，请按 README.md 的说明配置本地 Python 环境。
  pause
)
endlocal
