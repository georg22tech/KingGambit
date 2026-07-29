@echo off
setlocal
cd /d "%~dp0"
if not exist ".bridge-venv\Scripts\python.exe" (
    echo The bridge is not installed. Run install_windows_bridge.bat first.
    echo.
    pause
    exit /b 1
)
".bridge-venv\Scripts\python.exe" -m mt5_bridge.diagnose
echo.
pause
