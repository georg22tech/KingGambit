@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_windows_bridge.ps1"
if errorlevel 1 (
    echo.
    echo KingGambit bridge installation failed.
)
echo.
pause
