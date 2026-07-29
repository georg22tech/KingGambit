$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectDir ".bridge-venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Bridge is not installed. Run install_windows_bridge.ps1 first."
}

Set-Location $ProjectDir
Write-Host "KingGambit MT5 Bridge"
Write-Host "Keep this window open while the Raspberry Pi is using MT5 data."
Write-Host "Press Ctrl+C to stop the bridge."
Write-Host ""
& $Python -m mt5_bridge.server
