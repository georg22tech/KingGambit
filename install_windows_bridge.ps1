param(
    [int]$Port = 8765,
    [switch]$StartAtLogin
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $ProjectDir ".bridge-venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$RunScript = Join-Path $ProjectDir "run_windows_bridge.ps1"

Write-Host "[KingGambit] Installing the read-only MT5 bridge"

$PyLauncher = Get-Command py -ErrorAction SilentlyContinue
$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $PyLauncher -and -not $Python) {
    $Winget = Get-Command winget -ErrorAction SilentlyContinue
    if (-not $Winget) {
        throw "Python 3.11 or 3.12 is required and winget is unavailable."
    }
    Write-Host "[KingGambit] Installing Python 3.12 for the current user"
    & $Winget.Source install `
        --id Python.Python.3.12 `
        --exact `
        --scope user `
        --silent `
        --accept-package-agreements `
        --accept-source-agreements
    if ($LASTEXITCODE -ne 0) {
        throw "Python 3.12 installation failed."
    }
    $PythonPath = Join-Path $env:LocalAppData "Programs\Python\Python312\python.exe"
    if (Test-Path $PythonPath) {
        $Python = Get-Item $PythonPath
    }
    else {
        throw "Python was installed but could not be located. Reopen this installer."
    }
}

if (-not (Test-Path $VenvPython)) {
    if ($PyLauncher) {
        & $PyLauncher.Source -3.12 -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) {
            & $PyLauncher.Source -3 -m venv $VenvDir
        }
    }
    else {
        $PythonExecutable = if ($Python.Source) { $Python.Source } else { $Python.FullName }
        & $PythonExecutable -m venv $VenvDir
    }
}

if (-not (Test-Path $VenvPython)) {
    throw "Failed to create the bridge virtual environment."
}

& $VenvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) {
    throw "Failed to update pip in the bridge environment."
}
& $VenvPython -m pip install -r (Join-Path $ProjectDir "mt5_bridge\requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install MT5 bridge dependencies."
}

$SessionChoice = Read-Host "Use the account currently logged in to the open MT5 terminal? [Y/n]"
$UseTerminalSession = [string]::IsNullOrWhiteSpace($SessionChoice) -or `
    $SessionChoice.Trim().ToLowerInvariant() -eq "y"

if ($UseTerminalSession) {
    $TerminalProcess = Get-Process terminal64 -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($TerminalProcess -and $TerminalProcess.Path) {
        Write-Host "[KingGambit] Detected MT5 terminal: $($TerminalProcess.Path)"
        & $VenvPython -m mt5_bridge.setup_credentials `
            --use-terminal-session `
            --terminal-path $TerminalProcess.Path `
            --port $Port
    }
    else {
        & $VenvPython -m mt5_bridge.setup_credentials --use-terminal-session --port $Port
    }
}
else {
    $Account = Read-Host "MT5 account number"
    $Server = Read-Host "MT5 server name exactly as displayed in the terminal"
    if ($Account -notmatch "^\d+$") {
        throw "The account number must contain digits only."
    }
    if ([string]::IsNullOrWhiteSpace($Server)) {
        throw "The MT5 server name cannot be empty."
    }
    & $VenvPython -m mt5_bridge.setup_credentials --account $Account --server $Server --port $Port
}
if ($LASTEXITCODE -ne 0) {
    throw "Bridge credential configuration failed."
}

$Shell = New-Object -ComObject WScript.Shell
$Desktop = [Environment]::GetFolderPath("Desktop")
$Shortcut = $Shell.CreateShortcut((Join-Path $Desktop "KingGambit MT5 Bridge.lnk"))
$Shortcut.TargetPath = "powershell.exe"
$Shortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$RunScript`""
$Shortcut.WorkingDirectory = $ProjectDir
$Shortcut.IconLocation = (Join-Path $ProjectDir "KG.ico")
$Shortcut.Description = "Start the read-only KingGambit MT5 data bridge"
$Shortcut.Save()

if ($StartAtLogin) {
    $Startup = [Environment]::GetFolderPath("Startup")
    Copy-Item -LiteralPath (Join-Path $Desktop "KingGambit MT5 Bridge.lnk") `
        -Destination (Join-Path $Startup "KingGambit MT5 Bridge.lnk") -Force
}

$Identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$Principal = New-Object Security.Principal.WindowsPrincipal($Identity)
$IsAdmin = $Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$RuleName = "KingGambit MT5 Bridge"
if ($IsAdmin) {
    Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule `
        -DisplayName $RuleName `
        -Direction Inbound `
        -Action Allow `
        -Protocol TCP `
        -LocalPort $Port `
        -Profile Private | Out-Null
    Write-Host "[KingGambit] Windows Firewall allows port $Port on Private networks only."
}
else {
    Write-Host "[KingGambit] Requesting permission for the Private-network firewall rule."
    $FirewallCommand = @"
Get-NetFirewallRule -DisplayName '$RuleName' -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -DisplayName '$RuleName' -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port -Profile Private
"@
    try {
        Start-Process powershell.exe `
            -Verb RunAs `
            -Wait `
            -ArgumentList "-NoProfile", "-Command", "`"$FirewallCommand`""
        Write-Host "[KingGambit] Windows Firewall allows port $Port on Private networks only."
    }
    catch {
        Write-Warning "Firewall permission was declined. The Pi may not be able to reach the bridge."
    }
}

$Addresses = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object {
        $_.IPAddress -notlike "127.*" -and
        $_.IPAddress -notlike "169.254.*"
    } |
    Select-Object -ExpandProperty IPAddress -Unique

Write-Host ""
Write-Host "[KingGambit] Bridge installation complete."
Write-Host "[KingGambit] Start it using the 'KingGambit MT5 Bridge' desktop shortcut."
foreach ($Address in $Addresses) {
    Write-Host "[KingGambit] Pi bridge URL: http://${Address}:$Port"
}
Write-Host "[KingGambit] Use only on a trusted Private network. Never port-forward this service."
