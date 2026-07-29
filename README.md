# KingGambit RL

KingGambit trains DQN trading agents against different causal feature profiles. The
desktop application provides manual genetic evolution and optional Optuna tuning.
A headless mode is included for Raspberry Pi and remote Linux systems.

## Desktop

Use Python 3.11 or 3.12 in a virtual environment:

```powershell
python -m pip install -r requirements-desktop.txt
python main.py
```

MetaTrader 5 loading is optional and only available on Windows. CSV training and
model testing continue to work when MT5 is unavailable.

## Raspberry Pi

Use a 64-bit Raspberry Pi OS and Python 3.11 or 3.12. A Pi 4 with at least 4 GB RAM
is recommended; smaller hidden layers and populations are substantially faster.

### Install as a desktop app

After uploading these project files to the
[KingGambit repository](https://github.com/georg22tech/KingGambit), run:

```bash
curl -fsSL https://raw.githubusercontent.com/georg22tech/KingGambit/main/install_pi.sh | bash
```

The installer creates `~/KingGambit`, an isolated Python environment, an
Applications-menu entry, a desktop shortcut, and the command `kinggambit`.
Double-click **KingGambit** on the desktop to launch the Qt interface.

To install after cloning manually:

```bash
git clone https://github.com/georg22tech/KingGambit.git KingGambit
cd KingGambit
bash install_pi.sh --desktop
```

Update an installed GitHub copy with:

```bash
cd ~/KingGambit
bash update_pi.sh
```

For a Pi without a graphical desktop, replace `--desktop` with `--headless`.
Direct MetaTrader 5 is unavailable on Raspberry Pi; use the Windows bridge below
or import OHLCV data from CSV.

## MetaTrader 5 Bridge

The official MT5 Python package requires the Windows MT5 terminal, so KingGambit
uses a read-only bridge between a Windows laptop and the Raspberry Pi. The bridge
can search symbols and download historical bars. It cannot place trades.

On the Windows laptop:

1. Install MetaTrader 5, open it, and confirm your broker account can log in.
2. Download or clone this repository.
3. Double-click `install_windows_bridge.bat`.
4. Press Enter to use the account already logged into the open MT5 terminal.
5. Record the generated API token and the displayed `http://IP:8765` address.
6. Start `KingGambit MT5 Bridge` from the Windows desktop and keep its window open.

In the recommended terminal-session mode, the bridge does not store or transmit
the broker password. Optional credential-login mode stores the password in
Windows Credential Manager. The installer adds a Windows Firewall rule for
Private networks only.

On the Raspberry Pi:

1. Open KingGambit.
2. Select **Connect MT5 Bridge**.
3. Enter the Windows bridge address and generated token.
4. Search the broker's symbols.
5. Click each instrument you want, choose timeframe/history, and load them for
   training.

Keep both devices on the same trusted private network. Do not expose or
port-forward bridge port `8765`. The bridge token is stored in
`~/.config/kinggambit/bridge.json` with user-only permissions.

If the bridge reports HTTP 503, stop the bridge and double-click
`diagnose_windows_bridge.bat`. It checks Credential Manager, terminal discovery,
account login, and the exact broker server without printing the password.

## Data

CSV files require at least 200 chronologically ordered rows with numeric,
positive `open`, `high`, `low`, and `close` columns plus numeric `volume`.
Training uses the first 70%, validation uses the next 15%, and the final 15% is
kept as a held-out test.
